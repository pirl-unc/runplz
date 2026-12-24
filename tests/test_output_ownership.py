"""Overlapping attached jobs and local publication must have one output owner."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from runplz import App, Image, Retries, metrics, monitor, runs, storage
from runplz.backends import local
from runplz.storage.runtime import write_rpc_result


@pytest.fixture
def job(tmp_path):
    app = App("owner")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def task(value):
        return value

    task.module_file = str(tmp_path / "job.py")
    app.bind("local", repo_root=tmp_path)
    yield task
    app.shutdown_spawn_pool()


@pytest.mark.parametrize("method", ["remote", "map", "spawn"])
def test_overlapping_calls(job, method, monkeypatch):
    ready, release = Event(), Event()
    paths = {}

    def run(app, fn, args, kwargs, *, outputs_dir):
        value = args[0]
        out = app.repo_root / outputs_dir
        paths[value] = out
        write_rpc_result(out, value)
        if value == "A":
            ready.set()
            assert release.wait(5)

    def call(value):
        if method == "remote":
            return job.remote(value)
        if method == "map":
            shard = job.map([value])[0]
            assert shard.outputs_dir == paths[value]
            return shard.value
        future = job.spawn(value, outputs_subdir="shared")
        result = future.get(timeout=3)
        assert future.outputs_dir == paths[value]
        return result

    monkeypatch.setattr(local, "run", run)
    monkeypatch.setattr(local, "prepare_fanout", None)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(call, "A")
        try:
            assert ready.wait(3)
            assert call("B") == "B"
        finally:
            release.set()
        assert first.result() == "A"
    assert paths["A"] != paths["B"]
    ids = {
        json.loads((path / ".runplz/run.json").read_text())["execution"]["invocation_id"]
        for path in paths.values()
    }
    assert len(ids) == 2


def test_publish_only_current_attempt(tmp_path, job, monkeypatch):
    out = tmp_path / "out"
    old = out / "shard-0000/old"
    old.parent.mkdir(parents=True)
    old.write_text("preserve")
    target = storage.OutputDestination("data", storage.ref(tmp_path / "dest", kind="prefix"))
    seen = []

    def docker(cmd, **kwargs):
        assert cmd[:2] == ["docker", "run"]
        src = next(arg.removesuffix(":/out") for arg in cmd if arg.endswith(":/out"))
        path = Path(src)
        if not seen:
            (path / "partial").write_text("bad")
            seen.append([])
            raise subprocess.CalledProcessError(137, cmd)
        name = f"current-{len(seen)}"
        (path / name).write_text("ok")
        receipt = storage.publish_outputs(path, [target])
        assert receipt.delivery_ok
        seen.append([f.path for f in receipt.destinations[0].files])
        write_rpc_result(path, name)

    monkeypatch.setattr(local, "_build_image", lambda *a: "sha256:" + "a" * 64)
    monkeypatch.setattr(local, "_nvidia_available", lambda: False)
    monkeypatch.setattr(local.subprocess, "run", docker)
    fn = job.with_options(outputs=[target])
    assert fn.remote("A", retries=Retries(1, delay=0)) == "current-1"
    assert fn.remote("B") == "current-2"
    assert seen == [[], ["current-1"], ["current-2"]]
    assert old.read_text() == "preserve"
    assert (out / "current-2").read_text() == "ok"


@pytest.mark.parametrize("child_first", [False, True])
def test_nested_outputs_survive_parent_retry(job, monkeypatch, child_first):
    parent_active, child_active, retried = Event(), Event(), Event()

    def run(app, fn, args, kwargs, *, outputs_dir):
        out = app.repo_root / outputs_dir
        if args[0] == "parent" and not parent_active.is_set():
            parent_active.set()
            assert child_active.wait(5)
            raise RuntimeError("retry parent")
        write_rpc_result(out, args[0])
        if args[0] == "child":
            child_active.set()
            assert retried.wait(5)
        else:
            retried.set()

    monkeypatch.setattr(local, "run", run)

    def parent():
        return job.spawn("parent", outputs_subdir="batch", retries=Retries(1, delay=0))

    def child():
        return job.spawn("child", outputs_subdir="batch/nested")

    if child_first:
        b = child()
        assert child_active.wait(5)
        a = parent()
    else:
        a = parent()
        assert parent_active.wait(5)
        b = child()
    assert a.get(timeout=5) == "parent"
    assert b.get(timeout=5) == "child"
    assert not b.outputs_dir.is_relative_to(a.outputs_dir)
    assert a.metrics["attempts"] == 2
    assert b.metrics["attempts"] == 1
    assert runs.reattach(b.outputs_dir).poll()["state"] == "succeeded"


def test_receipt_is_current_before_compute_and_after_write_failure(job, monkeypatch, tmp_path):
    out = tmp_path / "out"
    monkeypatch.setattr(local, "run", lambda *a, **kw: 1)
    assert job.remote(1) == 1
    old = runs.reattach(out)
    assert old.poll()["state"] == "succeeded"
    entered = []

    def fail(*a, **kw):
        entered.append(runs.reattach(out))
        assert entered[0].poll()["state"] == "running"
        raise ValueError("compute")

    def full(*a, **kw):
        raise OSError("full")

    monkeypatch.setattr(local, "run", fail)
    monkeypatch.setattr(metrics, "atomic_write_json", full)
    with pytest.raises(ValueError, match="compute"):
        job.remote(2)
    assert len(entered) == 1
    with pytest.raises(RuntimeError, match="changed"):
        old.poll()
    current = runs.reattach(out)
    assert current.poll()["state"] == "running"
    with pytest.raises(TimeoutError):
        current.wait(timeout_s=0)
    (archived,) = (out / ".runplz/history").iterdir()
    assert runs.reattach(archived).poll()["state"] == "succeeded"


@pytest.mark.parametrize("failed", [False, True])
def test_previous_publication_preserved_but_not_applied(job, monkeypatch, tmp_path, failed):
    from runplz.storage.publication import publish_outputs, write_publication_receipt

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    out = tmp_path / "out"
    publication = out / ".runplz/publication.json"

    def run(app, fn, args, kwargs, *, outputs_dir, **options):
        (out / "value").write_text(args[0])
        if fn.outputs:
            receipt = publish_outputs(out, fn.outputs)
            write_publication_receipt(publication, receipt)
        elif failed:
            raise ValueError("current failure")

    monkeypatch.setattr(local, "run", run)
    job.with_options(outputs=[storage.output(tmp_path / "published")]).remote("old")
    assert runs.collect(out) == 0
    previous = publication.read_bytes()
    job.app.bind("local", repo_root=tmp_path, group_id="current")
    if failed:
        with pytest.raises(ValueError, match="current failure"):
            job.remote("new")
    else:
        job.remote("new")
    assert not publication.exists()
    with pytest.raises(runs.ManifestNotFound, match="current local run"):
        runs.collect(out)
    (archived,) = (out / ".runplz/history").iterdir()
    assert runs.collect(archived) == 0
    assert (archived / "value").read_text() == "old"
    publication.write_bytes(previous)
    with pytest.raises(ValueError, match="current run"):
        runs.collect(out)
    monitor.observe(out, publication=True)
    assert (out / "value").read_text() == "new"
    assert monitor.group_status("current")["jobs"][0]["state"] == (
        "failed" if failed else "succeeded"
    )
