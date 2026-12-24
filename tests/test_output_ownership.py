"""Overlapping attached jobs and local publication must have one output owner."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from runplz import App, Image, Retries, storage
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
