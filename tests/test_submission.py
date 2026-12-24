"""Offline submission and Docker identity tests."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from runplz import App, Image, gather
from runplz.backends import local, registry
from runplz.storage.runtime import write_rpc_result


@pytest.fixture
def job(tmp_path):
    app = App("submit")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def work(value):
        return value

    (tmp_path / "inner").mkdir()
    work.module_file = str(tmp_path / "inner/job.py")
    app.bind("local", repo_root=tmp_path)
    yield work
    app.shutdown_spawn_pool()


def test_queued_call_uses_original_submission(job, tmp_path, monkeypatch):
    gate = Event()
    monkeypatch.setattr("runplz.app._DEFAULT_SPAWN_MAX_CONCURRENCY", 1)

    def run(app, fn, args, kwargs, **options):
        write_rpc_result(
            app.repo_root / options["outputs_dir"], [app._backend, args[0], fn.env["TAG"]]
        )

    monkeypatch.setattr(registry, "load", lambda backend: SimpleNamespace(run=run))
    job.env["TAG"] = "old"
    data = {"values": [1]}
    job.app._get_spawn_executor().submit(gate.wait, 5)
    try:
        pending = job.spawn(data)
        job.app.bind("modal", repo_root=tmp_path / "inner")
        job.env["TAG"] = "new"
        data["values"].append(2)
        pending.args[0]["values"].append(3)
    finally:
        gate.set()
    assert pending.get(timeout=3) == ["local", {"values": [1]}, "old"]
    assert (pending.outputs_dir / ".runplz/run.json").is_file()
    assert pending.metrics["backend_state"] == "succeeded"
    assert job.remote("next") == ["modal", "next", "new"]


@pytest.mark.parametrize(
    "call",
    [
        lambda f: f.remote(),
        lambda f: f.spawn(1, value=2),
        lambda f: f.map([1], [2]),
        lambda f: f.starmap([(1,), {"typo": 2}]),
        lambda f: f.starmap([(1,), ({"deep": [{1: "a", "1": "b"}]},)]),
        lambda f: f.remote({"nested": {"1": "a", 1: "b"}}),
    ],
)
def test_invalid_submission_never_prepares_or_dispatches(job, call, monkeypatch):
    called = []

    def unexpected(*args, **kwargs):
        called.append(True)

    monkeypatch.setattr(local, "prepare_fanout", unexpected)
    monkeypatch.setattr(local, "run", unexpected)
    with pytest.raises(TypeError):
        call(job)
    assert not called
    assert job.app._spawn_executor is None


def test_return_dict_cannot_lose_keys(tmp_path):
    with pytest.raises(ValueError, match="string"):
        write_rpc_result(tmp_path, [{"inner": {1: "a", "1": "b"}}])
    assert not (tmp_path / ".runplz/result.json").exists()


def test_docker_build_is_pinned_before_next_build(job, monkeypatch):
    ready, release = Event(), Event()
    seen = {}
    images = ["sha256:" + digit * 64 for digit in "ab"]

    def docker(cmd, **kwargs):
        if cmd[:2] == ["docker", "build"]:
            if "--iidfile" in cmd:
                image = images[int("3.11" in kwargs["input"])]
                Path(cmd[cmd.index("--iidfile") + 1]).write_text(image + "\n")
        else:
            assert cmd[:2] == ["docker", "run"]
            key = next(item for item in cmd if item.startswith("RUNPLZ_ARGS="))
            seen[key] = cmd[-4]

    env = local.build_bootstrap_env

    def paused(**kwargs):
        if kwargs["args"] == [1]:
            ready.set()
            assert release.wait(5)
        return env(**kwargs)

    monkeypatch.setattr(local, "build_bootstrap_env", paused)
    monkeypatch.setattr(local, "_nvidia_available", lambda: False)
    monkeypatch.setattr(local.subprocess, "run", docker)
    a = job.spawn(1)
    try:
        assert ready.wait(3)
        job.with_options(image=Image.from_registry("python:3.11-slim")).map([2, 3])
    finally:
        release.set()
    gather(a)
    assert seen == {f"RUNPLZ_ARGS=[{i}]": images[int(i > 1)] for i in [1, 2, 3]}


def test_valid_python_call_shapes(job, monkeypatch):
    @job.app.function(image=job.image)
    def variadic(value, /, *args, retries=4, **kwargs):
        return value, args, retries, kwargs

    variadic.module_file = job.module_file

    def run(app, fn, args, kwargs, **opts):
        return fn.local(*args, **kwargs)

    monkeypatch.setattr(local, "run", run)
    assert variadic.remote(2, 3, retries=9, other=True) == (2, (3,), 9, {"other": True})
    assert variadic.spawn(1).get() == (1, (), 4, {})


def test_empty_docker_id_cannot_launch(job, monkeypatch):
    def docker(cmd, **kwargs):
        assert cmd[:2] == ["docker", "build"]
        Path(cmd[cmd.index("--iidfile") + 1]).touch()

    monkeypatch.setattr(local.subprocess, "run", docker)
    with pytest.raises(ValueError, match="immutable"):
        job.remote(1)
