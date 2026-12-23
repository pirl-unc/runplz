"""Live local and SSH observations, including retries and dropped samples."""

import json
import os
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from runplz import App, GcpConfig, Image, monitor, telemetry
from runplz.backends import gcp, local


def test_worker_api(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPLZ_STREAM_ID", raising=False)
    assert not telemetry.emit("admit", "task")
    channel = telemetry.Channel("local", True)
    channel.begin(tmp_path, "a" * 32, 1)
    monkeypatch.setenv("RUNPLZ_OUT", str(tmp_path))
    monkeypatch.setenv("RUNPLZ_STREAM_ID", channel.stream)
    monkeypatch.setattr(telemetry, "_counter", 0)
    assert not telemetry.emit("wait", "/secret/path")
    assert not telemetry.emit("command", "task")
    assert telemetry.emit("sample", "task", observed=dict(gpu=1, secret="key", gpu_percent=40))
    assert not telemetry.emit("sample", "task")
    with telemetry.measure():
        telemetry.progress(uploaded_bytes=100)
    data = channel.read()
    assert data["events"][0]["observed"] == {"gpu": 1, "gpu_percent": 40}
    assert data["events"][-1]["uploaded_bytes"] == 100
    assert not channel.read(data["cursor"])["events"]
    with patch("os.open", side_effect=PermissionError()):
        assert not telemetry.emit("release", "task")
    assert telemetry.Channel("slurm", True).read()["status"] == "unsupported"


def event(stream, seq, kind="wait"):
    return (
        json.dumps(
            dict(
                kind=kind,
                sequence=seq,
                attempt_id=stream,
                task="task_1",
                reason="ram",
                requested={"ram_bytes": 100},
                observed={"ram_bytes": 90},
                uploaded_bytes=25,
                observed_at=time.time() - 1,
                secret="private",
            )
        ).encode()
        + b"\n"
    )


@pytest.mark.parametrize("backend", ["local", "gcp"])
def test_active_calls(tmp_path, backend):
    app = App("live", gcp_config=GcpConfig(project="p", zone="z"))

    @app.function(image=Image.from_registry("python"), env={"RUNPLZ_TELEMETRY": "1"})
    def work(i):
        pass

    (tmp_path / "job.py").touch()
    work.module_file = str(tmp_path / "job.py")
    app.bind(backend, repo_root=tmp_path)
    ready = [threading.Event(), threading.Event()]
    release = threading.Event()

    def run(app, fn, args, kwargs, outputs_dir, **extra):
        i = args[0]
        stream = fn.env["RUNPLZ_STREAM_ID"]
        directory = tmp_path / outputs_dir
        path = directory / ".runplz" / (stream + ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = event(stream, 2)
        if backend == "local":
            path.write_bytes(data)
        else:
            with monitor.follow_with_samples("true", SimpleNamespace(out_shell=str(directory))) as (
                cmd,
                opts,
            ):
                assert "tail -n" in cmd
                os.write(opts["stdout"], data)
        ready[i].set()
        assert release.wait(5)
        path.write_bytes(event(stream, 1, "admit") + data + event(stream, 3, "publication"))
        if i == 1 and stream.endswith("-1"):
            raise RuntimeError("failed first call")

    with patch.object(local if backend == "local" else gcp, "run", side_effect=run):
        fs = [work.spawn(i, retries=1) for i in (0, 1)]
        try:
            assert all(e.wait(3) for e in ready)
            first, second = [f.observations() for f in fs]
            assert first["gaps"] == 1 and first["age_seconds"] >= 1
            assert first["events"][0]["attempt_id"] != second["events"][0]["attempt_id"]
            assert first["events"][0]["reason"] == "ram"
        finally:
            release.set()
        for f in fs:
            f.get(timeout=4)
            assert f.observations()["gaps"] == 0
            assert any(e.get("uploaded_bytes") == 25 for e in f.events())
            assert "private" not in str(f.observations())
        assert fs[1].attempts == 2 and len(fs[1].observations(1)["events"]) == 5


def test_reconnect_and_bound(tmp_path):
    ch = telemetry.Channel("ssh", True)
    ch.begin(tmp_path, "a" * 32, 1)
    for raw in [
        b"x",
        b"X" * 5000,
        b"[]",
        b'{"kind":"publication"}',
        event("bad", 1),
        event(ch.stream, -1),
    ]:
        ch.ingest(raw)
    for seq in range(1, 301):
        ch.ingest(event(ch.stream, seq))
    report = ch.read()
    assert report["cursor"] == 300 and report["dropped"] == 44 and not report["gaps"]
    assert len(report["events"]) == 256
    with patch("os.pipe", side_effect=OSError()), ch.follow("run", tmp_path) as item:
        assert item == ("run", {})
    with (
        patch("threading.Thread.start", side_effect=RuntimeError()),
        ch.follow("run", tmp_path) as item,
    ):
        assert item == ("run", {})
    ch.path.parent.mkdir()
    ch.path.write_bytes(event(ch.stream, 301))
    with ch.follow("sleep 0.15; exit 7", tmp_path) as (cmd, options):
        assert subprocess.run(["bash", "-c", cmd], **options).returncode == 7
    assert ch.cursor == 301
