"""Exercise the driver retry boundary with simulated provider commands."""

import ast
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from runplz import App, Image, Retries, SlurmConfig, runs, storage
from runplz.backends import local, modal, slurm
from runplz.errors import FinalizationError
from runplz.metrics import write_run_metrics
from runplz.storage.runtime import write_rpc_result


@pytest.fixture
def job(tmp_path):
    app = App("attempts")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def work(i):
        return i

    script = tmp_path / "job.py"
    script.touch()
    work.module_file = str(script)
    yield work
    app.shutdown_spawn_pool()


@pytest.mark.parametrize(
    "queue,accounting,expected",
    [
        ("FAILED", [""], "FAILED"),
        ("TIMEOUT", [None], "TIMEOUT"),
        ("FAILED", ["COMPLETED|0:0"], "FAILED"),
        (None, [None], "unknown"),
        ("", ["9104.batch|COMPLETED|0:0"], "unknown"),
        ("", ["", "RUNNING|0:0", "COMPLETED|0:0"], "ok"),
        ("", ["COMPLETED|0:0"], "collection"),
    ],
)
def test_slurm_completion(tmp_path, job, monkeypatch, queue, accounting, expected):
    job.app.slurm_config = SlurmConfig(
        work_dir=str(tmp_path / "work"), runtime="host", poll_interval_s=0.01
    )
    job.app.bind("slurm", repo_root=tmp_path)
    calls = []

    def cluster(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "sacct":
            text = accounting[min(calls.count("sacct"), len(accounting)) - 1]
        else:
            text = {"sbatch": "9104", "squeue": queue}[cmd[0]]
        return subprocess.CompletedProcess(cmd, int(text is None), text or "", "")

    def sync(*a, **kw):
        assert expected != "unknown"
        if expected == "collection":
            raise OSError("disk full")

    monkeypatch.setattr(slurm, "_exec_cluster", cluster)
    monkeypatch.setattr(slurm, "_stage_repo_local", lambda *a, **kw: None)
    monkeypatch.setattr(slurm, "_sync_outputs_back", sync)
    if expected == "ok":
        job.remote(1)
        assert calls.count("sacct") == 3
    elif expected in {"collection", "unknown"}:
        with pytest.raises(FinalizationError, match="9104"):
            job.remote(1, retries=Retries(1, delay=0, on=(Exception,)))
    else:
        with pytest.raises(RuntimeError, match=expected):
            job.remote(1)
    assert calls.count("sbatch") == 1
    receipt = json.loads((tmp_path / "out/.runplz/run.json").read_text())
    assert receipt["slurm_job_id"] == "9104"
    if expected == "collection":
        assert receipt["slurm_state"] == "COMPLETED"


@pytest.mark.parametrize("layout", ["flat", "nested", "error"])
def test_attached_modal_attempts(tmp_path, job, monkeypatch, layout):
    job.app.bind("modal", repo_root=tmp_path)
    job = job.with_options(volumes={"/out": "shared"})
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace())
    root = tmp_path / "volume"
    ready, release = threading.Event(), threading.Event()
    launches, downloads = [], []

    def cli(cmd, **kw):
        if cmd[3] == "run":
            entry = Path(cmd[-1].split("::")[0]).read_text()
            env = ast.literal_eval(
                next(
                    line.split(" = ", 1)[1]
                    for line in entry.splitlines()
                    if line.startswith("_CONTAINER_ENV = ")
                )
            )
            remote = env["RUNPLZ_OUT"].removeprefix("/out")
            assert remote == "/runplz/" + env["RUNPLZ_RUN_ID"]
            launches.append(remote)
            value = json.loads(env["RUNPLZ_ARGS"])[0]
            write_rpc_result(root / remote.lstrip("/"), value)
            if value == "A":
                ready.set()
                assert release.wait(10)
        else:
            assert cmd[3:5] == ["volume", "get"]
            remote, target = cmd[-2:]
            downloads.append(remote)
            if layout == "error":
                return subprocess.CompletedProcess(cmd, 1, "", "offline")
            dest = Path(target) / Path(remote).name if layout == "nested" else Path(target)
            shutil.copytree(root / remote.lstrip("/"), dest, dirs_exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(modal.subprocess, "run", cli)
    if layout == "error":
        with pytest.raises(FinalizationError, match="/runplz/"):
            job.remote("x", retries=Retries(1, delay=0, on=(Exception,)))
        assert len(launches) == 1
    else:
        a = job.spawn("A")
        try:
            assert ready.wait(5)
            assert job.spawn("B").get(timeout=5) == "B"
        finally:
            release.set()
        assert a.get(timeout=5) == "A"
        assert [s.value for s in job.map([1, 2])] == [1, 2]
        assert job.remote(3) == 3
        assert len(set(launches)) == 5
    assert sorted(launches) == sorted(downloads)


@pytest.mark.parametrize("required", [True, False])
def test_worker_exit_after_callable_success(tmp_path, job, monkeypatch, required):
    job.app.bind("local", repo_root=tmp_path)
    dest = storage.output(tmp_path / "dest", name="results", required=required)

    def launch(app, fn, args, kwargs, outputs_dir):
        out = tmp_path / outputs_dir
        write_run_metrics(out, dict(backend_state="succeeded", exit_code=0))
        (out / ".runplz/publication.json").write_text(
            json.dumps(
                dict(
                    schema_version=2,
                    compute_status="succeeded",
                    delivery_ok=not required,
                    destinations=[],
                )
            )
        )
        if required:
            raise subprocess.CalledProcessError(7, ["docker", "run"])

    monkeypatch.setattr(local, "run", launch)
    future = job.with_options(outputs=[dest]).spawn(1)
    if required:
        with pytest.raises(subprocess.CalledProcessError):
            future.get()
    else:
        future.get()
    info = runs.reattach(future.outputs_dir).poll()
    state = "failed" if required else "succeeded"
    assert info["state"] == future.metrics["backend_state"] == state
    assert info["exit_code"] == future.metrics["exit_code"] == (7 if required else 0)
    assert info["manifest"]["execution"]["compute"] == "succeeded"
    assert f"state={state}" in future.metrics_summary()
