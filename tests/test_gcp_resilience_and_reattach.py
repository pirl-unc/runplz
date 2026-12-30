"""Tests for DiskFullError (#375), GCP Spot->on-demand fallback (#376), and DetachedRun (#374)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import runplz
from runplz import (
    App,
    CapacityExhausted,
    DetachedRun,
    DiskFullError,
    FlexStart,
    GcpConfig,
    Image,
    JobTimeoutError,
    OutOfMemoryError,
    PreemptedError,
    Retries,
    reattach,
)
from runplz.backends import gcp, ssh_common
from runplz.backends.provisioning import CloudCliError
from runplz.backends.ssh_common import SshOptions
from runplz.backends.status import BackendStatus
from runplz.errors import classify_failure
from runplz.runs import ManifestNotFound, _classify_event_state


def test_disk_full_error_classification_and_exports():
    assert runplz.DiskFullError is DiskFullError
    assert runplz.DetachedRun is DetachedRun
    assert runplz.reattach is reattach

    err_state = classify_failure(
        "worker failed", exit_code=1, backend="gcp", backend_state="ENOSPC"
    )
    assert isinstance(err_state, DiskFullError)
    assert err_state.backend == "gcp"
    assert err_state.exit_code == 1

    err_msg = classify_failure(
        "sort failed", exit_code=2, stderr="OSError: [Errno 28] No space left on device"
    )
    assert isinstance(err_msg, DiskFullError)
    assert err_msg.backend_state == "DISK_FULL"

    err_quota = classify_failure("write failed: disk quota exceeded")
    assert isinstance(err_quota, DiskFullError)

    # OOM still takes precedence when explicitly OOM-killed.
    err_oom = classify_failure("No space left on device", oom_killed=True)
    assert isinstance(err_oom, OutOfMemoryError)


def test_retries_disk_validation_and_escalation(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError, match="disk_multiplier"):
        Retries(1, disk_multiplier=0.5)
    with pytest.raises(ValueError, match="disk_multiplier"):
        Retries(1, disk_multiplier=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_disk"):
        Retries(1, max_disk=0)
    with pytest.raises(ValueError, match="max_disk"):
        Retries(1, max_disk=False)  # type: ignore[arg-type]

    app = App("disk-test", gcp_config=GcpConfig(project="p", zone="us-east1-b"))
    app.repo_root = tmp_path

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        min_disk=100,
        local_nvme_gb=375,
        retries=Retries(2, delay=0, disk_multiplier=2.0, max_disk=500),
    )
    def heavy():
        return "ok"

    heavy.module_file = str(tmp_path / "job.py")
    app.bind("gcp")

    seen: list[tuple[object, object, object]] = []

    def fake_dispatch(fn, pos, kw, **_opts):
        seen.append((fn.min_disk, fn.local_nvme_gb, fn.env.get("RUNPLZ_PREV_FAILURE")))
        if len(seen) < 3:
            raise DiskFullError("No space left on device", exit_code=1, backend="gcp")
        return "done"

    monkeypatch.setattr(app, "_dispatch", fake_dispatch)
    assert heavy.remote() == "done"
    assert seen == [
        (100, 375, None),
        (200, 500, "disk_full"),
        (400, 500, "disk_full"),
    ]
    stderr = capsys.readouterr().err
    assert "min_disk 100 -> 200 GB" in stderr
    assert "local_nvme_gb 375.0 -> 500 GB" in stderr or "local_nvme_gb 375.0 -> 500.0 GB" in stderr

    # Unset disk warns once and retries unchanged; multiplier=1.0 skips scaling.
    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        retries=Retries(1, delay=0, disk_multiplier=2.0),
    )
    def no_disk():
        return "ok"

    no_disk.module_file = str(tmp_path / "job.py")
    calls = 0

    def fail_once(fn, pos, kw, **_opts):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise DiskFullError("disk full")
        return (fn.min_disk, fn.local_nvme_gb)

    monkeypatch.setattr(app, "_dispatch", fail_once)
    assert no_disk.remote() == (None, None)
    assert "DiskFullError retry cannot scale disk" in capsys.readouterr().err

    # Multiplier <= 1.0 and already-at-max_disk no-op cleanly.
    assert (
        heavy._escalate_for_retry(
            heavy, DiskFullError("full"), policy=Retries(1, disk_multiplier=1.0)
        )
        is heavy
    )
    at_cap = heavy.with_options(min_disk=500, local_nvme_gb=500)
    assert (
        at_cap._escalate_for_retry(
            at_cap, DiskFullError("full"), policy=Retries(1, disk_multiplier=2.0, max_disk=500)
        )
        is at_cap
    )


def test_gcp_spot_fallback_config_validation_and_worker_plan():
    with pytest.raises(ValueError, match="spot_fallback_to_on_demand must be a bool"):
        GcpConfig(project="p", zone="us-east1-b", spot=True, spot_fallback_to_on_demand="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires spot=True"):
        GcpConfig(project="p", zone="us-east1-b", spot=False, spot_fallback_to_on_demand=True)
    with pytest.raises(ValueError, match="Flex-start requires"):
        GcpConfig(
            project="p",
            zone="us-east1-b",
            spot=True,
            spot_fallback_to_on_demand=True,
            flex_start=FlexStart(120, 7200),
        )

    cfg = GcpConfig(
        project="p",
        zone="us-east1-b",
        fallback_zones=("us-east1-c",),
        spot=True,
        spot_fallback_to_on_demand=True,
    )
    app = App("spot-plan", gcp_config=cfg)

    @app.function(image=Image.from_registry("python:3.12-slim"), min_cpu=4, min_memory=16)
    def task():
        pass

    wp = task.worker_plan("gcp")
    assert wp["provisioning"] == "spot"
    assert wp["spot_fallback_to_on_demand"] is True


def test_gcp_spot_stockout_falls_back_to_on_demand(tmp_path, monkeypatch, capsys):
    cfg = GcpConfig(
        project="p",
        zone="us-east1-b",
        fallback_zones=("us-east1-c",),
        spot=True,
        spot_fallback_to_on_demand=True,
    )
    app = App("spot-fb", gcp_config=cfg)
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("python:3.12-slim"), min_cpu=4, min_memory=16)
    def job():
        return "ran"

    job.module_file = str(tmp_path / "job.py")
    create_calls: list[list[str]] = []

    def fake_run_cli(cmd, *, label="", parse_json=False, **_kw):
        if "create" in cmd:
            create_calls.append(list(cmd))
            if "--provisioning-model=SPOT" in cmd:
                raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
            return ""
        if "describe" in cmd:
            token = next(x for x in create_calls[-1] if x.startswith("--labels=")).split("=")[-1]
            return dict(
                name=cmd[4],
                id="12345",
                status="RUNNING",
                labels={"runplz": "1", "runplz-launch": token},
            )
        return ""

    monkeypatch.setattr(gcp, "run_cli", fake_run_cli)
    monkeypatch.setattr(gcp, "_config_ssh", lambda *_a, **_kw: None)
    monkeypatch.setattr(gcp, "ensure_worker_dns", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(gcp, "instance_state", lambda *_a, **_kw: "RUNNING")
    monkeypatch.setattr(gcp, "apply_on_finish", lambda *_a, **_kw: None)
    dispatched: list[bool] = []
    monkeypatch.setattr(ssh_common, "wait_until_ssh_reachable", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ssh_common, "dispatch_to_target", lambda *_a, **_kw: dispatched.append(True)
    )

    gcp.run(app, job, [], {}, outputs_dir=str(tmp_path / "out"))
    assert dispatched == [True]
    assert len(create_calls) == 3
    assert "--provisioning-model=SPOT" in create_calls[0]
    assert "--provisioning-model=SPOT" in create_calls[1]
    assert "--provisioning-model=SPOT" not in create_calls[2]
    assert "Spot capacity exhausted; falling back to on-demand" in capsys.readouterr().out

    # When both Spot and on-demand stock out, CapacityExhausted is still raised.
    def always_stockout(cmd, **_kw):
        if "create" in cmd:
            raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
        return ""

    monkeypatch.setattr(gcp, "run_cli", always_stockout)
    with pytest.raises(CapacityExhausted) as exc_info:
        gcp.run(app, job, [], {}, outputs_dir=str(tmp_path / "out2"))
    assert exc_info.value.attempts == 4

    # Spot-only shape (a3-highgpu-1g) skips invalid on-demand fallback cleanly.
    a3_cfg = replace(cfg, fallback_zones=(), machine_type="a3-highgpu-1g")
    a3_app = App("a3-spot", gcp_config=a3_cfg)
    a3_app.repo_root = tmp_path

    @a3_app.function(image=Image.from_registry("python:3.12-slim"), gpu="H100", min_gpus=1)
    def a3_job():
        pass

    a3_job.module_file = str(tmp_path / "job.py")
    with pytest.raises(CapacityExhausted) as a3_exc:
        gcp.run(a3_app, a3_job, [], {}, outputs_dir=str(tmp_path / "out3"))
    assert a3_exc.value.attempts == 1


def test_preempted_final_retry_switches_gcp_spot_to_on_demand(tmp_path, monkeypatch, capsys):
    cfg = GcpConfig(
        project="p",
        zone="us-east1-b",
        spot=True,
        spot_fallback_to_on_demand=True,
    )
    app = App("preempt-fb", gcp_config=cfg)
    app.repo_root = tmp_path

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        retries=Retries(2, delay=0),
    )
    def work(x):
        return x

    (tmp_path / "job.py").touch()
    work.module_file = str(tmp_path / "job.py")
    app.bind("gcp")

    seen_spot: list[bool] = []

    def fake_dispatch(fn, pos, kw, **_opts):
        resolved = app.resolve_config("gcp", fn)
        assert resolved is not None
        seen_spot.append(resolved.spot)
        if len(seen_spot) < 3:
            raise PreemptedError("Spot VM preempted", backend="gcp")
        return pos[0] * 10

    monkeypatch.setattr(app, "_dispatch", fake_dispatch)
    assert work.remote(4) == 40
    # Attempt 1 (Spot) -> Attempt 2 (Spot) -> Attempt 3 (final retry: on-demand).
    assert seen_spot == [True, True, False]
    assert "(Spot -> on-demand)" in capsys.readouterr().err

    # Also verify .map() escalates on final retry.
    seen_spot.clear()
    shards = work.map([2])
    assert shards[0].value == 20
    assert seen_spot == [True, True, False]


def _write_manifest(out_dir: Path, data: dict) -> None:
    meta = out_dir / ".runplz"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "run.json").write_text(json.dumps(data), encoding="utf-8")


def test_reattach_local_and_missing_manifest(tmp_path):
    with pytest.raises(ManifestNotFound):
        reattach(tmp_path / "missing")

    out = tmp_path / "local_ok"
    _write_manifest(out, {"backend": "local", "run_id": "run-local-1"})
    handle = reattach(out)
    assert handle.backend == "local"
    assert handle.run_id == "run-local-1"
    assert handle.manifest["run_id"] == "run-local-1"
    info = handle.wait(poll_interval_s=0)
    assert info["state"] == "succeeded"
    assert info["terminal"] is True

    out_fail = tmp_path / "local_fail"
    _write_manifest(out_fail, {"backend": "local", "run_id": "run-local-2"})
    (out_fail / ".runplz" / "metrics.json").write_text(
        json.dumps({"exit_code": 137}), encoding="utf-8"
    )
    fail_handle = reattach(out_fail)
    assert fail_handle.poll()["state"] == "failed"
    with pytest.raises(OutOfMemoryError):
        fail_handle.wait(poll_interval_s=0)
    assert fail_handle.wait(poll_interval_s=0, raise_on_error=False)["exit_code"] == 137

    with pytest.raises(ValueError, match="poll_interval_s"):
        handle.wait(poll_interval_s=-1)
    with pytest.raises(ValueError, match="timeout_s"):
        handle.wait(timeout_s=-1)


def test_reattach_gcp_detached_states_and_wait(tmp_path, monkeypatch):
    out = tmp_path / "gcp_det"
    _write_manifest(
        out,
        {
            "backend": "gcp",
            "detached": True,
            "run_id": "gcp-run-1",
            "target": "user@10.0.0.5",
            "remote_paths": {"meta": "~/runplz/gcp-run-1/out/.runplz"},
            "gcp": {
                "instance": "vm-1",
                "project": "p",
                "zone": "us-east1-b",
                "provisioning": "spot",
                "on_finish": "delete",
            },
        },
    )
    launch = {
        "run_id": "gcp-run-1",
        "target": "user@10.0.0.5",
        "gcp": {
            "instance": "vm-1",
            "project": "p",
            "zone": "us-east1-b",
            "provisioning": "spot",
            "on_finish": "delete",
        },
        "outputs": [{"name": "default"}],
    }
    monkeypatch.setattr(gcp, "load_launch", lambda _p: launch)
    monkeypatch.setattr(gcp, "launch_ssh_options", lambda _p: SshOptions())

    # Sequence: PROVISIONING -> RUNNING (unknown SSH) -> DELETED with succeeded publication.
    states = iter(["PROVISIONING", "RUNNING", "DELETED"])
    monkeypatch.setattr(gcp, "instance_state", lambda _m: next(states))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="ssh unreachable"),
    )
    monkeypatch.setattr(
        gcp,
        "recover_publication",
        lambda _l, _n: SimpleNamespace(compute_status="succeeded", compute_exit_code=0),
    )
    monkeypatch.setattr("runplz.runs.time.sleep", lambda _s: None)

    handle = reattach(out)
    res = handle.wait(poll_interval_s=0.01, timeout_s=10)
    assert res["state"] == "succeeded"
    assert res["vm_state"] == "DELETED"

    # Wait without timeout (covers unbounded poll sleep loop).
    states2 = iter(["STAGING", "DELETED"])
    monkeypatch.setattr(gcp, "instance_state", lambda _m: next(states2))
    assert handle.wait(poll_interval_s=0.01, timeout_s=None)["state"] == "succeeded"

    # Spot VM terminated without publication -> classified as PreemptedError.
    monkeypatch.setattr(gcp, "instance_state", lambda _m: "TERMINATED")
    monkeypatch.setattr(
        gcp,
        "recover_publication",
        lambda _l, _n: (_ for _ in ()).throw(RuntimeError("no receipt")),
    )
    with pytest.raises(PreemptedError):
        handle.wait(poll_interval_s=0)

    # Deleted VM without publication -> deleted terminal state.
    monkeypatch.setattr(gcp, "instance_state", lambda _m: "DELETED")
    assert handle.poll()["state"] == "deleted"

    # Non-spot stopped VM -> stopped terminal state.
    launch["gcp"]["provisioning"] = "on_demand"
    monkeypatch.setattr(gcp, "instance_state", lambda _m: "STOPPED")
    assert handle.poll()["state"] == "stopped"

    # Published receipt with failed compute -> failed.
    monkeypatch.setattr(
        gcp,
        "recover_publication",
        lambda _l, _n: SimpleNamespace(compute_status="failed", compute_exit_code=1),
    )
    assert handle.poll()["state"] == "failed"

    # Timeout while still running.
    monkeypatch.setattr(gcp, "instance_state", lambda _m: "PROVISIONING")
    with pytest.raises(TimeoutError, match="Timed out"):
        handle.wait(poll_interval_s=0.01, timeout_s=0)

    # Delegates collect() and kill().
    called: list[str] = []
    monkeypatch.setattr("runplz.runs.collect", lambda *_a, **_kw: (called.append("collect"), 0)[1])
    monkeypatch.setattr("runplz.runs.kill", lambda *_a, **_kw: (called.append("kill"), 0)[1])
    assert handle.collect(dry_run=True) == 0
    assert handle.kill() == 0
    assert called == ["collect", "kill"]


def test_reattach_ssh_and_other_backends_and_helpers(tmp_path, monkeypatch):
    # Event state classification coverage.
    assert _classify_event_state({}) == ("unknown", None, "")
    assert _classify_event_state({"LAST_HEARTBEAT": "{}"}) == ("running", None, "")
    assert _classify_event_state({"LAST_EVENT": "not-json"}) == ("unknown", None, "not-json")
    assert _classify_event_state({"LAST_EVENT": "123"}) == ("unknown", None, "123")
    assert _classify_event_state(
        {"LAST_EVENT": json.dumps({"event": "remote_command_exit", "exit_code": 0})}
    ) == ("succeeded", 0, "")
    assert _classify_event_state(
        {"LAST_EVENT": json.dumps({"event": "publication_unconfirmed"})}
    ) == ("failed", None, "publication_unconfirmed")
    assert _classify_event_state(
        {"LAST_EVENT": json.dumps({"event": "killed_by_runtime_cap"})}
    ) == ("timed_out", 124, "killed_by_runtime_cap")
    assert _classify_event_state({"LAST_EVENT": json.dumps({"event": "killed_by_user"})}) == (
        "stopped",
        None,
        "killed_by_user",
    )
    assert _classify_event_state({"LAST_EVENT": json.dumps({"event": "remote_command_start"})}) == (
        "running",
        None,
        "remote_command_start",
    )
    assert _classify_event_state({"LAST_EVENT": json.dumps({"event": "other"})}) == (
        "unknown",
        None,
        "other",
    )

    # Only the structured state can decide the outcome.
    for raw, expected in [
        ("COMPLETED", "succeeded"),
        ("PREEMPTED", "preempted"),
        ("TIMEOUT", "timed_out"),
        ("FAILED", "failed"),
        ("CANCELLED", "stopped"),
        ("RUNNING", "running"),
        ("not completed", "unknown"),
    ]:
        assert BackendStatus(raw, detail="completed").outcome()[0] == expected

    # SSH reattach with run_id_override + timeout fallback to local snapshot + timed_out error.
    out = tmp_path / "ssh_run"
    _write_manifest(
        out,
        {
            "backend": "ssh",
            "run_id": "ssh-1",
            "target": "box.example",
            "remote_paths": {"meta": "~/runplz/ssh-1/out/.runplz"},
        },
    )
    (out / ".runplz" / "events.ndjson").write_text(
        json.dumps({"run_id": "ssh-1", "event": "killed_by_runtime_cap"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("ssh", 10)),
    )
    h = reattach(out)
    with pytest.raises(JobTimeoutError):
        h.wait(poll_interval_s=0)

    # Explicit host/run_id override without manifest on disk.
    override_dir = tmp_path / "no_manifest"
    override_dir.mkdir()
    h_ov = DetachedRun(override_dir, host_override="box.example", run_id_override="ssh-99")
    assert h_ov.run_id == "ssh-99"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=(
                "---EVENTS---\n"
                + json.dumps({"event": "remote_command_exit", "exit_code": 0})
                + "\n---LAST_HEARTBEAT---\n---END---\n"
            ),
            stderr="",
        ),
    )
    assert h_ov.poll()["state"] == "succeeded"

    # Non-SSH detached backend (slurm) dispatched through DetachedRun.poll().
    slurm_dir = tmp_path / "slurm_run"
    _write_manifest(slurm_dir, {"backend": "slurm", "run_id": "slurm-1"})
    monkeypatch.setattr(
        "runplz.runs._detached_backend_module",
        lambda _b: SimpleNamespace(poll_status=lambda _p: BackendStatus("COMPLETED")),
    )
    assert reattach(slurm_dir).poll()["state"] == "succeeded"


@pytest.mark.parametrize("directory", ["completed", "error-free", "preempted", "normal"])
@pytest.mark.parametrize("pending", [True, False])
def test_reattach_uses_backend_state_and_exit_code(
    tmp_path, directory, pending, monkeypatch, capsys
):
    from runplz.backends import modal_runs

    out = tmp_path / directory
    path, data = modal_runs.prepare_run(out, "demo", "job", "outputs")
    data.update(
        app_id="ap-app",
        function_id="fu-function",
        call_id="fc-call",
        volume_id="vo-v",
        environment="dev",
        launch_state="submitted",
    )
    modal_runs._write(path, data)
    result = {"state": "pending"} if pending else {"state": "failed", "exit_code": 137}
    monkeypatch.setattr(modal_runs, "_bounded_worker", lambda *a, **kw: result)
    handle = reattach(out)
    info = handle.poll()
    assert info["state"] == ("running" if pending else "failed")
    assert info["exit_code"] == (None if pending else 137)
    with pytest.raises(TimeoutError if pending else OutOfMemoryError):
        handle.wait(timeout_s=0)
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "required,compute,expected",
    [
        (False, "succeeded", "succeeded"),
        (True, "succeeded", "deleted"),
        (False, "failed", "failed"),
    ],
)
def test_gcp_after_teardown_uses_required_outputs(
    tmp_path, monkeypatch, required, compute, expected, capsys
):
    from runplz import storage
    from runplz.storage.publication import publish_outputs

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    out = tmp_path / "controller"
    src = tmp_path / "src"
    src.mkdir()
    (src / "data").write_bytes(b"ok")
    primary = storage.output(tmp_path / "primary", name="primary")
    other = storage.output(tmp_path / "other", name="other", required=required)
    specs = [primary, other]
    launch = dict(
        backend="gcp",
        run_id="test",
        detached=True,
        target="fake",
        remote_paths={},
        gcp=dict(instance="vm", project="p", zone="z", on_finish="delete"),
    )
    gcp._save_launch(out, launch, None, specs)
    other.attempt_root("test", "detached").join("data").put(b"conflict")
    code = 137 if compute == "failed" else 0
    rc = publish_outputs(
        src,
        specs,
        run_id="test",
        attempt_id="detached",
        compute_status=compute,
        compute_exit_code=code,
    )
    assert rc.delivery_ok == (not required)
    monkeypatch.setattr(gcp, "instance_state", lambda _: "DELETED")
    status = reattach(out).wait(timeout_s=0, raise_on_error=False)
    assert status["state"] == expected
    assert "other" in status["detail"]
    if not required:
        assert status["exit_code"] == code
        if code == 137:
            with pytest.raises(OutOfMemoryError):
                reattach(out).wait(timeout_s=0)
    observed = []
    monkeypatch.setattr(gcp.monitor, "observe", lambda path, state, **kw: observed.append(state))
    assert gcp.status(out) == 0
    assert "publication other: unavailable" in capsys.readouterr().out
    assert observed[-1] == ("unknown" if required else expected)


def test_reattach_slurm_uses_accounting_even_with_misleading_run_id(tmp_path, monkeypatch):
    from runplz.backends import slurm

    _write_manifest(
        tmp_path, {"backend": "slurm", "run_id": "completed-preempted", "slurm_job_id": "9"}
    )
    monkeypatch.setattr(slurm, "_query_squeue_state", lambda *a, **kw: None)
    monkeypatch.setattr(
        slurm,
        "_query_sacct_accounting",
        lambda *a, **kw: slurm.SlurmAccountingResult(state="FAILED", exit_code=7),
    )
    handle = reattach(tmp_path)
    assert handle.poll()["exit_code"] == 7
    with pytest.raises(RuntimeError) as err:
        handle.wait(timeout_s=0)
    assert type(err.value) is RuntimeError
    monkeypatch.setattr(
        slurm,
        "_query_sacct_accounting",
        lambda *a, **kw: slurm.SlurmAccountingResult(state="OUT_OF_MEMORY"),
    )
    with pytest.raises(OutOfMemoryError):
        handle.wait(timeout_s=0)


def test_reattach_cloudflare_preserves_exit_code(tmp_path, monkeypatch):
    from runplz.backends import cloudflare_runs

    cloudflare_runs.prepare_run(
        tmp_path,
        app_name="test",
        function_name="job",
        bucket_name="completed",
        worker_name="preempted",
        worker_url="https://example.org",
        token_path=tmp_path / "token",
    )
    monkeypatch.setattr(
        cloudflare_runs, "_worker_json_request", lambda *a: {"status": "exited", "exitCode": 124}
    )
    with pytest.raises(JobTimeoutError) as err:
        reattach(tmp_path).wait(timeout_s=0)
    assert err.value.exit_code == 124


def test_reattach_colab_requires_worker_result(tmp_path, monkeypatch):
    from runplz.backends import colab

    _write_manifest(tmp_path, {"backend": "colab", "run_id": "job", "session": "completed"})
    state = {"done": True}
    monkeypatch.setattr(colab, "_probe_remote_state", lambda *a: state)
    handle = reattach(tmp_path)
    assert handle.poll()["state"] == "unknown"
    state["receipt"] = {"exit_code": 7}
    assert handle.wait(timeout_s=0, raise_on_error=False)["exit_code"] == 7
