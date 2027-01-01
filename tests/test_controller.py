"""Tests for detached AWS lifecycle parity and the backend-agnostic remote controller."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from runplz import (
    App,
    AwsConfig,
    ControllerHandle,
    ControllerSpec,
    GcpConfig,
    Image,
    ModalConfig,
    SlurmConfig,
    SshConfig,
    launch_controller,
    plan_controller,
    reattach,
    runs,
    storage,
)
from runplz.backends import aws
from runplz.controller import (
    CONTROLLER_LOG_FILENAME,
    CONTROLLER_STATUS_FILENAME,
    run_controller_command,
    sync_controller_artifacts,
)
from runplz.runs import ManifestNotFound

AWS_DETACH_CFG = AwsConfig(
    region="us-east-1",
    key_name="my-key",
    instance_type="m6i.large",
    ami="ami-0123456789abcdef0",
    detach=True,
    discard_outputs=True,
)
GCP_CFG = GcpConfig(project="demo-proj", zone="us-central1-a")


def _make_sample_job(tmp_path: Path):
    app = App(
        "ctrl-test",
        gcp_config=GCP_CFG,
        aws_config=AWS_DETACH_CFG,
        slurm_config=SlurmConfig(partition="general", work_dir=str(tmp_path / "slurm")),
        modal_config=ModalConfig(),
        ssh_config=SshConfig(),
    )
    script = tmp_path / "pipeline.py"
    script.write_text("def driver(step=1):\n    return step\n")

    @app.function(image=Image.from_registry("python:3.11-slim"))
    def driver(step=1):
        return step

    driver.module_file = str(script)
    app.repo_root = tmp_path
    return app, driver


# ---------------------------------------------------------------------------
# Detached AWS lifecycle parity tests
# ---------------------------------------------------------------------------


def test_aws_detach_config_validation_and_hooks(tmp_path):
    with pytest.raises(ValueError, match="detach must be a bool"):
        AwsConfig(region="us-east-1", key_name="k", detach="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="discard_outputs must be a bool"):
        AwsConfig(region="us-east-1", key_name="k", discard_outputs=1)  # type: ignore[arg-type]

    app, fn = _make_sample_job(tmp_path)
    # Delete without durable outputs or discard_outputs is rejected.
    strict_cfg = replace(AWS_DETACH_CFG, discard_outputs=False)
    with pytest.raises(ValueError, match="Detached AWS deletion needs"):
        aws.validate_detached_outputs(strict_cfg, fn)
    # Plan also enforces the same rule offline.
    strict_fn = fn.with_options(backend_config={"aws": {"discard_outputs": False}})
    assert not strict_fn.plan("aws", detach=True)["ok"]

    # Durable remote output satisfies validation.
    durable_fn = fn.with_options(outputs=storage.output("s3://my-bucket/out"))
    assert aws.validate_detached_outputs(strict_cfg, durable_fn) is True

    # Self-finish hooks
    assert aws.build_ec2_self_finish_hook(replace(AWS_DETACH_CFG, on_finish="leave"), "i-1") is None
    stop_hook = aws.build_ec2_self_finish_hook(replace(AWS_DETACH_CFG, on_finish="stop"), "i-1")
    assert (
        stop_hook and "stop-instances" in stop_hook and "publication_unconfirmed" not in stop_hook
    )
    del_guarded = aws.build_ec2_self_finish_hook(strict_cfg, "i-1", required_outputs=("default",))
    assert (
        del_guarded
        and "terminate-instances" in del_guarded
        and "publication_unconfirmed" in del_guarded
    )
    del_discard = aws.build_ec2_self_finish_hook(AWS_DETACH_CFG, "i-1")
    assert (
        del_discard
        and "terminate-instances" in del_discard
        and "publication_unconfirmed" not in del_discard
    )

    # RunInstances sets instance-initiated-shutdown-behavior=terminate for detached discard delete.
    cmd = aws.build_run_instances_command(
        AWS_DETACH_CFG, fn, name="vm-1", instance_type="m6i.large", ami="ami-123", detached=True
    )
    assert "--instance-initiated-shutdown-behavior" in cmd
    assert cmd[cmd.index("--instance-initiated-shutdown-behavior") + 1] == "terminate"


def test_aws_detached_run_status_kill_and_reattach(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    app, fn = _make_sample_job(tmp_path)
    out = tmp_path / "out-aws"
    out.mkdir()

    # Dry-run detached prints detached message without calling teardown.
    dry_app = App("dry", aws_config=replace(AWS_DETACH_CFG, dry_run=True))
    dry_app.repo_root = tmp_path
    aws.run(dry_app, fn, [], {}, outputs_dir=str(out), detach=True)
    assert "detached mode: EC2 instance would handle" in capsys.readouterr().out

    # Max inactivity rejected for detached AWS.
    inact_app = App("inact", aws_config=replace(AWS_DETACH_CFG, max_inactivity_seconds=60))
    inact_app.repo_root = tmp_path
    with pytest.raises(ValueError, match="max_inactivity_seconds"):
        aws.run(inact_app, fn, [], {}, outputs_dir=str(out), detach=True)

    # Simulate a live detached AWS launch persisting launch state + manifest.
    def fake_run_on_vm(**kw):
        assert kw["detach"] is True
        assert kw["post_exit_hook"] is not None
        assert kw["record_launch"] is not None
        kw["manifest_extra"]["aws"]["instance_id"] = "i-0detach999"
        kw["manifest_extra"]["aws"]["zone"] = "us-east-1a"
        manifest = {
            "backend": "aws",
            "run_id": "run-aws-1",
            "target": "ubuntu@198.51.100.7",
            "detached": True,
            "aws": dict(kw["manifest_extra"]["aws"]),
            "remote_paths": {"meta": "~/runplz-runs/run-aws-1/out/.runplz"},
        }
        kw["record_launch"](out, manifest, SimpleNamespace(identity_file="/tmp/key.pem"))

    monkeypatch.setattr(aws, "run_on_provisioned_vm", fake_run_on_vm)
    submission = aws.run(app, fn, [], {}, outputs_dir=str(out), detach=True)
    assert submission["launch_state"] == "submitted"
    assert submission["aws"]["instance_id"] == "i-0detach999"

    loaded = aws.load_launch(out)
    assert loaded["run_id"] == "run-aws-1"
    assert aws.launch_ssh_options(out).identity_file == "/tmp/key.pem"

    # Mock describe-instances -> RUNNING, then TERMINATED, then NotFound
    ec2_state = {"name": "running", "not_found": False, "tampered": False}

    def fake_subproc(cmd, **kw):
        if cmd[:3] == ["aws", "ec2", "describe-instances"]:
            if ec2_state["not_found"]:
                return SimpleNamespace(
                    returncode=254, stdout="", stderr="InvalidInstanceID.NotFound"
                )
            tags = [
                {"Key": "runplz", "Value": "1"},
                {
                    "Key": "Name",
                    "Value": "other" if ec2_state["tampered"] else loaded["aws"]["name"],
                },
            ]
            payload = {
                "Reservations": [
                    {
                        "Instances": [
                            {
                                "InstanceId": "i-0detach999",
                                "State": {"Name": ec2_state["name"]},
                                "Tags": tags,
                            }
                        ]
                    }
                ]
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        if cmd[:3] == ["aws", "ec2", "terminate-instances"]:
            ec2_state["name"] = "terminated"
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        # SSH status probe
        return SimpleNamespace(
            returncode=0,
            stdout='---EVENTS---\n{"event":"remote_command_start","run_id":"run-aws-1","ts":"2026-01-01T00:00:00Z"}\n---LAST_HEARTBEAT---\n---END---\n',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_subproc)
    assert aws.instance_state(loaded["aws"]) == "RUNNING"

    # DetachedRun.poll() reports running when EC2 is RUNNING
    handle = reattach(out)
    polled = handle.poll()
    assert polled["state"] == "running" and polled["vm_state"] == "RUNNING"
    assert runs.status(outputs_dir=out, host_override=None, run_id_override=None) == 0

    # Kill terminates the instance cleanly
    assert runs.kill(outputs_dir=out, host_override=None, run_id_override=None) == 0
    assert ec2_state["name"] == "terminated"
    # Second kill is idempotent
    assert aws.kill(out) == 0

    # After termination, poll reports stopped and tail refuses dead VM
    polled_after = handle.poll()
    assert polled_after["state"] == "stopped" and polled_after["terminal"] is True
    with pytest.raises(RuntimeError, match="EC2 instance is TERMINATED"):
        runs.tail(outputs_dir=out, host_override=None, run_id_override=None, lines=10, follow=False)

    # Status after termination prints EC2 state cleanly
    assert aws.status(out) == 0
    assert "backend: aws" in capsys.readouterr().out

    # NotFound maps to DELETED
    ec2_state["not_found"] = True
    assert aws.instance_state(loaded["aws"]) == "DELETED"

    # Tampered tags refuse action
    ec2_state["not_found"] = False
    ec2_state["tampered"] = True
    with pytest.raises(RuntimeError, match="identity changed"):
        aws.instance_state(loaded["aws"])


# ---------------------------------------------------------------------------
# ControllerSpec, run_controller_command, plan_controller, launch_controller
# ---------------------------------------------------------------------------


def test_controller_spec_validation(tmp_path):
    _, fn = _make_sample_job(tmp_path)
    spec = ControllerSpec(
        name="nightly-sweep",
        command=("python3", "-c", "print('hi')"),
        env={"FOO": "bar"},
        kwargs={"x": 1},
        volumes={"/data": "vol-1"},
        log_uri=f"file://{tmp_path / 'logs'}",
    )
    assert spec.env_dict() == {"FOO": "bar"}
    assert spec.kwargs_dict() == {"x": 1}
    assert spec.volumes_dict() == {"/data": "vol-1"}

    fn_spec = ControllerSpec(name="fn-ctrl", function=fn)
    assert fn_spec.function is fn

    with pytest.raises(ValueError, match="ControllerSpec.name"):
        ControllerSpec(name="../bad", command=("echo", "hi"))
    with pytest.raises(ValueError, match="argv sequence"):
        ControllerSpec(name="ok", command="echo hi")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly one"):
        ControllerSpec(name="ok")
    with pytest.raises(ValueError, match="exactly one"):
        ControllerSpec(name="ok", command=("echo", "hi"), function=fn)
    with pytest.raises(ValueError, match="runplz.Function"):
        ControllerSpec(name="ok", function=lambda: None)
    with pytest.raises(ValueError, match="min_cpu"):
        ControllerSpec(name="ok", command=("echo", "hi"), min_cpu=0)
    with pytest.raises(ValueError, match="min_disk"):
        ControllerSpec(name="ok", command=("echo", "hi"), min_disk=-5)
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        ControllerSpec(name="ok", command=("echo", "hi"), max_runtime_seconds=0)
    with pytest.raises(ValueError, match="on_finish"):
        ControllerSpec(name="ok", command=("echo", "hi"), on_finish="destroy")
    with pytest.raises(ValueError, match="secrets"):
        ControllerSpec(name="ok", command=("echo", "hi"), secrets="SECRET")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Image"):
        ControllerSpec(name="ok", command=("echo", "hi"), image="python:3.11")  # type: ignore[arg-type]


def test_run_controller_command_streams_logs_status_and_handles_failure(tmp_path):
    store_dir = tmp_path / "durable-store"
    out_dir = tmp_path / "worker-out"
    log_uri = f"file://{store_dir}"

    # 1. Successful command with periodic sync
    result = run_controller_command(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; print('line-1', flush=True); "
                "time.sleep(0.12); print('line-2', file=sys.stderr, flush=True)"
            ),
        ],
        name="demo-ctrl",
        log_uri=log_uri,
        sync_interval_seconds=0.04,
        out_dir=out_dir,
    )
    assert result["state"] == "succeeded"
    assert result["exit_code"] == 0
    assert result["lines_written"] == 2
    assert (store_dir / CONTROLLER_LOG_FILENAME).read_text().splitlines() == ["line-1", "line-2"]
    remote_status = json.loads((store_dir / CONTROLLER_STATUS_FILENAME).read_text())
    assert remote_status["state"] == "succeeded" and remote_status["exit_code"] == 0

    # 2. Failing command still uploads final failure status + logs before raising
    fail_store = tmp_path / "fail-store"
    fail_out = tmp_path / "fail-out"
    with pytest.raises(RuntimeError, match="exited with code 7"):
        run_controller_command(
            [sys.executable, "-c", "print('boom', flush=True); raise SystemExit(7)"],
            name="fail-ctrl",
            log_uri=f"file://{fail_store}",
            out_dir=fail_out,
        )
    fail_status = json.loads((fail_store / CONTROLLER_STATUS_FILENAME).read_text())
    assert fail_status["state"] == "failed" and fail_status["exit_code"] == 7
    assert "boom" in (fail_store / CONTROLLER_LOG_FILENAME).read_text()

    # 3. SIGTERM forwards to child and records state="stopped"
    sig_store = tmp_path / "sig-store"
    sig_out = tmp_path / "sig-out"

    def send_sigterm():
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGTERM)

    killer = threading.Thread(target=send_sigterm, daemon=True)
    killer.start()
    with pytest.raises(RuntimeError, match="exited with code"):
        run_controller_command(
            [sys.executable, "-c", "import time; print('sleeping', flush=True); time.sleep(30)"],
            name="sig-ctrl",
            log_uri=f"file://{sig_store}",
            sync_interval_seconds=10.0,
            out_dir=sig_out,
        )
    killer.join(timeout=2.0)
    sig_status = json.loads((sig_store / CONTROLLER_STATUS_FILENAME).read_text())
    assert sig_status["state"] == "stopped"

    # 4. Non-strict sync swallows storage errors and returns False; strict raises
    assert (
        sync_controller_artifacts(None, {"state": "running"}, "unknown-scheme://bad", strict=False)
        is False
    )
    with pytest.raises(Exception):
        sync_controller_artifacts(None, {"state": "running"}, "unknown-scheme://bad", strict=True)


@pytest.mark.parametrize("backend", ["gcp", "aws", "slurm", "modal", "ssh", "local"])
def test_plan_controller_offline_across_backends(tmp_path, backend):
    app, _ = _make_sample_job(tmp_path)
    if backend == "ssh":
        app.bind("ssh", host="gpu.example.com")
    volumes = {"/out": "ctrl-vol"} if backend == "modal" else {}
    spec = ControllerSpec(
        name="multi-plan",
        command=("python3", "-m", "my_driver"),
        log_uri=f"file://{tmp_path / 'ctrl-logs'}",
        volumes=volumes,
    )
    plan = plan_controller(app, spec, backend=backend)
    assert plan["controller_name"] == "multi-plan"
    assert plan["backend"] == backend
    assert plan["worker_plan"]["backend"] == backend
    if backend in ("gcp", "aws", "slurm", "modal"):
        assert plan["detached"] is True
        assert plan["worker_plan"]["detached"] is True
    else:
        assert plan["detached"] is False
    if backend == "modal":
        assert plan["min_disk"] is None
    elif backend in ("gcp", "aws"):
        assert plan["min_disk"] == 40.0


def test_launch_controller_handle_lifecycle_and_post_teardown_status(tmp_path, monkeypatch):
    app, fn = _make_sample_job(tmp_path)
    log_store = tmp_path / "durable-ctrl"
    out_dir = tmp_path / "ctrl-out"
    log_uri = f"file://{log_store}"

    # 1. Command-based launch on GCP (detached), mocked dispatch
    dispatched: list[dict] = []

    def fake_gcp_run(ctrl_app, ctrl_fn, args, kwargs, **call_kwargs):
        dispatched.append(
            {
                "app_name": ctrl_app.name,
                "fn_name": ctrl_fn.name,
                "args": args,
                "kwargs": kwargs,
                "detach": call_kwargs.get("detach"),
                "repo_root": ctrl_app.repo_root,
                "discard_outputs": ctrl_app.gcp_config.discard_outputs,
            }
        )
        return {"run_id": "gcp-ctrl-001", "backend": "gcp", "launch_state": "submitted"}

    from runplz.backends import gcp

    monkeypatch.setattr(gcp, "run", fake_gcp_run)
    spec = ControllerSpec(
        name="sweep-driver",
        command=("python3", "-m", "driver", "--epochs", "5"),
        log_uri=log_uri,
        log_sync_interval_seconds=15.0,
    )
    handle = launch_controller(app, spec, backend="gcp", outputs_dir=out_dir)
    assert handle.name == "sweep-driver"
    assert handle.backend == "gcp"
    assert handle.run_id == "gcp-ctrl-001"
    assert handle.detached is True
    assert dispatched[0]["detach"] is True
    assert dispatched[0]["discard_outputs"] is True
    assert dispatched[0]["args"] == [["python3", "-m", "driver", "--epochs", "5"], "sweep-driver"]
    # Staging directory was cleaned up after launch
    assert not dispatched[0]["repo_root"].exists()

    # Handle persisted and reloads cleanly
    loaded = ControllerHandle.load(out_dir)
    assert loaded.to_dict() == handle.to_dict()
    assert ControllerHandle.from_json(handle.to_json()).name == "sweep-driver"

    with pytest.raises(ManifestNotFound):
        ControllerHandle.load(tmp_path / "missing-dir")

    # Initial status from launch is "launching"
    st = loaded.status()
    assert st["state"] == "launching" and st["terminal"] is False

    # Simulate remote controller writing logs and succeeding, then VM being deleted!
    (log_store / CONTROLLER_LOG_FILENAME).write_text("step 1\nstep 2\ndone\n", encoding="utf-8")
    (log_store / CONTROLLER_STATUS_FILENAME).write_text(
        json.dumps({"state": "succeeded", "exit_code": 0, "lines_written": 3}),
        encoding="utf-8",
    )
    final_status = loaded.status()
    assert final_status["state"] == "succeeded"
    assert final_status["terminal"] is True
    assert final_status["exit_code"] == 0
    assert loaded.read_log(tail_lines=2) == "step 2\ndone\n"

    buf = io.StringIO()
    assert loaded.tail(lines=2, follow=True, poll_interval_s=0.01, stream=buf) == 0
    assert buf.getvalue() == "step 2\ndone\n"

    waited = loaded.wait(poll_interval_s=0.01, timeout_s=5.0)
    assert waited["state"] == "succeeded"

    # Wait on failed status raises RuntimeError (unless raise_on_error=False)
    (log_store / CONTROLLER_STATUS_FILENAME).write_text(
        json.dumps({"state": "failed", "exit_code": 2}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="state='failed'"):
        loaded.wait(poll_interval_s=0.01, timeout_s=1.0)
    assert (
        loaded.wait(poll_interval_s=0.01, timeout_s=1.0, raise_on_error=False)["state"] == "failed"
    )

    # Wait timeout on non-terminal status
    (log_store / CONTROLLER_STATUS_FILENAME).write_text(
        json.dumps({"state": "running", "exit_code": None}), encoding="utf-8"
    )
    with pytest.raises(TimeoutError, match="Timed out"):
        loaded.wait(poll_interval_s=0.01, timeout_s=0.03)

    # 2. Function-based launch on AWS + stage_repo=True command launch + dry_run
    aws_calls: list[dict] = []

    def fake_aws_run(ctrl_app, ctrl_fn, args, kwargs, **call_kwargs):
        aws_calls.append({"fn": ctrl_fn.name, "args": args, "kwargs": kwargs})
        return {"run_id": "aws-ctrl-002", "backend": "aws"}

    monkeypatch.setattr(aws, "run", fake_aws_run)
    fn_handle = launch_controller(
        app,
        ControllerSpec(name="fn-driver", function=fn, args=(42,), log_uri=log_uri),
        backend="aws",
        outputs_dir=tmp_path / "fn-out",
    )
    assert fn_handle.run_id == "aws-ctrl-002"
    assert aws_calls[0]["fn"] == "driver" and aws_calls[0]["args"] == [42]

    # stage_repo=True creates and cleans up temporary entry script in repo_root
    before_files = set(tmp_path.iterdir())
    launch_controller(
        app,
        ControllerSpec(
            name="repo-driver", command=("echo", "ok"), stage_repo=True, log_uri=log_uri
        ),
        backend="aws",
        outputs_dir=tmp_path / "repo-out",
    )
    after_files = set(tmp_path.iterdir()) - {tmp_path / "repo-out"}
    assert after_files == before_files

    # dry_run launch does not write controller.json
    dry_out = tmp_path / "dry-ctrl"
    dry_handle = launch_controller(
        app,
        ControllerSpec(name="dry-driver", command=("echo", "ok"), dry_run=True),
        backend="aws",
        outputs_dir=dry_out,
    )
    assert not (dry_out / ".runplz" / "controller.json").exists()
    assert dry_handle.backend == "aws"


def test_controller_edge_cases_and_extra_backends(tmp_path, monkeypatch):
    app, fn = _make_sample_job(tmp_path)

    # Plan for colab, cloudflare, brev exercises backend on_finish/config adapters
    for backend, extra in (
        ("colab", {}),
        ("cloudflare", {"volumes": {"/out": "cf-bucket"}}),
        ("brev", {}),
    ):
        plan = plan_controller(
            app,
            ControllerSpec(name="extra-ctrl", command=("echo", "hi"), **extra),
            backend=backend,
        )
        assert plan["backend"] == backend

    # Missing backend or missing gcp_config raises clear ValueError
    bare_app = App("bare")
    with pytest.raises(ValueError, match="Specify backend"):
        plan_controller(bare_app, ControllerSpec(name="x", command=("echo", "hi")))
    with pytest.raises(ValueError, match="requires App"):
        plan_controller(bare_app, ControllerSpec(name="x", command=("echo", "hi")), backend="gcp")
    with pytest.raises(ValueError, match="Expected a ControllerSpec"):
        plan_controller(app, "not-a-spec", backend="local")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected a ControllerSpec"):
        launch_controller(app, "not-a-spec", backend="local")  # type: ignore[arg-type]

    # Validation edge cases on ControllerSpec
    with pytest.raises(ValueError, match="non-empty strings"):
        ControllerSpec(name="ok", command=("",))
    with pytest.raises(ValueError, match="pairs"):
        ControllerSpec(name="ok", command=("echo",), env=("bad",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="keys must be non-empty"):
        ControllerSpec(name="ok", command=("echo",), env={"": "v"})
    with pytest.raises(ValueError, match="must be a string"):
        ControllerSpec(name="ok", command=("echo",), env={"K": 123})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="log_uri"):
        ControllerSpec(name="ok", command=("echo",), log_uri="   ")
    with pytest.raises(ValueError, match="stage_repo"):
        ControllerSpec(name="ok", command=("echo",), stage_repo="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dry_run"):
        ControllerSpec(name="ok", command=("echo",), dry_run="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty command"):
        run_controller_command([], name="empty")

    # ControllerHandle local log/status fallback, tail(), kill(), wait() validation
    local_out = tmp_path / "local-handle"
    local_out.mkdir()
    handle = ControllerHandle(name="loc", backend="local", outputs_dir=local_out)
    assert handle.status()["state"] == "unknown"
    assert handle.read_log() == ""
    (local_out / CONTROLLER_LOG_FILENAME).write_text("a\nb\nc\n", encoding="utf-8")
    (local_out / CONTROLLER_STATUS_FILENAME).write_text(
        json.dumps({"state": "running", "exit_code": None}), encoding="utf-8"
    )
    assert handle.status()["state"] == "running"
    assert handle.read_log(tail_lines=0) == ""
    assert handle.read_log(tail_lines=2) == "b\nc\n"
    buf = io.StringIO()
    assert handle.tail(lines=2, follow=False, stream=buf) == 0
    assert buf.getvalue() == "b\nc\n"

    # Invalid handle data & negative wait arguments
    with pytest.raises(ValueError, match="Invalid controller handle"):
        ControllerHandle.from_dict({})
    with pytest.raises(ValueError, match="poll_interval_s"):
        handle.wait(poll_interval_s=-1)
    with pytest.raises(ValueError, match="timeout_s"):
        handle.wait(timeout_s=-1)

    # Delegated tail and kill when no local log / log_uri exists
    no_log_out = tmp_path / "ssh-handle"
    no_log_out.mkdir()
    ssh_handle = ControllerHandle(name="ssh-c", backend="ssh", outputs_dir=no_log_out)
    monkeypatch.setattr(runs, "tail", lambda **kw: 0)
    assert ssh_handle.tail(lines=10) == 0
    monkeypatch.setattr(
        "runplz.controller.reattach",
        lambda _p: SimpleNamespace(
            poll=lambda: {"state": "running", "terminal": False, "exit_code": None, "detail": "ok"},
            kill=lambda timeout_s=10: 0,
        ),
    )
    assert ssh_handle.status()["state"] == "running"
    assert ssh_handle.kill() == 0

    # Extra coverage: extra_env/cwd in run_controller_command, follow chunk streaming,
    # corrupted local status fallback, default outputs_dir + manifest run_id fallback,
    # and GCP detached on_finish="leave".
    env_out = tmp_path / "env-out"
    res = run_controller_command(
        [sys.executable, "-c", "import os; print(os.environ['CUSTOM_X'], os.getcwd())"],
        name="env-ctrl",
        out_dir=env_out,
        extra_env={"CUSTOM_X": "hello-env"},
        cwd=tmp_path,
    )
    assert res["state"] == "succeeded"
    assert "hello-env" in (env_out / CONTROLLER_LOG_FILENAME).read_text()

    # Follow mode streams appended bytes before becoming terminal
    grow_store = tmp_path / "grow-store"
    grow_store.mkdir()
    (grow_store / CONTROLLER_LOG_FILENAME).write_text("first\n", encoding="utf-8")
    (grow_store / CONTROLLER_STATUS_FILENAME).write_text(
        json.dumps({"state": "running"}), encoding="utf-8"
    )
    grow_out = tmp_path / "grow-out"
    grow_out.mkdir()
    grow_handle = ControllerHandle(
        name="grow", backend="gcp", outputs_dir=grow_out, log_uri=f"file://{grow_store}"
    )

    def append_and_finish():
        time.sleep(0.05)
        (grow_store / CONTROLLER_LOG_FILENAME).write_text("first\nsecond\n", encoding="utf-8")
        (grow_store / CONTROLLER_STATUS_FILENAME).write_text(
            json.dumps({"state": "succeeded", "exit_code": 0}), encoding="utf-8"
        )

    t = threading.Thread(target=append_and_finish, daemon=True)
    t.start()
    grow_buf = io.StringIO()
    assert grow_handle.tail(lines=10, follow=True, poll_interval_s=0.02, stream=grow_buf) == 0
    t.join(timeout=2.0)
    assert grow_buf.getvalue() == "first\nsecond\n"

    # Malformed local status.json falls back cleanly to None/unknown
    corrupt_out = tmp_path / "corrupt-out"
    corrupt_out.mkdir()
    (corrupt_out / CONTROLLER_STATUS_FILENAME).write_text("{not-json", encoding="utf-8")
    corrupt_h = ControllerHandle(
        name="corrupt",
        backend="local",
        outputs_dir=corrupt_out,
        log_uri=f"file://{tmp_path / 'does-not-exist'}",
    )
    assert corrupt_h.read_remote_status() is None
    assert corrupt_h.read_log() == ""

    # Default outputs_dir=None + manifest run_id recovery + GCP on_finish="leave"
    from runplz.backends import gcp

    def fake_gcp_leave(ctrl_app, ctrl_fn, args, kwargs, **call_kwargs):
        out_p = Path(call_kwargs["outputs_dir"])
        meta = out_p / ".runplz"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "run.json").write_text(json.dumps({"run_id": "manifest-run-42"}), encoding="utf-8")
        return None

    monkeypatch.setattr(gcp, "run", fake_gcp_leave)
    leave_handle = launch_controller(
        app,
        ControllerSpec(name="leave-ctrl", command=("echo", "ok"), on_finish="leave"),
        backend="gcp",
    )
    assert leave_handle.run_id == "manifest-run-42"
    assert leave_handle.outputs_dir == (tmp_path / ".runplz-controllers" / "leave-ctrl").resolve()
