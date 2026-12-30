"""Regression tests for GCE dead-boot detection and confirmed-delete recovery (#465)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runplz import App, FlexStart, GcpConfig, Image, WorkerBootError, monitor
from runplz.backends import gcp, provisioning, ssh_common

CFG = GcpConfig(project="proj", zone="us-central1-b", no_address=True, iap_tunnel=False)


def _ok_proc(cmd, stdout="", stderr=""):
    return subprocess.CompletedProcess(cmd, 0, stdout, stderr)


def _err_proc(cmd, stderr="", stdout="", rc=1):
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


def test_is_serial_console_silent_distinguishes_silent_active_and_unknown(monkeypatch):
    # Explicit 0-byte serial output -> True.
    monkeypatch.setattr(
        gcp.subprocess,
        "run",
        lambda cmd, **kw: _ok_proc(cmd, stdout=json.dumps({"contents": "", "next": 0})),
    )
    assert gcp.is_serial_console_silent(CFG, "vm-dark") is True

    # Active boot console bytes -> False.
    monkeypatch.setattr(
        gcp.subprocess,
        "run",
        lambda cmd, **kw: _ok_proc(cmd, stdout=json.dumps({"contents": "UEFI boot\n", "next": 10})),
    )
    assert gcp.is_serial_console_silent(CFG, "vm-booting") is False

    # Non-zero next offset even with empty slice -> False.
    monkeypatch.setattr(
        gcp.subprocess,
        "run",
        lambda cmd, **kw: _ok_proc(cmd, stdout=json.dumps({"contents": "", "next": 256})),
    )
    assert gcp.is_serial_console_silent(CFG, "vm-offset") is False

    # Failed CLI observation / invalid JSON / timeout -> None (never falsely declare dead boot).
    monkeypatch.setattr(gcp.subprocess, "run", lambda cmd, **kw: _err_proc(cmd, stderr="denied"))
    assert gcp.is_serial_console_silent(CFG, "vm-denied") is None

    monkeypatch.setattr(gcp.subprocess, "run", lambda cmd, **kw: _ok_proc(cmd, stdout="not-json"))
    assert gcp.is_serial_console_silent(CFG, "vm-badjson") is None

    def _timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(gcp.subprocess, "run", _timeout)
    assert gcp.is_serial_console_silent(CFG, "vm-timeout") is None


def test_resolve_private_ssh_aborts_early_on_confirmed_silent_serial_console(monkeypatch):
    clock = [0.0]
    ssh_attempts = 0
    serial_probes = 0

    def fake_run(cmd, **kw):
        nonlocal ssh_attempts
        ssh_attempts += 1
        clock[0] += float(kw["timeout"])
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    def fake_serial(cfg, name, *, timeout=20):
        nonlocal serial_probes
        serial_probes += 1
        return True

    def fake_sleep(delay):
        clock[0] += delay

    monkeypatch.setattr(provisioning.subprocess, "run", fake_run)
    monkeypatch.setattr(provisioning.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provisioning.time, "sleep", fake_sleep)
    monkeypatch.setattr(gcp, "is_serial_console_silent", fake_serial)

    with pytest.raises(WorkerBootError) as exc_info:
        gcp.resolve_private_ssh(replace(CFG, ssh_ready_wait_seconds=1800), "vm-dark")

    assert exc_info.value.reason == "dead_boot_silent_serial"
    assert exc_info.value.worker_released is False
    assert serial_probes == 1
    # Aborted right at >=120s (3 x 45s timeouts), not after 1800s / 40 attempts.
    assert ssh_attempts == 3
    assert clock[0] < 180.0


def test_resolve_private_ssh_continues_waiting_when_serial_output_present_or_probe_unknown(
    monkeypatch,
):
    for serial_answer in (False, None):
        clock = [0.0]
        ssh_attempts = 0
        serial_probes = 0

        def fake_run(cmd, **kw):
            nonlocal ssh_attempts
            if "--dry-run" in cmd:
                return _ok_proc(cmd, stdout="ssh -i /keys/k alice@10.0.0.5\n")
            ssh_attempts += 1
            if ssh_attempts <= 3:
                clock[0] += 50.0
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return _ok_proc(cmd)

        def fake_serial(cfg, name, *, timeout=20, _ans=serial_answer):
            nonlocal serial_probes
            serial_probes += 1
            return _ans

        monkeypatch.setattr(provisioning.subprocess, "run", fake_run)
        monkeypatch.setattr(provisioning.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(
            provisioning.time, "sleep", lambda d: clock.__setitem__(0, clock[0] + d)
        )
        monkeypatch.setattr(gcp, "is_serial_console_silent", fake_serial)

        target, opts = gcp.resolve_private_ssh(replace(CFG, ssh_ready_wait_seconds=600), "vm-slow")
        assert target == "alice@10.0.0.5"
        assert opts.identity_file == "/keys/k"
        assert ssh_attempts == 4
        assert serial_probes == 1


@pytest.mark.parametrize(
    "stderr",
    [
        "ERROR: (gcloud.compute.ssh) Permission denied",
        "ERROR: (gcloud.compute.ssh) [/usr/bin/ssh-keygen] exited with return code [1].",
        "ERROR: (gcloud.compute.ssh) Could not fetch resource: instances/box was not found",
    ],
)
def test_resolve_private_ssh_keeps_non_boot_errors_as_plain_cloud_cli_error(monkeypatch, stderr):
    monkeypatch.setattr(provisioning.subprocess, "run", lambda cmd, **kw: _err_proc(cmd, stderr))
    monkeypatch.setattr(provisioning.time, "sleep", lambda _: pytest.fail("should not retry"))
    with pytest.raises(provisioning.CloudCliError) as exc_info:
        gcp.resolve_private_ssh(CFG, "box")
    assert not isinstance(exc_info.value, WorkerBootError)


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """Use the real allocation and release paths, including both ownership reads."""
    cfg = replace(CFG, fallback_zones=("us-central1-c",), dns_fallback_nameservers=())
    app = App("boot", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"), gpu="T4", min_cpu=4)
    def job():
        pass

    script = tmp_path / "job.py"
    script.touch()
    job.module_file = str(script)
    app.bind("gcp", repo_root=tmp_path)
    provider = SimpleNamespace(
        app=app,
        job=job,
        creates=[],
        deletes=[],
        stops=[],
        live={},
        reads=[],
        after_create=None,
        before_read=None,
        stuck=False,
        missing_error=None,
        include_id=True,
    )

    def run(cmd, **kwargs):
        assert cmd[:3] == ["gcloud", "compute", "instances"]
        verb, name = cmd[3:5]
        zone = next(x.split("=")[1] for x in cmd if x.startswith("--zone="))
        assert "--project=proj" in cmd
        key = zone, name
        if verb == "create":
            assert not provider.live
            provider.creates.append(key)
            launch = next(x for x in cmd if x.startswith("--labels=")).split("=")[-1]
            vm = dict(
                name=name,
                id=str(100 + len(provider.creates)),
                status="RUNNING",
                labels={"runplz": "1", "runplz-launch": launch},
            )
            provider.live[key] = vm
            if provider.after_create:
                provider.after_create(vm)
            if "--async" in cmd:
                op = dict(
                    name="operation-" + vm["id"],
                    status="DONE",
                    operationType="insert",
                    targetLink=f"/projects/proj/zones/{zone}/instances/{name}",
                )
                if provider.include_id:
                    op["targetId"] = vm["id"]
                return _ok_proc(cmd, json.dumps([op]))
            return _ok_proc(cmd, json.dumps([vm] if provider.include_id else []))
        if verb == "describe":
            provider.reads.append(kwargs["timeout"])
            if key not in provider.live:
                return _err_proc(
                    cmd,
                    provider.missing_error
                    or f"The resource 'zones/{zone}/instances/{name}' was not found",
                )
            vm = provider.live[key].copy()
            if provider.before_read:
                provider.before_read(vm, cmd, kwargs["timeout"])
            return _ok_proc(cmd, json.dumps(vm))
        if verb == "delete":
            provider.deletes.append(key)
            if not provider.stuck:
                del provider.live[key]
        elif verb == "stop":
            provider.stops.append(key)
            provider.live[key]["status"] = "TERMINATED"
        else:
            pytest.fail(cmd)
        return _ok_proc(cmd)

    monkeypatch.setattr(gcp.subprocess, "run", run)
    monkeypatch.setattr(gcp, "resolve_private_ssh", Mock(return_value=("user@box", None)))
    for method in ("wait_until_ssh_reachable", "ensure_docker", "ssh_exec", "dispatch_to_target"):
        monkeypatch.setattr(ssh_common, method, Mock())
    return provider


def dead_boot():
    return WorkerBootError("dead boot", reason="dead_boot_silent_serial")


@pytest.mark.parametrize("flex", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_replacement_has_its_own_identity(cloud, flex, warm):
    cloud.include_id = warm  # Without an insert ID the describe must pin the fresh VM.
    if flex:
        cloud.app.gcp_config = replace(
            CFG, flex_start=FlexStart(90, 900), dns_fallback_nameservers=()
        )
    gcp.resolve_private_ssh.side_effect = [dead_boot(), ("user@replacement", None)]
    if warm:
        with cloud.app.reuse_workers(lifetime_seconds=900, idle_seconds=30) as pool:
            assert pool.warm(cloud.job).result(timeout=5)
            assert cloud.deletes == cloud.creates[:1]
            assert list(cloud.live.values())[0]["id"] == "102"
            ssh_common.dispatch_to_target.assert_not_called()
    else:
        gcp.run(cloud.app, cloud.job, [], {})
        ssh_common.dispatch_to_target.assert_called_once()
        dispatch = ssh_common.dispatch_to_target.call_args.kwargs
        assert dispatch["target"] == "user@replacement"
        assert dispatch["manifest_extra"]["gcp"]["instance_id"] == "102"
    first, second = cloud.creates
    assert first[1] != second[1]
    assert first[0] == CFG.zone and second[0] == (CFG.zone if flex else "us-central1-c")
    assert cloud.deletes == cloud.creates and not cloud.live


@pytest.mark.parametrize(
    "mode", ["stuck", "foreign", "leave", "stop", "missing-project", "exhausted"]
)
def test_dead_boot_replacement_requires_confirmed_safe_deletion(cloud, mode):
    if mode in ("leave", "stop"):
        cloud.app.gcp_config = replace(CFG, on_finish=mode)
    if mode == "missing-project":
        cloud.missing_error = "Project was not found"
    cloud.stuck = mode == "stuck"

    def fail_ssh(cfg, name):
        if mode == "foreign":
            cloud.live[cfg.zone, name]["id"] = "999"
        raise dead_boot()

    gcp.resolve_private_ssh.side_effect = fail_ssh
    with pytest.raises(WorkerBootError) as exc:
        gcp.run(cloud.app, cloud.job, [], {})
    assert exc.value.worker_released == (mode == "exhausted")
    assert exc.value.reason == "dead_boot_silent_serial"
    assert len(cloud.creates) == (1 + gcp.MAX_DEAD_BOOT_REPLACEMENTS if mode == "exhausted" else 1)
    assert cloud.deletes == ([] if mode in ("leave", "stop", "foreign") else cloud.creates)
    assert cloud.stops == (cloud.creates if mode == "stop" else [])
    ssh_common.dispatch_to_target.assert_not_called()


@pytest.mark.parametrize("mode", ["normal", "spot", "flex"])
@pytest.mark.parametrize("failure", ["lost", "incomplete", "changed-id", "foreign", "timeout"])
def test_failed_ownership_reconciles_only_the_original_vm(
    cloud, monkeypatch, capsys, mode, failure
):
    cloud.app.gcp_config = replace(
        CFG, spot=mode == "spot", flex_start=FlexStart(90, 900) if mode == "flex" else None
    )
    sleeps = []
    monkeypatch.setattr(provisioning.time, "sleep", sleeps.append)

    def after_create(vm):
        if failure == "lost":
            raise subprocess.TimeoutExpired("gcloud", 900)

    def before_read(vm, cmd, timeout):
        if failure == "changed-id":
            vm["id"] = "999"
        elif failure == "foreign":
            vm["labels"]["runplz-launch"] = "different"
        elif failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        elif failure == "incomplete" and len(cloud.reads) == 1:
            vm.pop("labels")
        elif failure == "lost" and len(cloud.reads) == 1:
            raise OSError("lost response")

    cloud.after_create = after_create
    cloud.before_read = before_read
    with cloud.app.reuse_workers(lifetime_seconds=900, idle_seconds=30) as pool:
        with pytest.raises(provisioning.ProvisioningError):
            pool.warm(cloud.job).result(timeout=5)
        assert not pool.outputs
    assert len(cloud.creates) == 1
    gcp.resolve_private_ssh.assert_not_called()
    ssh_common.dispatch_to_target.assert_not_called()
    if failure in ("lost", "incomplete"):
        assert cloud.deletes == cloud.creates and not cloud.live
    else:
        assert not cloud.deletes and not cloud.stops and cloud.live
        assert "might still be billing" in capsys.readouterr().err
    if failure == "timeout":
        assert sum(cloud.reads) + sum(sleeps) <= 45


@pytest.mark.parametrize("requested", [60, 1800])
def test_prewarm_ssh_shares_one_short_budget_and_releases_the_lease(cloud, monkeypatch, requested):
    cloud.app.gcp_config = replace(
        CFG, ssh_ready_wait_seconds=requested, dns_fallback_nameservers=()
    )
    clock = [0]
    monkeypatch.setattr(gcp, "monotonic", lambda: clock[0])

    def authorize(cfg, name):
        assert cfg.ssh_ready_wait_seconds == min(requested, 180)
        clock[0] += 32
        return "user@replacement", None

    gcp.resolve_private_ssh.side_effect = authorize
    ssh_common.wait_until_ssh_reachable.side_effect = [RuntimeError("SSH failed"), None]
    with cloud.app.reuse_workers(lifetime_seconds=900, idle_seconds=30) as pool:
        with pytest.raises(RuntimeError, match="SSH failed"):
            pool.warm(cloud.job).result(timeout=5)
        assert cloud.deletes == cloud.creates and not cloud.live
        assert (
            ssh_common.wait_until_ssh_reachable.call_args.kwargs["max_wait_s"]
            == min(requested, 180) - 32
        )
        assert pool.warm(cloud.job).result(timeout=5)
    assert len(cloud.creates) == 2 and cloud.deletes == cloud.creates


@pytest.mark.parametrize("foreign", [False, True])
def test_teardown_retries_unreadable_identity_without_losing_the_pin(cloud, foreign):
    def before_read(vm, cmd, timeout):
        if len(cloud.reads) == 2:
            raise subprocess.TimeoutExpired(cmd, timeout)
        if foreign and len(cloud.reads) > 2:
            vm["id"] = "999"

    cloud.before_read = before_read
    gcp.run(cloud.app, cloud.job, [], {})
    assert cloud.deletes == ([] if foreign else cloud.creates)
    ssh_common.dispatch_to_target.assert_called_once()


@pytest.mark.parametrize("stuck", [False, True])
def test_group_replay_separates_replacement_from_previous_release(cloud, stuck):
    cloud.stuck = stuck
    gcp.resolve_private_ssh.side_effect = [dead_boot(), ("user@replacement", None)]
    future = cloud.job.spawn()
    error = future.exception(timeout=5)
    events = future.events()
    if stuck:
        assert isinstance(error, WorkerBootError)
        assert monitor.replay(events)["jobs"][0]["teardown"] == "failed"
    else:
        assert error is None
        allocations = [
            i
            for i, event in enumerate(events)
            if event["allocation"] == "allocated" and event["teardown"] == "unknown"
        ]
        assert len(allocations) == 2
        assert monitor.replay(events[: allocations[1] + 1])["known_allocated_gpus"] == 1
        assert monitor.replay(events)["known_allocated_gpus"] == 0
