"""Regression tests for GCE dead-boot detection and confirmed-delete recovery (#465)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace

import pytest

from runplz import App, GcpConfig, Image, WorkerBootError
from runplz.backends import gcp, provisioning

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


def _make_app(tmp_path, **gcp_overrides):
    defaults = {
        "project": "proj",
        "zone": "us-central1-b",
        "fallback_zones": ("us-central1-c",),
        "no_address": True,
        "iap_tunnel": False,
        "on_finish": "delete",
        "ssh_ready_wait_seconds": 300,
    }
    defaults.update(gcp_overrides)
    cfg = GcpConfig(**defaults)
    app = App("deadboot-test", gcp_config=cfg)

    @app.function(image=Image.from_registry("ubuntu:24.04"), min_cpu=4)
    def noop():
        return "ok"

    return app, noop


def test_allocate_replaces_confirmed_deleted_dead_boot_vm_in_fallback_zone(tmp_path, monkeypatch):
    app, fn = _make_app(tmp_path)
    created_calls: list[tuple[str, str]] = []
    deleted_names: list[str] = []
    ssh_calls: list[tuple[str, str]] = []
    dispatched: list[str] = []

    def fake_run_cli(cmd, **kw):
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            inst = cmd[4]
            zone = next(tok.split("=", 1)[1] for tok in cmd if tok.startswith("--zone="))
            created_calls.append((inst, zone))
            return _ok_proc(cmd, stdout="{}")
        return _ok_proc(cmd, stdout="{}")

    def fake_resolve_ssh(cfg, name):
        ssh_calls.append((name, cfg.zone))
        if len(ssh_calls) == 1:
            raise WorkerBootError(
                f"instance {name} produced 0 bytes on serial port 1",
                worker_released=False,
                reason="dead_boot_silent_serial",
            )
        return (f"user@{name}", None)

    def fake_apply_on_finish(cfg, name, *, local_ssd=False):
        deleted_names.append((name, cfg.on_finish))
        return True

    def fake_run_on_vm(*, provision, teardown, **kw):
        try:
            target, _ = provision()
            dispatched.append(target)
        finally:
            teardown()

    monkeypatch.setattr(gcp, "run_cli", fake_run_cli)
    monkeypatch.setattr(gcp, "_owned", lambda meta, lid: None)
    monkeypatch.setattr(gcp, "resolve_private_ssh", fake_resolve_ssh)
    monkeypatch.setattr(gcp, "apply_on_finish", fake_apply_on_finish)
    monkeypatch.setattr(gcp, "instance_state", lambda meta: "DELETED")
    monkeypatch.setattr(gcp, "run_on_provisioned_vm", fake_run_on_vm)

    gcp.run(app, fn, [], {})

    assert len(created_calls) == 2
    # Dead VM #1 in us-central1-b was deleted; VM #2 launched fresh in us-central1-c.
    assert created_calls[0][1] == "us-central1-b"
    assert created_calls[1][1] == "us-central1-c"
    assert created_calls[0][0] != created_calls[1][0]
    assert deleted_names == [(created_calls[0][0], "delete")]
    assert dispatched == [f"user@{created_calls[1][0]}"]


def test_allocate_refuses_replacement_when_dead_boot_cleanup_unconfirmed(tmp_path, monkeypatch):
    app, fn = _make_app(tmp_path)
    created_calls: list[str] = []

    def fake_run_cli(cmd, **kw):
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            created_calls.append(cmd[4])
        return _ok_proc(cmd, stdout="{}")

    def fake_resolve_ssh(cfg, name):
        raise WorkerBootError("dead boot", worker_released=False, reason="dead_boot_silent_serial")

    def fake_run_on_vm(*, provision, teardown, **kw):
        try:
            provision()
        finally:
            teardown()

    monkeypatch.setattr(gcp, "run_cli", fake_run_cli)
    monkeypatch.setattr(gcp, "_owned", lambda meta, lid: None)
    monkeypatch.setattr(gcp, "resolve_private_ssh", fake_resolve_ssh)
    monkeypatch.setattr(gcp, "apply_on_finish", lambda cfg, name, *, local_ssd=False: True)
    # Delete succeeded nominally, but state verification still reports RUNNING -> refuse 2nd VM!
    monkeypatch.setattr(gcp, "instance_state", lambda meta: "RUNNING")
    monkeypatch.setattr(gcp, "run_on_provisioned_vm", fake_run_on_vm)

    with pytest.raises(WorkerBootError) as exc_info:
        gcp.run(app, fn, [], {})

    assert exc_info.value.worker_released is False
    assert len(created_calls) == 1


def test_allocate_caps_dead_boot_replacements_and_reports_worker_released_true(
    tmp_path, monkeypatch
):
    app, fn = _make_app(tmp_path)
    created_calls: list[str] = []
    deleted_names: list[str] = []

    def fake_run_cli(cmd, **kw):
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            created_calls.append(cmd[4])
        return _ok_proc(cmd, stdout="{}")

    def fake_resolve_ssh(cfg, name):
        raise WorkerBootError("dead boot", worker_released=False, reason="dead_boot_silent_serial")

    def fake_apply_on_finish(cfg, name, *, local_ssd=False):
        deleted_names.append(name)
        return True

    def fake_run_on_vm(*, provision, teardown, **kw):
        try:
            provision()
        finally:
            teardown()

    monkeypatch.setattr(gcp, "run_cli", fake_run_cli)
    monkeypatch.setattr(gcp, "_owned", lambda meta, lid: None)
    monkeypatch.setattr(gcp, "resolve_private_ssh", fake_resolve_ssh)
    monkeypatch.setattr(gcp, "apply_on_finish", fake_apply_on_finish)
    monkeypatch.setattr(gcp, "instance_state", lambda meta: "DELETED")
    monkeypatch.setattr(gcp, "run_on_provisioned_vm", fake_run_on_vm)

    with pytest.raises(WorkerBootError) as exc_info:
        gcp.run(app, fn, [], {})

    assert exc_info.value.worker_released is True
    assert exc_info.value.reason == "dead_boot_silent_serial"
    # At most 1 replacement (2 total VM boots) and both confirmed deleted.
    assert len(created_calls) == 1 + gcp.MAX_DEAD_BOOT_REPLACEMENTS
    assert deleted_names == created_calls


def test_allocate_honors_on_finish_leave_without_replacing_dead_boot_vm(tmp_path, monkeypatch):
    app, fn = _make_app(tmp_path, on_finish="leave")
    created_calls: list[str] = []
    deleted_names: list[str] = []

    def fake_run_cli(cmd, **kw):
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            created_calls.append(cmd[4])
        return _ok_proc(cmd, stdout="{}")

    def fake_run_on_vm(*, provision, teardown, **kw):
        try:
            provision()
        finally:
            teardown()

    monkeypatch.setattr(gcp, "run_cli", fake_run_cli)
    monkeypatch.setattr(gcp, "_owned", lambda meta, lid: None)
    monkeypatch.setattr(
        gcp,
        "resolve_private_ssh",
        lambda cfg, name: (_ for _ in ()).throw(
            WorkerBootError("dead boot", worker_released=False, reason="dead_boot_silent_serial")
        ),
    )
    monkeypatch.setattr(
        gcp,
        "apply_on_finish",
        lambda cfg, name, *, local_ssd=False: deleted_names.append((name, cfg.on_finish)) or True,
    )
    monkeypatch.setattr(gcp, "run_on_provisioned_vm", fake_run_on_vm)

    with pytest.raises(WorkerBootError) as exc_info:
        gcp.run(app, fn, [], {})

    assert exc_info.value.worker_released is False
    assert len(created_calls) == 1
    assert all(action == "leave" for _, action in deleted_names)
