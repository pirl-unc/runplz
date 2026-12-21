"""Concurrent GCE workers share gcloud's key files and OS Login account."""

import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from runplz import GcpConfig
from runplz.backends import gcp, provisioning

CFG = GcpConfig(project="proj", zone="us-east1-b", no_address=True)
CONFLICT = (
    "ERROR: (gcloud.compute.ssh) Users instance [user:importSshPublicKey] is the "
    "subject of a conflict: Multiple concurrent mutations were attempted. "
    "Please retry the request."
)
KEYGEN = "ERROR: (gcloud.compute.ssh) [/usr/bin/ssh-keygen] exited with return code [1]."


def response(cmd, error=""):
    stdout = ""
    if "--dry-run" in cmd:
        stdout = f"ssh -i /keys/{cmd[3]} {cmd[3]}_user@10.0.0.1"
    return subprocess.CompletedProcess(cmd, int(bool(error)), stdout, error)


@pytest.mark.parametrize("stage", ["authorize", "identity", "config"])
def test_concurrent_first_use(monkeypatch, stage):
    # Keep the first setup subprocess in flight until the second worker has
    # started. A second gcloud touching the files before it returns fails.
    entered = threading.Event()
    sibling = threading.Event()
    overlap = threading.Event()
    writing = threading.Lock()

    def run(cmd, **kwargs):
        if not writing.acquire(blocking=False):
            overlap.set()
            return response(cmd, KEYGEN)
        try:
            current = (
                "config"
                if cmd[2] == "config-ssh"
                else ("identity" if "--dry-run" in cmd else "authorize")
            )
            if current == stage and not entered.is_set():
                entered.set()
                assert sibling.wait(5)
                overlap.wait(0.2)
            return response(cmd)
        finally:
            writing.release()

    def second():
        sibling.set()
        return gcp.resolve_private_ssh(CFG, "second")

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if stage == "config":
            first = pool.submit(gcp._config_ssh, replace(CFG, no_address=False))
        else:
            first = pool.submit(gcp.resolve_private_ssh, CFG, "first")
        assert entered.wait(5)
        other = pool.submit(second)
        result = first.result(timeout=5)
        target, opts = other.result(timeout=5)
    assert not overlap.is_set()
    assert target == "second_user@second" and opts.identity_file == "/keys/second"
    if stage != "config":
        assert result[0] == "first_user@first" and result[1].identity_file == "/keys/first"


@pytest.mark.parametrize("dry_lookup", [False, True])
def test_os_login_conflict_retries_only_failed_step(monkeypatch, dry_lookup):
    calls = []
    pauses = []

    def run(cmd, **kwargs):
        lookup = "--dry-run" in cmd
        calls.append(lookup)
        if lookup == dry_lookup and calls.count(lookup) == 1:
            return response(cmd, CONFLICT)
        return response(cmd)

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    monkeypatch.setattr(provisioning.time, "sleep", pauses.append)
    assert gcp.resolve_private_ssh(CFG, "box")[0] == "box_user@box"
    assert calls == [False, dry_lookup, True]
    assert len(pauses) == 1 and pauses[0] > 0


def test_ready_worker_can_finish_during_backoff(monkeypatch):
    sleeping = threading.Event()
    resume = threading.Event()

    def run(cmd, **kwargs):
        if cmd[3] == "slow" and not sleeping.is_set():
            return response(cmd, "Connection refused")
        return response(cmd)

    def pause(delay):
        sleeping.set()
        assert resume.wait(5)

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    monkeypatch.setattr(provisioning.time, "sleep", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(gcp.resolve_private_ssh, CFG, "slow")
        try:
            assert sleeping.wait(5)
            fast = pool.submit(gcp.resolve_private_ssh, CFG, "fast")
            assert fast.result(timeout=3)[0] == "fast_user@fast"
        finally:
            resume.set()
        assert slow.result(timeout=5)[0] == "slow_user@slow"


@pytest.mark.parametrize(
    "error", [KEYGEN, "Permission denied for 255001@example.com", "unrelated conflict"]
)
def test_permanent_error_is_not_retried(monkeypatch, error):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return response(cmd, error)

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    monkeypatch.setattr(provisioning.time, "sleep", lambda _: pytest.fail("permanent failure"))
    with pytest.raises(provisioning.CloudCliError) as exc:
        gcp.resolve_private_ssh(CFG, "box")
    assert error in str(exc.value)
    assert len(calls) == 1


def test_conflicts_exhaust_budget_without_late_launch(monkeypatch):
    calls = []
    clock = [0.0]

    def run(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        return response(cmd, CONFLICT)

    def nap(seconds):
        clock[0] += seconds

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    monkeypatch.setattr(provisioning.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provisioning.time, "sleep", nap)
    with pytest.raises(provisioning.CloudCliError, match="Multiple concurrent mutations"):
        gcp.resolve_private_ssh(replace(CFG, ssh_ready_wait_seconds=5), "box")
    assert calls == [5, 4, 2]
    assert clock[0] == 3


def test_setup_timeout_releases_lock_and_preserves_transport_retry(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        if len(calls) == 2:
            return response(cmd, "[/usr/bin/ssh] exited with return code [255].")
        return response(cmd)

    def pause(delay):
        assert not gcp._SSH_SETUP_LOCK.locked()

    monkeypatch.setattr(provisioning.subprocess, "run", run)
    monkeypatch.setattr(provisioning.time, "sleep", pause)
    assert gcp.resolve_private_ssh(CFG, "box")[0] == "box_user@box"
    assert len(calls) == 4
    assert not gcp._SSH_SETUP_LOCK.locked()


def test_queue_deadline_and_dry_run(monkeypatch):
    def unexpected(*args, **kw):
        pytest.fail("no subprocess should be launched")

    monkeypatch.setattr(provisioning.subprocess, "run", unexpected)
    with gcp._SSH_SETUP_LOCK:
        assert gcp.resolve_private_ssh(replace(CFG, dry_run=True), "box")[0] == "box"
        with pytest.raises(provisioning.CloudCliError, match="timed out waiting"):
            gcp.resolve_private_ssh(replace(CFG, ssh_ready_wait_seconds=1), "box")


def test_unrelated_cli_is_not_locked(monkeypatch):
    monkeypatch.setattr(provisioning.subprocess, "run", lambda cmd, **kw: response(cmd))
    with gcp._SSH_SETUP_LOCK:
        result = provisioning.run_cli(
            ["gcloud", "compute", "instances", "describe", "vm"],
            label="describe",
            policy=provisioning.GCP_RETRY_POLICY,
        )
    assert result.returncode == 0
