"""Exercise the real dispatch, cancellation and reservation boundaries offline."""

import threading
import time
from concurrent.futures import CancelledError
from dataclasses import replace
from unittest import mock

import pytest

from runplz import App, CapacityExhausted, FlexStart, GcpConfig, Image, monitor, quota
from runplz.backends import gcp, ssh_common
from runplz.backends.provisioning import CloudCliError, ProvisioningError


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    cfg = GcpConfig(
        project="p",
        zone="us-east1-b",
        fallback_zones=("us-east1-c",),
        boot_disk_gb=20,
        boot_disk_type="pd-ssd",
        capacity_wait_seconds=8,
    )
    app = App("test", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"), gpu="T4", min_cpu=4, min_memory=15)
    def work():
        pass

    script = tmp_path / "job.py"
    script.touch()
    work.module_file = str(script)
    app.bind("gcp", repo_root=tmp_path, group_id="test", worker_lifetime_seconds=300)
    return work


@pytest.fixture
def clock(monkeypatch):
    waits = []
    monkeypatch.setattr(gcp, "monotonic", lambda: sum(waits))
    monkeypatch.setattr(gcp.random, "uniform", lambda lo, hi: hi)
    monkeypatch.setattr(monitor, "wait_for_capacity", waits.append)
    return waits


@pytest.mark.parametrize("val", [True, -1, 2.3, 86401])
def test_budget_validation(job, val):
    with pytest.raises(ValueError, match="capacity_wait_seconds"):
        replace(job.app.gcp_config, capacity_wait_seconds=val)


def reserve(job, tmp_path):
    data = dict(
        schema_version=1,
        provider="gcp",
        project="p",
        region="us-east1",
        observed_at=time.time(),
        global_quotas={
            "GPUS_ALL_REGIONS": {"limit": 1, "usage": 0},
            "CPUS_ALL_REGIONS": {"limit": 8, "usage": 0},
        },
        regional_quotas={
            key: {"limit": limit, "usage": 0}
            for key, limit in [
                ("NVIDIA_T4_GPUS", 1),
                ("CPUS", 8),
                ("SSD_TOTAL_GB", 100),
                ("INSTANCES", 2),
            ]
        },
    )
    ledger = quota.Reservations(tmp_path / "ledger")
    choice = job.plan("gcp")["candidates"][0]
    token = ledger.reserve(choice, data)["reservation"]
    return ledger, token, choice, data


@pytest.mark.parametrize("budget,expected,delays", [(0, 2, []), (8, 4, [4, 4])])
def test_future_exhaustion_and_deadline(job, tmp_path, clock, budget, expected, delays):
    job.app.gcp_config = replace(job.app.gcp_config, capacity_wait_seconds=budget)
    ledger, token, _, _ = reserve(job, tmp_path)
    assert job.worker_plan()["capacity_wait_seconds"] == budget
    with mock.patch.object(
        gcp, "run_cli", side_effect=CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
    ) as calls:
        future = job.spawn(retries=3)
        with pytest.raises(CapacityExhausted) as failure:
            future.get(timeout=5)
    err = failure.value
    assert err is future.exception() and err.kind == "capacity" and err.worker_created is False
    assert future.attempts == 1 and calls.call_count == err.attempts == expected
    assert err.waited_seconds == sum(delays) and clock == delays
    assert ledger.release_if_unallocated(token, future) and not ledger.pending()
    row = monitor.group_status("test")["jobs"][0]
    assert row["state"] == "failed" and row["compute"] == "unknown"
    assert row["capacity_attempts"] == expected and row["capacity_exhausted"] == 1
    assert row["capacity_wait_seconds"] == budget and "allocated_at" not in row


@pytest.mark.parametrize("all_unsupported", [True, False])
def test_unsupported_zones_are_never_retried(job, clock, all_unsupported):
    zones = []

    def create(cmd, **kw):
        assert cmd[3] == "create"
        zone = next(arg.split("=")[1] for arg in cmd if arg.startswith("--zone="))
        zones.append(zone)
        if all_unsupported or zone.endswith("-b"):
            raise CloudCliError(
                f"Machine type with name 'n1-standard-4' does not exist in zone '{zone}'."
            )
        raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")

    with mock.patch.object(gcp, "run_cli", side_effect=create):
        error = job.spawn(retries=2).exception(timeout=5)
    assert zones[:2] == ["us-east1-b", "us-east1-c"]
    if all_unsupported:
        assert type(error) is ProvisioningError and len(zones) == 2 and not clock
    else:
        assert isinstance(error, CapacityExhausted) and error.attempts == 3
        assert zones[2:] == ["us-east1-c"] and clock == [4, 4]


def test_cancellation_during_wait_holds_reservation(job, tmp_path, monkeypatch):
    ledger, token, choice, data = reserve(job, tmp_path)
    peer = quota.Reservations(tmp_path / "ledger")
    waiting = threading.Event()
    original = monitor.Invocation.emit

    def observe(self, state=None, **kw):
        original(self, state, **kw)
        if state == "retrying":
            waiting.set()

    monkeypatch.setattr(monitor.Invocation, "emit", observe)
    with mock.patch.object(
        gcp, "run_cli", side_effect=CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
    ) as calls:
        future = job.spawn(retries=2)
        assert waiting.wait(3)
        assert not ledger.release_if_unallocated(token, future)
        assert peer.reserve(choice, data)["status"] == "exhausted"
        assert future.cancel()
        with pytest.raises(CancelledError):
            future.get(timeout=1)
    assert calls.call_count == 2 and future.cancelled()
    assert monitor.group_status("test")["counts"] == {"cancelled": 1}
    assert ledger.release_if_unallocated(token, future)
    assert peer.reserve(choice, data)["status"] == "fits"


@pytest.mark.parametrize(
    "message",
    [
        "quota exceeded",
        "permission denied",
        "unknown failure",
        "Could not reach projects/stockout/zones/z",
        "timed out",
        "already exists",
        "ZONE_RESOURCE_POOL_EXHAUSTED with connection reset",
        "HTTP 503",
    ],
)
def test_no_replay_for_unproven_failure(job, tmp_path, clock, message):
    ledger, token, _, _ = reserve(job, tmp_path)
    with mock.patch.object(gcp, "run_cli", side_effect=CloudCliError(message)) as calls:
        future = job.spawn(retries=3)
        error = future.exception(timeout=5)
    assert isinstance(error, ProvisioningError) and not isinstance(error, CapacityExhausted)
    assert not ledger.release_if_unallocated(token, future) and token in ledger.pending()
    assert not clock and future.attempts == 1
    assert sum("create" in call.args[0] for call in calls.call_args_list) == 1


@pytest.mark.parametrize("worker_failure", [False, True])
def test_recovered_capacity_dispatches_exactly_once(job, clock, worker_failure):
    creates = []

    def run(cmd, **kw):
        if "create" in cmd:
            creates.append(cmd)
            assert kw["policy"].attempts == 1
            if len(creates) < 3:
                raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS: try again later")
        if "describe" in cmd:
            token = next(t for t in creates[-1] if t.startswith("--labels=")).split("=")[-1]
            return {"id": "44", "name": cmd[4], "labels": {"runplz": "1", "runplz-launch": token}}

    with (
        mock.patch.object(gcp, "run_cli", side_effect=run),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target") as dispatch,
        mock.patch.object(gcp, "instance_state", return_value="RUNNING"),
        mock.patch.object(gcp, "apply_on_finish") as teardown,
    ):
        if worker_failure:
            dispatch.side_effect = CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
        future = job.spawn()
        error = future.exception(timeout=5)
    if worker_failure:
        assert type(error) is CloudCliError
    else:
        assert error is None
    assert not future.cancel()
    assert dispatch.call_count == teardown.call_count == 1
    assert clock == [4] and len(creates) == 3
    for zone, cmd in zip("bcb", creates):
        assert {
            "--max-run-duration=300s",
            "--machine-type=n1-standard-4",
            "--zone=us-east1-" + zone,
        } <= set(cmd)
    row = monitor.group_status("test")["jobs"][0]
    assert row["capacity_attempts"] == 3 and row["capacity_wait_seconds"] == 4
    assert "allocated_at" in row and "capacity_exhausted" not in row


def test_prior_job_attempt_precludes_no_worker_claim(job):
    with mock.patch.object(
        gcp,
        "run",
        side_effect=[
            RuntimeError("worker ran"),
            CapacityExhausted("stockout", attempts=1, waited_seconds=0),
        ],
    ):
        future = job.spawn(retries=3)
        error = future.exception(timeout=5)
    assert type(error) is ProvisioningError and future.attempts == 2


@pytest.fixture
def flex(job):
    job.app.gcp_config = replace(
        job.app.gcp_config, flex_start=FlexStart(7200, 3600), capacity_wait_seconds=0
    )
    job.app.bind("gcp", repo_root=job.app.repo_root, worker_lifetime_seconds=1800)
    return job


@pytest.mark.parametrize(
    "wait,limit", [(1, 600), (True, 600), (7201, 700), (90, 599), (90, 604801), (90, 601.1)]
)
def test_flex_range(wait, limit):
    with pytest.raises(ValueError):
        FlexStart(wait, limit)


def test_constraints(flex):
    cfg = flex.app.gcp_config
    for invalid in (
        dict(spot=True),
        dict(detach=True),
        dict(on_finish="leave"),
        dict(flex_start=True),
        dict(exclude_gpus="T4"),
    ):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)
    for args in ((True, None), (False, 599)):
        with pytest.raises(ValueError):
            gcp.worker_deadline(cfg, *args)
    with pytest.raises(ValueError, match="supported"):
        gcp.placement_policy(cfg, "n2-standard-4", None, None)
    assert gcp.worker_deadline(replace(cfg, on_finish="stop"), False, None) == (3600, "STOP")


def test_flex_plan(flex):
    rates = {
        "as_of": "2026-12-20",
        "rates": {
            "gcp/us-east1/flex_start": dict(
                machines={"n1-standard-4": 1},
                gpus={"T4": 0.5},
                boot_gb={"pd-ssd": 0.01},
                startup_seconds=10,
                minimum_seconds=60,
                rounding_seconds=1,
            )
        },
    }
    choice = flex.plan("gcp", prices=rates, duration_seconds=(90, 100))["candidates"][0]
    assert choice["worker_lifetime_seconds"] == 1800
    assert choice["termination_action"] == "DELETE"
    assert choice["quota_class"] == "preemptible"
    assert choice["request_valid_for_seconds"] == 7200
    assert choice["estimate"]["billable_seconds"] == [100, 110]
    assert choice["estimate"]["rate_source"] == "supplied"
    assert not flex.plan("gcp")["candidates"][0]["estimate"]["rate_available"]


@pytest.mark.parametrize(
    "mode",
    [
        "lost",
        "poll",
        "expired",
        "quota",
        "unknown",
        "wrong",
        "cancel",
        "unverified",
        "timeout",
        "lost-poll",
        "damaged",
        "malformed",
        "pending",
        "cleanup",
    ],
)
def test_flex_insert(flex, mode, monkeypatch):
    creates = []
    pending = threading.Event()
    operation = {}
    statuses = iter(["PENDING", "PROVISIONING", "STAGING", "RUNNING"])
    if mode != "cancel":
        monkeypatch.setattr(
            monitor,
            "pending_request",
            lambda: mock.MagicMock(__enter__=lambda _: mock.Mock(wait=lambda s: False)),
        )
    else:
        original = monitor.Invocation.emit

        def emit(self, *a, **kw):
            original(self, *a, **kw)
            if kw.get("allocation") == "pending":
                pending.set()

        monkeypatch.setattr(monitor.Invocation, "emit", emit)

    def run(cmd, **kw):
        if "create" in cmd:
            creates.append(cmd)
            assert kw["policy"].attempts == 1 and kw["timeout"] >= 7500
            assert {
                "--async",
                "--provisioning-model=FLEX_START",
                "--request-valid-for-duration=7200s",
                "--max-run-duration=1800s",
                "--instance-termination-action=DELETE",
            } <= set(cmd)
            if mode == "damaged":
                raise CloudCliError(
                    "returned output that is not JSON: ZONE_RESOURCE_POOL_EXHAUSTED"
                )
            if mode in ("lost", "unverified"):
                raise CloudCliError("timed out")
            zone = next(x.split("=")[1] for x in cmd if x.startswith("--zone="))
            operation.update(
                name="operation-1", targetLink=f"/zones/{zone}/instances/{cmd[4]}", status="PENDING"
            )
            if mode == "wrong":
                operation.update(targetLink="bad")
            if mode == "timeout":
                monkeypatch.setattr(gcp, "monotonic", lambda: 1e20)
            return [operation]
        if "operations" in cmd:
            if mode == "lost-poll":
                raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
            result = dict(operation, status="DONE")
            if mode == "malformed":
                result["error"] = {"errors": [None]}
            if len(creates) == 1 and mode in ("expired", "quota", "unknown"):
                code = {
                    "expired": "ZONE_RESOURCE_POOL_EXHAUSTED",
                    "quota": "QUOTA_EXCEEDED",
                    "unknown": "OTHER",
                }[mode]
                result["error"] = {"errors": [{"code": code}]}
            return result
        token = next(t for t in creates[-1] if t.startswith("--labels=")).split("=")[-1]
        return dict(
            id="44",
            name=cmd[4],
            status=next(statuses) if mode == "pending" else "RUNNING",
            labels={"runplz": "1", "runplz-launch": "different" if mode == "unverified" else token},
        )

    state = "PENDING" if mode == "cancel" else "RUNNING"
    with (
        mock.patch.object(gcp, "run_cli", side_effect=run),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target") as dispatch,
        mock.patch.object(
            gcp,
            "instance_state",
            side_effect=[state, "RUNNING" if mode == "cleanup" else "DELETED"],
        ),
        mock.patch.object(gcp, "apply_on_finish", return_value=True) as teardown,
    ):
        future = flex.spawn(retries=1)
        if mode == "cancel":
            assert pending.wait(3)
            assert future.events()[-1]["allocation"] == "pending"
            assert future.cancel()
            with pytest.raises(CancelledError):
                future.get(timeout=3)
        else:
            error = future.exception(timeout=4)
            if mode in (
                "wrong",
                "unknown",
                "quota",
                "unverified",
                "timeout",
                "lost-poll",
                "malformed",
            ):
                assert isinstance(error, ProvisioningError)
            else:
                assert error is None
    assert len(creates) == (2 if mode == "expired" else 1)
    assert dispatch.call_count == int(
        mode in ("lost", "expired", "poll", "cleanup", "damaged", "pending")
    )
    assert teardown.call_count == int(mode not in ("quota", "unverified"))
    events = future.events()
    assert all("function" not in row and "group_id" not in row for row in events)
    assert future.events(redact=False)[-1]["function"] == "work"
    if mode == "expired":
        assert any(e["reason"] == "capacity" and e["no_worker_created"] == 1 for e in events)
        assert events[-1]["zone"] == "us-east1-c"
    if mode == "quota":
        assert events[-1]["reason"] == "quota"
    if teardown.called:
        assert events[-1]["teardown"] == ("failed" if mode == "cleanup" else "released")
