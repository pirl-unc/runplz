"""Tests for bounded non-blocking and parallel VM teardown (#521)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

import runplz
from runplz import (
    App,
    AwsConfig,
    BrevConfig,
    GcpConfig,
    Image,
    TeardownPool,
    monitor,
    teardown_scope,
    wait_for_teardowns,
)
from runplz.backends import aws, brev, gcp, ssh_common
from runplz.backends.provisioning import CloudCliError
from runplz.teardown import active_teardown_pool, is_async_teardown_active


def _make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    return repo, script


def test_teardown_pool_runs_in_parallel_and_drains_by_zone():
    """TeardownPool runs multiple teardowns concurrently and supports zone-filtered wait."""
    with pytest.raises(ValueError, match="max_workers"):
        TeardownPool(max_workers=0)
    with pytest.raises(ValueError, match="max_workers"):
        TeardownPool(max_workers=True)

    entered = threading.Barrier(4, timeout=5)
    release_b = threading.Event()

    def slow_delete_a():
        entered.wait()
        return True

    def slow_delete_b():
        entered.wait()
        release_b.wait(timeout=5)
        return True

    with TeardownPool(max_workers=4) as pool:
        pool.submit(
            backend="gcp",
            target="vm-1",
            action="delete",
            zone="us-central1-a",
            release_fn=slow_delete_a,
        )
        pool.submit(
            backend="gcp",
            target="vm-2",
            action="delete",
            zone="us-central1-a",
            release_fn=slow_delete_a,
        )
        pool.submit(
            backend="gcp",
            target="vm-3",
            action="delete",
            zone="us-central1-a",
            release_fn=slow_delete_a,
        )
        pool.submit(
            backend="gcp",
            target="vm-4",
            action="delete",
            zone="us-east1-b",
            release_fn=slow_delete_b,
        )

        # Wait only for us-central1-a while us-east1-b is still running.
        zone_a = pool.wait(timeout=5, backend="gcp", zone="us-central1-a")
        assert len(zone_a) == 3
        assert all(r.status == "released" and r.completed_at is not None for r in zone_a)
        assert pool.pending_count(backend="gcp", zone="us-central1-a") == 0
        assert pool.pending_count(backend="gcp", zone="us-east1-b") == 1

        with pytest.raises(TimeoutError):
            pool.wait(timeout=0.05, backend="gcp", zone="us-east1-b")
        with pytest.raises(ValueError, match="timeout"):
            pool.wait(timeout=-1)

        release_b.set()
        all_recs = pool.wait(timeout=5)
        assert len(all_recs) == 4
        assert all(r.status == "released" for r in all_recs)

    assert len(pool.records()) == 4
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit(backend="gcp", target="vm-5", action="delete", release_fn=lambda: True)


def test_teardown_pool_records_errors_and_notifies_reporter_and_on_done(capsys):
    """Exceptions inside background release_fn never crash the pool and report 'failed'."""
    reported: list[str] = []
    done_flags: list[bool] = []

    def failing_release():
        raise RuntimeError("gcloud timed out")

    with teardown_scope(max_workers=2) as pool:
        assert is_async_teardown_active()
        assert active_teardown_pool() is pool
        pool.submit(
            backend="gcp",
            target="vm-bad",
            action="delete",
            zone="us-central1-a",
            release_fn=failing_release,
            reporter=reported.append,
            on_done=done_flags.append,
        )
        records = wait_for_teardowns(timeout=5)

    assert not is_async_teardown_active()
    assert len(records) == 1
    assert records[0].status == "failed"
    assert "gcloud timed out" in (records[0].error or "")
    assert reported == ["failed"]
    assert done_flags == [False]
    assert "background gcp delete for vm-bad failed" in capsys.readouterr().err


def test_config_async_teardown_validation_across_vm_backends():
    for cls, kwargs in (
        (GcpConfig, {"project": "p", "zone": "us-central1-a"}),
        (AwsConfig, {"region": "us-east-1", "key_name": "k"}),
        (BrevConfig, {}),
    ):
        assert cls(**kwargs).async_teardown is False
        assert cls(**kwargs, async_teardown=True).async_teardown is True
        with pytest.raises(ValueError, match="async_teardown"):
            cls(**kwargs, async_teardown="yes")  # type: ignore[arg-type]


def test_gcp_async_teardown_returns_before_delete_and_records_monitor_events(tmp_path, monkeypatch):
    """Verified GCE run returns immediately while background delete updates the journal."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo, script = _make_repo(tmp_path)
    app = App(
        "async-gcp",
        gcp_config=GcpConfig(project="p", zone="us-central1-a", async_teardown=True),
    )

    @app.function(image=Image.from_registry("python:3.12"), gpu="L4")
    def stage():
        return "ok"

    stage.module_file = str(script)
    app.bind("gcp", group_id="async-g1", repo_root=repo)

    delete_started = threading.Event()
    allow_delete = threading.Event()
    deleted_names: list[str] = []

    def fake_cli(cmd, **kw):
        if "create" in cmd:
            launch = next(c for c in cmd if c.startswith("--labels=")).split("runplz-launch=")[1]
            return {"id": "42", "name": cmd[4], "labels": {"runplz": "1", "runplz-launch": launch}}
        if "describe" in cmd:
            return {
                "id": "42",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": fake_cli.launch},
                "status": "RUNNING",
            }
        if "delete" in cmd:
            delete_started.set()
            allow_delete.wait(timeout=5)
            deleted_names.append(cmd[4])
            return None
        return None

    def capture_cli(cmd, **kw):
        if "create" in cmd:
            fake_cli.launch = next(c for c in cmd if c.startswith("--labels=")).split(
                "runplz-launch="
            )[1]
        return fake_cli(cmd, **kw)

    with (
        mock.patch.object(gcp, "run_cli", side_effect=capture_cli),
        mock.patch.object(gcp, "instance_state", return_value="RUNNING"),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        with app.teardown_scope() as pool:
            stage.remote()
            # Caller resumed while delete is still blocked!
            assert delete_started.wait(timeout=5)
            assert not deleted_names
            assert pool.pending_count(backend="gcp", zone="us-central1-a") == 1
            # Group journal recorded teardown="requested" immediately.
            mid = monitor.group_status("async-g1")
            assert mid["jobs"][0]["teardown"] == "requested"
            allow_delete.set()

    # Leaving teardown_scope confirmed deletion and transitioned teardown -> released.
    assert len(deleted_names) == 1
    after = monitor.group_status("async-g1")
    assert after["jobs"][0]["teardown"] == "released"
    assert after["jobs"][0].get("released_at") is not None


def test_gcp_quota_ceiling_drains_pending_same_zone_teardowns_before_retry(tmp_path):
    """When GCE hits quota in a zone with pending background deletes, it drains and retries."""
    repo, script = _make_repo(tmp_path)
    app = App("quota-drain", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(image=Image.from_registry("python:3.12"))
    def wave2():
        return "ok"

    wave2.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    teardown_finished = threading.Event()
    create_calls = {"n": 0}
    launch_seen = {"id": ""}

    def slow_teardown():
        time.sleep(0.05)
        teardown_finished.set()
        return True

    def fake_cli(cmd, **kw):
        if "create" in cmd:
            create_calls["n"] += 1
            launch_seen["id"] = next(c for c in cmd if c.startswith("--labels=")).split(
                "runplz-launch="
            )[1]
            if create_calls["n"] == 1:
                assert not teardown_finished.is_set()
                raise CloudCliError("Quota 'GPUS_ALL_REGIONS' exceeded. Limit: 4.0")
            # Second attempt must only run AFTER same-zone teardown finished!
            assert teardown_finished.is_set()
            return {
                "id": "77",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_seen["id"]},
            }
        if "describe" in cmd:
            return {
                "id": "77",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_seen["id"]},
                "status": "RUNNING",
            }
        return None

    with (
        mock.patch.object(gcp, "run_cli", side_effect=fake_cli),
        mock.patch.object(gcp, "instance_state", return_value="RUNNING"),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(gcp, "apply_on_finish", return_value=True),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        with teardown_scope() as pool:
            pool.submit(
                backend="gcp",
                target="wave1-vm",
                action="delete",
                zone="us-central1-a",
                release_fn=slow_teardown,
            )
            wave2.remote()

    assert create_calls["n"] == 2
    assert teardown_finished.is_set()


def test_aws_and_brev_support_nonblocking_teardown_parity(tmp_path):
    """AWS and Brev share the exact same async teardown contract as GCP (#521)."""
    repo, script = _make_repo(tmp_path)

    # 1. AWS EC2
    app_aws = App(
        "async-aws", aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-123")
    )

    @app_aws.function(image=Image.from_registry("python:3.12"))
    def aws_fn():
        return "ok"

    aws_fn.module_file = str(script)
    app_aws.bind("aws", repo_root=repo)

    aws_term_started = threading.Event()
    aws_allow = threading.Event()

    def slow_aws_finish(*a, **kw):
        aws_term_started.set()
        aws_allow.wait(timeout=5)
        return True

    with (
        mock.patch.object(
            aws,
            "run_cli",
            return_value={
                "Instances": [
                    {"InstanceId": "i-abc123", "Placement": {"AvailabilityZone": "us-east-1a"}}
                ]
            },
        ),
        mock.patch.object(aws, "_wait_running"),
        mock.patch.object(aws, "_public_ip", return_value="1.2.3.4"),
        mock.patch.object(aws, "apply_on_finish", side_effect=slow_aws_finish),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        with teardown_scope() as pool:
            aws_fn.remote()
            assert aws_term_started.wait(timeout=5)
            assert pool.pending_count(backend="aws", zone="us-east-1a") == 1
            aws_allow.set()
        assert pool.records()[0].status == "released"

    # 2. Brev
    app_brev = App("async-brev", brev_config=BrevConfig(on_finish="delete"))

    @app_brev.function(image=Image.from_registry("python:3.12"))
    def brev_fn():
        return "ok"

    brev_fn.module_file = str(script)
    app_brev.bind("brev", repo_root=repo)

    brev_started = threading.Event()
    brev_allow = threading.Event()

    def slow_brev_finish(**kw):
        brev_started.set()
        brev_allow.wait(timeout=5)
        return True

    with (
        mock.patch.object(brev, "_require_brev_cli"),
        mock.patch.object(brev, "_skip_onboarding"),
        mock.patch.object(brev, "_instance_exists", return_value=False),
        mock.patch.object(brev, "_create_instance", return_value={"id": "brv-123"}),
        mock.patch.object(brev, "_refresh_ssh"),
        mock.patch.object(brev, "_instance_snapshot", return_value={"id": "brv-123"}),
        mock.patch.object(brev, "_apply_on_finish", side_effect=slow_brev_finish),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        with teardown_scope() as pool:
            brev_fn.remote()
            assert brev_started.wait(timeout=5)
            assert pool.pending_count(backend="brev") == 1
            brev_allow.set()
        assert pool.records()[0].status == "released"


def test_worker_pool_retires_multiple_workers_in_parallel(tmp_path, monkeypatch):
    """WorkerPool.__exit__ retires N idle workers concurrently rather than serially (#521)."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo, script = _make_repo(tmp_path)
    app = App("par-pool", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(image=Image.from_registry("python:3.12"))
    def work(i: int):
        return i

    work.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    # 3 workers must enter release() concurrently — a serial loop would deadlock on the barrier!
    barrier = threading.Barrier(3, timeout=5)
    released_ids: list[str] = []
    lock = threading.Lock()

    def make_release(wid: str):
        def _rel(preserve=False):
            barrier.wait()
            with lock:
                released_ids.append(wid)
            return True

        return _rel

    with app.reuse_workers(lifetime_seconds=300, idle_seconds=30, max_workers=3) as pool:
        for idx in range(3):
            w = SimpleNamespace(
                id=f"w-{idx}",
                busy=False,
                draining=False,
                prefetch_cancel=threading.Event(),
                transfers=mock.MagicMock(),
                timer=mock.MagicMock(),
                release=make_release(f"w-{idx}"),
                receipts=[],
                key=(),
                meta={"instance": f"vm-{idx}", "zone": "us-central1-a"},
                remaining=lambda: 100.0,
                idle_since=time.monotonic(),
            )
            pool._workers.append(w)

    assert sorted(released_ids) == ["w-0", "w-1", "w-2"]
    assert runplz.wait_for_teardowns() == []


def test_aws_quota_ceiling_drains_pending_same_zone_teardowns_before_retry(tmp_path):
    """When EC2 hits quota in a zone with pending background terminations, it drains and retries."""
    repo, script = _make_repo(tmp_path)
    app = App("aws-q-drain", aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-123"))

    @app.function(image=Image.from_registry("python:3.12"))
    def wave2():
        return "ok"

    wave2.module_file = str(script)
    app.bind("aws", repo_root=repo)

    done = threading.Event()
    calls = {"n": 0}

    def slow_term():
        time.sleep(0.05)
        done.set()
        return True

    def fake_cli(cmd, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            assert not done.is_set()
            raise CloudCliError("VcpuLimitExceeded: quota exceeded")
        assert done.is_set()
        return {
            "Instances": [
                {"InstanceId": "i-999999", "Placement": {"AvailabilityZone": "us-east-1a"}}
            ]
        }

    with (
        mock.patch.object(aws, "run_cli", side_effect=fake_cli),
        mock.patch.object(aws, "_wait_running"),
        mock.patch.object(aws, "_public_ip", return_value="1.2.3.4"),
        mock.patch.object(aws, "apply_on_finish", return_value=True),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        with teardown_scope() as pool:
            pool.submit(
                backend="aws",
                target="i-old",
                action="delete",
                zone="us-east-1",
                release_fn=slow_term,
            )
            wave2.remote()

    assert calls["n"] == 2
    assert done.is_set()


def test_worker_pool_single_use_retires_in_background_under_teardown_scope(tmp_path, monkeypatch):
    """Single-use WorkerPool calls return immediately under teardown_scope while VMs delete."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo, script = _make_repo(tmp_path)
    app = App("su-async", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(image=Image.from_registry("python:3.12"))
    def shard():
        return "ok"

    shard.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    started = threading.Event()
    allow = threading.Event()
    deleted: list[str] = []

    def fake_rel(preserve=False):
        started.set()
        allow.wait(timeout=5)
        deleted.append("vm-su")
        return True

    with app.teardown_scope() as td_pool:
        with app.reuse_workers(lifetime_seconds=300, idle_seconds=30, single_use=True) as wpool:
            cfg = app.resolve_config("gcp", shard)
            w = SimpleNamespace(
                id="w-su",
                busy=False,
                draining=True,
                prefetch_cancel=threading.Event(),
                transfers=mock.MagicMock(),
                timer=mock.MagicMock(),
                release=fake_rel,
                receipts=[],
                key=(cfg,),
                meta={"instance": "vm-su", "zone": "us-central1-a"},
                remaining=lambda: 100.0,
                idle_since=time.monotonic(),
            )
            wpool._workers.append(w)
            wpool._retire(w, preserve=False, current=True)
            # _retire returned immediately and removed worker while delete is still in-flight.
            assert w not in wpool._workers
            assert started.wait(timeout=5)
            assert not deleted
            assert td_pool.pending_count(backend="gcp", zone="us-central1-a") == 1
        allow.set()
    assert deleted == ["vm-su"]
    assert app.wait_for_teardowns() == []
