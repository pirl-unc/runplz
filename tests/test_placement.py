"""Tests for provider-agnostic multi-candidate placement failover and StockoutLedger (#522)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import pytest

from runplz import (
    App,
    AwsConfig,
    FlexStart,
    GcpConfig,
    Image,
    PlacementCandidate,
    PlacementPolicy,
    SlurmConfig,
    StockoutLedger,
)
from runplz.backends import aws, gcp, slurm, ssh_common
from runplz.backends.provisioning import CloudCliError, WorkerBootError
from runplz.placement import AttemptOutcome, failover_allocate


def _make_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    return repo, script


def test_placement_candidate_and_policy_validation_and_expansion():
    fs = FlexStart(request_valid_for_seconds=120, max_run_seconds=3600)
    c1 = PlacementCandidate(provider="GCP", machine="g4-standard-96", flex_start=fs)
    assert c1.provider == "gcp"
    assert c1.provisioning == "flex_start"
    assert "g4-standard-96" in c1.display()

    with pytest.raises(ValueError, match="provider"):
        PlacementCandidate(provider="")
    with pytest.raises(ValueError, match="provisioning"):
        PlacementCandidate(provider="gcp", machine="g2-standard-4", provisioning="magic")
    with pytest.raises(ValueError, match="flex_start"):
        PlacementCandidate(
            provider="gcp", machine="g4-standard-96", provisioning="spot", flex_start=fs
        )

    policy = PlacementPolicy(
        candidates=(
            PlacementCandidate(provider="gcp", machine="g4-standard-96", flex_start=fs),
            PlacementCandidate(provider="gcp", machine="a3-highgpu-2g", flex_start=fs),
            PlacementCandidate(provider="gcp", machine="a3-highgpu-1g", provisioning="spot"),
        ),
        zones=("us-central1-a", "us-central1-b", "us-central1-c"),
        rotate_zones=True,
    )
    r0 = policy.expand("gcp", [], rotation_index=0)
    r1 = policy.expand("gcp", [], rotation_index=1)
    assert [c.zone for c in r0[:3]] == ["us-central1-a", "us-central1-b", "us-central1-c"]
    assert [c.zone for c in r1[:3]] == ["us-central1-b", "us-central1-c", "us-central1-a"]
    assert [c.machine for c in r0] == [
        "g4-standard-96",
        "g4-standard-96",
        "g4-standard-96",
        "a3-highgpu-2g",
        "a3-highgpu-2g",
        "a3-highgpu-2g",
        "a3-highgpu-1g",
        "a3-highgpu-1g",
        "a3-highgpu-1g",
    ]
    with pytest.raises(ValueError, match="no candidates for backend 'aws'"):
        policy.expand("aws", [])


def test_stockout_ledger_cooldowns_expiry_and_ranking():
    now = [100.0]
    ledger = StockoutLedger(clock=lambda: now[0])
    a = PlacementCandidate(provider="gcp", machine="g4-standard-96", zone="us-central1-a")
    b = PlacementCandidate(provider="gcp", machine="g4-standard-96", zone="us-central1-b")
    c = PlacementCandidate(provider="gcp", machine="a3-highgpu-2g", zone="us-central1-c")

    ledger.record_stockout(a, cooldown_seconds=60.0)
    ledger.record_unsupported(c)
    assert ledger.is_cooled_down(a)
    assert ledger.is_unsupported(c)
    assert ledger.rank([a, b, c]) == [b, a]
    assert ledger.rank([a, b, c], include_cooled_down=False) == [b]

    snap = ledger.snapshot()
    assert len(snap["cooldowns"]) == 1
    assert len(snap["unsupported"]) == 1

    # Advance past cooldown -> a returns ahead of b in priority order.
    now[0] = 161.0
    assert not ledger.is_cooled_down(a)
    assert ledger.rank([a, b, c]) == [a, b]

    # Dead boot cooldown demotes a, record_success clears it.
    ledger.record_dead_boot(a, cooldown_seconds=300.0)
    assert ledger.rank([a, b]) == [b, a]
    ledger.record_success(a)
    assert ledger.rank([a, b]) == [a, b]
    ledger.clear()
    assert ledger.rank([a, b, c]) == [a, b, c]


def test_failover_allocate_quota_failover_and_wait_window():
    now = [0.0]
    waits: list[float] = []
    ledger = StockoutLedger(clock=lambda: now[0])
    c1 = PlacementCandidate(provider="gcp", machine="g4-standard-96", zone="us-central1-a")
    c2 = PlacementCandidate(provider="gcp", machine="a3-highgpu-2g", zone="us-central1-b")

    seen: list[str] = []

    def try_quota_then_ok(cand, attempt, waited):
        seen.append(cand.machine or "")
        if cand == c1:
            return AttemptOutcome("quota", error=CloudCliError("Quota exceeded"))
        return AttemptOutcome("allocated", value="ok-c2")

    chosen, val, attempts, _ = failover_allocate(
        [c1, c2],
        try_candidate=try_quota_then_ok,
        ledger=ledger,
        failover_on_quota=True,
        clock=lambda: now[0],
        wait_fn=lambda d: (waits.append(d), now.__setitem__(0, now[0] + d)),
    )
    assert chosen == c2 and val == "ok-c2" and attempts == 2
    assert seen == ["g4-standard-96", "a3-highgpu-2g"]
    # Second call immediately ranks healthy c2 ahead of quota-cooled c1!
    assert ledger.rank([c1, c2]) == [c2, c1]


def test_gcp_multi_candidate_policy_failover_and_shared_stockout_ledger(tmp_path):
    """Issue #522: heterogeneous GCE policy (g4 Flex-Start -> a3 Flex-Start -> a3 Spot) + ledger."""
    repo, script = _make_repo(tmp_path)
    fs = FlexStart(request_valid_for_seconds=120, max_run_seconds=3600)
    policy = PlacementPolicy(
        candidates=(
            PlacementCandidate(provider="gcp", machine="g4-standard-96", flex_start=fs),
            PlacementCandidate(provider="gcp", machine="a3-highgpu-2g", flex_start=fs),
            PlacementCandidate(provider="gcp", machine="a3-highgpu-1g", provisioning="spot"),
        ),
        zones=("us-central1-a", "us-central1-b"),
        failover_on_quota=True,
    )
    app = App(
        "hetero-gcp",
        gcp_config=GcpConfig(
            project="p", zone="us-central1-a", boot_disk_type="hyperdisk-balanced"
        ),
        placement_policy=policy,
    )

    @app.function(image=Image.from_registry("python:3.12"))
    def train():
        return "ok"

    train.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    # Offline plan reflects the exact 6 ordered candidates across shapes & purchase models.
    wplan = train.worker_plan()
    assert [(p["machine"], p["zone"], p["provisioning"]) for p in wplan["placement"]] == [
        ("g4-standard-96", "us-central1-a", "flex_start"),
        ("g4-standard-96", "us-central1-b", "flex_start"),
        ("a3-highgpu-2g", "us-central1-a", "flex_start"),
        ("a3-highgpu-2g", "us-central1-b", "flex_start"),
        ("a3-highgpu-1g", "us-central1-a", "spot"),
        ("a3-highgpu-1g", "us-central1-b", "spot"),
    ]

    attempted: list[tuple[str, str, str]] = []
    launch_id = {"v": ""}

    def fake_cli(cmd, **kw):
        if "create" in cmd:
            machine = next(c.split("=", 1)[1] for c in cmd if c.startswith("--machine-type="))
            zone = next(c.split("=", 1)[1] for c in cmd if c.startswith("--zone="))
            model = next(
                (c.split("=", 1)[1] for c in cmd if c.startswith("--provisioning-model=")),
                "STANDARD",
            )
            launch_id["v"] = next(c for c in cmd if c.startswith("--labels=")).split(
                "runplz-launch="
            )[1]
            attempted.append((machine, zone, model))
            if machine == "g4-standard-96":
                raise CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
            if machine == "a3-highgpu-2g":
                raise CloudCliError("Quota 'H100_GPUS' exceeded")
            return {
                "id": "501",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_id["v"]},
            }
        if "describe" in cmd:
            return {
                "id": "501",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_id["v"]},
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
        train.remote()
        # Wave 1 tried g4 (2 stockouts), a3-2g (2 quota), succeeded on a3-1g Spot us-central1-a.
        assert attempted == [
            ("g4-standard-96", "us-central1-a", "FLEX_START"),
            ("g4-standard-96", "us-central1-b", "FLEX_START"),
            ("a3-highgpu-2g", "us-central1-a", "FLEX_START"),
            ("a3-highgpu-2g", "us-central1-b", "FLEX_START"),
            ("a3-highgpu-1g", "us-central1-a", "SPOT"),
        ]
        # Wave 2 reuses the shared StockoutLedger and jumps straight to healthy a3-1g Spot!
        attempted.clear()
        train.remote()
        assert attempted == [("a3-highgpu-1g", "us-central1-a", "SPOT")]


def test_gcp_dead_boot_cooldown_persists_in_stockout_ledger(tmp_path):
    """Dead-boot zone is demoted in StockoutLedger across both replacement and next call."""
    repo, script = _make_repo(tmp_path)
    app = App(
        "boot-ledger",
        gcp_config=GcpConfig(
            project="p",
            zone="us-central1-a",
            fallback_zones=("us-central1-b",),
            no_address=True,
        ),
    )

    @app.function(image=Image.from_registry("python:3.12"))
    def work():
        return "ok"

    work.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    created_zones: list[str] = []
    launch_id = {"v": ""}

    def fake_cli(cmd, **kw):
        if "create" in cmd:
            zone = next(c.split("=", 1)[1] for c in cmd if c.startswith("--zone="))
            created_zones.append(zone)
            launch_id["v"] = next(c for c in cmd if c.startswith("--labels=")).split(
                "runplz-launch="
            )[1]
            return {
                "id": "88",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_id["v"]},
            }
        if "describe" in cmd:
            return {
                "id": "88",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": launch_id["v"]},
                "status": "RUNNING",
            }
        return None

    def fake_ssh(cfg, name):
        if cfg.zone == "us-central1-a":
            raise WorkerBootError(
                "silent serial", worker_released=False, reason="dead_boot_silent_serial"
            )
        return (f"u@{name}", ssh_common.SshOptions())

    with (
        mock.patch.object(gcp, "run_cli", side_effect=fake_cli),
        mock.patch.object(
            gcp, "instance_state", side_effect=["RUNNING", "DELETED", "RUNNING", "RUNNING"]
        ),
        mock.patch.object(gcp, "resolve_private_ssh", side_effect=fake_ssh),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(gcp, "apply_on_finish", return_value=True),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(ssh_common, "dispatch_to_target"),
    ):
        work.remote()
        assert created_zones == ["us-central1-a", "us-central1-b"]
        # Next call immediately avoids dead-booted us-central1-a!
        created_zones.clear()
        work.remote()
        assert created_zones == ["us-central1-b"]


def test_aws_fallback_subnets_and_spot_fallback_to_on_demand(tmp_path):
    """EC2 gains full multi-subnet, Spot->On-Demand, and StockoutLedger failover parity."""
    repo, script = _make_repo(tmp_path)
    app = App(
        "aws-failover",
        aws_config=AwsConfig(
            region="us-east-1",
            key_name="k",
            ami="ami-123",
            subnet_id="subnet-a",
            fallback_subnets=("subnet-b",),
            spot=True,
            spot_fallback_to_on_demand=True,
        ),
    )

    @app.function(image=Image.from_registry("python:3.12"), gpu="L4")
    def job():
        return "ok"

    job.module_file = str(script)
    app.bind("aws", repo_root=repo)

    wplan = job.worker_plan()
    assert wplan["spot_fallback_to_on_demand"] is True
    assert [c["subnet_id"] for c in wplan["placement_candidates"]] == ["subnet-a", "subnet-b"]

    launches: list[tuple[str, bool]] = []

    def fake_cli(cmd, **kw):
        subnet = cmd[cmd.index("--subnet-id") + 1]
        is_spot = "--instance-market-options" in cmd
        launches.append((subnet, is_spot))
        if is_spot:
            raise CloudCliError(
                "An error occurred (InsufficientInstanceCapacity) when calling the "
                "RunInstances operation: no spot"
            )
        return {
            "Instances": [
                {"InstanceId": "i-od12345", "Placement": {"AvailabilityZone": "us-east-1a"}}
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
        job.remote()

    assert launches == [
        ("subnet-a", True),
        ("subnet-b", True),
        ("subnet-a", False),
    ]


def test_slurm_multi_candidate_partition_and_gres_failover(tmp_path):
    """Slurm fails over across PlacementPolicy partitions/QoS/GRES on sbatch rejection (#522)."""
    repo, script = _make_repo(tmp_path)
    policy = PlacementPolicy(
        candidates=(
            PlacementCandidate(
                provider="slurm", zone="a100-gpu", qos="gpu_access", accelerator="gpu:a100:2"
            ),
            PlacementCandidate(
                provider="slurm", zone="l40-gpu", qos="gpu_access", accelerator="gpu:l40:2"
            ),
        ),
        failover_on_quota=True,
    )
    app = App(
        "slurm-failover",
        slurm_config=SlurmConfig(work_dir=str(tmp_path / "work"), poll_interval_s=0.01),
        placement_policy=policy,
    )

    @app.function(image=Image.from_registry("python:3.12"))
    def align():
        return "aligned"

    align.module_file = str(script)
    app.bind("slurm", outputs_dir=str(tmp_path / "out"), repo_root=repo)

    wplan = align.worker_plan()
    assert wplan["placement_candidates"] == [
        {"partition": "a100-gpu", "qos": "gpu_access", "gres": "gpu:a100:2"},
        {"partition": "l40-gpu", "qos": "gpu_access", "gres": "gpu:l40:2"},
    ]

    submitted_partitions: list[str] = []

    def fake_run(cmd, **kw):
        if cmd[0] == "bash" and "apptainer pull" in cmd[2]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "sbatch":
            text = Path(cmd[2]).read_text(encoding="utf-8")
            part = next(
                ln.split("=", 1)[1]
                for ln in text.splitlines()
                if ln.startswith("#SBATCH --partition=")
            )
            submitted_partitions.append(part)
            if part == "a100-gpu":
                raise subprocess.CalledProcessError(
                    1, cmd, stderr="sbatch: error: QOSMaxGRESPerUserLimit exceeded"
                )
            return subprocess.CompletedProcess(cmd, 0, "404\n", "")
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "sacct":
            return subprocess.CompletedProcess(
                cmd, 0, "404|COMPLETED|0:0|5||00:00:05|1|4096M|n1\n", ""
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_run):
        align.remote()

    assert submitted_partitions == ["a100-gpu", "l40-gpu"]
    # Second call remembers a100-gpu quota cooldown and submits directly to l40-gpu!
    submitted_partitions.clear()
    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_run):
        align.remote()
    assert submitted_partitions == ["l40-gpu"]


def test_placement_policy_and_failover_edge_cases():
    """Cover validation errors, purchase_models, zone rotation on pre-zoned lists, and errors."""
    fs = FlexStart(request_valid_for_seconds=120, max_run_seconds=3600)

    # PlacementCandidate edge validations + label display
    labeled = PlacementCandidate(
        provider="gcp", machine="g2-standard-8", zone="us-east1-b", qos="high", label="fast-l4"
    )
    assert labeled.display() == "fast-l4"
    with pytest.raises(ValueError, match="machine"):
        PlacementCandidate(provider="gcp", machine=" ")
    with pytest.raises(ValueError, match="flex_start"):
        PlacementCandidate(provider="gcp", machine="g4-standard-96", flex_start="bad")  # type: ignore[arg-type]

    # StockoutLedger validation & zero-TTL no-ops
    with pytest.raises(ValueError, match="default_stockout_cooldown_s"):
        StockoutLedger(default_stockout_cooldown_s=-1)
    ledger = StockoutLedger()
    ledger.record_stockout(labeled, cooldown_seconds=0)
    ledger.record_quota_exhausted(labeled, cooldown_seconds=0)
    ledger.record_dead_boot(labeled, cooldown_seconds=0)
    assert ledger.remaining_cooldown(labeled) == 0.0

    # PlacementPolicy validations
    for bad_kw in (
        {"candidates": "nope"},
        {"candidates": ("not-a-cand",)},
        {"zones": ("",)},
        {"rotate_zones": "yes"},
        {"purchase_models": "spot"},
        {"purchase_models": ("unknown",)},
        {"flex_start": "bad"},
        {"capacity_wait_seconds": -1},
        {"stockout_cooldown_seconds": -1},
        {"max_dead_boot_replacements": -1},
        {"failover_on_quota": "yes"},
    ):
        with pytest.raises(ValueError):
            PlacementPolicy(**bad_kw)  # type: ignore[arg-type]

    # Expansion with purchase_models + rotate_zones on pre-zoned default candidates
    defaults = [
        PlacementCandidate(provider="gcp", machine="g2-standard-8", zone="us-east1-b"),
        PlacementCandidate(provider="gcp", machine="g2-standard-8", zone="us-east1-c"),
        PlacementCandidate(provider="gcp", machine="g2-standard-8", zone="us-east1-b"),  # dup
    ]
    pol = PlacementPolicy(
        rotate_zones=True,
        purchase_models=("flex_start", "spot", "on_demand"),
        flex_start=fs,
    )
    expanded = pol.expand("gcp", defaults, rotation_index=1)
    assert [(c.zone, c.provisioning) for c in expanded] == [
        ("us-east1-c", "flex_start"),
        ("us-east1-b", "flex_start"),
        ("us-east1-c", "spot"),
        ("us-east1-b", "spot"),
        ("us-east1-c", "on_demand"),
        ("us-east1-b", "on_demand"),
    ]

    # AttemptOutcome & failover_allocate edge cases
    with pytest.raises(ValueError, match="AttemptOutcome.status"):
        AttemptOutcome("mystery")
    with pytest.raises(ValueError, match="at least one"):
        failover_allocate([], try_candidate=lambda *a: AttemptOutcome("allocated"))

    # All candidates already unsupported in ledger
    c1 = PlacementCandidate(provider="gcp", machine="m1", zone="z1")
    c2 = PlacementCandidate(provider="gcp", machine="m2", zone="z2")
    unsup_ledger = StockoutLedger()
    unsup_ledger.record_unsupported(c1)
    with pytest.raises(Exception, match="No supported placement"):
        failover_allocate(
            [c1], try_candidate=lambda *a: AttemptOutcome("allocated"), ledger=unsup_ledger
        )

    # All candidates fail with quota when failover_on_quota=True -> re-raises quota error
    with pytest.raises(RuntimeError, match="quota-boom"):
        failover_allocate(
            [c1, c2],
            try_candidate=lambda *a: AttemptOutcome("quota", error=RuntimeError("quota-boom")),
            failover_on_quota=True,
        )

    # Non-retriable error propagates immediately
    with pytest.raises(RuntimeError, match="hard-boom"):
        failover_allocate(
            [c1, c2],
            try_candidate=lambda *a: AttemptOutcome("error", error=RuntimeError("hard-boom")),
        )
    with pytest.raises(RuntimeError, match="Placement attempt failed"):
        failover_allocate([c1], try_candidate=lambda *a: AttemptOutcome("error"))

    # Unsupported with no attached error raises CapacityExhausted
    with pytest.raises(Exception, match="All placement candidates unsupported"):
        failover_allocate([c1], try_candidate=lambda *a: AttemptOutcome("unsupported"))

    # Quota without error when failover_on_quota=False raises RuntimeError
    with pytest.raises(RuntimeError, match="Quota exceeded"):
        failover_allocate([c1], try_candidate=lambda *a: AttemptOutcome("quota"))

    # Stockout with no attached error raises CapacityExhausted cleanly
    with pytest.raises(Exception, match="No worker created"):
        failover_allocate([c1], try_candidate=lambda *a: AttemptOutcome("capacity"))
