"""Read-only EC2 observations and paid-dispatch boundaries, entirely simulated."""

import json
import subprocess
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from runplz import App, AwsConfig, GcpConfig, Image, inventory, quota
from runplz.backends import aws, gcp, provisioning

SCOPE = inventory.Scope("aws", "123456789012", "us-east-1", ("us-east-1a", "us-east-1b"), "work")
SUBNET = "subnet-123abc"
ZONE = "us-east-1a"
ZONE_ID = "use1-az3"
G = "Running On-Demand G and VT instances"
P = "Running On-Demand P instances"
SPOT = "All G and VT Spot Instance Requests"
CPU = "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances"


@pytest.fixture
def site(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    data = {
        "get-caller-identity": {"Account": SCOPE.account},
        "describe-subnets": {
            "Subnets": [
                dict(
                    SubnetId=SUBNET,
                    State="available",
                    AvailabilityZone=ZONE,
                    AvailabilityZoneId=ZONE_ID,
                    OwnerId=SCOPE.account,
                )
            ]
        },
        "describe-availability-zones": {
            "AvailabilityZones": [dict(RegionName=SCOPE.region, ZoneName=ZONE, ZoneId=ZONE_ID)]
        },
        "get-spot-placement-scores": {
            "SpotPlacementScores": [dict(Region=SCOPE.region, AvailabilityZoneId=ZONE_ID, Score=7)]
        },
        "list-service-quotas": {
            "Quotas": [
                dict(
                    QuotaName=name,
                    QuotaCode="L-" + str(i),
                    Value=12,
                    UsageMetric=dict(
                        MetricName="ResourceCount",
                        MetricNamespace="AWS/Usage",
                        MetricDimensions=dict(Class=str(i)),
                    ),
                )
                for i, name in enumerate((G, P, SPOT, CPU))
            ]
        },
        "get-metric-statistics": {
            "Datapoints": [
                dict(Timestamp=datetime.now(timezone.utc).isoformat(), Maximum=8),
                dict(Timestamp="2021-01-01T00:00:00Z", Maximum=1),
            ]
        },
    }

    def read(*cmd):
        assert cmd[0] == "aws" and cmd[cmd.index("--profile") + 1] == "work"
        assert cmd[cmd.index("--region") + 1] == SCOPE.region
        payload = data[cmd[2]]
        if isinstance(payload, Exception):
            raise payload
        return json.dumps(payload)

    monkeypatch.setattr(inventory, "_read", read)
    return data


@pytest.fixture
def task(site, tmp_path):
    pin = inventory.resolve_subnet(SCOPE, SUBNET)
    app = App(
        "example",
        aws_config=AwsConfig(region=SCOPE.region, key_name="k", placement=pin, ami="ami-1"),
        gcp_config=GcpConfig(project="demo", zone="us-east1-b"),
    )

    @app.function(image=Image.from_registry("python:3.12"), gpu=["L4", "T4"])
    def job(x):
        return x

    (tmp_path / "job.py").touch()
    job.module_file = str(tmp_path / "job.py")
    app.bind("local", repo_root=tmp_path, group_id="mixed")
    return job


@pytest.mark.parametrize(
    "action,key,value",
    [
        ("describe-subnets", "SubnetId", "subnet-abc"),
        ("describe-subnets", "OwnerId", "000000000000"),
        ("describe-subnets", "AvailabilityZone", "us-east-1c"),
        ("describe-subnets", "State", "pending"),
        ("describe-availability-zones", "ZoneId", "use1-az1"),
        ("describe-availability-zones", "RegionName", "us-east-2"),
    ],
)
def test_out_of_scope_cannot_launch(site, task, monkeypatch, action, key, value):
    next(iter(site[action].values()))[0][key] = value
    run = Mock()
    monkeypatch.setattr(aws, "run_cli", run)
    with pytest.raises(ValueError):
        task.for_backend("aws").remote(1)
    run.assert_not_called()


def test_account_and_freshness(site, task):
    config = task.app.aws_config
    for overrides in (dict(region="eu-west-1"), dict(subnet_id="subnet-999"), dict(placement={})):
        with pytest.raises(ValueError):
            replace(config, **overrides)
    with pytest.raises(ValueError):
        inventory.resolve_subnet(SCOPE, "--bad")
    with pytest.raises(ValueError, match="account"):
        inventory.resolve_subnet(replace(SCOPE, account="999999999999"), SUBNET)
    site["describe-subnets"] = PermissionError()
    with pytest.raises(ValueError, match="verify"):
        inventory.resolve_subnet(SCOPE, SUBNET)
    task.app.aws_config = replace(config, placement=replace(config.placement, observed_at=0))
    assert "Expired" in task.plan("aws")["worker"]["error"]
    with pytest.raises(ValueError, match="Expired"):
        task.for_backend("aws").remote(1)


def test_plan_forecast_and_quota(task, site):
    job = task.with_options(backend_config={"aws": {"spot": True}}).for_backend("aws")
    plan = job.plan(live_quota=True)
    assert plan["ok"]
    assert not plan["worker"]["lifetime"]["survives_launcher_loss"]
    assert not plan["worker"]["lifetime"]["worker_bound_supported"]
    assert [c["machine"] for c in plan["candidates"]] == ["g6.xlarge", "g4dn.xlarge"]
    for c in plan["candidates"]:
        assert (c["project"], c["subnet_id"], c["zone"], c["zone_id"]) == (
            SCOPE.account,
            SUBNET,
            ZONE,
            ZONE_ID,
        )
        assert c["quota"]["status"] == "fits" and c["quota"]["availability"] == "unknown"
        assert c["quota"]["checks"][0]["metric"] == SPOT
        assert inventory.forecast(SCOPE, c)["placement_score"] == 7
    with pytest.raises(ValueError, match="outside"):
        inventory.forecast(SCOPE, dict(c, zone_id="use1-az1"))
    with pytest.raises(ValueError, match="outside"):
        quota.snapshot(dict(c, zone="us-east-1c"), scope=SCOPE)
    with pytest.raises(ValueError, match="launcher"):
        task.for_backend("aws", worker_lifetime_seconds=600)
    site["describe-subnets"]["Subnets"][0]["AvailabilityZoneId"] = "use1-az1"
    site["describe-availability-zones"]["AvailabilityZones"][0]["ZoneId"] = "use1-az1"
    with pytest.raises(ValueError, match="changed"):
        job.remote(1)


def test_regional_reservations(task, site, tmp_path):
    first, other = task.plan("aws")["candidates"]
    hp = task.with_options(gpu="V100").plan("aws")["candidates"][0]
    cpu = task.with_options(gpu=None).plan("aws")["candidates"][0]
    spot = dict(first, provisioning="spot")
    data = quota.snapshot(first, scope=SCOPE, alternatives=[hp, spot, cpu])
    assert set(data["regional_quotas"]) == {G, P, CPU, SPOT}
    ledger = quota.Reservations(tmp_path / "claims.db")
    initial = ledger.reserve(first, data)
    assert initial["checks"][0]["headroom"] == 4 and initial["status"] == "fits"
    other = dict(other, zone="us-east-1b")
    blocked = ledger.reserve(other, data)
    assert blocked["status"] == "exhausted" and blocked["checks"][0]["pending"] == 4
    assert ledger.reserve(spot, data)["status"] == "fits"
    assert ledger.reserve(cpu, data)["status"] == "fits"
    expensive = ledger.reserve(hp, data)
    assert expensive["status"] == "exhausted" and expensive["checks"][0]["pending"] == 0
    assert expensive["checks"][0]["requested"] == 8
    ledger.release(initial["reservation"])
    assert ledger.reserve(other, data)["status"] == "fits"
    for change in [dict(vcpus=1), dict(machine="unknown.4xlarge"), dict(project="999999999999")]:
        assert quota.assess(dict(first, **change), data)["status"] == "unknown"


@pytest.mark.parametrize("failure", ["denied", "missing", "empty", "stale", "future", "limit"])
def test_incomplete_quota_never_grants_a_slot(task, site, failure):
    if failure == "missing":
        del site["list-service-quotas"]["Quotas"][0]["UsageMetric"]
    elif failure == "limit":
        site["list-service-quotas"] = PermissionError()
    elif failure == "empty":
        site["get-metric-statistics"]["Datapoints"] = []
    elif failure == "denied":
        site["get-metric-statistics"] = PermissionError()
    else:
        now = time.time() + (-600 if failure == "stale" else 600)
        site["get-metric-statistics"]["Datapoints"][0]["Timestamp"] = datetime.fromtimestamp(
            now, timezone.utc
        ).isoformat()
    result = task.plan("aws", live_quota=True)["candidates"][0]["quota"]
    assert result["status"] == "unknown" and result["checks"][0]["headroom"] is None
    if failure != "limit":
        assert result["checks"][0]["limit"] == 12


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"Instances": [{}]},
        {"Instances": [{"InstanceId": "i-1"}]},
        "AccessDenied",
        "InsufficientInstanceCapacity and timeout",
        "SpotMaxPriceTooLow",
        "VcpuLimitExceeded",
        "connection reset",
        OSError("lost"),
    ],
)
def test_ambiguous_create_cannot_replay(task, monkeypatch, response):
    run = Mock(return_value=response)
    if isinstance(response, str):
        run.side_effect = provisioning.CloudCliError(response)
    if isinstance(response, Exception):
        run.side_effect = response
    monkeypatch.setattr(aws, "run_cli", run)
    with pytest.raises(provisioning.ProvisioningError) as failed:
        task.for_backend("aws").remote(1, retries=2)
    assert not isinstance(failed.value, provisioning.CapacityExhausted)
    assert run.call_count == 1


def test_capacity_is_typed_only_after_all_approved_rejections(task, monkeypatch):
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        assert kwargs["env"]["AWS_MAX_ATTEMPTS"] == "1"
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "An error occurred "
            "(InsufficientInstanceCapacity) when calling the RunInstances operation: no stock",
        )

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(provisioning.CapacityExhausted) as failed:
        task.for_backend("aws").remote(1, retries=2)
    assert failed.value.worker_created is False and failed.value.attempts == 2
    assert [cmd[cmd.index("--instance-type") + 1] for cmd in commands] == [
        "g6.xlarge",
        "g4dn.xlarge",
    ]


@pytest.mark.parametrize("outcome", ["delete", "stop", "wrong-token", "wrong-owner", "timeout"])
def test_scoped_release_requires_owned_instance_and_confirmation(task, monkeypatch, outcome):
    events = []
    commands = []
    instance = {}

    def run(cmd, **kwargs):
        commands.append(cmd)
        assert cmd[cmd.index("--profile") + 1] == "work"
        if cmd[2] == "run-instances":
            assert cmd[cmd.index("--subnet-id") + 1] == SUBNET
            if "g6.xlarge" in cmd:
                raise provisioning.CloudCliError("InsufficientInstanceCapacity")
            instance.update(
                InstanceId="i-123",
                ClientToken=cmd[cmd.index("--client-token") + 1],
                InstanceType="g4dn.xlarge",
                Placement=dict(AvailabilityZone=ZONE),
                SubnetId=SUBNET,
            )
            return {"Instances": [instance]}
        if cmd[2] == "describe-instances":
            if "--query" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "192.0.2.1", "")
            if outcome == "wrong-token":
                instance["ClientToken"] = "someone-else"
            owner = SCOPE.account if outcome != "wrong-owner" else "000000000000"
            return {"Reservations": [dict(Instances=[instance], OwnerId=owner)]}
        if "instance-terminated" in cmd and outcome == "timeout":
            raise provisioning.CloudCliError("Timed out")

    def vm(**kw):
        try:
            target, _ = kw["provision"]()
            assert target == "ubuntu@192.0.2.1"
        finally:
            kw["teardown"]()

    monkeypatch.setattr(aws, "run_cli", run)
    monkeypatch.setattr(aws, "run_on_provisioned_vm", vm)
    monkeypatch.setattr(aws.monitor, "event", lambda *args, **fields: events.append(fields))
    job = task.with_options(
        backend_config={"aws": {"on_finish": "stop" if outcome == "stop" else "delete"}}
    )
    job.for_backend("aws").remote(1)
    assert events[0]["zone_id"] == ZONE_ID
    if outcome.startswith("wrong"):
        assert not any(cmd[2] in ("terminate-instances", "stop-instances") for cmd in commands)
    else:
        assert commands[-2][2] == ("stop-instances" if outcome == "stop" else "terminate-instances")
        assert commands[-1][3] == (
            "instance-stopped" if outcome == "stop" else "instance-terminated"
        )
    assert events[-1]["teardown"] == ("released" if outcome in ("delete", "stop") else "failed")


def test_parallel_independent_dispatch(task, monkeypatch):
    barrier = threading.Barrier(2)

    def run(app, function, args, kwargs, **options):
        barrier.wait(timeout=5)
        return app._backend, function.gpu, options["outputs_dir"], args

    for driver in (aws, gcp):
        monkeypatch.setattr(driver, "run", run)
    first = task.with_options(gpu="T4").for_backend("aws", outputs_dir="east")
    second = task.with_options(gpu="L4").for_backend("gcp", outputs_dir="west")
    assert first.plan()["candidates"][0]["machine"] == "g4dn.xlarge"
    assert second.plan()["candidates"][0]["machine"] == "g2-standard-4"
    assert first.app.group_id == second.app.group_id == "mixed"
    a = first.spawn(1, outputs_subdir="a")
    b = second.spawn(2, outputs_subdir="b")
    try:
        assert a.get() == ("aws", "T4", "east/a", [1])
        assert b.get() == ("gcp", "L4", "west/b", [2])
    finally:
        first.app.shutdown_spawn_pool()
        second.app.shutdown_spawn_pool()
    assert task.app._backend == "local" and task.app.functions == {"job": task}
    assert task.app._spawn_executor is None
    assert list(task.gpu) == ["L4", "T4"]
    assert task.app._backend_kwargs["outputs_dir"] == "out"


def test_for_backend_keeps_required_deadline(task):
    bounded = task.for_backend("gcp", worker_lifetime_seconds=900)
    with pytest.raises(ValueError, match="launcher loss"):
        bounded.for_backend("aws")
    with pytest.raises(ValueError, match="host"):
        task.for_backend("ssh")
    task.app.worker_pool = object()
    with pytest.raises(ValueError, match="worker scope"):
        task.for_backend("aws")


def test_scoped_dry_run_is_offline(task, monkeypatch, capsys):
    read = Mock(side_effect=AssertionError("unexpected probe"))
    monkeypatch.setattr(inventory, "_read", read)
    task.with_options(backend_config={"aws": {"dry_run": True}}).for_backend("aws").remote(1)
    read.assert_not_called()
    text = capsys.readouterr().out
    for arg in ("--profile work", "--subnet-id " + SUBNET, "nothing was created"):
        assert arg in text


def test_transport_failure_after_rejection_is_inconclusive(task, monkeypatch):
    run = Mock(
        side_effect=[
            provisioning.CloudCliError("InsufficientInstanceCapacity"),
            provisioning.CloudCliError("timed out"),
        ]
    )
    monkeypatch.setattr(aws, "run_cli", run)
    with pytest.raises(provisioning.ProvisioningError) as error:
        task.for_backend("aws").remote(1, retries=2)
    assert run.call_count == 2
    assert not isinstance(error.value, provisioning.CapacityExhausted)
