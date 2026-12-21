"""No provider credentials or billable actions needed."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from runplz import App, FlexStart, GcpConfig, Image, inventory, locality, quota, storage
from runplz.backends import gcp
from runplz.backends.provisioning import CloudCliError

G = inventory.Scope("gcp", "demo", "us-east1", ("us-east1-b", "us-east1-c"))
A = inventory.Scope("aws", "123456789012", "us-east-1", ("us-east-1a",), profile="demo")
B = inventory.Scope("brev", "demo", "east", ("z",))
GCE = dict(
    provider="gcp",
    project="demo",
    region=G.region,
    zone=G.zones[0],
    machine="a3-highgpu-1g",
    provisioning="spot",
)
AWS = dict(
    provider="aws", region=A.region, zone=A.zones[0], machine="g5.xlarge", provisioning="spot"
)


def job(gpu, **opts):
    app = App(
        "test", gcp_config=GcpConfig(project="demo", zone=G.zones[0], boot_disk_gb=100, **opts)
    )

    @app.function(image=Image.from_registry("python"), gpu=gpu)
    def work():
        pass

    return work


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_a3_and_g4(count):
    work = job("H100", flex_start=FlexStart(180, 600), subnet="sub", no_address=True)
    fn = work.with_options(min_gpus=count)
    cfg = fn.app.gcp_config
    candidate = fn.plan("gcp")["candidates"][0]
    machine = f"a3-highgpu-{count}g"
    assert candidate["machine"] == machine and candidate["local_ssd_gb"] == count * 750
    argv = gcp.build_create_command(cfg, fn, name="test", machine_type=machine, accelerator=None)
    assert "--network-interface=nic-type=GVNIC,subnet=sub,no-address" in argv
    assert "--instance-termination-action=DELETE" in argv
    assert not any("--local-ssd=" in arg for arg in argv)
    assert gcp.uses_iap(cfg)
    if count != 8:
        invalid = job("H100").with_options(min_gpus=count)
        report = invalid.plan("gcp")
        assert not report["ok"] and "requires Spot" in report["worker"]["error"]
        with pytest.raises(ValueError, match="requires Spot"):
            gcp.placements(invalid.app.gcp_config, invalid)
    fn = job("RTX PRO 6000").with_options(min_gpus=count)
    g4 = fn.plan("gcp")["candidates"][0]
    assert g4["gpu"] == "G4" and g4["gpu_memory_gb"] == 96
    assert g4["estimate"]["hourly_usd"]["machine"] == pytest.approx(4.5 * count, abs=0.002)
    assert g4["estimate"]["hourly_usd"]["boot"] == pytest.approx(0.0109589)
    argv = gcp.build_create_command(
        fn.app.gcp_config, fn, name="test", machine_type=g4["machine"], accelerator=None
    )
    assert "--boot-disk-type=hyperdisk-balanced" in argv
    assert "--image-family=common-cu129-ubuntu-2204-nvidia-580" in argv
    assert not any("--accelerator=" in arg for arg in argv)
    assert gcp.placement_policy(cfg, g4["machine"], None, 10)["local_ssd_gb"] == 1500 * count


def test_exclusions():
    fn = job(["G4", "A100", "L4"], exclude_gpus=("A100", "RTX-PRO-6000"))
    assert [c["gpu"] for c in fn.plan("gcp")["candidates"]] == ["L4"]
    cfg = fn.app.gcp_config
    with pytest.raises(CloudCliError):
        gcp.resolve_shapes(cfg, job("G4"))
    with pytest.raises(CloudCliError):
        gcp.resolve_shapes(cfg, job("RTX A6000"))
    with pytest.raises(ValueError, match="Unknown excluded"):
        gcp.gpu_excluded(replace(cfg, exclude_gpus=("fake",)), "T4")
    with pytest.raises(ValueError, match="Excluded"):
        gcp.placement_policy(cfg, "g4-standard-48", None, 0)
    cfg = replace(cfg, exclude_gpus=(), spot=True)
    for machine in ("a3-highgpu-1g", "g4-standard-48", "g4-standard-6"):
        with pytest.raises(ValueError):
            gcp.placement_policy(cfg, machine, None, 5000)
    with pytest.raises(ValueError, match="hyperdisk"):
        gcp.placement_policy(replace(cfg, boot_disk_type="pd-ssd"), "g4-standard-48", None, 0)
    with pytest.raises(ValueError, match="interface"):
        gcp.build_create_command(
            replace(cfg, network="a,b"),
            fn,
            name="m",
            machine_type="g4-standard-48",
            accelerator=None,
        )


@pytest.mark.parametrize(
    "model,metric",
    [
        ("flex_start", "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS"),
        ("on_demand", "GPU_FAMILY:NVIDIA_RTX_PRO_6000"),
        ("spot", "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS"),
    ],
)
def test_g4_admission(model, metric):
    fn = job(
        "G4",
        spot=model == "spot",
        flex_start=FlexStart(90, 1200) if model == "flex_start" else None,
    )
    c = fn.plan("gcp")["candidates"][0]
    data = dict(
        schema_version=1,
        provider="gcp",
        project="demo",
        region=G.region,
        observed_at=9,
        global_quotas={},
        regional_quotas={
            k: dict(limit=n, usage=0)
            for k, n in [(metric, 1), ("INSTANCES", 1), ("HDB_TOTAL_GB", 100)]
        },
    )
    assert quota.assess(c, data, now=10)["status"] == "fits"
    data["regional_quotas"][metric]["usage"] = 1
    assert quota.assess(c, data, now=10)["status"] == "exhausted"


@pytest.mark.parametrize(
    "kw",
    [
        dict(zones=[]),
        dict(zones=["us-west1-a"]),
        dict(provider="../foo"),
        dict(profile="not-aws"),
        dict(provider="aws"),
    ],
)
def test_scope(kw):
    with pytest.raises(ValueError):
        replace(G, **kw)


def test_gce_catalog():
    def read(*argv):
        zone = next(z for z in G.zones if z in " ".join(argv))
        assert "--project=demo" in argv
        if "accelerator-types" in argv:
            return json.dumps([dict(name="nvidia-tesla-t4", maximumCardsPerInstance=1, zone=zone)])
        if zone.endswith("c"):
            raise OSError()
        return json.dumps(
            [
                dict(name=m, zone="zones/" + zone, guestCpus=48, memoryMb=184320)
                for m in ("n1-standard-16", "g4-standard-48", "out-of-scope")
            ]
        )

    with patch.object(inventory, "_read", side_effect=read):
        sample = inventory.snapshot(G, ["n1-standard-16", "g4-standard-48"])
    first, second = sample["offerings"]
    assert first["attached"] == [dict(gpu="T4", gpu_memory_gb=16, counts=[1])]
    assert second["gpu"] == "G4" and second["nic_type"] == "GVNIC"
    assert sample["availability"] == "unknown" and inventory.status(sample) == "partial"
    assert inventory.status(sample, now=sample["observed_at"] + 3600) == "stale"
    assert inventory.status(sample, now=0) == "stale"
    assert inventory.snapshot(B, ["custom"])["status"] == "unsupported"
    with pytest.raises(ValueError):
        inventory.snapshot(G, [])
    with pytest.raises(ValueError):
        inventory.snapshot(G, ["x"], ttl_seconds=0)


def test_aws_catalog_and_score():
    machine = AWS["machine"]
    zone = A.zones[0]
    data = [
        dict(Account=A.account),
        dict(
            InstanceTypes=[
                dict(
                    InstanceType=machine,
                    VCpuInfo=dict(DefaultVCpus=4),
                    MemoryInfo=dict(SizeInMiB=16384),
                    GpuInfo={"Gpus": [dict(Name="A10G", Count=1, MemoryInfo={"SizeInMiB": 24576})]},
                    InstanceStorageInfo=dict(NvmeSupport="required"),
                )
            ]
        ),
        dict(
            InstanceTypeOfferings=[
                dict(InstanceType=machine, Location=z) for z in (zone, "unknown")
            ]
        ),
        dict(Account=A.account),
        dict(AvailabilityZones=[dict(ZoneName=zone, ZoneId="east-2")]),
        dict(SpotPlacementScores=[dict(Region=A.region, AvailabilityZoneId="east-2", Score=8)]),
    ]
    with patch.object(inventory, "_read", side_effect=[json.dumps(d) for d in data]) as read:
        sample = inventory.snapshot(A, [machine])
        assert sample["status"] == "observed" and sample["allocation"] == "unknown"
        (row,) = sample["offerings"]
        assert row["accelerators"][0]["gpu_memory_gb"] == 24 and row["nvme"] == "required"
        forecast = inventory.forecast(A, AWS)
        assert forecast["placement_score"] == 8 and "uptime_seconds" not in forecast
        assert all("--profile" in c.args and A.region in c.args for c in read.call_args_list)
    with patch.object(inventory, "_read", return_value="{}") as read, pytest.raises(ValueError):
        inventory.snapshot(A, [machine])
    assert read.call_count == 1


@pytest.mark.parametrize(
    "model,wait", [("spot", None), ("flex_start", "1800s"), ("flex_start", "999999999s")]
)
def test_advice(model, wait):
    c = {**GCE, "provisioning": model, "worker_lifetime_seconds": 1800}
    if model == "spot":
        c.update(
            machine="n1-standard-8", accelerator="type=nvidia-tesla-t4,count=2", local_ssd_gb=750
        )
    shard = dict(
        instanceCount=2,
        machineType=c["machine"],
        zone="zones/us-east1-b",
        provisioningModel=model.upper(),
    )
    reply = dict(
        recommendations=[
            dict(
                shards=[shard],
                scores=dict(obtainability=0.9, estimatedUptime="600s", estimatedWaitDuration=wait),
            )
        ]
    )
    with (
        patch.object(inventory, "_read", return_value="do-not-emit"),
        patch("http.client.HTTPSConnection") as http,
    ):
        client = http.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(reply)
        sample = inventory.forecast(G, c, vm_count=2)
        assert inventory.status(sample) == "observed" and "do-not-emit" not in json.dumps(sample)
        method, path, body, headers = client.request.call_args.args
        assert method == "POST" and "demo/regions/us-east1/advice/capacity" in path
        request = json.loads(body)
        assert request["size"] == 2 and request["distributionPolicy"]["zones"] == [
            dict(zone="zones/us-east1-b")
        ]
        if wait:
            assert request["instanceProperties"]["scheduling"]["maxRunDuration"] == "1800s"
            assert "uptime_seconds" not in sample and "obtainability" not in sample
            assert sample["wait_upper_seconds"] == (None if wait.startswith("9") else 1800)
        else:
            choice = request["instanceFlexibilityPolicy"]["instanceSelections"]["choice"]
            assert choice["guestAccelerators"] == [
                dict(acceleratorCount=2, acceleratorType="nvidia-tesla-t4")
            ]
            assert len(choice["disks"]) == 2
            assert sample["obtainability"] == 0.9 and sample["uptime_seconds"] == 600
            assert "wait_upper_seconds" not in sample
        for key in shard:
            response.read.return_value = json.dumps(
                dict(
                    recommendations=[
                        dict(reply["recommendations"][0], shards=[{**shard, key: "wrong"}])
                    ]
                )
            )
            assert inventory.forecast(G, c, vm_count=2)["status"] == "missing"
        response.status = 400
        assert inventory.forecast(G, c)["status"] == "unsupported"
        response.status = 403
        assert inventory.forecast(G, c)["status"] == "unavailable"


def test_offline_and_scope_guards():
    with patch.object(inventory, "_read", side_effect=OSError) as read:
        assert job("H100", spot=True).plan("gcp")["ok"]
        for key in ("region", "zone", "provider", "project"):
            with pytest.raises(ValueError):
                inventory.forecast(G, {**GCE, key: "other"})
        with pytest.raises(ValueError):
            inventory.forecast(G, GCE, vm_count=0)
        for invalid in (dict(accelerator="bad"), dict(local_ssd_gb=1)):
            with pytest.raises(ValueError):
                inventory.forecast(G, {**GCE, **invalid})
        assert inventory.forecast(G, dict(GCE, provisioning="on_demand"))["status"] == "unsupported"
        assert (
            inventory.forecast(
                G, job("T4", flex_start=FlexStart(90, 600)).plan("gcp")["candidates"][0]
            )["status"]
            == "unsupported"
        )
        read.assert_not_called()
        assert inventory.forecast(G, GCE)["status"] == "unavailable"


@pytest.mark.parametrize(
    "kind,location",
    [
        ("zone", "us-east1-b"),
        ("region", "US-EAST1"),
        ("multi-region", "US"),
        ("dual-region", "NAM4"),
    ],
)
def test_live_bucket(kind, location):
    row = dict(
        name="objects",
        projectNumber="5",
        locationType=kind,
        location=location,
        customPlacementConfig={"dataLocations": ["US-EAST1", "US-CENTRAL1"]},
    )
    ref = storage.ref("gs://objects/private/file", version="123")
    with patch.object(
        inventory, "_read", side_effect=[json.dumps(dict(projectNumber=5)), json.dumps(row)]
    ) as read:
        result = locality.resolve(ref, live_scope=G)
        assert result["pinned"] and result["status"] == "observed"
        assert "private" not in str(read.call_args_list) + str(result)
        assert "gs://objects" in read.call_args.args
        if kind in ("dual-region", "multi-region"):
            assert not result["zone"] and not result["region"]
            q = locality.quote(result, locality.site(G), 10, rates={})
            assert q["route"] == "multi_region" and q["total_usd"] is None
        else:
            assert result["region"] == G.region
    with (
        patch.object(inventory, "_read", side_effect=['{"projectNumber": 6}', json.dumps(row)]),
        pytest.raises(ValueError),
    ):
        locality.resolve(ref, live_scope=G)


def test_bucket_scope():
    ref = storage.ref("s3://objects/private/path/")
    with patch.object(
        inventory,
        "_read",
        side_effect=[json.dumps(dict(Account=A.account)), '{"LocationConstraint":null}'],
    ) as read:
        result = locality.resolve(ref, live_scope=A)
        assert result["region"] == "us-east-1" and not result["pinned"]
        assert "--expected-bucket-owner" in read.call_args.args
    with (
        patch.object(
            inventory,
            "_read",
            side_effect=[json.dumps(dict(Account=A.account)), '{"LocationConstraint":"EU"}'],
        ),
        pytest.raises(ValueError),
    ):
        locality.resolve(ref, live_scope=A)
    with patch.object(inventory, "_read", side_effect=OSError):
        assert locality.resolve(ref, live_scope=A)["status"] == "unavailable"
    prof = storage.profile("example", "s3", region="us-east-1")
    assert locality.resolve(ref, profile=prof)["status"] == "declared"
    with pytest.raises(ValueError):
        locality.resolve(ref, profile=replace(prof, region="eu-west-1"), live_scope=A)
    with pytest.raises(ValueError):
        locality.resolve(ref, profile=storage.profile("example", "gs"))
    with pytest.raises(ValueError):
        locality.resolve(ref, live_scope=G)
    with pytest.raises(ValueError):
        locality.site(A, kind="scratch", zone="us-east-1b")


def test_directed_quotes():
    source = locality.site(G, zone=G.zones[0], kind="shared")
    dest = locality.site(G, zone=G.zones[1], kind="scratch")
    card = dict(
        status="observed",
        observed_at=dest["observed_at"],
        ttl_seconds=60,
        origin="published tariff",
        usd_per_gib=dict(egress=0.01, ingress=0, nat=0, retrieval=0.02),
    )
    rates = {locality.route_key(source, dest): card}
    q = locality.quote(source, dest, 2**31, rates=rates)
    assert q["route"] == "cross_zone" and q["total_usd"] == 0.06
    assert q["components"]["ingress"]["usd"] == 0
    assert locality.quote(dest, source, 2**31, rates=rates)["total_usd"] is None
    assert (
        locality.quote(source, dest, 10, rates=rates, now=dest["observed_at"] + 61)["rate_status"]
        == "stale"
    )
    assert (
        locality.quote(source, locality.site(A), 1, rates=rates)["route"] == "cross_provider_egress"
    )
    other = replace(G, region="us-west1", zones=("us-west1-b",))
    assert locality.quote(source, locality.site(other), 1, rates=rates)["route"] == "cross_region"
    assert locality.quote(source, dest, None, rates=rates)["total_usd"] is None
    assert (
        locality.quote(locality.resolve(storage.ref("gs://b/file")), dest, 1, rates=rates)[
            "rate_status"
        ]
        == "unknown_location"
    )
    del card["usd_per_gib"]["nat"]
    assert locality.quote(source, dest, 1, rates=rates)["unknown"] == ["nat"]
    card["usd_per_gib"]["nat"] = -1
    with pytest.raises(ValueError):
        locality.quote(source, dest, 1, rates=rates)
    with pytest.raises(ValueError):
        locality.quote(source, dest, -1, rates=rates)


def test_a2_one_zone_flex():
    fn = job(
        "A100", flex_start=FlexStart(1200, 7200), no_address=True, subnet="private"
    ).with_options(min_gpus=4)
    (row,) = fn.plan("gcp")["candidates"]
    assert row["machine"] == "a2-highgpu-4g" and row["zone"] == G.zones[0]
    assert row["worker_lifetime_seconds"] == 7200 and row["provisioning"] == "flex_start"
    assert not row["estimate"]["rate_available"]
    cmd = gcp.build_create_command(
        fn.app.gcp_config, fn, name="vm", machine_type=row["machine"], accelerator=None
    )
    assert {
        "--subnet=private",
        "--no-address",
        "--request-valid-for-duration=1200s",
        "--max-run-duration=7200s",
    } <= set(cmd)
    assert "--provisioning-model=SPOT" not in cmd
    for machine, accel in [
        ("n1-standard-1", "type=nvidia-tesla-t4,count=4"),
        ("n1-unknown", "type=nvidia-tesla-t4,count=1"),
    ]:
        with pytest.raises(ValueError):
            gcp.placement_policy(fn.app.gcp_config, machine, accel, None)
