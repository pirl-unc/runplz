"""Offline planning against the same backend selectors used during launch."""

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import App, AwsConfig, GcpConfig, Image, cli, storage
from runplz.backends import aws, gcp


@pytest.fixture
def work():
    app = App(
        "example",
        gcp_config=GcpConfig(
            project="p", zone="us-east1-b", fallback_zones=("us-east1-c",), boot_disk_gb=20
        ),
        aws_config=AwsConfig(region="us-east-1", key_name="k"),
    )

    @app.function(image=Image.from_registry("python"), gpu=["L4", "T4"], min_cpu=4, min_memory=15)
    def launch():
        pass

    return launch


@pytest.fixture
def prices():
    rates = dict(
        machines={"g2-standard-4": 1.5, "n1-standard-4": 1},
        gpus={"T4": 0.5, "L4": 20},
        boot_gb={"pd-balanced": 0.001},
        local_ssd_gb=0.001,
        startup_seconds=5,
        minimum_seconds=60,
        rounding_seconds=10,
        transfer_per_gib={"cross_provider_egress": 0.09, "same_region": 0},
    )
    return {"as_of": "2026-12-01", "rates": {"gcp/us-east1/on_demand": rates}}


def test_plan_uses_real_selection_and_costs(work, prices):
    storage.profile("objects", "s3", region="us-west-2", register=True)
    try:
        fn = work.with_options(
            local_nvme_gb=376,
            volumes={"/data": storage.volume("s3://in/data", mode="stage", profile="objects")},
        )
        with mock.patch("subprocess.run", side_effect=AssertionError("network")):
            report = fn.plan(
                "gcp",
                duration_seconds=(10, 60),
                prices=prices,
                size_estimates={"/data": 2**30},
                n_shards=5,
                max_concurrency=2,
            )
        assert report == json.loads(json.dumps(report))
        assert report["transfers"][0]["cost_class"] == "cross_provider_egress"
        assert report["bytes_by_mover"]["worker"] == 2**30
        assert report["summary"]["transfer_usd"] == pytest.approx([0.45, 0.45])
        assert report["summary"]["total_usd"] == pytest.approx(
            [5 * (0.09 + 2.27 * t / 3600) for t in (60, 70)]
        )
        placements = report["candidates"]
        assert [(c["machine"], c["accelerator"], c["zone"]) for c in placements] == gcp.placements(
            fn.app.gcp_config, fn
        )
        assert [c["gpu_bundled"] for c in placements] == [True, True, False, False]
        for item in placements:
            est = item["estimate"]
            assert est["billable_seconds"] == [60, 70]
            assert est["transfer_usd"] == 0.09
            assert est["total_usd"] == pytest.approx([0.09 + 2.27 * t / 3600 for t in (60, 70)])
            assert item["local_ssd_gb"] == 750 and item["gpu_count"] == 1 and item["vcpus"] == 4
        assert (
            fn.plan("gcp", prices=prices, duration_seconds=120)["candidates"][0]["estimate"][
                "transfer_usd"
            ]
            is None
        )
    finally:
        storage.unregister_profile("objects")


def test_unpriced_and_missing_location(work, prices):
    with pytest.raises(ValueError, match="Bind"):
        work.plan()
    for backend in ("slurm", "local", "modal", "brev", "ssh", "colab"):
        item = work.plan(backend, prices=prices, duration_seconds=10)["candidates"][0]
        assert item["selection"] == "delegated"
        assert item["estimate"]["total_usd"] is None
    assert not work.plan("cloudflare")["ok"]
    cfg = work.app.gcp_config
    work.app.gcp_config = None
    assert work.plan("gcp")["candidates"][0]["region"] is None
    from dataclasses import replace

    work.app.gcp_config = replace(cfg, spot=True)
    item = work.plan("gcp", prices=prices, duration_seconds=120)["candidates"][0]
    assert item["provisioning"] == "spot" and not item["estimate"]["billable_seconds"]
    work.app.gcp_config = cfg
    assert work.plan("gcp", prices=prices)["candidates"][0]["estimate"]["allocation_usd"] is None
    awsfn = work.with_options(min_disk=16, local_nvme_gb=100)
    for item in awsfn.plan("aws", duration_seconds=40)["candidates"]:
        assert item["machine"] in aws.resolve_instance_types(work.app.aws_config, awsfn)
        assert item["boot_gb"] == 116 and item["gpu_bundled"]
    for invalid in (-1, [7, 2], float("nan")):
        with pytest.raises(ValueError):
            work.plan("gcp", duration_seconds=invalid)
    with pytest.raises(ValueError):
        work.plan("gcp", prices={})
    prices["rates"]["gcp/us-east1/on_demand"]["rounding_seconds"] = 0
    with pytest.raises(ValueError):
        work.plan("gcp", prices=prices, duration_seconds=1)


def test_cli_prices(tmp_path, prices, capsys):
    job = tmp_path / "run.py"
    job.write_text("""from runplz import App,Image,GcpConfig
app=App('example',gcp_config=GcpConfig(project="p",zone="us-east1-b",boot_disk_gb=20))
@app.function(image=Image.from_registry("python"),gpu="L4")
def run():
    pass
""")
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(prices))
    args = ["plan", "gcp", str(job), "--prices", str(path), "--duration-seconds", "120"]
    assert cli.main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["candidates"][0]["estimate"]["billable_seconds"] == [130, 130]
    assert cli.main(args) == 0
    path.write_text("no")
    assert cli.main(args) == 2


def test_quota_headroom_concurrency_and_scope(work, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from runplz import quota

    app = work.app
    app.gcp_config = replace(app.gcp_config, boot_disk_type="pd-ssd")
    job = work.with_options(gpu="T4", min_gpus=2, local_nvme_gb=400)
    data = dict(
        schema_version=1,
        project="p",
        provider="gcp",
        region="us-east1",
        observed_at=time.time(),
        global_quotas={
            "GPUS_ALL_REGIONS": {"limit": 5, "usage": 2},
            "CPUS_ALL_REGIONS": {"limit": 500, "usage": 0},
        },
        regional_quotas={
            m: {"limit": n, "usage": 0}
            for m, n in [
                ("NVIDIA_T4_GPUS", 8),
                ("CPUS", 64),
                ("SSD_TOTAL_GB", 200),
                ("LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/N1", 800),
                ("INSTANCES", 50),
            ]
        },
    )
    info = job.plan("gcp", quota_snapshot=data)
    choice = info["candidates"][0]
    assert choice["quota"]["status"] == "fits" and choice["gpu_count"] == 2
    assert choice["quota"]["availability"] == "unknown"
    ledger = quota.Reservations()
    with ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(lambda _: ledger.reserve(choice, data), range(8)))
    assert [v["status"] for v in decisions].count("fits") == 1
    assert [v["status"] for v in decisions].count("exhausted") == 7
    ledger.release(next(r["reservation"] for r in decisions if "reservation" in r))
    assert ledger.reserve(choice, data)["status"] == "fits"
    other = {**choice, "region": "other"}
    check = quota.assess(choice, data, pending=[other])
    assert check["status"] == "exhausted"
    assert [v["pending"] for v in check["checks"] if v["metric"] == "NVIDIA_T4_GPUS"] == [0]
    assert quota.assess(other, data)["status"] == "unknown"
    assert quota.assess(choice, data, now=data["observed_at"] + 301)["status"] == "unknown"
    with pytest.raises(ValueError):
        quota.assess(choice, data, max_age=-1)
    with pytest.raises(ValueError):
        job.plan("gcp", live_quota=True, quota_snapshot=data)
    with mock.patch.object(quota.subprocess, "run", side_effect=OSError("denied")) as calls:
        assert job.plan("slurm", live_quota=True)["candidates"][0]["quota"]["status"] == "unknown"
        calls.assert_not_called()
        assert job.plan("gcp", live_quota=True)["candidates"][0]["quota"]["status"] == "unknown"
        assert calls.call_count == 2

    def read(cmd, **kw):
        scope = "regional_quotas" if "regions" in cmd else "global_quotas"
        return SimpleNamespace(
            stdout=json.dumps({"quotas": [dict(metric=m, **v) for m, v in data[scope].items()]})
        )

    with mock.patch.object(quota.subprocess, "run", side_effect=read):
        assert job.plan("gcp", live_quota=True)["candidates"][0]["quota"]["status"] == "fits"
    spot = {**choice, "provisioning": "spot"}
    assert quota.assess(spot, data)["status"] == "unknown"
    assert any(
        r["metric"] == "PREEMPTIBLE_NVIDIA_T4_GPUS" for r in quota.assess(spot, data)["checks"]
    )
    assert (
        quota.assess({**choice, "gpu_bundled": True, "boot_type": "pd-standard"}, data)["status"]
        == "unknown"
    )


def test_quota_and_validation_never_retry(work, tmp_path):
    from runplz.backends.provisioning import CloudCliError

    work.app.bind("gcp", repo_root=tmp_path)
    work.module_file = str(tmp_path / "task.py")
    (tmp_path / "task.py").touch()
    for err, kind in [("permission denied", "validation"), ("Quota exceeded, try again", "quota")]:
        exc = CloudCliError(err)
        assert exc.kind == kind
        with mock.patch.object(gcp, "run_cli", side_effect=exc) as cmd:
            with pytest.raises(CloudCliError):
                work.remote(retries=2)
            assert cmd.call_count == 1
    assert CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED").kind == "capacity"
    assert CloudCliError("connection reset").kind == "unknown"
