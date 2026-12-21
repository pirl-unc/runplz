"""Check provider VM specifications without launching instances."""

from dataclasses import replace

import pytest

from runplz import Accelerator, App, GcpConfig, Image, inventory, quota
from runplz.backends import gcp
from runplz.planning import hardware


def job(**options):
    app = App(
        "demo", gcp_config=GcpConfig(project="p", zone="us-east1-b", boot_disk_gb=100, **options)
    )

    @app.function(image=Image.from_registry("python"))
    def work():
        pass

    return work


@pytest.mark.parametrize(
    "machine,cores,memory,gb",
    [
        ("c3-standard-176-lssd", 176, 704, 12000),
        ("c3-standard-88-lssd", 88, 352, 6000),
        ("c3-highcpu-22", 22, 44, 0),
        ("c4-standard-192", 192, 720, 0),
        ("c4-highmem-32-lssd", 32, 248, 1875),
        ("c4-standard-288-lssd", 288, 1080, 18000),
        ("c4-standard-2", 2, 7, 0),
    ],
)
def test_cpu_plan_and_create(machine, cores, memory, gb, monkeypatch):
    fn = job(machine_type=machine, network="net", subnet="sub", no_address=True)
    if gb:
        fn = fn.with_options(local_nvme_gb=gb)
    cfg = fn.app.gcp_config
    (item,) = fn.plan("gcp")["candidates"]
    assert (item["vcpus"], item["memory_gb"], item["gpu_count"]) == (cores, memory, 0)
    assert item["local_ssd_gb"] == item["bundled_nvme_gb"] == gb
    assert item["bundled_ssd"] is bool(gb)
    assert item["estimate"]["hourly_usd"]["scratch"] == 0
    req = quota._requirements(item, {})["regional_quotas"]
    assert req == {machine[:2].upper() + "_CPUS": cores, "HDB_TOTAL_GB": 100, "INSTANCES": 1}
    argv = gcp.build_create_command(cfg, fn, name="demo", machine_type=machine, accelerator=None)
    assert "--network-interface=nic-type=GVNIC,network=net,subnet=sub,no-address" in argv
    assert "--boot-disk-type=hyperdisk-balanced" in argv
    assert not any(a.startswith("--local-ssd") for a in argv)
    with pytest.raises(ValueError, match="fixed scratch"):
        gcp.placement_policy(cfg, machine, None, gb + 1)
    scope = inventory.Scope("gcp", "p", "us-east1", (cfg.zone,))
    monkeypatch.setattr(
        inventory,
        "_gce",
        lambda *_: [dict(name=machine, zone=cfg.zone, guestCpus=cores, memoryMb=memory * 1024)],
    )
    (row,) = inventory._gcp_rows(scope, [machine])
    assert row["bundled_nvme_gb"] == gb and row["nic_type"] == "GVNIC"


def test_pinned_only():
    assert job().plan("gcp")["candidates"][0]["machine"].startswith("n2-")
    assert hardware("gcp", "c4-standard-22", None)["vcpus"] is None
    with pytest.raises(ValueError, match="capacity"):
        gcp.placement_policy(job().app.gcp_config, "c3-highcpu-44-lssd", None, 0)


@pytest.mark.parametrize(
    "tier,pd", [(None, "pd-balanced"), ("fast", "pd-ssd"), ("balanced", "pd-balanced")]
)
def test_portable_accelerator_disks(tier, pd):
    fn = job(boot_disk_type=tier, spot=True).with_options(
        accelerator=Accelerator(min_memory_gb=24, count=2, features=("bf16",))
    )
    report = fn.plan("gcp")
    choices = {c["gpu"]: c["boot_type"] for c in report["candidates"]}
    assert choices["L4"] == choices["A100-40GB"] == choices["H100"] == pd
    assert choices["G4"] == "hyperdisk-balanced"
    for c in report["candidates"]:
        argv = gcp.build_create_command(
            fn.app.gcp_config,
            fn,
            name="demo",
            machine_type=c["machine"],
            accelerator=c["accelerator"],
        )
        assert "--boot-disk-type=" + c["boot_type"] in argv


@pytest.mark.parametrize(
    "machine,bad",
    [
        ("n1-standard-4", "hyperdisk-balanced"),
        ("a2-highgpu-1g", "hyperdisk-balanced"),
        ("g2-standard-4", "pd-standard"),
        ("c3-standard-4", "pd-standard"),
        ("c4-standard-24", "pd-balanced"),
        ("g4-standard-48", "pd-ssd"),
        ("other-4", "fast"),
    ],
)
def test_pins(machine, bad):
    fn = job(machine_type=machine, boot_disk_type=bad)
    with pytest.raises(ValueError, match="boot disk|cannot boot"):
        gcp.build_create_command(
            fn.app.gcp_config, fn, name="demo", machine_type=machine, accelerator=None
        )
    cfg = replace(fn.app.gcp_config, boot_disk_type="pd-ssd")
    assert gcp.placement_policy(cfg, "c3-standard-176", None, 0)["boot_type"] == "pd-ssd"
    assert gcp.placement_policy(cfg, "unknown-123", None, 0)["boot_type"] == "pd-ssd"
