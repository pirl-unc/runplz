"""GCE placement, image selection and regional Local SSD admission."""

import time
from dataclasses import replace

import pytest

from runplz import App, FlexStart, GcpConfig, Image, quota, readiness
from runplz.backends import gcp

BASE = GcpConfig(project="demo", zone="us-east1-b", boot_disk_gb=100)
FLEX = FlexStart(90, 1200)
SSD = "PREEMPTIBLE_LOCAL_SSD_GB"
FAMILY = "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/G4"
PROJECT = "ubuntu-os-accelerator-images"
IMAGE = "ubuntu-accelerator-2404-amd64-with-nvidia-595"


def job(cfg, gpu="G4", **kw):
    app = App("test", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"), gpu=gpu, **kw)
    def work():
        pass

    return work


def snapshot():
    return dict(
        provider="gcp",
        project=BASE.project,
        region="us-east1",
        schema_version=1,
        observed_at=time.time(),
        global_quotas={},
        regional_quotas={
            name: dict(limit=10000, usage=0)
            for name in [
                "INSTANCES",
                "HDB_TOTAL_GB",
                "SSD_TOTAL_GB",
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS",
                "GPU_FAMILY:NVIDIA_RTX_PRO_6000",
                "PREEMPTIBLE_NVIDIA_L4_GPUS",
                "PREEMPTIBLE_NVIDIA_H100_GPUS",
                "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/G2",
                SSD,
                FAMILY,
            ]
        },
    )


def checks(result):
    return {row["metric"]: row for row in result["checks"]}


@pytest.mark.parametrize("options", [dict(spot=True), dict(flex_start=FLEX)])
@pytest.mark.parametrize("count", [1, 2])
def test_attached_scratch_quota(options, count):
    fn = job(replace(BASE, **options), min_gpus=count, local_nvme_gb=1)
    data = snapshot()
    regional = data["regional_quotas"]
    regional[SSD]["limit"] = 0
    c = fn.plan("gcp", quota_snapshot=data)["candidates"][0]
    assert c["quota"]["status"] == "exhausted"
    assert checks(c["quota"])[SSD]["requested"] == count * 1500
    assert checks(c["quota"])[FAMILY]["requested"] == count * 1500
    regional[SSD].update(limit=count * 1500 + 1, usage=1)
    assert quota.assess(c, data)["status"] == "fits"
    regional[FAMILY]["limit"] = 0
    assert quota.assess(c, data)["status"] == "exhausted"
    regional[FAMILY]["limit"] = 10000
    del regional[SSD]
    assert quota.assess(c, data)["status"] == "unknown"


def test_shared_ssd_pool_and_bundled_exemption(tmp_path):
    data = snapshot()
    data["regional_quotas"][SSD]["limit"] = 1500
    first = job(replace(BASE, spot=True), local_nvme_gb=1).plan("gcp")["candidates"][0]
    small = job(replace(BASE, flex_start=FLEX), "L4", local_nvme_gb=1).plan("gcp")["candidates"][0]
    ledger = quota.Reservations(tmp_path / "claims")
    token = ledger.reserve(first, data)["reservation"]
    result = ledger.reserve(small, data)
    assert result["status"] == "exhausted" and checks(result)[SSD]["pending"] == 1500
    assert quota.assess(small, data, pending=[dict(first, region="us-west1")])["status"] == "fits"
    for fn in [
        job(BASE, local_nvme_gb=1),
        job(replace(BASE, spot=True)),
        job(replace(BASE, spot=True), "H100"),
    ]:
        choice = fn.plan("gcp")["candidates"][0]
        assert SSD not in checks(ledger.reserve(choice, data))
    ledger.release(token)
    assert ledger.reserve(small, data)["status"] == "fits"


@pytest.mark.parametrize("spot", [True, False])
def test_unobserved_cloud_quotas(spot):
    choice = job(replace(BASE, spot=spot), local_nvme_gb=1).plan("gcp")["candidates"][0]
    data = snapshot()
    data["regional_quotas"] = {}
    result = quota.assess(choice, data)
    assert result["status"] == "unknown"
    gpu = "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS" if spot else "GPU_FAMILY:NVIDIA_RTX_PRO_6000"
    for name in [gpu, "HDB_TOTAL_GB", FAMILY]:
        assert checks(result)[name]["source"] == "cloud_quotas_unobserved"
    assert "source" not in checks(result)["INSTANCES"]
    data["regional_quotas"] = None
    assert "source" not in checks(quota.assess(choice, data))[gpu]
    data = snapshot()
    data["regional_quotas"]["HDB-TOTAL-GB"] = data["regional_quotas"].pop("HDB_TOTAL_GB")
    assert quota.assess(choice, data)["status"] == "fits"
    assert "source" not in checks(quota.assess(choice, data))[gpu]


def test_driver_floor_in_all_fallbacks():
    cfg = replace(BASE, minimum_driver_major=595, flex_start=FLEX)
    fn = job(cfg, ["G4", "H100", "L4"])
    choices = fn.plan("gcp")["candidates"]
    assert [c["gpu"] for c in choices] == ["G4", "H100", "L4"]
    for c in choices:
        assert c["minimum_driver_major"] == 595
        assert c["image_family"] == IMAGE and c["image_project"] == PROJECT
        args = gcp.build_create_command(
            cfg, fn, name="test", machine_type=c["machine"], accelerator=c["accelerator"]
        )
        assert "--image-project=" + PROJECT in args and "--image-family=" + IMAGE in args
        assert "--project=demo" in args
    cpu = job(replace(cfg, flex_start=None), None).plan("gcp")["candidates"][0]
    assert cpu["minimum_driver_major"] is None
    assert (cpu["image_project"], cpu["image_family"]) == gcp.DEFAULT_CPU_IMAGE
    # Default non-floor GPU placement also uses a live DLVM family (not retired common-cu123-py310)
    l4 = job(BASE, "L4").plan("gcp")["candidates"][0]
    assert l4["minimum_driver_major"] is None
    assert (l4["image_project"], l4["image_family"]) == gcp.DEFAULT_GPU_IMAGE_580


def test_readiness_bound_to_effective_image():
    cfg = replace(
        BASE, minimum_driver_major=595, readiness=readiness.Profile("stack", return_path=True)
    )
    probe = readiness.probe(
        cfg, image_project=PROJECT, image_family=IMAGE, return_path=lambda: True
    )
    checked = replace(cfg, readiness_receipt=probe)
    assert job(checked).plan("gcp")["candidates"][0]["readiness"]["status"] == "ready"
    wrong = replace(checked, image_project="custom", image_family=IMAGE)
    assert job(wrong).plan("gcp")["candidates"][0]["readiness"]["status"] == "mismatch"


def test_driver_floor_validation_and_pins():
    for value in [True, 0, -1, "595", 595.0]:
        with pytest.raises(ValueError, match="minimum_driver_major"):
            replace(BASE, minimum_driver_major=value)
    for bad_img in [
        dict(image_family=""),
        dict(image_project="   "),
        dict(image_family="ubuntu-2404-lts-amd64"),
        dict(image_project="ubuntu-os-cloud"),
    ]:
        with pytest.raises(ValueError, match="image_"):
            replace(BASE, **bad_img)
    cfg = replace(BASE, minimum_driver_major=595)
    older = replace(
        cfg,
        image_project="deeplearning-platform-release",
        image_family="common-cu129-ubuntu-2204-nvidia-580",
    )
    for bad in [older, replace(cfg, minimum_driver_major=610)]:
        assert not job(bad).plan("gcp")["ok"]
        with pytest.raises(ValueError, match="driver"):
            gcp.build_create_command(
                bad, job(bad), name="test", machine_type="g4-standard-48", accelerator=None
            )
    custom = replace(cfg, image_family="my-family", image_project="custom")
    c = job(custom).plan("gcp")["candidates"][0]
    assert c["image_project"] == "custom" and c["image_family"] == "my-family"
    # Pinned DLVM/accelerator image meeting floor or without -nvidia-N suffix is allowed
    ok_pin = replace(
        BASE,
        minimum_driver_major=580,
        image_project="deeplearning-platform-release",
        image_family="common-cu129-ubuntu-2204-nvidia-580",
    )
    assert job(ok_pin, "L4").plan("gcp")["candidates"][0]["image_family"] == ok_pin.image_family
    native = replace(
        cfg,
        use_docker=False,
        native_environment=readiness.NativeEnvironment("baked", "12", "/env/bin/python"),
    )
    args = gcp.build_create_command(
        native, job(native), name="t", machine_type="g4-standard-48", accelerator=None
    )
    assert "--image=baked" in args and "--image-project=" + BASE.project in args
    assert not any(x.startswith("--image-family") for x in args)
    native_shared = replace(native, image_project="shared-images")
    shared_args = gcp.build_create_command(
        native_shared, job(native_shared), name="t", machine_type="g4-standard-48", accelerator=None
    )
    assert "--image=baked" in shared_args and "--image-project=shared-images" in shared_args


@pytest.mark.parametrize(
    "output, exit_code, error",
    [
        ("595.45.04\n610.00\n", 0, None),
        ("595.1\n580.92.2\n", 0, "below required"),
        ("", 0, "No valid"),
        ("driver unavailable", 0, "No valid"),
        ("610.1", 1, "Cannot verify"),
    ],
)
def test_remote_driver_probe(sandbox_bin, output, exit_code, error):
    import shlex

    ssh = sandbox_bin / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        'case "$*" in *"worker nvidia-smi --query-gpu=driver_version"*) ;; *) exit 2;; esac\n'
        f"printf '%s' {shlex.quote(output)}\nexit {exit_code}\n"
    )
    ssh.chmod(0o700)
    if error:
        with pytest.raises(gcp.ProvisioningError, match=error):
            gcp._verify_driver("worker", None, 595, timeout_s=5)
    else:
        gcp._verify_driver("worker", None, 595, timeout_s=5)


def test_quota_shortage_visible_with_incomplete_regional_data(monkeypatch):
    # The real regional CLI response may have a measured zero but no G4
    # or per-family dimensions. Missing dimensions must not mask a shortage.
    import json
    from types import SimpleNamespace

    def read(cmd, **kwargs):
        rows = [{"metric": SSD, "limit": 0, "usage": 0}] if "regions" in cmd else []
        return SimpleNamespace(stdout=json.dumps({"quotas": rows}))

    monkeypatch.setattr(quota.subprocess, "run", read)
    fn = job(replace(BASE, flex_start=FLEX), ["G4", "L4", "A100-40GB"], local_nvme_gb=400)
    choices = fn.plan("gcp", live_quota=True)["candidates"]
    assert [c["local_ssd_gb"] for c in choices] == [1500, 750, 750]
    for c in choices:
        result = c["quota"]
        assert result["status"] == "exhausted"
        assert checks(result)[SSD]["headroom"] == 0
    assert checks(choices[0]["quota"])[FAMILY]["source"] == "cloud_quotas_unobserved"


@pytest.mark.parametrize("minimum, branch", [(550, 580), (580, 580), (581, 595), (595, 595)])
def test_g4_automatic_image_boundaries(minimum, branch):
    cfg = replace(BASE, minimum_driver_major=minimum)
    c = job(cfg).plan("gcp")["candidates"][0]
    assert c["minimum_driver_major"] == max(580, minimum)
    assert c["image_family"].endswith(f"-nvidia-{branch}")
    assert c["image_project"] == (PROJECT if branch == 595 else gcp.DEFAULT_GPU_IMAGE_580[0])
