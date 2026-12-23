"""Offline CPU-to-plan round trips and regional machine rates."""

from dataclasses import replace

import pytest

from runplz import (
    App,
    AwsConfig,
    FlexStart,
    GcpConfig,
    Image,
    Workload,
    metrics,
    monitor,
    performance,
)
from runplz.backends import gcp
from runplz.prices import list_prices

JOB = Workload("sort-v1", 32, "blocks")
C3 = "c3-standard-176-lssd"


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    app = App(
        "demo",
        gcp_config=GcpConfig(project="p", zone="us-east1-b", machine_type=C3, boot_disk_gb=100),
        aws_config=AwsConfig(region="us-east-1", key_name="test", instance_type="c7i.24xlarge"),
    )

    @app.function(image=Image.from_registry("python"), workload=JOB)
    def work(i):
        return i

    app.repo_root = tmp_path
    (tmp_path / "task.py").touch()
    work.module_file = str(tmp_path / "task.py")
    return work


def measured(id="a", cores=176, arch="x86_64"):
    return dict(
        hardware=dict(
            schema_version=1, logical_cpus=cores, architecture=arch, devices=[], probes={}
        ),
        performance_id=id,
        backend_state="succeeded",
        exit_code=0,
        callable_seconds=12,
    )


def test_cpu_dispatch(task, tmp_path, monkeypatch):
    def run(app, function, args, kwargs, **opts):
        monitor.event("provisioning", machine=C3, vcpus=176, gpu_count=0)
        monitor.event("running", allocated=True)
        metrics.write_run_metrics(
            tmp_path / opts["outputs_dir"],
            dict(measured(function.env["RUNPLZ_PERFORMANCE_ID"]), callable_seconds=args[0]),
        )
        return args[0]

    monkeypatch.setattr(gcp, "run", run)
    job = task.for_backend("gcp")
    assert [r.value for r in job.map([80, 90, 100], max_concurrency=3)] == [80, 90, 100]
    (item,) = job.plan()["candidates"]
    row = item["performance"]
    assert row["kind"] == row["runtime"] == "cpu" and row["architecture"] == "x86_64"
    assert row["logical_cpus"] == 176 and row["median_seconds"] == 90
    est = item["estimate"]
    assert est["duration_source"] == "history" and est["duration_seconds"] == [80, 100]
    assert est["allocation_usd"] == pytest.approx(
        [(10.186 + 0.0109589) * s / 3600 for s in (80, 100)]
    )
    assert (
        job.plan(duration_seconds=15)["candidates"][0]["estimate"]["duration_source"] == "explicit"
    )
    for backend, machine, cores, arch in (
        ("aws", C3, 176, "x86_64"),
        ("gcp", "other", 176, "x86_64"),
        ("gcp", C3, 88, "x86_64"),
        ("gcp", C3, 176, "arm64"),
    ):
        target = performance.cpu_target(cores, arch)
        assert performance.estimate(JOB, target, backend=backend, machine=machine)["samples"] == 0


def test_cpu_evidence(task):
    ex = dict(state="succeeded", attempt=1, invocation_id="a", machine=C3, backend="gcp", vcpus=176)
    observe = performance.observe
    assert observe(JOB, dict(ex, attempt=2), measured()) == "skipped"
    assert observe(JOB, ex, measured("wrong")) == "skipped"
    assert observe(JOB, ex, measured(cores=8)) == "mismatch"
    assert observe(JOB, ex, measured(arch="")) == "unavailable"
    assert observe(JOB, dict(ex, machine=None), measured()) == "ambiguous"
    assert observe(JOB, ex, measured(), expected_count=1) == "ambiguous"
    assert observe(JOB, dict(ex, gpu="L4"), measured()) == "ambiguous"
    assert observe(JOB, ex, measured()) == "recorded"
    assert observe(JOB, ex, measured()) == "duplicate"
    assert task.plan("gcp")["candidates"][0]["performance"]["status"] == "limited"
    with pytest.raises(ValueError, match="machine"):
        performance.estimate(JOB, performance.cpu_target(8, "x86_64"), backend="gcp")
    task.app.gcp_config = replace(task.app.gcp_config, machine_type="other-8")
    assert task.plan("gcp")["candidates"][0]["performance"]["status"] == "unknown"


def test_ec2_cpu(task):
    for i in range(3):
        performance.record(
            JOB,
            performance.cpu_target(96, "AMD64"),
            10,
            backend="aws",
            machine="c7i.24xlarge",
            sample_id=str(i),
        )
    (row,) = task.plan("aws")["candidates"]
    assert row["vcpus"] == 96 and row["memory_gb"] == 192
    assert row["performance"]["median_seconds"] == 10


@pytest.mark.parametrize("region", ["us-east1", "us-central1"])
def test_rates(task, region):
    task.app.gcp_config = replace(task.app.gcp_config, zone=region + "-b", machine_type=None)

    def estimate(gpu, n):
        fn = task.with_options(gpu=gpu, min_gpus=n)
        (item,) = fn.plan("gcp", duration_seconds=3600)["candidates"]
        return item["estimate"]

    assert estimate("G4", 1)["allocation_usd"] == pytest.approx([4.5109589] * 2)
    assert estimate("H100", 8)["allocation_usd"] == pytest.approx([88.490000119 + 0.0136986] * 2)
    task.app.gcp_config = replace(task.app.gcp_config, flex_start=FlexStart(120, 7200))
    for n, rate in [(1, 5.73), (2, 11.46), (4, 22.92), (8, 45.83)]:
        est = estimate("H100", n)
        assert est["rate_key"] == f"gcp/{region}/flex_start" and est["reference_only"]
        assert est["allocation_usd"] == pytest.approx([rate + 0.0136986] * 2)
    task.app.gcp_config = replace(task.app.gcp_config, flex_start=None, spot=True)
    assert estimate("H100", 1)["allocation_usd"] is None
    rates = list_prices()["rates"]
    rates["gcp/us-central1/flex_start"]["boot_gb"].clear()
    assert rates["gcp/us-east1/flex_start"]["boot_gb"]
    assert rates["gcp/us-central1/on_demand"]["boot_gb"]
    assert "a3-highgpu-1g" not in rates["gcp/us-east1/on_demand"]["machines"]


@pytest.mark.parametrize("region", ["us-east1", "us-central1"])
def test_high_core_cpu_rates(task, region):
    expected = {
        "c2d-standard-112": (None, 5.084688),
        "n2-standard-128": ("pd-balanced", 6.215552),
        "n2d-standard-128": (None, 5.407488),
        "n2d-standard-224": (None, 9.463104),
    }
    machines = list_prices()["rates"][f"gcp/{region}/on_demand"]["machines"]
    assert machines["n2-standard-128"] == pytest.approx(2 * machines["n2-standard-64"])
    assert machines["n2d-standard-224"] / 224 == pytest.approx(machines["n2d-standard-128"] / 128)
    for machine, (boot_type, hourly) in expected.items():
        task.app.gcp_config = replace(
            task.app.gcp_config,
            zone=region + "-b",
            machine_type=machine,
            boot_disk_gb=100,
            boot_disk_type=boot_type,
        )
        (item,) = task.plan("gcp", duration_seconds=3600)["candidates"]
        est = item["estimate"]
        assert est["rate_source"] == "bundled"
        assert est["hourly_usd"]["machine"] == pytest.approx(hourly)
        assert est["allocation_usd"] == pytest.approx([hourly + 0.0136986] * 2)
