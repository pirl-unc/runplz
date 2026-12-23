"""No accelerator, external database or cloud needed."""

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from runplz import (
    Accelerator,
    App,
    Device,
    GcpConfig,
    Image,
    SlurmConfig,
    Workload,
    bootstrap,
    cli,
    hardware,
    metrics,
    monitor,
    performance,
)
from runplz.backends import gcp

JOB = Workload("encode-v1", 100, "frames")
L4 = Device("L4", "cuda", 24)
AMD = Device("AMD Instinct MI300X", "rocm", 192)
MACHINE = "g2-standard-4"


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))


@pytest.fixture
def task(tmp_path):
    app = App(
        "bench",
        gcp_config=GcpConfig(
            project="proj", zone="us-east1-b", boot_disk_gb=50, boot_disk_type="pd-balanced"
        ),
        slurm_config=SlurmConfig(devices=(replace(AMD, name="gpu:amd", model=AMD.name, count=8),)),
    )

    @app.function(
        image=Image.from_registry("python"), workload=JOB, accelerator=Accelerator(min_memory_gb=24)
    )
    def encode(x):
        return x

    app.repo_root = tmp_path
    (tmp_path / "task.py").touch()
    encode.module_file = str(tmp_path / "task.py")
    return encode


def test_hardware_cli(monkeypatch, capsys):
    output = {
        "nvidia-smi": "NVIDIA L4, 23034, 8.9\n" * 2 + "NVIDIA A100-SXM4-80GB, 81251, 8.0\n",
        "amd-smi": json.dumps(
            [
                {
                    "asic": {"market_name": AMD.name, "serial": "private"},
                    "vram": {"size": {"value": 196592, "unit": "MB"}},
                    "uuid": "private",
                }
            ]
        ),
        "xpu-smi": json.dumps(
            {
                "device_list": [
                    {
                        "device_name": "Intel(R) Graphics [0x020a]",
                        "memory_physical_size_byte": "25669140480",
                    }
                ]
            }
        ),
        "system_profiler": json.dumps(
            {
                "SPDisplaysDataType": [
                    {
                        "sppci_model": "Apple M1 Pro",
                        "spdisplays_metal": "spdisplays_supported",
                        "screens": "private",
                    }
                ]
            }
        ),
    }

    def read(command, **kw):
        assert kw["timeout"] == 3 and kw["check"]
        return subprocess.CompletedProcess(command, 0, output[command[0]])

    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(subprocess, "run", read)
    assert cli.main(["hardware", "--json"]) == 0
    text = capsys.readouterr().out
    assert "private" not in text
    report = json.loads(text)
    assert set(report["probes"].values()) == {"observed"}
    gpu, large, amd, intel, metal = hardware.devices(report)
    assert gpu.name == "L4" and gpu.count == 2 and gpu.cuda_cc == (8, 9)
    assert Accelerator(features=("bf16",), count=2, min_memory_gb=24).matches(gpu)
    assert large.name == "A100-80GB"
    assert amd.runtime == "rocm" and amd.memory_gb == 196.592
    assert intel.runtime == "level-zero" and intel.memory_gb == pytest.approx(25.66914)
    assert metal.memory_gb is None and metal.runtime == "metal"
    assert not Accelerator(min_memory_gb=1).matches(metal)


def test_unknown_and_partial(monkeypatch):
    probe = Mock(return_value="NVIDIA A100, 40536, 8.0\nbad\nTesla T4, N/A, N/A\n")
    monkeypatch.setattr(hardware, "_read", probe)
    report = hardware.discover(runtime="cuda")
    assert report["probes"] == {"cuda": "partial"}
    assert probe.call_count == 1
    large, small = hardware.devices(report)
    assert large.name == "A100-40GB"
    assert small.memory_gb is None and not small.features
    assert hardware.discover(runtime="xla")["probes"] == {"xla": "unsupported"}
    with pytest.raises(ValueError):
        hardware.devices({"schema_version": 0})


@pytest.mark.parametrize(
    "response,status",
    [
        (FileNotFoundError(), "missing"),
        (subprocess.TimeoutExpired("x", 3), "unavailable"),
        ("", "empty"),
        ("invalid", "partial"),
        ("N/A, 10, 8.0", "partial"),
        ("x" * 1100000, "unavailable"),
    ],
    ids=["missing", "timeout", "empty", "malformed", "missing-model", "oversize"],
)
def test_probe_failure(monkeypatch, response, status):
    probe = Mock()
    if isinstance(response, Exception):
        probe.side_effect = response
    else:
        probe.return_value = subprocess.CompletedProcess([], 0, response)
    monkeypatch.setattr(subprocess, "run", probe)
    assert hardware.discover(runtime="cuda")["probes"]["cuda"] == status


def test_legacy_rocm_and_unknown_memory(monkeypatch):
    read = Mock(
        side_effect=[
            FileNotFoundError(),
            json.dumps(
                {
                    "card0": {
                        "Card series": "AMD Instinct MI210",
                        "VRAM Total Memory (B)": 64000000000,
                    }
                }
            ),
            '{"gpu_data":[{"asic":{"market_name":"MI100"}}]}',
            "{}",
            '{"device_list":{}}',
        ]
    )
    monkeypatch.setattr(hardware, "_read", read)
    assert hardware.devices(hardware.discover(runtime="rocm"))[0].memory_gb == 64
    assert hardware.devices(hardware.discover(runtime="rocm"))[0].memory_gb is None
    for _ in range(2):
        assert hardware.discover(runtime="level-zero")["probes"]["level-zero"] == "unavailable"


def test_worker_measures_callable_and_discovery(tmp_path, monkeypatch):
    script = tmp_path / "task.py"
    script.write_text(
        "from runplz import App, Image\napp=App('demo')\n"
        "@app.function(image=Image.from_registry('python'))\ndef run():\n    return 4\n"
    )
    for key, value in dict(
        RUNPLZ_SCRIPT=str(script),
        RUNPLZ_FUNCTION="run",
        RUNPLZ_OUT=str(tmp_path),
        RUNPLZ_ARGS="[]",
        RUNPLZ_KWARGS="{}",
        RUNPLZ_PERFORMANCE_ID="run1",
        RUNPLZ_ACCELERATOR_RUNTIME="rocm",
    ).items():
        monkeypatch.setenv(key, value)
    read = Mock(return_value=json.dumps([{"asic": {"market_name": AMD.name}}]))
    monkeypatch.setattr(hardware, "_read", read)
    monkeypatch.setattr(bootstrap, "_populate_gpu_env", lambda: pytest.fail("CUDA probe"))
    bootstrap.main()
    row = metrics.read_run_metrics(tmp_path)
    assert row["performance_id"] == "run1" and row["callable_seconds"] > 0
    assert hardware.devices(row["hardware"])[0].name == AMD.name
    assert read.call_count == 1 and read.call_args.args[0] == "amd-smi"


def measurement(device=L4):
    return dict(
        hardware=dict(
            schema_version=1, probes={device.runtime: "observed"}, devices=[asdict(device)]
        ),
        performance_id="attempt1",
        backend_state="succeeded",
        exit_code=0,
        callable_seconds=10,
    )


def test_only_successful_unambiguous_attempts():
    m = measurement()
    ex = dict(
        state="succeeded",
        invocation_id="attempt1",
        attempt=1,
        backend="gcp",
        gpu="L4",
        machine=MACHINE,
        gpu_count=1,
    )
    for change in [dict(state="failed"), dict(attempt=2), dict(invocation_id="previous")]:
        assert performance.observe(JOB, dict(ex, **change), m) == "skipped"
    for change in [dict(exit_code=1), dict(backend_state="failed")]:
        assert performance.observe(JOB, ex, dict(m, **change)) == "skipped"
    for change in [dict(gpu="A10"), dict(gpu_count=2)]:
        assert performance.observe(JOB, dict(ex, **change), m) == "mismatch"
    assert performance.observe(JOB, dict(ex, machine=None), m) == "ambiguous"
    assert performance.observe(JOB, ex, dict(m, hardware={})) == "unavailable"
    assert performance.observe(JOB, ex, measurement(replace(L4, model="other"))) == "ambiguous"
    m["hardware"]["devices"].append(asdict(AMD))
    assert performance.observe(JOB, ex, m) == "ambiguous"
    assert not performance.compare(JOB)
    assert performance.observe(JOB, ex, measurement()) == "recorded"
    assert performance.observe(JOB, ex, measurement()) == "duplicate"


def save(i, seconds, device=L4, backend="gcp", machine=MACHINE, **kw):
    return performance.record(
        JOB, device, seconds, backend=backend, machine=machine, sample_id=f"{backend}-{i}", **kw
    )


def test_history_isolation_and_age(tmp_path):
    assert performance.compare(JOB) == []
    assert not (tmp_path / "runplz").exists()
    assert save(1, 6) and not save(1, 100)
    assert save(2, 7)
    assert save(3, 8, observed_at=time.time() - 31 * 86400)
    assert performance.compare(JOB)[0]["status"] == "limited"
    assert save(4, 5)
    history = performance.compare(JOB)
    assert history[0]["samples"] == 3 and history[0]["median_seconds"] == 6
    assert history[0]["duration_seconds"] == [5, 7]
    assert history[0]["units_per_second"] == pytest.approx(100 / 6)
    assert performance.compare(JOB, now=time.time() + 32 * 86400) == []
    for job in [
        replace(JOB, units=99),
        replace(JOB, key="encode-v2"),
        replace(JOB, unit="batches"),
    ]:
        assert not performance.compare(job)
        assert (
            performance.estimate(job, L4, backend="gcp", machine=MACHINE, reports=history)["status"]
            == "unknown"
        )
    for dev in [replace(L4, count=2), replace(L4, runtime="rocm"), replace(L4, name="H100")]:
        assert performance.estimate(JOB, dev, backend="gcp", machine=MACHINE)["status"] == "unknown"
    assert performance.estimate(JOB, L4, backend="gcp", machine="other")["status"] == "unknown"
    assert performance.estimate(JOB, L4, backend="aws", machine=MACHINE)["status"] == "unknown"


def test_price_and_cross_family(task):
    for i, seconds in enumerate([5, 4, 6]):
        assert save(i, seconds)
        assert save(i, seconds / 2, AMD, "slurm", None)
        assert save(i, seconds * 2, L4, "modal", None)
    assert [row["backend"] for row in performance.compare(JOB)] == ["slurm", "gcp", "modal"]
    plan = task.plan("gcp")
    first, second = plan["candidates"][:2]
    assert first["performance"]["median_seconds"] == 5
    assert first["estimate"]["duration_seconds"] == [4, 6]
    assert first["estimate"]["duration_source"] == "history"
    assert first["estimate"]["total_usd"] is not None
    assert second["performance"]["status"] == "unknown"
    assert second["estimate"]["duration_seconds"] is None
    explicit = task.plan("gcp", duration_seconds=42)["candidates"][0]
    assert explicit["estimate"]["duration_source"] == "explicit"
    assert explicit["estimate"]["duration_seconds"] == [42, 42]
    assert task.plan("slurm")["candidates"][0]["performance"]["median_seconds"] == 2.5
    assert task.plan("modal")["worker"]["performance"][0]["median_seconds"] == 10
    assert "performance" not in task.with_options(workload=None).plan("gcp")["candidates"][0]


def test_automatic_history_and_concurrency(task, tmp_path, monkeypatch):
    def run(app, function, args, kwargs, **opts):
        monitor.event("provisioning", machine=MACHINE, gpu="L4", gpu_count=1)
        monitor.event("running", allocated=True)
        out = tmp_path / opts["outputs_dir"]
        metrics.write_run_metrics(
            out,
            dict(
                measurement(),
                callable_seconds=args[0],
                performance_id=function.env["RUNPLZ_PERFORMANCE_ID"],
            ),
        )
        return args[0]

    monkeypatch.setattr(gcp, "run", run)
    job = task.for_backend("gcp")
    results = job.map([9, 10, 11], max_concurrency=3)
    assert [r.value for r in results] == [9, 10, 11]
    assert job.plan()["candidates"][0]["performance"]["median_seconds"] == 10
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(lambda i: save(i, 8), range(60)))
    assert performance.compare(JOB)[0]["samples"] == 51


def test_invalid_values_and_unavailable_db(task, tmp_path):
    with pytest.raises(ValueError):
        Workload("x", units=0)
    with pytest.raises(TypeError):
        task.with_options(workload="raw")
    with pytest.raises(ValueError):
        replace(AMD, model="../../file")
    for seconds in [0, -3, True, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            save(1, seconds)
    with pytest.raises(ValueError):
        save(1, 1, observed_at=time.time() + 60)
    with pytest.raises(ValueError):
        save(1, 1, device=replace(L4, name="/etc/passwd"))
    (tmp_path / "runplz").mkdir(exist_ok=True)
    (tmp_path / "runplz/performance.sqlite").write_bytes(b"corrupt")
    assert task.plan("gcp")["worker"]["performance_error"] == "unavailable history"


def test_reuse_output_does_not_attribute_old_measurements(task, tmp_path, monkeypatch):
    out = tmp_path / "out"
    metrics.update_receipt_metrics(out, measurement(AMD))

    def run(app, function, *args, **kwargs):
        if function.workload:
            metrics.write_run_metrics(
                out, dict(measurement(), performance_id=function.env["RUNPLZ_PERFORMANCE_ID"])
            )

    monkeypatch.setattr(gcp, "run", run)
    fn = task.for_backend("gcp")
    fn.remote(1)
    assert hardware.devices(metrics.read_receipt_metrics(out)["hardware"])[0].name == "L4"
    fn.with_options(workload=None).remote(2)
    assert "hardware" not in metrics.read_receipt_metrics(out)


def test_measured_cuda_reuses_probe(monkeypatch):
    for key in ("RUNPLZ_GPU", "RUNPLZ_GPU_VRAM_GB"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("second query"))
    bootstrap._populate_gpu_env(measurement()["hardware"])
    assert bootstrap.os.environ["RUNPLZ_GPU"] == "L4"
    assert float(bootstrap.os.environ["RUNPLZ_GPU_VRAM_GB"]) == 22.4
