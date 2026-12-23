"""Offline device requirements, placement, and dispatch without cloud credentials."""

import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest

from runplz import Accelerator, App, AwsConfig, Device, GcpConfig, Image, SlurmConfig, cli
from runplz.backends import aws, gcp, modal, slurm

PORTABLE = Accelerator(runtimes=("cuda", "rocm"), min_memory_gb=24, features=("bf16",))
AMD = Device("gpu:amd_site", "rocm", 64, 4, features=("bf16", "fp16"))
NVIDIA = Device("gpu:cuda_site", "cuda", 80, 2, features=("bf16", "fp16"), cuda_cc=(9, 0))
TPU = Device("tpu:site", "xla", 32, 8, kind="tpu", features=("bf16",))


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    app = App(
        "portable",
        aws_config=AwsConfig(region="us-east-1", key_name="key"),
        gcp_config=GcpConfig(project="project", zone="us-east1-b"),
        slurm_config=SlurmConfig(devices=(AMD, NVIDIA, TPU)),
    )

    @app.function(image=Image.from_registry("python"), accelerator=PORTABLE)
    def job(i):
        return i

    (tmp_path / "task.py").touch()
    job.module_file = str(tmp_path / "task.py")
    app.repo_root = tmp_path
    return job


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": True},
        {"count": 0},
        {"min_memory_gb": -2},
        {"min_memory_gb": float("nan")},
        {"min_cuda_cc": (8,)},
        {"min_cuda_cc": (False, 3)},
        {"features": "bf16"},
        {"runtimes": (" ",)},
        {"kind": "bad kind"},
        {"runtimes": ("rocm",), "min_cuda_cc": (8, 0)},
    ],
)
def test_invalid_request(kwargs):
    with pytest.raises(ValueError):
        Accelerator(**kwargs)


def test_device_matching():
    req = Accelerator(
        features=("BF16", "bf16"), runtimes=("ROCm", "CUDA"), count=2, min_memory_gb=60
    )
    assert req.features == ("bf16",) and req.matches(AMD) and req.matches(NVIDIA)
    assert not req.matches(TPU)
    # Memory cannot be summed over chips.
    assert req.mismatches(replace(AMD, memory_gb=32)) == ("per-device memory",)
    assert not req.matches(replace(AMD, memory_gb=None))
    assert not req.matches(replace(AMD, count=1))
    assert not req.matches(replace(AMD, runtime="level-zero"))
    assert not req.matches(replace(AMD, features=()))
    assert Accelerator(min_cuda_cc=(8, 9)).matches(NVIDIA)
    assert not Accelerator(min_cuda_cc=(8, 9)).matches(AMD)
    with pytest.raises(ValueError):
        replace(AMD, cuda_cc=(9, 0))
    with pytest.raises(ValueError):
        replace(AMD, name="")
    for invalid in [
        (AMD, AMD),
        (replace(AMD, name="gpu:x\n#SBATCH --other"),),
        (replace(AMD, name="tpu:v4"),),
        [AMD],
    ]:
        with pytest.raises(ValueError):
            SlurmConfig(devices=invalid)


def test_conflicts_preserve_original(work):
    with pytest.raises(TypeError):
        work.with_options(accelerator="cuda")
    for kw in [dict(gpu="T4"), dict(min_gpus=2), dict(min_gpu_memory=40)]:
        with pytest.raises(ValueError, match="accelerator"):
            work.with_options(**kw)
    assert work.with_options(accelerator=None, gpu="T4").gpu == "T4"
    fail = Mock()
    cli._apply_cli_gpu_override(work.app, "none", fail)
    fail.assert_called_once()
    assert work.accelerator == PORTABLE


def test_plan_preserves_constraints_and_site_policy(work):
    plan = work.plan("gcp")
    json.dumps(plan)
    assert plan["ok"]
    assert plan["worker"]["accelerator_source"] == "catalog"
    assert "Spot" in plan["worker"]["excluded_accelerators"]["H100"]
    assert "bf16" in plan["worker"]["excluded_accelerators"]["T4"]
    assert [c["gpu"] for c in plan["candidates"]] == ["L4", "A100-40GB", "A100-80GB", "G4"]
    for c in plan["candidates"]:
        assert c["gpu_memory_gb"] >= 24 and c["device"]["name"] == c["gpu"]
        assert "bf16" in c["device"]["features"]
    assert work.gpu is None and work.min_gpu_memory is None
    spot = work.with_options(
        backend_config={"gcp": {"spot": True, "exclude_gpus": ("G4",)}},
        accelerator=Accelerator(min_cuda_cc=(9, 0), features=("fp8",)),
    )
    assert [c["gpu"] for c in spot.plan("gcp")["candidates"]] == ["H100"]


@pytest.mark.parametrize("backend", ["aws", "gcp", "modal"])
def test_planned_gpu_order_matches_actual_dispatch(work, backend, monkeypatch):
    fn = work.for_backend(backend)
    plan = fn.plan()
    expected = plan["worker"]["placement"]

    def run(app, function, args, kwargs, **opts):
        assert function.env["RUNPLZ_ACCELERATOR_RUNTIME"] == "cuda"
        assert function.env["RUNPLZ_MIN_GPU_MEMORY_GB"] == "24"
        if backend == "aws":
            return aws.resolve_instance_types(app.aws_config, function)
        if backend == "modal":
            return modal.gpu_for(function)
        return [(m, a, z) for m, a, z in gcp.placements(app.gcp_config, function)]

    monkeypatch.setattr({"aws": aws, "gcp": gcp, "modal": modal}[backend], "run", run)
    if backend == "gcp":
        expected = [(r["machine"], r["accelerator"], r["zone"]) for r in expected]
    assert expected and fn.remote(1) == expected


def test_count_and_host_policy(work):
    pair = work.with_options(accelerator=replace(PORTABLE, count=2))
    assert all(c["gpu_count"] == 2 for c in pair.plan("gcp")["candidates"])
    assert not pair.plan("aws")["ok"]
    choices = pair.plan("modal")["worker"]["placement"]
    assert "L4:2" in choices and "T4:2" not in choices
    eight = work.with_options(accelerator=replace(PORTABLE, count=8))
    assert "A10:8" not in eight.plan("modal")["worker"]["placement"]
    assert "p4d.24xlarge" in eight.worker_plan("aws")["placement"]
    assert not work.with_options(accelerator=Accelerator(count=9)).plan("modal")["ok"]
    assert work.with_options(min_cpu=16).plan("aws")["candidates"][0]["vcpus"] >= 16
    assert not work.with_options(min_cpu=500).plan("gcp")["ok"]


@pytest.mark.parametrize(
    "backend,override",
    [
        ("gcp", {"machine_type": "n1-standard-8", "accelerator": "nvidia-tesla-t4"}),
        ("gcp", {"machine_type": "a3-highgpu-8g"}),
        ("aws", {"instance_type": "g4dn.xlarge"}),
        ("aws", {"instance_type": "custom.large"}),
        ("aws", {"instance_type": "p4d.24xlarge"}),
    ],
)
def test_incompatible_pin_blocks_launch(work, monkeypatch, backend, override):
    fn = work.with_options(backend_config={backend: override}).for_backend(backend)
    run = Mock()
    monkeypatch.setattr(aws if backend == "aws" else gcp, "run", run)
    assert not fn.plan()["ok"]
    with pytest.raises(ValueError, match="No matching"):
        fn.remote(1)
    run.assert_not_called()


def test_known_pins(work):
    options = {
        "gcp": {"machine_type": "n1-highmem-8", "accelerator": "nvidia-tesla-t4"},
        "aws": {"instance_type": "g6.xlarge"},
    }
    fn = work.with_options(backend_config=options, accelerator=Accelerator(min_memory_gb=16))
    assert [c["gpu"] for c in fn.plan("gcp")["candidates"]] == ["T4"]
    assert fn.worker_plan("aws")["placement"] == ["g6.xlarge"]
    assert not fn.with_options(min_cpu=32).plan("aws")["ok"]
    assert not fn.with_options(accelerator=Accelerator(count=8)).plan("gcp")["ok"]


def script(fn, cfg):
    result = slurm.render_sbatch_script(
        function=fn,
        config=cfg,
        job_name="task",
        run_dir="/run",
        repo_dir="/repo",
        out_dir="/out",
        log_path="/log",
        script_rel="task.py",
        env={},
    )
    subprocess.run(["bash", "-n"], input=result, text=True, check=True)
    return result


def test_slurm_site_order_and_flags(work):
    pair = work.with_options(accelerator=replace(PORTABLE, count=2))
    cfg = work.app.slurm_config
    report = pair.plan("slurm")
    assert report["worker"]["placement"] == "gpu:amd_site:2"
    assert report["candidates"][0]["device"]["runtime"] == "rocm"
    assert report["worker"]["min_gpus"] == 2
    text = script(pair, cfg)
    assert text.index("#SBATCH --gres=gpu:amd_site:2") < text.index("set -e")
    assert "apptainer exec --rocm" in text and "--nv" not in text
    assert "apptainer exec --nv" in script(pair, replace(cfg, devices=(NVIDIA, AMD)))
    assert "--gpus all" in script(pair, replace(cfg, runtime="docker"))
    for runtime in ("docker", "singularity", "apptainer"):
        text = script(
            work.with_options(accelerator=None), SlurmConfig(gres="bandwidth:1", runtime=runtime)
        )
        assert "#SBATCH --gres=bandwidth:1" in text
        assert "--nv" not in text and "--gpus all" not in text


def test_non_gpu_and_custom_runtimes(work):
    for device in (
        TPU,
        Device("gpu:intel", "level-zero", 32),
        Device("npu:test", "custom", kind="npu"),
    ):
        cfg = SlurmConfig(devices=(device,), runtime="host")
        job = work.with_options(
            accelerator=Accelerator(kind=device.kind, runtimes=(device.runtime,)),
            backend_config={"slurm": {"devices": (device,), "runtime": "host"}},
        )
        assert job.worker_plan("slurm")["placement"] == device.name + ":1"
        text = script(job, cfg)
        assert "--nv" not in text and "--gpus" not in text and "--rocm" not in text
        assert not job.plan("gcp")["ok"]


def test_no_implicit_cuda_or_cpu_fallback(work, monkeypatch):
    rocm = work.with_options(accelerator=Accelerator(runtimes=("rocm",)))
    for backend in ("aws", "gcp", "modal", "local", "brev", "colab", "cloudflare", "ssh"):
        assert not rocm.plan(backend)["ok"]
    for extra in (
        dict(gres="gpu:1"),
        dict(extra_sbatch_args=("--gpus=3",)),
        dict(runtime="docker"),
    ):
        fn = rocm.with_options(backend_config={"slurm": extra}).for_backend("slurm")
        mock = Mock()
        monkeypatch.setattr(slurm, "prepare_fanout", mock)
        with pytest.raises(ValueError):
            fn.map([1])
        mock.assert_not_called()


def test_worker_receives_runtime_on_spawn_and_map(work, monkeypatch):
    def check(app, function, args, kwargs, **opts):
        assert function.accelerator == PORTABLE
        assert "RUNPLZ_MIN_GPU_MEMORY_GB" not in function.env
        return function.env["RUNPLZ_ACCELERATOR_RUNTIME"]

    monkeypatch.setattr(slurm, "run", check)
    monkeypatch.setattr(slurm, "prepare_fanout", lambda *args, **kwargs: {})
    fn = work.for_backend("slurm")
    try:
        assert fn.spawn(1).get() == "rocm"
        assert [shard.value for shard in fn.map([1, 2])] == ["rocm", "rocm"]
    finally:
        fn.app.shutdown_spawn_pool()
