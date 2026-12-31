"""Cross-backend tests that run without credentials, a scheduler or Docker."""

import inspect
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import (
    Accelerator,
    App,
    AwsConfig,
    GcpConfig,
    Image,
    SlurmConfig,
    bootstrap,
    cli,
    storage,
)
from runplz.backends import aws, brev, gcp, provisioning, registry
from runplz.preconditions import PreconditionFailed
from runplz.storage import runtime


@pytest.fixture
def job(tmp_path):
    app = App(
        "parity",
        gcp_config=GcpConfig(project="project", zone="us-east1-b"),
        aws_config=AwsConfig(region="us-east-1", key_name="key"),
        slurm_config=SlurmConfig(dry_run=True),
    )
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("python:3.12"))
    def process():
        pass

    process.module_file = str(tmp_path / "job.py")
    return process


@pytest.mark.parametrize("backend", registry.names())
def test_driver_matches_registry_and_plans_offline(job, backend):
    spec = registry.get(backend)
    driver = registry.load(backend)
    options = dict(outputs_dir="out")
    signature = inspect.signature(driver.run)
    for key, enabled, value in [
        ("host", spec.accepts_host, "example"),
        ("instance", spec.accepts_instance, "machine"),
        ("build", spec.accepts_no_build, False),
        ("detach", spec.accepts_detach, False),
        ("pool", spec.supports_reuse, None),
    ]:
        assert (key in signature.parameters) == enabled
        if enabled:
            options[key] = value
    signature.bind(job.app, job, [], {}, **options)
    with mock.patch("subprocess.run", side_effect=AssertionError("unexpected provider call")):
        assert job.plan(backend)["ok"]
        assert job.worker_plan(backend)["reuse_supported"] == spec.supports_reuse
        if spec.accepts_detach:
            assert not job.worker_plan(backend, detach=False)["detached"]
            with pytest.raises(ValueError, match="detach must be a bool"):
                driver.run(job.app, job, [], {}, detach="no")
        else:
            with pytest.raises(ValueError, match="detached"):
                job.worker_plan(backend, detach=False)
        assert not job.plan(backend, detach="no")["ok"]
        with pytest.raises(ValueError, match="detach must be a bool"):
            job.app.bind(backend, detach="no")


@pytest.mark.parametrize(
    ("backend", "overrides", "reason"),
    [
        ("colab", dict(image=Image.from_dockerfile("Dockerfile")), "from_dockerfile"),
        ("colab", dict(min_disk=3.5), "min_disk"),
        ("colab", dict(gpu="T4", backend_config={"colab": {"tpu": "v5e1"}}), "cannot request both"),
        ("modal", dict(min_disk=3.5), "min_disk"),
        ("modal", dict(gpu="A100:1", min_gpus=2), "min_gpus"),
        ("modal", dict(gpu="H100:0"), "GPU count"),
        ("modal", dict(gpu="H100:many"), "GPU count"),
        ("cloudflare", dict(gpu="T4"), "CPU-only"),
        ("cloudflare", dict(min_cpu=9), "min_cpu"),
        ("cloudflare", dict(min_memory=15), "min_memory"),
        ("cloudflare", dict(min_disk=21), "min_disk"),
        ("cloudflare", dict(local_nvme_gb=21), "local_nvme_gb"),
        *[
            (
                "cloudflare",
                {key: 4, "backend_config": {"cloudflare": {"instance_type": "lite"}}},
                "lite",
            )
            for key in ("min_cpu", "min_memory", "min_disk", "local_nvme_gb")
        ],
    ],
)
def test_plans_and_run_reject_the_same_requests(job, backend, overrides, reason):
    fn = job.with_options(**overrides)
    with mock.patch("subprocess.run", side_effect=AssertionError("unexpected provider call")):
        report = fn.plan(backend)
        assert not report["ok"]
        with pytest.raises(ValueError, match=reason) as error:
            registry.load(backend).run(fn.app, fn, [], {})
        assert report["worker"]["error"] == str(error.value)


def test_planned_choices(job):
    assert job.with_options(min_memory=14).worker_plan("colab")["high_mem"]
    tpu = job.with_options(backend_config={"colab": {"tpu": "v5e1"}}).worker_plan("colab")
    assert tpu["tpu"] == "V5E1" and not tpu["high_mem"]
    modal = job.with_options(gpu=["A100:3", "H100"], min_gpus=2).worker_plan("modal")
    assert modal["placement"] == ["A100:3", "H100:2"]
    report = job.with_options(min_cpu=1.5).plan("cloudflare")
    (shape,) = report["candidates"]
    assert shape["machine"] == report["worker"]["placement"] == "standard-3"
    assert (shape["vcpus"], shape["memory_gb"], shape["disk_gb"], shape["gpu_count"]) == (
        2,
        8,
        16,
        0,
    )


def test_cli_blocks_invalid_resources(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text("""from runplz import App, Image
app = App("parity")
@app.function(image=Image.from_registry("python"), min_cpu=9)
def work(): pass
""")
    assert cli.main(["plan", "cloudflare", str(script), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and "min_cpu" in report["worker"]["error"]


@pytest.mark.parametrize("backend", ["modal", "cloudflare"])
def test_detach_requires_writable_persistent_output(job, backend):
    fn = job.with_options(backend_config={backend: {"detach": True}})
    assert fn.plan(backend, detach=False)["ok"]
    for volumes in [
        {},
        {"/out": "bucket", "/out/nested": "other"},
        {"/out": storage.volume("s3://bucket", access="rw")},
        {"/out": storage.volume("r2://bucket", access="ro")},
    ]:
        run = fn.with_options(volumes=volumes)
        report = run.plan(backend)
        assert not report["ok"]
        with pytest.raises(ValueError, match="/out") as error:
            registry.load(backend).run(fn.app, run, [], {})
        assert report["worker"]["error"] == str(error.value)
    scheme = "modal" if backend == "modal" else "r2"
    for source in ["bucket", storage.volume(f"{scheme}://bucket", access="rw")]:
        assert fn.with_options(volumes={"/out": source}).plan(backend)["ok"]


@pytest.mark.parametrize("value", [True, float("inf"), float("nan")])
def test_invalid_minima_rejected_at_definition(job, value):
    for key in ("min_cpu", "min_memory", "min_disk", "min_gpu_memory", "local_nvme_gb"):
        with pytest.raises(ValueError, match=key):
            job.with_options(**{key: value})
    with pytest.raises(ValueError, match="shm_gb"):
        job.with_options(preconditions={"shm_gb": value})


def test_fractional_minima_match_provider_commands(job):
    fn = job.with_options(min_disk=3.5, min_cpu=1.5)
    (vm,) = fn.plan("gcp")["candidates"]
    cmd = gcp.build_create_command(
        fn.app.gcp_config, fn, name="vm", machine_type=vm["machine"], accelerator=None
    )
    assert vm["boot_gb"] == 4 and "--boot-disk-size=4GB" in cmd
    for request in [fn, fn.with_options(min_disk=None, local_nvme_gb=3.5)]:
        (vm,) = request.plan("aws")["candidates"]
        cmd = aws.build_run_instances_command(
            fn.app.aws_config, request, name="vm", instance_type=vm["machine"], ami="ami"
        )
        mappings = json.loads(cmd[cmd.index("--block-device-mappings") + 1])
        assert vm["boot_gb"] == mappings[0]["Ebs"]["VolumeSize"] == 4
    with mock.patch.object(
        brev, "_brev_capture", return_value=SimpleNamespace(returncode=0, stdout="[]")
    ) as search:
        brev._pick_instance_types(fn)
    cmd = search.call_args.args[0]
    assert cmd[cmd.index("--min-vcpu") + 1] == "2"


@pytest.mark.parametrize("backend", ["local", "modal", "cloudflare", "slurm"])
def test_effective_preconditions_reach_worker(job, backend, monkeypatch):
    driver = registry.load(backend)
    target = driver if hasattr(driver, "build_bootstrap_env") else runtime
    build_env = runtime.build_bootstrap_env

    class Captured(Exception):
        pass

    def capture(**kwargs):
        raise Captured(build_env(**kwargs))

    monkeypatch.setattr(target, "build_bootstrap_env", capture)
    if backend == "local":
        monkeypatch.setattr(driver, "_build_image", lambda *args: "test-image")
    for request in [job, job.with_options(preconditions={"gpu_count": 2})]:
        with pytest.raises(Captured) as captured:
            driver.run(job.app, request, [], {})
        env = captured.value.args[0]
        if request is job:
            assert "RUNPLZ_PRECONDITIONS" not in env
        else:
            assert json.loads(env["RUNPLZ_PRECONDITIONS"]) == request.preconditions
    with (
        mock.patch.dict("os.environ", env, clear=True),
        mock.patch("subprocess.run", side_effect=FileNotFoundError),
    ):
        # The script path does not exist. Probing must fail before import.
        with pytest.raises(PreconditionFailed, match="gpu_count"):
            bootstrap.main()


def test_preconditions_cannot_be_overridden_by_env_or_secrets(job):
    for options in [{"env": {"RUNPLZ_PRECONDITIONS": "{}"}}, {"secrets": ["RUNPLZ_PRECONDITIONS"]}]:
        with pytest.raises(ValueError, match="reserved"):
            job.with_options(**options)


def test_worker_probes_only_requested_resources_and_reuses_gpu_query(monkeypatch, capsys):
    monkeypatch.setenv("RUNPLZ_MIN_GPU_MEMORY_GB", "8")
    monkeypatch.setenv(
        "RUNPLZ_PRECONDITIONS",
        json.dumps(dict(shm_gb=4, disk_free_gb=5, gpu_count=4, gpu_memory_gb=32)),
    )
    with (
        mock.patch("shutil.disk_usage", side_effect=[OSError(), SimpleNamespace(free=2**30)]),
        mock.patch("subprocess.run", return_value=SimpleNamespace(stdout="24576\n8192\n")) as query,
    ):
        with pytest.raises(PreconditionFailed) as failure:
            bootstrap.main()
    assert "disk_free_gb" in str(failure.value) and "min_gpu_memory_gb=8" in str(failure.value)
    assert query.call_count == 1
    warnings = capsys.readouterr().out
    assert "could not probe shm_gb" in warnings and "gpu_count=2" in warnings
    with mock.patch("subprocess.run", side_effect=AssertionError("unrequested GPU probe")):
        bootstrap._check_preconditions({"disk_free_gb": 1e-9})


@pytest.mark.parametrize(
    ("backend", "options"),
    [
        ("gcp", {"machine_type": "g2-standard-4"}),
        ("aws", {"instance_type": "g6.xlarge"}),
    ],
)
def test_known_machine_pins_enforce_each_minimum(job, backend, options):
    fn = job.with_options(gpu="L4", backend_config={backend: options})
    assert fn.plan(backend)["ok"]
    for key, minimum in [("min_cpu", 8), ("min_memory", 24), ("min_gpus", 2)]:
        request = fn.with_options(**{key: minimum})
        plan = request.plan(backend)
        assert not plan["ok"] and key in plan["worker"]["error"]
        selector = gcp.resolve_shapes if backend == "gcp" else aws.resolve_instance_types
        with pytest.raises(provisioning.CloudCliError, match=key):
            selector(fn.app.resolve_config(backend, request), request)


@pytest.mark.parametrize(
    ("backend", "options"),
    [
        ("gcp", {"machine_type": "n2-standard-4"}),
        ("aws", {"instance_type": "m6i.large"}),
    ],
)
def test_cpu_pins_cannot_serve_gpu_requests(job, backend, options):
    fn = job.with_options(backend_config={backend: options})
    assert fn.plan(backend)["ok"]
    assert not fn.with_options(gpu="T4").plan(backend)["ok"]
    assert not fn.with_options(min_memory=32).plan(backend)["ok"]


@pytest.mark.parametrize(
    ("pin", "model", "machine", "attached"),
    [
        ("nvidia-tesla-t4", "T4", "n1-standard-2", True),
        ("nvidia-l4", "L4", "g2-standard-4", False),
    ],
)
def test_standalone_gcp_accelerator_pin(job, pin, model, machine, attached):
    fn = job.with_options(backend_config={"gcp": {"accelerator": pin}})
    (item,) = fn.plan("gcp")["candidates"]
    assert (item["machine"], item["gpu"], item["gpu_count"]) == (machine, model, 1)
    cfg = fn.app.resolve_config("gcp", fn)
    choice, accelerator = gcp.resolve_shape(cfg, fn)
    assert choice == machine
    cmd = gcp.build_create_command(
        cfg, fn, name="demo", machine_type=choice, accelerator=accelerator
    )
    assert [arg for arg in cmd if arg.startswith("--accelerator=")] == (
        [f"--accelerator=type={pin},count=1"] if attached else []
    )
    assert fn.with_options(gpu=["H100", model]).plan("gcp")["ok"]
    typed = fn.with_options(accelerator=Accelerator(count=1)).plan("gcp")
    assert typed["ok"] and typed["candidates"][0]["machine"] == machine
    assert not fn.with_options(gpu="H100").plan("gcp")["ok"]
    assert not fn.with_options(min_gpu_memory=48).plan("gcp")["ok"]


def test_unknown_accelerator_pin_needs_a_machine(job):
    fn = job.with_options(backend_config={"gcp": {"accelerator": "new-device"}})
    assert "machine_type" in fn.plan("gcp")["worker"]["error"]
    custom = fn.with_options(backend_config={"gcp": {"machine_type": "custom-96-1024"}})
    assert custom.worker_plan("gcp")["placement"][0]["accelerator"] == "type=new-device,count=1"
