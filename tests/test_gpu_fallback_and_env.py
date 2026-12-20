"""Tests for GPU fallback lists, fast capacity failover, CLI --gpu, and worker GPU env (#272)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, AwsConfig, ColabConfig, GcpConfig, Image, cli
from runplz.backends import aws, brev, colab, gcp, modal, provisioning, ssh


def _write_tar(dest: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(dest, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_app_function_validates_and_normalizes_gpu_fallback_sequences():
    app = App("gpu-fallback")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, gpu=["A100", "L4", "A100", "T4"])
    def train():
        return "ok"

    assert train.gpu == ["A100", "L4", "T4"]
    cloned = train.with_options(gpu=("H100", "L4"))
    assert cloned.gpu == ["H100", "L4"]

    for bad in ([], [""], ["A100", " "], ["A100", 123], 42, "   "):
        with pytest.raises(ValueError, match="gpu"):

            @app.function(image=img, gpu=bad)  # type: ignore[arg-type]
            def _bad():
                pass


def test_cli_gpu_override_single_list_and_none(tmp_path: Path):
    script = tmp_path / "job.py"
    script.write_text(
        "from runplz import App, Image\n"
        "app = App('cli-gpu')\n"
        "img = Image.from_registry('python:3.12-slim')\n"
        "@app.function(image=img, gpu='A100')\n"
        "def train(): return 'ok'\n"
        "@app.function(image=img, min_cpu=2)\n"
        "def summarize(): return 'sum'\n",
        encoding="utf-8",
    )
    app = cli._load_app(script)

    # Comma-separated fallback overrides GPU-eligible function while leaving CPU-only function alone
    cli._apply_cli_gpu_override(app, "A100, L4, T4, L4", pytest.fail)
    assert app.functions["train"].gpu == ["A100", "L4", "T4"]
    assert app.functions["summarize"].gpu is None

    # Single GPU
    cli._apply_cli_gpu_override(app, "L4", pytest.fail)
    assert app.functions["train"].gpu == "L4"

    # --gpu none forces CPU
    app.functions["train"].min_gpu_memory = 24
    cli._apply_cli_gpu_override(app, "none", pytest.fail)
    assert app.functions["train"].gpu is None
    assert app.functions["train"].min_gpu_memory is None

    # Invalid specs fail cleanly
    errors: list[str] = []
    for bad in ("  ", "A100,,T4"):
        errors.clear()
        with pytest.raises(SystemExit):

            def _fail(msg: str) -> None:
                errors.append(msg)
                raise SystemExit(2)

            cli._apply_cli_gpu_override(app, bad, _fail)
        assert errors


def test_colab_ordered_gpu_fallback_fast_503_failover_and_worker_gpu_env(tmp_path: Path, capsys):
    script = tmp_path / "train.py"
    script.write_text("# train\n", encoding="utf-8")
    app = App("colab-fb", colab_config=ColabConfig(high_mem=True, fallback_to_standard_mem=True))

    @app.function(image=Image.from_registry("python:3.12-slim"), gpu=["A100", "L4", "T4"])
    def train():
        return "ok"

    train.module_file = str(script)
    app.repo_root = tmp_path

    assert colab.gpu_flags_for(["A100-40GB", "L4", "T4"], None) == ["A100", "L4", "T4"]
    assert colab.gpu_flag_for(["A100-40GB", "L4"], None) == "A100"

    seen_new_cmds: list[list[str]] = []
    slept: list[float] = []
    runner_text = ""

    def fake_run(cmd, **kwargs):
        nonlocal runner_text
        if "new" in cmd:
            seen_new_cmds.append(list(cmd))
            # A100 (both --high-mem and standard) returns deterministic HTTP 503
            if "A100" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Backend returned HTTP 503 while allocating A100"
                )
            # L4 succeeds immediately!
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": ""}))
            else:
                _write_tar(dest, {"ok.txt": b"done"})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_exec(cmd, **kwargs):
        nonlocal runner_text
        runner_text = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8")
        return (0, True)

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
        mock.patch("runplz.backends.colab.time.sleep", side_effect=slept.append),
    ):
        colab.run(app, train, [], {}, outputs_dir="out")

    # Fast failover: A100 --high-mem tried ONCE, A100 standard tried ONCE, then immediately L4!
    assert len(seen_new_cmds) == 3
    assert (
        "--gpu" in seen_new_cmds[0]
        and "A100" in seen_new_cmds[0]
        and "--high-mem" in seen_new_cmds[0]
    )
    assert (
        "--gpu" in seen_new_cmds[1]
        and "A100" in seen_new_cmds[1]
        and "--high-mem" not in seen_new_cmds[1]
    )
    assert (
        "--gpu" in seen_new_cmds[2]
        and "L4" in seen_new_cmds[2]
        and "--high-mem" not in seen_new_cmds[2]
    )
    # Zero sleep wasted on deterministic 503 capacity exhaustion!
    assert slept == []
    # Worker container env received allocated L4 hardware info (nested inside _WORKER_SRC repr)
    assert "RUNPLZ_GPU" in runner_text and "L4" in runner_text
    assert "RUNPLZ_GPU_VRAM_GB" in runner_text and "24" in runner_text
    ns_runner: dict = {}
    exec(compile(runner_text.rsplit("_launch()", 1)[0], "<runner>", "exec"), ns_runner)
    assert "'RUNPLZ_GPU': 'L4'" in ns_runner["_WORKER_SRC"]
    assert "'RUNPLZ_GPU_VRAM_GB': '24'" in ns_runner["_WORKER_SRC"]
    err = capsys.readouterr().err
    assert "failing over to 'L4'" in err


def test_gcp_and_aws_ordered_gpu_fallback_failover_on_capacity(tmp_path: Path):
    script = tmp_path / "train.py"
    script.write_text("# train\n", encoding="utf-8")

    # GCP: A100 (portable alias -> A100-40GB) hits ZONE_RESOURCE_POOL_EXHAUSTED -> fails over to L4!
    gcp_app = App(
        "gcp-fb",
        gcp_config=GcpConfig(project="p", zone="us-central1-a", on_finish="delete"),
    )

    @gcp_app.function(image=Image.from_registry("python:3.12-slim"), gpu=["A100", "L4", "T4"])
    def gcp_train():
        return "ok"

    gcp_train.module_file = str(script)
    gcp_app.repo_root = tmp_path

    assert provisioning.resolve_gpu_labels(gcp_train, provisioning.GCP_GPUS) == [
        "A100-40GB",
        "L4",
        "T4",
    ]
    shapes = gcp.resolve_shapes(gcp_app.gcp_config, gcp_train)
    assert [m for m, _ in shapes] == ["a2-highgpu-1g", "g2-standard-4", "n1-standard-2"]

    gcp_create_cmds: list[list[str]] = []

    def fake_gcp_cli(cmd, **kwargs):
        if "describe" in cmd:
            label = next(v for v in gcp_create_cmds[-1] if v.startswith("--labels="))
            return {
                "name": cmd[4],
                "id": "123",
                "labels": {"runplz": "1", "runplz-launch": label.split("=")[-1]},
            }
        gcp_create_cmds.append(list(cmd))
        if "--machine-type=a2-highgpu-1g" in cmd:
            raise provisioning.CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED: no A100 capacity")
        return None

    with (
        mock.patch.object(gcp, "run_cli", side_effect=fake_gcp_cli),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "apply_on_finish"),
        mock.patch("runplz.backends.gcp.run_on_provisioned_vm") as run_vm,
    ):
        run_vm.side_effect = lambda **kw: kw["provision"]()
        gcp.run(gcp_app, gcp_train, [], {}, outputs_dir="out")

    assert len(gcp_create_cmds) == 2
    assert "--machine-type=a2-highgpu-1g" in gcp_create_cmds[0]
    assert "--machine-type=g2-standard-4" in gcp_create_cmds[1]

    # AWS: L4 hits InsufficientInstanceCapacity -> fails over to T4!
    aws_app = App(
        "aws-fb",
        aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-1", on_finish="delete"),
    )

    @aws_app.function(image=Image.from_registry("python:3.12-slim"), gpu=["L4", "T4"])
    def aws_train():
        return "ok"

    aws_train.module_file = str(script)
    aws_app.repo_root = tmp_path

    assert aws.resolve_instance_types(aws_app.aws_config, aws_train) == ["g6.xlarge", "g4dn.xlarge"]

    aws_cmds: list[list[str]] = []

    def fake_aws_cli(cmd, **kwargs):
        aws_cmds.append(list(cmd))
        if "g6.xlarge" in cmd:
            raise provisioning.CloudCliError("InsufficientInstanceCapacity for g6.xlarge")
        return {"Instances": [{"InstanceId": "i-fallback123"}]}

    with (
        mock.patch.object(aws, "run_cli", side_effect=fake_aws_cli),
        mock.patch.object(aws, "_wait_running"),
        mock.patch.object(aws, "_public_ip", return_value="1.2.3.4"),
        mock.patch.object(aws, "apply_on_finish"),
        mock.patch("runplz.backends.aws.run_on_provisioned_vm") as run_vm_aws,
    ):
        run_vm_aws.side_effect = lambda **kw: kw["provision"]()
        aws.run(aws_app, aws_train, [], {}, outputs_dir="out")

    assert len(aws_cmds) == 2
    assert "g6.xlarge" in aws_cmds[0]
    assert "g4dn.xlarge" in aws_cmds[1]


def test_brev_modal_and_ssh_support_ordered_gpu_fallback_lists():
    app = App("multi-be")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, gpu=["A100", "L4", "T4"])
    def fn():
        return "ok"

    # Modal translates element-wise
    assert modal._modal_gpu_string(fn.gpu, None, 1) == ["A100", "L4", "T4"]

    # Brev searches each GPU tier in priority order and merges unique candidates
    search_calls: list[list[str]] = []

    def fake_brev_capture(cmd, **kwargs):
        search_calls.append(list(cmd))
        gpu_arg = cmd[cmd.index("--gpu-name") + 1]
        if gpu_arg == "A100":
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if gpu_arg == "L4":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps([{"type": "gcp-l4-1", "hourlyPrice": 0.8}]), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps([{"type": "aws-t4-1", "hourlyPrice": 0.5}]), stderr=""
        )

    with mock.patch.object(brev, "_brev_capture", side_effect=fake_brev_capture):
        picked = brev._pick_instance_types(fn, n=2)
    assert picked == ["gcp-l4-1", "aws-t4-1"]
    assert [c[c.index("--gpu-name") + 1] for c in search_calls] == ["A100", "L4", "T4"]

    # SSH spec-mismatch probe matches any entry in fallback list (no false warning on L4!)
    assert ssh._check_gpu("NVIDIA L4, 23034 MiB\n", fn) == []
    warns = ssh._check_gpu("NVIDIA V100, 16384 MiB\n", fn)
    assert len(warns) == 1 and "V100" in warns[0]


def test_bootstrap_populates_runplz_gpu_and_vram_env_vars(tmp_path: Path, monkeypatch):
    from runplz import bootstrap

    assert bootstrap._normalize_gpu_name("NVIDIA A100-SXM4-40GB") == "A100"
    assert bootstrap._normalize_gpu_name("NVIDIA L4") == "L4"
    assert bootstrap._normalize_gpu_name("Tesla T4") == "T4"
    assert bootstrap._normalize_gpu_name("NVIDIA H100 80GB HBM3") == "H100"
    assert bootstrap._normalize_gpu_name("NVIDIA RTX PRO 6000") == "G4"
    assert bootstrap._normalize_gpu_name("Custom Accelerator") == "Custom Accelerator"

    monkeypatch.delenv("RUNPLZ_GPU", raising=False)
    monkeypatch.delenv("RUNPLZ_GPU_VRAM_GB", raising=False)
    with mock.patch.object(
        bootstrap.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="NVIDIA L4, 24576\n", stderr=""
        ),
    ):
        bootstrap._populate_gpu_env()
    assert os.environ["RUNPLZ_GPU"] == "L4"
    assert os.environ["RUNPLZ_GPU_VRAM_GB"] == "24"

    # Existing RUNPLZ_GPU from backend is preserved, while missing VRAM is still filled
    monkeypatch.setenv("RUNPLZ_GPU", "A100")
    monkeypatch.delenv("RUNPLZ_GPU_VRAM_GB", raising=False)
    with mock.patch.object(
        bootstrap.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="NVIDIA A100-SXM4-40GB, 40960\n", stderr=""
        ),
    ):
        bootstrap._populate_gpu_env()
    assert os.environ["RUNPLZ_GPU"] == "A100"
    assert os.environ["RUNPLZ_GPU_VRAM_GB"] == "40"

    # Missing nvidia-smi on CPU boxes is a silent no-op
    monkeypatch.delenv("RUNPLZ_GPU", raising=False)
    monkeypatch.delenv("RUNPLZ_GPU_VRAM_GB", raising=False)
    with mock.patch.object(bootstrap.subprocess, "run", side_effect=FileNotFoundError):
        bootstrap._populate_gpu_env()
    assert "RUNPLZ_GPU" not in os.environ
    assert "RUNPLZ_GPU_VRAM_GB" not in os.environ

    # Already populated env short-circuits without calling nvidia-smi
    monkeypatch.setenv("RUNPLZ_GPU", "H100")
    monkeypatch.setenv("RUNPLZ_GPU_VRAM_GB", "80")
    with mock.patch.object(bootstrap.subprocess, "run", side_effect=AssertionError("skip")):
        bootstrap._populate_gpu_env()

    # Non-zero nvidia-smi exit and malformed lines are handled safely
    monkeypatch.delenv("RUNPLZ_GPU", raising=False)
    monkeypatch.delenv("RUNPLZ_GPU_VRAM_GB", raising=False)
    with mock.patch.object(
        bootstrap.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["nvidia-smi"], 1, stdout="", stderr="err"),
    ):
        bootstrap._populate_gpu_env()
    assert "RUNPLZ_GPU" not in os.environ

    with mock.patch.object(
        bootstrap.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="\nnot-csv\nNVIDIA T4, badnum\n", stderr=""
        ),
    ):
        bootstrap._populate_gpu_env()
    assert os.environ["RUNPLZ_GPU"] == "T4"
    assert "RUNPLZ_GPU_VRAM_GB" not in os.environ


def test_gpu_fallback_edge_cases_across_provisioning_gcp_aws_and_cli(tmp_path: Path):
    # provisioning.gpu_candidates & is_capacity_error branches
    assert provisioning.gpu_candidates(None) == []
    assert provisioning.gpu_candidates("T4") == ["T4"]
    assert provisioning.gpu_candidates(["A100", "L4", "A100"]) == ["A100", "L4"]
    assert provisioning.gpu_candidates(123) == ["123"]
    assert provisioning.is_capacity_error("ZONE_RESOURCE_POOL_EXHAUSTED", "gcp") is True
    assert provisioning.is_capacity_error("InsufficientInstanceCapacity", "aws") is True
    assert provisioning.is_capacity_error("something else", "unknown") is False

    app = App("edges")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, min_cpu=2)
    def cpu_fn():
        return "cpu"

    @app.function(image=img, gpu=["a100", "G4"], min_gpu_memory=80)
    def a100_80_fn():
        return "80g"

    @app.function(image=img, gpu=["H100", "T4"], min_cpu=1000)
    def impossible_fn():
        return "no"

    # Case-insensitive / A100-80GB alias resolution
    assert provisioning.resolve_gpu_labels(a100_80_fn, provisioning.GCP_GPUS) == ["A100-80GB", "G4"]

    # GCP resolve_shapes: explicit machine_type, CPU-only, and all-fail raises CloudCliError
    gcfg_pinned = GcpConfig(project="p", zone="z", machine_type="n2-standard-8")
    assert gcp.resolve_shapes(gcfg_pinned, cpu_fn) == [("n2-standard-8", None)]
    gcfg = GcpConfig(project="p", zone="z")
    assert gcp.resolve_shapes(gcfg, cpu_fn) == [("n2-standard-2", None)]
    with pytest.raises(provisioning.CloudCliError):
        gcp.resolve_shapes(gcfg, impossible_fn)

    # AWS resolve_instance_types: explicit instance_type, CPU-only, and all-fail raises
    acfg_pinned = AwsConfig(region="us-east-1", key_name="k", instance_type="g5.xlarge")
    assert aws.resolve_instance_types(acfg_pinned, cpu_fn) == ["g5.xlarge"]
    acfg = AwsConfig(region="us-east-1", key_name="k")
    assert aws.resolve_instance_types(acfg, cpu_fn) == ["m6i.large"]
    with pytest.raises(provisioning.CloudCliError):
        aws.resolve_instance_types(acfg, impossible_fn)

    # Non-capacity failure in GCP/AWS provision re-raises immediately without failover
    @app.function(image=img, gpu=["L4", "T4"])
    def two_gpu():
        return "ok"

    script = tmp_path / "job.py"
    script.write_text(
        "from runplz import App, Image\n"
        "app = App('cli-e2e')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim'), gpu='A100')\n"
        "def job(): return 'done'\n",
        encoding="utf-8",
    )
    two_gpu.module_file = str(script)
    app_g = App("g-noncap", gcp_config=gcfg)
    app_g.repo_root = tmp_path
    with (
        mock.patch.object(
            gcp, "run_cli", side_effect=provisioning.CloudCliError("PERMISSION_DENIED")
        ),
        mock.patch(
            "runplz.backends.gcp.run_on_provisioned_vm", side_effect=lambda **kw: kw["provision"]()
        ),
        pytest.raises(provisioning.CloudCliError, match="PERMISSION_DENIED"),
    ):
        gcp.run(app_g, two_gpu, [], {}, outputs_dir="out")

    app_a = App("a-noncap", aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-1"))
    app_a.repo_root = tmp_path
    with (
        mock.patch.object(aws, "run_cli", side_effect=provisioning.CloudCliError("AuthFailure")),
        mock.patch(
            "runplz.backends.aws.run_on_provisioned_vm", side_effect=lambda **kw: kw["provision"]()
        ),
        pytest.raises(provisioning.CloudCliError, match="AuthFailure"),
    ):
        aws.run(app_a, two_gpu, [], {}, outputs_dir="out")

    # End-to-end CLI --gpu flag wired through cli.main()
    seen_gpu = {}

    def fake_local_run(app_obj, fn_obj, args, kwargs, **kw):
        seen_gpu["gpu"] = fn_obj.gpu
        return "ok"

    from types import SimpleNamespace

    from runplz.backends import registry

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_local_run)):
        cli.main(["local", str(script), "--gpu", "L4,T4", "--no-log-file"])
    assert seen_gpu["gpu"] == ["L4", "T4"]
