"""Tests for cross-backend per-function ``backend_config`` overrides and ``with_options`` (#256)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from runplz import (
    App,
    AwsConfig,
    BrevConfig,
    CloudflareConfig,
    ColabConfig,
    GcpConfig,
    Image,
    ModalConfig,
    SlurmConfig,
    SshConfig,
)
from runplz.backends import aws, brev, cloudflare, colab, gcp, modal, ssh
from runplz.config import resolve_backend_config


def _make_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    return repo, script


def test_backend_config_validation_at_decoration_and_bind(tmp_path):
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("val-app", slurm_config=SlurmConfig(partition="general"))

    with pytest.raises(ValueError, match="backend_config must be a mapping"):

        @app.function(image=img, backend_config="slurm")  # type: ignore[arg-type]
        def bad_top():
            pass

    with pytest.raises(ValueError, match="not a configurable backend"):

        @app.function(image=img, backend_config={"local": {"foo": 1}})
        def bad_backend():
            pass

    with pytest.raises(ValueError, match="must be a dict of SlurmConfig"):

        @app.function(image=img, backend_config={"slurm": ["partition"]})  # type: ignore[dict-item]
        def bad_payload():
            pass

    with pytest.raises(ValueError, match="unknown SlurmConfig field 'partiton'"):

        @app.function(image=img, backend_config={"slurm": {"partiton": "bigmem"}})
        def bad_field():
            pass

    # Valid keys for multiple backends; invalid value for slurm caught on bind("slurm"),
    # but cleanly ignored when binding to local or another backend.
    @app.function(
        image=img,
        backend_config={
            "slurm": {"partition": "   "},
            "gcp": {"spot": False, "boot_disk_gb": 200},
            "aws": {"spot": False, "volume_gb": 200},
        },
    )
    def multi_stage():
        return "ok"

    multi_stage.module_file = str(script)

    # Non-Slurm backend ignores Slurm override cleanly.
    app.bind("local", repo_root=repo)
    # Binding Slurm validates SlurmConfig overrides eagerly.
    with pytest.raises(ValueError, match="SlurmConfig.partition"):
        app.bind("slurm", repo_root=repo)


def test_resolve_backend_config_across_all_configurable_backends(tmp_path):
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App(
        "all-backends",
        brev_config=BrevConfig(on_finish="stop"),
        ssh_config=SshConfig(use_docker=True),
        modal_config=ModalConfig(detach=False, exclude=("*.tmp",)),
        gcp_config=GcpConfig(project="my-proj", zone="us-central1-a", spot=True),
        aws_config=AwsConfig(region="us-east-1", key_name="k", spot=True),
        colab_config=ColabConfig(high_mem=False, on_finish="stop"),
        cloudflare_config=CloudflareConfig(account_id="acct-1", instance_type="basic"),
        slurm_config=SlurmConfig(partition="general"),
    )

    @app.function(
        image=img,
        backend_config={
            "brev": {"on_finish": "leave", "instance_type": "n1-standard-8"},
            "ssh": {"use_docker": False},
            "modal": {"detach": True, "exclude": ("data/*",)},
            "gcp": {"spot": False, "boot_disk_gb": 500},
            "aws": {"spot": False, "volume_gb": 500},
            "colab": {"tpu": "v5e1", "high_mem": True},
            "cloudflare": {"instance_type": "standard-4"},
            "slurm": {"partition": "bigmem"},
        },
    )
    def heavy():
        return "heavy"

    heavy.module_file = str(script)

    # Original App configs remain untouched; resolved configs carry per-function overrides.
    assert app.resolve_config("brev", heavy).on_finish == "leave"
    assert app.resolve_config("brev", heavy).instance_type == "n1-standard-8"
    assert app.brev_config.on_finish == "stop"

    assert app.resolve_config("ssh", heavy).use_docker is False
    assert app.ssh_config.use_docker is True

    assert app.resolve_config("modal", heavy).detach is True
    assert app.resolve_config("modal", heavy).exclude == ("data/*",)
    assert app.modal_config.detach is False

    assert app.resolve_config("gcp", heavy).spot is False
    assert app.resolve_config("gcp", heavy).boot_disk_gb == 500
    assert app.gcp_config is not None and app.gcp_config.spot is True

    assert app.resolve_config("aws", heavy).spot is False
    assert app.resolve_config("aws", heavy).volume_gb == 500
    assert app.aws_config is not None and app.aws_config.spot is True

    assert app.resolve_config("colab", heavy).tpu == "v5e1"
    assert app.resolve_config("colab", heavy).high_mem is True
    assert app.colab_config.high_mem is False

    assert app.resolve_config("cloudflare", heavy).instance_type == "standard-4"
    assert app.cloudflare_config.instance_type == "basic"

    assert app.resolve_config("slurm", heavy).partition == "bigmem"
    assert app.slurm_config.partition == "general"

    # Non-configurable backend returns None cleanly.
    assert resolve_backend_config(app, "local", heavy) is None

    # Detached dispatch honors per-function detach override.
    app.bind("modal", repo_root=repo)
    assert app._is_detached_dispatch({}, heavy) is True
    assert app._is_detached_dispatch({"detach": False}, heavy) is False


def test_gcp_and_aws_dry_run_honor_per_function_backend_config(tmp_path, capsys):
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")

    app = App(
        "cloud-hetero",
        gcp_config=GcpConfig(
            project="proj-1",
            zone="us-central1-a",
            spot=True,
            dry_run=True,
        ),
        aws_config=AwsConfig(
            region="us-east-1",
            key_name="my-key",
            ami="ami-12345678",
            spot=True,
            dry_run=True,
        ),
    )

    @app.function(
        image=img,
        backend_config={
            "gcp": {"spot": False, "boot_disk_gb": 500},
            "aws": {"spot": False, "instance_type": "r6i.2xlarge"},
        },
    )
    def on_demand_stage():
        return "ok"

    on_demand_stage.module_file = str(script)

    app.bind("gcp", repo_root=repo)
    on_demand_stage.remote()
    gcp_out = capsys.readouterr().out
    assert "--provisioning-model=SPOT" not in gcp_out
    assert "--boot-disk-size=500GB" in gcp_out

    app.bind("aws", repo_root=repo)
    on_demand_stage.remote()
    aws_out = capsys.readouterr().out
    assert "instance-market-options" not in aws_out
    assert "r6i.2xlarge" in aws_out


def test_ssh_brev_modal_colab_cloudflare_read_per_function_backend_config(tmp_path, capsys):
    """Verify each backend driver routes through resolve_backend_config."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App(
        "driver-wiring",
        ssh_config=SshConfig(use_docker=True),
        brev_config=BrevConfig(mode="container", on_finish="stop"),
        modal_config=ModalConfig(exclude=("old/*",)),
        colab_config=ColabConfig(high_mem=False, dry_run=True),
        cloudflare_config=CloudflareConfig(account_id="acct-1", dry_run=True),
    )

    @app.function(
        image=img,
        backend_config={
            "ssh": {"use_docker": False},
            "brev": {"on_finish": "leave", "max_runtime_seconds": 123},
            "modal": {"exclude": ("custom/*",)},
            "colab": {"high_mem": True, "tpu": "v5e1"},
            "cloudflare": {"instance_type": "standard-4"},
        },
    )
    def stage():
        return 1

    stage.module_file = str(script)
    app.repo_root = repo

    # SSH passes mode="native" from per-function use_docker=False override
    with (
        mock.patch.object(ssh, "wait_until_ssh_reachable"),
        mock.patch.object(ssh, "_warn_on_spec_mismatch"),
        mock.patch.object(ssh, "dispatch_to_target") as mock_dispatch,
    ):
        ssh.run(app, stage, [], {}, host="box.example.com", outputs_dir=str(tmp_path / "ssh_out"))
    assert mock_dispatch.call_args.kwargs["mode"] == "native"

    # Brev honors per-function max_runtime_seconds & on_finish="leave"
    with (
        mock.patch.object(brev, "_require_brev_cli"),
        mock.patch.object(brev, "_skip_onboarding"),
        mock.patch.object(brev, "_instance_exists", return_value=True),
        mock.patch.object(brev, "run_on_provisioned_vm") as mock_vm,
    ):
        brev.run(app, stage, [], {}, instance="my-box", outputs_dir=str(tmp_path / "brev_out"))
    assert mock_vm.call_args.kwargs["max_runtime_seconds"] == 123

    # Colab dry_run uses overridden tpu="v5e1"
    with mock.patch.object(colab, "_ensure_colab_cli"):
        colab.run(app, stage, [], {}, outputs_dir=str(tmp_path / "colab_out"))
    colab_out = capsys.readouterr().out
    assert "--tpu V5E1" in colab_out

    # Cloudflare dry_run uses overridden instance_type="standard-4"
    cloudflare.run(app, stage, [], {}, outputs_dir=str(tmp_path / "cf_out"))
    cf_out = capsys.readouterr().out
    assert "standard-4" in cf_out

    # Modal uses overridden exclude=("custom/*",)
    captured_exclude = {}

    def fake_render(image, *, repo, exclude, script_rel):
        captured_exclude["exclude"] = exclude
        raise RuntimeError("stop-early")

    with (
        mock.patch.dict("sys.modules", {"modal": mock.MagicMock()}),
        mock.patch.object(modal, "_render_modal_image", side_effect=fake_render),
        pytest.raises(RuntimeError, match="stop-early"),
    ):
        modal.run(app, stage, [], {}, outputs_dir=str(tmp_path / "modal_out"))
    assert captured_exclude["exclude"] == ("custom/*",)


def test_function_with_options_merges_and_does_not_mutate(tmp_path):
    _, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("opt-app")

    @app.function(
        image=img,
        min_memory=16,
        timeout=600,
        backend_config={"slurm": {"partition": "general", "qos": "normal"}},
    )
    def work():
        return 1

    work.module_file = str(script)

    scaled = work.with_options(
        min_memory=64,
        timeout=1800,
        backend_config={"slurm": {"partition": "bigmem"}, "gcp": {"spot": False}},
    )
    assert scaled is not work
    assert scaled.min_memory == 64
    assert scaled.timeout == 1800
    assert scaled.backend_config == {
        "slurm": {"partition": "bigmem", "qos": "normal"},
        "gcp": {"spot": False},
    }
    assert scaled.module_file == str(script)
    # Original Function and App registry are untouched.
    assert work.min_memory == 16
    assert work.timeout == 600
    assert work.backend_config == {"slurm": {"partition": "general", "qos": "normal"}}
    assert app.functions["work"] is work

    # min_gpus / num_gpus work cleanly via with_options
    gpu_clone = work.with_options(gpu="A100", min_gpus=2)
    assert gpu_clone.min_gpus == 2
    assert gpu_clone.num_gpus == 2

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        work.with_options(bogus_opt=123)

    # Confirm gcp/aws drivers remain importable and clean
    assert hasattr(gcp, "run") and hasattr(aws, "run")
