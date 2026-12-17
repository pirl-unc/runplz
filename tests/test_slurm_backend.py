"""Offline unit tests for the HPC Slurm + Apptainer/Singularity backend (#246)."""

from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, Image, SlurmConfig, runs, storage
from runplz.backends import registry, slurm
from runplz.storage.runtime import write_rpc_result


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _make_script(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("ignored\n", encoding="utf-8")
    (repo / "data.txt").write_text("ok\n", encoding="utf-8")
    return script


def test_slurm_config_validation_and_helpers():
    cfg = SlurmConfig(
        host="longleaf.unc.edu",
        partition="gpu",
        account="pirl",
        qos="gpu_access",
        runtime="apptainer",
        bind_paths=("/proj", "/work"),
        extra_sbatch_args=("--constraint=a100",),
        port=2222,
        poll_interval_s=1.5,
        detach=True,
    )
    assert cfg.host == "longleaf.unc.edu"
    assert cfg.runtime == "apptainer"

    with pytest.raises(ValueError, match="SlurmConfig.runtime"):
        SlurmConfig(runtime="podman")
    with pytest.raises(ValueError, match="SlurmConfig.partition"):
        SlurmConfig(partition="  ")
    with pytest.raises(ValueError, match="SlurmConfig.bind_paths"):
        SlurmConfig(bind_paths=["/proj"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="SlurmConfig.bind_paths"):
        SlurmConfig(bind_paths=("",))
    with pytest.raises(ValueError, match="SlurmConfig.port"):
        SlurmConfig(port=70000)
    with pytest.raises(ValueError, match="SlurmConfig.poll_interval_s"):
        SlurmConfig(poll_interval_s=0)
    with pytest.raises(ValueError, match="SlurmConfig.detach"):
        SlurmConfig(detach="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="SlurmConfig.dry_run"):
        SlurmConfig(dry_run="no")  # type: ignore[arg-type]

    assert slurm.format_slurm_time(30) == "00:01:00"
    assert slurm.format_slurm_time(3661) == "01:01:01"
    assert slurm.format_slurm_time(90061) == "1-01:01:01"

    fn_cpu = mock.Mock(gpu=None, num_gpus=1)
    assert slurm.resolve_gres(fn_cpu, SlurmConfig()) is None
    assert slurm.resolve_gres(fn_cpu, SlurmConfig(gres="gpu:h100:2")) == "gpu:h100:2"
    assert slurm.resolve_gres(mock.Mock(gpu="A100", num_gpus=2), SlurmConfig()) == "gpu:a100:2"
    assert slurm.resolve_gres(mock.Mock(gpu="any", num_gpus=1), SlurmConfig()) == "gpu:1"
    assert (
        slurm.resolve_gres(mock.Mock(gpu=["L40S", "A100"], num_gpus=1), SlurmConfig())
        == "gpu:l40s:1"
    )


def test_render_sbatch_script_all_runtimes_and_secret_redaction():
    img = Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime")
    fn = mock.Mock(
        name="train",
        image=img,
        gpu="A100",
        num_gpus=2,
        min_cpu=8,
        min_memory=32.5,
        timeout=7200,
    )
    common = dict(
        job_name="runplz-train-1234",
        run_dir="/work/run-1",
        repo_dir="/work/run-1/repo",
        out_dir="/work/run-1/out",
        log_path="/work/run-1/slurm.log",
        script_rel="job.py",
        function=fn,
        env={"RUNPLZ_FUNCTION": "train", "MY_FLAG": "1"},
        secret_names=("R2_SECRET_ACCESS_KEY",),
        secrets_file="/work/run-1/.runplz-secrets.env",
        volume_binds=(("/proj/ref", "/data/ref", True), ("/work/scratch", "/scratch", False)),
    )

    # Apptainer (default rootless HPC runtime)
    s_app = slurm.render_sbatch_script(
        config=SlurmConfig(
            partition="a100-gpu",
            account="pirl",
            qos="gpu_access",
            runtime="apptainer",
            bind_paths=("/nas",),
            extra_sbatch_args=("--exclusive",),
        ),
        **common,
    )
    assert "#SBATCH --partition=a100-gpu" in s_app
    assert "#SBATCH --account=pirl" in s_app
    assert "#SBATCH --qos=gpu_access" in s_app
    # Slurm stops parsing #SBATCH directives at the first executable statement:
    # every #SBATCH line must appear before `set -euo pipefail` and any other command.
    s_lines = s_app.splitlines()
    assert s_lines[0] == "#!/usr/bin/env bash"
    first_exec_idx = next(
        i for i, ln in enumerate(s_lines[1:], start=1) if ln.strip() and not ln.startswith("#")
    )
    assert s_lines[first_exec_idx] == "set -euo pipefail"
    sbatch_indices = [i for i, ln in enumerate(s_lines) if ln.startswith("#SBATCH")]
    assert sbatch_indices and max(sbatch_indices) < first_exec_idx
    assert "#SBATCH --cpus-per-task=8" in s_app
    assert "#SBATCH --mem=33280M" in s_app
    assert "#SBATCH --gres=gpu:a100:2" in s_app
    assert "#SBATCH --exclusive" in s_app
    assert "trap 'rm -f \"$_RUNPLZ_SECRETS_FILE\"' EXIT" in s_app
    assert "apptainer exec --nv --pwd /workspace" in s_app
    assert "--bind /proj/ref:/data/ref:ro" in s_app
    assert "--bind /work/scratch:/scratch" in s_app
    assert "--bind /nas" in s_app
    assert "docker://pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime" in s_app
    assert "python3 -m runplz._bootstrap" in s_app

    # Singularity with local .sif image
    s_sing = slurm.render_sbatch_script(
        config=SlurmConfig(runtime="singularity", image_uri="/proj/images/openvax.sif"),
        **common,
    )
    assert "singularity exec --nv" in s_sing
    assert "/proj/images/openvax.sif" in s_sing

    # Docker runtime passes -e KEY (never value)
    s_doc = slurm.render_sbatch_script(
        config=SlurmConfig(runtime="docker", bind_paths=("/nas:/nas",)),
        **common,
    )
    assert "docker run --rm --gpus all" in s_doc
    assert "-e R2_SECRET_ACCESS_KEY" in s_doc
    assert "-v /proj/ref:/data/ref:ro" in s_doc

    # Host runtime runs directly from repo_dir
    s_host = slurm.render_sbatch_script(config=SlurmConfig(runtime="host"), **common)
    assert "export RUNPLZ_SCRIPT=/work/run-1/repo/job.py" in s_host
    assert "cd /work/run-1/repo" in s_host


def test_slurm_local_attached_run_secrets_volumes_and_rpc_return(tmp_path, capsys):
    script = _make_script(tmp_path)
    repo = script.parent
    work_dir = tmp_path / "cluster_work"
    out_dir = tmp_path / "local_out"

    storage.profile(
        "hpc-shared",
        "shared",
        roots={"default": "/proj/hpc"},
        default_root="/proj/hpc",
        register=True,
        replace=True,
    )
    app = App(
        "hpc-app",
        slurm_config=SlurmConfig(
            partition="general",
            work_dir=str(work_dir),
            poll_interval_s=0.01,
        ),
    )

    @app.function(
        image=Image.from_registry("python:3.11-slim"),
        min_cpu=4,
        min_memory=8,
        volumes={"/data": storage.volume("shared://datasets", profile="hpc-shared", access="ro")},
        secrets=("MY_TOKEN",),
    )
    def run_job(x: int):
        return {"x": x}

    run_job.module_file = str(script)

    # Dry run prints script and touches nothing
    dry_app = App("dry", slurm_config=SlurmConfig(dry_run=True))

    @dry_app.function(image=Image.from_registry("python:3.11-slim"))
    def dry_fn():
        return 1

    dry_fn.module_file = str(script)
    dry_app.bind("slurm", outputs_dir=str(out_dir), repo_root=repo)
    assert dry_fn.remote() is None
    assert "#SBATCH --job-name=runplz-dry_fn-" in capsys.readouterr().out

    # Real local-mode attached run with mocked sbatch/squeue/sacct
    squeue_calls = {"n": 0}
    submitted_sbatch: dict[str, Path] = {}

    def fake_subprocess_run(cmd, **kwargs):
        if cmd[0] == "sbatch":
            sbatch_file = Path(cmd[2])
            submitted_sbatch["path"] = sbatch_file
            run_dir = sbatch_file.parent
            # Verify 0600 secrets file exists and secret is NOT inside job.sbatch
            sec_file = run_dir / ".runplz-secrets.env"
            assert sec_file.is_file()
            assert stat.S_IMODE(sec_file.stat().st_mode) == 0o600
            assert "super-secret-value" in sec_file.read_text(encoding="utf-8")
            assert "super-secret-value" not in sbatch_file.read_text(encoding="utf-8")
            # Simulate worker writing log, output file, and RPC result
            (run_dir / "slurm.log").write_text("hello from slurm\n", encoding="utf-8")
            (run_dir / "out" / "pred.tsv").write_text("p1\t0.99\n", encoding="utf-8")
            write_rpc_result(run_dir / "out", storage.ref("s3://bucket/pred.tsv"))
            return _completed(stdout="987654;cluster1\n")
        if cmd[0] == "squeue":
            squeue_calls["n"] += 1
            if squeue_calls["n"] == 1:
                return _completed(stdout="RUNNING\n")
            return _completed(stdout="")
        if cmd[0] == "sacct":
            return _completed(stdout="COMPLETED|0:0\n")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    app.bind("slurm", outputs_dir=str(out_dir), repo_root=repo)
    with (
        mock.patch.dict("os.environ", {"MY_TOKEN": "super-secret-value"}, clear=False),
        mock.patch.object(slurm.subprocess, "run", side_effect=fake_subprocess_run),
    ):
        result = run_job.remote(42)

    assert isinstance(result, storage.StorageRef)
    assert result.uri == "s3://bucket/pred.tsv"
    assert (out_dir / "pred.tsv").read_text(encoding="utf-8") == "p1\t0.99\n"
    assert "hello from slurm" in capsys.readouterr().out
    # .git was excluded from staged repo
    staged_repo = submitted_sbatch["path"].parent / "repo"
    assert (staged_repo / "data.txt").is_file()
    assert not (staged_repo / ".git").exists()
    # Receipt contains zero secret values
    receipt_text = (out_dir / ".runplz" / "run.json").read_text(encoding="utf-8")
    assert "super-secret-value" not in receipt_text
    assert json.loads(receipt_text)["slurm_job_id"] == "987654"

    # Failure state in sacct raises RuntimeError
    def fake_fail_run(cmd, **kwargs):
        if cmd[0] == "sbatch":
            return _completed(stdout="999001\n")
        if cmd[0] == "squeue":
            return _completed(stdout="")
        if cmd[0] == "sacct":
            return _completed(stdout="OUT_OF_MEMORY|0:9\n")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with (
        mock.patch.dict("os.environ", {"MY_TOKEN": "super-secret-value"}, clear=False),
        mock.patch.object(slurm.subprocess, "run", side_effect=fake_fail_run),
        pytest.raises(RuntimeError, match="OUT_OF_MEMORY"),
    ):
        run_job.remote(42)

    storage.unregister_profile("hpc-shared")


def test_slurm_ssh_detached_and_full_lifecycle(tmp_path, capsys):
    script = _make_script(tmp_path)
    repo = script.parent
    out_dir = tmp_path / "out_ssh"

    app = App(
        "remote-hpc",
        slurm_config=SlurmConfig(
            partition="general",
            work_dir="/work/users/me/runplz",
            ssh_key_path="/tmp/fake_key",
            port=2222,
        ),
    )

    @app.function(
        image=Image.from_registry("ubuntu:22.04"),
        outputs=storage.output("s3://bucket/out", name="archive"),
    )
    def align():
        return "done"

    align.module_file = str(script)

    ssh_cmds: list[list[str]] = []

    def fake_ssh_run(cmd, **kwargs):
        ssh_cmds.append(list(cmd))
        joined = " ".join(cmd)
        if cmd[0] == "rsync":
            return _completed()
        if "sbatch --parsable" in joined:
            return _completed(stdout="555123\n")
        if "squeue --me" in joined:
            return _completed(
                stdout="555123|runplz-align-abcd|RUNNING|general|00:05:12|None\n"
                "555124|other-user-job|PENDING|general|00:00:00|Priority\n"
            )
        if "squeue -h -j 555123" in joined:
            return _completed(stdout="RUNNING\n")
        if "scancel 555123" in joined:
            return _completed()
        if "tail -n 20" in joined:
            return _completed(stdout="log line\n")
        if "os.walk(root)" in joined:
            return _completed(stdout=json.dumps([["a.bam", 1000], ["summary.json", 50]]))
        return _completed()

    app.bind(
        "slurm", host="longleaf.unc.edu", outputs_dir=str(out_dir), detach=True, repo_root=repo
    )
    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_ssh_run):
        receipt = align.remote()
        assert isinstance(receipt, dict)
        assert receipt["slurm_job_id"] == "555123"
        assert receipt["host"] == "longleaf.unc.edu"
        assert receipt["metadata_only"] is True

        # list_jobs via registry
        jobs = registry.list_jobs("slurm", slurm_host="longleaf.unc.edu", partition="general")
        assert len(jobs) == 1
        assert jobs[0].name == "longleaf.unc.edu:555123:runplz-align-abcd"
        assert jobs[0].function == "align"
        assert "RUNNING" in jobs[0].status

        # runs.status / runs.tail / runs.kill / runs.collect dispatch seamlessly!
        assert runs.status(outputs_dir=out_dir, host_override=None, run_id_override=None) == 0
        assert "RUNNING" in capsys.readouterr().out
        assert (
            runs.tail(
                outputs_dir=out_dir,
                host_override=None,
                run_id_override=None,
                lines=20,
                follow=False,
            )
            == 0
        )
        assert runs.kill(outputs_dir=out_dir, host_override=None, run_id_override=None) == 0
        assert "Cancelled Slurm job 555123" in capsys.readouterr().out

        # Selective collect (dry-run, filtered rsync, full rsync, and budget failure)
        assert runs.collect(out_dir, include=("*.json",), dry_run=True) == 0
        assert "would collect 1 file(s) (50 bytes)" in capsys.readouterr().out
        assert runs.collect(out_dir, include=("*.json",)) == 0
        assert runs.collect(out_dir) == 0
        with pytest.raises(RuntimeError):
            runs.collect(out_dir, include=("*.bam",), max_bytes=10)


def test_slurm_local_collect_status_tail_kill_and_errors(tmp_path, capsys):
    remote_out = tmp_path / "cluster_out"
    (remote_out / ".runplz").mkdir(parents=True)
    (remote_out / "report.json").write_text('{"ok": true}\n', encoding="utf-8")
    (remote_out / "big.bam").write_bytes(b"0" * 500)
    log_file = tmp_path / "slurm.log"
    log_file.write_text("line1\nline2\n", encoding="utf-8")

    local_out = tmp_path / "local_out"
    receipt = {
        "schema_version": 1,
        "backend": "slurm",
        "run_id": "slurm-test-1",
        "slurm_job_id": "444111",
        "host": None,
        "remote_out_dir": str(remote_out),
        "remote_log_path": str(log_file),
        "metadata_only": False,
    }
    slurm._write_receipt(local_out, receipt)

    # Local selective collect copies only matching files
    assert slurm.collect(local_out, include=("*.json",)) == 0
    assert (local_out / "report.json").is_file()
    assert not (local_out / "big.bam").exists()

    # Local full collect copies everything
    assert slurm.collect(local_out) == 0
    assert (local_out / "big.bam").is_file()

    # Local status falls back to sacct when not in squeue; kill error propagates code
    def fake_local(cmd, **kwargs):
        if cmd[0] == "squeue":
            return _completed(stdout="")
        if cmd[0] == "sacct":
            return _completed(stdout="COMPLETED|0:0\n")
        if cmd[0] == "scancel":
            return _completed(stderr="invalid job", returncode=1)
        if cmd[0] == "tail":
            return _completed(stdout="line2\n")
        return _completed()

    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_local):
        assert slurm.status(local_out) == 0
        assert "COMPLETED (exit=0)" in capsys.readouterr().out
        assert slurm.tail(local_out, lines=1, follow=False) == 0
        assert slurm.kill(local_out) == 1
        assert "invalid job" in capsys.readouterr().err

    # Missing receipt raises RuntimeError
    with pytest.raises(RuntimeError, match="No Slurm run receipt"):
        slurm.status(tmp_path / "missing")

    # Non-slurm receipt raises RuntimeError
    bad_dir = tmp_path / "other_backend"
    (bad_dir / ".runplz").mkdir(parents=True)
    (bad_dir / ".runplz" / "run.json").write_text('{"backend": "modal"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="not a Slurm run receipt"):
        slurm.status(bad_dir)

    # Edge helpers: work_root, SSH log chunk, metadata-only local sync, sacct/squeue edge cases
    ssh_opts = slurm.SshOptions()
    with mock.patch.dict("os.environ", {"SCRATCH": str(tmp_path / "scratch")}, clear=False):
        assert slurm._resolve_work_root(SlurmConfig(), host=None, ssh_opts=ssh_opts).endswith(
            "runplz-slurm"
        )
    with mock.patch.object(
        slurm.subprocess,
        "run",
        return_value=_completed(stdout="/scratch/u/runplz-slurm\n"),
    ):
        assert (
            slurm._resolve_work_root(SlurmConfig(), host="hpc", ssh_opts=ssh_opts)
            == "/scratch/u/runplz-slurm"
        )
    with mock.patch.object(slurm.subprocess, "run", return_value=_completed(stdout="chunk\n")):
        txt, off = slurm._read_cluster_log_chunk(
            "/x/slurm.log", offset=0, host="hpc", ssh_opts=ssh_opts
        )
        assert txt == "chunk\n" and off == 6

    meta_out = tmp_path / "meta_only_out"
    (remote_out / ".runplz" / "result.json").write_text('{"version":1}\n', encoding="utf-8")
    slurm._sync_outputs_back(
        str(remote_out), meta_out, host=None, ssh_opts=ssh_opts, metadata_only=True
    )
    assert (meta_out / ".runplz" / "result.json").is_file()
    assert not (meta_out / "big.bam").exists()

    assert slurm.parse_squeue_rows("\nnot-piped\na|b|c\n") == []
    with mock.patch.object(slurm.subprocess, "run", return_value=_completed(returncode=1)):
        assert slurm.list_jobs() == []
        assert slurm._query_squeue_state("1", host=None, ssh_opts=ssh_opts) is None
        assert slurm._query_sacct_result("1", host=None, ssh_opts=ssh_opts) == ("UNKNOWN", 0)
    with mock.patch.object(
        slurm.subprocess, "run", return_value=_completed(stdout="FAILED|bad:0\n")
    ):
        assert slurm._query_sacct_result("1", host=None, ssh_opts=ssh_opts) == ("FAILED", 1)


def test_slurm_partition_and_qos_routing_mixed_stages(tmp_path):
    """#256: GPU auto-routing, CPU fallback, and explicit per-function overrides in one App."""
    script = _make_script(tmp_path)
    repo = script.parent

    with pytest.raises(ValueError, match="SlurmConfig.gpu_partition"):
        SlurmConfig(gpu_partition="   ")
    with pytest.raises(ValueError, match="SlurmConfig.gpu_qos"):
        SlurmConfig(gpu_qos="")

    cfg = SlurmConfig(
        partition="general",
        qos="normal",
        gpu_partition="l4-gpu",
        gpu_qos="gpu_access",
        work_dir=str(tmp_path / "work"),
        poll_interval_s=0.01,
    )
    app = App("hetero-pipeline", slurm_config=cfg)
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img, gpu="L4", min_cpu=8, min_memory=32)
    def gpu_stage():
        return "gpu"

    @app.function(image=img, min_cpu=4, min_memory=16)
    def cpu_stage():
        return "cpu"

    @app.function(
        image=img,
        min_cpu=16,
        min_memory=256,
        backend_config={"slurm": {"partition": "bigmem", "qos": "bigmem_access"}},
    )
    def bigmem_stage():
        return "bigmem"

    @app.function(
        image=img,
        gpu="A100",
        backend_config={"slurm": {"partition": "a100-dedicated"}},
    )
    def custom_gpu_stage():
        return "a100"

    @app.function(
        image=img,
        gpu="H100",
        backend_config={"slurm": {"gpu_partition": "h100-gpu", "gpu_qos": "h100_qos"}},
    )
    def custom_gpu_partition_stage():
        return "h100"

    for fn in (
        gpu_stage,
        cpu_stage,
        bigmem_stage,
        custom_gpu_stage,
        custom_gpu_partition_stage,
    ):
        fn.module_file = str(script)

    assert slurm.resolve_partition_and_qos(gpu_stage, cfg) == ("l4-gpu", "gpu_access")
    assert slurm.resolve_partition_and_qos(cpu_stage, cfg) == ("general", "normal")
    assert slurm.resolve_partition_and_qos(bigmem_stage, cfg) == ("bigmem", "bigmem_access")
    # Explicit per-function partition wins over SlurmConfig.gpu_partition,
    # while gpu_qos still applies.
    assert slurm.resolve_partition_and_qos(custom_gpu_stage, cfg) == (
        "a100-dedicated",
        "gpu_access",
    )
    assert slurm.resolve_partition_and_qos(custom_gpu_partition_stage, cfg) == (
        "h100-gpu",
        "h100_qos",
    )

    # GPU function falls back to default partition/qos when gpu_partition/gpu_qos are unset.
    plain_cfg = SlurmConfig(partition="general", qos="normal")
    assert slurm.resolve_partition_and_qos(gpu_stage, plain_cfg) == ("general", "normal")

    def render(fn):
        return slurm.render_sbatch_script(
            job_name=f"runplz-{fn.name}-1",
            run_dir="/w/r",
            repo_dir="/w/r/repo",
            out_dir="/w/r/out",
            log_path="/w/r/slurm.log",
            script_rel="job.py",
            function=fn,
            config=cfg,
            env={"RUNPLZ_FUNCTION": fn.name},
        )

    s_gpu = render(gpu_stage)
    assert "#SBATCH --partition=l4-gpu" in s_gpu
    assert "#SBATCH --qos=gpu_access" in s_gpu
    assert "#SBATCH --gres=gpu:l4:1" in s_gpu

    s_cpu = render(cpu_stage)
    assert "#SBATCH --partition=general" in s_cpu
    assert "#SBATCH --qos=normal" in s_cpu
    assert "--gres=" not in s_cpu

    s_bigmem = render(bigmem_stage)
    assert "#SBATCH --partition=bigmem" in s_bigmem
    assert "#SBATCH --qos=bigmem_access" in s_bigmem
    assert "#SBATCH --mem=262144M" in s_bigmem

    s_custom_gpu = render(custom_gpu_stage)
    assert "#SBATCH --partition=a100-dedicated" in s_custom_gpu
    assert "#SBATCH --qos=gpu_access" in s_custom_gpu

    # End-to-end mocked dispatch records resolved partition/qos in receipt.
    submitted_scripts: dict[str, str] = {}

    def fake_run(cmd, **kwargs):
        if cmd[0] == "sbatch":
            p = Path(cmd[2])
            submitted_scripts["text"] = p.read_text(encoding="utf-8")
            return _completed(stdout="424242\n")
        if cmd[0] == "squeue":
            return _completed(stdout="")
        if cmd[0] == "sacct":
            return _completed(stdout="COMPLETED|0:0\n")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    out_dir = tmp_path / "bigmem_out"
    app.bind("slurm", outputs_dir=str(out_dir), repo_root=repo)
    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_run):
        bigmem_stage.remote()

    assert "#SBATCH --partition=bigmem" in submitted_scripts["text"]
    assert "#SBATCH --qos=bigmem_access" in submitted_scripts["text"]
    receipt = json.loads((out_dir / ".runplz" / "run.json").read_text(encoding="utf-8"))
    assert receipt["partition"] == "bigmem"
    assert receipt["qos"] == "bigmem_access"
