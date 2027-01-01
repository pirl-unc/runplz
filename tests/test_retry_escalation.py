"""Tests for typed job failures and OOM/timeout/preemption retry escalation (#257)."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import (
    App,
    AwsConfig,
    ContainerLaunchError,
    GcpConfig,
    GpuOutOfMemoryError,
    Image,
    JobFailureError,
    JobTimeoutError,
    OutOfMemoryError,
    PreemptedError,
    Retries,
    SlurmConfig,
    SshConfig,
)
from runplz.backends import aws, gcp, local, modal, registry, slurm, ssh_common
from runplz.backends.provisioning import max_host_memory_gb, next_gpu_vram_tier
from runplz.errors import classify_failure


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _make_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    return repo, script


def test_classify_failure_taxonomy():
    oom = classify_failure("killed", exit_code=137, backend="local")
    assert isinstance(oom, OutOfMemoryError)
    assert isinstance(oom, JobFailureError)
    assert isinstance(oom, RuntimeError)
    assert oom.exit_code == 137 and oom.backend == "local"

    oom_state = classify_failure("slurm oom", backend="slurm", backend_state="OUT_OF_MEMORY")
    assert isinstance(oom_state, OutOfMemoryError)

    oom_flag = classify_failure("docker killed", oom_killed=True, backend="ssh")
    assert isinstance(oom_flag, OutOfMemoryError)

    to = classify_failure("timed out", exit_code=124, backend="colab")
    assert isinstance(to, JobTimeoutError) and isinstance(to, RuntimeError)

    to_state = classify_failure("slurm timeout", backend="slurm", backend_state="DEADLINE")
    assert isinstance(to_state, JobTimeoutError)

    pre = classify_failure("reclaimed", backend="slurm", backend_state="NODE_FAIL")
    assert isinstance(pre, PreemptedError) and isinstance(pre, RuntimeError)

    pre_spot = classify_failure("aws spot", stderr="Server.SpotInstanceTermination", backend="aws")
    assert isinstance(pre_spot, PreemptedError)

    plain = classify_failure(
        "script exited 1", exit_code=1, backend="slurm", backend_state="FAILED"
    )
    assert type(plain) is RuntimeError


def test_retry_policy_validation_and_default_no_retry(tmp_path):
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("val-retry")

    with pytest.raises(ValueError, match="memory_multiplier"):
        Retries(memory_multiplier=0.5)

    with pytest.raises(ValueError, match="timeout_multiplier"):
        Retries(timeout_multiplier=0.9)

    with pytest.raises(ValueError, match="max_memory"):
        Retries(max_memory=0)

    with pytest.raises(TypeError, match="num_gpus"):

        @app.function(image=img, num_gpus=2)  # type: ignore[call-arg]
        def bad_legacy_num_gpus():
            pass

    @app.function(image=img, min_memory=8)
    def default_no_retry():
        return "ok"

    default_no_retry.module_file = str(script)
    calls = {"n": 0}

    def fake_run(app_obj, fn, args, kwargs, **kw):
        calls["n"] += 1
        raise OutOfMemoryError("oom")

    app.bind("local", repo_root=repo)
    with (
        mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)),
        pytest.raises(OutOfMemoryError),
    ):
        default_no_retry.remote()
    # Default retries=0 preserves existing behavior (single attempt, no escalation).
    assert calls["n"] == 1


def test_remote_oom_timeout_preemption_escalation_and_clamping(tmp_path, capsys):
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("esc-app", ssh_config=SshConfig(max_runtime_seconds=100))

    @app.function(
        image=img,
        min_memory=16,
        timeout=600,
        retries=Retries(
            3,
            delay=0.0,
            memory_multiplier=2.0,
            max_memory=48,
            timeout_multiplier=1.5,
        ),
    )
    def heavy(sample: str):
        return sample

    heavy.module_file = str(script)

    # 1. OOM -> 16 -> 32 -> 48 (clamped to max_memory=48), original fn untouched
    seen_mems: list[float | None] = []
    seen_timeouts: list[int] = []

    def fake_oom(app_obj, fn, args, kwargs, **kw):
        seen_mems.append(fn.min_memory)
        seen_timeouts.append(fn.timeout)
        if len(seen_mems) < 3:
            raise OutOfMemoryError("oom")
        return f"done:{args[0]}"

    app.bind("local", repo_root=repo)
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_oom)):
        assert heavy.remote("s1") == "done:s1"
    assert seen_mems == [16, 32.0, 48.0]
    assert seen_timeouts == [600, 600, 600]
    assert heavy.min_memory == 16  # never mutated

    # 2. Timeout -> escalates both fn.timeout AND active backend's max_runtime_seconds!
    seen_to: list[tuple[int, int | None]] = []

    def fake_timeout(app_obj, fn, args, kwargs, **kw):
        cfg = app_obj.resolve_config("ssh", fn)
        seen_to.append((fn.timeout, cfg.max_runtime_seconds))
        if len(seen_to) == 1:
            raise JobTimeoutError("timed out")
        return "ok-after-timeout"

    app.bind("ssh", host="box", repo_root=repo)
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_timeout)):
        assert heavy.remote("s2") == "ok-after-timeout"
    assert seen_to == [(600, 100), (900, 150)]
    assert heavy.timeout == 600

    # 3. PreemptedError and plain RuntimeError retry WITHOUT inflating memory or timeout
    seen_plain: list[tuple[float | None, int]] = []

    def fake_preempt_and_runtime(app_obj, fn, args, kwargs, **kw):
        seen_plain.append((fn.min_memory, fn.timeout))
        if len(seen_plain) == 1:
            raise PreemptedError("preempted")
        if len(seen_plain) == 2:
            raise RuntimeError("transient")
        return "recovered"

    app.bind("local", repo_root=repo)
    with mock.patch.object(
        registry, "load", return_value=SimpleNamespace(run=fake_preempt_and_runtime)
    ):
        assert heavy.remote("s3") == "recovered"
    assert seen_plain == [(16, 600), (16, 600), (16, 600)]

    # 4. Unset min_memory logs warning and retries without crashing
    @app.function(image=img, retries=Retries(1, delay=0.0))
    def no_mem_fn():
        return "ok"

    no_mem_fn.module_file = str(script)
    n_calls = {"n": 0}

    def fake_no_mem(app_obj, fn, args, kwargs, **kw):
        n_calls["n"] += 1
        if n_calls["n"] == 1:
            raise OutOfMemoryError("oom")
        return fn.min_memory

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_no_mem)):
        assert no_mem_fn.remote() is None
    assert "min_memory is unset" in capsys.readouterr().err

    # 5. Per-call retry override on .remote(), AND user function declaring `retries` kwarg
    @app.function(image=img, min_memory=4)
    def download(url: str, retries: int = 1):
        return (url, retries)

    download.module_file = str(script)
    seen_user_kw: dict = {}

    def fake_dl(app_obj, fn, args, kwargs, **kw):
        seen_user_kw.update(kwargs)
        return kwargs["retries"]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_dl)):
        assert download.remote("https://x", retries=7) == 7
    assert seen_user_kw["retries"] == 7

    # Function without a `retries` param accepts per-call retries=... on .remote()
    @app.function(image=img, min_memory=4)
    def simple(x: int):
        return x

    simple.module_file = str(script)
    mems_per_call: list[float | None] = []

    def fake_simple(app_obj, fn, args, kwargs, **kw):
        mems_per_call.append(fn.min_memory)
        if len(mems_per_call) == 1:
            raise OutOfMemoryError("oom")
        return args[0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_simple)):
        assert simple.remote(5, retries=Retries(1, delay=0.0, memory_multiplier=3.0)) == 5
    assert mems_per_call == [4, 12.0]


def test_map_thread_safe_per_shard_memory_escalation(tmp_path):
    """Concurrent .map() shards escalate independently without mutating sibling shards."""
    repo, script = _make_repo(tmp_path)
    app = App("map-esc")

    @app.function(
        image=Image.from_registry("python:3.11-slim"),
        min_memory=8,
        retries=Retries(2, delay=0.0, memory_multiplier=2.0, max_memory=24),
    )
    def run_shard(shard_id: int):
        return shard_id

    run_shard.module_file = str(script)
    lock = threading.Lock()
    history: dict[int, list[float | None]] = {0: [], 1: [], 2: [], 3: []}

    def fake_run(app_obj, fn, args, kwargs, **kw):
        sid = args[0]
        with lock:
            history[sid].append(fn.min_memory)
            attempt = len(history[sid])
        # Shard 1 OOMs twice -> succeeds at clamped 24 GB
        if sid == 1 and attempt < 3:
            raise OutOfMemoryError("shard 1 oom")
        # Shard 2 gets preempted once -> succeeds on attempt 2 at SAME 8 GB
        if sid == 2 and attempt == 1:
            raise PreemptedError("shard 2 preempted")
        # Shard 3 always OOMs -> fails after 3 attempts
        if sid == 3:
            raise OutOfMemoryError("shard 3 always oom")
        return f"ok-{sid}@{fn.min_memory}"

    app.bind("local", repo_root=repo)
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        results = run_shard.map([0, 1, 2, 3], max_concurrency=4, return_exceptions=True)

    assert history[0] == [8]
    assert history[1] == [8, 16.0, 24.0]
    assert history[2] == [8, 8]
    assert history[3] == [8, 16.0, 24.0]
    assert results[0].ok and results[0].attempts == 1
    assert results[1].ok and results[1].attempts == 3 and results[1].value == "ok-1@24.0"
    assert results[2].ok and results[2].attempts == 2 and results[2].value == "ok-2@8"
    assert not results[3].ok and isinstance(results[3].error, OutOfMemoryError)
    assert results[3].attempts == 3
    assert run_shard.min_memory == 8


def test_slurm_oom_and_preempted_retry_sbatch_progression(tmp_path):
    """Slurm OUT_OF_MEMORY escalates #SBATCH --mem; PREEMPTED retries with identical --mem."""
    repo, script = _make_repo(tmp_path)
    app = App(
        "slurm-esc",
        slurm_config=SlurmConfig(
            partition="general",
            work_dir=str(tmp_path / "work"),
            poll_interval_s=0.01,
        ),
    )

    @app.function(
        image=Image.from_registry("python:3.11-slim"),
        min_memory=8,
        timeout=600,
        retries=Retries(3, delay=0.0, memory_multiplier=2.0, max_memory=20),
    )
    def align():
        return "aligned"

    align.module_file = str(script)

    submitted_mems: list[str] = []
    # Attempt 1: OUT_OF_MEMORY -> Attempt 2: PREEMPTED
    # -> Attempt 3: OUT_OF_MEMORY -> Attempt 4: COMPLETED
    sacct_sequence = [
        "101|OUT_OF_MEMORY|0:9|5||00:00:05|1|8192M|n1\n101.batch|OUT_OF_MEMORY|0:9|5|8200M|00:00:05|1||n1\n",
        "102|PREEMPTED|0:0|3||00:00:03|1|16384M|n1\n",
        "103|OUT_OF_MEMORY|0:9|6||00:00:06|1|16384M|n1\n",
        "104|COMPLETED|0:0|9||00:00:09|1|20480M|n1\n",
    ]
    idx = {"n": 0}

    def fake_run(cmd, **kwargs):
        if cmd[0] == "bash" and "apptainer pull" in cmd[2]:
            return _completed()
        if cmd[0] == "sbatch":
            text = Path(cmd[2]).read_text(encoding="utf-8")
            mem_line = next(ln for ln in text.splitlines() if ln.startswith("#SBATCH --mem="))
            submitted_mems.append(mem_line.split("=", 1)[1])
            job_id = str(101 + idx["n"])
            idx["n"] += 1
            return _completed(stdout=f"{job_id}\n")
        if cmd[0] == "squeue":
            return _completed(stdout="")
        if cmd[0] == "sacct":
            return _completed(stdout=sacct_sequence[idx["n"] - 1])
        raise AssertionError(f"Unexpected cmd: {cmd}")

    out_dir = tmp_path / "out_slurm"
    app.bind("slurm", outputs_dir=str(out_dir), repo_root=repo)
    with mock.patch.object(slurm.subprocess, "run", side_effect=fake_run):
        align.remote()

    # 8 GB -> OOM -> 16 GB -> PREEMPTED (stays 16 GB!) -> OOM -> clamped 20 GB!
    assert submitted_mems == ["8192M", "16384M", "16384M", "20480M"]
    receipt = json.loads((out_dir / ".runplz" / "run.json").read_text(encoding="utf-8"))
    assert receipt["metrics"]["attempts"] == 4


def _owned_gcp():
    labels = {"runplz": "1"}

    def cli(cmd, **kw):
        if "create" in cmd:
            labels["runplz-launch"] = next(c for c in cmd if c.startswith("--labels=")).split("=")[
                -1
            ]
        if "describe" in cmd:
            return {"id": "41", "labels": labels, "name": cmd[4]}

    return cli


def test_cross_backend_failure_classification_gcp_aws_local_modal_ssh(tmp_path):
    """Spot preemption on GCP/AWS, runtime cap on SSH, and exit 137 on Local/Modal."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")

    # 1. Local Docker exit 137 -> OutOfMemoryError; exit 124 -> JobTimeoutError
    app_local = App("loc")

    @app_local.function(image=img)
    def loc_fn():
        return 1

    loc_fn.module_file = str(script)
    app_local.repo_root = repo
    with (
        mock.patch.object(local, "_build_image", return_value="sha256:" + "a" * 64),
        mock.patch.object(local, "_nvidia_available", return_value=False),
        mock.patch.object(
            local.subprocess,
            "run",
            side_effect=subprocess.CalledProcessError(137, ["docker"]),
        ),
        pytest.raises(OutOfMemoryError),
    ):
        local.run(app_local, loc_fn, [], {}, outputs_dir=str(tmp_path / "loc_out"))

    # 2. Modal exit 137 -> OutOfMemoryError
    with (
        mock.patch.dict("sys.modules", {"modal": mock.MagicMock()}),
        mock.patch.object(modal, "_render_modal_image", return_value="image = None"),
        mock.patch.object(
            modal.subprocess,
            "run",
            side_effect=subprocess.CalledProcessError(137, ["modal"]),
        ),
        pytest.raises(OutOfMemoryError),
    ):
        modal.run(app_local, loc_fn, [], {}, outputs_dir=str(tmp_path / "mod_out"))

    # 3. SSH runtime cap -> JobTimeoutError
    with (
        mock.patch.object(ssh_common.subprocess, "run", return_value=_completed()),
        pytest.raises(JobTimeoutError),
    ):
        ssh_common.raise_for_runtime_cap("box", 60, "runplz-c1")

    # 4. GCP spot VM preemption -> PreemptedError
    app_gcp = App(
        "gcp-spot",
        gcp_config=GcpConfig(project="p", zone="us-central1-a", spot=True),
    )

    @app_gcp.function(image=img)
    def spot_fn():
        return 1

    spot_fn.module_file = str(script)
    app_gcp.repo_root = repo
    with (
        mock.patch.object(gcp, "run_cli", side_effect=_owned_gcp()),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(gcp, "apply_on_finish"),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(
            ssh_common, "dispatch_to_target", side_effect=RuntimeError("ssh connection lost")
        ),
        mock.patch.object(
            gcp.subprocess,
            "run",
            return_value=_completed(stdout=json.dumps({"status": "TERMINATED"})),
        ),
        pytest.raises(PreemptedError, match="preempted"),
    ):
        gcp.run(app_gcp, spot_fn, [], {}, outputs_dir=str(tmp_path / "gcp_out"))

    # 5. AWS spot VM preemption -> PreemptedError
    app_aws = App(
        "aws-spot",
        aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-1", spot=True),
    )

    @app_aws.function(image=img)
    def aws_spot_fn():
        return 1

    aws_spot_fn.module_file = str(script)
    app_aws.repo_root = repo
    with (
        mock.patch.object(aws, "run_cli", return_value={"Instances": [{"InstanceId": "i-abc123"}]}),
        mock.patch.object(aws, "_wait_running"),
        mock.patch.object(aws, "_public_ip", return_value="1.2.3.4"),
        mock.patch.object(aws, "apply_on_finish"),
        mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
        mock.patch.object(
            ssh_common, "dispatch_to_target", side_effect=RuntimeError("ssh dropped")
        ),
        mock.patch.object(
            aws.subprocess,
            "run",
            return_value=_completed(
                stdout=json.dumps(
                    {
                        "Reservations": [
                            {
                                "Instances": [
                                    {
                                        "State": {"Name": "terminated"},
                                        "StateReason": {"Code": "Server.SpotInstanceTermination"},
                                    }
                                ]
                            }
                        ]
                    }
                )
            ),
        ),
        pytest.raises(PreemptedError, match="preempted"),
    ):
        aws.run(app_aws, aws_spot_fn, [], {}, outputs_dir=str(tmp_path / "aws_out"))


def test_retry_escalation_and_spot_probe_edge_cases(tmp_path):
    """Cover multiplier=1.0, max_memory plateau, retry_delay sleep, and non-preempted spot."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("edge-esc")

    @app.function(
        image=img,
        min_memory=8,
        timeout=300,
        retries=Retries(2, delay=0.05, memory_multiplier=1.0, timeout_multiplier=1.0),
    )
    def fixed_fn():
        return "ok"

    fixed_fn.module_file = str(script)

    # with_options min_gpus works; legacy num_gpus rejected in v5.0
    c1 = fixed_fn.with_options(gpu="T4", min_gpus=2)
    assert c1.min_gpus == 2
    with pytest.raises(TypeError, match="num_gpus"):
        fixed_fn.with_options(gpu="T4", num_gpus=2)

    # multiplier=1.0 keeps resources unchanged; retry_delay sleeps; exhausts retries and re-raises
    seen: list[tuple[float | None, int]] = []

    def always_oom_then_to(app_obj, fn, args, kwargs, **kw):
        seen.append((fn.min_memory, fn.timeout))
        if len(seen) == 1:
            raise OutOfMemoryError("oom")
        raise JobTimeoutError("timeout")

    app.bind("local", repo_root=repo)
    with (
        mock.patch.object(registry, "load", return_value=SimpleNamespace(run=always_oom_then_to)),
        mock.patch("runplz.app.time.sleep") as mock_sleep,
        pytest.raises(JobTimeoutError),
    ):
        fixed_fn.remote()
    assert seen == [(8, 300), (8, 300), (8, 300)]
    assert mock_sleep.call_count == 2

    # max_memory plateau: once at max_memory, further OOMs stay clamped without error
    clamped_fn = fixed_fn.with_options(
        min_memory=16,
        retries=Retries(1, delay=0.0, memory_multiplier=2.0, max_memory=16),
    )
    with (
        mock.patch.object(
            registry,
            "load",
            return_value=SimpleNamespace(run=mock.Mock(side_effect=OutOfMemoryError("oom"))),
        ),
        pytest.raises(OutOfMemoryError),
    ):
        clamped_fn.remote()

    # JobTimeoutError on Slurm (no max_runtime_seconds on SlurmConfig) scales timeout cleanly
    app_s = App("s-to", slurm_config=SlurmConfig())
    s_fn = fixed_fn.with_options(retries=Retries(1, delay=0.0, timeout_multiplier=1.5))
    s_fn.app = app_s
    app_s.functions[s_fn.name] = s_fn
    app_s.bind("slurm", repo_root=repo)
    to_seen: list[int] = []

    def fake_to(app_obj, fn, args, kwargs, **kw):
        to_seen.append(fn.timeout)
        if len(to_seen) == 1:
            raise JobTimeoutError("slurm timeout")
        return "ok"

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_to)):
        assert s_fn.remote() == "ok"
    assert to_seen == [300, 450]

    # GCP & AWS spot probes propagate original error on RUNNING / bad JSON / CLI fail.
    app_gcp = App("g2", gcp_config=GcpConfig(project="p", zone="us-central1-a", spot=True))
    g_fn = fixed_fn.with_options()
    g_fn.app = app_gcp
    app_gcp.repo_root = repo
    for fake_describe in (
        _completed(returncode=1),
        _completed(stdout="{bad"),
        _completed(stdout=json.dumps({"status": "RUNNING"})),
    ):
        with (
            mock.patch.object(gcp, "run_cli", side_effect=_owned_gcp()),
            mock.patch.object(gcp, "_config_ssh"),
            mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
            mock.patch.object(gcp, "apply_on_finish"),
            mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
            mock.patch.object(
                ssh_common, "dispatch_to_target", side_effect=RuntimeError("ordinary fail")
            ),
            mock.patch.object(gcp.subprocess, "run", return_value=fake_describe),
            pytest.raises(RuntimeError, match="ordinary fail"),
        ):
            gcp.run(app_gcp, g_fn, [], {}, outputs_dir=str(tmp_path / "g_out"))

    app_aws = App(
        "a2", aws_config=AwsConfig(region="us-east-1", key_name="k", ami="ami-1", spot=True)
    )
    a_fn = fixed_fn.with_options()
    a_fn.app = app_aws
    app_aws.repo_root = repo
    for fake_describe in (
        _completed(returncode=1),
        _completed(stdout="{bad"),
        _completed(stdout="[]"),
        _completed(
            stdout=json.dumps({"Reservations": [{"Instances": [{"State": {"Name": "running"}}]}]})
        ),
    ):
        with (
            mock.patch.object(
                aws, "run_cli", return_value={"Instances": [{"InstanceId": "i-123"}]}
            ),
            mock.patch.object(aws, "_wait_running"),
            mock.patch.object(aws, "_public_ip", return_value="1.2.3.4"),
            mock.patch.object(aws, "apply_on_finish"),
            mock.patch.object(ssh_common, "wait_until_ssh_reachable"),
            mock.patch.object(
                ssh_common, "dispatch_to_target", side_effect=RuntimeError("ordinary fail")
            ),
            mock.patch.object(aws.subprocess, "run", return_value=fake_describe),
            pytest.raises(RuntimeError, match="ordinary fail"),
        ):
            aws.run(app_aws, a_fn, [], {}, outputs_dir=str(tmp_path / "a_out"))


def test_classify_failure_distinguishes_gpu_oom_from_host_oom():
    """PyTorch CUDA OOM classifies as GpuOutOfMemoryError with parsed capacity (#523)."""
    pytorch_stderr = (
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
        "GPU 0 has a total capacity of 14.56 GiB of which 120.00 MiB is free."
    )
    gpu_oom = classify_failure(
        "Remote run exited with status 1",
        exit_code=1,
        backend="gcp",
        stderr=pytorch_stderr,
    )
    assert isinstance(gpu_oom, GpuOutOfMemoryError)
    assert isinstance(gpu_oom, OutOfMemoryError)
    assert isinstance(gpu_oom, RuntimeError)
    assert gpu_oom.gpu_capacity_gb == pytest.approx(14.56)
    assert gpu_oom.backend == "gcp"
    assert gpu_oom.exit_code == 1

    # Exit 137 / oom_killed=True remains host OutOfMemoryError, NOT GpuOutOfMemoryError,
    # even if earlier log lines mentioned a caught CUDA OOM warning.
    host_oom_137 = classify_failure("killed", exit_code=137, backend="gcp", stderr=pytorch_stderr)
    assert type(host_oom_137) is OutOfMemoryError
    assert not isinstance(host_oom_137, GpuOutOfMemoryError)

    host_oom_flag = classify_failure(
        "docker oom", oom_killed=True, backend="gcp", stderr=pytorch_stderr
    )
    assert type(host_oom_flag) is OutOfMemoryError
    assert not isinstance(host_oom_flag, GpuOutOfMemoryError)

    # Generic host allocation error stays host OutOfMemoryError.
    host_oom_text = classify_failure(
        "MemoryError: Cannot allocate memory", exit_code=1, backend="gcp"
    )
    assert type(host_oom_text) is OutOfMemoryError


def test_gpu_oom_retry_escalates_vram_tier_without_inflating_host_ram(tmp_path, capsys):
    """Issue #523: CUDA OOM on T4 -> L4 -> A100-40GB -> A100-80GB while keeping min_memory=24."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("gce-vram-esc", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    with pytest.raises(ValueError, match="gpu_memory_multiplier"):
        Retries(gpu_memory_multiplier=0.5)
    with pytest.raises(ValueError, match="max_gpu_memory"):
        Retries(max_gpu_memory=0)

    @app.function(
        image=img,
        gpu=["T4", "L4", "A100"],
        min_cpu=4,
        min_memory=24,
        retries=Retries(3, delay=0.0),
    )
    def train():
        return "trained"

    train.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    seen: list[tuple[float | None, float | None, tuple[str, str | None], str | None]] = []
    observed_capacities = [14.56, 22.30, 39.40]

    def fake_run(app_obj, fn, args, kwargs, **kw):
        cfg = app_obj.resolve_config("gcp", fn)
        shapes = gcp.resolve_shapes(cfg, fn)
        prev_fail = fn.env.get("RUNPLZ_PREV_FAILURE")
        seen.append((fn.min_memory, fn.min_gpu_memory, shapes[0], prev_fail))
        attempt_idx = len(seen) - 1
        if attempt_idx < len(observed_capacities):
            cap = observed_capacities[attempt_idx]
            raise GpuOutOfMemoryError(
                f"CUDA out of memory (GPU 0 has a total capacity of {cap} GiB)",
                exit_code=1,
                backend="gcp",
                gpu_capacity_gb=cap,
            )
        return shapes[0][0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        result = train.remote()

    assert result == "a2-ultragpu-1g"
    assert seen == [
        (24, None, ("n1-standard-8", "type=nvidia-tesla-t4,count=1"), None),
        (24, 24, ("g2-standard-8", None), "gpu_oom"),
        (24, 40, ("a2-highgpu-1g", None), "gpu_oom"),
        (24, 80, ("a2-ultragpu-1g", None), "gpu_oom"),
    ]
    assert train.min_memory == 24
    assert train.min_gpu_memory is None
    err = capsys.readouterr().err
    assert "min_gpu_memory None -> 24 GB" in err
    assert "min_gpu_memory 24 -> 40 GB" in err
    assert "min_gpu_memory 40 -> 80 GB" in err


def test_gpu_oom_observed_capacity_skips_stockout_tier_and_respects_caps(tmp_path, capsys):
    """When attempt 1 already fell back to L4 (22.3 GiB), retry skips straight to A100-40GB."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("gce-skip", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(image=img, gpu=["T4", "L4", "A100"], min_cpu=4, min_memory=24)
    def train():
        return "ok"

    train.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    # Stockout fell back to L4 on attempt 1 (22.30 GiB) -> jumps straight to 40 GB.
    assert next_gpu_vram_tier(train, backend="gcp", observed_capacity_gb=22.30) == 40
    # Higher multiplier (2.0x of 22.30 GiB = 44.6 GB) jumps to 80 GB.
    assert (
        next_gpu_vram_tier(train, backend="gcp", observed_capacity_gb=22.30, multiplier=2.0) == 80
    )
    # max_gpu_memory cap stops escalation above 40 GB.
    assert (
        next_gpu_vram_tier(
            train.with_options(min_gpu_memory=40),
            backend="gcp",
            observed_capacity_gb=39.4,
            max_gpu_memory=40,
        )
        is None
    )

    # Single pinned GPU (T4 only) has no higher tier -> logs cleanly, does not crash.
    t4_only = train.with_options(gpu="T4", retries=Retries(1, delay=0.0))
    seen_vram: list[float | None] = []

    def fail_once(app_obj, fn, args, kwargs, **kw):
        seen_vram.append(fn.min_gpu_memory)
        if len(seen_vram) == 1:
            raise GpuOutOfMemoryError("oom", gpu_capacity_gb=14.56)
        return "recovered"

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fail_once)):
        assert t4_only.remote() == "recovered"
    assert seen_vram == [None, None]
    assert "no higher eligible GPU VRAM tier" in capsys.readouterr().err

    # Pinned machine_type refuses VRAM escalation so validate_pinned_machine cannot crash.
    pinned_fn = train.with_options(
        retries=Retries(1, delay=0.0),
        backend_config={"gcp": {"machine_type": "g2-standard-8"}},
    )
    pinned_vram: list[float | None] = []

    def fail_pinned(app_obj, fn, args, kwargs, **kw):
        pinned_vram.append(fn.min_gpu_memory)
        if len(pinned_vram) == 1:
            raise GpuOutOfMemoryError("oom", gpu_capacity_gb=22.3)
        return "ok"

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fail_pinned)):
        assert pinned_fn.remote() == "ok"
    assert pinned_vram == [None, None]
    assert "pinned hardware (g2-standard-8)" in capsys.readouterr().err


def test_host_oom_retry_caps_min_memory_to_catalog_gpu_maximum(tmp_path):
    """Host-RAM OOM on GCP/AWS caps min_memory to the largest eligible GPU offering (#523)."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("gce-host-oom", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(
        image=img,
        gpu=["T4", "L4", "A100"],
        min_cpu=4,
        min_memory=24,
        retries=Retries(3, delay=0.0, memory_multiplier=2.0),
    )
    def prep():
        return "done"

    prep.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    # T4 max=120, L4 max=128, A100-40GB max=85 -> largest selectable is 128 GB (g2-standard-32).
    assert max_host_memory_gb(prep, backend="gcp") == 128
    assert max_host_memory_gb(prep.with_options(gpu="A100-40GB"), backend="gcp") == 85
    assert max_host_memory_gb(prep, backend="gcp", exclude_gpus=("L4", "A100")) == 120
    assert max_host_memory_gb(prep.with_options(gpu="T4"), backend="aws") == 256
    assert max_host_memory_gb(prep.with_options(gpu=None), backend="gcp") is None
    assert max_host_memory_gb(prep, backend="modal") is None
    assert max_host_memory_gb(prep.with_options(gpu="UNKNOWN_GPU"), backend="gcp") is None

    # Non-catalog and exclude_gpus / multiplier=1.0 branches of next_gpu_vram_tier.
    assert next_gpu_vram_tier(prep, backend="gcp", multiplier=1.0) is None
    assert next_gpu_vram_tier(prep, backend="gcp", exclude_gpus=("L4", "A100")) is None
    assert next_gpu_vram_tier(prep.with_options(gpu=None, min_gpu_memory=16), backend="gcp") == 24
    assert next_gpu_vram_tier(prep, backend="modal", observed_capacity_gb=14.56) == 24
    assert (
        next_gpu_vram_tier(
            prep.with_options(gpu=None, min_gpu_memory=16),
            backend="modal",
            observed_capacity_gb=14.56,
        )
        == 24
    )

    seen: list[tuple[float | None, str]] = []

    def fake_host_oom(app_obj, fn, args, kwargs, **kw):
        cfg = app_obj.resolve_config("gcp", fn)
        shapes = gcp.resolve_shapes(cfg, fn)
        seen.append((fn.min_memory, shapes[0][0]))
        if len(seen) < 4:
            raise OutOfMemoryError("killed by oom-killer", exit_code=137, backend="gcp")
        return shapes[0][0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_host_oom)):
        assert prep.remote() == "g2-standard-32"

    assert seen == [
        (24, "n1-standard-8"),
        (48.0, "n1-standard-16"),
        (96.0, "n1-standard-32"),
        (128.0, "g2-standard-32"),
    ]


def test_container_launch_error_is_retried_without_inflating_resources(tmp_path):
    """Issue #523: ContainerLaunchError retries cleanly; exit-255 CalledProcessError does not."""
    repo, script = _make_repo(tmp_path)
    img = Image.from_registry("python:3.11-slim")
    app = App("launch-retry", gcp_config=GcpConfig(project="p", zone="us-central1-a"))

    @app.function(
        image=img,
        gpu=["T4", "L4"],
        min_memory=24,
        retries=Retries(1, delay=0.0),
    )
    def run_gpu():
        return "ok"

    run_gpu.module_file = str(script)
    app.bind("gcp", repo_root=repo)

    attempts: list[tuple[float | None, float | None, str | None]] = []

    def fail_then_succeed(app_obj, fn, args, kwargs, **kw):
        attempts.append((fn.min_memory, fn.min_gpu_memory, fn.env.get("RUNPLZ_PREV_FAILURE")))
        if len(attempts) == 1:
            raise ContainerLaunchError(
                "open /run/nvidia-persistenced/socket: no such file or directory",
                exit_code=127,
                backend="gcp",
                backend_state="CONTAINER_LAUNCH_FAILED",
            )
        return "started"

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fail_then_succeed)):
        assert run_gpu.remote() == "started"

    assert attempts == [
        (24, None, None),
        (24, None, "container_launch_failed"),
    ]

    # Raw CalledProcessError (exit 255 unconfirmed transport drop) is NOT retried.
    unconfirmed_calls = {"n": 0}

    def fail_255(app_obj, fn, args, kwargs, **kw):
        unconfirmed_calls["n"] += 1
        raise subprocess.CalledProcessError(255, "ssh")

    with (
        mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fail_255)),
        pytest.raises(subprocess.CalledProcessError),
    ):
        run_gpu.remote()
    assert unconfirmed_calls["n"] == 1
