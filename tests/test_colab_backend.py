"""Tests for the Google Colab backend (`runplz.backends.colab` + `ColabConfig`)."""

import io
import json
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, ColabConfig, Image
from runplz.backends import colab, registry


def _make_app_and_fn(
    tmp_path: Path,
    *,
    colab_config: ColabConfig | None = None,
    image: Image | None = None,
    gpu: str | None = "T4",
    min_gpu_memory: float | None = None,
    min_memory: float | None = None,
    min_disk: float | None = None,
    min_gpus: int | None = None,
    env: dict | None = None,
    preconditions: dict | None = None,
):
    job_dir = tmp_path / "jobs"
    job_dir.mkdir(exist_ok=True)
    script = job_dir / "train.py"
    script.write_text("# dummy job\n")
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "pkg.py").write_text("VALUE = 42\n")

    app = App("demo-app", colab_config=colab_config)
    app.repo_root = tmp_path
    img = image or (
        Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime")
        .apt_install("git")
        .pip_install("numpy", index_url="https://pypi.org/simple")
        .pip_install_local_dir(".", editable=True)
        .run_commands("echo ready")
    )

    @app.function(
        image=img,
        gpu=gpu,
        min_gpu_memory=min_gpu_memory,
        min_memory=min_memory,
        min_disk=min_disk,
        min_gpus=min_gpus,
        env=env,
        preconditions=preconditions,
    )
    def train(steps: int = 10):  # pragma: no cover
        return steps

    fn = app.functions["train"]
    fn.module_file = str(script)
    return app, fn


def _write_tar(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


# ---------------------------------------------------------------------------
# ColabConfig validation


def test_colab_config_defaults_and_valid_values():
    cfg = ColabConfig()
    assert cfg.auth == "oauth2"
    assert cfg.tpu is None
    assert cfg.high_mem is False
    assert cfg.on_finish == "stop"
    assert cfg.dry_run is False

    custom = ColabConfig(
        auth="adc",
        tpu="v6e1",
        high_mem=True,
        on_finish="leave",
        max_runtime_seconds=600,
        session_config_path="/tmp/colab-sessions.json",
        client_oauth_config="/tmp/oauth.json",
        dry_run=True,
    )
    assert custom.auth == "adc"
    assert custom.tpu == "v6e1"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"auth": "magic"}, "ColabConfig.auth"),
        ({"tpu": "v4"}, "ColabConfig.tpu"),
        ({"tpu": 123}, "ColabConfig.tpu"),
        ({"high_mem": "yes"}, "ColabConfig.high_mem"),
        ({"on_finish": "delete"}, "ColabConfig.on_finish"),
        ({"max_runtime_seconds": 0}, "ColabConfig.max_runtime_seconds"),
        ({"max_runtime_seconds": "10"}, "ColabConfig.max_runtime_seconds"),
        ({"session_config_path": "  "}, "ColabConfig.session_config_path"),
        ({"client_oauth_config": ""}, "ColabConfig.client_oauth_config"),
        ({"exclude": ["data"]}, "ColabConfig.exclude"),
        ({"exclude": ("",)}, "ColabConfig.exclude"),
        ({"dry_run": 1}, "ColabConfig.dry_run"),
    ],
)
def test_colab_config_rejects_invalid_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ColabConfig(**kwargs)


# ---------------------------------------------------------------------------
# GPU / TPU mapping & guardrails


@pytest.mark.parametrize(
    ("gpu", "min_gpu_memory", "expected"),
    [
        (None, None, None),
        ("T4", None, "T4"),
        ("l4", None, "L4"),
        ("G4", None, "G4"),
        ("g4-96gb", None, "G4"),
        ("rtx-pro-6000", None, "G4"),
        ("A100-40GB", None, "A100"),
        ("A100-80GB", None, "A100"),
        ("H100!", None, "H100"),
        ("H100-80GB", None, "H100"),
        (None, 12, "T4"),
        (None, 24, "L4"),
        (None, 40, "A100"),
        (None, 80, "H100"),
        (None, 96, "G4"),
    ],
)
def test_gpu_flag_for_maps_colab_accelerators(gpu, min_gpu_memory, expected):
    assert colab.gpu_flag_for(gpu, min_gpu_memory) == expected


def test_gpu_flag_for_rejects_multi_gpu_unknown_and_excess_vram():
    with pytest.raises(ValueError, match="at most 1 GPU"):
        colab.gpu_flag_for("H100", None, min_gpus=2)
    with pytest.raises(ValueError, match="not supported on Google Colab"):
        colab.gpu_flag_for("H200", None)
    with pytest.raises(ValueError, match="exceeds the largest Google Colab GPU"):
        colab.gpu_flag_for(None, 141)


def test_colab_rejects_dockerfile_min_disk_and_gpu_plus_tpu(tmp_path):
    df = tmp_path / "Dockerfile"
    df.write_text("FROM ubuntu:22.04\n")
    app, fn = _make_app_and_fn(tmp_path, image=Image.from_dockerfile("Dockerfile"))
    with pytest.raises(ValueError, match="from_dockerfile"):
        colab.run(app, fn, [], {})

    app, fn = _make_app_and_fn(tmp_path, min_disk=100)
    with pytest.raises(ValueError, match="min_disk"):
        colab.run(app, fn, [], {})

    app, fn = _make_app_and_fn(tmp_path, gpu="T4", colab_config=ColabConfig(tpu="v5e1"))
    with pytest.raises(ValueError, match="cannot request both"):
        colab.run(app, fn, [], {})


def test_colab_guard_blocks_real_colab_cli():
    with pytest.raises(RuntimeError, match="tried to run `colab`"):
        colab.subprocess.run(["colab", "sessions"], capture_output=True, text=True)


def test_colab_missing_binary_raises_clear_error(tmp_path):
    app, fn = _make_app_and_fn(tmp_path)
    with mock.patch("runplz.backends.colab.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="google-colab-cli"):
            colab.run(app, fn, [], {})


# ---------------------------------------------------------------------------
# End-to-end mocked dispatch, output collection, salvage & teardown


def test_colab_dry_run_prints_commands_without_spawning(tmp_path, capsys):
    cfg = ColabConfig(
        auth="adc",
        tpu="v6e1",
        high_mem=True,  # ignored for TPU
        session_config_path="/tmp/s.json",
        client_oauth_config="/tmp/c.json",
        dry_run=True,
    )
    app, fn = _make_app_and_fn(tmp_path, gpu=None, colab_config=cfg)
    with mock.patch("runplz.backends.colab.subprocess.run") as run_mock:
        colab.run(app, fn, [10], {"x": 1}, outputs_dir="out")
    run_mock.assert_not_called()
    out = capsys.readouterr().out
    assert "--auth=adc" in out
    assert "--config /tmp/s.json" in out
    assert "--client-oauth-config /tmp/c.json" in out
    assert "--tpu V6E1" in out
    assert "--high-mem" not in out
    assert " stop -s runplz-demo-app-train-" in out


def test_colab_run_happy_path_with_high_mem_and_excludes(tmp_path):
    cfg = ColabConfig(auth="oauth2", on_finish="stop", max_runtime_seconds=900)
    app, fn = _make_app_and_fn(
        tmp_path,
        gpu="A100",
        min_memory=32,
        colab_config=cfg,
        env={"CUSTOM_FLAG": "1"},
        preconditions={"gpu_count": 1},
    )
    calls: list[list[str]] = []
    uploaded_members: list[str] = []
    runner_text = ""

    def fake_run(cmd, check=False, **kwargs):
        nonlocal runner_text
        calls.append(list(cmd))
        sub = next(tok for tok in cmd[1:] if not tok.startswith("-"))
        if sub == "upload":
            tar_src = Path(cmd[-2])
            with tarfile.open(tar_src, "r:gz") as tar:
                uploaded_members.extend(tar.getnames())
        elif sub == "exec":
            runner_path = Path(cmd[cmd.index("-f") + 1])
            runner_text = runner_path.read_text()
        elif sub == "download":
            remote_path, local_dest = cmd[-2], Path(cmd[-1])
            if remote_path.endswith("out.tar.gz"):
                _write_tar(local_dest, {"metrics.json": b'{"ok": true}'})
            elif remote_path.endswith("result.json"):
                local_dest.write_text(json.dumps({"exit_code": 0, "error": ""}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_exec(cmd, *, cmd_timeout, hang_grace_s=5.0):
        nonlocal runner_text
        calls.append(list(cmd))
        runner_path = Path(cmd[cmd.index("-f") + 1])
        runner_text = runner_path.read_text()
        return 0, True

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
    ):
        app.bind("colab", outputs_dir="out")
        fn.remote(25)

    assert (tmp_path / "out" / "metrics.json").read_text() == '{"ok": true}'
    assert ".env" not in uploaded_members
    assert "pkg.py" in uploaded_members
    assert "jobs/train.py" in uploaded_members
    assert any("--gpu" in c and "A100" in c and "--high-mem" in c for c in calls)
    assert any("exec" in c and "--timeout" in c and "0" in c for c in calls)
    assert any("stop" in c for c in calls)
    assert '"-m", "runplz._bootstrap"' in runner_text
    assert "CUSTOM_FLAG" in runner_text


@pytest.mark.parametrize("gpu_name", ["L4", "G4", "H100"])
def test_colab_run_single_shape_gpus_skip_high_mem_and_leave_skips_stop(tmp_path, capsys, gpu_name):
    app, fn = _make_app_and_fn(
        tmp_path,
        gpu=gpu_name,
        min_memory=40,
        colab_config=ColabConfig(high_mem=True, on_finish="leave"),
    )
    calls: list[list[str]] = []

    def fake_run(cmd, check=False, **kwargs):
        calls.append(list(cmd))
        if "download" in cmd and cmd[-2].endswith("result.json"):
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 0, "error": ""}))
        elif "download" in cmd and cmd[-2].endswith("out.tar.gz"):
            _write_tar(Path(cmd[-1]), {"done.txt": b"ok"})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
    ):
        colab.run(app, fn, [], {})

    new_cmd = calls[0]
    assert "--gpu" in new_cmd and gpu_name in new_cmd
    assert "--high-mem" not in new_cmd
    assert not any("stop" in c for c in calls)
    assert "leaving Colab session" in capsys.readouterr().out


def test_colab_run_salvages_outputs_and_stops_on_nonzero_exit(tmp_path):
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")
    stopped = []

    def fake_run(cmd, check=False, **kwargs):
        if "download" in cmd and cmd[-2].endswith("out.tar.gz"):
            _write_tar(Path(cmd[-1]), {"partial.log": b"step 100"})
        elif "download" in cmd and cmd[-2].endswith("result.json"):
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 2, "error": "OOM"}))
        elif "stop" in cmd:
            stopped.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
    ):
        with pytest.raises(RuntimeError, match="OOM"):
            colab.run(app, fn, [], {})

    assert (tmp_path / "out" / "partial.log").read_text() == "step 100"
    assert len(stopped) == 1


def test_colab_run_missing_receipt_and_stop_error_during_unwind(tmp_path, capsys):
    app, fn = _make_app_and_fn(tmp_path, gpu=None)
    slept: list[float] = []

    def fake_run(cmd, check=False, **kwargs):
        if "download" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404")
        if "stop" in cmd:
            raise OSError("network down")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep", side_effect=slept.append),
    ):
        with pytest.raises(RuntimeError, match="without a result receipt"):
            colab.run(app, fn, [], {})

    assert slept == [5.0, 10.0, 15.0, 20.0, 25.0] * 2
    assert "warning: failed to stop Colab session" in capsys.readouterr().err


def test_colab_stop_error_propagates_when_run_succeeded(tmp_path):
    app, fn = _make_app_and_fn(tmp_path, gpu=None)

    def fake_run(cmd, check=False, **kwargs):
        if "download" in cmd and cmd[-2].endswith("result.json"):
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 0, "error": ""}))
        elif "download" in cmd and cmd[-2].endswith("out.tar.gz"):
            _write_tar(Path(cmd[-1]), {"a.txt": b"1"})
        elif "stop" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab.run(app, fn, [], {})


def test_colab_pack_repo_honors_gitignore_and_always_includes_script(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored.bin\n")
    (tmp_path / "ignored.bin").write_bytes(b"secret")
    (tmp_path / "kept.py").write_text("x = 1\n")
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    (exp_dir / "huge.dat").write_bytes(b"0" * 100)
    nested = tmp_path / "data" / "shared-2026"
    nested.mkdir(parents=True)
    (nested / "big.csv").write_text("a,b\n")
    script = exp_dir / "job.py"
    script.write_text("# job\n")

    tar_path = tmp_path / "repo.tar.gz"
    colab._pack_repo(
        tmp_path,
        tar_path,
        extra_excludes=("experiments", "data/shared-*"),
        always_include=Path("experiments/job.py"),
    )
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
    assert "kept.py" in names
    assert "experiments/job.py" in names
    assert "experiments/huge.dat" not in names
    assert "data/shared-2026/big.csv" not in names
    assert "ignored.bin" not in names


def test_colab_run_retries_transient_cli_failure():
    attempts = []

    def fake_run(cmd, check=False, timeout=None, **kwargs):
        assert kwargs.get("stdin") is subprocess.DEVNULL
        attempts.append(cmd)
        rc = 1 if len(attempts) < 2 else 0
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab.time.sleep") as sleep_mock,
    ):
        res = colab._run_colab(["colab", "upload"], dry_run=False, retries=3)
    assert res.returncode == 0
    assert len(attempts) == 2
    sleep_mock.assert_called_once()

    with (
        mock.patch(
            "runplz.backends.colab.subprocess.run",
            return_value=subprocess.CompletedProcess(["colab"], 1),
        ),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab._run_colab(["colab", "upload"], dry_run=False, retries=2)


def test_colab_extract_tar_rejects_traversal_and_symlinks(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()

    bad_path = tmp_path / "traversal.tar.gz"
    _write_tar(bad_path, {"../escape.txt": b"nope"})
    with pytest.raises(RuntimeError, match="unsafe tar member"):
        colab._extract_tar(bad_path, dest)

    sym_path = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_path, "w:gz") as tar:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(RuntimeError, match="tar link member"):
        colab._extract_tar(sym_path, dest)


# ---------------------------------------------------------------------------
# list_jobs & registry integration


def test_colab_list_jobs_parses_sessions_and_filters_prefix():
    stdout = "\n".join(
        [
            "[runplz-demo-app-train-a1b2c3] m-s-123 | Hardware: H100 "
            "| Shape: HIGH_RAM | Variant: GPU | Status: BUSY",
            "[runplz-simple] m-s-456 | Hardware: T4 | Shape: STANDARD | Variant: GPU",
            "[personal-nb] m-s-789 | Hardware: A100 | Shape: HIGH_RAM | Variant: GPU",
            "[?] m-s-orphan | Hardware: CPU | Shape: STANDARD | Variant: DEFAULT",
            "ignored header line",
        ]
    )
    fake = subprocess.CompletedProcess(["colab"], 0, stdout=stdout, stderr="")
    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", return_value=fake) as run_mock,
    ):
        jobs = registry.list_jobs("colab", auth="adc", config="/tmp/s.json")

    cmd = run_mock.call_args.args[0]
    assert cmd == ["colab", "--auth=adc", "--config", "/tmp/s.json", "sessions"]
    assert len(jobs) == 2
    assert jobs[0].backend == "colab"
    assert jobs[0].app == "demo-app"
    assert jobs[0].function == "train"
    assert jobs[0].status == "H100/HIGH_RAM (BUSY)"
    assert jobs[1].app == ""
    assert jobs[1].function == ""
    assert jobs[1].status == "T4/STANDARD"


def test_colab_list_jobs_errors_and_not_in_default_ps_fanout():
    assert "colab" in registry.names()
    assert "colab" in registry.listable_names()
    assert "colab" not in registry.ps_names()

    with mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"):
        with pytest.raises(ValueError, match="colab auth"):
            colab.list_jobs(auth="bad")

    fake = subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="401 unauthorized")
    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", return_value=fake),
    ):
        with pytest.raises(RuntimeError, match="colab sessions"):
            colab.list_jobs()


def test_colab_exec_reaps_wedged_disconnect_and_respects_started_sentinel():
    import sys

    # 1. Real child script that prints the google-colab-cli disconnect line and
    #    refuses to exit (simulating the leaked WebSocket thread). Must be reaped!
    wedged_cmd = [
        sys.executable,
        "-u",
        "-c",
        "import time; print('RuntimeError: Connection was lost.', flush=True); time.sleep(30)",
    ]
    rc, started = colab._exec_colab_once(wedged_cmd, cmd_timeout=10.0, hang_grace_s=0.15)
    assert rc == 1
    assert started is False

    # 2. Normal exit that emits the runner-started sentinel (avoid literal
    #    billed-CLI token in argv so conftest's offline guard allows the child).
    ok_cmd = [
        sys.executable,
        "-u",
        "-c",
        "print('[runplz] ' + 'co' + 'lab runner started', flush=True)",
    ]
    rc, started = colab._exec_colab_once(ok_cmd, cmd_timeout=10.0, hang_grace_s=0.15)
    assert rc == 0
    assert started is True

    # 3. Hard wall-clock timeout reaps a silent hung process.
    hung_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    rc, started = colab._exec_colab_once(hung_cmd, cmd_timeout=0.2, hang_grace_s=5.0)
    assert rc == 124
    assert started is False

    # 4. _run_colab_exec retries if disconnect happened BEFORE runner started,
    #    and refuses to double-run if runner ALREADY started.
    seq = iter([(1, False), (0, True)])
    with (
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=lambda *a, **k: next(seq)),
        mock.patch("runplz.backends.colab.time.sleep") as sleep_mock,
    ):
        res = colab._run_colab_exec(["colab", "exec"], dry_run=False, cmd_timeout=60.0, retries=3)
    assert res.returncode == 0
    sleep_mock.assert_called_once()

    calls = []

    def fail_after_start(*a, **k):
        calls.append(1)
        return 1, True

    with (
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fail_after_start),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab._run_colab_exec(["colab", "exec"], dry_run=False, cmd_timeout=60.0, retries=3)
    assert len(calls) == 1


def test_cli_entrypoint_supports_stringized_annotations():
    from runplz.cli import _parse_entrypoint_args

    ns: dict = {}
    exec(
        "from __future__ import annotations\ndef main(steps: int = 10, flag: bool = False): ...\n",
        ns,
    )
    parsed = _parse_entrypoint_args(ns["main"], ["--steps", "32", "--flag"], pytest.fail)
    assert parsed == {"steps": 32, "flag": True}


def test_colab_config_rejects_bad_fallback_to_standard_mem():
    with pytest.raises(ValueError, match="fallback_to_standard_mem"):
        ColabConfig(fallback_to_standard_mem="yes")


def test_colab_high_mem_fallback_to_standard_mem(tmp_path: Path):
    app, fn = _make_app_and_fn(
        tmp_path,
        colab_config=ColabConfig(high_mem=True, fallback_to_standard_mem=True),
        gpu="A100",
    )
    seen_new_cmds: list[list[str]] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        if "new" in cmd:
            seen_new_cmds.append(list(cmd))
            if "--high-mem" in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": None}))
            else:
                with tarfile.open(dest, "w:gz") as tar:
                    info = tarfile.TarInfo("ok.txt")
                    data = b"ok"
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert any("--high-mem" in c for c in seen_new_cmds)
    assert any("--high-mem" not in c for c in seen_new_cmds)
    assert (tmp_path / "out" / "ok.txt").read_text() == "ok"


def test_colab_high_mem_no_fallback_raises(tmp_path: Path):
    app, fn = _make_app_and_fn(
        tmp_path,
        colab_config=ColabConfig(high_mem=True, fallback_to_standard_mem=False),
        gpu="A100",
    )
    seen_new_cmds: list[list[str]] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        seen_new_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab.run(app, fn, [], {}, outputs_dir="out")

    assert all("--high-mem" in c for c in seen_new_cmds)


def test_colab_upload_survives_tls_warmup_retries(tmp_path: Path):
    """Fresh Colab reverse proxies can reject initial TLS handshakes for 15-25s."""
    app, fn = _make_app_and_fn(tmp_path, gpu="A100")
    upload_attempts = 0
    slept: list[float] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        nonlocal upload_attempts
        if "upload" in cmd:
            upload_attempts += 1
            if upload_attempts < 5:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="SSL: WRONG_VERSION_NUMBER"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": None}))
            else:
                with tarfile.open(dest, "w:gz") as tar:
                    info = tarfile.TarInfo("ok.txt")
                    data = b"ok"
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep", side_effect=slept.append),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert upload_attempts == 5
    assert slept == [5.0, 10.0, 15.0, 20.0]
    assert (tmp_path / "out" / "ok.txt").read_text() == "ok"


def test_colab_exec_reconnects_via_attach_after_mid_run_disconnect():
    seen_cmds: list[list[str]] = []
    outcomes = iter([(1, True), (1, False), (0, False)])

    def fake_once(cmd, *, cmd_timeout, hang_grace_s=5.0):
        seen_cmds.append(list(cmd))
        return next(outcomes)

    with (
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_once),
        mock.patch("runplz.backends.colab.time.sleep") as sleep_mock,
    ):
        res = colab._run_colab_exec(
            ["colab", "exec", "-f", "runner.py"],
            dry_run=False,
            cmd_timeout=3600.0,
            retries=3,
            attach_cmd=["colab", "exec", "-f", "attach.py"],
        )

    assert res.returncode == 0
    assert seen_cmds == [
        ["colab", "exec", "-f", "runner.py"],
        ["colab", "exec", "-f", "attach.py"],
        ["colab", "exec", "-f", "attach.py"],
    ]
    assert sleep_mock.call_count == 2


def test_colab_exec_attach_bails_after_three_quick_failures_and_templates_compile():
    seen = []

    def always_fail(cmd, *, cmd_timeout, hang_grace_s=5.0):
        seen.append(cmd[-1])
        return (1, True) if cmd[-1] == "runner.py" else (1, False)

    with (
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=always_fail),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab._run_colab_exec(
                ["colab", "exec", "-f", "runner.py"],
                dry_run=False,
                cmd_timeout=3600.0,
                retries=3,
                attach_cmd=["colab", "exec", "-f", "attach.py"],
            )
    assert seen == ["runner.py", "attach.py", "attach.py", "attach.py"]

    # Verify generated worker, launcher, and attach scripts are all valid Python
    worker_src = colab._WORKER_TEMPLATE.format(
        workspace="/w",
        out_dir="/o",
        repo_tar="/r.tgz",
        out_tar="/o.tgz",
        result_json="/res.json",
        done_flag="/done",
        image_ops=[],
        container_env={},
        preconditions={},
        timeout=60,
    )
    runner_src = colab._RUNNER_TEMPLATE.format(
        worker_py="/worker.py",
        job_log="/job.log",
        tail_offset="/tail.off",
        worker_pid="/worker.pid",
        done_flag="/done",
        worker_src=worker_src,
    )
    attach_src = colab._ATTACH_TEMPLATE.format(
        job_log="/job.log",
        tail_offset="/tail.off",
        worker_pid="/worker.pid",
        done_flag="/done",
    )
    compile(worker_src, "worker.py", "exec")
    compile(runner_src, "runner.py", "exec")
    compile(attach_src, "attach.py", "exec")


def test_colab_reprovisions_session_when_initial_upload_fails(tmp_path: Path):
    """If a newly allocated Colab proxy rejects all upload attempts, stop and re-provision once."""
    app, fn = _make_app_and_fn(
        tmp_path,
        colab_config=ColabConfig(high_mem=True, fallback_to_standard_mem=True),
        gpu="A100",
    )
    new_sessions: list[tuple[str, bool]] = []
    stopped_sessions: list[str] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        if "new" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            new_sessions.append((sess, "--high-mem" in cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "upload" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            if sess == new_sessions[0][0]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="SSL error")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "stop" in cmd:
            stopped_sessions.append(cmd[cmd.index("-s") + 1])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": None}))
            else:
                with tarfile.open(dest, "w:gz") as tar:
                    info = tarfile.TarInfo("ok.txt")
                    data = b"reprovisioned"
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert len(new_sessions) == 2
    assert new_sessions[0][1] is True
    assert new_sessions[1][1] is False
    assert new_sessions[0][0] != new_sessions[1][0]
    assert stopped_sessions == [new_sessions[0][0], new_sessions[1][0]]
    assert (tmp_path / "out" / "ok.txt").read_text() == "reprovisioned"


def test_colab_worker_enforces_timeout_while_streaming_output(tmp_path: Path):
    """Issue #188: worker _stream must enforce timeout while child holds stdout open."""
    import os
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    job_src = (
        "import os, time\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('timeout-demo')\n"
        "@app.function(image=Image.from_registry('python'))\n"
        "def slow():\n"
        "    Path(os.environ['RUNPLZ_OUT'], 'partial.txt').write_text('started\\n')\n"
        "    print('tick', flush=True)\n"
        "    Path(os.environ['RUNPLZ_OUT'], 'ready').touch()\n"
        "    time.sleep(30)\n"
        "    print('finished', flush=True)\n"
    )
    repo_tar = tmp_path / "repo.tar.gz"
    _write_tar(repo_tar, {"job.py": job_src.encode("utf-8")})

    workspace = tmp_path / "workspace"
    out_dir = tmp_path / "out"
    out_tar = tmp_path / "out.tar.gz"
    result_json = tmp_path / "result.json"
    done_flag = tmp_path / "done"

    worker_src = colab._WORKER_TEMPLATE.format(
        workspace=str(workspace),
        out_dir=str(out_dir),
        repo_tar=str(repo_tar),
        out_tar=str(out_tar),
        result_json=str(result_json),
        done_flag=str(done_flag),
        image_ops=[],
        container_env={
            "RUNPLZ_OUT": str(out_dir),
            "RUNPLZ_SCRIPT": str(workspace / "job.py"),
            "RUNPLZ_FUNCTION": "slow",
            "RUNPLZ_ARGS": "[]",
            "RUNPLZ_KWARGS": "{}",
        },
        preconditions={},
        timeout=1,
    )
    worker_py = tmp_path / "worker.py"
    # Start the one-second streaming deadline only after the child has flushed
    # its first line (#500). The outer timeout still bounds the entire worker,
    # including startup, and is shorter than the job's natural runtime.
    wait_for_output = """
import subprocess
import time
from pathlib import Path

class ReadyChild(subprocess.Popen):
    def __init__(self, cmd, **kwargs):
        super().__init__(cmd, **kwargs)
        if cmd[1:] == ["-m", "runplz._bootstrap"]:
            ready = Path(kwargs["env"]["RUNPLZ_OUT"], "ready")
            deadline = time.monotonic() + 10
            while not ready.exists() and self.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)

subprocess.Popen = ReadyChild
"""
    worker_py.write_text(wait_for_output + worker_src)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)

    proc = subprocess.run(
        [sys.executable, "-u", str(worker_py)],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert proc.returncode == 0, proc.stderr
    assert "tick" in proc.stdout
    assert "finished" not in proc.stdout
    assert (out_dir / "ready").exists()
    assert done_flag.is_file()
    receipt = json.loads(result_json.read_text())
    assert receipt["exit_code"] == 124
    assert "timed out" in receipt["error"]
    assert out_tar.is_file()
    with tarfile.open(out_tar, "r:gz") as tar:
        member = tar.extractfile("./partial.txt") or tar.extractfile("partial.txt")
        assert member is not None
        assert member.read() == b"started\n"


@pytest.mark.parametrize("download_rc", [1, 0])
def test_colab_run_fails_when_output_archive_not_collected(tmp_path: Path, capsys, download_rc):
    """Issue #189: a failed or missing output archive download must fail the run."""
    app, fn = _make_app_and_fn(tmp_path, gpu=None)
    stopped: list[str] = []

    def fake_run(cmd, check=False, **kwargs):
        if "download" in cmd and cmd[-2].endswith("out.tar.gz"):
            # Even if rc == 0, do not write the local archive file to verify existence check.
            return subprocess.CompletedProcess(cmd, download_rc, stdout="", stderr="download err")
        if "download" in cmd and cmd[-2].endswith("result.json"):
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 0, "error": ""}))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "stop" in cmd:
            stopped.append(cmd[cmd.index("-s") + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/local/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(RuntimeError, match="failed to collect output archive"):
            colab.run(app, fn, [], {})

    assert "Colab run complete" not in capsys.readouterr().out
    assert len(stopped) == 1


def test_colab_reprovision_refuses_replacement_when_first_stop_fails(tmp_path: Path, capsys):
    """Issue #190: do not allocate a replacement session if stopping the first fails."""
    app, fn = _make_app_and_fn(
        tmp_path,
        colab_config=ColabConfig(high_mem=True, fallback_to_standard_mem=True),
        gpu="A100",
    )
    active_sessions: set[str] = set()
    created_sessions: list[str] = []
    stop_attempts: list[str] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        if "new" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            created_sessions.append(sess)
            active_sessions.add(sess)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "upload" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="SSL error")
        if "stop" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            stop_attempts.append(sess)
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="stop failed")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(RuntimeError, match="refusing to allocate a replacement") as exc_info:
            colab.run(app, fn, [], {}, outputs_dir="out")

    assert len(created_sessions) == 1
    first_session = created_sessions[0]
    assert first_session in str(exc_info.value)
    assert f"stop -s {first_session}" in str(exc_info.value)
    assert first_session in active_sessions
    assert len(stop_attempts) >= 3


def test_colab_reprovision_recovers_after_transient_stop_failure(tmp_path: Path):
    """Issue #190: a transient stop failure during reprovision succeeds on retry."""
    app, fn = _make_app_and_fn(tmp_path, gpu="A100")
    active_sessions: set[str] = set()
    created: list[str] = []
    first_stop_calls = 0

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        nonlocal first_stop_calls
        if "new" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            created.append(sess)
            active_sessions.add(sess)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "upload" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            rc = 1 if sess == created[0] else 0
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")
        if "stop" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            if sess == created[0]:
                first_stop_calls += 1
                if first_stop_calls == 1:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="transient")
            active_sessions.discard(sess)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": ""}))
            else:
                _write_tar(dest, {"ok.txt": b"recovered"})
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert len(created) == 2
    assert first_stop_calls == 2
    assert active_sessions == set()
    assert (tmp_path / "out" / "ok.txt").read_text() == "recovered"


def test_colab_exec_reconnect_failure_recovers_artifacts_before_stop(tmp_path: Path, capsys):
    """Issue #191: attempt bounded download before stop when exec reconnects exhaust."""
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")
    events: list[str] = []

    def fake_exec(cmd, *, cmd_timeout, hang_grace_s=5.0):
        script_name = Path(cmd[cmd.index("-f") + 1]).name
        events.append(f"exec:{script_name}")
        return (1, True) if script_name == "runner.py" else (1, False)

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        sub = next(tok for tok in cmd[1:] if not tok.startswith("-"))
        if sub == "download":
            remote = cmd[-2]
            dest = Path(cmd[-1])
            events.append(f"download:{Path(remote).name}")
            if remote.endswith("out.tar.gz"):
                _write_tar(dest, {"artifact.txt": b"saved-while-disconnected"})
            elif remote.endswith("result.json"):
                dest.write_text(json.dumps({"exit_code": 0, "error": ""}))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        events.append(sub)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert events == [
        "new",
        "upload",
        "exec:runner.py",
        "exec:attach.py",
        "exec:attach.py",
        "exec:attach.py",
        "download:runplz-out.tar.gz",
        "download:runplz-result.json",
        "stop",
    ]
    assert (tmp_path / "out" / "artifact.txt").read_text() == "saved-while-disconnected"
    assert "outputs were recovered" in capsys.readouterr().err


def test_colab_exec_reconnect_failure_retains_transport_error_when_outcome_unknown(
    tmp_path: Path,
):
    """Issue #191: salvage archive before stop and retain transport error without a receipt."""
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")
    events: list[str] = []

    def fake_exec(cmd, *, cmd_timeout, hang_grace_s=5.0):
        script_name = Path(cmd[cmd.index("-f") + 1]).name
        events.append(f"exec:{script_name}")
        return (1, True) if script_name == "runner.py" else (1, False)

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        sub = next(tok for tok in cmd[1:] if not tok.startswith("-"))
        if sub == "download":
            remote = cmd[-2]
            dest = Path(cmd[-1])
            events.append(f"download:{Path(remote).name}")
            if remote.endswith("out.tar.gz"):
                _write_tar(dest, {"checkpoint.pt": b"partial"})
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404")
        events.append(sub)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            colab.run(app, fn, [], {}, outputs_dir="out")

    assert events.index("download:runplz-out.tar.gz") < events.index("stop")
    assert events.index("download:runplz-result.json") < events.index("stop")
    assert (tmp_path / "out" / "checkpoint.pt").read_bytes() == b"partial"


@pytest.mark.parametrize(
    ("tar_mode", "receipt_payload", "match"),
    [
        ("corrupt", None, None),
        ("missing", {"exit_code": 0, "error": ""}, "failed to collect output archive"),
        ("valid", {"exit_code": 2, "error": "OOM"}, "OOM"),
    ],
)
def test_colab_exec_reconnect_failure_handles_partial_and_failed_recovery(
    tmp_path: Path, capsys, tar_mode, receipt_payload, match
):
    """Issue #191: cover corrupt tar, missing tar with ok receipt, and nonzero receipt."""
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")

    def fake_exec(cmd, *, cmd_timeout, hang_grace_s=5.0):
        script_name = Path(cmd[cmd.index("-f") + 1]).name
        return (1, True) if script_name == "runner.py" else (1, False)

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        sub = next(tok for tok in cmd[1:] if not tok.startswith("-"))
        if sub == "download":
            remote = cmd[-2]
            dest = Path(cmd[-1])
            if remote.endswith("out.tar.gz"):
                if tar_mode == "valid":
                    _write_tar(dest, {"partial.txt": b"x"})
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if tar_mode == "corrupt":
                    dest.write_bytes(b"not-a-tar")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404")
            if receipt_payload is None:
                dest.write_text("{bad-json")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            dest.write_text(json.dumps(receipt_payload))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        if match is None:
            with pytest.raises(subprocess.CalledProcessError):
                colab.run(app, fn, [], {}, outputs_dir="out")
            assert "warning: failed to extract salvaged outputs" in capsys.readouterr().err
        else:
            with pytest.raises(RuntimeError, match=match):
                colab.run(app, fn, [], {}, outputs_dir="out")


def _load_worker_namespace(
    tmp_path: Path,
    *,
    container_env: dict[str, str] | None = None,
    timeout: int = 60,
) -> dict[str, object]:
    """Compile and exec `_WORKER_TEMPLATE` without running `_main()`."""
    worker_src = colab._WORKER_TEMPLATE.format(
        workspace=str(tmp_path / "workspace"),
        out_dir=str(tmp_path / "remote_out"),
        repo_tar=str(tmp_path / "repo.tar.gz"),
        out_tar=str(tmp_path / "out.tar.gz"),
        result_json=str(tmp_path / "result.json"),
        done_flag=str(tmp_path / "done"),
        image_ops=[],
        container_env=container_env or {},
        preconditions={},
        timeout=timeout,
    )
    prefix, sep, _ = worker_src.rpartition("\n_main()\n")
    assert sep
    ns: dict[str, object] = {}
    exec(compile(prefix, "worker.py", "exec"), ns)
    return ns


def test_colab_worker_packs_symlinks_and_skips_broken_or_cyclic_links(tmp_path: Path, capsys):
    """Symlinked outputs are dereferenced so `_extract_tar` succeeds; broken/cyclic links skip."""
    ns = _load_worker_namespace(tmp_path)
    pack_out_dir = ns["_pack_out_dir"]
    assert callable(pack_out_dir)

    external_dir = tmp_path / "external"
    external_dir.mkdir()
    real_file = external_dir / "result.tsv"
    real_file.write_text("col\n42\n")
    real_subdir = external_dir / "nested"
    real_subdir.mkdir()
    (real_subdir / "item.txt").write_text("hello")

    out_dir = tmp_path / "remote_out"
    out_dir.mkdir()
    (out_dir / "direct.txt").write_text("direct")
    (out_dir / "linked_file.tsv").symlink_to(real_file)
    (out_dir / "linked_dir").symlink_to(real_subdir)
    (out_dir / "broken_link").symlink_to(tmp_path / "does_not_exist")
    (out_dir / "loop_dir").symlink_to(out_dir)

    out_tar = tmp_path / "out.tar.gz"
    pack_out_dir(str(out_dir), str(out_tar))

    stderr = capsys.readouterr().err
    assert "skipping dangling symlink in outputs: ./broken_link" in stderr
    assert "skipping cyclic directory symlink in outputs: ./loop_dir" in stderr

    extracted = tmp_path / "extracted"
    extracted.mkdir()
    colab._extract_tar(out_tar, extracted)

    assert (extracted / "direct.txt").read_text() == "direct"
    assert (extracted / "linked_file.tsv").read_text() == "col\n42\n"
    assert not (extracted / "linked_file.tsv").is_symlink()
    assert (extracted / "linked_dir" / "item.txt").read_text() == "hello"
    assert not (extracted / "broken_link").exists()
    assert not (extracted / "loop_dir").exists()


def test_colab_extract_tar_streams_without_read_bytes(tmp_path: Path):
    """`_extract_tar` streams from disk rather than buffering the full archive via `read_bytes`."""
    tar_path = tmp_path / "out.tar.gz"
    _write_tar(tar_path, {"sub/data.txt": b"streamed"})
    dest = tmp_path / "dest"
    dest.mkdir()

    with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("must stream")):
        colab._extract_tar(tar_path, dest)

    assert (dest / "sub" / "data.txt").read_bytes() == b"streamed"


def test_colab_worker_timeout_sends_sigterm_before_sigkill(tmp_path: Path):
    """On timeout, `_stream` sends SIGTERM so jobs can flush checkpoints before SIGKILL."""
    import sys

    ns = _load_worker_namespace(tmp_path, container_env={"RUNPLZ_TERM_GRACE_SECONDS": "2.0"})
    stream = ns["_stream"]
    assert callable(stream)

    ckpt_file = tmp_path / "flushed.txt"
    graceful_script = tmp_path / "graceful.py"
    graceful_script.write_text(
        "import signal, sys, time\n"
        f"ckpt = {str(ckpt_file)!r}\n"
        "def on_term(signum, frame):\n"
        "    open(ckpt, 'w').write('flushed-on-sigterm')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        stream([sys.executable, str(graceful_script)], timeout=0.4)
    assert ckpt_file.read_text() == "flushed-on-sigterm"

    # Also verify a process ignoring SIGTERM is escalated to SIGKILL after grace expires.
    ns_fast = _load_worker_namespace(tmp_path, container_env={"RUNPLZ_TERM_GRACE_SECONDS": "0.2"})
    stream_fast = ns_fast["_stream"]
    assert callable(stream_fast)
    stubborn_script = tmp_path / "stubborn.py"
    stubborn_script.write_text(
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(30)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        stream_fast([sys.executable, str(stubborn_script)], timeout=0.3)


def test_colab_upload_timeout_scales_with_large_repo_archive(tmp_path: Path):
    """Upload timeout scales above the 300s floor when the packed repo archive is large."""
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")
    upload_timeouts: list[float | None] = []

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        if "upload" in cmd:
            upload_timeouts.append(timeout)
        elif "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(json.dumps({"exit_code": 0, "error": ""}))
            else:
                _write_tar(dest, {"ok.txt": b"ok"})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self.name == "repo.tar.gz":
            return mock.Mock(st_size=400 * 1024 * 1024)
        return st

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
        mock.patch.object(Path, "stat", fake_stat),
    ):
        colab.run(app, fn, [], {}, outputs_dir="out")

    assert upload_timeouts == [800.0]


def test_colab_worker_archives_job_log_and_records_tail_on_failure(tmp_path: Path):
    """Generated Colab worker copies runplz-job.log into out.tar.gz and embeds the 4 KiB
    tail in result.json on failure so errors remain diagnosable after exec disconnects."""
    ns = _load_worker_namespace(tmp_path)
    _write_tar(tmp_path / "repo.tar.gz", {"job.py": b"pass\n"})
    long_log = ("A" * 5000) + "\nTraceback: final boom\n"
    (tmp_path / "runplz-job.log").write_text(long_log, encoding="utf-8")

    ns["_apply_image_ops"] = lambda: None
    ns["_check_preconditions"] = lambda: None
    ns["_stream"] = lambda *_a, **_kw: 1
    ns["_main"]()  # type: ignore[operator]

    receipt = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert receipt["exit_code"] == 1
    assert "log_tail" in receipt
    assert len(receipt["log_tail"]) <= 4096
    assert "Traceback: final boom" in receipt["log_tail"]

    # runplz-job.log was also copied into out.tar.gz
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    colab._extract_tar(tmp_path / "out.tar.gz", extracted)
    assert (extracted / "runplz-job.log").read_text(encoding="utf-8") == long_log


def test_colab_run_prints_remote_log_tail_on_failure(tmp_path: Path, capsys):
    """Submitter surfaces receipt['log_tail'] on stderr when a remote Colab job fails."""
    app, fn = _make_app_and_fn(tmp_path, gpu="T4")

    def fake_run(cmd, *, check=False, timeout=None, **kw):
        if "download" in cmd:
            dest = Path(cmd[-1])
            if dest.name == "result.json":
                dest.write_text(
                    json.dumps(
                        {
                            "exit_code": 1,
                            "error": "bootstrap exited with code 1",
                            "log_tail": "ValueError: bad input shape",
                        }
                    )
                )
            else:
                _write_tar(dest, {"runplz-job.log": b"ValueError: bad input shape\n"})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", return_value=(0, True)),
    ):
        with pytest.raises(RuntimeError, match="bootstrap exited with code 1"):
            colab.run(app, fn, [], {}, outputs_dir="out")

    err = capsys.readouterr().err
    assert "[runplz] remote worker log tail:" in err
    assert "ValueError: bad input shape" in err


def test_colab_exec_aborts_immediately_on_interactive_oauth_prompt_and_uses_devnull():
    """#271: interactive OAuth prompt is reaped immediately instead of blocking until timeout."""
    import sys
    import time

    assert "To authorize colab-cli" in colab._COLAB_HANG_PATTERNS
    assert "Enter the authorization code:" in colab._COLAB_HANG_PATTERNS

    # 1. Process that prints the OAuth prompt and waits forever is killed immediately (<2s)
    prompt_hang_cmd = [
        sys.executable,
        "-u",
        "-c",
        (
            "import time; "
            "print('To authorize ' + 'co' + 'lab-cli, visit this URL', flush=True); "
            "time.sleep(30)"
        ),
    ]
    t0 = time.monotonic()
    rc, started = colab._exec_colab_once(prompt_hang_cmd, cmd_timeout=15.0, hang_grace_s=5.0)
    elapsed = time.monotonic() - t0
    assert rc == colab._COLAB_AUTH_PROMPT_RC
    assert started is False
    assert elapsed < 3.0

    # 2. Process calling input('Enter the authorization code: ') hits EOF immediately via DEVNULL
    prompt_eof_cmd = [
        sys.executable,
        "-u",
        "-c",
        "print('Enter the authorization code:', flush=True); input()",
    ]
    t0 = time.monotonic()
    rc2, started2 = colab._exec_colab_once(prompt_eof_cmd, cmd_timeout=15.0, hang_grace_s=5.0)
    assert rc2 == colab._COLAB_AUTH_PROMPT_RC
    assert started2 is False
    assert (time.monotonic() - t0) < 3.0


def test_colab_exec_refreshes_oauth_before_reconnect_and_fails_fast_on_persistent_prompt():
    """#271: mid-run reconnect refreshes cached OAuth token; persistent prompts fail fast."""
    refresh_calls: list[list[str]] = []

    def fake_refresh(cmd, **kwargs):
        assert kwargs.get("stdin") is subprocess.DEVNULL
        refresh_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="quota ok\n", stderr="")

    # 1. Mid-run drop after >45 min -> proactive refresh_cmd runs before attach -> attach succeeds
    outcomes = iter([(1, True), (0, False)])
    with (
        mock.patch(
            "runplz.backends.colab._exec_colab_once", side_effect=lambda *a, **k: next(outcomes)
        ),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_refresh),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        res = colab._run_colab_exec(
            ["colab", "exec", "-f", "runner.py"],
            dry_run=False,
            cmd_timeout=3600.0,
            retries=3,
            attach_cmd=["colab", "exec", "-f", "attach.py"],
            refresh_cmd=["colab", "--auth=oauth2", "usage"],
            oauth_refresh_age_s=0.0,
        )
    assert res.returncode == 0
    assert refresh_calls == [["colab", "--auth=oauth2", "usage"]]

    # 2. Persistent OAuth prompt on reconnect fails fast (2 attempts max, NOT 20 reconnects!)
    reconn_attempts = 0

    def persistent_prompt(cmd, **kwargs):
        nonlocal reconn_attempts
        if "runner.py" in cmd:
            return (1, True)
        reconn_attempts += 1
        return (colab._COLAB_AUTH_PROMPT_RC, False)

    with (
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=persistent_prompt),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_refresh),
        mock.patch("runplz.backends.colab.time.sleep"),
        pytest.raises(RuntimeError, match="interactive OAuth authorization"),
    ):
        colab._run_colab_exec(
            ["colab", "exec", "-f", "runner.py"],
            dry_run=False,
            cmd_timeout=3600.0,
            retries=3,
            attach_cmd=["colab", "exec", "-f", "attach.py"],
            refresh_cmd=["colab", "--auth=oauth2", "usage"],
        )
    assert reconn_attempts == 2

    # 3. Initial exec hitting OAuth prompt refreshes once and recovers; fails fast if refresh fails
    seq_init = iter([(colab._COLAB_AUTH_PROMPT_RC, False), (0, True)])
    with (
        mock.patch(
            "runplz.backends.colab._exec_colab_once", side_effect=lambda *a, **k: next(seq_init)
        ),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_refresh),
    ):
        res_ok = colab._run_colab_exec(
            ["colab", "exec", "-f", "runner.py"],
            dry_run=False,
            cmd_timeout=600.0,
            retries=3,
            refresh_cmd=["colab", "--auth=oauth2", "usage"],
        )
    assert res_ok.returncode == 0

    def failing_refresh(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="To authorize colab-cli, visit...", stderr=""
        )

    with (
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=failing_refresh),
    ):
        assert colab._refresh_oauth_token(["colab", "--auth=oauth2", "usage"]) is False
    with (
        mock.patch(
            "runplz.backends.colab.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["colab"], 30.0),
        ),
    ):
        assert colab._refresh_oauth_token(["colab", "--auth=oauth2", "usage"]) is False

    with (
        mock.patch(
            "runplz.backends.colab._exec_colab_once",
            return_value=(colab._COLAB_AUTH_PROMPT_RC, False),
        ),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=failing_refresh),
        pytest.raises(RuntimeError, match="interactive OAuth authorization"),
    ):
        colab._run_colab_exec(
            ["colab", "exec", "-f", "runner.py"],
            dry_run=False,
            cmd_timeout=600.0,
            retries=3,
            refresh_cmd=["colab", "--auth=oauth2", "usage"],
        )


def test_colab_worker_apt_install_skips_installed_and_retries_exit_100(tmp_path: Path):
    """#275: worker skips apt-get when packages are installed and retries transient exit 100."""
    worker_src = colab._WORKER_TEMPLATE.format(
        workspace=str(tmp_path / "ws"),
        out_dir=str(tmp_path / "out"),
        repo_tar=str(tmp_path / "repo.tar.gz"),
        out_tar=str(tmp_path / "out.tar.gz"),
        result_json=str(tmp_path / "result.json"),
        done_flag=str(tmp_path / "done"),
        image_ops=[{"kind": "apt_install", "args": ["git", "curl=7.81"], "kwargs": {}}],
        container_env={},
        preconditions={},
        timeout=60,
    ).rsplit("_main()", 1)[0]
    ns: dict = {}
    exec(compile(worker_src, "<colab-worker-apt>", "exec"), ns)

    # 1. All packages already installed -> zero apt-get calls!
    streamed: list[list[str]] = []

    def fake_dpkg_all_installed(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Package: x\nStatus: install ok installed\n", stderr=""
        )

    ns["_stream"] = lambda cmd, **kw: streamed.append(list(cmd)) or 0
    with (
        mock.patch.object(ns["subprocess"], "run", side_effect=fake_dpkg_all_installed),
        mock.patch.object(ns["importlib"].util, "find_spec", return_value=object()),
    ):
        ns["_apply_image_ops"]()
    assert streamed == []

    # 2. Only 'curl=7.81' missing -> retries exit 100 on apt-get update, installs only missing pkg
    def fake_dpkg_curl_missing(cmd, **kwargs):
        if cmd[-1] == "git":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Status: install ok installed\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not installed")

    apt_calls: list[list[str]] = []
    sleeps: list[float] = []

    def fake_stream(cmd, **kw):
        apt_calls.append(list(cmd))
        # Fail first apt-get update with transient exit 100, succeed on retry
        if len(apt_calls) == 1:
            return 100
        return 0

    ns["_stream"] = fake_stream
    with (
        mock.patch.object(ns["subprocess"], "run", side_effect=fake_dpkg_curl_missing),
        mock.patch.object(ns["time"], "sleep", side_effect=sleeps.append),
        mock.patch.object(ns["importlib"].util, "find_spec", return_value=object()),
    ):
        ns["_apply_image_ops"]()
    assert sleeps == [2]
    assert len(apt_calls) == 3
    assert apt_calls[0][:3] == ["apt-get", "update", "-qq"]
    assert "Acquire::Retries=3" in apt_calls[0]
    assert "--allow-releaseinfo-change" in apt_calls[0]
    # Only the missing package 'curl=7.81' is passed to apt-get install (not 'git')
    assert apt_calls[2][-1] == "curl=7.81"
    assert "git" not in apt_calls[2]

    # 3. Exhausted exit 100 retries raises CalledProcessError
    sleeps.clear()
    ns["_stream"] = lambda cmd, **kw: 100
    with (
        mock.patch.object(ns["subprocess"], "run", side_effect=FileNotFoundError("no dpkg")),
        mock.patch.object(ns["time"], "sleep", side_effect=sleeps.append),
        pytest.raises(subprocess.CalledProcessError) as ei,
    ):
        ns["_apt_install"](["foo"])
    assert ei.value.returncode == 100
    assert sleeps == [2, 4]
