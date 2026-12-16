"""Offline tests for Colab --detach and status/tail/kill/collect parity (#252)."""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, ColabConfig, Image, runs
from runplz.backends import colab


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _make_out_tar(tar_path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(tar_path, "w:gz") as tar:
        for rel, data in files.items():
            src = tar_path.parent / rel.replace("/", "_")
            src.write_bytes(data)
            tar.add(src, arcname=rel)


def test_colab_config_detach_validation():
    assert ColabConfig(detach=True).detach is True
    with pytest.raises(ValueError, match="ColabConfig.detach"):
        ColabConfig(detach="yes")  # type: ignore[arg-type]


def test_colab_detached_submit_leaves_session_running_and_writes_receipt(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    app = App("colab-det", colab_config=ColabConfig(detach=True, on_finish="stop"))

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        secrets=("MY_COLAB_SECRET",),
    )
    def train():
        return "ok"

    train.module_file = str(script)
    app.bind("colab", outputs_dir=str(out_dir), repo_root=tmp_path)

    seen_cmds: list[list[str]] = []
    captured_runner: list[str] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "exec" in cmd:
            runner_path = Path(cmd[cmd.index("-f") + 1])
            captured_runner.append(runner_path.read_text(encoding="utf-8"))
        return _completed(stdout="[runplz] colab runner started (detached)\n")

    with (
        mock.patch.dict("os.environ", {"MY_COLAB_SECRET": "top-secret-xyz"}, clear=False),
        mock.patch.object(colab, "_ensure_colab_cli"),
        mock.patch.object(colab.subprocess, "run", side_effect=fake_run),
    ):
        receipt = train.remote()

    assert isinstance(receipt, dict)
    assert receipt["backend"] == "colab"
    assert receipt["session"].startswith("runplz-")
    # Detached submit must NOT call `colab stop`
    assert not any("stop" in c for c in seen_cmds)
    assert "_DETACH = True" in captured_runner[0]
    # Receipt persisted cleanly with zero secret values
    raw = (out_dir / ".runplz" / "run.json").read_text(encoding="utf-8")
    assert "top-secret-xyz" not in raw
    assert json.loads(raw)["session"] == receipt["session"]
    assert "submitted detached session" in capsys.readouterr().out


def test_colab_status_tail_kill_and_selective_collect(tmp_path, capsys):
    out_dir = tmp_path / "out"
    receipt = {
        "schema_version": 1,
        "backend": "colab",
        "run_id": "runplz-demo-train-abc123",
        "session": "runplz-demo-train-abc123",
        "function": "train",
        "auth": "oauth2",
        "session_config_path": None,
        "client_oauth_config": None,
        "on_finish": "stop",
        "metadata_only": False,
    }
    colab._write_receipt(out_dir, receipt)

    # 1. status: running, completed, failed, exited, unreachable
    for probe_payload, expected_substr in [
        ({"done": False, "alive": True, "receipt": None}, "running"),
        ({"done": True, "alive": False, "receipt": {"exit_code": 0}}, "completed (exit=0)"),
        ({"done": True, "alive": False, "receipt": {"exit_code": 2}}, "failed (exit=2)"),
        ({"done": False, "alive": False, "receipt": None}, "exited (no receipt)"),
    ]:
        with mock.patch.object(
            colab.subprocess,
            "run",
            return_value=_completed(stdout=f"__RUNPLZ_PROBE__{json.dumps(probe_payload)}\n"),
        ):
            assert runs.status(outputs_dir=out_dir, host_override=None, run_id_override=None) == 0
            assert expected_substr in capsys.readouterr().out

    with mock.patch.object(colab.subprocess, "run", return_value=_completed(returncode=1)):
        assert colab.status(out_dir) == 0
        assert "unreachable or stopped" in capsys.readouterr().out

    # 2. tail (non-follow and follow)
    tail_cmds: list[list[str]] = []

    def fake_tail(cmd, **kwargs):
        tail_cmds.append(list(cmd))
        return _completed(stdout="hello log\n")

    with mock.patch.object(colab.subprocess, "run", side_effect=fake_tail):
        assert (
            runs.tail(
                outputs_dir=out_dir,
                host_override=None,
                run_id_override=None,
                lines=10,
                follow=False,
            )
            == 0
        )
        assert colab.tail(out_dir, lines=10, follow=True) == 0
    assert "--timeout" in tail_cmds[0] and "60" in tail_cmds[0]
    assert "--timeout" in tail_cmds[1] and "0" in tail_cmds[1]

    # 3. kill (success and failure)
    with mock.patch.object(colab.subprocess, "run", return_value=_completed()):
        assert runs.kill(outputs_dir=out_dir, host_override=None, run_id_override=None) == 0
        assert "Stopped Colab session" in capsys.readouterr().out
    with mock.patch.object(
        colab.subprocess, "run", return_value=_completed(stderr="no session", returncode=1)
    ):
        assert colab.kill(out_dir) == 1
        assert "no session" in capsys.readouterr().err

    # 4. collect: dry-run, selective include, full collect + auto-stop
    stopped_sessions: list[str] = []

    def fake_collect_subproc(cmd, **kwargs):
        if "exec" in cmd:
            probe_ok = json.dumps({"done": True, "alive": False, "receipt": {"exit_code": 0}})
            return _completed(stdout=f"__RUNPLZ_PROBE__{probe_ok}\n")
        if "download" in cmd:
            remote_src = cmd[-2]
            local_dst = Path(cmd[-1])
            if remote_src.endswith(".tar.gz"):
                res_json = b'{"version": 1, "serializable": true, "value": "ok"}\n'
                _make_out_tar(
                    local_dst,
                    {
                        "metrics.json": b'{"auc": 0.95}\n',
                        "weights.bin": b"0" * 500,
                        ".runplz/result.json": res_json,
                    },
                )
            else:
                local_dst.write_text(json.dumps({"exit_code": 0}), encoding="utf-8")
            return _completed()
        if "stop" in cmd:
            stopped_sessions.append(cmd[-1])
            return _completed()
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with mock.patch.object(colab.subprocess, "run", side_effect=fake_collect_subproc):
        assert runs.collect(out_dir, include=("*.json",), dry_run=True) == 0
        assert "would collect 1 file(s)" in capsys.readouterr().out
        assert not stopped_sessions  # dry-run must NOT stop session

        assert runs.collect(out_dir, include=("*.json",)) == 0
        assert (out_dir / "metrics.json").is_file()
        assert not (out_dir / "weights.bin").exists()
        assert (out_dir / ".runplz" / "result.json").is_file()
        assert stopped_sessions == ["runplz-demo-train-abc123"]

        # Full unfiltered collect extracts everything
        assert runs.collect(out_dir) == 0
        assert (out_dir / "weights.bin").is_file()

        # Budget rejection
        with pytest.raises(RuntimeError):
            runs.collect(out_dir, include=("*.bin",), max_bytes=10)

    # Non-zero exit_code surfaces as RuntimeError
    def fake_failed_collect(cmd, **kwargs):
        if "exec" in cmd:
            probe_err = json.dumps({"done": True, "alive": False, "receipt": {"exit_code": 1}})
            return _completed(stdout=f"__RUNPLZ_PROBE__{probe_err}\n")
        if "download" in cmd:
            local_dst = Path(cmd[-1])
            if cmd[-2].endswith(".tar.gz"):
                _make_out_tar(local_dst, {"partial.txt": b"hi"})
            else:
                local_dst.write_text(json.dumps({"exit_code": 1}), encoding="utf-8")
            return _completed()
        return _completed()

    with (
        mock.patch.object(colab.subprocess, "run", side_effect=fake_failed_collect),
        pytest.raises(RuntimeError, match="exit_code=1"),
    ):
        colab.collect(out_dir)

    # Error handling for missing or non-colab receipts
    with pytest.raises(RuntimeError, match="No Colab run receipt"):
        colab.status(tmp_path / "missing")
    bad = tmp_path / "other"
    (bad / ".runplz").mkdir(parents=True)
    (bad / ".runplz" / "run.json").write_text('{"backend": "modal"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="not a Colab run receipt"):
        colab.status(bad)
