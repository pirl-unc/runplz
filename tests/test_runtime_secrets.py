"""Tests for safe runtime secret forwarding across all 8 backends (#237)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, BrevConfig, CloudflareConfig, ColabConfig, Image, storage
from runplz.backends import cloudflare as cf_backend
from runplz.backends import colab as colab_backend
from runplz.backends import local as local_backend
from runplz.backends import modal as modal_backend
from runplz.backends import ssh_common
from runplz.storage import (
    normalize_secrets,
    required_secret_env_vars,
    resolve_runtime_secrets,
)


def test_secret_validation_resolution_and_profile_derivation(monkeypatch):
    assert normalize_secrets("fn", None) == ()
    assert normalize_secrets("fn", ["A", "B", "A"]) == ("A", "B")

    with pytest.raises(ValueError, match="sequence/set of env var names"):
        normalize_secrets("fn", "R2_ACCESS_KEY_ID")
    with pytest.raises(ValueError, match="not 'KEY=VALUE'"):
        normalize_secrets("fn", ("R2_KEY=supersecret",))
    with pytest.raises(ValueError, match="cannot appear in both env= and secrets="):
        normalize_secrets("fn", ("API_KEY",), env_keys=("API_KEY",))

    # Decoration-time check via @app.function
    app = App("sec-val")
    img = Image.from_registry("python:3.12-slim")
    with pytest.raises(ValueError, match="cannot appear in both"):

        @app.function(image=img, env={"TOK": "1"}, secrets=("TOK",))
        def bad():
            pass

    monkeypatch.setenv("MY_SECRET_A", "s3cr3t-val")
    monkeypatch.delenv("MY_SECRET_B", raising=False)
    assert resolve_runtime_secrets(("MY_SECRET_A",), fn_name="fn") == {"MY_SECRET_A": "s3cr3t-val"}
    with pytest.raises(ValueError, match="missing required secret.*MY_SECRET_B") as ei:
        resolve_runtime_secrets(("MY_SECRET_A", "MY_SECRET_B"), fn_name="fn")
    assert "s3cr3t-val" not in str(ei.value)

    # Profile -> required secret env var derivation
    profs = [
        storage.profile("p-r2", "r2", account_id="acct1"),
        storage.profile("p-s3", "s3", region="us-east-1"),
        storage.profile("p-b2", "b2", region="us-west-004"),
        storage.profile("p-gs", "gs", project="p1"),
        storage.profile("p-https", "https", auth_header_env="BIO_API_TOKEN"),
        storage.profile("p-anon", "s3", anonymous=True),
    ]
    assert required_secret_env_vars(profs) == (
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "B2_ACCESS_KEY_ID",
        "B2_SECRET_ACCESS_KEY",
        "GCS_ACCESS_TOKEN",
        "BIO_API_TOKEN",
    )


def test_local_backend_passes_secret_names_only_in_argv(tmp_path, monkeypatch, capsys):
    secret_val = "local-top-secret-xyz"
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", secret_val)

    script = tmp_path / "job.py"
    script.write_text("# dummy\n")
    app = App("loc-sec")
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("python:3.12-slim"), secrets=("R2_SECRET_ACCESS_KEY",))
    def fn():
        pass

    fn.module_file = str(script)
    seen: list[tuple[list[str], dict | None]] = []

    def fake_run(cmd, **kw):
        seen.append((list(cmd), kw.get("env")))
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="sha256:" + "a" * 64)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(local_backend.subprocess, "run", side_effect=fake_run),
        mock.patch.object(local_backend, "_nvidia_available", return_value=False),
    ):
        local_backend.run(app, fn, [], {}, build=False, outputs_dir="out")

    docker_cmd, child_env = [item for item in seen if item[0][:2] == ["docker", "run"]][0]
    # Secret value must NOT appear in argv or printed stdout!
    assert secret_val not in " ".join(docker_cmd)
    assert secret_val not in capsys.readouterr().out
    # Key name passed via `-e R2_SECRET_ACCESS_KEY` (no `=VALUE`), value in child_env
    idx = docker_cmd.index("R2_SECRET_ACCESS_KEY")
    assert docker_cmd[idx - 1] == "-e"
    assert child_env is not None and child_env["R2_SECRET_ACCESS_KEY"] == secret_val


def test_modal_backend_uses_runtime_secret_without_writing_literal(tmp_path, monkeypatch):
    secret_val = "modal-top-secret-999"
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", secret_val)

    script = tmp_path / "job.py"
    script.write_text("# dummy\n")
    app = App("modal-sec")
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("python:3.12-slim"), secrets=("R2_SECRET_ACCESS_KEY",))
    def fn():
        pass

    fn.module_file = str(script)
    captured_src: dict[str, str] = {}

    def fake_modal_run(cmd, **kw):
        ep = Path(cmd[-1].split("::", 1)[0])
        captured_src["src"] = ep.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    with (
        mock.patch.dict("sys.modules", {"modal": mock.MagicMock()}),
        mock.patch.object(modal_backend.subprocess, "run", side_effect=fake_modal_run),
        mock.patch.object(modal_backend, "_extract_tar"),
    ):
        modal_backend.run(app, fn, [], {}, outputs_dir="out")

    src = captured_src["src"]
    assert secret_val not in src
    assert "_SECRET_NAMES = ('R2_SECRET_ACCESS_KEY',)" in src
    assert "modal.Secret.from_dict" in src
    assert "secrets=secrets" in src


def test_ssh_common_stages_0600_secrets_over_stdin_never_in_manifest(tmp_path, monkeypatch):
    secret_val = "ssh-top-secret-42"
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", secret_val)

    script = tmp_path / "job.py"
    script.write_text("# dummy\n")
    app = App("ssh-sec", brev_config=BrevConfig())
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("python:3.12-slim"), secrets=("R2_SECRET_ACCESS_KEY",))
    def fn():
        pass

    fn.module_file = str(script)
    manifests: list[dict] = []
    stdin_payloads: list[str] = []
    docker_cmds: list[str] = []

    def fake_stage_run(cmd, **kw):
        stdin_payloads.append(kw.get("input", ""))
        assert secret_val not in " ".join(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(
            ssh_common,
            "prepare_remote_run",
            side_effect=lambda t, rr, manifest, **kw: manifests.append(manifest),
        ),
        mock.patch.object(ssh_common, "ensure_remote_rsync"),
        mock.patch.object(ssh_common, "rsync_up"),
        mock.patch.object(ssh_common, "check_preconditions"),
        mock.patch.object(ssh_common, "ensure_docker"),
        mock.patch.object(ssh_common, "remote_has_nvidia", return_value=False),
        mock.patch.object(ssh_common, "build_image"),
        mock.patch.object(ssh_common.subprocess, "run", side_effect=fake_stage_run),
        mock.patch.object(
            ssh_common, "ssh_exec", side_effect=lambda t, c, **kw: docker_cmds.append(c)
        ),
        mock.patch.object(ssh_common, "stream_and_wait", return_value=0),
        mock.patch.object(ssh_common, "rsync_down"),
        mock.patch.object(ssh_common, "ssh_capture", return_value=""),
    ):
        ssh_common.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="gpu-box",
            backend="ssh",
            outputs_dir="out",
            mode="docker",
        )

    # Never in run.json manifest or docker command argv
    assert secret_val not in json.dumps(manifests[0])
    assert secret_val not in docker_cmds[0]
    assert "--env-file" in docker_cmds[0]
    assert "rm -f" in docker_cmds[0]
    assert [p for p in stdin_payloads if p] == [f"R2_SECRET_ACCESS_KEY={secret_val}\n"]

    # Reject newlines for Docker --env-file
    with pytest.raises(ValueError, match="contains a newline"):
        ssh_common._stage_remote_secrets_file(
            "gpu-box", "~/.secrets", {"K": "line1\nline2"}, docker_format=True
        )

    # Non-docker format quotes exports safely and raises on SSH failure
    with mock.patch.object(
        ssh_common.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="err"),
    ):
        with pytest.raises(RuntimeError, match="Failed to stage runtime secrets"):
            ssh_common._stage_remote_secrets_file(
                "gpu-box", "~/.secrets", {"K": "val"}, docker_format=False
            )

    # Missing secret fails BEFORE prepare_remote_run is ever called
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY")
    with (
        mock.patch.object(ssh_common, "prepare_remote_run") as prep_mock,
        pytest.raises(ValueError, match="missing required secret"),
    ):
        ssh_common.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="gpu-box",
            backend="ssh",
            outputs_dir="out",
            mode="docker",
        )
    prep_mock.assert_not_called()


def test_cloudflare_and_colab_forward_secrets_at_runtime_only(tmp_path, monkeypatch):
    secret_val = "cf-colab-secret-777"
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", secret_val)

    script = tmp_path / "job.py"
    script.write_text("# dummy\n")

    # 1. Cloudflare sends secrets over HTTPS in /start payload, never in Dockerfile or Worker source
    app_cf = App("cf-sec", cloudflare_config=CloudflareConfig(account_id="acct1"))
    app_cf.repo_root = tmp_path

    @app_cf.function(
        image=Image.from_registry("python:3.12-slim"), secrets=("R2_SECRET_ACCESS_KEY",)
    )
    def cf_fn():
        pass

    cf_fn.module_file = str(script)
    start_bodies: list[dict] = []
    fake_worker = cf_backend._DeployedWorker(
        worker_name="runplz-cf-sec",
        url="https://worker.example",
        auth_token="tok",
        content_hash="abc",
    )

    def fake_http(method, url, *, auth_token, json_body=None, **kw):
        if url.endswith("/start"):
            start_bodies.append(json_body)
            return (200, b"{}")
        if "/logs" in url:
            return (200, json.dumps({"offset": 0, "status": "exited", "exitCode": 0}).encode())
        return (200, b"{}")

    with (
        mock.patch.object(cf_backend, "_ensure_deployed", return_value=fake_worker),
        mock.patch.object(cf_backend, "_http_request", side_effect=fake_http),
        mock.patch.object(cf_backend, "_download_outputs"),
        mock.patch.object(cf_backend, "_best_effort_post"),
    ):
        cf_backend.run(app_cf, cf_fn, [], {}, outputs_dir="out")

    assert start_bodies[0]["secrets"] == {"R2_SECRET_ACCESS_KEY": secret_val}
    assert secret_val not in json.dumps(start_bodies[0]["env"])
    assert "payload.secrets" in cf_backend.render_worker_source()

    # 2. Colab uploads 0600 secrets.json (never in runner.py) and worker unlinks it before bootstrap
    app_cb = App("cb-sec", colab_config=ColabConfig(dry_run=False))
    app_cb.repo_root = tmp_path

    @app_cb.function(
        image=Image.from_registry("python:3.12-slim"), secrets=("R2_SECRET_ACCESS_KEY",)
    )
    def cb_fn():
        pass

    cb_fn.module_file = str(script)
    uploaded_files: list[tuple[str, str]] = []
    runner_texts: list[str] = []

    def fake_run_colab(cmd, **kw):
        if "upload" in cmd:
            uploaded_files.append((cmd[-2], cmd[-1]))
            if cmd[-1].endswith("runplz-secrets.json"):
                assert json.loads(Path(cmd[-2]).read_text(encoding="utf-8")) == {
                    "R2_SECRET_ACCESS_KEY": secret_val
                }
        if "download" in cmd and cmd[-1].endswith("result.json"):
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 0, "error": ""}), encoding="utf-8")
        if "download" in cmd and cmd[-1].endswith("out.tar.gz"):
            Path(cmd[-1]).write_bytes(b"tar")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_exec(cmd, **kw):
        runner_path = Path(cmd[cmd.index("-f") + 1])
        runner_texts.append(runner_path.read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(colab_backend, "_ensure_colab_cli"),
        mock.patch.object(colab_backend, "_run_colab", side_effect=fake_run_colab),
        mock.patch.object(colab_backend, "_run_colab_exec", side_effect=fake_exec),
        mock.patch.object(colab_backend, "_extract_tar"),
    ):
        colab_backend.run(app_cb, cb_fn, [], {}, outputs_dir="out")

    assert any(remote.endswith("runplz-secrets.json") for _, remote in uploaded_files)
    assert secret_val not in runner_texts[0]
    assert "os.unlink(_SECRETS_JSON)" in runner_texts[0]
