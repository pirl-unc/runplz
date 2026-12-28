"""Backend selection against an isolated home, fake PATH and no live services."""

import importlib.util
import os
import socket
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

import runplz
from runplz.backends import registry


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline discovery must not spawn a process or contact a service")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for key in list(os.environ):
        if key.startswith(("MODAL_", "AWS_", "CLOUDSDK_", "BREV_", "CLOUDFLARE_", "RUNPLZ_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))


def tools(home, *names):
    for name in names:
        path = home / name
        path.touch()
        path.chmod(0o755)


def test_empty_setup(tmp_path):
    before = dict(os.environ)
    report = runplz.detect_backends()
    assert tuple(report) == registry.names()
    for result in report.values():
        assert isinstance(result, runplz.BackendAvailability)
        assert not result.available and result.reason
    with pytest.raises(FrozenInstanceError):
        report["modal"].available = True
    with pytest.raises(RuntimeError, match="modal.*local.*docker"):
        runplz.resolve_backend()
    assert not list(tmp_path.iterdir())
    assert dict(os.environ) == before


def test_order_and_environment_are_fresh(tmp_path, monkeypatch):
    tools(tmp_path, "docker", "sbatch")
    monkeypatch.setenv("MODAL_TOKEN_ID", "private-id")
    assert runplz.resolve_backend() == "slurm"
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "   ")
    assert runplz.resolve_backend(prefer=("modal", "local")) == "local"
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "private-secret")
    assert runplz.resolve_backend("auto") == "modal"
    assert runplz.resolve_backend(prefer=["local", "modal"]) == "local"
    assert "private" not in repr(runplz.detect_backends())
    assert runplz.detect_backends()["modal"].source == "environment"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert runplz.resolve_backend() == "slurm"


def test_explicit_choices_bypass_probes(monkeypatch):
    monkeypatch.setenv("RUNPLZ_BACKEND", " ssh ")
    assert runplz.resolve_backend(verify_network=True, prefer=("local",)) == "ssh"
    monkeypatch.setenv("RUNPLZ_BACKEND", "typo")
    for name in registry.names():
        assert runplz.resolve_backend(name, verify_network=True) == name
    with pytest.raises(ValueError, match="typo"):
        runplz.resolve_backend()
    with pytest.raises(ValueError, match="oops"):
        runplz.resolve_backend("oops")


@pytest.mark.parametrize("override", [" ", "auto"])
def test_auto_and_blank_do_not_override(tmp_path, monkeypatch, override):
    monkeypatch.setenv("RUNPLZ_BACKEND", override)
    tools(tmp_path, "docker")
    assert runplz.resolve_backend() == "local"
    with pytest.raises(RuntimeError, match="modal"):
        runplz.resolve_backend(prefer=("modal",))
    for invalid in ((), "modal", ("local", "typo"), ("auto",), {"local"}):
        with pytest.raises(ValueError):
            runplz.resolve_backend(prefer=invalid, verify_network=True)


_PAIR = 'token_id = "private-id"\ntoken_secret = "private-secret"\n'


def test_active_modal_profile_and_overrides(tmp_path, monkeypatch):
    path = tmp_path / ".modal.toml"
    path.write_text("[other]\n" + _PAIR)
    assert not runplz.detect_backends()["modal"].available
    path.write_text("[default]\n" + _PAIR)
    assert runplz.detect_backends()["modal"].source == "~/.modal.toml"
    assert runplz.resolve_backend() == "modal"
    path.write_text("[default]\n" + _PAIR + "[team]\nactive = true\n")
    assert not runplz.detect_backends()["modal"].available
    path.write_text("[team]\nactive = true\n" + _PAIR)
    assert runplz.resolve_backend() == "modal"
    monkeypatch.setenv("MODAL_PROFILE", "other")
    assert not runplz.detect_backends()["modal"].available
    custom = tmp_path / "private-config"
    custom.write_text("[other]\n" + _PAIR)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(custom))
    result = runplz.detect_backends()["modal"]
    assert result.available and result.source == "MODAL_CONFIG_PATH"
    assert "private" not in repr(result)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "partial")
    assert not runplz.detect_backends()["modal"].available


@pytest.mark.parametrize(
    "contents",
    [
        b"private = 3",
        b"[default]\ntoken_secret = 'private'",
        b"[private",
        b"\xff",
        b"[default]\ntoken_id = 2\ntoken_secret = 'private'",
        b"[default]\n" + _PAIR.encode() + b"#" * (256 * 1024),
    ],
)
def test_bad_modal_config_isolated(tmp_path, contents):
    (tmp_path / ".modal.toml").write_bytes(contents)
    tools(tmp_path, "docker")
    assert runplz.resolve_backend() == "local"
    with pytest.raises(RuntimeError) as exc:
        runplz.resolve_backend(prefer=("modal",))
    assert "private" not in str(exc.value)


def test_cloud_tools_alone_are_insufficient(tmp_path, monkeypatch):
    tools(tmp_path, "brev", "gcloud", "aws", "wrangler", "docker", "ssh")
    for key in (
        "BREV_API_KEY",
        "CLOUDSDK_AUTH_ACCESS_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "CLOUDFLARE_API_TOKEN",
    ):
        monkeypatch.setenv(key, "private")
    assert runplz.resolve_backend() == "local"
    tools(tmp_path, "rsync")
    assert runplz.resolve_backend() == "brev"
    assert runplz.resolve_backend(prefer=("aws", "gcp")) == "gcp"
    assert not runplz.detect_backends()["cloudflare"].available
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "private")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "private")
    assert runplz.resolve_backend(prefer=("aws",)) == "aws"
    assert runplz.resolve_backend(prefer=("cloudflare",)) == "cloudflare"
    assert "private" not in repr(runplz.detect_backends())


def test_configured_cloud_profiles(tmp_path, monkeypatch):
    tools(tmp_path, "brev", "gcloud", "aws", "ssh", "rsync")
    (tmp_path / ".brev").mkdir()
    brev = tmp_path / ".brev/credentials.json"
    brev.write_text('{"access_token": "private"}')
    assert runplz.resolve_backend() == "brev"
    brev.write_text('{"api_key_org_id": "private"}')
    assert not runplz.detect_backends()["brev"].available

    (tmp_path / ".aws").mkdir()
    aws = tmp_path / ".aws/credentials"
    aws.write_text("[team]\naws_access_key_id = private\naws_secret_access_key = private\n")
    assert not runplz.detect_backends()["aws"].available
    monkeypatch.setenv("AWS_PROFILE", "team")
    assert runplz.resolve_backend() == "aws"
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    (tmp_path / ".aws/config").write_text("[profile team]\nsso_session = org\n")
    assert runplz.resolve_backend() == "aws"

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    (tmp_path / "configurations").mkdir()
    (tmp_path / "configurations/config_team").write_text("[core]\naccount = private\n")
    (tmp_path / "credentials.db").touch()
    assert runplz.resolve_backend() == "aws"
    (tmp_path / "active_config").write_text("team\n")
    assert runplz.resolve_backend() == "gcp"
    monkeypatch.setenv("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE", str(tmp_path / "override"))
    assert runplz.resolve_backend() == "aws"
    (tmp_path / "override").touch()
    assert runplz.resolve_backend() == "gcp"
    assert "private" not in repr(runplz.detect_backends())


def test_opt_in_checks_are_bounded_and_stop_on_success(tmp_path, monkeypatch):
    tools(tmp_path, "sbatch", "docker", "aws", "ssh", "rsync")
    (tmp_path / ".modal.toml").write_text("[default]\n" + _PAIR)
    calls = []

    def run(command, *, stdin, stdout, stderr, timeout, env):
        calls.append(command)
        assert stdin == stdout == stderr == subprocess.DEVNULL
        assert 0 < timeout <= 5
        if command[0] == sys.executable:
            raise subprocess.TimeoutExpired(command, timeout, output="private")
        if command[0] == "squeue":
            raise FileNotFoundError("private")
        return subprocess.CompletedProcess(command, 0, "private")

    monkeypatch.setattr(subprocess, "run", run)
    report = runplz.detect_backends(verify_network=True)
    assert "private" not in repr(report)
    assert not report["modal"].available and not report["slurm"].available
    assert report["local"].available
    assert calls == [
        ("docker", "info"),
        (sys.executable, "-m", "modal", "app", "list", "--json"),
        ("squeue", "--noheader"),
    ]
    calls.clear()
    assert runplz.resolve_backend(prefer=("local", "modal"), verify_network=True) == "local"
    assert calls == [("docker", "info")]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1))
    with pytest.raises(RuntimeError, match="Verification failed"):
        runplz.resolve_backend(prefer=("modal", "local"), verify_network=True)
