"""Offline checks for the disposable SSH test endpoint."""

import os
import subprocess
import time
from unittest import mock

import pytest
import sshd_harness as sshd


def test_docker_build_deadline_stops_blocking_helper(tmp_path, monkeypatch):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\nsleep 15 &\nwait\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="docker build.*timed out"):
        sshd.docker_command("build", ".", timeout=0.2)
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("command", [["/bin/sleep", "15"], ["/bin/sh", "-c", "exit 0"]])
def test_docker_timeout_with_a_writer_outside_the_process_group(command):
    # Hold a copy of the write end like a helper that started a new session.
    # Killing the CLI's process group cannot deliver EOF on this pipe.
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as reader, os.fdopen(write_fd, "w") as writer:
        proc = subprocess.Popen(
            command,
            start_new_session=True,
            stdout=writer,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc.stdout = reader
        start = time.monotonic()
        with mock.patch.object(subprocess, "Popen", return_value=proc):
            with pytest.raises(RuntimeError, match="docker info timed out") as error:
                sshd.docker_command("info", timeout=0.2)
        assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
        assert proc.returncode is not None and reader.closed and proc.stderr.closed
        assert time.monotonic() - start < 5


@pytest.mark.parametrize("mode", ["auto", "docker"])
def test_stalled_docker_falls_back_only_in_auto(tmp_path, mode, monkeypatch):
    server = sshd.DockerSshd(tmp_path)
    monkeypatch.setattr(sshd, "select_backend", lambda root, mode: (server, None))
    monkeypatch.setattr(sshd, "find_sshd", lambda: "sshd")
    monkeypatch.setattr(sshd, "_free_port", lambda: 2222)
    with (
        mock.patch.object(server, "start", side_effect=RuntimeError("docker build timed out")),
        mock.patch.object(server, "stop") as cleanup,
        mock.patch.object(sshd.LocalSshd, "start") as local,
    ):
        if mode == "auto":
            with pytest.warns(RuntimeWarning, match="docker build timed out"):
                actual = sshd.start_backend(tmp_path, mode)
            assert isinstance(actual, sshd.LocalSshd)
            local.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match="docker build timed out"):
                sshd.start_backend(tmp_path, mode)
            local.assert_not_called()
        cleanup.assert_called_once()


def test_docker_cleanup_after_partial_start(tmp_path, monkeypatch):
    commands = []

    def run(*args, timeout):
        commands.append((args, timeout))
        if args[0] == "run":
            raise RuntimeError("docker run timed out")
        return ""

    monkeypatch.setattr(sshd, "docker_command", run)
    monkeypatch.setattr(sshd, "docker_available", lambda: True)
    (tmp_path / "id").touch()
    (tmp_path / "id.pub").touch()
    with pytest.raises(RuntimeError, match="docker run timed out"):
        sshd.start_backend(tmp_path, "docker")
    assert [c[0] for c, t in commands] == ["build", "run", "rm", "image"]
    assert all(0 < t <= sshd.DockerSshd.STARTUP_SECONDS for c, t in commands)
    assert commands[0][0][2] == commands[-1][0][-1]
    assert commands[-2][0][-1] in commands[1][0]
    assert "127.0.0.1::22" in commands[1][0]


def test_docker_unavailable_has_explicit_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(sshd, "docker_available", lambda: False)
    with pytest.raises(RuntimeError, match="Docker daemon"):
        sshd.start_backend(tmp_path, "docker")


def test_docker_failure_identifies_step(monkeypatch):
    with mock.patch.object(subprocess, "Popen") as popen:
        popen.return_value.communicate.return_value = ("", "error message")
        popen.return_value.returncode = 2
        with pytest.raises(RuntimeError, match="docker run.*error message"):
            sshd.docker_command("run", "example", timeout=1)
