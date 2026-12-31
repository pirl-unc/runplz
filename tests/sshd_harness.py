"""A throwaway sshd, so the end-to-end tier needs no machine setup.

`sshd` runs fine unprivileged on a high port as long as it only ever
authenticates the user that started it -- exactly our case. So the ssh
end-to-end tests do not depend on Remote Login being enabled, on a
CI-only service, or on any state outside a temp directory.

Everything lives in that temp dir: host key, client key, authorized_keys,
known_hosts, config, pid, log. Nothing touches ~/.ssh, and the daemon binds to
127.0.0.1 on an ephemeral port so it is not reachable off the machine.
"""

import os
import platform
import shutil
import signal
import socket
import subprocess
import time
import uuid
import warnings
from pathlib import Path

SSHD_CANDIDATES = ("/usr/sbin/sshd", "/usr/local/sbin/sshd", "sshd")


def find_sshd():
    """Path to an sshd binary, or None if this machine has none."""
    for candidate in SSHD_CANDIDATES:
        found = candidate if "/" in candidate else shutil.which(candidate)
        if found and Path(found).exists():
            return found
    return None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _keygen(path: Path) -> None:
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-f", str(path), "-N", ""],
        check=True,
        capture_output=True,
        timeout=15,
    )


class LocalSshd:
    """A private sshd on 127.0.0.1. Address it with `.port` / `.identity`."""

    #: How to address this box. `SshOptions` carries the port and identity
    #: but not the user, so any user must live in the target string --
    #: otherwise the code under test connects as whoever is running pytest.
    target = "127.0.0.1"

    def __init__(self, root: Path):
        self.root = root
        self.port = _free_port()
        self.identity = root / "id"
        self.known_hosts = root / "known_hosts"

    def ssh_options(self):
        """Production options pointed entirely at the harness temp directory."""
        from runplz.backends.ssh_common import SshOptions

        return SshOptions(
            port=self.port,
            identity_file=str(self.identity),
            known_hosts_file=str(self.known_hosts),
        )

    def start(self) -> "LocalSshd":
        if not (self.root / "hostkey").exists():
            _keygen(self.root / "hostkey")
        if not self.identity.exists():
            _keygen(self.identity)
        (self.root / "authorized_keys").write_bytes((self.root / "id.pub").read_bytes())
        for name in ("authorized_keys", "id", "hostkey"):
            (self.root / name).chmod(0o600)

        config = self.root / "sshd_config"
        config.write_text(
            f"Port {self.port}\n"
            "ListenAddress 127.0.0.1\n"
            f"HostKey {self.root / 'hostkey'}\n"
            f"PidFile {self.root / 'sshd.pid'}\n"
            f"AuthorizedKeysFile {self.root / 'authorized_keys'}\n"
            # A pytest tmp dir is not owned or moded the way sshd expects a
            # home directory to be. Safe here: the only key that can
            # authenticate is the one generated two lines above, and the
            # daemon is bound to loopback.
            "StrictModes no\n"
            "UsePAM no\n"
            "PasswordAuthentication no\n"
            "PubkeyAuthentication yes\n"
            "Subsystem sftp internal-sftp\n"
            "LogLevel QUIET\n"
        )
        subprocess.run(
            [find_sshd(), "-f", str(config), "-E", str(self.root / "sshd.log")],
            check=True,
            capture_output=True,
        )
        self._await_ready()
        return self

    def _await_ready(self, attempts: int = 40, *, deadline=None) -> None:
        for _ in range(attempts):
            remaining = 20 if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("SSH readiness timed out")
            if self.probe(timeout=min(20, remaining)):
                return
            time.sleep(0.25)
        log_path = self.root / "sshd.log"
        log = log_path.read_text() if log_path.exists() else "(no log)"
        raise RuntimeError(f"sshd on port {self.port} never became reachable:\n{log}")

    def probe(self, timeout=20) -> bool:
        try:
            proc = subprocess.run(
                ["ssh", *self.ssh_args(), self.target, "true"],
                capture_output=True,
                timeout=timeout,
            )
        except Exception:
            return False
        return proc.returncode == 0

    def ssh_args(self) -> list:
        return [
            "-i",
            str(self.identity),
            "-p",
            str(self.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "IdentitiesOnly=yes",
        ]

    def stop(self) -> None:
        pid_file = self.root / "sshd.pid"
        if not pid_file.exists():
            return
        try:
            subprocess.run(["kill", pid_file.read_text().strip()], capture_output=True, timeout=10)
        except Exception:
            pass

    def refuse_connections(self) -> None:
        """Stop accepting connections while preserving the endpoint options."""
        self.stop()

    def drop_connection(self) -> None:
        """Drop connections that are already established, not just the listener.

        `stop()` kills the pid in sshd.pid, which is the *listener*; an
        in-flight session is a forked child and survives it. So a test that
        called this mid-command watched its command finish normally and then
        asserted an exception that was really coming from somewhere else.
        Killing the children first is what actually severs the transport.
        """
        pid_file = self.root / "sshd.pid"
        if pid_file.exists():
            try:
                subprocess.run(
                    ["pkill", "-P", pid_file.read_text().strip()],
                    capture_output=True,
                    timeout=10,
                )
            except Exception:
                pass
        self.stop()


# ---------------------------------------------------------------------------
# Optional container backend.
#
# The local sshd runs the tests against *this* machine, so on a Mac the
# "remote" is macOS -- which is not what anyone deploys to, and where
# detached launch is broken outright (issue #92). A Linux container makes
# the remote match production on any host, so the detached tests run on a
# Mac instead of skipping. It costs a Docker daemon, so it is not the
# default: `--e2e-remote` selects, and `auto` only reaches for Docker
# where the local sshd would be the wrong platform.

DOCKERFILE = """\
FROM debian:stable-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-server rsync procps python3-minimal \
 && apt-get clean \
 && mkdir -p /run/sshd /root/.ssh \
 && chmod 700 /root/.ssh
COPY authorized_keys /root/.ssh/authorized_keys
RUN chmod 600 /root/.ssh/authorized_keys \
 && sed -i 's/^#*PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config
# PID 1 is deliberately not sshd: the fault tests kill the daemon, and
# killing PID 1 would take the container -- and its published port -- with
# it, so a "refused connection" would be indistinguishable from a vanished
# endpoint. sshd is started beside it by the harness.
CMD ["sleep", "infinity"]
"""


def docker_command(*args, timeout):
    """Keep a stuck Docker credential helper inside the command's deadline."""
    step = f"docker {args[0]}"
    if timeout <= 0:
        raise RuntimeError(f"{step} timed out before startup")
    proc = subprocess.Popen(
        ["docker", *args],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # The helper may keep the pipes open after the CLI exits.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # On macOS killpg can report EPERM for an exited group leader.
            # Popen.kill checks for an already terminated child first.
            proc.kill()
        # A writer outside the group can keep the pipes open indefinitely.
        # The timed-out output is discarded. Reap only the child we own.
        proc.stdout.close()
        proc.stderr.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{step} timed out after {timeout:.1f}s (cleanup pending)") from exc
        raise RuntimeError(f"{step} timed out after {timeout:.1f}s") from exc
    if proc.returncode:
        raise RuntimeError(f"{step} failed ({proc.returncode}): {err.strip()[-1000:]}")
    return out.strip()


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        docker_command("info", timeout=15)
        return True
    except (OSError, RuntimeError):
        return False


class DockerSshd:
    """A Debian container running sshd, addressed like LocalSshd."""

    STARTUP_SECONDS = 180
    _SSHD_PID = "/run/sshd.pid"

    def __init__(self, root: Path):
        self.root = root
        self.identity = root / "id"
        self.known_hosts = root / "known_hosts"
        self._name = "runplz-sshd-" + uuid.uuid4().hex
        self._started = False
        self.host = "127.0.0.1"
        self.port = None
        self.target = f"root@{self.host}"

    def start(self) -> "DockerSshd":
        deadline = time.monotonic() + self.STARTUP_SECONDS
        if not self._started:
            if not self.identity.exists():
                _keygen(self.identity)
            context = self.root / "ctx"
            context.mkdir(parents=True, exist_ok=True)
            (context / "Dockerfile").write_text(DOCKERFILE)
            (context / "authorized_keys").write_bytes((self.root / "id.pub").read_bytes())
            self.identity.chmod(0o600)
            docker_command(
                "build", "-t", self._name, str(context), timeout=deadline - time.monotonic()
            )
            docker_command(
                "run",
                "--detach",
                "--rm",
                "--name",
                self._name,
                "--publish",
                "127.0.0.1::22",
                self._name,
                timeout=deadline - time.monotonic(),
            )
            endpoint = docker_command(
                "port", self._name, "22/tcp", timeout=deadline - time.monotonic()
            )
            self.port = int(endpoint.rsplit(":", 1)[1])
            self._started = True
        # Fault tests restart the daemon on the same published port.
        self._sh(
            f"/usr/sbin/sshd -e -o PidFile={self._SSHD_PID}", timeout=deadline - time.monotonic()
        )
        self._await_ready(deadline=deadline)
        return self

    def _sh(self, script: str, *, timeout=15):
        return docker_command("exec", self._name, "sh", "-c", script, timeout=timeout)

    def refuse_connections(self) -> None:
        """Stop accepting connections while keeping the endpoint addressable.

        The container and its published port stay up, so a client gets a
        refusal rather than the endpoint disappearing underneath it.
        """
        self._sh(f"[ -f {self._SSHD_PID} ] && kill $(cat {self._SSHD_PID}) || true")

    def drop_connection(self) -> None:
        """Sever sessions that are already established, not just the listener.

        Same shape as the LocalSshd fix: an in-flight session is a forked child
        of the daemon and outlives it, so killing the listener alone lets a
        running command finish normally.
        """
        self._sh(
            f"[ -f {self._SSHD_PID} ] && pkill -P $(cat {self._SSHD_PID}) || true; "
            f"[ -f {self._SSHD_PID} ] && kill $(cat {self._SSHD_PID}) || true"
        )

    _await_ready = LocalSshd._await_ready
    probe = LocalSshd.probe
    ssh_options = LocalSshd.ssh_options
    ssh_args = LocalSshd.ssh_args

    def stop(self) -> None:
        # A timed out run may have started the container before returning its ID.
        for args in (("rm", "-f", self._name), ("image", "rm", self._name)):
            try:
                docker_command(*args, timeout=10)
            except (OSError, RuntimeError):
                pass
        self._started = False


MODES = ("auto", "local", "docker")


def select_backend(root: Path, mode: str = "auto"):
    """Pick an ssh backend for the requested mode.

    `local` (a real sshd on this machine, no daemon needed), `docker` (a
    Linux container, matching production), or `auto` -- which uses Docker
    only where the local sshd would give the wrong platform, so Linux CI
    keeps the faster path and a Mac gets Linux fidelity when Docker is up.

    The mode is passed in rather than read from the environment here: it is
    one `--e2e-remote` option, parsed once by conftest, so this module and the
    fixture cannot disagree about what was asked for.

    Returns (backend, reason_if_unavailable).
    """
    if mode not in MODES:
        raise ValueError(f"--e2e-remote must be one of {MODES}; got {mode!r}")
    if mode == "local":
        return (LocalSshd(root), None) if find_sshd() else (None, "no sshd binary")
    if mode == "docker":
        if not docker_available():
            return None, "--e2e-remote=docker but no Docker daemon is reachable"
        return DockerSshd(root), None
    local = find_sshd()
    if (not local or platform.system() != "Linux") and docker_available():
        return DockerSshd(root), None
    if local:
        return LocalSshd(root), None
    return None, "neither an sshd binary nor a Docker daemon is available"


def start_backend(root: Path, mode: str):
    """Clean partial starts and fall back only when the caller requested auto."""
    server, reason = select_backend(root, mode)
    if server is None:
        raise RuntimeError(reason)
    try:
        server.start()
    except Exception as exc:
        server.stop()
        if mode != "auto" or not isinstance(server, DockerSshd) or not find_sshd():
            raise
        warnings.warn(
            f"Docker SSH setup failed ({exc}). Using local sshd.", RuntimeWarning, stacklevel=2
        )
        server = LocalSshd(root)
        try:
            server.start()
        except Exception:
            server.stop()
            raise
    return server
