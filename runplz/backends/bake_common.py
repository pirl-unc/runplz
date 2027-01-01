"""Shared SSH builder lifecycle helpers for GCE and EC2 image baking.

No cloud resources are touched on import. Both :mod:`runplz.backends.gcp_bake`
and :mod:`runplz.backends.aws_bake` build on these helpers so builder input
validation, journal storage, bounded output tails, ``0o600`` stage logs,
and endpoint/custom readiness checks behave identically across providers.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from runplz import readiness
from runplz.backends.provisioning import ProvisioningError
from runplz.backends.ssh_common import ssh_cmd_opts

__all__ = [
    "TAIL_BYTES",
    "TAIL_LINES",
    "builder_journal_path",
    "validate_bake_inputs",
    "open_builder_log",
    "capture_stream",
    "run_builder_script",
    "run_builder_checks",
]

TAIL_BYTES = 16 * 1024
TAIL_LINES = 60


def builder_journal_path(token: str, *, namespace: str = "builders") -> Path:
    """Return the local state journal path for an active or interrupted bake."""
    if not re.fullmatch("[a-f0-9]{32}", token):
        raise ValueError("Expected a builder launch ID")
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return root / "runplz" / namespace / (token + ".json")


def validate_bake_inputs(
    *,
    setup: str,
    imports: Any,
    lifetime: int,
    profile: Optional[readiness.Profile],
    metadata_check: Optional[str],
    return_path_check: Optional[str],
) -> tuple[dict[str, Optional[str]], tuple[str, ...]]:
    """Validate builder script, imports, lifetime bounds, and readiness profile checks."""
    if (
        type(lifetime) is not int
        or not 30 <= lifetime <= 120 * 86400
        or not isinstance(setup, str)
        or not setup.strip()
        or isinstance(imports, str)
    ):
        raise ValueError("Check setup, imports and 30s–120d builder lifetime")
    normalized_imports = tuple(imports)
    if not all(
        isinstance(m, str) and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", m)
        for m in normalized_imports
    ):
        raise ValueError("Expected valid dotted Python module names in imports")
    if profile is not None and not isinstance(profile, readiness.Profile):
        raise ValueError("Expected a readiness.Profile")
    checks = dict(metadata=metadata_check, return_path=return_path_check)
    for key, script in checks.items():
        required = bool(profile and getattr(profile, key))
        if (
            script is not None
            and (not required or not isinstance(script, str) or not script.strip())
        ) or (required and script is None):
            raise ValueError(f"Supply {key}_check exactly when required by the output profile")
    return checks, normalized_imports


def open_builder_log(stack: ExitStack, log_path: Path | str | None):
    """Open an exclusive ``0o600`` local stage log without clobbering or following symlinks."""
    if log_path is None:
        return None
    return stack.enter_context(
        open(
            Path(log_path).expanduser(),
            "xb",
            opener=lambda p, flags: os.open(p, flags, 0o600),
        )
    )


@contextmanager
def capture_stream(tail: bytearray, log: Any):
    """Drain output while subprocess.run sends stdin and enforces the timeout."""
    io_error = None
    stopped = threading.Event()

    def drain(reader):
        nonlocal io_error
        try:
            with reader:
                # Bound bytes before lines. A progress line can be arbitrarily long.
                while chunk := reader.read1(TAIL_BYTES):
                    if stopped.is_set():
                        return
                    tail.extend(chunk)
                    del tail[:-TAIL_BYTES]
                    if log is not None:
                        log.write(chunk)
                        log.flush()
        except OSError as exc:
            io_error = exc

    read, write = os.pipe()
    stream = threading.Thread(target=drain, args=(os.fdopen(read, "rb"),), daemon=True)
    try:
        with os.fdopen(write, "wb") as writer:
            stream.start()
            yield writer
    finally:
        # An orphaned SSH proxy can hold a copy of stderr after a timeout.
        if stream.ident is not None:
            stream.join(timeout=2)
            stopped.set()
    if stream.is_alive():
        raise OSError("Builder output did not close")
    if io_error:
        raise io_error


def run_builder_script(
    connection: tuple[str, Any],
    script: str,
    timeout: int,
    label: str,
    log: Any = None,
) -> None:
    """Execute ``script`` over SSH stdin with a bounded failure tail and optional log."""
    target, opts = connection
    # Only the command's output is captured. Pass scripts over stdin as before.
    cmd = ["ssh", *ssh_cmd_opts(opts), "-o", "BatchMode=yes", target, "bash -euo pipefail -s"]
    tail = bytearray()
    try:
        with capture_stream(tail, log) as writer:
            subprocess.run(
                cmd,
                input=script.encode(),
                stdout=writer,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
            )
        return
    except subprocess.CalledProcessError as exc:
        reason = f"failed with exit code {exc.returncode}"
    except subprocess.TimeoutExpired:
        reason = f"timed out after {timeout}s"
    except OSError as exc:
        reason = f"I/O failed ({exc})"
    except subprocess.SubprocessError:
        reason = "could not run SSH"
    lines = tail.decode("utf-8", errors="replace").splitlines()[-TAIL_LINES:]
    detail = "\n" + "\n".join(lines) if lines else ""
    raise ProvisioningError(f"Builder {label} {reason}{detail}") from None


def run_builder_checks(
    profile: Optional[readiness.Profile],
    python: str,
    checks: dict[str, Optional[str]],
    execute: Callable[[str, str], None],
) -> tuple[tuple[str, bool], ...]:
    """Run HTTPS endpoint probes and custom metadata/return-path check scripts."""
    result: list[tuple[str, bool]] = []
    if profile and profile.endpoints:
        endpoints = [asdict(e) for e in profile.endpoints]
        execute(
            f"""{python} -I - <<'PY'
from runplz.readiness import Endpoint, probe_endpoint
for endpoint in {endpoints!r}:
    recorded = probe_endpoint(Endpoint(**endpoint), timeout=5)
    if not recorded.get("http") or not all(recorded.values()):
        raise SystemExit(1)
PY
""",
            "endpoint checks",
        )
        result.extend(
            (f"{i}.{k}", True)
            for i in range(len(endpoints))
            for k in ("dns", "route", "tls", "http")
        )
    for key, script in checks.items():
        if script is not None:
            execute(script, key)
            result.append((key, True))
    return tuple(result)
