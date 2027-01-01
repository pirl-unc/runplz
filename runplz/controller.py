"""Backend-agnostic detached remote controller launcher (#522).

Launches a long-running controller/driver workload (typically a small CPU VM
or container) on any supported backend, streaming combined stdout/stderr and
structured ``status.json`` heartbeats to durable object storage (``gs://``,
``s3://``, ``r2://``, ``file://``, ``memory://``) so multi-day orchestrations
continue safely after the submitter closes their laptop.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TextIO, Union

from runplz import storage
from runplz.backends import registry
from runplz.backends.worker_plan import plan_worker
from runplz.config import BACKEND_CONFIG_ATTRS
from runplz.image import Image
from runplz.metrics import atomic_write_json
from runplz.runs import ManifestNotFound, reattach

__all__ = [
    "CONTROLLER_LOG_FILENAME",
    "CONTROLLER_STATUS_FILENAME",
    "CONTROLLER_HANDLE_RELPATH",
    "DEFAULT_CONTROLLER_IMAGE",
    "DEFAULT_CONTROLLER_RUNTIME_SECONDS",
    "ControllerSpec",
    "ControllerHandle",
    "sync_controller_artifacts",
    "run_controller_command",
    "plan_controller",
    "launch_controller",
]

CONTROLLER_LOG_FILENAME = "controller.log"
CONTROLLER_STATUS_FILENAME = "status.json"
CONTROLLER_HANDLE_RELPATH = ".runplz/controller.json"
DEFAULT_CONTROLLER_IMAGE = "python:3.11-slim"
DEFAULT_CONTROLLER_RUNTIME_SECONDS = 7 * 24 * 3600

_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$")
_VALID_ON_FINISH = ("delete", "stop", "leave")
_TERMINAL_STATES = frozenset(
    {"succeeded", "failed", "preempted", "timed_out", "stopped", "deleted"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_pairs(
    raw: Any, *, label: str, str_values: bool = False
) -> tuple[tuple[str, Any], ...]:
    if raw is None:
        return ()
    items = raw.items() if isinstance(raw, Mapping) else raw
    out: list[tuple[str, Any]] = []
    for pair in items:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{label} entries must be (key, value) pairs")
        key, val = pair
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{label} keys must be non-empty strings; got {key!r}")
        if str_values and not isinstance(val, str):
            raise ValueError(f"{label}[{key!r}] must be a string; got {type(val).__name__}")
        out.append((key, val))
    return tuple(out)


@dataclass(frozen=True)
class ControllerSpec:
    """Specification for a detached, backend-agnostic controller workload (#522).

    Supply either ``command`` (a shell-free argv sequence executed by
    :func:`run_controller_command` with durable log/status streaming) or
    ``function`` (an existing ``@app.function``).
    """

    name: str
    command: tuple[str, ...] = ()
    function: Optional[Any] = None
    args: tuple[Any, ...] = ()
    kwargs: tuple[tuple[str, Any], ...] = ()
    image: Optional[Image] = None
    min_cpu: float = 2.0
    min_memory: float = 8.0
    min_disk: Optional[float] = None
    max_runtime_seconds: int = DEFAULT_CONTROLLER_RUNTIME_SECONDS
    log_uri: Optional[str] = None
    log_sync_interval_seconds: float = 30.0
    env: tuple[tuple[str, str], ...] = ()
    secrets: tuple[str, ...] = ()
    outputs: Any = None
    volumes: tuple[tuple[str, Any], ...] = ()
    on_finish: str = "delete"
    stage_repo: bool = False
    dry_run: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise ValueError(
                "ControllerSpec.name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,62}; "
                f"got {self.name!r}."
            )
        if isinstance(self.command, str):
            raise ValueError(
                "ControllerSpec.command must be an argv sequence of strings, not a bare string."
            )
        normalized_cmd = tuple(self.command)
        if any(not isinstance(part, str) or not part for part in normalized_cmd):
            raise ValueError("ControllerSpec.command entries must be non-empty strings.")
        object.__setattr__(self, "command", normalized_cmd)

        has_cmd = bool(normalized_cmd)
        has_fn = self.function is not None
        if has_cmd == has_fn:
            raise ValueError("ControllerSpec requires exactly one of command= or function=.")
        if has_fn:
            from runplz.app import Function

            if not isinstance(self.function, Function):
                raise ValueError("ControllerSpec.function must be a runplz.Function instance.")

        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(
            self, "kwargs", _normalize_pairs(self.kwargs, label="ControllerSpec.kwargs")
        )
        object.__setattr__(
            self, "env", _normalize_pairs(self.env, label="ControllerSpec.env", str_values=True)
        )
        object.__setattr__(
            self, "volumes", _normalize_pairs(self.volumes, label="ControllerSpec.volumes")
        )
        if isinstance(self.secrets, str):
            raise ValueError("ControllerSpec.secrets must be a sequence of secret names.")
        norm_secrets = tuple(self.secrets)
        if any(not isinstance(s, str) or not s.strip() for s in norm_secrets):
            raise ValueError("ControllerSpec.secrets entries must be non-empty strings.")
        object.__setattr__(self, "secrets", norm_secrets)

        if self.image is not None and not isinstance(self.image, Image):
            raise ValueError("ControllerSpec.image must be a runplz.Image or None.")
        for fname in ("min_cpu", "min_memory", "log_sync_interval_seconds"):
            val = getattr(self, fname)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(
                    f"ControllerSpec.{fname} must be a positive finite number; got {val!r}."
                )
        if self.min_disk is not None and (
            isinstance(self.min_disk, bool)
            or not isinstance(self.min_disk, (int, float))
            or not math.isfinite(self.min_disk)
            or self.min_disk <= 0
        ):
            raise ValueError(
                f"ControllerSpec.min_disk must be a positive number or None; got {self.min_disk!r}."
            )
        if (
            isinstance(self.max_runtime_seconds, bool)
            or not isinstance(self.max_runtime_seconds, int)
            or self.max_runtime_seconds <= 0
        ):
            raise ValueError(
                f"ControllerSpec.max_runtime_seconds must be a positive int; "
                f"got {self.max_runtime_seconds!r}."
            )
        if self.log_uri is not None:
            if not isinstance(self.log_uri, str) or not self.log_uri.strip():
                raise ValueError("ControllerSpec.log_uri must be a non-empty storage URI or None.")
            storage.ref(self.log_uri)
        if self.on_finish not in _VALID_ON_FINISH:
            raise ValueError(
                f"ControllerSpec.on_finish must be one of {_VALID_ON_FINISH}; "
                f"got {self.on_finish!r}."
            )
        if not isinstance(self.stage_repo, bool):
            raise ValueError("ControllerSpec.stage_repo must be a bool.")
        if not isinstance(self.dry_run, bool):
            raise ValueError("ControllerSpec.dry_run must be a bool.")

    def kwargs_dict(self) -> dict[str, Any]:
        return dict(self.kwargs)

    def env_dict(self) -> dict[str, str]:
        return dict(self.env)

    def volumes_dict(self) -> dict[str, Any]:
        return dict(self.volumes)


def sync_controller_artifacts(
    log_path: Optional[Path],
    status_payload: dict[str, Any],
    log_uri: Optional[str],
    *,
    status_path: Optional[Path] = None,
    strict: bool = False,
) -> bool:
    """Persist ``status.json`` locally and upload ``controller.log``/``status.json``."""
    if status_path is not None:
        atomic_write_json(status_path, status_payload)
    if not log_uri:
        return True
    try:
        from runplz.storage.registry import resolve_provider

        base = storage.ref(log_uri)
        provider, profile = resolve_provider(base)
        if log_path is not None and log_path.is_file():
            provider.put(
                base.join(CONTROLLER_LOG_FILENAME),
                log_path.read_bytes(),
                overwrite=True,
                profile=profile,
            )
        encoded = (json.dumps(status_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        provider.put(
            base.join(CONTROLLER_STATUS_FILENAME),
            encoded,
            overwrite=True,
            profile=profile,
        )
        return True
    except Exception as exc:
        if strict:
            raise
        print(
            f"[runplz controller] warning: failed syncing controller artifacts to {log_uri}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False


def run_controller_command(
    command: Sequence[str],
    *,
    name: str,
    log_uri: Optional[str] = None,
    sync_interval_seconds: float = 30.0,
    out_dir: Optional[Union[str, Path]] = None,
    extra_env: Optional[Mapping[str, str]] = None,
    cwd: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Execute ``command`` while streaming stdout/stderr and heartbeats to ``log_uri``.

    Runs inside the remote controller worker (or directly for local testing).
    Tees combined output to both ``sys.stdout`` and ``<out_dir>/controller.log``,
    periodically syncs ``controller.log`` and ``status.json`` to ``log_uri``,
    forwards ``SIGTERM`` to the child, and always performs a final status/log
    upload on exit. Raises :class:`RuntimeError` if the child exits non-zero.
    """
    argv = list(command)
    if not argv:
        raise ValueError("run_controller_command requires a non-empty command sequence")
    base_out = Path(out_dir or os.environ.get("RUNPLZ_OUT") or ".").resolve()
    base_out.mkdir(parents=True, exist_ok=True)
    log_path = base_out / CONTROLLER_LOG_FILENAME
    status_path = base_out / CONTROLLER_STATUS_FILENAME

    started_at = _utc_now_iso()
    start_mono = time.monotonic()
    state_lock = threading.Lock()
    stop_sync = threading.Event()
    terminated_by_signal = threading.Event()
    stats: dict[str, Any] = {
        "name": name,
        "command": argv,
        "state": "running",
        "exit_code": None,
        "pid": None,
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
        "elapsed_seconds": 0.0,
        "lines_written": 0,
        "bytes_written": 0,
    }

    def snapshot() -> dict[str, Any]:
        with state_lock:
            snap = dict(stats)
            snap["updated_at"] = _utc_now_iso()
            snap["elapsed_seconds"] = round(time.monotonic() - start_mono, 3)
            return snap

    child_env = dict(os.environ)
    child_env["RUNPLZ_CONTROLLER_NAME"] = name
    if log_uri:
        child_env["RUNPLZ_CONTROLLER_LOG_URI"] = log_uri
    if extra_env:
        child_env.update(extra_env)

    proc: Optional[subprocess.Popen[str]] = None
    prev_sigterm: Any = None
    installed_sigterm = False

    def _handle_sigterm(_signum, _frame):
        terminated_by_signal.set()
        with state_lock:
            stats["state"] = "stopping"
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    if threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    def _sync_loop() -> None:
        while not stop_sync.wait(sync_interval_seconds):
            sync_controller_artifacts(log_path, snapshot(), log_uri, status_path=status_path)

    sync_thread = threading.Thread(
        target=_sync_loop,
        name=f"runplz-controller-sync-{name}",
        daemon=True,
    )

    rc = 1
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=child_env,
                cwd=str(cwd) if cwd is not None else None,
            )
            with state_lock:
                stats["pid"] = proc.pid
            sync_controller_artifacts(log_path, snapshot(), log_uri, status_path=status_path)
            sync_thread.start()

            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
                with state_lock:
                    stats["lines_written"] += 1
                    stats["bytes_written"] += len(line.encode("utf-8"))
            rc = proc.wait()
    finally:
        stop_sync.set()
        if sync_thread.is_alive():
            sync_thread.join(timeout=5.0)
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)
        finished_at = _utc_now_iso()
        with state_lock:
            stats["exit_code"] = rc
            stats["finished_at"] = finished_at
            stats["updated_at"] = finished_at
            stats["elapsed_seconds"] = round(time.monotonic() - start_mono, 3)
            if terminated_by_signal.is_set() and rc != 0:
                stats["state"] = "stopped"
            elif rc == 0:
                stats["state"] = "succeeded"
            else:
                stats["state"] = "failed"
            final_payload = dict(stats)
        sync_controller_artifacts(log_path, final_payload, log_uri, status_path=status_path)

    if rc != 0:
        raise RuntimeError(f"Controller {name!r} exited with code {rc}")
    return final_payload


@dataclass
class ControllerHandle:
    """Persistent handle for inspecting, tailing, waiting on, or stopping a remote controller."""

    name: str
    backend: str
    outputs_dir: Path
    run_id: Optional[str] = None
    log_uri: Optional[str] = None
    detached: bool = True
    launch_info: dict[str, Any] = field(default_factory=dict)
    launched_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        self.outputs_dir = Path(self.outputs_dir).resolve()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "name": self.name,
            "backend": self.backend,
            "outputs_dir": str(self.outputs_dir),
            "run_id": self.run_id,
            "log_uri": self.log_uri,
            "detached": self.detached,
            "launch_info": self.launch_info,
            "launched_at": self.launched_at,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ControllerHandle":
        if not isinstance(data, Mapping) or not data.get("name") or not data.get("backend"):
            raise ValueError("Invalid controller handle record")
        return cls(
            name=str(data["name"]),
            backend=str(data["backend"]),
            outputs_dir=Path(str(data["outputs_dir"])),
            run_id=data.get("run_id"),
            log_uri=data.get("log_uri"),
            detached=bool(data.get("detached", True)),
            launch_info=dict(data.get("launch_info") or {}),
            launched_at=str(data.get("launched_at") or _utc_now_iso()),
        )

    @classmethod
    def from_json(cls, raw: str) -> "ControllerHandle":
        return cls.from_dict(json.loads(raw))

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        target = (
            Path(path).resolve()
            if path is not None
            else self.outputs_dir / CONTROLLER_HANDLE_RELPATH
        )
        atomic_write_json(target, self.to_dict())
        return target

    @classmethod
    def load(cls, outputs_dir: Union[str, Path]) -> "ControllerHandle":
        out = Path(outputs_dir).resolve()
        handle_path = out / CONTROLLER_HANDLE_RELPATH
        if not handle_path.is_file():
            raise ManifestNotFound(
                f"No controller handle at {handle_path}. Launch with launch_controller() first."
            )
        return cls.from_json(handle_path.read_text(encoding="utf-8"))

    def read_remote_status(self) -> Optional[dict[str, Any]]:
        """Read ``status.json`` from durable ``log_uri`` (or local fallback) if present."""
        if self.log_uri:
            try:
                from runplz.storage.registry import resolve_provider

                ref = storage.ref(self.log_uri).join(CONTROLLER_STATUS_FILENAME)
                provider, profile = resolve_provider(ref)
                with provider.open_read(ref, profile=profile) as stream:
                    payload = json.load(stream)
                if isinstance(payload, dict):
                    return payload
            except Exception:
                pass
        local_status = self.outputs_dir / CONTROLLER_STATUS_FILENAME
        if local_status.is_file():
            try:
                payload = json.loads(local_status.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    return payload
            except (OSError, ValueError):
                pass
        return None

    def status(self) -> dict[str, Any]:
        """Combine live backend run status with durable ``log_uri/status.json``."""
        backend_status: Optional[dict[str, Any]] = None
        try:
            backend_status = reattach(self.outputs_dir).poll()
        except (ManifestNotFound, RuntimeError, OSError, ValueError):
            backend_status = None

        remote_status = self.read_remote_status()
        state = "unknown"
        exit_code: Optional[int] = None
        detail = ""

        remote_state = (
            str(remote_status.get("state")).lower()
            if isinstance(remote_status, dict) and remote_status.get("state")
            else None
        )
        live_state = (
            str(backend_status.get("state")).lower()
            if isinstance(backend_status, dict) and backend_status.get("state")
            else None
        )

        if remote_state in _TERMINAL_STATES:
            state = remote_state
            raw_rc = remote_status.get("exit_code") if remote_status else None
            exit_code = raw_rc if type(raw_rc) is int else None
            detail = f"controller status from {self.log_uri or self.outputs_dir}"
        elif live_state and live_state != "unknown":
            state = live_state
            raw_rc = backend_status.get("exit_code") if backend_status else None
            exit_code = raw_rc if type(raw_rc) is int else None
            detail = str((backend_status or {}).get("detail") or "")
        elif remote_state:
            state = remote_state
            raw_rc = remote_status.get("exit_code") if remote_status else None
            exit_code = raw_rc if type(raw_rc) is int else None
            detail = f"controller status from {self.log_uri or self.outputs_dir}"

        return {
            "name": self.name,
            "backend": self.backend,
            "run_id": self.run_id or (backend_status or {}).get("run_id"),
            "outputs_dir": str(self.outputs_dir),
            "log_uri": self.log_uri,
            "state": state,
            "terminal": state in _TERMINAL_STATES,
            "exit_code": exit_code,
            "detail": detail,
            "backend_status": backend_status,
            "remote_status": remote_status,
        }

    def read_log(self, *, tail_lines: Optional[int] = None) -> str:
        """Read the controller log from durable ``log_uri`` (falling back to local output dir)."""
        text: Optional[str] = None
        if self.log_uri:
            try:
                from runplz.storage.registry import resolve_provider

                ref = storage.ref(self.log_uri).join(CONTROLLER_LOG_FILENAME)
                provider, profile = resolve_provider(ref)
                with provider.open_read(ref, profile=profile) as stream:
                    text = stream.read().decode("utf-8", errors="replace")
            except Exception:
                text = None
        if text is None:
            local_log = self.outputs_dir / CONTROLLER_LOG_FILENAME
            if local_log.is_file():
                text = local_log.read_text(encoding="utf-8", errors="replace")
            else:
                return ""
        if tail_lines is not None:
            if tail_lines <= 0:
                return ""
            lines = text.splitlines(keepends=True)
            return "".join(lines[-tail_lines:])
        return text

    def tail(
        self,
        *,
        lines: int = 50,
        follow: bool = False,
        poll_interval_s: float = 2.0,
        stream: Optional[TextIO] = None,
    ) -> int:
        """Print or follow the controller log from ``log_uri`` or backend SSH tail."""
        out_stream = stream or sys.stdout
        if self.log_uri or (self.outputs_dir / CONTROLLER_LOG_FILENAME).is_file():
            initial = self.read_log(tail_lines=lines)
            if initial:
                out_stream.write(initial)
                out_stream.flush()
            if not follow:
                return 0
            seen_bytes = len(self.read_log().encode("utf-8"))
            while True:
                info = self.status()
                full = self.read_log().encode("utf-8")
                if len(full) > seen_bytes:
                    chunk = full[seen_bytes:].decode("utf-8", errors="replace")
                    out_stream.write(chunk)
                    out_stream.flush()
                    seen_bytes = len(full)
                if info["terminal"]:
                    return 0
                time.sleep(poll_interval_s)
        from runplz import runs

        return runs.tail(
            outputs_dir=self.outputs_dir,
            host_override=None,
            run_id_override=None,
            lines=lines,
            follow=follow,
        )

    def kill(self, *, timeout_s: int = 10) -> int:
        """Stop the remote controller via its underlying detached run handle."""
        return reattach(self.outputs_dir).kill(timeout_s=timeout_s)

    def wait(
        self,
        *,
        poll_interval_s: float = 15.0,
        timeout_s: Optional[float] = None,
        raise_on_error: bool = True,
    ) -> dict[str, Any]:
        """Poll :meth:`status` until the controller reaches a terminal state."""
        if poll_interval_s < 0:
            raise ValueError("poll_interval_s must be non-negative")
        if timeout_s is not None and timeout_s < 0:
            raise ValueError("timeout_s must be non-negative or None")
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
        while True:
            info = self.status()
            if info["terminal"]:
                if raise_on_error and info["state"] != "succeeded":
                    raise RuntimeError(
                        f"Controller {self.name!r} ended in state={info['state']!r} "
                        f"(exit_code={info['exit_code']}): {info['detail']}"
                    )
                return info
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out after {timeout_s}s waiting for controller "
                        f"{self.name!r} (state={info['state']!r})"
                    )
                time.sleep(min(poll_interval_s, remaining))
            else:
                time.sleep(poll_interval_s)


def _resolve_controller_backend(app: Any, backend: Optional[str]) -> str:
    chosen = backend or getattr(app, "_backend", None)
    if not chosen:
        raise ValueError(
            "Specify backend=... or call app.bind(...) before launching or planning a controller."
        )
    registry.get(chosen)
    return chosen


def _effective_min_disk(spec: ControllerSpec, backend: str) -> Optional[float]:
    if spec.min_disk is not None:
        return spec.min_disk
    if backend in ("gcp", "aws"):
        return 40.0
    return None


def _adapt_backend_config(
    app: Any,
    backend: str,
    spec: ControllerSpec,
    *,
    detached: bool,
    dry_run: bool,
) -> dict[str, Any]:
    """Clone ``app``'s backend configs with controller runtime/detach/finish settings applied."""
    configs = {attr: getattr(app, attr, None) for attr in BACKEND_CONFIG_ATTRS.values()}
    attr = BACKEND_CONFIG_ATTRS.get(backend)
    if not attr:
        return configs
    cfg = configs.get(attr)
    if cfg is None:
        from runplz.config import BACKEND_CONFIG_TYPES

        if backend in ("gcp", "aws"):
            raise ValueError(
                f"backend={backend!r} requires App(..., {attr}=...) before launching a controller."
            )
        cfg = BACKEND_CONFIG_TYPES[backend]()
    valid_fields = {f.name for f in dataclasses.fields(cfg)}
    updates: dict[str, Any] = {}
    if "detach" in valid_fields:
        updates["detach"] = detached
    if "dry_run" in valid_fields:
        updates["dry_run"] = dry_run or bool(getattr(cfg, "dry_run", False))
    if "max_runtime_seconds" in valid_fields:
        if not (backend == "gcp" and detached and spec.on_finish == "leave"):
            updates["max_runtime_seconds"] = spec.max_runtime_seconds
    if "on_finish" in valid_fields:
        if backend == "ssh":
            updates["on_finish"] = "leave"
        elif backend == "colab":
            updates["on_finish"] = "stop" if spec.on_finish == "delete" else spec.on_finish
        elif backend == "cloudflare":
            updates["on_finish"] = "destroy" if spec.on_finish == "delete" else "sleep"
        else:
            updates["on_finish"] = spec.on_finish
    if (
        "discard_outputs" in valid_fields
        and detached
        and spec.on_finish == "delete"
        and spec.outputs is None
        and spec.log_uri is not None
    ):
        updates["discard_outputs"] = True
    if updates:
        configs[attr] = replace(cfg, **updates)
    return configs


def _write_command_entry_script(directory: Path, filename: str) -> Path:
    entry = directory / filename
    entry.write_text(
        '"""Generated runplz remote controller entrypoint."""\n\n'
        "from runplz.controller import run_controller_command\n\n\n"
        "def run_controller(command, name, log_uri=None, sync_interval_seconds=30.0):\n"
        "    return run_controller_command(\n"
        "        command,\n"
        "        name=name,\n"
        "        log_uri=log_uri,\n"
        "        sync_interval_seconds=sync_interval_seconds,\n"
        "    )\n",
        encoding="utf-8",
    )
    return entry


def _load_entry_function(entry_path: Path) -> Any:
    mod_name = f"_runplz_ctrl_entry_{uuid.uuid4().hex[:12]}"
    module = types.ModuleType(mod_name)
    module.__file__ = str(entry_path)
    code = compile(entry_path.read_text(encoding="utf-8"), str(entry_path), "exec")
    exec(code, module.__dict__)
    return module.run_controller


def _prepare_controller_dispatch(
    app: Any,
    spec: ControllerSpec,
    *,
    backend: str,
    outputs_dir: Path,
    dry_run: bool,
):
    """Build an isolated controller ``App``, ``Function``, call args, and cleanup callback."""
    from runplz.app import App

    backend_spec = registry.get(backend)
    detached = backend_spec.accepts_detach
    configs = _adapt_backend_config(app, backend, spec, detached=detached, dry_run=dry_run)
    ctrl_app = App(
        f"{app.name}-ctrl-{spec.name}",
        placement_policy=getattr(app, "placement_policy", None),
        stockout_ledger=getattr(app, "stockout_ledger", None),
        **configs,
    )

    cleanup_paths: list[Path] = []
    min_disk = _effective_min_disk(spec, backend)
    env = spec.env_dict()
    env.setdefault("RUNPLZ_CONTROLLER_NAME", spec.name)
    if spec.log_uri:
        env.setdefault("RUNPLZ_CONTROLLER_LOG_URI", spec.log_uri)

    if spec.function is not None:
        base_fn = spec.function
        merged_env = {**base_fn.env, **env}
        merged_volumes = {**base_fn.volumes, **spec.volumes_dict()}
        merged_secrets = tuple(dict.fromkeys((*base_fn.secrets, *spec.secrets)))
        ctrl_fn = base_fn.with_options(
            image=spec.image or base_fn.image,
            min_cpu=spec.min_cpu,
            min_memory=spec.min_memory,
            min_disk=min_disk,
            timeout=spec.max_runtime_seconds,
            env=merged_env,
            secrets=merged_secrets,
            volumes=merged_volumes,
            outputs=spec.outputs if spec.outputs is not None else base_fn.outputs,
        )
        ctrl_fn.app = ctrl_app
        ctrl_app.functions[ctrl_fn.name] = ctrl_fn
        repo_root = app.repo_root or Path(base_fn.module_file).resolve().parent
        call_args = list(spec.args)
        call_kwargs = spec.kwargs_dict()
    else:
        if spec.stage_repo:
            repo_root = app.repo_root or Path.cwd().resolve()
            entry_file = _write_command_entry_script(
                repo_root, f"runplz_controller_{uuid.uuid4().hex[:8]}.py"
            )
            cleanup_paths.append(entry_file)
        else:
            staging_dir = Path(tempfile.mkdtemp(prefix="runplz-controller-")).resolve()
            entry_file = _write_command_entry_script(staging_dir, "runplz_controller_entry.py")
            repo_root = staging_dir
            cleanup_paths.append(staging_dir)

        runner_callable = _load_entry_function(entry_file)
        ctrl_image = spec.image or Image.from_registry(DEFAULT_CONTROLLER_IMAGE)
        ctrl_fn = ctrl_app.function(
            image=ctrl_image,
            min_cpu=spec.min_cpu,
            min_memory=spec.min_memory,
            min_disk=min_disk,
            timeout=spec.max_runtime_seconds,
            env=env,
            secrets=spec.secrets,
            volumes=spec.volumes_dict(),
            outputs=spec.outputs,
        )(runner_callable)
        call_args = [list(spec.command), spec.name]
        call_kwargs = {
            "log_uri": spec.log_uri,
            "sync_interval_seconds": spec.log_sync_interval_seconds,
        }

    bind_kwargs: dict[str, Any] = {
        "outputs_dir": str(outputs_dir),
        "repo_root": repo_root,
    }
    if backend_spec.accepts_detach:
        bind_kwargs["detach"] = detached
    if backend_spec.accepts_host:
        host = (getattr(app, "_backend_kwargs", None) or {}).get("host")
        if host is None and backend == "slurm" and getattr(app, "slurm_config", None) is not None:
            host = app.slurm_config.host
        bind_kwargs["host"] = host
    if backend_spec.accepts_instance:
        bind_kwargs["instance"] = (getattr(app, "_backend_kwargs", None) or {}).get("instance")
    ctrl_app.bind(backend, **bind_kwargs)

    def cleanup() -> None:
        for path in cleanup_paths:
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists():
                    path.unlink(missing_ok=True)
            except OSError:
                pass

    return ctrl_app, ctrl_fn, call_args, call_kwargs, detached, cleanup


def plan_controller(
    app: Any,
    spec: ControllerSpec,
    *,
    backend: Optional[str] = None,
) -> dict[str, Any]:
    """Build an offline placement/lifecycle plan for launching ``spec`` on ``backend``."""
    if not isinstance(spec, ControllerSpec):
        raise ValueError("Expected a ControllerSpec")
    chosen = _resolve_controller_backend(app, backend)
    dummy_out = Path(tempfile.gettempdir()) / f"runplz-controller-plan-{spec.name}"
    _, ctrl_fn, _, _, detached, cleanup = _prepare_controller_dispatch(
        app,
        spec,
        backend=chosen,
        outputs_dir=dummy_out,
        dry_run=True,
    )
    try:
        worker = plan_worker(
            ctrl_fn, chosen, detach=detached if registry.get(chosen).accepts_detach else None
        )
    finally:
        cleanup()
    return {
        "controller_name": spec.name,
        "backend": chosen,
        "detached": detached,
        "log_uri": spec.log_uri,
        "min_cpu": spec.min_cpu,
        "min_memory": spec.min_memory,
        "min_disk": _effective_min_disk(spec, chosen),
        "max_runtime_seconds": spec.max_runtime_seconds,
        "on_finish": spec.on_finish,
        "worker_plan": worker,
    }


def launch_controller(
    app: Any,
    spec: ControllerSpec,
    *,
    backend: Optional[str] = None,
    outputs_dir: Optional[Union[str, Path]] = None,
    dry_run: Optional[bool] = None,
) -> ControllerHandle:
    """Launch ``spec`` as a detached remote controller and return its :class:`ControllerHandle`."""
    if not isinstance(spec, ControllerSpec):
        raise ValueError("Expected a ControllerSpec")
    chosen = _resolve_controller_backend(app, backend)
    effective_dry_run = spec.dry_run if dry_run is None else bool(dry_run)
    if outputs_dir is not None:
        resolved_out = Path(outputs_dir).resolve()
    else:
        base_root = app.repo_root or Path.cwd()
        resolved_out = (Path(base_root) / f".runplz-controllers/{spec.name}").resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    _, ctrl_fn, call_args, call_kwargs, detached, cleanup = _prepare_controller_dispatch(
        app,
        spec,
        backend=chosen,
        outputs_dir=resolved_out,
        dry_run=effective_dry_run,
    )
    try:
        if spec.log_uri and not effective_dry_run:
            sync_controller_artifacts(
                None,
                {
                    "name": spec.name,
                    "backend": chosen,
                    "state": "launching",
                    "exit_code": None,
                    "launched_at": _utc_now_iso(),
                },
                spec.log_uri,
            )
        result = ctrl_fn.remote(*call_args, **call_kwargs)
    finally:
        cleanup()

    launch_info = dict(result) if isinstance(result, Mapping) else {}
    run_id = launch_info.get("run_id")
    if run_id is None:
        manifest_path = resolved_out / ".runplz" / "run.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict):
                    run_id = manifest.get("run_id")
            except (OSError, ValueError):
                pass

    handle = ControllerHandle(
        name=spec.name,
        backend=chosen,
        outputs_dir=resolved_out,
        run_id=run_id,
        log_uri=spec.log_uri,
        detached=detached,
        launch_info=launch_info,
    )
    if not effective_dry_run:
        handle.save()
    return handle
