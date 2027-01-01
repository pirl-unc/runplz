"""Local-side helpers for the ``runplz tail`` / ``runplz status`` CLI.

Reads the ``run.json`` manifest the orchestrator writes into the local
outputs dir (via ``rsync_down``), pulls out the target host + remote
meta path, and shells to ``ssh`` to fetch ``last.log`` /
``events.ndjson`` / ``heartbeat.ndjson``.

This module owns nothing the dispatch path needs — it's pure consumer
of the data persisted by ``ssh_common`` so the CLI doesn't have to
remember run IDs or reconstruct ssh commands by hand (issue #57).
"""

__all__ = [
    # the four CLI verbs this module implements
    "tail",
    "status",
    "kill",
    "collect",
    # programmatic detached-run handle and re-attachment
    "DetachedRun",
    "reattach",
    # reading the run manifest rsync_down leaves in the local outputs dir
    "find_local_manifest",
    "read_manifest",
    "resolve_target_and_meta",
    "ManifestNotFound",
    "META_FILENAME",
    "KILL_SURVIVED_RC",
]


import dataclasses
import importlib
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Optional, Union

from runplz import receipts
from runplz.backends.ssh_common import (
    DEFAULT_KILL_TIMEOUT_S,
    KILL_SETTLE_S,
    REMOTE_META_DIRNAME,
    REMOTE_RUNS_DIR,
    SshOptions,
    build_kill_command,
    is_safe_run_id,
    parse_kv_block,
    parse_probe_sections,
    read_local_ssh_options,
    remote_shell_path,
    rsync_transport_flags,
    ssh_cmd_opts,
)
from runplz.metrics import format_metrics_summary, read_receipt_metrics

META_FILENAME = "run.json"

# Backends that own dedicated detached-run lifecycle drivers instead of SSH.
_DETACHED_BACKEND_MODULES: dict[str, str] = {
    "modal": "runplz.backends.modal_runs",
    "cloudflare": "runplz.backends.cloudflare_runs",
    "slurm": "runplz.backends.slurm",
    "colab": "runplz.backends.colab",
}


def _detached_backend_module(backend: Optional[str]) -> Optional[Any]:
    module_name = _DETACHED_BACKEND_MODULES.get(backend or "")
    if not module_name:
        return None
    return importlib.import_module(module_name)


def _manifest_backend(outputs_dir: Path) -> Optional[str]:
    manifest_path = outputs_dir / REMOTE_META_DIRNAME / META_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        data = receipts.read(manifest_path)
    except (OSError, ValueError):
        return None
    backend = data.get("backend") if isinstance(data, dict) else None
    return backend if isinstance(backend, str) else None


# `kill` exit code for "signalled, but something is still alive" - distinct
# from 0 (stopped) and from ssh / protocol failures.
KILL_SURVIVED_RC = 3
_STATUS_TIMEOUT_S = 10


class ManifestNotFound(RuntimeError):
    """Raised when no local run manifest can be located."""


def find_local_manifest(outputs_dir: Path) -> Path:
    """Return the path to the most recent ``run.json`` under ``outputs_dir``.

    The orchestrator writes ``<remote_run.out>/.runplz/run.json`` and
    ``rsync_down`` brings that into ``<outputs_dir>/.runplz/run.json``. We
    only ever have *one* such file locally (rsync overwrites on the next
    run), which is fine — the user wants the most-recent run by default.
    """
    p = outputs_dir / REMOTE_META_DIRNAME / META_FILENAME
    if not p.is_file():
        raise ManifestNotFound(
            f"No run manifest at {p}. Has the run started yet? "
            f"`runplz tail`/`status` reads the manifest produced by the most "
            f"recent dispatch into this outputs dir."
        )
    return p


def read_manifest(outputs_dir: Path) -> dict:
    return receipts.read(find_local_manifest(outputs_dir))


def resolve_target_and_meta(
    *,
    outputs_dir: Path,
    host_override: Optional[str],
    run_id_override: Optional[str],
) -> tuple[str, str, dict]:
    """Resolve ``(target, remote_meta_path, manifest_or_none)``.

    Precedence: explicit ``--run-id`` requires an explicit ``--host``
    (otherwise we have no idea where to ssh). Without ``--run-id`` we read
    the local manifest to pick up the host + meta dir from the most-recent
    dispatch.
    """
    if run_id_override:
        if not host_override:
            raise RuntimeError("--run-id requires --host (no manifest lookup possible)")
        if not is_safe_run_id(run_id_override):
            raise RuntimeError(
                f"--run-id {run_id_override!r} is not a valid run id "
                f"(letters, digits, dot, dash, underscore only)"
            )
        meta = f"~/{REMOTE_RUNS_DIR}/{run_id_override}/out/{REMOTE_META_DIRNAME}"
        return (host_override, meta, {})
    manifest = read_manifest(outputs_dir)
    if manifest.get("backend") == "modal" and not host_override:
        raise RuntimeError(
            "For Modal logs/cancellation, use `modal app logs <app-id>` / "
            "`modal app stop <app-id>`. `runplz status` shows the saved app ID; "
            "`runplz collect` downloads its outputs."
        )
    target = host_override or manifest.get("target") or ""
    if not target:
        raise RuntimeError(f"manifest at {outputs_dir} has no target host; pass --host to override")
    meta = (manifest.get("remote_paths") or {}).get("meta")
    if not meta:
        run_id = manifest.get("run_id") or ""
        if not run_id:
            raise RuntimeError("manifest is missing both remote_paths.meta and run_id")
        meta = f"~/{REMOTE_RUNS_DIR}/{run_id}/out/{REMOTE_META_DIRNAME}"
    return (target, meta, manifest)


def _effective_ssh_opts(outputs_dir: Path, overrides: Optional[dict] = None) -> SshOptions:
    """What the dispatch recorded, with any command-line fields laid over it.

    Per field, so pinning one does not silently drop the other.
    """
    opts = _recorded_ssh_opts(outputs_dir)
    if overrides:
        opts = dataclasses.replace(opts, **overrides)
    return opts


def _recorded_ssh_opts(outputs_dir: Path) -> SshOptions:
    """The ssh options the dispatch recorded locally for this run.

    Without these, following a run on a box that needs a port or a key (an
    EC2 instance whose IP didn't exist when you wrote your ssh config) would
    fail to authenticate even though the dispatch itself worked.
    """
    backend = _manifest_backend(outputs_dir)
    if backend == "gcp":
        manifest = read_manifest(outputs_dir)
        if manifest.get("detached") or (manifest.get("gcp") or {}).get("iap_tunnel"):
            from runplz.backends import gcp

            return gcp.launch_ssh_options(outputs_dir)
    elif backend == "aws":
        manifest = read_manifest(outputs_dir)
        if manifest.get("detached"):
            from runplz.backends import aws

            return aws.launch_ssh_options(outputs_dir)
    return read_local_ssh_options(outputs_dir)


def tail(
    *,
    outputs_dir: Path,
    host_override: Optional[str],
    run_id_override: Optional[str],
    lines: int,
    follow: bool,
    ssh_overrides: Optional[dict] = None,
) -> int:
    """Stream the remote ``last.log`` to stdout. Returns ssh's exit code."""
    if not host_override and not run_id_override and not ssh_overrides:
        mod = _detached_backend_module(read_manifest(outputs_dir).get("backend"))
        if mod is not None and hasattr(mod, "tail"):
            return mod.tail(outputs_dir, lines=lines, follow=follow)
    target, meta, manifest = resolve_target_and_meta(
        outputs_dir=outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
    )
    if not host_override and manifest.get("detached"):
        if manifest.get("backend") == "gcp":
            _require_live_gcp(outputs_dir)
        elif manifest.get("backend") == "aws":
            _require_live_aws(outputs_dir)
    log_path = remote_shell_path(f"{meta}/last.log")
    flags = "-F" if follow else f"-n {int(lines)}"
    remote_cmd = f'tail {flags} "{log_path}"'
    cmd = [
        "ssh",
        *ssh_cmd_opts(_effective_ssh_opts(outputs_dir, ssh_overrides)),
        target,
        remote_cmd,
    ]
    return subprocess.run(cmd).returncode


def status(
    *,
    outputs_dir: Path,
    host_override: Optional[str],
    run_id_override: Optional[str],
    ssh_overrides: Optional[dict] = None,
) -> int:
    """Print a one-screen summary of the most recent run's state."""
    if not host_override and not run_id_override and not ssh_overrides:
        manifest_local = read_manifest(outputs_dir)
        backend_name = manifest_local.get("backend")
        if backend_name == "local" or (
            backend_name == "modal"
            and not manifest_local.get("call_id")
            and not manifest_local.get("app_id")
        ):
            print(f"backend: {backend_name}")
            if manifest_local.get("function"):
                print(f"function: {manifest_local['function']}")
            summary = format_metrics_summary(read_receipt_metrics(outputs_dir))
            if summary:
                print(f"metrics: {summary}")
            return 0
        if backend_name in ("gcp", "aws") and manifest_local.get("detached"):
            mod = importlib.import_module(f"runplz.backends.{backend_name}")
            return mod.status(outputs_dir)
        mod = _detached_backend_module(backend_name)
        if mod is not None and hasattr(mod, "status"):
            return mod.status(outputs_dir)
    target, meta, manifest = resolve_target_and_meta(
        outputs_dir=outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
    )
    # One ssh round-trip pulls the causally authoritative run event, output
    # sync state, last heartbeat, and event count. Output salvage necessarily
    # happens after the run ends; treating its audit event as the run's state
    # hid every real outcome behind `rsync_down_start` (issue #163).
    remote_cmd = _status_probe_command(meta)
    ssh_opts = SshOptions.coerce(_effective_ssh_opts(outputs_dir, ssh_overrides))
    cmd = [
        "ssh",
        *ssh_cmd_opts(ssh_opts),
        target,
        remote_cmd,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=_STATUS_TIMEOUT_S)
        rc, error = r.returncode, r.stderr
        sections = parse_probe_sections(r.stdout) if rc == 0 else {}
    except (subprocess.TimeoutExpired, OSError) as exc:
        rc, error, sections = 2, str(exc), {}
    if rc != 0:
        print(f"ssh to {target} failed (rc={rc})")
        if error:
            print(error.strip())
        snapshot = _local_status_snapshot(
            outputs_dir, target, meta, run_id_override, ssh_port=ssh_opts.port
        )
        if snapshot is None:
            return rc
        manifest, sections = snapshot
        print("source: local snapshot (remote unavailable; not live status)")
    if "EVENTS" in sections:
        sections.update(_status_event_sections(sections["EVENTS"]))
    execution = manifest.get("execution")
    if (
        rc == 0
        and isinstance(execution, dict)
        and execution.get("group_id")
        and manifest.get("run_id")
    ):
        # Only live run-specific observations extend freshness. A local
        # fallback can be older than the last recorded worker event.
        from runplz import monitor

        try:
            latest = json.loads(sections.get("LAST_EVENT") or "{}")
        except ValueError:
            latest = {}
        if isinstance(latest, dict) and latest.get("run_id") == manifest.get("run_id"):
            name = latest.get("event")
            if name == "publication_unconfirmed":
                monitor.observe(outputs_dir, "failed", delivery="failed")
            elif name == "remote_command_exit" and type(latest.get("exit_code")) is int:
                outcome = "succeeded" if latest["exit_code"] == 0 else "failed"
                monitor.observe(outputs_dir, outcome)
            elif name in ("remote_command_start", "bootstrap_start"):
                monitor.observe(outputs_dir, "running")
    print(_format_status(target=target, manifest=manifest, sections=sections))
    return 0


def _local_status_snapshot(outputs_dir, target, meta, run_id_override, *, ssh_port=None):
    """Only use evidence belonging to the requested SSH endpoint and run."""
    try:
        local_target, local_meta, manifest = resolve_target_and_meta(
            outputs_dir=outputs_dir, host_override=None, run_id_override=None
        )
        if local_target != target or remote_shell_path(local_meta) != remote_shell_path(meta):
            return None
        # Forwarded ports can reach different machines behind the same host.
        # None means SSH-config-selected, not necessarily the default port 22.
        if ssh_port != _recorded_ssh_opts(outputs_dir).port:
            return None
        run_id = manifest.get("run_id")
        if run_id_override and run_id_override != run_id:
            return None
        local_meta_dir = outputs_dir / REMOTE_META_DIRNAME
        events = (local_meta_dir / "events.ndjson").read_text()
        # Reused output directories can contain partial downloads from another
        # run. Never borrow their authoritative events (legacy lines have no id).
        matching = []
        for line in events.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("run_id", run_id) == run_id:
                matching.append(line)
        if not matching:
            return None
        heartbeat_path = local_meta_dir / "heartbeat.ndjson"
        heartbeat = ""
        if heartbeat_path.is_file():
            for line in heartbeat_path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and record.get("run_id", run_id) == run_id:
                    heartbeat = line
        return manifest, {"EVENTS": "\n".join(matching), "LAST_HEARTBEAT": heartbeat}
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError):
        return None


def _status_probe_command(meta: str) -> str:
    """Build the single-round-trip probe used by :func:`status`.

    The event stream is small (heartbeats live in a separate file), so fetch it
    once and apply lifecycle semantics in Python. This avoids depending on
    ``jq`` in minimal images and, unlike shell regexes, lets us distinguish a
    confirmed stop from a legacy or failed attempt by its typed JSON fields.
    """
    ev_q = f'"{remote_shell_path(f"{meta}/events.ndjson")}"'
    hb_q = f'"{remote_shell_path(f"{meta}/heartbeat.ndjson")}"'
    return (
        f"echo '---EVENTS---'; cat {ev_q} 2>/dev/null || true; printf '\\n'; "
        f"echo '---LAST_HEARTBEAT---'; tail -n 1 {hb_q} 2>/dev/null || true; "
        f"echo '---END---'"
    )


_OUTPUT_SYNC_EVENTS = {"rsync_down_start", "rsync_down_done", "rsync_down_failed"}


def _confirmed_false(value) -> bool:
    """True only for an explicit JSON/shell false, never for a missing field."""
    return value is False or (isinstance(value, (int, str)) and value in (0, "0"))


def _confirmed_true(value) -> bool:
    """True only for an explicit JSON/shell true, never for a missing field."""
    return value is True or (isinstance(value, (int, str)) and value in (1, "1"))


def _is_authoritative_status_event(event: dict) -> bool:
    """Whether ``event`` causally supersedes a later low-level exit.

    Runtime caps and orchestrator signals end orchestration even when cleanup
    cannot confirm a stop. User/watchdog kill attempts are different: they win
    only when measured state confirms that a signal was sent and no process
    survived. Legacy events lack those fields and therefore let a later natural
    ``remote_command_exit`` become current.
    """
    name = event.get("event")
    if not isinstance(name, str):
        return False
    if name in {"killed_by_runtime_cap", "runtime_cap_reached", "orchestrator_signalled"}:
        return True
    confirmed_stop = _confirmed_true(event.get("signalled")) and _confirmed_false(
        event.get("alive_after")
    )
    if name == "killed_by_user":
        return confirmed_stop
    return (
        name == "remote_command_stalled" and event.get("action") == "terminate" and confirmed_stop
    )


def _status_event_sections(raw_events: str) -> dict[str, str]:
    """Select run outcome, sync state, and count from an NDJSON event stream."""
    latest_run = ""
    authoritative = ""
    latest_sync = ""
    count = 0
    for line in (raw_events or "").splitlines():
        line = line.strip()
        if not line:
            continue
        count += 1
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            latest_run = line
            continue
        if not isinstance(event, dict):
            latest_run = line
            continue
        name = event.get("event")
        if isinstance(name, str) and name in _OUTPUT_SYNC_EVENTS:
            latest_sync = line
            continue
        latest_run = line
        if name == "publication_unconfirmed" or _is_authoritative_status_event(event):
            authoritative = line
    return {
        "LAST_EVENT": authoritative or latest_run,
        "LAST_SYNC_EVENT": latest_sync,
        "EVENT_COUNT": str(count),
    }


def kill(
    *,
    outputs_dir: Path,
    host_override: Optional[str],
    run_id_override: Optional[str],
    timeout_s: int = DEFAULT_KILL_TIMEOUT_S,
    escalate: bool = True,
    first_signal: str = "TERM",
    ssh_overrides: Optional[dict] = None,
) -> int:
    """Stop a detached run and report what happened to it.

    Idempotent by design (issue #67): killing a run that already exited is a
    normal outcome of "make sure nothing is still burning GPU hours", not an
    error, so an already-dead run prints its state and returns 0.
    """
    if not host_override and not run_id_override and not ssh_overrides:
        manifest_local = read_manifest(outputs_dir)
        backend_name = manifest_local.get("backend")
        if backend_name in ("gcp", "aws") and manifest_local.get("detached"):
            mod = importlib.import_module(f"runplz.backends.{backend_name}")
            return mod.kill(outputs_dir)
        mod = _detached_backend_module(backend_name)
        if mod is not None and hasattr(mod, "kill"):
            return mod.kill(outputs_dir)
    target, meta, manifest = resolve_target_and_meta(
        outputs_dir=outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
    )
    run_id = manifest.get("run_id") or run_id_override or ""
    # The manifest is a file on disk; don't let a hand-edited run_id reach the
    # remote shell. It is only used to label the killed_by_user event.
    if not is_safe_run_id(run_id):
        run_id = ""
    remote_cmd = build_kill_command(
        remote_shell_path(meta),
        run_id=run_id,
        timeout_s=timeout_s,
        escalate=escalate,
        first_signal=first_signal,
    )
    cmd = [
        "ssh",
        *ssh_cmd_opts(_effective_ssh_opts(outputs_dir, ssh_overrides)),
        target,
        remote_cmd,
    ]
    # The remote side owns the signal/poll/escalate clock; give ssh enough
    # headroom to outlive the worst case rather than cutting it off mid-dance.
    ssh_timeout = timeout_s + KILL_SETTLE_S + 60
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=ssh_timeout)
    except subprocess.TimeoutExpired:
        print(f"ssh to {target} timed out after {ssh_timeout}s", file=sys.stderr)
        return 2
    if r.returncode != 0:
        print(f"ssh to {target} failed (rc={r.returncode})", file=sys.stderr)
        if r.stderr:
            print(r.stderr.strip(), file=sys.stderr)
        return r.returncode
    sections = parse_probe_sections(r.stdout)
    if "SUMMARY" not in sections or "alive_after" not in sections["SUMMARY"]:
        # ssh succeeded but the script did not run to completion -- a login
        # shell that cannot parse it, or a banner/sudo prompt on stdout. Never
        # report a stop we have no evidence of.
        print(
            f"could not read a kill result from {target}; the run may still be running",
            file=sys.stderr,
        )
        if r.stdout.strip():
            print(r.stdout.strip()[:500], file=sys.stderr)
        return 2
    fields = parse_kv_block(sections["SUMMARY"])
    print(_format_kill(target=target, run_id=run_id, fields=fields, sections=sections))
    # Survivors mean the kill failed. Exiting 0 here would let
    # `runplz kill && runplz brev job.py` start a second job on a GPU the
    # first one still holds.
    if fields.get("alive_after") == "1":
        return KILL_SURVIVED_RC
    return 0 if fields.get("alive_after") == "0" else 2


def _format_kill(
    *, target: str, run_id: str, fields: dict[str, str], sections: dict[str, str]
) -> str:
    initial = fields.get("initial", "unknown")
    final = fields.get("final", "unknown")
    signalled = fields.get("signalled") == "1"
    escalated = fields.get("escalated") == "1"
    alive_after = fields.get("alive_after") == "1"
    signal = fields.get("signal") or "TERM"
    container = fields.get("container", "")
    container_state = fields.get("container_state", "none")
    survivors = [pid for pid in (fields.get("survivors") or "").split() if pid]

    lines = [f"target:     {target}"]
    if run_id:
        lines.append(f"run:        {run_id}")
    lines.append(f"bootstrap:  pid={fields.get('pid') or '-'}")
    if container:
        lines.append(f"container:  {container} ({container_state})")

    if fields.get("alive_after") not in {"0", "1"}:
        lines.append("action:     stop unconfirmed - the run may still be running")
    elif not signalled and alive_after:
        lines.append("action:     STOP FAILED - no signal delivered; run still alive")
    elif not signalled:
        lines.append(f"action:     nothing to kill - the run was already {initial}")
    elif not alive_after:
        how = f"SIG{signal}, escalated to SIGKILL" if escalated else f"SIG{signal}"
        lines.append(f"action:     stopped with {how}")
    else:
        bits = []
        if survivors:
            bits.append(f"pids still alive: {' '.join(survivors)}")
        if container_state == "running":
            bits.append("container still running")
        if not bits:
            bits.append(f"state {final!r}")
        lines.append("action:     SIGNALLED BUT STILL ALIVE - " + "; ".join(bits))
    lines.append(f"state:      {initial} -> {final}")

    if fields.get("scan") == "0":
        lines.append(
            "note:       no process marker available (pre-3.16 run, or no procfs); "
            "fell back to the recorded pid alone"
        )

    gpu = fields.get("gpu_mem_used", "")
    if gpu:
        used = [g for g in gpu.split(",") if g]
        lines.append("gpu memory: " + ", ".join(f"gpu{i}={m}MiB" for i, m in enumerate(used)))

    heartbeat = (sections.get("HEARTBEAT") or "").strip()
    if heartbeat:
        lines.append(f"heartbeat:  {_render_timestamped(heartbeat)}")

    logtail = (sections.get("LOGTAIL") or "").strip()
    if logtail:
        lines.append("last log:")
        # The remote prefixes each line with "| " so log text can never be
        # mistaken for a ---SECTION--- marker by the section parser.
        for line in logtail.splitlines():
            lines.append(f"  {line[2:] if line.startswith('| ') else line}")
    return "\n".join(lines)


def _render_timestamped(line: str) -> str:
    """Render a lifecycle JSON line as ``<ts> (<age> ago)``.

    Shared by `status` and `kill` so a malformed heartbeat cannot render one
    way in one command and a different way in the other.
    """
    try:
        ts = json.loads(line).get("ts", "")
    except (json.JSONDecodeError, AttributeError):
        return f"(unparsed) {line[:200]}"
    if not isinstance(ts, str) or not ts:
        return f"(unparsed) {line[:200]}"
    return f"{ts}{_age_str(ts)}"


_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _parse_iso_z(ts: str) -> Optional[datetime]:
    if not isinstance(ts, str) or not _ISO_RE.match(ts):
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _format_status(*, target: str, manifest: dict, sections: dict[str, str]) -> str:
    """Render the user-visible status output.

    Format is intentionally one-line-per-fact so a human can scan it without
    parsing JSON or inventing a UI.
    """
    last_event_raw = sections.get("LAST_EVENT", "")
    last_sync_raw = sections.get("LAST_SYNC_EVENT", "")
    last_hb_raw = sections.get("LAST_HEARTBEAT", "")
    count_raw = (sections.get("EVENT_COUNT", "") or "0").strip()

    lines = [
        f"target: {target}",
        f"run_id: {manifest.get('run_id') or '(unknown — no manifest)'}",
        f"backend: {manifest.get('backend') or '(unknown)'}",
        f"function: {manifest.get('function') or '(unknown)'}",
    ]

    if last_event_raw:
        try:
            evt = json.loads(last_event_raw)
            ts = evt.get("ts", "")
            evt_name = evt.get("event", "?")
            if not isinstance(evt_name, str):
                raise TypeError("event name must be a string")
            age = _age_str(ts)
            extra = "".join(
                f" {key}={evt[key]}"
                for key in ("action", "signal", "exit_code", "threshold_seconds", "error_type")
                if key in evt
            )
            lines.append(f"last event: {evt_name}{extra} at {ts}{age}")
        except (json.JSONDecodeError, AttributeError, TypeError):
            lines.append(f"last event (unparsed): {last_event_raw[:200]}")
    else:
        lines.append("last event: (none recorded)")

    if last_sync_raw:
        try:
            sync = json.loads(last_sync_raw)
            sync_name = sync.get("event", "?")
            if not isinstance(sync_name, str):
                raise TypeError("event name must be a string")
            sync_state = {
                "rsync_down_start": "started (completion unknown)",
                "rsync_down_done": "completed",
                "rsync_down_failed": "failed",
            }.get(sync_name, sync_name)
            ts = sync.get("ts", "")
            age = _age_str(ts)
            detail = f" error_type={sync['error_type']}" if "error_type" in sync else ""
            lines.append(f"output sync: {sync_state}{detail} at {ts}{age}")
        except (json.JSONDecodeError, AttributeError, TypeError):
            lines.append(f"output sync (unparsed): {last_sync_raw[:200]}")
    else:
        lines.append("output sync: (not started)")

    if last_hb_raw:
        lines.append(f"last heartbeat: {_render_timestamped(last_hb_raw)}")
    else:
        lines.append("last heartbeat: (none yet)")

    lines.append(f"events recorded: {count_raw}")
    metrics_summary = format_metrics_summary(manifest.get("metrics"))
    if metrics_summary:
        lines.append(f"metrics: {metrics_summary}")
    return "\n".join(lines)


def _age_str(iso: str) -> str:
    parsed = _parse_iso_z(iso)
    if parsed is None:
        return ""
    delta = datetime.now(timezone.utc) - parsed
    secs = int(delta.total_seconds())
    if secs < 0:
        return ""
    if secs < 60:
        return f" ({secs}s ago)"
    if secs < 3600:
        return f" ({secs // 60}m {secs % 60}s ago)"
    return f" ({secs // 3600}h {(secs % 3600) // 60}m ago)"


def _collect_from_publication(
    outputs_dir: Path,
    *,
    destination: Optional[str],
    include: Optional[tuple[str, ...]],
    exclude: Optional[tuple[str, ...]],
    profile: Optional[str],
    min_free_bytes: Optional[int],
    max_bytes: Optional[int],
    dry_run: bool,
    receipt=None,
) -> int:
    from runplz.storage.collection import (
        CollectionEntry,
        build_collection_filter,
        preflight_collection,
    )
    from runplz.storage.publication import (
        PUBLICATION_RECEIPT_RELPATH,
        collect_from_receipt,
        read_publication_receipt,
        write_publication_receipt,
    )

    receipt_path = outputs_dir / PUBLICATION_RECEIPT_RELPATH
    if receipt is None:
        if not receipt_path.is_file():
            raise ManifestNotFound(
                f"No publication receipt at {receipt_path}. Pass --outputs-dir pointing to a run "
                "that declared outputs=."
            )
        receipt = read_publication_receipt(receipt_path)
    if (outputs_dir / REMOTE_META_DIRNAME / META_FILENAME).is_file():
        if not receipts.owns_publication(
            read_manifest(outputs_dir), receipt.run_id, receipt.attempt_id
        ):
            raise ValueError("Publication receipt does not belong to the current run and attempt.")
    published_dests = [d for d in receipt.destinations if d.status == "published"]
    if destination is None:
        if len(published_dests) == 1:
            dest_name = published_dests[0].name
        elif any(d.name == "default" for d in published_dests):
            dest_name = "default"
        elif not published_dests:
            raise ValueError(
                f"Publication receipt {receipt_path} has no published destinations to collect."
            )
        else:
            names = ", ".join(d.name for d in published_dests)
            raise ValueError(
                f"Multiple published destinations available ({names}); pass --destination <name>."
            )
    else:
        dest_name = destination

    dest_status = receipt.destination(dest_name)
    filt = build_collection_filter(include=include, exclude=exclude, profile=profile)
    entries = [CollectionEntry(path=f.path, size=f.size) for f in dest_status.files]
    preflight = preflight_collection(
        entries,
        filt,
        outputs_dir,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
    )
    if not preflight.ok:
        print(preflight.reason or "Selective collection preflight failed.", file=sys.stderr)
        return 2
    if dry_run:
        print(
            f"preflight ({dest_name}): {preflight.selected_files} file(s), "
            f"{preflight.selected_bytes} bytes selected ({preflight.skipped_files} skipped)"
        )
        return 0

    updated = collect_from_receipt(
        receipt,
        dest_name,
        outputs_dir,
        include=include,
        exclude=exclude,
        profile=profile,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
        dry_run=False,
    )
    write_publication_receipt(receipt_path, updated)
    from runplz import monitor

    monitor.observe(outputs_dir, publication=True)
    print(
        f"collected {preflight.selected_files} file(s) ({preflight.selected_bytes} bytes) "
        f"from published destination {dest_name!r} into {outputs_dir}"
    )
    return 0


def _list_remote_out_entries(
    target: str,
    remote_out: str,
    *,
    ssh_opts: SshOptions,
    timeout: int,
) -> list:
    from runplz.storage.collection import CollectionEntry

    out_shell = remote_shell_path(remote_out)
    py_code = (
        "import os, sys; root = sys.argv[1]\n"
        "if not os.path.isdir(root): sys.exit(0)\n"
        "for dp, dirs, fns in os.walk(root):\n"
        "    dirs[:] = sorted(d for d in dirs if d != '.runplz')\n"
        "    for fn in sorted(fns):\n"
        "        p = os.path.join(dp, fn)\n"
        "        if os.path.isfile(p) and not os.path.islink(p):\n"
        "            rel = os.path.relpath(p, root).replace(os.sep, '/')\n"
        "            print(f'{os.path.getsize(p)}\\t{rel}')\n"
    )
    remote_cmd = f'python3 -c {shlex.quote(py_code)} "{out_shell}"'
    cmd = ["ssh", *ssh_cmd_opts(ssh_opts), target, remote_cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=min(timeout, 120))
    if r.returncode != 0:
        raise RuntimeError(
            f"ssh listing of {target}:{remote_out} failed (rc={r.returncode}): "
            f"{(r.stderr or '').strip()[:300]}"
        )
    entries: list[CollectionEntry] = []
    for line in r.stdout.splitlines():
        if "\t" not in line:
            continue
        size_s, rel = line.split("\t", 1)
        rel = rel.strip().lstrip("/")
        if not rel or ".." in Path(rel).parts:
            continue
        size = int(size_s) if size_s.isdigit() else None
        entries.append(CollectionEntry(path=rel, size=size))
    return entries


def _collect_ssh(
    outputs_dir: Path,
    *,
    timeout: int,
    include: Optional[tuple[str, ...]],
    exclude: Optional[tuple[str, ...]],
    profile: Optional[str],
    min_free_bytes: Optional[int],
    max_bytes: Optional[int],
    dry_run: bool,
    host_override: Optional[str],
    run_id_override: Optional[str],
    ssh_overrides: Optional[dict],
) -> int:
    from runplz.storage.collection import build_collection_filter, preflight_collection

    target, meta, manifest = resolve_target_and_meta(
        outputs_dir=outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
    )
    remote_out = (manifest.get("remote_paths") or {}).get("out")
    if not remote_out:
        suffix = f"/{REMOTE_META_DIRNAME}"
        remote_out = meta[: -len(suffix)] if meta.endswith(suffix) else meta
    ssh_opts = SshOptions.coerce(_effective_ssh_opts(outputs_dir, ssh_overrides))
    entries = _list_remote_out_entries(target, remote_out, ssh_opts=ssh_opts, timeout=timeout)
    filt = build_collection_filter(include=include, exclude=exclude, profile=profile)
    preflight = preflight_collection(
        entries,
        filt,
        outputs_dir,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
    )
    if not preflight.ok:
        print(preflight.reason or "Selective collection preflight failed.", file=sys.stderr)
        return 2
    if dry_run:
        print(
            f"preflight ({target}): {preflight.selected_files} file(s), "
            f"{preflight.selected_bytes} bytes selected ({preflight.skipped_files} skipped)"
        )
        return 0
    if not preflight.selected_paths:
        print(f"no remote files matched selection on {target}:{remote_out}")
        return 0

    outputs_dir.mkdir(parents=True, exist_ok=True)
    remote_src = f"{target}:{remote_out.rstrip('/')}/"
    cmd = [
        "rsync",
        "-az",
        "--files-from=-",
        "--from0",
        *rsync_transport_flags(ssh_opts),
        remote_src,
        f"{outputs_dir}/",
    ]
    payload = b"\0".join(p.encode("utf-8") for p in preflight.selected_paths)
    r = subprocess.run(cmd, input=payload, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        err = (r.stderr or b"").decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"selective rsync from {target} failed (rc={r.returncode}): {err}")
    print(
        f"collected {preflight.selected_files} file(s) ({preflight.selected_bytes} bytes) "
        f"from {target}:{remote_out} into {outputs_dir}"
    )
    return 0


def _require_live_gcp(outputs_dir: Path) -> None:
    from runplz.backends import gcp

    state = gcp.instance_state(gcp.load_launch(outputs_dir)["gcp"])
    if state != "RUNNING":
        raise RuntimeError(f"GCP VM is {state}. VM-local files and logs are unavailable.")


def _require_live_aws(outputs_dir: Path) -> None:
    from runplz.backends import aws

    state = aws.instance_state(aws.load_launch(outputs_dir)["aws"])
    if state != "RUNNING":
        raise RuntimeError(f"EC2 instance is {state}. VM-local files and logs are unavailable.")


def collect(
    outputs_dir: Path,
    *,
    timeout: int = 600,
    include: Optional[tuple[str, ...]] = None,
    exclude: Optional[tuple[str, ...]] = None,
    profile: Optional[str] = None,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
    dry_run: bool = False,
    destination: Optional[str] = None,
    host_override: Optional[str] = None,
    run_id_override: Optional[str] = None,
    ssh_overrides: Optional[dict] = None,
    vm_local: bool = False,
) -> int:
    """Selectively collect outputs across any backend or published output receipt (#231)."""
    from runplz.storage.publication import PUBLICATION_RECEIPT_RELPATH

    out_dir = Path(outputs_dir).resolve()
    manifest_backend = _manifest_backend(out_dir)
    pub_path = out_dir / PUBLICATION_RECEIPT_RELPATH

    receipt = None
    if vm_local and (
        manifest_backend not in ("gcp", "aws")
        or host_override
        or run_id_override
        or destination
        or ssh_overrides
        or not read_manifest(out_dir).get("detached")
    ):
        raise ValueError(
            "--vm-local requires a detached GCP or AWS run without destination or SSH overrides."
        )
    use_receipt = pub_path.is_file()
    if (
        manifest_backend == "local"
        and not use_receipt
        and not host_override
        and not run_id_override
    ):
        raise ManifestNotFound(
            f"The current local run has no publication receipt at {pub_path}. "
            "Earlier receipts are under .runplz/history."
        )
    if (
        manifest_backend in ("gcp", "aws")
        and not host_override
        and not run_id_override
        and read_manifest(out_dir).get("detached")
    ):
        cloud_mod = importlib.import_module(f"runplz.backends.{manifest_backend}")
        launch = cloud_mod.load_launch(out_dir)
        use_receipt = bool(launch["outputs"]) and not vm_local
        if use_receipt:
            receipt = cloud_mod.recover_publication(launch, destination)
        else:
            if destination:
                raise ValueError(
                    f"This {manifest_backend.upper()} run has no declared output destinations."
                )
            if manifest_backend == "gcp":
                _require_live_gcp(out_dir)
            else:
                _require_live_aws(out_dir)

    if destination is not None or (
        use_receipt
        and not host_override
        and not run_id_override
        and manifest_backend not in _DETACHED_BACKEND_MODULES
    ):
        return _collect_from_publication(
            out_dir,
            receipt=receipt,
            destination=destination,
            include=include,
            exclude=exclude,
            profile=profile,
            min_free_bytes=min_free_bytes,
            max_bytes=max_bytes,
            dry_run=dry_run,
        )

    if (
        host_override
        or run_id_override
        or (manifest_backend is not None and manifest_backend not in _DETACHED_BACKEND_MODULES)
    ):
        return _collect_ssh(
            out_dir,
            timeout=timeout,
            include=include,
            exclude=exclude,
            profile=profile,
            min_free_bytes=min_free_bytes,
            max_bytes=max_bytes,
            dry_run=dry_run,
            host_override=host_override,
            run_id_override=run_id_override,
            ssh_overrides=ssh_overrides,
        )

    mod = _detached_backend_module(manifest_backend or "modal")
    assert mod is not None
    collect_kwargs: dict[str, Any] = {"timeout": timeout}
    if include:
        collect_kwargs["include"] = include
    if exclude:
        collect_kwargs["exclude"] = exclude
    if profile is not None:
        collect_kwargs["profile"] = profile
    if min_free_bytes is not None:
        collect_kwargs["min_free_bytes"] = min_free_bytes
    if max_bytes is not None:
        collect_kwargs["max_bytes"] = max_bytes
    if dry_run:
        collect_kwargs["dry_run"] = True
    return mod.collect(out_dir, **collect_kwargs)


_TERMINAL_STATES = frozenset(
    {"succeeded", "failed", "preempted", "timed_out", "stopped", "deleted"}
)


def _classify_event_state(sections: dict[str, str]) -> tuple[str, Optional[int], str]:
    """Map parsed SSH status sections to ``(state, exit_code, detail)``."""
    raw = sections.get("LAST_EVENT") or ""
    if not raw:
        return ("running", None, "") if sections.get("LAST_HEARTBEAT") else ("unknown", None, "")
    try:
        ev = json.loads(raw)
    except ValueError:
        return "unknown", None, raw
    if not isinstance(ev, dict):
        return "unknown", None, str(ev)
    name = str(ev.get("event") or "")
    rc = ev.get("exit_code")
    if name == "remote_command_exit" and type(rc) is int:
        return ("succeeded" if rc == 0 else "failed"), rc, str(ev.get("detail") or "")
    if name == "publication_unconfirmed":
        return "failed", None, "publication_unconfirmed"
    if name in {"killed_by_runtime_cap", "runtime_cap_reached"}:
        return "timed_out", 124, name
    if name in {"killed_by_user", "orchestrator_signalled"} or (
        name == "remote_command_stalled" and ev.get("action") == "terminate"
    ):
        return "stopped", None, name
    if name in {"remote_command_start", "bootstrap_start"}:
        return "running", None, name
    return "unknown", None, name


def _probe_ssh_sections(
    outputs_dir: Path,
    *,
    host_override: Optional[str],
    run_id_override: Optional[str],
    ssh_overrides: Optional[dict],
) -> tuple[dict[str, str], str]:
    """Probe remote events via SSH, falling back to local snapshot when unreachable."""
    target, meta, _manifest = resolve_target_and_meta(
        outputs_dir=outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
    )
    ssh_opts = SshOptions.coerce(_effective_ssh_opts(outputs_dir, ssh_overrides))
    cmd = ["ssh", *ssh_cmd_opts(ssh_opts), target, _status_probe_command(meta)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=_STATUS_TIMEOUT_S)
        rc, error = r.returncode, (r.stderr or "").strip()
        sections = parse_probe_sections(r.stdout) if rc == 0 else {}
    except (subprocess.TimeoutExpired, OSError) as exc:
        rc, error, sections = 2, str(exc), {}
    if rc != 0:
        snapshot = _local_status_snapshot(
            outputs_dir, target, meta, run_id_override, ssh_port=ssh_opts.port
        )
        if snapshot is not None:
            sections = snapshot[1]
    if "EVENTS" in sections:
        sections.update(_status_event_sections(sections["EVENTS"]))
    return sections, error


def _bound(action):
    @wraps(action)
    def checked(self, *args, **kwargs):
        with receipts.pinned(self._identity):
            if self._identity is not None:
                read_manifest(self.outputs_dir)
            return action(self, *args, **kwargs)

    return checked


class DetachedRun:
    """Programmatic handle for polling, waiting on, collecting, or killing a run (#374)."""

    def __init__(
        self,
        outputs_dir: Union[str, Path],
        *,
        host_override: Optional[str] = None,
        run_id_override: Optional[str] = None,
        ssh_overrides: Optional[dict] = None,
    ) -> None:
        self.outputs_dir = Path(outputs_dir).resolve()
        self.host_override = host_override
        self.run_id_override = run_id_override
        self.ssh_overrides = dict(ssh_overrides) if ssh_overrides else None
        data = read_manifest(self.outputs_dir) if not run_id_override else {}
        self._identity = receipts.identity(data) if not run_id_override else None
        self._backend = data.get("backend")
        self._run_id = run_id_override or data.get("run_id")

    @property
    def manifest(self) -> dict[str, Any]:
        with receipts.pinned(self._identity):
            return read_manifest(self.outputs_dir)

    @property
    def backend(self) -> Optional[str]:
        return self._backend

    @property
    def run_id(self) -> Optional[str]:
        return self._run_id

    @_bound
    def poll(self) -> dict[str, Any]:
        """Inspect live or persisted run state and return a structured status dict."""
        manifest = read_manifest(self.outputs_dir) if not self.run_id_override else {}
        backend = manifest.get("backend")
        run_id = self.run_id_override or manifest.get("run_id")
        run_metrics = read_receipt_metrics(self.outputs_dir)
        state = "unknown"
        exit_code: Optional[int] = None
        detail = ""
        vm_state: Optional[str] = None
        backend_state: Optional[str] = None

        if backend == "local" and not self.host_override and not self.run_id_override:
            rc = (run_metrics or {}).get("exit_code")
            exit_code = rc if type(rc) is int else None
            execution = manifest.get("execution")
            observed = execution.get("state") if isinstance(execution, dict) else None
            observed = observed or (run_metrics or {}).get("backend_state")
            if exit_code or observed == "failed":
                state = "failed"
            elif observed in {"cancelled", "stopped"}:
                state = "stopped"
            elif observed in {"running", "queued", "provisioning", "retrying", "publishing"}:
                state = "running"
            elif observed == "succeeded" or exit_code == 0 or not observed:
                # Legacy local receipts were emitted only on completion.
                state = "succeeded"
        elif (
            backend in ("gcp", "aws")
            and manifest.get("detached")
            and not self.host_override
            and not self.run_id_override
            and not self.ssh_overrides
        ):
            cloud_mod = importlib.import_module(f"runplz.backends.{backend}")
            launch = cloud_mod.load_launch(self.outputs_dir)
            meta = launch[backend]
            vm_state = cloud_mod.instance_state(meta)
            if vm_state == "RUNNING":
                sections, err = _probe_ssh_sections(
                    self.outputs_dir,
                    host_override=launch["target"],
                    run_id_override=None,
                    ssh_overrides=None,
                )
                state, exit_code, detail = _classify_event_state(sections)
                if state == "unknown":
                    state = "running"
                    detail = detail or err
            elif vm_state in ("PENDING", "PROVISIONING", "STAGING"):
                state = "running"
            else:
                result, _ = cloud_mod.publication_status(launch)
                state, exit_code, detail = result.state, result.exit_code, result.detail
                if state == "unknown":
                    if vm_state in ("TERMINATED", "SHUTTING-DOWN", "STOPPED", "STOPPING"):
                        state = "preempted" if meta.get("provisioning") == "spot" else "stopped"
                    elif vm_state == "DELETED":
                        state = "deleted"
        elif (
            not self.host_override
            and not self.run_id_override
            and not self.ssh_overrides
            and (mod := _detached_backend_module(backend)) is not None
        ):
            result = mod.poll_status(self.outputs_dir)
            state, exit_code = result.outcome()
            backend_state = result.state
            detail = result.detail or result.state
        else:
            sections, err = _probe_ssh_sections(
                self.outputs_dir,
                host_override=self.host_override,
                run_id_override=self.run_id_override,
                ssh_overrides=self.ssh_overrides,
            )
            state, exit_code, detail = _classify_event_state(sections)
            if not detail and err:
                detail = err

        return {
            "state": state,
            "terminal": state in _TERMINAL_STATES,
            "exit_code": exit_code,
            "backend": backend,
            "run_id": run_id,
            "vm_state": vm_state,
            "backend_state": backend_state,
            "detail": detail,
            "outputs_dir": str(self.outputs_dir),
            "manifest": manifest,
            "metrics": run_metrics,
        }

    def wait(
        self,
        *,
        poll_interval_s: float = 15.0,
        timeout_s: Optional[float] = None,
        raise_on_error: bool = True,
    ) -> dict[str, Any]:
        """Poll until the run reaches a terminal state, optionally raising classified errors."""
        if poll_interval_s < 0:
            raise ValueError("poll_interval_s must be non-negative")
        if timeout_s is not None and timeout_s < 0:
            raise ValueError("timeout_s must be non-negative or None")
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
        while True:
            info = self.poll()
            if info["terminal"]:
                if raise_on_error and info["state"] != "succeeded":
                    from runplz.errors import classify_failure

                    msg = (
                        f"Detached run {info['run_id'] or self.outputs_dir.name} ended in "
                        f"state={info['state']!r}"
                    )
                    if info["detail"]:
                        msg += f": {info['detail']}"
                    state_map = {
                        "preempted": "PREEMPTED",
                        "timed_out": "TIMEOUT",
                        "failed": "FAILED",
                        "stopped": "STOPPED",
                        "deleted": "DELETED",
                    }
                    raise classify_failure(
                        msg,
                        exit_code=info["exit_code"],
                        backend=info["backend"],
                        backend_state=info.get("backend_state") or state_map.get(info["state"]),
                        infer_from_text=info.get("backend_state") is None
                        and not info.get("vm_state"),
                        stderr=info["detail"],
                    )
                return info
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out after {timeout_s}s waiting for run "
                        f"{info['run_id'] or self.outputs_dir.name} (state={info['state']!r})"
                    )
                time.sleep(min(poll_interval_s, remaining))
            else:
                time.sleep(poll_interval_s)

    @_bound
    def collect(
        self,
        *,
        timeout: int = 600,
        include: Optional[tuple[str, ...]] = None,
        exclude: Optional[tuple[str, ...]] = None,
        profile: Optional[str] = None,
        min_free_bytes: Optional[int] = None,
        max_bytes: Optional[int] = None,
        dry_run: bool = False,
        destination: Optional[str] = None,
        vm_local: bool = False,
    ) -> int:
        """Collect outputs for this run via :func:`runplz.runs.collect`."""
        return collect(
            self.outputs_dir,
            timeout=timeout,
            include=include,
            exclude=exclude,
            profile=profile,
            min_free_bytes=min_free_bytes,
            max_bytes=max_bytes,
            dry_run=dry_run,
            destination=destination,
            host_override=self.host_override,
            run_id_override=self.run_id_override,
            ssh_overrides=self.ssh_overrides,
            vm_local=vm_local,
        )

    @_bound
    def kill(
        self,
        *,
        timeout_s: int = DEFAULT_KILL_TIMEOUT_S,
        escalate: bool = True,
        first_signal: str = "TERM",
    ) -> int:
        """Terminate this run via :func:`runplz.runs.kill`."""
        return kill(
            outputs_dir=self.outputs_dir,
            host_override=self.host_override,
            run_id_override=self.run_id_override,
            timeout_s=timeout_s,
            escalate=escalate,
            first_signal=first_signal,
            ssh_overrides=self.ssh_overrides,
        )


def reattach(
    outputs_dir: Union[str, Path],
    *,
    host_override: Optional[str] = None,
    run_id_override: Optional[str] = None,
    ssh_overrides: Optional[dict] = None,
) -> DetachedRun:
    """Re-attach to an existing run manifest under ``outputs_dir`` (#374)."""
    return DetachedRun(
        outputs_dir,
        host_override=host_override,
        run_id_override=run_id_override,
        ssh_overrides=ssh_overrides,
    )
