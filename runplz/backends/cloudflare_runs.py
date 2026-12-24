"""Detached run receipts and lifecycle verbs for Cloudflare Containers (#208).

Mirrors :mod:`runplz.backends.modal_runs` for Cloudflare runs backed by an R2
bucket at ``/out``:
- :func:`prepare_run` reserves ``<outputs-dir>/.runplz/run.json`` exclusively
  before submitting billable work (never overwriting an existing receipt).
- :func:`record_launch` atomically marks submission state.
- :func:`status`, :func:`tail`, :func:`kill`, and :func:`collect` drive the
  corresponding ``runplz`` CLI subcommands without leaking bearer tokens or R2
  credentials into receipts.
"""

__all__ = [
    "prepare_run",
    "record_launch",
    "read_receipt",
    "poll_status",
    "status",
    "tail",
    "kill",
    "collect",
]

import base64
import http.client
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from runplz import receipts
from runplz.backends.status import BackendStatus
from runplz.storage import (
    StorageConfigError,
    StoragePermissionError,
    register_profile,
    unregister_profile,
)
from runplz.storage import ref as storage_ref
from runplz.storage.collection import (
    CollectionEntry,
    build_collection_filter,
    preflight_collection,
)
from runplz.storage.object_store import r2_profile
from runplz.storage.types import compute_sha256_file

_PROBE_TIMEOUT_S = 20
_RUN_ID_RE = re.compile(r"^[a-f0-9]{16,32}$")


def _receipt_path(outputs_dir: Path) -> Path:
    return Path(outputs_dir) / ".runplz" / "run.json"


@contextmanager
def _atomic_file(path: Path, *, mode: str = "w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode=mode, dir=str(path.parent), delete=False)
    try:
        with tmp as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _write(path: Path, data: dict[str, Any]) -> None:
    with _atomic_file(path, mode="w") as f:
        json.dump(data, f, indent=2)


def prepare_run(
    outputs_dir: Path,
    *,
    app_name: str,
    function_name: str,
    bucket_name: str,
    worker_name: str,
    worker_url: str,
    token_path: Path,
    account_id: Optional[str] = None,
    profile: Optional[str] = None,
    run_id: Optional[str] = None,
) -> tuple[Path, dict[str, Any]]:
    """Reserve an output directory with an atomic detached Cloudflare run receipt."""
    path = _receipt_path(outputs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    rid = run_id or uuid.uuid4().hex
    if not _RUN_ID_RE.fullmatch(rid):
        raise ValueError(f"Invalid Cloudflare run_id: {rid!r}.")
    receipt: dict[str, Any] = {
        "backend": "cloudflare",
        "mode": "detached",
        "schema_version": 1,
        "run_id": rid,
        "app_name": app_name,
        "function_name": function_name,
        "bucket_name": bucket_name,
        "remote_path": f"/runplz/{rid}",
        "worker_name": worker_name,
        "worker_url": worker_url.rstrip("/"),
        "token_path": str(Path(token_path).resolve()),
        "account_id": account_id,
        "profile": profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "launch_state": "prepared",
    }
    try:
        with path.open("x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        raise ValueError(
            f"A run receipt already exists at {path}. Use a new --outputs-dir for each "
            "detached launch; collect or inspect the existing run before launching another."
        ) from None
    return path, receipt


def record_launch(
    receipt_path: Path,
    *,
    launch_state: str = "submitted",
    worker_url: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically update the saved receipt after submitting the container start request."""
    path = Path(receipt_path)
    receipt = read_receipt(path.parent.parent)
    receipt["launch_state"] = launch_state
    if worker_url:
        receipt["worker_url"] = worker_url.rstrip("/")
    _write(path, receipt)
    return receipt


def read_receipt(outputs_dir: Path) -> dict[str, Any]:
    """Read and validate a detached Cloudflare run receipt."""
    path = _receipt_path(outputs_dir)
    try:
        data = receipts.read(path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read Cloudflare launch receipt {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("backend") != "cloudflare":
        raise ValueError("Expected a detached Cloudflare run receipt.")
    if data.get("mode") != "detached" or data.get("schema_version") != 1:
        raise ValueError("Unsupported Cloudflare receipt format.")
    rid = data.get("run_id")
    if not isinstance(rid, str) or not _RUN_ID_RE.fullmatch(rid):
        raise ValueError("Invalid Cloudflare run ID in receipt.")
    if data.get("remote_path") != f"/runplz/{rid}":
        raise ValueError("Invalid Cloudflare remote_path in receipt.")
    for required in ("bucket_name", "worker_name", "worker_url", "token_path"):
        val = data.get(required)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing {required} in Cloudflare receipt.")
    return data


def _load_auth_token(receipt: dict[str, Any]) -> str:
    token_path = Path(receipt["token_path"])
    try:
        saved = json.loads(token_path.read_text(encoding="utf-8"))
        tok = saved.get("auth_token")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot load Cloudflare worker auth token from {token_path}: {exc}"
        ) from exc
    if not isinstance(tok, str) or not tok.strip():
        raise RuntimeError(f"Invalid Cloudflare worker auth token in {token_path}.")
    return tok


def _worker_json_request(
    receipt: dict[str, Any],
    method: str,
    path_suffix: str,
    *,
    timeout: int = _PROBE_TIMEOUT_S,
) -> dict[str, Any]:
    token = _load_auth_token(receipt)
    url = f"{receipt['worker_url'].rstrip('/')}{path_suffix}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(
            f"Cloudflare worker {method} {path_suffix} failed (HTTP {exc.code}): {detail}"
        ) from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Cloudflare worker {method} {path_suffix} transport error: {exc}"
        ) from exc
    return json.loads(raw.decode("utf-8")) if raw else {}


def _decode_log_chunk(payload: dict[str, Any]) -> str:
    chunk_b64 = payload.get("chunk_b64") or ""
    if chunk_b64:
        return base64.b64decode(chunk_b64).decode("utf-8", errors="replace")
    if payload.get("chunk"):
        return str(payload["chunk"])
    return ""


def _probe_status(receipt: dict) -> BackendStatus:
    try:
        payload = _worker_json_request(receipt, "GET", f"/runs/{receipt['run_id']}/logs?offset=0")
    except RuntimeError as exc:
        return BackendStatus("unconfirmed", detail=str(exc))
    return BackendStatus(str(payload.get("status") or "unknown"), payload.get("exitCode"))


def poll_status(outputs_dir: Path) -> BackendStatus:
    """Read the worker's process state and exit code."""
    return _probe_status(read_receipt(outputs_dir))


def status(outputs_dir: Path) -> int:
    """Print status for a detached Cloudflare run and return an exit code."""
    receipt = read_receipt(outputs_dir)
    run_id = receipt["run_id"]
    print("backend: cloudflare (detached)")
    print(f"run_id: {run_id}")
    print(f"worker: {receipt['worker_name']}")
    print(f"bucket: r2://{receipt['bucket_name']}{receipt['remote_path']}")
    print(f"launch_state: {receipt.get('launch_state', 'unknown')}")

    result = _probe_status(receipt)
    if result.state == "unconfirmed":
        print(f"state: unconfirmed ({result.detail})")
        return 2
    state, code = result.outcome()
    if result.state == "exited":
        label = state if code is not None else "exited"
        print(f"state: {label} (exit_code={code if code is not None else 'unknown'})")
    else:
        print(f"state: {result.state}")

    from runplz.metrics import format_metrics_summary, read_receipt_metrics

    summary = format_metrics_summary(read_receipt_metrics(outputs_dir))
    if summary:
        print(f"metrics: {summary}")
    return int(result.state == "exited" and state == "failed")


def tail(outputs_dir: Path, *, lines: int = 120, follow: bool = False) -> int:
    """Print or follow logs for a detached Cloudflare run."""
    receipt = read_receipt(outputs_dir)
    run_id = receipt["run_id"]
    offset = 0
    buffered: list[str] = []

    while True:
        payload = _worker_json_request(receipt, "GET", f"/runs/{run_id}/logs?offset={offset}")
        text = _decode_log_chunk(payload)
        new_offset = int(payload.get("offset", offset))
        if not follow:
            if text:
                buffered.append(text)
            if new_offset <= offset or not text:
                full = "".join(buffered)
                tail_lines = full.splitlines()[-lines:] if lines > 0 else full.splitlines()
                if tail_lines:
                    print("\n".join(tail_lines))
                return 0
            offset = new_offset
            continue

        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
        offset = new_offset
        if payload.get("status") == "exited":
            return 0
        time.sleep(0.5)


def kill(outputs_dir: Path) -> int:
    """Terminate a running detached Cloudflare container run."""
    receipt = read_receipt(outputs_dir)
    run_id = receipt["run_id"]
    _worker_json_request(receipt, "POST", f"/runs/{run_id}/kill")
    print(f"Cloudflare run {run_id} on {receipt['worker_name']} killed.")
    return 0


def _r2_prefix_ref(receipt: dict[str, Any]) -> tuple[Any, Optional[str]]:
    """Return ``(StorageRef, temporary_profile_name_or_None)`` for the run's R2 subtree."""
    bucket = receipt["bucket_name"]
    subpath = receipt["remote_path"].lstrip("/")
    uri = f"r2://{bucket}/{subpath}/"
    prof_name = receipt.get("profile")
    if prof_name:
        return storage_ref(uri, profile=prof_name, kind="prefix"), None
    acct = receipt.get("account_id")
    if acct:
        tmp_name = f"_runplz_cf_collect_{uuid.uuid4().hex[:8]}"
        register_profile(r2_profile(tmp_name, account_id=acct), replace=True)
        return storage_ref(uri, profile=tmp_name, kind="prefix"), tmp_name
    return storage_ref(uri, kind="prefix"), None


def _safe_rel_target(base_dir: Path, rel_posix: str) -> Path:
    parts = [p for p in PurePosixPath(rel_posix).parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or rel_posix.startswith("/"):
        raise RuntimeError(f"Refusing to collect unsafe relative path {rel_posix!r}.")
    dest = (base_dir / Path(*parts)).resolve()
    dest.relative_to(base_dir.resolve())
    return dest


def collect(
    outputs_dir: Path,
    *,
    timeout: int = 600,
    include=None,
    exclude=None,
    profile=None,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
    dry_run: bool = False,
) -> int:
    """Collect durable outputs of a detached Cloudflare run from R2 into ``outputs_dir``.

    Supports selective ``include``/``exclude`` globs, named ``profile``,
    ``min_free_bytes`` disk headroom checks, ``max_bytes`` transfer caps, and
    listing-only ``dry_run`` preflight (#177).
    """
    del timeout  # bounded per-request timeouts apply on storage/worker transport
    if min_free_bytes is not None and (type(min_free_bytes) is not int or min_free_bytes < 0):
        raise ValueError("min_free_bytes must be a non-negative integer or None.")
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
        raise ValueError("max_bytes must be a non-negative integer or None.")
    filt = build_collection_filter(include=include, exclude=exclude, profile=profile)
    receipt = read_receipt(outputs_dir)
    dest_dir = Path(outputs_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    prefix_ref, tmp_profile = _r2_prefix_ref(receipt)
    prefix_loc = prefix_ref.location.rstrip("/") + "/"
    collected_files = 0
    collected_bytes = 0
    remote_exit_code: Optional[int] = None
    inventory: list[dict[str, Any]] = []

    try:
        try:
            entries = [e for e in prefix_ref.iter_list() if not e.is_dir]
        except (StorageConfigError, StoragePermissionError) as exc:
            raise RuntimeError(
                f"Cannot collect Cloudflare run {receipt['run_id']} from "
                f"r2://{receipt['bucket_name']}{receipt['remote_path']}: {exc}"
            ) from exc

        result_entry = None
        payload_entries: list[tuple[str, Any]] = []
        for entry in entries:
            rel = entry.ref.location
            if rel.startswith(prefix_loc):
                rel = rel[len(prefix_loc) :]
            rel = rel.lstrip("/")
            if not rel:
                continue
            if rel == ".runplz/cloudflare-result.json":
                result_entry = entry
                continue
            if PurePosixPath(rel).parts[0].casefold() == ".runplz":
                continue
            payload_entries.append((rel, entry))

        candidates = [CollectionEntry(path=rel, size=e.size) for rel, e in payload_entries]
        preflight = preflight_collection(
            candidates,
            filt,
            dest_dir,
            min_free_bytes=min_free_bytes,
            max_bytes=max_bytes,
        )
        if dry_run:
            print(f"Cloudflare run {receipt['run_id']} dry-run:")
            print(preflight.format_summary())
            return 0 if preflight.ok else 2
        if not preflight.ok:
            raise ValueError(preflight.reason or "Collection preflight check failed.")

        if result_entry is not None:
            with result_entry.ref.open("rb") as f:
                res_data = json.loads(f.read().decode("utf-8"))
            if isinstance(res_data, dict) and res_data.get("run_id") == receipt["run_id"]:
                raw_code = res_data.get("exit_code")
                if isinstance(raw_code, int):
                    remote_exit_code = raw_code

        for rel, entry in payload_entries:
            if not filt.matches(rel):
                continue
            target = _safe_rel_target(dest_dir, rel)
            entry.ref.materialize(target, overwrite=True)
            size = target.stat().st_size
            digest = compute_sha256_file(target).removeprefix("sha256:")
            collected_files += 1
            collected_bytes += size
            inventory.append({"path": rel, "size": size, "sha256": digest})
    finally:
        if tmp_profile is not None:
            unregister_profile(tmp_profile)

    complete = filt.is_unfiltered and preflight.skipped_files == 0
    _write(
        _receipt_path(outputs_dir).with_name("cloudflare-collection.json"),
        {
            "run_id": receipt["run_id"],
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "outcome": {
                "state": (
                    "succeeded"
                    if remote_exit_code == 0
                    else "failed"
                    if remote_exit_code is not None
                    else "unknown"
                ),
                **({"exit_code": remote_exit_code} if remote_exit_code is not None else {}),
            },
            "complete": complete,
            "selection": filt.to_dict(),
            "stats": {
                "collected_files": collected_files,
                "collected_bytes": collected_bytes,
                "skipped_files": preflight.skipped_files,
                "skipped_bytes": preflight.skipped_bytes,
            },
            "files": inventory,
        },
    )

    verb = "Collected" if complete else "Partially collected"
    print(
        f"{verb} {collected_files} file(s) from "
        f"r2://{receipt['bucket_name']}{receipt['remote_path']} into {dest_dir}."
    )
    if remote_exit_code is not None and remote_exit_code != 0:
        print(
            f"Remote Cloudflare run {receipt['run_id']} exited with code {remote_exit_code}.",
            file=sys.stderr,
        )
        return 1
    return 0
