"""Small, versioned, local invocation journal. No logs, raw paths or arguments."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

__all__ = [
    "Invocation",
    "event",
    "capture_teardown_reporter",
    "group_status",
    "groups",
    "label",
    "observe",
    "record_network",
    "replay",
    "wait_for_capacity",
    "pending_request",
    "follow_with_samples",
]

_ACTIVE: ContextVar[Invocation | None] = ContextVar("runplz_invocation", default=None)
_STATES = {
    "queued",
    "provisioning",
    "running",
    "publishing",
    "retrying",
    "cancelled",
    "succeeded",
    "failed",
    "unknown",
}
_TERMINAL = {"failed", "succeeded", "cancelled"}
_NAMES = (
    "group_id",
    "invocation_id",
    "worker_id",
    "function",
    "backend",
    "stage",
    "zone",
    "zone_id",
    "region",
    "machine",
    "gpu",
)
_COUNTS = (
    "shard",
    "attempt",
    "gpu_count",
    "capacity_attempts",
    "no_worker_created",
    "gpu_memory_gb",
    "request_valid_for_seconds",
    "queue_elapsed_seconds",
    "placement_started_at",
    "setup_seconds",
    "capacity_wait_seconds",
    "capacity_exhausted",
    "vcpus",
    "published_bytes",
    "worker_reused",
    "completed_at",
    "cache_hits",
    "cache_misses",
    "allocated_at",
    "released_at",
    "timestamp",
    "elapsed_seconds",
    "cpu_total_seconds",
    "peak_vram_mb",
    "max_rss_mb",
    "started_at",
)
_OUTCOMES = {
    "readiness": {"ready", "failed", "missing", "mismatch", "stale"},
    "setup": {"checking", "ready", "failed"},
    "allocation": {"requested", "pending", "allocated", "rejected", "uncertain", "reused"},
    "provisioning": {"spot", "on_demand", "flex_start"},
    "reason": {
        "capacity",
        "quota",
        "validation",
        "expired",
        "cancelled",
        "transport",
        "environment",
        "unknown",
    },
    "compute": {"unknown", "succeeded", "failed"},
    "delivery": {"unknown", "succeeded", "failed", "none"},
    "teardown": {"unknown", "retained", "released", "failed", "requested"},
}


def label(value):
    if value is not None and (
        not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}", value)
    ):
        raise ValueError("Use a short group or stage label without spaces or paths")
    return value


def _root():
    return (
        Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "runplz" / "groups"
    )


def groups():
    return sorted(f.stem for f in _root().glob("*.jsonl"))


def _safe(raw):
    # Apply the same whitelist when reading untrusted or older events.
    row = {"schema_version": 1}
    for key in _NAMES:
        try:
            row[key] = label(raw.get(key))
        except ValueError:
            row[key] = None
    for key in _COUNTS:
        value = raw.get(key)
        maximum = 253402300799 if key.endswith("_at") or key == "timestamp" else 1e24
        if type(value) in (int, float) and 0 <= value < maximum and math.isfinite(value):
            row[key] = value
    for key, allowed in {**_OUTCOMES, "state": _STATES}.items():
        value = raw.get(key)
        row[key] = value if isinstance(value, str) and value in allowed else "unknown"
    return row


def _append(row):
    if not row.get("group_id"):
        return
    path = _root() / (label(row["group_id"]) + ".jsonl")
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(
            path, os.O_CREAT | os.O_RDWR | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600
        )
        try:
            # An in-progress append can look like a damaged tail. Serialize
            # inspection and all writes on this journal until close(fd).
            if os.name == "posix":
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            # A truncated previous append cannot consume the next complete record.
            size = os.lseek(fd, 0, os.SEEK_END)
            prefix = ""
            if size:
                os.lseek(fd, size - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    prefix = "\n"
            record = (prefix + json.dumps(row, separators=(",", ":")) + "\n").encode()
            while record:
                written = os.write(fd, record)
                if not written:
                    raise OSError("Journal write made no progress")
                record = record[written:]
        finally:
            os.close(fd)
    except OSError as exc:
        print(f"runplz group recording unavailable ({exc.strerror})", file=sys.stderr)


def _signature(path):
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _published(path, manifest=None):
    from runplz.receipts import owns_publication

    try:
        receipt = json.loads(path.read_text())
        if manifest is not None and not owns_publication(
            manifest, receipt.get("run_id"), receipt.get("attempt_id")
        ):
            return {}
        if receipt["schema_version"] != 2 or type(receipt["delivery_ok"]) is not bool:
            return {}
        size = sum(
            f["size"]
            for d in receipt["destinations"]
            if d["status"] == "published"
            for f in d["files"]
        )
        return dict(
            publication=[receipt.get("run_id"), receipt.get("attempt_id")],
            compute=receipt["compute_status"],
            delivery="succeeded" if receipt["delivery_ok"] else "failed",
            published_bytes=size,
        )
    except (OSError, ValueError, TypeError, KeyError):
        return {}


class Invocation:
    """One logical call, kept across worker replacement and output cleanup."""

    def __init__(self, fn, shard=None):
        self.cancelled = threading.Event()
        from runplz.telemetry import Channel

        self.channel = Channel(fn.app._backend, fn.env.get("RUNPLZ_TELEMETRY") == "1")
        self._events = []
        self._event_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._waiting = False
        self.pool = fn.app.worker_pool
        backend = fn.app._backend
        cfg = fn.app.resolve_config(backend, fn) if backend else None
        self.protected_launch = bool(
            getattr(cfg, "native_environment", None) or getattr(cfg, "readiness", None)
        )
        self.dry_run = getattr(cfg, "dry_run", False)
        self.identity = dict(
            group_id=None if self.dry_run else fn.app.group_id,
            invocation_id=uuid.uuid4().hex,
            function=fn.name,
            stage=fn.stage or fn.app.stage,
            backend=backend,
            shard=shard,
            delivery="unknown" if fn.outputs else "none",
        )
        self.attempts = []
        self.row = {}
        self.emit("queued", attempt=1)

    def events(self, *, redact=True):
        """Snapshot of structured transitions, safe to read during execution."""
        if self.dry_run:
            return []
        omit = {"function", "stage", "group_id", "worker_id"} if redact else set()
        with self._event_lock:
            history = [{k: v for k, v in row.items() if k not in omit} for row in self._events]
        if self.channel.stream:
            updates = self.channel.read()["events"]
            records = [
                dict(
                    r,
                    allocation="unknown",
                    timestamp=r["observed_at"],
                    state="publishing",
                    backend=self.identity["backend"],
                )
                for r in updates
                if r["kind"] == "publication"
            ]
            history[-1:-1] = records
        return history

    def emit(self, state=None, **changes):
        placement = changes.get("machine") and state == "provisioning"
        if placement:
            changes.update(
                placement_started_at=time.time(),
                reason="unknown",
                no_worker_created=None,
                queue_elapsed_seconds=None,
                allocation="requested",
            )
        with self._event_lock:
            self.row = _safe(
                {
                    **self.identity,
                    **self.row,
                    **changes,
                    "state": state or self.row.get("state"),
                    "timestamp": time.time(),
                }
            )
            if placement:
                self.placements.append(self.row)
            elif getattr(self, "placements", None) and (
                "allocation" in changes or "teardown" in changes
            ):
                self.placements[-1] = self.row
            row = self.row
            self._events.append(row)
        _append(row)

    def cancel_wait(self):
        # Synchronize with leaving the sleep. A successful cancel means
        # the dispatch thread cannot advance to another create.
        with self._wait_lock:
            if self._waiting:
                self.cancelled.set()
            return self.cancelled.is_set()

    @contextmanager
    def cancellable(self):
        with self._wait_lock:
            self._waiting = True
        try:
            yield self.cancelled
        finally:
            with self._wait_lock:
                self._waiting = False
            if self.cancelled.is_set():
                raise CancelledError("Cancelled waiting for GCE capacity")

    def wait(self, seconds):
        with self.cancellable():
            self.emit("retrying")
            self.cancelled.wait(seconds)

    def retry(self, attempt):
        self.row = {}
        self.emit("retrying", attempt=attempt)

    def start(self, out, attempt):
        self.attempt = attempt
        self.started_mono = time.monotonic()
        self.channel.begin(out, self.identity["invocation_id"], attempt)
        self.receipt = out / ".runplz/run.json"
        self.receipt_before = _signature(self.receipt)
        self.pub = out / ".runplz/publication.json"
        self.inspect_publication = self.identity["delivery"] != "none"
        self.signature = _signature(self.pub) if self.inspect_publication else None
        self.row = {}
        self.placements = []
        self.emit("provisioning", attempt=attempt, started_at=time.time())
        self.token = _ACTIVE.set(self)

    def record(self, function, owned, detached, run_exc):
        """Finish lifecycle tracking and combine current worker and launcher measurements."""
        from runplz import performance
        from runplz.metrics import merge_metrics, read_run_metrics, update_receipt_metrics

        attached = not detached and not self.dry_run
        metrics = (read_run_metrics(owned) or {}) if attached else {}
        execution = self.finish(detached, run_exc, metrics)
        if attached and function.workload is not None:
            # Accelerator requirements have already been compiled to concrete placements.
            count = (
                function.accelerator.count
                if function.accelerator
                else (function.min_gpus if function.gpu or function.min_gpu_memory else 0)
            )
            execution["performance_sample"] = performance.observe(
                function.workload, execution, metrics, expected_count=count
            )
        if detached and not self.dry_run and run_exc is None:
            from runplz.metrics import record_execution

            record_execution(owned, execution)
        if attached and owned.is_dir():
            elapsed_s = round(max(0.0, time.monotonic() - self.started_mono), 3)
            fallback = {
                "elapsed_seconds": elapsed_s,
                "backend_state": "succeeded" if run_exc is None else "failed",
            }
            outcome = merge_metrics(fallback, metrics, {"attempts": self.attempt})
            # Bootstrap measures the callable before required delivery. The
            # launcher knows whether the entire worker process succeeded.
            if run_exc is not None:
                outcome["backend_state"] = "failed"
                code = getattr(run_exc, "returncode", None) or getattr(run_exc, "exit_code", None)
                if code:
                    outcome["exit_code"] = code
                elif outcome.get("exit_code") == 0:
                    outcome.pop("exit_code")
            update_receipt_metrics(
                owned,
                outcome,
                backend=self.identity["backend"],
                function=function.name,
                execution=execution,
                reuse_receipt=self.has_new_receipt(),
            )

    def has_new_receipt(self) -> bool:
        """Only a receipt written by this attempt can contribute backend metrics."""
        return self.receipt_before != _signature(self.receipt)

    def finish(self, detached, error, metrics):
        _ACTIVE.reset(self.token)
        fields = {
            k: metrics.get(k)
            for k in ("elapsed_seconds", "peak_vram_mb", "cpu_total_seconds", "max_rss_mb")
        }
        publication = None
        if self.inspect_publication and self.signature != _signature(self.pub):
            fields.update(_published(self.pub))
            publication = fields.pop("publication", None)
        if self.cancelled.is_set():
            result = "cancelled"
            fields["reason"] = "cancelled"
        elif detached and error is None:
            result = "running" if self.row.get("state") == "running" else "queued"
        else:
            result = (
                "failed"
                if error or fields.get("delivery") == "failed" or fields.get("compute") == "failed"
                else "succeeded"
            )
            if not error:
                fields.setdefault("compute", "succeeded")
            elif self.row["state"] == "running" and self.row["delivery"] == "none":
                fields.setdefault("compute", "failed")
        if self.pool and result in _TERMINAL:
            fields["completed_at"] = time.time()
        self.emit(result, **fields)
        attempt = {**self.row, "placements": self.placements}
        if self.channel.stream:
            self.channel.finish()
            attempt["samples"] = [
                r for r in self.channel.read()["events"] if r["attempt_id"] == self.channel.stream
            ]
        self.attempts.append(attempt)
        execution = {**self.row, "history": self.attempts}
        if not detached:
            execution["publication"] = publication
        return execution


@contextmanager
def follow_with_samples(command, remote_run):
    """Multiplex a bounded observation file with the existing SSH follower."""
    current = _ACTIVE.get()
    if not current or not remote_run or not current.channel.stream:
        yield command, {}
        return
    with current.channel.follow(command, remote_run.out_shell) as pair:
        yield pair


@contextmanager
def pending_request():
    """A provider queue can be cancelled until the dispatch thread claims it."""
    current = _ACTIVE.get()
    if current is None:
        yield threading.Event()
    else:
        with current.cancellable() as signal:
            yield signal


def wait_for_capacity(seconds):
    """Offer cancellation only while no create can be in flight."""
    current = _ACTIVE.get()
    if current is None:
        time.sleep(seconds)
    else:
        current.wait(seconds)


def event(state=None, *, allocated=False, **fields):
    """Backend lifecycle events are scoped to one dispatch thread."""
    current = _ACTIVE.get()
    if current:
        if allocated:
            fields.update(allocated_at=time.time(), allocation="allocated", no_worker_created=0)
        if fields.get("teardown") == "released":
            fields["released_at"] = time.time()
        current.emit(state, **fields)


def capture_teardown_reporter():
    """Capture a thread-safe callback that records teardown completion on the active invocation."""
    current = _ACTIVE.get()
    if current is None:
        return None

    def _report(outcome: str) -> None:
        fields: dict = {"teardown": outcome}
        if outcome == "released":
            fields["released_at"] = time.time()
        current.emit(**fields)

    return _report


_NETWORK_COUNTS = (
    "observed_at",
    "ttl_seconds",
    "projects_requested",
    "projects_covered",
    "observed_vms",
    "observed_nics",
    "stopped_vms",
    "nat_mappings",
)


def _network_record(group_id, report):
    return dict(
        schema_version=1,
        kind="network",
        group_id=label(group_id),
        coverage="observed"
        if report.get("status", report.get("coverage")) == "observed"
        else "partial",
        identity_changed=(
            isinstance(report.get("unknowns"), list) and "identity_changed" in report["unknowns"]
        )
        or report.get("identity_changed") is True,
        **{
            k: v
            for k in _NETWORK_COUNTS
            if type(v := report.get(k)) in (int, float) and 0 <= v < 1e24
        },
    )


def record_network(group_id, report):
    """Append counts only. Network observations never count as jobs."""
    _append(_network_record(group_id, report))


def observe(
    out,
    state=None,
    *,
    publication=False,
    teardown=None,
    compute=None,
    delivery=None,
    published_bytes=None,
):
    """Merge subsequent observations from an explicit status or collection command."""
    try:
        from runplz import receipts

        manifest = receipts.read(Path(out) / ".runplz/run.json")
        raw = manifest["execution"]
        row = _safe(raw)
    except (ValueError, OSError, KeyError, AttributeError, TypeError):
        return
    if not row["group_id"] or not row["invocation_id"]:
        return
    if published_bytes is not None:
        row["published_bytes"] = published_bytes
    if compute:
        row["compute"] = compute
    if delivery:
        row["delivery"] = delivery
    if teardown:
        row["teardown"] = teardown
        if teardown == "released":
            row["released_at"] = time.time()
    if publication:
        observed = _published(Path(out) / ".runplz/publication.json", manifest)
        if not observed:
            return
        row.update(observed)
        if row["delivery"] == "failed" or row["compute"] == "failed":
            state = "failed"
        elif row["delivery"] == "succeeded" and row["compute"] == "succeeded":
            state = "succeeded"
    _append(_safe({**row, "state": state or row["state"], "timestamp": time.time()}))


def replay(events, *, stale_after=900, now=None, group_id=None):
    """Fold by invocation and attempt, ordering by observation time within each."""
    now = time.time() if now is None else now
    if not math.isfinite(stale_after) or stale_after <= 0:
        raise ValueError("stale_after must be positive")
    indexed = {}
    networks = []
    for raw in events:
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            continue
        if raw.get("kind") == "network":
            if not group_id or group_id == raw.get("group_id"):
                from runplz.inventory import status

                record = _network_record(group_id, raw)
                record["stale"] = status(record, now=now) == "stale"
                networks.append(record)
            continue
        row = _safe(raw)
        if not row.get("invocation_id") or not row.get("timestamp") or not row.get("attempt"):
            continue
        if group_id and row["group_id"] != group_id:
            continue
        attempt = row["attempt"]
        job = indexed.setdefault((row["group_id"], row["invocation_id"]), {})
        prev = job.get(attempt)
        if prev:
            if prev["timestamp"] > row["timestamp"]:
                prev, row = row, prev
            if prev["state"] in _TERMINAL and row["state"] not in _TERMINAL:
                row.update({k: prev[k] for k in ("state", "compute", "delivery")})
            # A single job attempt can replace a dead VM. Preserve a release
            # across later observations of that placement only.
            same_placement = prev.get("placement_started_at") == row.get("placement_started_at")
            if same_placement and prev["teardown"] == "released":
                row["teardown"] = "released"
                row["released_at"] = prev.get("released_at", prev["timestamp"])
            if "published_bytes" in prev and "published_bytes" not in row:
                row["published_bytes"] = prev["published_bytes"]
        job[attempt] = row
    jobs = []
    for attempts in indexed.values():
        history = [attempts[k] for k in sorted(attempts)]
        job: dict = dict(history[-1], history=history)
        if job["state"] not in _TERMINAL and now - job["timestamp"] > stale_after:
            job["state"] = "stale"
        jobs.append(job)
    jobs.sort(key=lambda j: (j["history"][0].get("started_at", j["timestamp"]), j["invocation_id"]))
    active = [j for j in jobs if j["state"] in ("running", "publishing", "provisioning")]
    allocated = {}
    for j in jobs:
        worker = j.get("worker_id")
        observed = j.get("allocated_at") and not j.get("released_at")
        if worker and j.get("released_at"):
            allocated.pop(worker, None)
        elif observed and (
            j["state"] in ("running", "publishing", "provisioning")
            or (worker and j["teardown"] == "retained" and now - j["timestamp"] <= stale_after)
        ):
            allocated[worker or j["invocation_id"]] = j.get("gpu_count", 0)
    return dict(
        schema_version=1,
        group_id=group_id,
        jobs=jobs,
        networks=networks,
        counts=dict(Counter(j["state"] for j in jobs)),
        in_progress=len(active),
        known_allocated_gpus=sum(allocated.values()),
        known_published_bytes=sum(a.get("published_bytes", 0) for j in jobs for a in j["history"]),
    )


def group_status(group_id, *, stale_after=900):
    path = _root() / (label(group_id) + ".jsonl")

    def rows():
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue

    return replay(rows() if path.is_file() else (), group_id=group_id, stale_after=stale_after)
