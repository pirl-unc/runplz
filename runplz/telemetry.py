"""Optional, bounded observations separate from command output and job control."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import stat
import threading
import time
from collections import deque
from contextvars import ContextVar
from pathlib import Path

__all__ = ["emit", "Channel", "progress", "timed", "measure", "Progress"]

_KINDS = {"admit", "wait", "release", "sample", "publication"}
_REASONS = {"cpu", "ram", "disk", "gpu", "vram", "quota", "dependency", "unknown"}
_PHASES = ("digest", "upload", "retry", "verification", "manifest")
_METRICS = {"cpu", "ram_bytes", "disk_bytes", "gpu", "vram_bytes", "gpu_percent", "cpu_percent"}
_PROGRESS = {p + "_seconds" for p in _PHASES} | {"uploaded_bytes", "retries", "last_progress_at"}
_LIMIT = 8192
_LINE = 1024
_lock = threading.Lock()
_counter = 0
_last = {}


def _numbers(d, keys):
    if not isinstance(d, dict):
        return {}
    return {
        k: v
        for k, v in d.items()
        if k in keys and type(v) in (float, int) and 0 <= v < 1e24 and math.isfinite(v)
    }


def _clean(data):
    if not isinstance(data, dict) or data.get("kind") not in _KINDS:
        return None
    row = dict(kind=data["kind"])
    if row["kind"] == "publication":
        return {**row, **_numbers(data, _PROGRESS)}
    task = data.get("task")
    if not isinstance(task, str) or not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_-]{0,47}", task):
        return None
    reason = data.get("reason")
    return dict(
        row,
        task=task,
        reason=reason if reason in _REASONS else "unknown",
        requested=_numbers(data.get("requested"), _METRICS),
        observed=_numbers(data.get("observed"), _METRICS),
    )


def emit(kind, task, *, requested=None, observed=None, reason=None):
    """Best-effort worker API. Use short, non-sensitive application labels."""
    return _send(dict(kind=kind, task=task, requested=requested, observed=observed, reason=reason))


def _send(data):
    global _counter
    stream = os.environ.get("RUNPLZ_STREAM_ID", "")
    if not re.fullmatch("[a-f0-9]{32}-[0-9]+", stream):
        return False
    try:
        row = _clean(data)
        if not row:
            return False
        with _lock:
            now = time.time()
            kind = row["kind"]
            if _counter >= _LIMIT or (kind == "sample" and now - _last.get(kind, 0) < 0.2):
                return False
            _last[kind] = now
            _counter += 1
            payload = (
                json.dumps(
                    dict(row, sequence=_counter, attempt_id=stream, observed_at=now),
                    separators=(",", ":"),
                ).encode()
                + b"\n"
            )
            if len(payload) > _LINE:
                return False
            path = Path(os.environ["RUNPLZ_OUT"]) / ".runplz" / (stream + ".jsonl")
            path.parent.mkdir(exist_ok=True, parents=True)
            fd = os.open(
                path,
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
                0o644,
            )
            try:
                return os.write(fd, payload) == len(payload)
            finally:
                os.close(fd)
    except (KeyError, OSError, TypeError, ValueError):
        return False


class Channel:
    """Deduplicate by worker identity and sequence. A cursor orders driver arrivals."""

    def __init__(self, backend, enabled):
        self.status = (
            "disabled"
            if not enabled
            else "active"
            if backend in ("local", "gcp", "aws", "ssh", "brev")
            else "unsupported"
        )
        self.stream = None
        self.rows = deque(maxlen=256)
        self.cursor = 0
        self.lock = threading.RLock()
        self.seen = set()
        self.path = None
        self.missed = 0

    def begin(self, out, invocation, attempt):
        if self.status not in ("active", "finished"):
            return
        with self.lock:
            self.status = "active"
            self.missed += self._gaps()
            self.seen.clear()
            self.stream = f"{invocation}-{attempt}"
            self.path = out / ".runplz" / (self.stream + ".jsonl")
            self.pos = 0

    def _gaps(self):
        return max(self.seen, default=0) - len(self.seen)

    def ingest(self, line):
        try:
            if len(line) > _LINE:
                return
            raw = json.loads(line)
            row = _clean(raw)
            if not row:
                return
            seq = raw["sequence"]
            stamp = raw["observed_at"]
            if (
                type(seq) is not int
                or not 1 <= seq <= _LIMIT
                or type(stamp) not in (int, float)
                or not 0 < stamp < 253402300799
            ):
                return
            with self.lock:
                if raw["attempt_id"] != self.stream or seq in self.seen:
                    return
                self.seen.add(seq)
                self.cursor += 1
                self.rows.append(
                    dict(
                        row,
                        attempt_id=self.stream,
                        sequence=seq,
                        observed_at=stamp,
                        cursor=self.cursor,
                    )
                )
        except (KeyError, ValueError, TypeError, RecursionError):
            pass

    def refresh(self, *, final=False):
        with self.lock:
            if not self.path:
                return
            try:
                if not stat.S_ISREG(self.path.lstat().st_mode):
                    return
                with self.path.open("rb") as src:
                    src.seek(0 if final else self.pos)
                    for _ in range(_LIMIT if final else 128):
                        line = src.readline(_LINE + 1)
                        if not line.endswith(b"\n"):
                            break
                        self.ingest(line)
                        self.pos = src.tell()
            except OSError:
                pass

    def finish(self):
        if self.stream:
            self.refresh(final=True)
            self.status = "finished"

    def read(self, cursor=0):
        self.refresh()
        with self.lock:
            now = time.time()
            records = [json.loads(json.dumps(r)) for r in self.rows if r["cursor"] > cursor]
            return dict(
                status=self.status,
                cursor=self.cursor,
                events=records,
                dropped=max(0, self.cursor - len(self.rows) - cursor),
                gaps=self.missed + self._gaps(),
                saturated=_LIMIT in self.seen,
                age_seconds=max(0, now - max(r["observed_at"] for r in self.rows))
                if self.rows
                else None,
            )

    @contextlib.contextmanager
    def follow(self, command, out):
        """Use stdout only for a separate data file. Forward ordinary logs to stderr."""
        if not self.stream:
            yield command, {}
            return
        try:
            read, write = os.pipe()
        except OSError:
            yield command, {}
            return

        def consume():
            with os.fdopen(read, "rb") as src:
                while line := src.readline(_LINE + 1):
                    self.ingest(line)

        thread = threading.Thread(target=consume, daemon=True)
        try:
            thread.start()
        except RuntimeError:
            os.close(read)
            os.close(write)
            yield command, {}
            return
        try:
            # Same SSH process. Reconnects safely replay the bounded file.
            path = f"{out}/.runplz/{self.stream}.jsonl"
            wrapped = (
                f'tail -n +1 -F -- "{path}" 2>/dev/null & watcher=$!; '
                "trap 'kill $watcher 2>/dev/null || :' EXIT; "
                f"( {command} ) >&2"
            )
            yield wrapped, {"stdout": write}
        finally:
            os.close(write)
            thread.join(timeout=0.25)


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.data: dict[str, float] = {k: 0 for k in _PROGRESS}
        self.sent = 0.0

    def add(self, *, final=False, **values):
        with self.lock:
            for k, v in values.items():
                self.data[k] += v
            if values.get("uploaded_bytes"):
                self.data["last_progress_at"] = time.time()
            now = time.monotonic()
            if final or now - self.sent >= 1:
                _send(dict(self.data, kind="publication"))
                self.sent = now


_active: ContextVar[Progress | None] = ContextVar("publication_progress", default=None)


@contextlib.contextmanager
def measure():
    stats = Progress()
    token = _active.set(stats)
    try:
        yield stats
    finally:
        stats.add(final=True)
        _active.reset(token)


def progress(**values):
    if stats := _active.get():
        stats.add(**values)


@contextlib.contextmanager
def timed(stage):
    start = time.monotonic()
    try:
        yield
    finally:
        progress(**{stage + "_seconds": time.monotonic() - start})
