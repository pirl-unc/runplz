"""Process-wide admission and ordered, bounded range downloads."""

from __future__ import annotations

import os
import threading
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager

from runplz.storage.errors import StorageConfigError

__all__ = ["TransferBudget", "DownloadStats", "check_cancelled", "ordered_ranges", "worker_budget"]


def check_cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError("Download cancelled")


class TransferBudget:
    """Shared request and payload limits, including completed but unwritten ranges."""

    def __init__(self, max_concurrency=8, max_bytes=128 * 1024**2):
        if type(max_concurrency) is not int or not 1 <= max_concurrency <= 64:
            raise StorageConfigError("Transfer concurrency must be between 1 and 64")
        if type(max_bytes) is not int or max_bytes < 256 * 1024:
            raise StorageConfigError("Transfer buffer must allow at least 256 KiB")
        self.max_concurrency = max_concurrency
        self.max_bytes = max_bytes
        self._available = threading.Condition()
        self._slots = max_concurrency
        self._bytes = max_bytes

    def acquire(self, size, *, block, cancel):
        if not 0 < size <= self.max_bytes:
            raise StorageConfigError("Transfer request exceeds the byte budget")
        with self._available:
            while not self._slots or self._bytes < size:
                if not block:
                    return False
                check_cancelled(cancel)
                self._available.wait(0.1)
            check_cancelled(cancel)
            self._slots -= 1
            self._bytes -= size
            return True

    def release(self, size):
        with self._available:
            self._slots += 1
            self._bytes += size
            self._available.notify_all()

    @contextmanager
    def stream(self, size, cancel):
        self.acquire(size, block=True, cancel=cancel)
        try:
            yield
        finally:
            self.release(size)


_budget_lock = threading.Lock()
_budget = None


def worker_budget():
    """Read the limits once, on first use, across all default GCS instances."""
    global _budget
    with _budget_lock:
        if _budget is None:
            try:
                concurrency = int(os.getenv("RUNPLZ_GCS_TRANSFER_CONCURRENCY", "8"))
                size = int(os.getenv("RUNPLZ_GCS_TRANSFER_BYTES", str(128 * 1024**2)))
            except ValueError as exc:
                raise StorageConfigError("GCS transfer limits must be integers") from exc
            _budget = TransferBudget(concurrency, size)
        return _budget


class DownloadStats:
    """Only local counters. Never retain request URLs, credentials or object keys."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0
        self.retries = 0
        self.verification_seconds = 0.0
        self.bytes_transferred = 0

    def received(self, size):
        with self._lock:
            self.bytes_transferred += size

    @contextmanager
    def request(self, retry=False):
        with self._lock:
            self.retries += int(retry)
            self._active += 1
            self.peak = max(self.peak, self._active)
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1


def ordered_ranges(fetch, *, size, part_size, concurrency, budget, cancel, overhead):
    """Keep a bounded sliding window. Only a consumer with no work may block on admission."""
    pending = deque()
    stop = threading.Event()
    offset = 0
    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="gcs-range")
    try:
        while pending or offset < size:
            while len(pending) < concurrency and offset < size:
                length = min(part_size, size - offset)
                reserved = length + overhead
                if not budget.acquire(reserved, block=not pending, cancel=cancel):
                    break
                try:
                    pending.append((pool.submit(fetch, offset, length, stop), reserved))
                except BaseException:
                    budget.release(reserved)
                    raise
                offset += length
            # Hold the completed future's permit through hashing and writing.
            yield pending[0][0].result()
            budget.release(pending.popleft()[1])
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        while pending:
            budget.release(pending.popleft()[1])
