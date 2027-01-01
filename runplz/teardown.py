"""Bounded non-blocking and parallel VM teardown management (#521).

Once a remote stage has finished and its outputs are verified, blocking on
``gcloud compute instances delete`` / ``aws ec2 terminate-instances`` /
``brev delete`` stalls downstream DAG waves (and keeps prewarmed workers idle)
for 60+ seconds per VM.

:class:`TeardownPool` executes provider teardown commands in a bounded
background thread pool, preserves accurate ``teardown="requested"`` ->
``teardown="released"`` monitor transitions, drains pending same-zone teardowns
if a subsequent allocation hits a quota ceiling, and guarantees via
:func:`teardown_scope`, :func:`wait_for_teardowns`, and an ``atexit`` hook
that every VM and disk deletion is confirmed before the driver exits.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable, Optional

__all__ = [
    "DEFAULT_MAX_TEARDOWN_WORKERS",
    "TeardownRecord",
    "TeardownPool",
    "teardown_scope",
    "wait_for_teardowns",
    "active_teardown_pool",
    "is_async_teardown_active",
]

DEFAULT_MAX_TEARDOWN_WORKERS = 8


@dataclass(frozen=True)
class TeardownRecord:
    """Observed lifecycle record for one asynchronous VM teardown."""

    backend: str
    target: str
    action: str
    zone: Optional[str] = None
    status: str = "pending"
    started_at: float = 0.0
    completed_at: Optional[float] = None
    error: Optional[str] = None


class TeardownPool:
    """Bounded thread pool for non-blocking, parallel provider VM teardown."""

    def __init__(self, *, max_workers: int = DEFAULT_MAX_TEARDOWN_WORKERS):
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError(
                f"TeardownPool(max_workers=...) must be a positive int; got {max_workers!r}."
            )
        self._max_workers = max_workers
        self._lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._entries: list[tuple[Future[TeardownRecord], TeardownRecord]] = []
        self._closed = False

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="runplz-teardown",
            )
        return self._executor

    def submit(
        self,
        *,
        backend: str,
        target: str,
        action: str,
        release_fn: Callable[[], bool],
        zone: Optional[str] = None,
        reporter: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[bool], None]] = None,
    ) -> Future[TeardownRecord]:
        """Schedule ``release_fn`` in the background and return its Future."""
        started = time.time()
        initial = TeardownRecord(
            backend=backend,
            target=target,
            action=action,
            zone=zone,
            status="pending",
            started_at=started,
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot submit teardown to a closed TeardownPool.")
            slot_index = len(self._entries)

            def _run_release() -> TeardownRecord:
                released = False
                error_msg: Optional[str] = None
                try:
                    # Isolate from any thread-local invocation ContextVar;
                    # lifecycle updates go through the captured reporter.
                    released = bool(contextvars.Context().run(release_fn))
                except Exception as exc:  # noqa: BLE001 - background teardown must never crash pool
                    error_msg = f"{type(exc).__name__}: {exc}"
                    print(
                        f"+ warning: background {backend} {action} for {target} failed: "
                        f"{error_msg}",
                        file=sys.stderr,
                        flush=True,
                    )
                outcome = "released" if released else "failed"
                record = TeardownRecord(
                    backend=backend,
                    target=target,
                    action=action,
                    zone=zone,
                    status=outcome,
                    started_at=started,
                    completed_at=time.time(),
                    error=error_msg,
                )
                with self._lock:
                    fut_ref, _ = self._entries[slot_index]
                    self._entries[slot_index] = (fut_ref, record)
                if reporter is not None:
                    try:
                        reporter(outcome)
                    except Exception:  # noqa: BLE001 - best-effort monitor update
                        pass
                if on_done is not None:
                    try:
                        on_done(released)
                    except Exception:  # noqa: BLE001 - best-effort caller notification
                        pass
                return record

            future = self._get_executor().submit(_run_release)
            self._entries.append((future, initial))
            return future

    def _matching_entries(
        self,
        *,
        backend: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> list[tuple[Future[TeardownRecord], TeardownRecord]]:
        with self._lock:
            return [
                (fut, rec)
                for fut, rec in self._entries
                if (backend is None or rec.backend == backend)
                and (zone is None or rec.zone == zone)
            ]

    def pending_count(
        self,
        *,
        backend: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> int:
        """Return the number of in-flight teardowns matching the optional filter."""
        return sum(
            1 for fut, _ in self._matching_entries(backend=backend, zone=zone) if not fut.done()
        )

    def records(
        self,
        *,
        backend: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> tuple[TeardownRecord, ...]:
        """Return a snapshot of all recorded teardowns matching the optional filter."""
        return tuple(rec for _, rec in self._matching_entries(backend=backend, zone=zone))

    def wait(
        self,
        timeout: Optional[float] = None,
        *,
        backend: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> list[TeardownRecord]:
        """Block until all matching teardowns finish (or raise ``TimeoutError``)."""
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0
        ):
            raise ValueError(f"timeout must be a non-negative number or None; got {timeout!r}.")
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        while True:
            matching = self._matching_entries(backend=backend, zone=zone)
            pending = [fut for fut, _ in matching if not fut.done()]
            if not pending:
                return [rec for _, rec in matching]
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            done, not_done = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            if not done and not_done:
                raise TimeoutError(
                    f"Timed out waiting for {len(not_done)} background VM teardown(s) to finish."
                )

    def close(self, timeout: Optional[float] = None) -> list[TeardownRecord]:
        """Drain all pending teardowns and shut down the background worker pool."""
        try:
            return self.wait(timeout=timeout)
        finally:
            with self._lock:
                self._closed = True
                executor = self._executor
                self._executor = None
            if executor is not None:
                executor.shutdown(wait=timeout is None)

    def __enter__(self) -> "TeardownPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_DEFAULT_POOL = TeardownPool()
_SCOPED_POOL: contextvars.ContextVar[Optional[TeardownPool]] = contextvars.ContextVar(
    "runplz_teardown_pool", default=None
)


def active_teardown_pool() -> TeardownPool:
    """Return the active scoped :class:`TeardownPool`, or the process default."""
    return _SCOPED_POOL.get() or _DEFAULT_POOL


def is_async_teardown_active(cfg=None) -> bool:
    """True when non-blocking teardown is enabled by scope or backend config."""
    if _SCOPED_POOL.get() is not None:
        return True
    return bool(getattr(cfg, "async_teardown", False))


@contextlib.contextmanager
def teardown_scope(*, max_workers: int = DEFAULT_MAX_TEARDOWN_WORKERS):
    """Enable non-blocking parallel VM teardown and confirm all deletions on exit."""
    pool = TeardownPool(max_workers=max_workers)
    token = _SCOPED_POOL.set(pool)
    try:
        yield pool
    finally:
        try:
            pool.close()
        finally:
            _SCOPED_POOL.reset(token)


def wait_for_teardowns(
    timeout: Optional[float] = None,
    *,
    backend: Optional[str] = None,
    zone: Optional[str] = None,
) -> list[TeardownRecord]:
    """Wait for all pending background VM teardowns in the active and default pools."""
    scoped = _SCOPED_POOL.get()
    records: list[TeardownRecord] = []
    if scoped is not None:
        records.extend(scoped.wait(timeout=timeout, backend=backend, zone=zone))
    records.extend(_DEFAULT_POOL.wait(timeout=timeout, backend=backend, zone=zone))
    return records


def _drain_default_pool() -> None:
    try:
        _DEFAULT_POOL.wait()
    except Exception:  # noqa: BLE001 - never fail interpreter shutdown noisily
        pass


atexit.register(_drain_default_pool)
