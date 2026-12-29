"""Application-scoped worker leases. A worker belongs to exactly one scope."""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import asdict, dataclass

from runplz.backends import registry

__all__ = ["WorkerReuse", "WorkerLost", "WorkerPool"]


class WorkerLost(RuntimeError):
    """The caller must restore a committed input or rerun the named producer."""


@dataclass(frozen=True)
class WorkerReuse:
    """Bounded reuse of compatible placements, with optional hard worker affinity."""

    lifetime_seconds: int
    idle_seconds: int
    max_concurrency: int = 1
    affinity: str = "prefer"
    share_scratch: bool = False
    preserve_on_error: bool = True
    single_use: bool = False

    def __post_init__(self):
        for value in (self.lifetime_seconds, self.idle_seconds, self.max_concurrency):
            if type(value) is not int or value <= 0:
                raise ValueError("Worker limits must be positive integers")
        if (
            not 30 <= self.lifetime_seconds <= 120 * 86400
            or self.idle_seconds > self.lifetime_seconds
        ):
            raise ValueError("Use a 30s–120d lifetime and an idle timeout within it")
        if self.affinity not in ("prefer", "require"):
            raise ValueError("Worker affinity must be prefer or require")
        if self.affinity == "require" and self.max_concurrency != 1:
            raise ValueError("Same-worker affinity requires max_concurrency=1")
        for name in ("share_scratch", "preserve_on_error", "single_use"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.single_use and self.affinity == "require":
            raise ValueError("single_use cannot guarantee same-worker affinity across calls")
        if self.share_scratch and self.affinity != "require":
            raise ValueError("Shared scratch requires hard same-worker affinity")

    def validate(self, backend, cfg, detached):
        if not backend or not registry.get(backend).supports_reuse:
            raise ValueError(f"{backend} does not support scoped worker reuse")
        if (
            not cfg
            or detached
            or cfg.dry_run
            or cfg.on_finish == "leave"
            or (not cfg.use_docker and not cfg.native_environment)
        ):
            raise ValueError(
                "Worker reuse requires attached GCE Docker or a NativeEnvironment with cleanup"
            )

    def validate_candidates(self, fn, candidates):
        from runplz.backends.provisioning import GCP_GPUS, resolve_gpu_labels

        if fn.accelerator:
            from runplz.accelerators import resolve

            fn, _ = resolve(fn, "gcp")
        labels = resolve_gpu_labels(fn, GCP_GPUS) if fn.gpu or fn.min_gpu_memory else ()
        for c in candidates:
            if (
                not c["vcpus"]
                or c["vcpus"] < (fn.min_cpu or 0)
                or c["memory_gb"] < (fn.min_memory or 0)
            ):
                raise ValueError("Unverified CPU or memory capacity for worker reuse")
            if (c["boot_gb"] or 0) < (fn.min_disk or 0):
                raise ValueError("Insufficient boot disk for worker reuse")
            if labels and (c["gpu"] not in labels or c["gpu_count"] != fn.min_gpus):
                raise ValueError("Incompatible accelerator for worker reuse")
        for spec in (fn.volumes or {}).values():
            source = getattr(spec, "source", None)
            if getattr(source, "scheme", None) == "worker":
                raise ValueError("Use explicit shared scratch for worker-local files")

    def describe(self, *, on_finish="delete"):
        action = "STOP" if self.preserve_on_error or on_finish == "stop" else "DELETE"
        return {**asdict(self), "deadline_action": action, "calls_per_worker": 1}


class _Worker:
    def __init__(self, key, lifetime):
        self.lifetime = lifetime
        self.id = uuid.uuid4().hex
        self.key = key
        self.started = time.monotonic()
        self.idle_since = self.started
        self.allocated_at = None
        self.connection = None
        self.meta = {}
        self.release = None
        self.timer = None
        self.busy = True
        self.receipts = []
        self.cache_dir = None
        self.cache_python = "python3"
        # A queue per VM keeps batches ordered without letting one slow VM
        # occupy another worker's transfer slot. Threads start on first use.
        self.transfers = ThreadPoolExecutor(max_workers=1)
        self.prestaged = False
        self.prefetch_cancel = threading.Event()

    def remaining(self):
        return self.lifetime - (time.monotonic() - self.started)


class WorkerPool:
    """One scope per bound App. Only idle workers can be transferred or retired."""

    def __init__(self, app, policy):
        self.app = app
        self.policy = policy
        self._lock = threading.Condition()
        self._workers: list[_Worker] = []
        self._closed = False
        self._closing = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=policy.max_concurrency)
        self._warming = set()
        self._lifetime = policy.lifetime_seconds
        self._producer = None
        self.outputs = []

    def __enter__(self):
        if self.app.worker_pool is not None or self._closed:
            raise ValueError("Worker scopes cannot be nested or reopened")
        cfg = self.app.resolve_config(self.app._backend) if self.app._backend else None
        self.policy.validate(
            self.app._backend,
            cfg,
            self.app._backend_kwargs.get("detach", getattr(cfg, "detach", False)),
        )
        bound = self.app._backend_kwargs.get("worker_lifetime_seconds")
        self._lifetime = (
            min(self.policy.lifetime_seconds, bound) if bound else self.policy.lifetime_seconds
        )
        self.app.worker_pool = self
        return self

    def warm(self, fn):
        """Prepare one worker asynchronously. The returned Future yields its worker ID.

        No invocation or output receipt is created. The next compatible call
        still acquires a lease and checks worker health.
        """
        from runplz.backends import gcp

        with self._lock:
            if self._closed or self.app.worker_pool is not self or fn.app is not self.app:
                raise ValueError("Warm a function of this App inside its active worker scope")
            if len(self._warming) >= self.policy.max_concurrency:
                raise ValueError("Worker warm-up limit reached")
            _, _, concrete = self.app._validate_dispatch_target(fn)
            future = self._executor.submit(
                gcp.run,
                self.app,
                concrete,
                (),
                {},
                pool=self,
                detach=self.app._backend_kwargs.get("detach"),
                worker_lifetime_seconds=self._lifetime,
                warm_cancel=self._closing,
            )
            self._warming.add(future)
            future.add_done_callback(self._warmed)
            return future

    def prestage(self, worker_id, bindings):
        """Fetch verified files during an idle period. Return a Future yielding None.

        Pass the ID returned by warm() and a mapping of names to SHA-256-pinned
        StorageRefs or handoff records (uri, sha256, optional version/profile).
        Names are labels, never paths on the worker. Submit additional batches as
        inputs become ready. Leasing or retiring the worker cancels unfinished
        batches without waiting for them. Already verified entries remain usable.
        """
        from runplz.backends import prestage

        request = prestage.prepare(bindings)
        with self._lock:
            if self._closed or self.app.worker_pool is not self:
                raise ValueError("Pre-stage inside the active worker scope")
            worker = next((w for w in self._workers if w.id == worker_id), None)
            if not worker or worker.busy or not worker.cache_dir or self._expired(worker):
                raise WorkerLost("Pre-staging requires an idle warmed worker in this pool")
            worker.prestaged = True
            return worker.transfers.submit(self._prestage, worker, request, worker.prefetch_cancel)

    @staticmethod
    def _prestage(worker, request, cancel):
        from runplz.backends import prestage

        if cancel.is_set():
            raise CancelledError()
        prestage.transfer(worker.connection, worker.cache_python, worker.cache_dir, request, cancel)
        if cancel.is_set():
            raise CancelledError()

    def _warmed(self, future):
        with self._lock:
            self._warming.discard(future)

    def archive_attempt(self, path, attempt):
        """Preserve the failed output and keep the pool's output index in sync."""
        from runplz.storage.runtime import archive_attempt_output

        with self._lock:
            index = self.outputs.index(path)
            self.outputs[index] = archive_attempt_output(path, attempt)

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._closing.set()
            self._lock.notify_all()
            workers = list(self._workers)
            for worker in workers:
                worker.prefetch_cancel.set()
        try:
            for worker in workers:
                self._expire(worker)
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
            for worker in workers:
                worker.transfers.shutdown(wait=True, cancel_futures=True)
            self.app.worker_pool = None

    def _expired(self, worker):
        now = time.monotonic()
        return worker.remaining() <= 0 or now - worker.idle_since >= self.policy.idle_seconds

    def _retire(self, worker, *, preserve=False, current=False):
        worker.prefetch_cancel.set()
        worker.transfers.shutdown(wait=False, cancel_futures=True)
        try:
            if worker.release:
                # Only the current call owns synchronous teardown events. An
                # evicted or idle VM can belong to a different invocation.
                preserve = preserve and self.policy.preserve_on_error
                if current:
                    worker.release(preserve)
                else:
                    contextvars.Context().run(worker.release, preserve)
        finally:
            with self._lock:
                self._workers.remove(worker)
                self._lock.notify_all()

    def _expire(self, worker):
        with self._lock:
            if worker not in self._workers or worker.busy:
                return
            if not self._closed and not self._expired(worker):
                return
            worker.busy = True
            worker.prefetch_cancel.set()
            worker.timer.cancel()
        self._retire(worker)

    def expire_idle(self):
        """Retire all idle workers past their deadline immediately."""
        with self._lock:
            workers = list(self._workers)
        for worker in workers:
            self._expire(worker)

    def _acquire(self, key, lifetime):
        with self._lock:
            while True:
                if self._closed:
                    raise WorkerLost("Worker scope closed before dispatch")
                idle = [w for w in self._workers if not w.busy]
                eligible = [w for w in idle if w.key == key and not self._expired(w)]
                if eligible or idle and len(self._workers) >= self.policy.max_concurrency:
                    worker = (eligible or idle)[0]
                    worker.busy = True
                    worker.prefetch_cancel.set()
                    assert worker.timer
                    worker.timer.cancel()
                    return worker
                if len(self._workers) < self.policy.max_concurrency:
                    if self.policy.affinity == "require" and self._producer:
                        raise WorkerLost(
                            f"Worker lost or expired. Restore a committed input or "
                            f"rerun producer {self._producer} in a new scope."
                        )
                    worker = _Worker(key, min(self._lifetime, lifetime or self._lifetime))
                    self._workers.append(worker)
                    return worker
                self._lock.wait()

    def _idle(self, worker, *, after_call=False):
        with self._lock:
            remaining = worker.remaining()
            if not self._closed and remaining > 0 and not (after_call and self.policy.single_use):
                worker.busy = False
                worker.prefetch_cancel = threading.Event()
                worker.idle_since = time.monotonic()
                worker.timer = threading.Timer(
                    min(remaining, self.policy.idle_seconds), self._expire, (worker,)
                )
                worker.timer.daemon = True
                worker.timer.start()
                self._lock.notify_all()
                return
        self._retire(worker, current=after_call)

    @contextlib.contextmanager
    def lease(self, key, producer, healthy, *, lifetime=None):
        while True:
            worker = self._acquire(key, lifetime)
            if worker.connection is None:
                break
            if worker.key != key and self.policy.affinity == "require":
                self._idle(worker)
                raise ValueError("Incompatible resources or placement for required worker")
            try:
                if worker.key == key and not self._expired(worker) and healthy(worker.meta):
                    break
            except BaseException:
                self._retire(worker, preserve=True)
                raise
            self._retire(worker)
        after_call = producer is not None
        try:
            yield worker
        except BaseException:
            self._retire(worker, preserve=after_call or bool(worker.receipts), current=after_call)
            raise
        else:
            self._producer = self._producer or producer
            self._idle(worker, after_call=after_call)
