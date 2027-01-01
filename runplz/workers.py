"""Application-scoped worker leases. A worker belongs to exactly one scope."""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import threading
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

from runplz.backends import registry

__all__ = ["WorkerReuse", "WorkerLost", "WorkerPool"]


class WorkerLost(RuntimeError):
    """The caller must restore a committed input or rerun the named producer."""


@dataclass(frozen=True, init=False)
class WorkerReuse:
    """Limit the VMs and simultaneous calls in one attached worker scope.

    Parameters
    ----------
    lifetime_seconds : int
        Stop accepting new work after this many seconds. Only GCE also
        enforces a hard provider deadline.
    idle_seconds : int
        Retire the VM this long after the last call finishes.
    max_workers : int
        Maximum number of VMs, including ones being started or retired.
        The original max_concurrency spelling and positional order still work.
    calls_per_worker : int
        Number of concurrent Docker calls per VM. Each has its own output
        directory and, for GPU requests, its own devices.
    """

    lifetime_seconds: int
    idle_seconds: int
    max_concurrency: int
    affinity: str
    share_scratch: bool
    preserve_on_error: bool
    single_use: bool
    calls_per_worker: int

    def __init__(
        self,
        lifetime_seconds: int = 7200,
        idle_seconds: int = 300,
        max_concurrency: int | None = None,
        affinity: str = "prefer",
        share_scratch: bool = False,
        preserve_on_error: bool = True,
        single_use: bool = False,
        calls_per_worker: int = 1,
        *,
        max_workers: int | None = None,
    ):
        # Keep one stored field so dataclasses.replace and older serialized
        # configurations retain the original constructor contract.
        if max_workers is not None:
            if max_concurrency is not None:
                raise ValueError("Specify only one of max_workers and max_concurrency")
            max_concurrency = max_workers
        object.__setattr__(
            self, "max_concurrency", 1 if max_concurrency is None else max_concurrency
        )
        object.__setattr__(self, "lifetime_seconds", lifetime_seconds)
        object.__setattr__(self, "idle_seconds", idle_seconds)
        object.__setattr__(self, "affinity", affinity)
        object.__setattr__(self, "share_scratch", share_scratch)
        object.__setattr__(self, "preserve_on_error", preserve_on_error)
        object.__setattr__(self, "single_use", single_use)
        object.__setattr__(self, "calls_per_worker", calls_per_worker)
        if type(self.calls_per_worker) is not int or self.calls_per_worker < 1:
            raise ValueError("calls_per_worker must be a positive integer")
        if self.calls_per_worker > 1 and (self.single_use or self.share_scratch):
            raise ValueError("calls_per_worker > 1 conflicts with single_use or shared scratch")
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
            raise ValueError("Same-worker affinity requires max_workers=1")
        for name in ("share_scratch", "preserve_on_error", "single_use"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.single_use and self.affinity == "require":
            raise ValueError("single_use cannot guarantee same-worker affinity across calls")
        if self.share_scratch and self.affinity != "require":
            raise ValueError("Shared scratch requires hard same-worker affinity")

    @property
    def max_workers(self) -> int:
        """Maximum VMs in the scope, independent of the shard concurrency limit."""
        return self.max_concurrency

    def validate(self, backend, cfg, detached):
        if not backend or not registry.get(backend).supports_reuse:
            raise ValueError(f"{backend} does not support scoped worker reuse")
        if not cfg or detached or getattr(cfg, "dry_run", False) or cfg.on_finish == "leave":
            raise ValueError("Worker reuse requires attached VM execution with cleanup")
        if backend == "brev" and cfg.mode != "vm":
            raise ValueError("Brev worker reuse requires BrevConfig(mode='vm')")
        if not cfg.use_docker and not (
            backend == "gcp" and cfg.native_environment and self.calls_per_worker == 1
        ):
            raise ValueError("Use Docker for VM pools or a single-call GCE NativeEnvironment")

    def placement_function(self, fn):
        """Size a VM for all slots. Keep per-call runtime requirements unchanged."""
        n = self.calls_per_worker
        if n == 1:
            return fn
        options = dict(min_cpu=math.ceil((fn.min_cpu or 1) * n))
        for name in ("min_memory", "min_disk", "local_nvme_gb"):
            value = getattr(fn, name)
            if value is not None:
                options[name] = value * n
        if fn.accelerator:
            options["accelerator"] = replace(fn.accelerator, count=fn.accelerator.count * n)
        elif fn.gpu or fn.min_gpu_memory:
            options["min_gpus"] = fn.min_gpus * n
        return fn.with_options(**options)

    def validate_candidates(self, fn, candidates):
        from runplz.backends.provisioning import AWS_GPUS, GCP_GPUS, resolve_gpu_labels

        backend = candidates[0]["provider"]
        # Brev's live selector uses the aggregate requirements. Pinned
        # Brev types have no offline capacity catalogue.
        if backend != "brev":
            if fn.accelerator:
                from runplz.accelerators import resolve

                fn, _ = resolve(fn, backend)
            table = GCP_GPUS if backend == "gcp" else AWS_GPUS
            labels = resolve_gpu_labels(fn, table) if fn.gpu or fn.min_gpu_memory else ()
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

    def describe(self, *, on_finish="delete", backend="gcp"):
        action = "STOP" if self.preserve_on_error or on_finish == "stop" else "DELETE"
        return {**asdict(self), "deadline_action": action if backend == "gcp" else None}


class _Worker:
    def __init__(self, key, lifetime, condition):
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
        self.condition = condition
        self.slots: set[int] = set()
        self.ready = False
        self.draining = False
        self.preserve = False
        self.build_lock = threading.Lock()
        self.built_images: set[str] = set()
        self.initialized = False
        self.launch_attempted = False
        self.scratch = None
        self.receipts = []
        self.cache_dir = None
        self.cache_python = "python3"
        # A queue per VM keeps batches ordered without letting one slow VM
        # occupy another worker's transfer slot. Threads start on first use.
        self.transfers = ThreadPoolExecutor(max_workers=1)
        self.prestaged = False
        self.prefetch_cancel = threading.Event()

    @property
    def busy(self):
        return bool(self.slots) or self.draining

    def mark_ready(self):
        """Publish the connection only after exclusive host setup finishes."""
        with self.condition:
            self.ready = True
            self.condition.notify_all()

    def remaining(self):
        return self.lifetime - (time.monotonic() - self.started)


class WorkerPool:
    """One scope per bound App. Only idle workers can be transferred or retired."""

    def __init__(self, app, policy):
        self.app = app
        self.policy = policy
        self._lock = threading.Condition()
        self._workers: list[_Worker] = []
        self._waiting = []
        self._closed = False
        self._unconfirmed_worker = None
        self._closing = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=policy.max_workers)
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
        if self.app._backend_kwargs.get("instance") is not None:
            raise ValueError("Brev worker pools create their own VMs. Omit instance=.")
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
            if self.app._backend != "gcp":
                raise ValueError("Explicit worker warm-up is supported only on GCP")
            if len(self._warming) >= self.policy.max_workers:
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
            archived = archive_attempt_output(path, attempt)
            self.outputs[index] = archived
            for worker in self._workers:
                if path in worker.receipts:
                    worker.receipts[worker.receipts.index(path)] = archived

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._closing.set()
            self._lock.notify_all()
            workers = list(self._workers)
            for worker in workers:
                worker.prefetch_cancel.set()
        try:
            self._expire_many(workers)
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
            for worker in workers:
                worker.transfers.shutdown(wait=True, cancel_futures=True)
            self.app.worker_pool = None

    def _expire_many(self, workers):
        if len(workers) <= 1:
            for worker in workers:
                self._expire(worker)
            return
        with ThreadPoolExecutor(
            max_workers=min(8, len(workers)),
            thread_name_prefix="runplz-pool-retire",
        ) as pool:
            futures = [pool.submit(self._expire, worker) for worker in workers]
            for fut in futures:
                fut.result()

    def _expired(self, worker):
        now = time.monotonic()
        return worker.remaining() <= 0 or now - worker.idle_since >= self.policy.idle_seconds

    def _retire(self, worker, *, preserve=False, current=False):
        worker.prefetch_cancel.set()
        worker.transfers.shutdown(wait=False, cancel_futures=True)
        cfg = worker.key[0] if isinstance(worker.key, tuple) and worker.key else None
        preserve = preserve and self.policy.preserve_on_error
        from runplz import monitor
        from runplz.teardown import active_teardown_pool, is_async_teardown_active

        if worker.release and not preserve and is_async_teardown_active(cfg):
            release_fn = worker.release
            receipts = list(worker.receipts)
            meta = worker.meta or {}
            backend = self.app._backend or "worker"
            target = (
                meta.get("instance") or meta.get("instance_id") or meta.get("name") or worker.id
            )
            zone = meta.get("zone")
            action = getattr(cfg, "on_finish", "delete")
            reporter = monitor.capture_teardown_reporter() if current else None
            if current:
                monitor.event(teardown="requested")
            for path in receipts:
                monitor.observe(path, teardown="requested")

            def _on_done(ok: bool) -> None:
                for path in receipts:
                    monitor.observe(path, teardown="released" if ok else "failed")
                if not ok:
                    with self._lock:
                        self._unconfirmed_worker = worker.id
                        self._lock.notify_all()

            try:
                active_teardown_pool().submit(
                    backend=backend,
                    target=str(target),
                    action=str(action),
                    zone=zone,
                    release_fn=lambda: bool(release_fn(False)),
                    reporter=reporter,
                    on_done=_on_done,
                )
            except Exception:
                # Fall back to synchronous teardown if submission failed.
                pass
            else:
                with self._lock:
                    if worker in self._workers:
                        self._workers.remove(worker)
                    self._lock.notify_all()
                return

        released = worker.release is None
        try:
            if worker.release:
                # Only the current call owns synchronous teardown events. An
                # evicted or idle VM can belong to a different invocation.
                if current:
                    released = worker.release(preserve)
                else:
                    released = contextvars.Context().run(worker.release, preserve)
                for path in worker.receipts:
                    monitor.observe(path, teardown="released" if released else "failed")
        finally:
            with self._lock:
                # A failed or interrupted teardown can leave a billable VM.
                # Wake waiters and refuse further admissions in this scope.
                # The just-completed call must not be retried for this.
                if not released:
                    self._unconfirmed_worker = worker.id
                if worker in self._workers:
                    self._workers.remove(worker)
                self._lock.notify_all()

    def _expire(self, worker):
        with self._lock:
            if worker not in self._workers or worker.busy:
                return
            if not self._closed and not self._expired(worker):
                return
            worker.draining = True
            worker.prefetch_cancel.set()
            worker.timer.cancel()
        self._retire(worker)

    def expire_idle(self):
        """Retire all idle workers past their deadline immediately."""
        with self._lock:
            workers = list(self._workers)
        self._expire_many(workers)

    def _acquire(self, key, lifetime, *, warm):
        with self._lock:
            self._waiting.append(key)
            try:
                while True:
                    if self._closed:
                        raise WorkerLost("Worker scope closed before dispatch")
                    if self._unconfirmed_worker:
                        raise WorkerLost(
                            f"Could not confirm cleanup of worker {self._unconfirmed_worker}. "
                            "Check the provider for running VMs before starting a new scope."
                        )
                    worker = self._select(key, lifetime, warm)
                    if worker is not None:
                        first = not worker.slots
                        if first:
                            worker.prefetch_cancel.set()
                            if worker.timer:
                                worker.timer.cancel()
                        slot = next(
                            i for i in range(self.policy.calls_per_worker) if i not in worker.slots
                        )
                        worker.slots.add(slot)
                        return worker, slot, first
                    self._lock.wait()
            finally:
                self._waiting.remove(key)

    def _select(self, key, lifetime, warm):
        # Reserve the other slots on a booting VM before starting another
        # one. Enough queued calls can still start several VMs in parallel.
        idle = []
        compatible = None
        pending_slots = 0
        for worker in self._workers:
            if not worker.busy:
                idle.append(worker)
                if worker.key == key and not self._expired(worker):
                    compatible = worker
            elif (
                not warm
                and not worker.draining
                and worker.key == key
                and worker.remaining() > 0
                and len(worker.slots) < self.policy.calls_per_worker
            ):
                if worker.ready:
                    return worker
                pending_slots += self.policy.calls_per_worker - len(worker.slots)
        if pending_slots and pending_slots >= self._waiting.count(key):
            return None
        if compatible:
            return compatible
        if len(self._workers) >= self.policy.max_workers:
            return idle[0] if idle else None
        if self.policy.affinity == "require" and self._producer:
            raise WorkerLost(
                f"Worker lost or expired. Restore a committed input or "
                f"rerun producer {self._producer} in a new scope."
            )
        worker = _Worker(key, min(self._lifetime, lifetime or self._lifetime), self._lock)
        self._workers.append(worker)
        return worker

    def _finish(self, worker, slot, *, producer=None, failed=False, preserve=False):
        with self._lock:
            worker.slots.remove(slot)
            worker.preserve |= preserve
            remaining = worker.remaining()
            worker.draining |= (
                failed
                or self._closed
                or remaining <= 0
                or (producer is not None and self.policy.single_use)
            )
            if not failed:
                self._producer = self._producer or producer
            retire = worker.draining and not worker.slots
            if not worker.draining and not worker.slots:
                worker.ready = False
                worker.prefetch_cancel = threading.Event()
                worker.idle_since = time.monotonic()
                worker.timer = threading.Timer(
                    min(remaining, self.policy.idle_seconds), self._expire, (worker,)
                )
                worker.timer.daemon = True
                worker.timer.start()
            self._lock.notify_all()
        if retire:
            self._retire(worker, preserve=worker.preserve, current=producer is not None)
        elif producer is not None:
            from runplz import monitor

            monitor.event(teardown="retained")

    @contextlib.contextmanager
    def lease(self, key, producer, healthy, *, lifetime=None, manifest=None):
        """Reserve one slot. Warm-up and the first health check are exclusive."""
        while True:
            worker, slot, first = self._acquire(key, lifetime, warm=producer is None)
            if not first or worker.connection is None:
                break
            if worker.key != key and self.policy.affinity == "require":
                self._finish(worker, slot)
                raise ValueError("Incompatible resources or placement for required worker")
            try:
                if worker.key == key and not self._expired(worker) and healthy(worker.meta):
                    break
            except BaseException:
                self._finish(worker, slot, failed=True, preserve=True)
                raise
            self._finish(worker, slot, failed=True)
        try:
            if manifest is not None:
                manifest.update(
                    id=worker.id,
                    shared=self.policy.share_scratch,
                    reused=worker.connection is not None,
                )
                if self.policy.calls_per_worker > 1:
                    manifest.update(slot=slot, calls_per_worker=self.policy.calls_per_worker)
                if worker.prestaged:
                    manifest["prestage_cache"] = worker.cache_dir
            yield worker
        except BaseException:
            self._finish(
                worker,
                slot,
                producer=producer,
                failed=True,
                preserve=producer is not None or bool(worker.receipts),
            )
            raise
        else:
            self._finish(worker, slot, producer=producer)

    @contextlib.contextmanager
    def call(self, fn, outputs_dir, healthy, *, warm=False, **options):
        """Lease the planned VM and verify the individual call before returning its slot."""
        from runplz import monitor
        from runplz.storage.runtime import function_outputs

        backend = fn.app._backend
        plan = fn.plan(reuse=self.policy, **options)
        if not plan["ok"]:
            raise ValueError(plan["worker"].get("error") or plan["blocked_reasons"])
        cfg = fn.app.resolve_config(backend, fn)
        first = plan["candidates"][0]
        lifetime = plan["worker"]["lifetime"]["worker_lifetime_seconds"]
        key = (
            cfg,
            plan["worker"]["placement"],
            first["boot_gb"],
            first["local_ssd_gb"],
            first["scratch_gb"],
            lifetime,
        )
        if backend == "brev":
            key += (fn.min_cpu, fn.min_memory, fn.min_disk, fn.gpu, fn.min_gpu_memory, fn.min_gpus)
        lease = {}
        with self.lease(
            key, None if warm else fn.name, healthy, lifetime=lifetime, manifest=lease
        ) as worker:
            monitor.event(worker_id=worker.id, worker_reused=int(lease["reused"]))
            if not warm:
                host_out = (fn.app.require_repo_root() / outputs_dir).resolve()
                with self._lock:
                    worker.receipts.append(host_out)
            yield worker, lease, self.policy.placement_function(fn)
            if warm:
                return
            required = [dest for dest in function_outputs(fn) if dest.required]
            if required:
                from runplz.storage.publication import read_publication_receipt

                receipt = read_publication_receipt(host_out / ".runplz/publication.json")
                manifest = json.loads((host_out / ".runplz/run.json").read_text())
                if (
                    receipt.run_id != manifest["run_id"]
                    or not receipt.delivery_ok
                    or any(receipt.destination(d.name).status != "published" for d in required)
                ):
                    raise RuntimeError("Required publication unconfirmed.")
            cache = host_out / ".runplz/cache.json"
            if cache.is_file():
                counts = json.loads(cache.read_text())
                monitor.event(cache_hits=counts["hits"], cache_misses=counts["misses"])
