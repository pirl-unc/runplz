"""App and Function — Modal-shaped surface.

Intentionally minimal:
  - @app.function(image, gpu, timeout, env) decorates a module-level function
  - fn.local(...) calls it in the current process
  - fn.remote(...) dispatches to the selected backend
  - @app.local_entrypoint() marks the function `runplz` invokes

Args passed to .remote(...) must be JSON-serializable. No closures, no locals.
"""

__all__ = [
    "App",
    "Function",
    "Retries",
    "ShardResult",
    "MapError",
    "RemoteFuture",
    "GatherError",
    "gather",
    "invoke_sync",
    "repo_root_for",
    "validate_image_vs_brev_mode",
    "PRECONDITION_KEYS",
    "DEFAULT_MAP_MAX_CONCURRENCY",
]


import atexit
import concurrent.futures
import copy
import inspect
import json
import math
import os
import random
import re
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional, Union

from runplz import accelerators, monitor, output_paths, performance
from runplz.backends import registry
from runplz.backends.provisioning import CapacityExhausted, CloudCliError, ProvisioningError
from runplz.config import (
    BACKEND_CONFIG_ATTRS,
    BACKEND_CONFIG_TYPES,
    AwsConfig,
    BrevConfig,
    CloudflareConfig,
    ColabConfig,
    GcpConfig,
    ModalConfig,
    SlurmConfig,
    SshConfig,
    resolve_backend_config,
    validate_backend_config_overrides,
)
from runplz.errors import (
    ContainerLaunchError,
    DiskFullError,
    FinalizationError,
    GpuOutOfMemoryError,
    JobTimeoutError,
    OutOfMemoryError,
    PreemptedError,
    on_completion,
)
from runplz.experiments import ExperimentArchive
from runplz.image import Image
from runplz.placement import PlacementPolicy, StockoutLedger, resolve_placement_policy
from runplz.preconditions import PRECONDITION_KEYS

DEFAULT_MAP_MAX_CONCURRENCY = 32
_DEFAULT_SPAWN_MAX_CONCURRENCY = 64
_DEFAULT_SHARD_SUBDIR_TEMPLATE = "shard-{index:04d}"
_SPAWN_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_RETRY_CONTROL_KWARGS = frozenset({"retries"})
_SPAWN_CONTROL_KWARGS = frozenset({"retries", "outputs_subdir"})


@dataclass(frozen=True)
class Retries:
    """Retry and automatic OOM/timeout resource-escalation policy.

    Pass a plain ``int`` (e.g. ``retries=2``) for defaults, or ``Retries(...)``
    to customize backoff, retried exception classes, or automatic memory /
    timeout escalation after :class:`OutOfMemoryError` or :class:`JobTimeoutError`.
    """

    max_retries: int = 0
    delay: float = 2.0
    backoff: float = 2.0
    on: Optional[tuple[type[BaseException], ...]] = None
    memory_multiplier: float = 2.0
    max_memory: Optional[float] = None
    gpu_memory_multiplier: float = 1.5
    max_gpu_memory: Optional[float] = None
    disk_multiplier: float = 2.0
    max_disk: Optional[float] = None
    timeout_multiplier: float = 1.5
    checkpoint_uri: Optional[Any] = None
    checkpoint_interval: float = 300.0
    checkpoint_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError(
                f"Retries(max_retries=...) must be a non-negative int; got {self.max_retries!r}."
            )
        if (
            isinstance(self.delay, bool)
            or not isinstance(self.delay, (int, float))
            or self.delay < 0
        ):
            raise ValueError(
                f"Retries(delay=...) must be a non-negative number; got {self.delay!r}."
            )
        if (
            isinstance(self.backoff, bool)
            or not isinstance(self.backoff, (int, float))
            or self.backoff < 1.0
        ):
            raise ValueError(f"Retries(backoff=...) must be >= 1.0; got {self.backoff!r}.")
        if (
            isinstance(self.memory_multiplier, bool)
            or not isinstance(self.memory_multiplier, (int, float))
            or self.memory_multiplier < 1.0
        ):
            raise ValueError(
                f"Retries(memory_multiplier=...) must be >= 1.0; got {self.memory_multiplier!r}."
            )
        if (
            isinstance(self.timeout_multiplier, bool)
            or not isinstance(self.timeout_multiplier, (int, float))
            or self.timeout_multiplier < 1.0
        ):
            raise ValueError(
                f"Retries(timeout_multiplier=...) must be >= 1.0; got {self.timeout_multiplier!r}."
            )
        if self.max_memory is not None and (
            isinstance(self.max_memory, bool)
            or not isinstance(self.max_memory, (int, float))
            or self.max_memory <= 0
        ):
            raise ValueError(
                f"Retries(max_memory=...) must be a positive number (GB) or None; "
                f"got {self.max_memory!r}."
            )
        if (
            isinstance(self.gpu_memory_multiplier, bool)
            or not isinstance(self.gpu_memory_multiplier, (int, float))
            or self.gpu_memory_multiplier < 1.0
        ):
            raise ValueError(
                f"Retries(gpu_memory_multiplier=...) must be >= 1.0; "
                f"got {self.gpu_memory_multiplier!r}."
            )
        if self.max_gpu_memory is not None and (
            isinstance(self.max_gpu_memory, bool)
            or not isinstance(self.max_gpu_memory, (int, float))
            or self.max_gpu_memory <= 0
        ):
            raise ValueError(
                f"Retries(max_gpu_memory=...) must be a positive number (GB) or None; "
                f"got {self.max_gpu_memory!r}."
            )
        if (
            isinstance(self.disk_multiplier, bool)
            or not isinstance(self.disk_multiplier, (int, float))
            or self.disk_multiplier < 1.0
        ):
            raise ValueError(
                f"Retries(disk_multiplier=...) must be >= 1.0; got {self.disk_multiplier!r}."
            )
        if self.max_disk is not None and (
            isinstance(self.max_disk, bool)
            or not isinstance(self.max_disk, (int, float))
            or self.max_disk <= 0
        ):
            raise ValueError(
                f"Retries(max_disk=...) must be a positive number (GB) or None; "
                f"got {self.max_disk!r}."
            )
        if self.on is not None and (
            not isinstance(self.on, tuple)
            or not self.on
            or not all(isinstance(t, type) and issubclass(t, BaseException) for t in self.on)
        ):
            raise ValueError(
                f"Retries(on=...) must be a non-empty tuple of exception classes; got {self.on!r}."
            )
        if self.checkpoint_uri is not None:
            from runplz.storage.types import StorageRef

            if isinstance(self.checkpoint_uri, str):
                if not self.checkpoint_uri.strip():
                    raise ValueError(
                        "Retries(checkpoint_uri=...) must be a non-empty URI string, "
                        "StorageRef, or None."
                    )
            elif not isinstance(self.checkpoint_uri, StorageRef):
                raise ValueError(
                    "Retries(checkpoint_uri=...) must be a non-empty URI string, "
                    f"StorageRef, or None; got {self.checkpoint_uri!r}."
                )
        if (
            isinstance(self.checkpoint_interval, bool)
            or not isinstance(self.checkpoint_interval, (int, float))
            or self.checkpoint_interval < 0
        ):
            raise ValueError(
                "Retries(checkpoint_interval=...) must be a non-negative number (seconds); "
                f"got {self.checkpoint_interval!r}."
            )
        if self.checkpoint_dir is not None and (
            not isinstance(self.checkpoint_dir, str) or not self.checkpoint_dir.strip()
        ):
            raise ValueError(
                "Retries(checkpoint_dir=...) must be a non-empty path string or None; "
                f"got {self.checkpoint_dir!r}."
            )

    def exception_types(self) -> tuple[type[BaseException], ...]:
        if self.on is not None:
            return self.on
        from runplz.storage.errors import StorageTransientError

        return (RuntimeError, OSError, StorageTransientError)


def _retryable(exc, retry_types):
    from runplz.workers import WorkerLost

    if isinstance(
        exc, (FinalizationError, WorkerLost, ProvisioningError, concurrent.futures.CancelledError)
    ):
        return False
    if isinstance(exc, CloudCliError) and exc.kind in ("quota", "validation"):
        return False
    return isinstance(exc, retry_types)


def _failure_kind(exc: BaseException) -> str:
    """Map an exception to the worker-facing ``RUNPLZ_PREV_FAILURE`` token (#274)."""
    if isinstance(exc, PreemptedError):
        return "preempted"
    if isinstance(exc, GpuOutOfMemoryError):
        return "gpu_oom"
    if isinstance(exc, OutOfMemoryError):
        return "oom"
    if isinstance(exc, ContainerLaunchError):
        return "container_launch_failed"
    if isinstance(exc, DiskFullError):
        return "disk_full"
    if isinstance(exc, JobTimeoutError):
        return "timeout"
    return "error"


def _coerce_retries(
    value: Any,
    *,
    label: str,
    base: Optional[Retries] = None,
) -> Retries:
    if isinstance(value, Retries):
        return value
    if not isinstance(value, bool) and isinstance(value, int):
        if base is not None:
            return replace(base, max_retries=value)
        return Retries(max_retries=value)
    raise ValueError(f"{label}(retries=...) must be a non-negative int or Retries; got {value!r}.")


@dataclass(frozen=True)
class ShardResult:
    """Outcome for one shard dispatched by :meth:`Function.map` or :meth:`Function.starmap`."""

    index: int
    args: tuple
    kwargs: dict
    outputs_dir: Path
    value: Any = None
    error: Optional[BaseException] = None
    attempts: int = 1
    metrics: Optional[dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def metrics_summary(self) -> Optional[str]:
        """Return a compact one-line summary of this shard's resource metrics (#259)."""
        from runplz.metrics import format_metrics_summary

        return format_metrics_summary(self.metrics)


class MapError(RuntimeError):
    """Raised by :meth:`Function.map` / :meth:`Function.starmap` when one or more shards fail."""

    def __init__(self, message: str, *, results: list[ShardResult], failures: list[ShardResult]):
        super().__init__(message)
        self.results = results
        self.failures = failures


@dataclass
class _SpawnState:
    invocation: Optional[monitor.Invocation] = None
    attempts: int = 0
    metrics: Optional[dict[str, Any]] = None


class RemoteFuture:
    """Handle to a non-blocking remote dispatch started by :meth:`Function.spawn` (#265)."""

    def __init__(
        self,
        *,
        function: "Function",
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        outputs_dir: Path,
        future: concurrent.futures.Future[Any],
        _state: Optional[_SpawnState] = None,
    ):
        self.function = function
        self.args = tuple(args)
        self.kwargs = dict(kwargs)
        self.outputs_dir = Path(outputs_dir)
        self._future = future
        self._state = _state if _state is not None else _SpawnState()

    @property
    def attempts(self) -> int:
        return self._state.attempts

    @property
    def metrics(self) -> Optional[dict[str, Any]]:
        return self._state.metrics

    def metrics_summary(self) -> Optional[str]:
        """Return a compact one-line summary of this run's resource metrics (#259)."""
        from runplz.metrics import format_metrics_summary

        return format_metrics_summary(self.metrics)

    def observations(self, cursor: int = 0) -> dict:
        """Read worker samples incrementally without a provider request."""
        invocation = self._state.invocation
        if invocation is None:
            return dict(status="unsupported", events=[], cursor=0)
        return invocation.channel.read(cursor)

    def events(self, *, redact: bool = True) -> list[dict]:
        """Read per-attempt lifecycle observations without blocking on completion."""
        invocation = self._state.invocation
        return invocation.events(redact=redact) if invocation else []

    def done(self) -> bool:
        return self._future.done()

    def running(self) -> bool:
        return self._future.running()

    def cancel(self) -> bool:
        """Cancel a queued call or interrupt an unallocated capacity wait."""
        invocation = self._state.invocation
        return self._future.cancel() or bool(invocation and invocation.cancel_wait())

    def cancelled(self) -> bool:
        invocation = self._state.invocation
        return self._future.cancelled() or bool(invocation and invocation.cancelled.is_set())

    def get(self, timeout: Optional[float] = None) -> Any:
        """Wait for completion and return the remote value (or re-raise its error)."""
        _validate_wait_timeout("RemoteFuture.get", timeout)
        try:
            return self._future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            if isinstance(exc, TimeoutError):
                raise
            raise TimeoutError(f"{self.function.name} did not finish within {timeout}s.") from exc

    def result(self, timeout: Optional[float] = None) -> Any:
        """Alias for :meth:`get` matching :class:`concurrent.futures.Future`."""
        return self.get(timeout=timeout)

    def exception(self, timeout: Optional[float] = None) -> Optional[BaseException]:
        """Return the exception raised by the remote call, or ``None`` if it succeeded."""
        _validate_wait_timeout("RemoteFuture.exception", timeout)
        try:
            return self._future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            if isinstance(exc, TimeoutError):
                raise
            raise TimeoutError(f"{self.function.name} did not finish within {timeout}s.") from exc

    def __repr__(self) -> str:
        if self.cancelled():
            state = "cancelled"
        elif self._future.done():
            state = "failed" if self._future.exception() is not None else "done"
        elif self._future.running():
            state = "running"
        else:
            state = "pending"
        return (
            f"RemoteFuture(function={self.function.name!r}, state={state!r}, "
            f"outputs_dir={str(self.outputs_dir)!r})"
        )


class GatherError(RuntimeError):
    """Raised by :func:`gather` when multiple spawned futures fail (#265)."""

    def __init__(
        self,
        message: str,
        *,
        futures: list[RemoteFuture],
        failures: list[tuple[int, RemoteFuture, BaseException]],
    ):
        super().__init__(message)
        self.futures = futures
        self.failures = failures


def _validate_wait_timeout(label: str, timeout: Optional[float]) -> None:
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0
    ):
        raise ValueError(
            f"{label}(timeout=...) must be a non-negative number or None; got {timeout!r}."
        )


def _require_sync(fn):
    if (
        inspect.iscoroutinefunction(fn)
        or inspect.isgeneratorfunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise TypeError(
            f"{fn.__name__} must be a synchronous function. "
            "Wrap async work in a synchronous driver and consume generators inside it."
        )


def invoke_sync(fn, /, *args, **kwargs):
    """Invoke a worker or driver once and reject deferred execution.

    A wrapper may hide an async or generator function from inspection.
    Check its result before reporting a successful invocation.
    """
    _require_sync(fn)
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result):
        if inspect.iscoroutine(result) or inspect.isgenerator(result):
            result.close()
        raise TypeError(
            f"Expected a synchronous result, got {type(result).__name__}. "
            "Await or consume the result inside the function."
        )
    return result


def gather(
    *futures: Any,
    return_exceptions: bool = False,
    timeout: Optional[float] = None,
) -> list[Any]:
    """Wait for spawned :class:`RemoteFuture` handles and return results in input order (#265).

    Accepts variadic futures (``gather(f1, f2, f3)``) or a single iterable of
    futures (``gather([f1, f2, f3])``). Waits for siblings before raising task
    failures. A timeout limits the wait and leaves unfinished work running.
    Keep the futures to collect their results later.

    When ``return_exceptions=False`` (default):
    - 0 failures -> returns ``[val1, val2, ...]`` in input order.
    - 1 failure  -> re-raises that exact exception (preserving typed errors
      like :class:`OutOfMemoryError` or :class:`JobTimeoutError`).
    - 2+ failures -> raises :class:`GatherError` summarizing every failure.
    """
    if not isinstance(return_exceptions, bool):
        raise ValueError(
            f"gather(return_exceptions=...) must be a bool; got {return_exceptions!r}."
        )
    _validate_wait_timeout("gather", timeout)

    if len(futures) == 1 and not isinstance(futures[0], RemoteFuture):
        single = futures[0]
        if isinstance(single, (str, bytes)) or not isinstance(single, Iterable):
            raise TypeError(
                f"gather() expects RemoteFuture instances or an iterable of them; "
                f"got {type(single).__name__}."
            )
        flat = list(single)
    else:
        flat = list(futures)

    for idx, item in enumerate(flat):
        if not isinstance(item, RemoteFuture):
            raise TypeError(
                f"gather() item {idx} must be a RemoteFuture; got {type(item).__name__}."
            )

    if not flat:
        return []

    # A queued cancellation wakes Future.exception() immediately. The bulk
    # wait API can wait for a worker to dequeue an already cancelled task.
    # All jobs are already running or queued, so share one deadline.
    deadline = None if timeout is None else time.monotonic() + timeout
    for rf in flat:
        if rf.done():
            continue
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            # A task's own TimeoutError is returned here, never raised.
            rf._future.exception(timeout=remaining)
        except concurrent.futures.CancelledError:
            continue
        except concurrent.futures.TimeoutError:
            pending_names = [item.function.name for item in flat if not item.done()]
            if pending_names:
                extra = f" (+{len(pending_names) - 5} more)" if len(pending_names) > 5 else ""
                raise TimeoutError(
                    f"gather() timed out after {timeout}s waiting for "
                    f"{len(pending_names)}/{len(flat)} future(s): "
                    f"{', '.join(pending_names[:5])}{extra}"
                ) from None

    results: list[Any] = []
    failures: list[tuple[int, RemoteFuture, BaseException]] = []
    for idx, rf in enumerate(flat):
        try:
            results.append(rf._future.result())
        except BaseException as exc:
            if return_exceptions:
                results.append(exc)
            else:
                failures.append((idx, rf, exc))

    if failures:
        if len(failures) == 1:
            raise failures[0][2]
        summary = "; ".join(
            f"[{idx}] {rf.function.name}: {type(exc).__name__}: {exc}"
            for idx, rf, exc in failures[:5]
        )
        if len(failures) > 5:
            summary += f" (+{len(failures) - 5} more)"
        raise GatherError(
            f"gather() failed on {len(failures)}/{len(flat)} spawned future(s): {summary}",
            futures=flat,
            failures=failures,
        )
    return results


class Function:
    def __init__(
        self,
        app: "App",
        fn: Callable,
        *,
        image: Image,
        gpu: Optional[Union[str, Sequence[str]]],
        accelerator: Optional[accelerators.Accelerator] = None,
        workload: Optional[performance.Workload] = None,
        timeout: int,
        env: dict,
        min_cpu: Optional[float] = None,
        min_memory: Optional[float] = None,
        min_gpu_memory: Optional[float] = None,
        min_gpus: Optional[int] = None,
        min_disk: Optional[float] = None,
        local_nvme_gb: Optional[float] = None,
        preconditions: Optional[dict] = None,
        volumes: Optional[dict] = None,
        outputs: Any = None,
        secrets: Optional[Iterable[str]] = None,
        backend_config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        retries: Union[int, Retries] = 0,
        stage: Optional[str] = None,
        placement_policy: Optional[PlacementPolicy] = None,
    ):
        fn_name: str = getattr(fn, "__name__")
        resolved_min_gpus = 1 if min_gpus is None else min_gpus
        if accelerator is not None:
            if not isinstance(accelerator, accelerators.Accelerator):
                raise TypeError("Expected accelerator=Accelerator(...)")
            if gpu is not None or min_gpu_memory is not None or resolved_min_gpus != 1:
                raise ValueError("Use accelerator instead of gpu, min_gpus or min_gpu_memory")
        if workload is not None and not isinstance(workload, performance.Workload):
            raise TypeError("Expected workload=Workload(...)")
        if placement_policy is not None and not isinstance(placement_policy, PlacementPolicy):
            raise TypeError("Expected placement_policy=PlacementPolicy(...)")
        self.workload = workload
        self.accelerator = accelerator
        self.placement_policy = placement_policy
        normalized_gpu = _normalize_gpu_spec(fn_name, gpu)
        _validate_resources(
            fn_name=fn_name,
            gpu=normalized_gpu,
            min_cpu=min_cpu,
            min_memory=min_memory,
            min_gpu_memory=min_gpu_memory,
            min_gpus=resolved_min_gpus,
            min_disk=min_disk,
            local_nvme_gb=local_nvme_gb,
            timeout=timeout,
        )
        self.app = app
        self.stage = monitor.label(stage)
        self.fn = fn
        self.image = image
        self.volumes = _validate_volumes(fn_name, volumes)
        self.outputs = _validate_outputs(fn_name, outputs)
        # Resource requests — all minimums. Units: vCPUs (float OK), GB for
        # everything memory/disk-related.
        self.gpu = normalized_gpu
        self.min_cpu = min_cpu
        self.min_memory = min_memory
        self.min_gpu_memory = min_gpu_memory
        self.min_gpus = resolved_min_gpus
        self.min_disk = min_disk
        self.local_nvme_gb = (
            float(local_nvme_gb) if local_nvme_gb is not None else None
        )  # GB of fast local scratch exposed via RUNPLZ_SCRATCH (#266)
        self.timeout = timeout
        self.env = _normalize_env(fn_name, env)
        self.secrets = _validate_secrets(fn_name, secrets, env_keys=self.env.keys())
        self.preconditions = _normalize_preconditions(fn_name, preconditions)
        self.backend_config = validate_backend_config_overrides(fn_name, backend_config)
        self.retries = _coerce_retries(retries, label=f"@app.function({fn_name})")
        self.name = fn_name
        self.module_file = str(Path(inspect.getfile(fn)).resolve())

    def with_options(self, **overrides: Any) -> "Function":
        """Return a shallow copy of this Function with updated resource/config options.

        Thread-safe and non-mutating: the original ``Function`` and ``App``
        registration remain untouched. ``backend_config`` overrides are merged
        per backend key with any overrides already declared on this function.
        """
        allowed = {
            "image",
            "gpu",
            "accelerator",
            "workload",
            "min_cpu",
            "min_memory",
            "min_gpu_memory",
            "stage",
            "min_gpus",
            "min_disk",
            "local_nvme_gb",
            "timeout",
            "env",
            "preconditions",
            "volumes",
            "outputs",
            "secrets",
            "backend_config",
            "retries",
            "placement_policy",
        }
        unknown = sorted(set(overrides) - allowed)
        if unknown:
            raise TypeError(
                f"{self.name}.with_options() got unexpected keyword argument(s): "
                f"{', '.join(unknown)}"
            )
        merged_bc: dict[str, dict[str, Any]] = {k: dict(v) for k, v in self.backend_config.items()}
        if "backend_config" in overrides:
            extra_bc = validate_backend_config_overrides(self.name, overrides["backend_config"])
            for backend_name, field_map in extra_bc.items():
                merged_bc.setdefault(backend_name, {}).update(field_map)

        retries_arg = (
            _coerce_retries(
                overrides["retries"],
                label=f"{self.name}.with_options",
                base=self.retries,
            )
            if "retries" in overrides
            else self.retries
        )

        clone = Function(
            self.app,
            self.fn,
            image=overrides.get("image", self.image),
            gpu=overrides.get("gpu", self.gpu),
            accelerator=overrides.get("accelerator", self.accelerator),
            workload=overrides.get("workload", self.workload),
            min_cpu=overrides.get("min_cpu", self.min_cpu),
            min_memory=overrides.get("min_memory", self.min_memory),
            min_gpu_memory=overrides.get("min_gpu_memory", self.min_gpu_memory),
            min_gpus=overrides.get("min_gpus", self.min_gpus),
            min_disk=overrides.get("min_disk", self.min_disk),
            local_nvme_gb=overrides.get("local_nvme_gb", self.local_nvme_gb),
            timeout=overrides.get("timeout", self.timeout),
            env=dict(overrides.get("env", self.env)),
            preconditions=dict(overrides.get("preconditions", self.preconditions)),
            volumes=dict(overrides.get("volumes", self.volumes)),
            outputs=overrides.get("outputs", self.outputs),
            secrets=overrides.get("secrets", self.secrets),
            backend_config=merged_bc,
            retries=retries_arg,
            stage=overrides.get("stage", self.stage),
            placement_policy=overrides.get("placement_policy", self.placement_policy),
        )
        clone.module_file = self.module_file
        return clone

    def for_backend(self, backend: str, **binding: Any) -> "Function":
        """Bind a separate dispatch handle. Pass App.bind options, including outputs_dir.

        Use with_options for per-site resources. Group, stage and repository
        default to the source app. Workers and dispatch state are never shared.
        """
        if self.app.worker_pool:
            raise ValueError("Cannot change backend in a worker scope")
        configs = {key: getattr(self.app, key) for key in BACKEND_CONFIG_ATTRS.values()}
        app = App(
            self.app.name,
            placement_policy=self.app.placement_policy,
            stockout_ledger=self.app.stockout_ledger,
            **configs,
        )
        clone = self.with_options()
        clone.app = app
        app.functions[clone.name] = clone
        binding.setdefault(
            "worker_lifetime_seconds", self.app._backend_kwargs.get("worker_lifetime_seconds")
        )
        binding.setdefault("repo_root", self.app.repo_root)
        binding.setdefault("group_id", self.app.group_id)
        binding.setdefault("stage", self.app.stage)
        app.bind(backend, **binding)
        return clone

    def _escalate_for_retry(
        self,
        current_fn: "Function",
        exc: BaseException,
        *,
        policy: Retries,
        attempt: Optional[int] = None,
    ) -> "Function":
        """Return a thread-safe Function clone with resources escalated for ``exc`` (#257)."""
        if isinstance(exc, GpuOutOfMemoryError):
            if policy.gpu_memory_multiplier <= 1.0:
                return current_fn
            from runplz.backends.provisioning import next_gpu_vram_tier

            backend = self.app._backend
            exclude_gpus: tuple[str, ...] = ()
            if backend in ("gcp", "aws"):
                cfg = resolve_backend_config(self.app, backend, current_fn)
                pinned = (
                    getattr(cfg, "machine_type", None)
                    or getattr(cfg, "accelerator", None)
                    or getattr(cfg, "instance_type", None)
                )
                if pinned:
                    print(
                        f"[runplz] {current_fn.name}: GpuOutOfMemoryError retry cannot escalate "
                        f"GPU VRAM with pinned hardware ({pinned}); keeping existing settings.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return current_fn
                if backend == "gcp":
                    exclude_gpus = getattr(cfg, "exclude_gpus", ()) if cfg is not None else ()
            next_vram = next_gpu_vram_tier(
                current_fn,
                backend=backend,
                observed_capacity_gb=exc.gpu_capacity_gb,
                multiplier=policy.gpu_memory_multiplier,
                max_gpu_memory=policy.max_gpu_memory,
                exclude_gpus=exclude_gpus,
            )
            if next_vram is None:
                print(
                    f"[runplz] {current_fn.name}: GpuOutOfMemoryError retry found no higher "
                    "eligible GPU VRAM tier; keeping existing GPU/RAM settings.",
                    file=sys.stderr,
                    flush=True,
                )
                return current_fn
            return current_fn.with_options(min_gpu_memory=next_vram)

        if isinstance(exc, OutOfMemoryError):
            if current_fn.min_memory is None:
                if policy.memory_multiplier > 1.0:
                    print(
                        f"[runplz] {current_fn.name}: OutOfMemoryError retry cannot scale memory "
                        "because min_memory is unset; set min_memory=... on @app.function(...) "
                        "to enable automatic escalation.",
                        file=sys.stderr,
                        flush=True,
                    )
                return current_fn
            if policy.memory_multiplier <= 1.0:
                return current_fn
            next_mem = round(float(current_fn.min_memory) * float(policy.memory_multiplier), 4)
            if policy.max_memory is not None:
                next_mem = min(next_mem, float(policy.max_memory))
            backend = self.app._backend
            if backend in ("gcp", "aws"):
                cfg = resolve_backend_config(self.app, backend, current_fn)
                pinned = getattr(cfg, "machine_type", None) or getattr(cfg, "instance_type", None)
                if not pinned:
                    from runplz.backends.provisioning import max_host_memory_gb

                    cap = max_host_memory_gb(
                        current_fn,
                        backend=backend,
                        exclude_gpus=getattr(cfg, "exclude_gpus", ()) if cfg is not None else (),
                    )
                    if cap is not None and cap >= float(current_fn.min_memory):
                        next_mem = min(next_mem, cap)
            if next_mem <= current_fn.min_memory:
                return current_fn
            return current_fn.with_options(min_memory=next_mem)

        if isinstance(exc, DiskFullError):
            if policy.disk_multiplier <= 1.0:
                return current_fn
            if current_fn.min_disk is None and current_fn.local_nvme_gb is None:
                print(
                    f"[runplz] {current_fn.name}: DiskFullError retry cannot scale disk "
                    "because min_disk and local_nvme_gb are unset; set min_disk=... or "
                    "local_nvme_gb=... on @app.function(...) to enable automatic escalation.",
                    file=sys.stderr,
                    flush=True,
                )
                return current_fn
            disk_opts: dict[str, Any] = {}
            if current_fn.min_disk is not None:
                next_disk = math.ceil(float(current_fn.min_disk) * float(policy.disk_multiplier))
                if policy.max_disk is not None:
                    next_disk = min(next_disk, math.floor(float(policy.max_disk)))
                if next_disk > current_fn.min_disk:
                    disk_opts["min_disk"] = next_disk
            if current_fn.local_nvme_gb is not None:
                next_nvme = math.ceil(
                    float(current_fn.local_nvme_gb) * float(policy.disk_multiplier)
                )
                if policy.max_disk is not None:
                    next_nvme = min(next_nvme, math.floor(float(policy.max_disk)))
                if next_nvme > current_fn.local_nvme_gb:
                    disk_opts["local_nvme_gb"] = next_nvme
            if not disk_opts:
                return current_fn
            return current_fn.with_options(**disk_opts)

        if isinstance(exc, JobTimeoutError):
            if policy.timeout_multiplier <= 1.0:
                return current_fn
            next_timeout = max(
                current_fn.timeout + 1,
                math.ceil(current_fn.timeout * float(policy.timeout_multiplier)),
            )
            extra_opts: dict[str, Any] = {"timeout": next_timeout}
            backend = self.app._backend
            if backend in BACKEND_CONFIG_TYPES:
                cfg = resolve_backend_config(self.app, backend, current_fn)
                cap = getattr(cfg, "max_runtime_seconds", None)
                if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
                    next_cap = max(cap + 1, math.ceil(cap * float(policy.timeout_multiplier)))
                    extra_opts["backend_config"] = {backend: {"max_runtime_seconds": next_cap}}
            return current_fn.with_options(**extra_opts)

        if (
            isinstance(exc, PreemptedError)
            and self.app._backend == "gcp"
            and (attempt is None or attempt >= policy.max_retries)
        ):
            cfg = resolve_backend_config(self.app, "gcp", current_fn)
            if getattr(cfg, "spot", False) and getattr(cfg, "spot_fallback_to_on_demand", False):
                return current_fn.with_options(
                    backend_config={"gcp": {"spot": False, "spot_fallback_to_on_demand": False}}
                )

        # PreemptedError (without fallback) and ordinary retriable failures retry as-is.
        return current_fn

    def _with_attempt_env(
        self,
        fn: "Function",
        *,
        attempt: int,
        policy: Retries,
        prev_failure: Optional[str] = None,
    ) -> "Function":
        """Return a non-mutating clone carrying attempt & checkpoint env vars (#274)."""
        extra: dict[str, Any] = {
            "RUNPLZ_ATTEMPT": str(attempt),
            "RUNPLZ_MAX_ATTEMPTS": str(policy.max_retries + 1),
        }
        if prev_failure:
            extra["RUNPLZ_PREV_FAILURE"] = prev_failure
        if policy.checkpoint_uri is not None:
            from runplz.storage.runtime import ENV_CHECKPOINT_REF, coerce_sync_ref

            mount = None
            if self.app._backend == "colab":
                mount = self.app.resolve_config("colab", fn).drive_mount_point
            ref = coerce_sync_ref(policy.checkpoint_uri, drive_mount_point=mount)
            extra["RUNPLZ_CHECKPOINT_URI"] = ref.uri
            extra[ENV_CHECKPOINT_REF] = json.dumps(ref.to_dict())
            extra["RUNPLZ_CHECKPOINT_INTERVAL"] = f"{float(policy.checkpoint_interval):g}"
            if policy.checkpoint_dir:
                extra["RUNPLZ_CHECKPOINT_DIR"] = policy.checkpoint_dir
        merged_env = dict(fn.env)
        merged_env.update(extra)
        return fn.with_options(env=merged_env, retries=policy)

    def _execute_with_retries(
        self,
        pos: list[Any],
        kw: dict[str, Any],
        *,
        policy: Retries,
        invocation: Optional[monitor.Invocation] = None,
        outputs_dir_override: Optional[str] = None,
        backend_kwargs_override: Optional[Mapping[str, Any]] = None,
        retry_output: Optional[Path] = None,
        on_attempt: Optional[Callable[[int], None]] = None,
    ) -> tuple[Any, int]:
        """Run one dispatch with retry backoff and typed resource escalation (#257, #274)."""
        options = (
            backend_kwargs_override
            if backend_kwargs_override is not None
            else self.app._backend_kwargs
        )
        if policy.max_retries and self.app._is_detached_dispatch(options, self):
            policy = replace(policy, max_retries=0)
        retry_types = policy.exception_types()
        attempt_fn: Function = self
        invocation = invocation or monitor.Invocation(self)
        prev_failure: Optional[str] = None
        for attempt in range(1, policy.max_retries + 2):
            if on_attempt is not None:
                on_attempt(attempt)
            if attempt > 1:
                if retry_output is not None and retry_output.exists():
                    if retry_output.resolve() != retry_output:
                        raise ValueError(
                            "Retry output directory changed during the previous attempt."
                        )
                    if invocation.pool:
                        invocation.pool.archive_attempt(retry_output, attempt - 1)
                    else:
                        from runplz.storage.runtime import archive_attempt_output

                        archive_attempt_output(retry_output, attempt - 1)
                    retry_output.mkdir()
                if policy.delay > 0:
                    jitter = 0.75 + 0.5 * random.random()
                    time.sleep(policy.delay * (policy.backoff ** (attempt - 2)) * jitter)
            dispatch_fn = attempt_fn
            if policy.max_retries or policy.checkpoint_uri is not None:
                dispatch_fn = self._with_attempt_env(
                    attempt_fn,
                    attempt=attempt,
                    policy=policy,
                    prev_failure=prev_failure,
                )
            try:
                val = self.app._dispatch(
                    dispatch_fn,
                    list(pos),
                    dict(kw),
                    outputs_dir_override=outputs_dir_override,
                    backend_kwargs_override=backend_kwargs_override,
                    _attempt=attempt,
                    _invocation=invocation,
                )
                return val, attempt
            except Exception as exc:
                if (
                    _retryable(exc, retry_types)
                    and attempt <= policy.max_retries
                    and not invocation.protected_launch
                ):
                    invocation.retry(attempt + 1)
                    prev_failure = _failure_kind(exc)
                    next_fn = self._escalate_for_retry(
                        attempt_fn, exc, policy=policy, attempt=attempt
                    )
                    resource_note = ""
                    if next_fn.min_gpu_memory != attempt_fn.min_gpu_memory:
                        resource_note = (
                            f" (min_gpu_memory {attempt_fn.min_gpu_memory} -> "
                            f"{next_fn.min_gpu_memory} GB)"
                        )
                    elif next_fn.min_memory != attempt_fn.min_memory:
                        resource_note = (
                            f" (min_memory {attempt_fn.min_memory} -> {next_fn.min_memory} GB)"
                        )
                    elif (
                        next_fn.min_disk != attempt_fn.min_disk
                        or next_fn.local_nvme_gb != attempt_fn.local_nvme_gb
                    ):
                        parts = []
                        if next_fn.min_disk != attempt_fn.min_disk:
                            parts.append(f"min_disk {attempt_fn.min_disk} -> {next_fn.min_disk} GB")
                        if next_fn.local_nvme_gb != attempt_fn.local_nvme_gb:
                            parts.append(
                                f"local_nvme_gb {attempt_fn.local_nvme_gb} -> "
                                f"{next_fn.local_nvme_gb} GB"
                            )
                        resource_note = f" ({', '.join(parts)})"
                    elif next_fn.timeout != attempt_fn.timeout:
                        resource_note = f" (timeout {attempt_fn.timeout} -> {next_fn.timeout}s)"
                    elif (
                        isinstance(exc, PreemptedError)
                        and next_fn.backend_config.get("gcp", {}).get("spot") is False
                    ):
                        resource_note = " (Spot -> on-demand)"
                    total_attempts = policy.max_retries + 1
                    print(
                        f"[runplz] retrying {self.name} (attempt {attempt + 1}/{total_attempts}) "
                        f"after {type(exc).__name__}{resource_note}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    attempt_fn = next_fn
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    def _split_call_kwargs(
        self,
        kwargs: Mapping[str, Any],
        control_keys: frozenset[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            fn_params = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            fn_params = {}
        controls: dict[str, Any] = {}
        user_kwargs: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in control_keys and k not in fn_params:
                controls[k] = v
            else:
                user_kwargs[k] = v
        return controls, user_kwargs

    def local(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def plan(self, backend: Optional[str] = None, **options) -> dict:
        """Plan placement, transfers, optional prices and quotas without dispatching."""
        from runplz.planning import plan_call

        return plan_call(self, backend or self.app._backend, **options)

    def worker_plan(
        self,
        backend: Optional[str] = None,
        *,
        detach: Optional[bool] = None,
        worker_lifetime_seconds: Optional[int] = None,
    ) -> dict:
        """Explain effective worker placement and expiry offline, without allocating anything."""
        from runplz.planning import plan_worker

        return plan_worker(
            self, backend, detach=detach, worker_lifetime_seconds=worker_lifetime_seconds
        )

    def _submission(self) -> "Function":
        """Capture a consistent binding and configuration for all attempts in this call."""
        with self.app._spawn_lock:
            bound = copy.copy(self.app)
            bound._backend_kwargs = dict(self.app._backend_kwargs)
        # Backend configs are frozen but can contain mutable collections.
        attr = BACKEND_CONFIG_ATTRS.get(bound._backend)
        if attr:
            setattr(bound, attr, copy.deepcopy(getattr(bound, attr)))
        submitted = copy.deepcopy(self, {id(self.app): bound, id(self.fn): self.fn})
        bound.functions = {submitted.name: submitted}
        return submitted

    def _arguments(self, args, kwargs, *, shard=None):
        """Validate before provisioning and keep a private copy of the wire values."""
        label = self.name if shard is None else f"{self.name} shard {shard}"
        try:
            signature = inspect.signature(self.fn)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                raise TypeError(f"{label}: {exc}") from exc
        return _ensure_json_safe(args, kwargs, label=label)

    def remote(self, *args, **kwargs):
        controls, user_kwargs = self._split_call_kwargs(kwargs, _RETRY_CONTROL_KWARGS)
        args, user_kwargs = self._arguments(args, user_kwargs)
        policy = (
            _coerce_retries(controls["retries"], label=f"{self.name}.remote", base=self.retries)
            if "retries" in controls
            else self.retries
        )
        val, _ = self._submission()._execute_with_retries(args, user_kwargs, policy=policy)
        return val

    def spawn(self, *args, **kwargs) -> RemoteFuture:
        """Dispatch this function asynchronously on the bound backend (#265).

        Returns a :class:`RemoteFuture` immediately so multiple heterogeneous
        stages can run concurrently and synchronize via ``future.get()`` or
        :func:`gather`.
        """
        controls, user_kwargs = self._split_call_kwargs(kwargs, _SPAWN_CONTROL_KWARGS)
        pos_list, kw_copy = self._arguments(args, user_kwargs)
        policy = (
            _coerce_retries(controls["retries"], label=f"{self.name}.spawn", base=self.retries)
            if "retries" in controls
            else self.retries
        )

        submitted = self._submission()
        app = submitted.app
        _, repo_root, _ = app._validate_dispatch_target(submitted, call_label="spawn(...)")
        base_out = str(app._backend_kwargs.get("outputs_dir", "out"))

        custom_subdir = controls.get("outputs_subdir")
        if custom_subdir is not None:
            if not isinstance(custom_subdir, str):
                raise ValueError(
                    f"{self.name}.spawn(outputs_subdir=...) must be a safe relative path string; "
                    f"got {custom_subdir!r}."
                )
            rel_subdir = custom_subdir
        else:
            slug = _SPAWN_SLUG_RE.sub("-", self.name).strip("-").lower()[:32] or "fn"
            rel_subdir = f"spawn-{slug}-{uuid.uuid4().hex[:8]}"

        if app.worker_pool:
            base_out = str(Path(base_out) / uuid.uuid4().hex)
        spawn_out_rel, spawn_out_abs = _shard_output(repo_root, base_out, rel_subdir)
        state = _SpawnState()
        invocation = monitor.Invocation(submitted)
        state.invocation = invocation
        if not invocation.dry_run:
            spawn_out_rel, spawn_out_abs = output_paths.fresh_child(spawn_out_rel, spawn_out_abs)
        spawn_out_rel = str(Path(base_out) / spawn_out_rel)

        def _run_spawn() -> Any:
            from runplz.metrics import read_receipt_metrics

            try:
                val, attempts = submitted._execute_with_retries(
                    list(pos_list),
                    dict(kw_copy),
                    policy=policy,
                    outputs_dir_override=spawn_out_rel,
                    retry_output=spawn_out_abs,
                    invocation=invocation,
                    on_attempt=lambda a: setattr(state, "attempts", a),
                )
                state.attempts = attempts
                return val
            finally:
                state.metrics = read_receipt_metrics(spawn_out_abs)

        pool = self.app._get_spawn_executor()
        fut = pool.submit(_run_spawn)
        if app._archive_spawns is not None:
            app._archive_spawns.append(fut)
        fut.add_done_callback(
            lambda done: invocation.emit("cancelled") if done.cancelled() else None
        )
        return RemoteFuture(
            function=self,
            args=copy.deepcopy(tuple(pos_list)),
            kwargs=copy.deepcopy(kw_copy),
            outputs_dir=spawn_out_abs,
            future=fut,
            _state=state,
        )

    def map(
        self,
        *iterables: Iterable[Any],
        max_concurrency: Optional[int] = None,
        return_exceptions: bool = False,
        outputs_subdir_template: str = _DEFAULT_SHARD_SUBDIR_TEMPLATE,
        retries: Optional[Union[int, Retries]] = None,
    ) -> list[ShardResult]:
        """Fan out calls concurrently across the bound backend, Modal-style.

        Zips ``*iterables`` into positional-argument tuples, isolates each
        shard's outputs into ``<outputs_dir>/<subdir>``, and preserves input
        ordering in the returned :class:`ShardResult` list.
        """
        if not iterables:
            raise ValueError(f"{self.name}.map() requires at least one iterable.")
        calls = [(tuple(pos), {}) for pos in zip(*iterables)]
        policy = (
            _coerce_retries(retries, label=f"{self.name}.map", base=self.retries)
            if retries is not None
            else self.retries
        )
        return self._submission()._fanout(
            calls,
            max_concurrency=max_concurrency,
            return_exceptions=return_exceptions,
            outputs_subdir_template=outputs_subdir_template,
            policy=policy,
            method_name="map",
        )

    def starmap(
        self,
        iterable: Iterable[Any],
        *,
        max_concurrency: Optional[int] = None,
        return_exceptions: bool = False,
        outputs_subdir_template: str = _DEFAULT_SHARD_SUBDIR_TEMPLATE,
        retries: Optional[Union[int, Retries]] = None,
    ) -> list[ShardResult]:
        """Fan out calls where each element is an args tuple/list or a kwargs dict."""
        calls: list[tuple[tuple, dict]] = []
        for idx, item in enumerate(iterable):
            if isinstance(item, dict):
                calls.append(((), dict(item)))
            elif isinstance(item, (tuple, list)):
                calls.append((tuple(item), {}))
            else:
                raise TypeError(
                    f"{self.name}.starmap() item {idx} must be a tuple/list of args or a "
                    f"dict of kwargs; got {type(item).__name__}."
                )
        policy = (
            _coerce_retries(retries, label=f"{self.name}.starmap", base=self.retries)
            if retries is not None
            else self.retries
        )
        return self._submission()._fanout(
            calls,
            max_concurrency=max_concurrency,
            return_exceptions=return_exceptions,
            outputs_subdir_template=outputs_subdir_template,
            policy=policy,
            method_name="starmap",
        )

    def _fanout(
        self,
        calls: list[tuple[tuple, dict]],
        *,
        max_concurrency: Optional[int],
        return_exceptions: bool,
        outputs_subdir_template: str,
        policy: Retries,
        method_name: str,
    ) -> list[ShardResult]:
        if max_concurrency is not None and (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError(
                f"{self.name}.{method_name}(max_concurrency=...) must be a positive int "
                f"(or None); got {max_concurrency!r}."
            )
        if not isinstance(return_exceptions, bool):
            raise ValueError(
                f"{self.name}.{method_name}(return_exceptions=...) must be a bool; "
                f"got {return_exceptions!r}."
            )
        if not isinstance(outputs_subdir_template, str) or not outputs_subdir_template.strip():
            raise ValueError(
                f"{self.name}.{method_name}(outputs_subdir_template=...) must be a non-empty "
                "format string."
            )
        # Fail fast before dispatching a single shard: validate binding, repo
        # containment, JSON-serializability of every shard's arguments, and
        # distinct safe output subdirectories.
        module, repo_root, staged = self.app._validate_dispatch_target(
            self, call_label=f"{method_name}(...)"
        )
        base_out = str(self.app._backend_kwargs.get("outputs_dir", "out"))

        if self.app.worker_pool:
            base_out = str(Path(base_out) / uuid.uuid4().hex)
        shard_specs: list[tuple[int, tuple, dict, str, Path]] = []
        seen_subdirs: set[Path] = set()
        for index, (pos, kw) in enumerate(calls):
            pos, kw = self._arguments(pos, kw, shard=index)
            try:
                subdir = outputs_subdir_template.format(index=index)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(
                    f"{self.name}.{method_name}: invalid outputs_subdir_template "
                    f"{outputs_subdir_template!r}: {exc}"
                ) from exc
            shard_out_rel, shard_out_abs = _shard_output(repo_root, base_out, subdir)
            if shard_out_abs in seen_subdirs:
                raise ValueError(
                    f"{self.name}.{method_name}: outputs_subdir_template "
                    f"{outputs_subdir_template!r} produced duplicate subdirectory "
                    f"{shard_out_rel!r} for shard {index}; include '{{index}}' so shards stay "
                    "isolated."
                )
            seen_subdirs.add(shard_out_abs)
            shard_specs.append((index, tuple(pos), kw, shard_out_rel, shard_out_abs))

        if not shard_specs:
            return []

        # Allow the backend to run shared one-time fan-out preparation (e.g.
        # Slurm Apptainer .sif pre-pull, local/SSH Docker image build) before
        # worker threads start concurrently (#258).
        fanout_kwargs = dict(self.app._backend_kwargs)
        prepare_fn = getattr(module, "prepare_fanout", None)
        if callable(prepare_fn):
            prepared = prepare_fn(self.app, staged, **fanout_kwargs)
            if isinstance(prepared, dict):
                fanout_kwargs.update(prepared)

        workers = (
            min(max_concurrency, len(shard_specs))
            if max_concurrency is not None
            else min(DEFAULT_MAP_MAX_CONCURRENCY, len(shard_specs))
        )

        if self.app.worker_pool:
            reuse = self.app.worker_pool.policy
            workers = min(workers, reuse.max_workers * reuse.calls_per_worker)
            # The submission owns a private copy of the App. Share one
            # Docker build per VM within this map, never across submissions.
            self.app._fanout_id = uuid.uuid4().hex

        invocations = [monitor.Invocation(self, shard=spec[0]) for spec in shard_specs]

        def _run_one(spec: tuple[int, tuple, dict, str, Path]) -> ShardResult:
            from runplz.metrics import read_receipt_metrics

            idx, pos, kw, shard_out_rel, shard_out_abs = spec
            if not invocations[idx].dry_run:
                shard_out_rel, shard_out_abs = output_paths.fresh_child(
                    shard_out_rel, shard_out_abs
                )
            shard_out_rel = str(Path(base_out) / shard_out_rel)
            shard_policy = policy
            if policy.checkpoint_uri is not None:
                from runplz.storage.types import StorageRef

                root = policy.checkpoint_uri
                name = _DEFAULT_SHARD_SUBDIR_TEMPLATE.format(index=idx)
                checkpoint = (
                    root.join(name, kind="prefix")
                    if isinstance(root, StorageRef)
                    else f"{root.strip().removesuffix('/')}/{name}/"
                )
                shard_policy = replace(policy, checkpoint_uri=checkpoint)

            attempts = 1

            def started(attempt: int) -> None:
                nonlocal attempts
                attempts = attempt

            value = error = None
            try:
                value, attempts = self._execute_with_retries(
                    list(pos),
                    dict(kw),
                    policy=shard_policy,
                    outputs_dir_override=shard_out_rel,
                    backend_kwargs_override=fanout_kwargs,
                    retry_output=shard_out_abs,
                    invocation=invocations[idx],
                    on_attempt=started,
                )
            except Exception as exc:
                error = exc
            return ShardResult(
                index=idx,
                args=pos,
                kwargs=dict(kw),
                outputs_dir=shard_out_abs,
                value=value,
                error=error,
                attempts=attempts,
                metrics=read_receipt_metrics(shard_out_abs),
            )

        if workers == 1:
            results = [_run_one(spec) for spec in shard_specs]
        else:
            results_by_idx: dict[int, ShardResult] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {pool.submit(_run_one, spec): spec[0] for spec in shard_specs}
                for fut in concurrent.futures.as_completed(future_to_idx):
                    res = fut.result()
                    results_by_idx[res.index] = res
            results = [results_by_idx[i] for i in range(len(shard_specs))]

        failures = [r for r in results if not r.ok]
        if failures and not return_exceptions:
            summary = "; ".join(
                f"shard {f.index}: {type(f.error).__name__}: {f.error}" for f in failures[:5]
            )
            if len(failures) > 5:
                summary += f" (+{len(failures) - 5} more)"
            raise MapError(
                f"{self.name}.{method_name}() failed on {len(failures)}/{len(results)} "
                f"shard(s): {summary}",
                results=results,
                failures=failures,
            )
        return results

    def __call__(self, *args, **kwargs):
        # Show a CWD-relative path when possible — bare absolute paths are
        # noisy (often /Users/.../code/proj/jobs/long_name.py) and obscure
        # the actually-actionable suggestion. Falls back to basename when
        # the file lives outside the cwd (rare; e.g. installed examples).
        try:
            display_path = str(Path(self.module_file).relative_to(Path.cwd()))
        except ValueError:
            display_path = Path(self.module_file).name
        raise RuntimeError(
            f"Plain-calling a runplz Function is intentionally disabled. Use "
            f"`{self.name}.local(*args, **kwargs)` to run it in this process, "
            f"or `{self.name}.remote(*args, **kwargs)` to dispatch it to the "
            f"backend selected on the command line "
            f"(e.g. `runplz brev --instance <box> {display_path}`)."
        )


class App:
    def __init__(
        self,
        name: str,
        *,
        brev_config: Optional[BrevConfig] = None,
        modal_config: Optional[ModalConfig] = None,
        ssh_config: Optional[SshConfig] = None,
        gcp_config: Optional[GcpConfig] = None,
        aws_config: Optional[AwsConfig] = None,
        colab_config: Optional[ColabConfig] = None,
        cloudflare_config: Optional[CloudflareConfig] = None,
        slurm_config: Optional[SlurmConfig] = None,
        experiment_archive: Optional[ExperimentArchive] = None,
        placement_policy: Optional[PlacementPolicy] = None,
        stockout_ledger: Optional[StockoutLedger] = None,
    ):
        if placement_policy is not None and not isinstance(placement_policy, PlacementPolicy):
            raise TypeError("Expected placement_policy=PlacementPolicy(...)")
        if stockout_ledger is not None and not isinstance(stockout_ledger, StockoutLedger):
            raise TypeError("Expected stockout_ledger=StockoutLedger(...)")
        self.name = name
        self.experiment_archive = experiment_archive
        self.placement_policy = placement_policy
        self.stockout_ledger = stockout_ledger if stockout_ledger is not None else StockoutLedger()
        self._placement_rotation = 0
        self._archive_spawns: Optional[list[concurrent.futures.Future]] = None
        self.brev_config = brev_config or BrevConfig()
        self.modal_config = modal_config or ModalConfig()
        self.ssh_config = ssh_config or SshConfig()
        self.colab_config = colab_config or ColabConfig()
        self.cloudflare_config = cloudflare_config or CloudflareConfig()
        self.slurm_config = slurm_config or SlurmConfig()
        # Provisioning clouds have required fields, so they stay None
        # until the user supplies one. bind() raises a pointed error
        # rather than constructing an invalid default.
        self.gcp_config = gcp_config
        self.aws_config = aws_config
        self.group_id: Optional[str] = None
        self.stage: Optional[str] = None
        self.functions: dict[str, Function] = {}
        self.entrypoint: Optional[Callable] = None

        # Runtime-populated by the CLI before local_entrypoint fires.
        self._backend: Optional[str] = None
        self._backend_kwargs: dict = {}
        self.worker_pool = None
        self._fanout_id = None
        # Two values, because three things can set a repo root and they do
        # not have the same lifetime:
        #   _repo_root_value    what dispatch uses (per-bind)
        #   _repo_root_assigned a standing choice made via `app.repo_root = X`
        # A bind(repo_root=...) argument overrides for that call only; it must
        # neither erase a standing choice nor survive into the next bind.
        self._repo_root_value: Optional[Path] = None
        self._repo_root_assigned: Optional[Path] = None
        self._spawn_lock = threading.Lock()
        self._spawn_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _get_spawn_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._spawn_lock:
            if self._spawn_executor is None:
                self._spawn_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_DEFAULT_SPAWN_MAX_CONCURRENCY,
                    thread_name_prefix=f"runplz-spawn-{self.name}",
                )
                app_ref = weakref.ref(self)

                def _cleanup_pool() -> None:
                    app_obj = app_ref()
                    if app_obj is not None:
                        app_obj.shutdown_spawn_pool(wait=False)

                atexit.register(_cleanup_pool)
            return self._spawn_executor

    def shutdown_spawn_pool(self, *, wait: bool = True) -> None:
        """Shut down the background thread pool created by :meth:`Function.spawn`."""
        with self._spawn_lock:
            pool = self._spawn_executor
            self._spawn_executor = None
        if pool is not None:
            pool.shutdown(wait=wait)

    def function(
        self,
        *,
        image: Image,
        gpu: Optional[Union[str, Sequence[str]]] = None,
        accelerator: Optional[accelerators.Accelerator] = None,
        workload: Optional[performance.Workload] = None,
        min_cpu: Optional[float] = None,
        min_memory: Optional[float] = None,
        min_gpu_memory: Optional[float] = None,
        min_gpus: Optional[int] = None,
        min_disk: Optional[float] = None,
        local_nvme_gb: Optional[float] = None,
        timeout: int = 60 * 60,
        env: Optional[dict] = None,
        secrets: Optional[Iterable[str]] = None,
        volumes: Optional[dict] = None,
        outputs: Any = None,
        preconditions: Optional[dict] = None,
        backend_config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        retries: Union[int, Retries] = 0,
        stage: Optional[str] = None,
        placement_policy: Optional[PlacementPolicy] = None,
    ):
        def decorator(fn: Callable) -> Function:
            f = Function(
                self,
                fn,
                image=image,
                gpu=gpu,
                accelerator=accelerator,
                workload=workload,
                min_cpu=min_cpu,
                min_memory=min_memory,
                min_gpu_memory=min_gpu_memory,
                min_gpus=min_gpus,
                min_disk=min_disk,
                local_nvme_gb=local_nvme_gb,
                timeout=timeout,
                env=env or {},
                secrets=secrets,
                volumes=volumes,
                outputs=outputs,
                preconditions=preconditions,
                backend_config=backend_config,
                retries=retries,
                stage=stage,
                placement_policy=placement_policy,
            )
            self.functions[f.name] = f
            return f

        return decorator

    def local_entrypoint(self):
        def decorator(fn: Callable) -> Callable:
            if self.entrypoint is not None:
                # Last-wins would leave the first driver unreachable with no
                # output at all — the CLI runs one and never mentions the
                # other. Every comparable ambiguity here is an error: multiple
                # Apps in a script, or multiple @app.function with no
                # entrypoint to disambiguate. Issue #87.
                raise ValueError(
                    f"{self.name} already has an @app.local_entrypoint "
                    f"({getattr(self.entrypoint, '__name__')}); only one is allowed. "
                    f"Remove one, or have it call the other."
                )
            self.entrypoint = fn
            return fn

        return decorator

    def run_entrypoint(self, /, *args, **kwargs):
        """Run the driver and optionally archive its artifacts once on success.

        Parameters
        ----------
        *args, **kwargs
            Arguments for the local entrypoint. Bind a backend before running
            a driver that dispatches workers or publishes an archive.

        Returns
        -------
        object
            The driver's synchronous return value.
        """
        if self.entrypoint is None:
            raise RuntimeError("Define an @app.local_entrypoint before calling run_entrypoint")
        archive = self.experiment_archive
        if archive is None:
            return invoke_sync(self.entrypoint, *args, **kwargs)

        from runplz.experiments import publish_experiment

        root = self.require_repo_root(context="Experiment archive")
        if self._backend_kwargs.get("detach"):
            raise ValueError("Experiment archives require attached runs")
        if self._archive_spawns is not None:
            raise RuntimeError("An archive entrypoint is already running on this App")
        spawns: list[concurrent.futures.Future] = []
        self._archive_spawns = spawns
        try:
            result = invoke_sync(self.entrypoint, *args, **kwargs)
            for future in spawns:
                future.result()
            source = (root / archive.directory).resolve()
            if source == root or not source.is_relative_to(root):
                raise ValueError("Archive directory must stay inside the repository")
            publish_experiment(
                source,
                bucket=archive.bucket,
                name=archive.name or self.name,
                metadata=archive.metadata,
                region=archive.region,
            )
            return result
        finally:
            self._archive_spawns = None

    def reuse_workers(self, **limits):
        """Scope attached calls using the limits in :class:`runplz.workers.WorkerReuse`.

        Defaults to one VM, one call at a time, a two-hour lifetime and
        five minutes idle. Set max_workers (formerly max_concurrency) for the VM limit and
        calls_per_worker for parallel Docker calls per VM. Only GCE
        enforces a provider deadline after launcher loss.

        Set single_use=True to retire workers after one call. With
        preserve_on_error=False, on_finish applies even after failure or at
        the provider deadline. Deletion can lose uncollected outputs.
        """
        from runplz.workers import WorkerPool, WorkerReuse

        return WorkerPool(self, WorkerReuse(**limits))

    def teardown_scope(self, *, max_workers: int = 8):
        """Enable non-blocking parallel VM teardown and confirm all deletions on exit (#521)."""
        from runplz.teardown import teardown_scope

        return teardown_scope(max_workers=max_workers)

    def wait_for_teardowns(
        self,
        timeout: Optional[float] = None,
        *,
        backend: Optional[str] = None,
        zone: Optional[str] = None,
    ):
        """Wait for all pending background VM teardowns to complete (#521)."""
        from runplz.teardown import wait_for_teardowns

        return wait_for_teardowns(timeout=timeout, backend=backend, zone=zone)

    def bind(
        self,
        backend: str,
        *,
        instance: Optional[str] = None,
        host: Optional[str] = None,
        outputs_dir: str = "out",
        build: bool = True,
        detach: Optional[bool] = None,
        worker_lifetime_seconds: Optional[int] = None,
        repo_root: Optional[Path] = None,
        group_id: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> "App":
        """Attach a backend to this App from pure Python, no CLI needed.

        Args:
          backend: one of `runplz.backends.registry.names()` — local, brev,
            modal, ssh, gcp, aws, colab, cloudflare, slurm.
          instance: optional for `backend="brev"` (omit for ephemeral); rejected for others.
          host: required for SSH, optional for Slurm. The
            ssh endpoint (hostname, user@host, or an ssh config alias).
          outputs_dir: host dir to collect `/out` (or `.runplz/publication.json`
            when `outputs=` is declared) into. Applies to all backends.
          build: local-only. `False` skips `docker build` and reuses the last
            tagged image. Rejected for non-local backends.
          detach: override detach mode on backends that support it (modal,
            cloudflare, slurm, colab, gcp). Return after submission; collect
            later with `runplz collect`.
          worker_lifetime_seconds: require a provider deadline from VM startup.
            Unsupported backends and retained workers reject this guarantee.
          repo_root: skip the git lookup and use this. The CLI knows the
            script being run, which is more authoritative than the module a
            function happens to be defined in — and it saves a second
            `git rev-parse`.

        Use from a `if __name__ == "__main__":` guard in your script:

            app.bind("local")
            app.bind("brev", instance="my-gpu-box")
            app.bind("ssh",  host="gpu.example.com")
            train.remote()

        …which is what `runplz <backend> jobs/train.py` does under the hood.
        The CLI is preferred for CI/shared scripts; this is for notebooks
        and one-off runs where you already have `app` in scope.
        """
        if self.worker_pool:
            raise ValueError("Cannot rebind an App in a worker scope")
        spec = registry.get(backend)
        registry.resolve_detach(backend, detach)
        if spec.required_config_attr and getattr(self, spec.required_config_attr) is None:
            raise ValueError(
                f"backend={backend!r} needs App(..., {spec.required_config_attr}=...). "
                f"It provisions a box for you, so it needs to know where: "
                f"project/zone for gcp, region/key_name for aws."
            )
        if instance is not None and not spec.accepts_instance:
            raise ValueError(
                f"--instance / instance=... only applies to the brev backend "
                f"(got backend={backend!r})."
            )
        if spec.requires_host and not host:
            raise ValueError(
                f"the {backend} backend needs a host: pass --host <target> on the "
                "command line, or host=... to App.bind()."
            )
        if host is not None and not spec.accepts_host:
            raise ValueError(
                f"--host / host=... only applies to ssh/slurm backends (got backend={backend!r})."
            )
        if not build and not spec.accepts_no_build:
            raise ValueError(
                f"--no-build / build=False only applies to the local backend "
                f"(it skips `docker build`). On backend={backend!r} it would be "
                f"silently ignored."
            )
        from runplz.storage.runtime import validate_outputs
        from runplz.storage.volumes import resolve_volumes

        for fn in self.functions.values():
            if fn.volumes:
                resolve_volumes(backend, fn.volumes, fn_name=fn.name)
            if fn.outputs:
                validate_outputs(fn.outputs, fn_name=fn.name)
            if backend in BACKEND_CONFIG_TYPES and backend in fn.backend_config:
                resolve_backend_config(self, backend, fn)
        if not outputs_dir or not str(outputs_dir).strip():
            raise ValueError("outputs_dir must be a non-empty path string.")
        # Only needed to *infer* the repo root — with one handed in, or a
        # standing assignment, there is nothing to locate.
        if not self.functions and repo_root is None and self._repo_root_assigned is None:
            raise RuntimeError(
                "App.bind() needs at least one @app.function() declared so we "
                "can locate the script's repo root, or an explicit repo_root."
            )
        if worker_lifetime_seconds is not None:
            from runplz.backends.gcp import worker_deadline

            if backend != "gcp":
                raise ValueError(
                    f"{backend} cannot guarantee a worker lifetime after launcher loss"
                )
            for fn in self.functions.values():
                cfg = self.resolve_config(backend, fn)
                worker_deadline(
                    cfg, cfg.detach if detach is None else detach, worker_lifetime_seconds
                )
        # Recomputed from scratch on every bind, in precedence order, so no
        # branch can leave a stale value behind from a previous call.
        if repo_root is not None:
            root = _coerce_repo_root(repo_root, "repo_root")
        elif self._repo_root_assigned is not None:
            root = self._repo_root_assigned
        else:
            any_fn = next(iter(self.functions.values()))
            root = repo_root_for(Path(any_fn.module_file))
        group, stage = (
            monitor.label(group_id if group_id is not None else os.getenv("RUNPLZ_GROUP_ID")),
            monitor.label(stage if stage is not None else os.getenv("RUNPLZ_STAGE")),
        )
        options: dict[str, Any] = {"outputs_dir": outputs_dir}
        if worker_lifetime_seconds is not None:
            options["worker_lifetime_seconds"] = worker_lifetime_seconds
        if spec.accepts_detach and detach is not None:
            options["detach"] = detach
        # Which selector each backend takes comes from the registry too, so
        # this stays right when a backend is added.
        if spec.accepts_instance:
            options["instance"] = instance
        if spec.accepts_host:
            options["host"] = host
        if spec.accepts_no_build and not build:
            options["build"] = False
        with self._spawn_lock:
            self._repo_root_value = root
            self.group_id, self.stage = group, stage
            self._backend = backend
            self._backend_kwargs = options
        return self

    @property
    def repo_root(self) -> Optional[Path]:
        """Local directory staged to the remote.

        Normally inferred from the job script's location. Assign it to
        override; the value is resolved to an absolute path, so a string or a
        relative path is accepted and fails here rather than deep inside
        dispatch after a box has been paid for.
        """
        return self._repo_root_value

    @repo_root.setter
    def repo_root(self, value) -> None:
        if value is None:
            self._repo_root_value = None
            self._repo_root_assigned = None
            return
        resolved = _coerce_repo_root(value, "App.repo_root")
        self._repo_root_value = resolved
        # A standing choice: it outlives any single bind(), unlike a
        # bind(repo_root=...) argument.
        self._repo_root_assigned = resolved

    def require_repo_root(self, *, context: str = "dispatch") -> Path:
        """Return `repo_root`, or raise if it is unset.

        One definition of the invariant, called from `_dispatch` and from each
        backend's `run()`. It used to be re-derived and re-worded in four
        places, so the same state produced different guidance depending on
        which entry point you came through.
        """
        if self._repo_root_value is None:
            raise RuntimeError(
                f"{context} needs App.repo_root, which is not set. Dispatch "
                "through the `runplz` CLI or call App.bind(...), either of "
                "which sets it."
            )
        return self._repo_root_value

    def _validate_dispatch_target(self, function: Function, *, call_label: str = "remote(...)"):
        if self._backend is None:
            raise RuntimeError(
                f"{function.name}.{call_label} was called but no backend is "
                "selected. runplz Functions dispatch via the `runplz` CLI, "
                "which binds a backend before invoking @local_entrypoint. "
                f"Run: `runplz <{'|'.join(registry.names())}> {function.module_file}`. "
                f"(For in-process execution without a backend, use "
                f"{function.name}.local(...) instead.)"
            )
        # registry.load() first: an unknown backend is the more specific
        # error, and load() only imports a module -- nothing is provisioned.
        module = registry.load(self._backend)
        # Checked here, not in a backend: every backend funnels through this
        # method, and the provisioning ones would otherwise create and pay for
        # a box before noticing that no repo could be staged to it.
        repo_root = self.require_repo_root(context=f"{function.name}.{call_label}")
        # The backends compute the script's path *relative to* repo_root to
        # find it on the remote. If it is not underneath, `relative_to` raises
        # -- but only after a provisioning backend has created a paid box,
        # waited for ssh and rsynced the whole tree up. Check it here instead.
        script = Path(function.module_file).resolve()
        if not script.is_relative_to(repo_root):
            raise ValueError(
                f"App.repo_root ({repo_root}) does not contain "
                f"{function.name}'s script ({script}). runplz stages repo_root "
                f"to the remote and locates the script inside it, so the script "
                f"must live under it."
            )
        _require_sync(function.fn)
        # The wire target is a file and a single module attribute. For an
        # inferred target, check the binding without importing user code again.
        # An explicitly substituted script has its own namespace.
        fn = function.fn
        if script == Path(inspect.getfile(fn)).resolve():
            binding = getattr(fn, "__globals__", {}).get(function.name)
            if isinstance(binding, Function):
                binding = binding.fn
            if getattr(fn, "__qualname__", "") != function.name or binding is not fn:
                raise ValueError(
                    f"Cannot dispatch {function.name!r} by name in {script}. "
                    "Define the worker at module level and keep its original name bound."
                )
        # env and secrets may have been edited since decoration. Check them
        # before a batch can allocate workers.
        _validate_secrets(function.name, function.secrets, env_keys=function.env)
        if (
            function.accelerator
            and self.worker_pool
            and self.worker_pool.policy.calls_per_worker > 1
        ):
            # Resolve capabilities against the whole VM, but expose only
            # the devices assigned to one call to the bootstrap.
            placement = self.worker_pool.policy.placement_function(function)
            resolved, _ = accelerators.resolve(placement, self._backend)
            count = function.accelerator.count
            concrete = function.with_options(
                accelerator=None,
                gpu=resolved.gpu,
                min_gpus=count,
                min_gpu_memory=resolved.min_gpu_memory,
                env={**resolved.env, "RUNPLZ_ACCELERATOR_COUNT": str(count)},
            )
        else:
            concrete, _ = accelerators.resolve(function, self._backend)
        if registry.get(self._backend).stages_with_rsync and not getattr(
            self.resolve_config(self._backend, concrete), "dry_run", False
        ):
            from runplz.backends.ssh_common import select_job_sources

            select_job_sources(repo_root, script, self._backend_kwargs.get("outputs_dir"))
        return module, repo_root, concrete

    def resolve_config(self, backend: str, function: Optional[Function] = None) -> Any:
        """Return the effective backend config for ``(self, backend, function)``."""
        return resolve_backend_config(self, backend, function)

    def resolve_placement_policy(
        self, backend: str, function: Optional[Function] = None
    ) -> Optional[PlacementPolicy]:
        """Return the effective :class:`PlacementPolicy` for ``(self, backend, function)``."""
        return resolve_placement_policy(self, backend, function)

    def next_placement_rotation(self) -> int:
        """Return a monotonically increasing index used to rotate zones across shards."""
        with self._spawn_lock:
            idx = self._placement_rotation
            self._placement_rotation += 1
            return idx

    def _is_detached_dispatch(
        self, call_kwargs: Mapping[str, Any], function: Optional[Function] = None
    ) -> bool:
        if not self._backend:
            return False
        default = False
        if registry.get(self._backend).accepts_detach:
            cfg = resolve_backend_config(self, self._backend, function)
            default = getattr(cfg, "detach", False)
        return registry.resolve_detach(self._backend, call_kwargs.get("detach"), default)

    def _dispatch(
        self,
        function: Function,
        args: list,
        kwargs: dict,
        *,
        outputs_dir_override: Optional[str] = None,
        backend_kwargs_override: Optional[Mapping[str, Any]] = None,
        _attempt: int = 1,
        _invocation: Optional[monitor.Invocation] = None,
    ):
        module, repo_root, function = self._validate_dispatch_target(function)
        call_kwargs = (
            dict(backend_kwargs_override)
            if backend_kwargs_override is not None
            else dict(self._backend_kwargs)
        )
        if outputs_dir_override is not None:
            call_kwargs["outputs_dir"] = outputs_dir_override
        invocation = _invocation or monitor.Invocation(function)
        if invocation.pool:
            call_kwargs["pool"] = invocation.pool
            if outputs_dir_override is None:
                call_kwargs["outputs_dir"] = str(
                    Path(call_kwargs["outputs_dir"])
                    / str(invocation.identity["invocation_id"])
                    / f"attempt-{_attempt}"
                )
        outputs_dir = call_kwargs.get("outputs_dir", "out")
        resolved_out = (repo_root / outputs_dir).resolve()
        if invocation.pool:
            invocation.pool.outputs.append(resolved_out)
        detached = self._is_detached_dispatch(call_kwargs, function)
        active_cfg = (
            resolve_backend_config(self, self._backend, function)
            if self._backend in BACKEND_CONFIG_TYPES
            else None
        )
        dry_run = bool(getattr(active_cfg, "dry_run", False))
        if self._archive_spawns is not None and (dry_run or detached):
            raise ValueError("Experiment archives require attached runs without dry_run")
        if function.min_gpu_memory is not None:
            from runplz.backends.provisioning import eligible_gpus

            try:
                eligible_gpus(function.gpu, function.min_gpu_memory)
            except ValueError:
                invocation.emit("failed", attempt=_attempt)
                raise
            # Carry effective overrides to the worker, which imports the original
            # decorated function and cannot otherwise see with_options().
            function = function.with_options(
                env={
                    **function.env,
                    "RUNPLZ_MIN_GPU_MEMORY_GB": str(function.min_gpu_memory),
                    "RUNPLZ_MIN_GPUS": str(function.min_gpus or 1),
                }
            )
        if function.workload is not None and not dry_run:
            function = function.with_options(
                env={**function.env, "RUNPLZ_PERFORMANCE_ID": invocation.identity["invocation_id"]}
            )
        from runplz.metrics import clear_run_metrics
        from runplz.storage.runtime import clear_rpc_result, read_rpc_result

        if detached or dry_run:
            invocation.channel.status = "unsupported"
        if invocation.channel.status in ("active", "finished"):
            stream = f"{invocation.identity['invocation_id']}-{_attempt}"
            function = function.with_options(env={**function.env, "RUNPLZ_STREAM_ID": stream})
        if invocation.identity["group_id"]:
            ids = invocation.identity
            fields = dict(
                RUNPLZ_GROUP_ID=ids["group_id"],
                RUNPLZ_INVOCATION_ID=ids["invocation_id"],
                RUNPLZ_ATTEMPT=str(_attempt),
            )
            if ids["shard"] is not None:
                fields["RUNPLZ_SHARD_ID"] = str(ids["shard"])
            if ids["stage"]:
                fields["RUNPLZ_STAGE"] = ids["stage"]
            function = function.with_options(env={**function.env, **fields})
        ownership = (
            nullcontext(resolved_out)
            if dry_run or detached or invocation.pool
            else output_paths.attached_output(resolved_out)
        )
        with ownership as owned:
            if owned != resolved_out:
                call_kwargs["outputs_dir"] = str(owned)
            if not detached and not dry_run:
                from runplz.receipts import begin_attempt

                begin_attempt(owned, invocation.identity, _attempt)
                clear_rpc_result(owned)
                clear_run_metrics(owned)
            invocation.start(owned, _attempt)

            def record(error):
                invocation.record(function, owned, detached, error)

            with on_completion(record):
                try:
                    ret = module.run(self, function, args, kwargs, **call_kwargs)
                except CapacityExhausted as exc:
                    if _attempt > 1:
                        # Earlier attempts might already have executed user code.
                        raise ProvisioningError(
                            f"Capacity exhausted on job attempt {_attempt}: {exc}"
                        ) from exc
                    raise
            if detached or dry_run or ret is not None:
                return ret
            try:
                found, decoded = read_rpc_result(owned)
            except Exception as exc:
                raise FinalizationError(f"Job completed but result decoding failed: {exc}") from exc
            return decoded if found else None


def _shard_output(repo: Path, base: str, subdir: str) -> tuple[str, Path]:
    """A retry owns a dedicated child, never the output root or a symlink target."""
    child = PurePosixPath(subdir.strip().replace("\\", "/"))
    root = (repo / base).resolve()
    path = root / child
    if (
        not child.parts
        or child.is_absolute()
        or ".." in child.parts
        or ".runplz" in child.parts
        or path.resolve() != path
    ):
        raise ValueError(f"Shard output subdirectory must be a safe relative path: {subdir!r}.")
    return str(child), path


def _ensure_json_safe(args, kwargs, *, label="Function.remote(...)"):
    from runplz.storage.runtime import decode_rpc_value, encode_rpc_value

    try:
        encoded = json.dumps(encode_rpc_value([list(args), dict(kwargs)]))
    except (TypeError, ValueError, RecursionError) as exc:
        raise TypeError(
            f"{label} args must be JSON-serializable or runplz.storage descriptors. ({exc})"
        ) from exc
    return decode_rpc_value(json.loads(encoded))


def _coerce_repo_root(value, label: str) -> Path:
    """Resolve a repo root to an absolute directory, or fail here.

    `bind()` already validates `outputs_dir` this way. Without it,
    `repo_root = ""` resolves to the process CWD and silently rsyncs whatever
    the caller happened to be sitting in — a home directory, or `/` — up to a
    remote box, and a typo'd path is only noticed after provisioning.
    """
    # os.fspath so a PathLike is checked too, not only `str`. Note the limit:
    # `Path("")` is already `Path(".")` at construction, so it is
    # indistinguishable from a deliberate `"."` here and resolves to the CWD.
    # Only the raw empty/whitespace string can be caught.
    if not os.fspath(value).strip():
        raise ValueError(f"{label} must be a non-empty path")
    path = Path(value).resolve()
    if not path.is_dir():
        raise ValueError(f"{label} must be an existing directory, got {path}")
    return path


def repo_root_for(script_path: Path) -> Path:
    for parent in [script_path.parent, *script_path.parents]:
        if (parent / ".git").exists():
            return parent
    return script_path.parent


def validate_image_vs_brev_mode(*, fn_name: str, image: Image, brev_config: BrevConfig):
    """Catch image/Brev-mode mismatches before we ssh anywhere.

    Called from the Brev backend's `run()` entrypoint — not at function
    decoration — because local/modal users shouldn't be constrained by
    the Brev config on a shared App. A Dockerfile image is fine with
    Modal and local regardless of what `brev_config.mode` says.
    """
    if image.dockerfile is None:
        return  # registry-based images work with every mode
    if brev_config.mode == "container":
        raise ValueError(
            f"@app.function({fn_name}): BrevConfig(mode='container') requires "
            f"Image.from_registry(...). Image.from_dockerfile(...) can't "
            f"translate to inline installs on a container-mode Brev box. "
            f"Either switch the image to Image.from_registry(...) + DSL ops, "
            f"or set brev_config=BrevConfig(mode='vm')."
        )
    if brev_config.mode == "vm" and not brev_config.use_docker:
        raise ValueError(
            f"@app.function({fn_name}): BrevConfig(mode='vm', use_docker=False) "
            f"runs the function natively over ssh and ignores any Dockerfile. "
            f"Use Image.from_registry(...) or flip use_docker=True."
        )


def _validate_volumes(fn_name: str, volumes) -> dict:
    """Normalize and check ``{mount_path: volume_name_or_VolumeSpec}``."""
    from runplz.storage.volumes import validate_volume_map

    return validate_volume_map(fn_name, volumes)


def _validate_outputs(fn_name: str, outputs) -> tuple:
    """Normalize and check ``@app.function(outputs=...)`` destinations."""
    from runplz.storage.runtime import normalize_outputs

    return normalize_outputs(fn_name, outputs)


def _validate_secrets(fn_name: str, secrets, *, env_keys) -> tuple[str, ...]:
    """Normalize and check ``@app.function(secrets=...)`` env var names."""
    from runplz.storage.runtime import normalize_secrets

    return normalize_secrets(fn_name, secrets, env_keys=env_keys)


def _normalize_gpu_spec(
    fn_name: str, gpu: Optional[Union[str, Sequence[str]]]
) -> Optional[Union[str, list[str]]]:
    """Validate and normalize ``gpu=`` (single SKU string or ordered fallback list) (#272)."""
    if gpu is None:
        return None
    if isinstance(gpu, str):
        cleaned = gpu.strip()
        if not cleaned:
            raise ValueError(
                f"@app.function({fn_name}): gpu must be a non-empty string, "
                "non-empty sequence of strings, or None."
            )
        return cleaned
    if isinstance(gpu, (list, tuple)):
        if not gpu:
            raise ValueError(
                f"@app.function({fn_name}): gpu fallback sequence must be non-empty; got {gpu!r}."
            )
        out: list[str] = []
        for item in gpu:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"@app.function({fn_name}): every gpu fallback entry must be a non-empty "
                    f"string; got {item!r}."
                )
            tok = item.strip()
            if tok not in out:
                out.append(tok)
        return out
    raise ValueError(
        f"@app.function({fn_name}): gpu must be a non-empty string, "
        f"non-empty sequence of strings, or None; got {gpu!r}."
    )


def _positive_resource(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value > 0
        and math.isfinite(value)
    )


def _validate_resources(
    *,
    fn_name: str,
    gpu: Optional[Union[str, Sequence[str]]],
    min_cpu: Optional[float],
    min_memory: Optional[float],
    min_gpu_memory: Optional[float],
    min_gpus: int,
    min_disk: Optional[float],
    local_nvme_gb: Optional[float] = None,
    timeout: int,
):
    _normalize_gpu_spec(fn_name, gpu)
    positive = {
        "min_cpu": min_cpu,
        "min_memory": min_memory,
        "min_gpu_memory": min_gpu_memory,
        "min_disk": min_disk,
        "local_nvme_gb": local_nvme_gb,
    }
    for label, value in positive.items():
        if value is not None and not _positive_resource(value):
            raise ValueError(
                f"@app.function({fn_name}): {label} must be > 0 when set; got {value!r}."
            )
    if isinstance(min_gpus, bool) or not isinstance(min_gpus, int) or min_gpus < 1:
        raise ValueError(
            f"@app.function({fn_name}): min_gpus must be a positive int; got {min_gpus!r}."
        )
    # Multi-GPU without an explicit model is fine *if* the user has at least
    # told the selector what kind of GPU to look for (via min_gpu_memory).
    # Otherwise the request is too vague — refuse to provision random GPUs.
    if min_gpus > 1 and gpu is None and min_gpu_memory is None:
        raise ValueError(
            f"@app.function({fn_name}): min_gpus={min_gpus} without gpu=... "
            "needs at least min_gpu_memory= so the selector can filter sensibly."
        )
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError(
            f"@app.function({fn_name}): timeout must be a positive int (seconds); got {timeout!r}."
        )


_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _normalize_env(fn_name: str, raw: Optional[dict]) -> dict:
    """Validate the user's `env=` dict and return a clean copy.

    Every entry is rendered into remote shell as ``export KEY=<quoted value>``.
    Values are quoted; keys cannot be, because a shell variable name is not a
    word that quoting applies to. A key that is not a valid identifier
    therefore produces shell that *parses* — so `sh -n` does not catch it —
    and fails at runtime::

        $ bash -c 'set -euo pipefail; export MY-VAR=x; echo reached'
        bash: export: `MY-VAR=x': not a valid identifier   # exit 1

    The remote command runs under ``set -euo pipefail``, so that aborts the
    whole job, after the box has been provisioned and the repo rsynced, with
    an error naming neither runplz nor the offending key. Checked here
    instead: the laptop knows everything it needs to. Issue #88.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"@app.function({fn_name}): env must be a dict; got {type(raw).__name__}.")
    cleaned: dict = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(
                f"@app.function({fn_name}): env key {key!r} is not a valid shell "
                f"identifier. Use letters, digits and underscores, not starting "
                f"with a digit — the remote `export` would fail mid-run otherwise."
            )
        cleaned[key] = value
    return cleaned


def _normalize_preconditions(fn_name: str, raw: Optional[dict]) -> dict:
    """Validate the user's `preconditions=` dict and return a clean copy.

    Rejects unknown keys (typos like ``shm_gib`` would silently no-op
    otherwise) and non-positive values.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"@app.function({fn_name}): preconditions must be a dict; got {type(raw).__name__}."
        )
    cleaned: dict = {}
    for key, value in raw.items():
        if key not in PRECONDITION_KEYS:
            raise ValueError(
                f"@app.function({fn_name}): unknown precondition key {key!r}. "
                f"Supported: {', '.join(PRECONDITION_KEYS)}."
            )
        if not _positive_resource(value):
            raise ValueError(
                f"@app.function({fn_name}): precondition {key}={value!r} must be a positive number."
            )
        cleaned[key] = float(value)
    return cleaned
