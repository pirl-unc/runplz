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
    "ShardResult",
    "MapError",
    "RemoteFuture",
    "GatherError",
    "gather",
    "repo_root_for",
    "validate_image_vs_brev_mode",
    "PRECONDITION_KEYS",
]


import atexit
import concurrent.futures
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import uuid
import warnings
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

from runplz.backends import registry
from runplz.config import (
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
from runplz.errors import JobTimeoutError, OutOfMemoryError
from runplz.image import Image

_DEFAULT_MAP_MAX_CONCURRENCY = 32
_DEFAULT_SPAWN_MAX_CONCURRENCY = 64
_DEFAULT_SHARD_SUBDIR_TEMPLATE = "shard-{index:04d}"
_SPAWN_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_RETRY_CONTROL_KWARGS = frozenset(
    {
        "retries",
        "retry_delay",
        "retry_backoff",
        "retry_on",
        "retry_memory_multiplier",
        "max_memory",
        "retry_timeout_multiplier",
    }
)
_SPAWN_CONTROL_KWARGS = _RETRY_CONTROL_KWARGS | frozenset({"outputs_subdir"})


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

    def done(self) -> bool:
        return self._future.done()

    def running(self) -> bool:
        return self._future.running()

    def cancel(self) -> bool:
        return self._future.cancel()

    def cancelled(self) -> bool:
        return self._future.cancelled()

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
        if self._future.cancelled():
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


def gather(
    *futures: Any,
    return_exceptions: bool = False,
    timeout: Optional[float] = None,
) -> list[Any]:
    """Wait for spawned :class:`RemoteFuture` handles and return results in input order (#265).

    Accepts variadic futures (``gather(f1, f2, f3)``) or a single iterable of
    futures (``gather([f1, f2, f3])``). Always waits for every future to finish
    before raising so sibling cloud/Slurm jobs are not orphaned mid-teardown.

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

    raw_futures = [rf._future for rf in flat]
    _, not_done = concurrent.futures.wait(raw_futures, timeout=timeout)
    if not_done:
        pending_names = [rf.function.name for rf in flat if rf._future in not_done]
        extra = f" (+{len(pending_names) - 5} more)" if len(pending_names) > 5 else ""
        raise TimeoutError(
            f"gather() timed out after {timeout}s waiting for {len(not_done)}/{len(flat)} "
            f"future(s): {', '.join(pending_names[:5])}{extra}"
        )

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
        gpu: Optional[str],
        timeout: int,
        env: dict,
        min_cpu: Optional[float] = None,
        min_memory: Optional[float] = None,
        min_gpu_memory: Optional[float] = None,
        min_disk: Optional[float] = None,
        local_nvme_gb: Optional[float] = None,
        num_gpus: int = 1,
        min_gpus: Optional[int] = None,
        preconditions: Optional[dict] = None,
        volumes: Optional[dict] = None,
        outputs: Any = None,
        secrets: Optional[Iterable[str]] = None,
        backend_config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        retries: int = 0,
        retry_delay: float = 2.0,
        retry_backoff: float = 2.0,
        retry_on: Optional[tuple[type[BaseException], ...]] = None,
        retry_memory_multiplier: float = 2.0,
        max_memory: Optional[float] = None,
        retry_timeout_multiplier: float = 1.5,
    ):
        # min_gpus is the canonical name going forward (parallels min_cpu /
        # min_memory / min_gpu_memory). num_gpus is the legacy alias — kept
        # so existing scripts don't break. Setting both with conflicting
        # values is rejected so we never silently drop one.
        fn_name: str = getattr(fn, "__name__")
        num_gpus = _coalesce_min_gpus(fn_name, min_gpus=min_gpus, num_gpus=num_gpus)
        _validate_resources(
            fn_name=fn_name,
            gpu=gpu,
            min_cpu=min_cpu,
            min_memory=min_memory,
            min_gpu_memory=min_gpu_memory,
            min_disk=min_disk,
            local_nvme_gb=local_nvme_gb,
            num_gpus=num_gpus,
            timeout=timeout,
        )
        self.app = app
        self.fn = fn
        self.image = image
        # {mount_path: volume_name}. Durable storage the backend mounts into
        # the container, for outputs too large or too long-lived to come back
        # through the normal return path. Names, not live volume objects: the
        # Modal backend generates an entrypoint file and shells to `modal run`,
        # so nothing constructed in this process crosses into it.
        self.volumes = _validate_volumes(fn_name, volumes)
        self.outputs = _validate_outputs(fn_name, outputs)
        # Resource requests — all minimums. Units: vCPUs (float OK), GB for
        # everything memory/disk-related. Each backend picks a matching
        # instance (Modal: direct; Brev: via `brev search`).
        #
        # `gpu`: exact GPU name (one of Modal's accepted labels). Common:
        #   - "T4"            Turing,   16 GB,   sm_75
        #   - "L4"            Ada,      24 GB,   sm_89
        #   - "L40S"          Ada,      48 GB,   sm_89
        #   - "A10" / "A10G"  Ampere,   24 GB,   sm_86
        #   - "A100-40GB"     Ampere,   40 GB,   sm_80
        #   - "A100-80GB"     Ampere,   80 GB,   sm_80
        #   - "H100"          Hopper,   80 GB,   sm_90
        #   - "H200"          Hopper,  141 GB,   sm_90
        #   - "V100"          Volta,    16 GB,   sm_70
        self.gpu = gpu
        self.min_cpu = min_cpu  # vCPUs (float for fractional on Modal)
        self.min_memory = min_memory  # GB of RAM
        self.min_gpu_memory = min_gpu_memory  # GB of VRAM per GPU
        self.min_disk = min_disk  # GB of disk
        self.local_nvme_gb = (
            float(local_nvme_gb) if local_nvme_gb is not None else None
        )  # GB of fast local scratch exposed via RUNPLZ_SCRATCH (#266)
        # Minimum number of GPUs. Maps to `brev search --min-gpus N`, Modal's
        # `gpu="A100-80GB:4"` count-suffix syntax, and the SSH backend's
        # spec-mismatch probe. Default 1 means "give me one of whatever
        # `gpu=...` asks for" when `gpu` is set. With gpu=None and no
        # min_gpu_memory, this is ignored (we don't allocate GPU-less
        # multi-GPU boxes). The legacy `num_gpus` attribute is kept as
        # an alias so existing dispatch code (brev / modal) keeps working.
        self.num_gpus = num_gpus
        self.min_gpus = num_gpus
        self.timeout = timeout
        self.env = _normalize_env(fn_name, env)
        self.secrets = _validate_secrets(fn_name, secrets, env_keys=self.env.keys())
        # Preconditions: declarative remote-state requirements probed *after*
        # rsync_up but *before* bootstrap, so a misprovisioned box (small
        # /dev/shm, full disk, missing GPU) fails fast instead of wasting
        # paid GPU minutes on a doomed run. See runplz/backends/ssh_common.py
        # `check_preconditions`. v1 keys: shm_gb, disk_free_gb, gpu_count,
        # gpu_memory_gb. Issue #56.
        self.preconditions = _normalize_preconditions(fn_name, preconditions)
        self.backend_config = validate_backend_config_overrides(fn_name, backend_config)
        _validate_retry_policy(
            f"@app.function({fn_name})",
            retries=retries,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
            retry_memory_multiplier=retry_memory_multiplier,
            max_memory=max_memory,
            retry_timeout_multiplier=retry_timeout_multiplier,
        )
        self.retries = retries
        self.retry_delay = float(retry_delay)
        self.retry_backoff = float(retry_backoff)
        self.retry_on = retry_on
        self.retry_memory_multiplier = float(retry_memory_multiplier)
        self.max_memory = float(max_memory) if max_memory is not None else None
        self.retry_timeout_multiplier = float(retry_timeout_multiplier)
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
            "min_cpu",
            "min_memory",
            "min_gpu_memory",
            "min_disk",
            "local_nvme_gb",
            "num_gpus",
            "min_gpus",
            "timeout",
            "env",
            "preconditions",
            "volumes",
            "outputs",
            "secrets",
            "backend_config",
            "retries",
            "retry_delay",
            "retry_backoff",
            "retry_on",
            "retry_memory_multiplier",
            "max_memory",
            "retry_timeout_multiplier",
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

        has_min_gpus = "min_gpus" in overrides
        has_num_gpus = "num_gpus" in overrides
        if has_min_gpus and has_num_gpus:
            min_gpus_arg = overrides["min_gpus"]
            num_gpus_arg = overrides["num_gpus"]
        elif has_min_gpus:
            min_gpus_arg = overrides["min_gpus"]
            num_gpus_arg = 1
        elif has_num_gpus:
            min_gpus_arg = None
            num_gpus_arg = overrides["num_gpus"]
        else:
            min_gpus_arg = None
            num_gpus_arg = self.num_gpus

        clone = Function(
            self.app,
            self.fn,
            image=overrides.get("image", self.image),
            gpu=overrides.get("gpu", self.gpu),
            min_cpu=overrides.get("min_cpu", self.min_cpu),
            min_memory=overrides.get("min_memory", self.min_memory),
            min_gpu_memory=overrides.get("min_gpu_memory", self.min_gpu_memory),
            min_disk=overrides.get("min_disk", self.min_disk),
            local_nvme_gb=overrides.get("local_nvme_gb", self.local_nvme_gb),
            num_gpus=num_gpus_arg,
            min_gpus=min_gpus_arg,
            timeout=overrides.get("timeout", self.timeout),
            env=dict(overrides.get("env", self.env)),
            preconditions=dict(overrides.get("preconditions", self.preconditions)),
            volumes=dict(overrides.get("volumes", self.volumes)),
            outputs=overrides.get("outputs", self.outputs),
            secrets=overrides.get("secrets", self.secrets),
            backend_config=merged_bc,
            retries=overrides.get("retries", self.retries),
            retry_delay=overrides.get("retry_delay", self.retry_delay),
            retry_backoff=overrides.get("retry_backoff", self.retry_backoff),
            retry_on=overrides.get("retry_on", self.retry_on),
            retry_memory_multiplier=overrides.get(
                "retry_memory_multiplier", self.retry_memory_multiplier
            ),
            max_memory=overrides.get("max_memory", self.max_memory),
            retry_timeout_multiplier=overrides.get(
                "retry_timeout_multiplier", self.retry_timeout_multiplier
            ),
        )
        clone.module_file = self.module_file
        return clone

    def _escalate_for_retry(
        self,
        current_fn: "Function",
        exc: BaseException,
        *,
        retry_memory_multiplier: float,
        max_memory: Optional[float],
        retry_timeout_multiplier: float,
    ) -> "Function":
        """Return a thread-safe Function clone with resources escalated for ``exc`` (#257)."""
        if isinstance(exc, OutOfMemoryError):
            if current_fn.min_memory is None:
                if retry_memory_multiplier > 1.0:
                    print(
                        f"[runplz] {current_fn.name}: OutOfMemoryError retry cannot scale memory "
                        "because min_memory is unset; set min_memory=... on @app.function(...) "
                        "to enable automatic escalation.",
                        file=sys.stderr,
                        flush=True,
                    )
                return current_fn
            if retry_memory_multiplier <= 1.0:
                return current_fn
            next_mem = round(float(current_fn.min_memory) * float(retry_memory_multiplier), 4)
            if max_memory is not None:
                next_mem = min(next_mem, float(max_memory))
            if next_mem == current_fn.min_memory:
                return current_fn
            return current_fn.with_options(min_memory=next_mem)

        if isinstance(exc, JobTimeoutError):
            if retry_timeout_multiplier <= 1.0:
                return current_fn
            next_timeout = max(
                current_fn.timeout + 1,
                math.ceil(current_fn.timeout * float(retry_timeout_multiplier)),
            )
            extra_opts: dict[str, Any] = {"timeout": next_timeout}
            backend = self.app._backend
            if backend in BACKEND_CONFIG_TYPES:
                cfg = resolve_backend_config(self.app, backend, current_fn)
                cap = getattr(cfg, "max_runtime_seconds", None)
                if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
                    next_cap = max(cap + 1, math.ceil(cap * float(retry_timeout_multiplier)))
                    extra_opts["backend_config"] = {backend: {"max_runtime_seconds": next_cap}}
            return current_fn.with_options(**extra_opts)

        # PreemptedError and ordinary retriable failures retry without inflating resources.
        return current_fn

    def _execute_with_retries(
        self,
        pos: list[Any],
        kw: dict[str, Any],
        *,
        outputs_dir_override: Optional[str] = None,
        backend_kwargs_override: Optional[Mapping[str, Any]] = None,
        clean_dir_on_retry: Optional[Path] = None,
        on_attempt: Optional[Callable[[int], None]] = None,
        retries: int,
        retry_delay: float,
        retry_backoff: float,
        retry_types: tuple[type[BaseException], ...],
        retry_memory_multiplier: float,
        max_memory: Optional[float],
        retry_timeout_multiplier: float,
    ) -> tuple[Any, int]:
        """Run one dispatch with retry backoff and typed resource escalation (#257)."""
        attempt_fn: Function = self
        for attempt in range(1, retries + 2):
            if on_attempt is not None:
                on_attempt(attempt)
            if attempt > 1:
                if clean_dir_on_retry is not None and clean_dir_on_retry.exists():
                    shutil.rmtree(clean_dir_on_retry, ignore_errors=True)
                if retry_delay > 0:
                    jitter = 0.75 + 0.5 * random.random()
                    time.sleep(retry_delay * (retry_backoff ** (attempt - 2)) * jitter)
            try:
                val = self.app._dispatch(
                    attempt_fn,
                    list(pos),
                    dict(kw),
                    outputs_dir_override=outputs_dir_override,
                    backend_kwargs_override=backend_kwargs_override,
                    _attempt=attempt,
                )
                return val, attempt
            except Exception as exc:
                if isinstance(exc, retry_types) and attempt <= retries:
                    next_fn = self._escalate_for_retry(
                        attempt_fn,
                        exc,
                        retry_memory_multiplier=retry_memory_multiplier,
                        max_memory=max_memory,
                        retry_timeout_multiplier=retry_timeout_multiplier,
                    )
                    resource_note = ""
                    if next_fn.min_memory != attempt_fn.min_memory:
                        resource_note = (
                            f" (min_memory {attempt_fn.min_memory} -> {next_fn.min_memory} GB)"
                        )
                    elif next_fn.timeout != attempt_fn.timeout:
                        resource_note = f" (timeout {attempt_fn.timeout} -> {next_fn.timeout}s)"
                    print(
                        f"[runplz] retrying {self.name} (attempt {attempt + 1}/{retries + 1}) "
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

    def remote(self, *args, **kwargs):
        # Extract per-call retry overrides when they do not collide with explicit
        # parameters of the wrapped user function (#257).
        retry_overrides, user_kwargs = self._split_call_kwargs(kwargs, _RETRY_CONTROL_KWARGS)

        _ensure_json_safe(args, user_kwargs)
        eff_retries = retry_overrides.get("retries", self.retries)
        eff_delay = retry_overrides.get("retry_delay", self.retry_delay)
        eff_backoff = retry_overrides.get("retry_backoff", self.retry_backoff)
        eff_retry_on = retry_overrides.get("retry_on", self.retry_on)
        eff_mem_mult = retry_overrides.get("retry_memory_multiplier", self.retry_memory_multiplier)
        eff_max_mem = retry_overrides.get("max_memory", self.max_memory)
        eff_timeout_mult = retry_overrides.get(
            "retry_timeout_multiplier", self.retry_timeout_multiplier
        )
        retry_types = _validate_retry_policy(
            f"{self.name}.remote",
            retries=eff_retries,
            retry_delay=eff_delay,
            retry_backoff=eff_backoff,
            retry_on=eff_retry_on,
            retry_memory_multiplier=eff_mem_mult,
            max_memory=eff_max_mem,
            retry_timeout_multiplier=eff_timeout_mult,
        )
        if eff_retries == 0 or self.app._is_detached_dispatch(self.app._backend_kwargs, self):
            return self.app._dispatch(self, list(args), user_kwargs)
        val, _ = self._execute_with_retries(
            list(args),
            user_kwargs,
            retries=eff_retries,
            retry_delay=float(eff_delay),
            retry_backoff=float(eff_backoff),
            retry_types=retry_types,
            retry_memory_multiplier=float(eff_mem_mult),
            max_memory=float(eff_max_mem) if eff_max_mem is not None else None,
            retry_timeout_multiplier=float(eff_timeout_mult),
        )
        return val

    def spawn(self, *args, **kwargs) -> RemoteFuture:
        """Dispatch this function asynchronously on the bound backend (#265).

        Returns a :class:`RemoteFuture` immediately so multiple heterogeneous
        stages (e.g. GPU + CPU functions across different partitions or cloud
        instance types) can run concurrently and synchronize via
        ``future.get()`` or :func:`gather`.

        Each spawned run receives its own isolated outputs subdirectory under
        ``<outputs_dir>/spawn-<slug>-<id>`` (or a custom relative
        ``outputs_subdir=...``) and inherits full retry, memory/timeout
        escalation, and receipt metrics telemetry across every backend.
        """
        controls, user_kwargs = self._split_call_kwargs(kwargs, _SPAWN_CONTROL_KWARGS)
        _ensure_json_safe(args, user_kwargs)

        eff_retries = controls.get("retries", self.retries)
        eff_delay = controls.get("retry_delay", self.retry_delay)
        eff_backoff = controls.get("retry_backoff", self.retry_backoff)
        eff_retry_on = controls.get("retry_on", self.retry_on)
        eff_mem_mult = controls.get("retry_memory_multiplier", self.retry_memory_multiplier)
        eff_max_mem = controls.get("max_memory", self.max_memory)
        eff_timeout_mult = controls.get("retry_timeout_multiplier", self.retry_timeout_multiplier)
        retry_types = _validate_retry_policy(
            f"{self.name}.spawn",
            retries=eff_retries,
            retry_delay=eff_delay,
            retry_backoff=eff_backoff,
            retry_on=eff_retry_on,
            retry_memory_multiplier=eff_mem_mult,
            max_memory=eff_max_mem,
            retry_timeout_multiplier=eff_timeout_mult,
        )

        # Fail fast before launching a background thread: validate backend
        # binding, repo containment, and isolated outputs subdirectory.
        _, repo_root = self.app._validate_dispatch_target(self, call_label="spawn(...)")
        backend_kwargs_snapshot = dict(self.app._backend_kwargs)
        base_out = str(backend_kwargs_snapshot.get("outputs_dir", "out"))

        custom_subdir = controls.get("outputs_subdir")
        if custom_subdir is not None:
            if not isinstance(custom_subdir, str):
                raise ValueError(
                    f"{self.name}.spawn(outputs_subdir=...) must be a safe relative path string; "
                    f"got {custom_subdir!r}."
                )
            rel_subdir = _validate_shard_subdir(custom_subdir)
        else:
            slug = _SPAWN_SLUG_RE.sub("-", self.name).strip("-").lower()[:32] or "fn"
            rel_subdir = f"spawn-{slug}-{uuid.uuid4().hex[:8]}"

        spawn_out_rel = str(Path(base_out) / rel_subdir)
        spawn_out_abs = (repo_root / spawn_out_rel).resolve()
        pos_list = list(args)
        kw_copy = dict(user_kwargs)
        state = _SpawnState()

        def _run_spawn() -> Any:
            from runplz.metrics import read_receipt_metrics

            try:
                if eff_retries == 0 or self.app._is_detached_dispatch(
                    backend_kwargs_snapshot, self
                ):
                    state.attempts = 1
                    return self.app._dispatch(
                        self,
                        list(pos_list),
                        dict(kw_copy),
                        outputs_dir_override=spawn_out_rel,
                        backend_kwargs_override=backend_kwargs_snapshot,
                        _attempt=1,
                    )
                val, attempts = self._execute_with_retries(
                    list(pos_list),
                    dict(kw_copy),
                    outputs_dir_override=spawn_out_rel,
                    backend_kwargs_override=backend_kwargs_snapshot,
                    clean_dir_on_retry=spawn_out_abs,
                    on_attempt=lambda a: setattr(state, "attempts", a),
                    retries=eff_retries,
                    retry_delay=float(eff_delay),
                    retry_backoff=float(eff_backoff),
                    retry_types=retry_types,
                    retry_memory_multiplier=float(eff_mem_mult),
                    max_memory=float(eff_max_mem) if eff_max_mem is not None else None,
                    retry_timeout_multiplier=float(eff_timeout_mult),
                )
                state.attempts = attempts
                return val
            finally:
                state.metrics = read_receipt_metrics(spawn_out_abs)

        pool = self.app._get_spawn_executor()
        fut = pool.submit(_run_spawn)
        return RemoteFuture(
            function=self,
            args=tuple(args),
            kwargs=kw_copy,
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
        retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        retry_backoff: Optional[float] = None,
        retry_on: Optional[tuple[type[BaseException], ...]] = None,
        retry_memory_multiplier: Optional[float] = None,
        max_memory: Optional[float] = None,
        retry_timeout_multiplier: Optional[float] = None,
    ) -> list[ShardResult]:
        """Fan out calls concurrently across the bound backend, Modal-style.

        Zips ``*iterables`` into positional-argument tuples, isolates each
        shard's outputs into ``<outputs_dir>/<subdir>``, and preserves input
        ordering in the returned :class:`ShardResult` list.
        """
        if not iterables:
            raise ValueError(f"{self.name}.map() requires at least one iterable.")
        calls = [(tuple(pos), {}) for pos in zip(*iterables)]
        return self._fanout(
            calls,
            max_concurrency=max_concurrency,
            return_exceptions=return_exceptions,
            outputs_subdir_template=outputs_subdir_template,
            retries=self.retries if retries is None else retries,
            retry_delay=self.retry_delay if retry_delay is None else retry_delay,
            retry_backoff=self.retry_backoff if retry_backoff is None else retry_backoff,
            retry_on=self.retry_on if retry_on is None else retry_on,
            retry_memory_multiplier=(
                self.retry_memory_multiplier
                if retry_memory_multiplier is None
                else retry_memory_multiplier
            ),
            max_memory=self.max_memory if max_memory is None else max_memory,
            retry_timeout_multiplier=(
                self.retry_timeout_multiplier
                if retry_timeout_multiplier is None
                else retry_timeout_multiplier
            ),
            method_name="map",
        )

    def starmap(
        self,
        iterable: Iterable[Any],
        *,
        max_concurrency: Optional[int] = None,
        return_exceptions: bool = False,
        outputs_subdir_template: str = _DEFAULT_SHARD_SUBDIR_TEMPLATE,
        retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        retry_backoff: Optional[float] = None,
        retry_on: Optional[tuple[type[BaseException], ...]] = None,
        retry_memory_multiplier: Optional[float] = None,
        max_memory: Optional[float] = None,
        retry_timeout_multiplier: Optional[float] = None,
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
        return self._fanout(
            calls,
            max_concurrency=max_concurrency,
            return_exceptions=return_exceptions,
            outputs_subdir_template=outputs_subdir_template,
            retries=self.retries if retries is None else retries,
            retry_delay=self.retry_delay if retry_delay is None else retry_delay,
            retry_backoff=self.retry_backoff if retry_backoff is None else retry_backoff,
            retry_on=self.retry_on if retry_on is None else retry_on,
            retry_memory_multiplier=(
                self.retry_memory_multiplier
                if retry_memory_multiplier is None
                else retry_memory_multiplier
            ),
            max_memory=self.max_memory if max_memory is None else max_memory,
            retry_timeout_multiplier=(
                self.retry_timeout_multiplier
                if retry_timeout_multiplier is None
                else retry_timeout_multiplier
            ),
            method_name="starmap",
        )

    def _fanout(
        self,
        calls: list[tuple[tuple, dict]],
        *,
        max_concurrency: Optional[int],
        return_exceptions: bool,
        outputs_subdir_template: str,
        retries: int,
        retry_delay: float,
        retry_backoff: float,
        retry_on: Optional[tuple[type[BaseException], ...]],
        retry_memory_multiplier: float,
        max_memory: Optional[float],
        retry_timeout_multiplier: float,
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
        retry_types = _validate_retry_policy(
            f"{self.name}.{method_name}",
            retries=retries,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
            retry_memory_multiplier=retry_memory_multiplier,
            max_memory=max_memory,
            retry_timeout_multiplier=retry_timeout_multiplier,
        )

        # Fail fast before dispatching a single shard: validate binding, repo
        # containment, JSON-serializability of every shard's arguments, and
        # distinct safe output subdirectories.
        module, repo_root = self.app._validate_dispatch_target(
            self, call_label=f"{method_name}(...)"
        )
        base_out = str(self.app._backend_kwargs.get("outputs_dir", "out"))

        shard_specs: list[tuple[int, tuple, dict, str, Path]] = []
        seen_subdirs: set[str] = set()
        for index, (pos, kw) in enumerate(calls):
            _ensure_json_safe(pos, kw)
            try:
                subdir = outputs_subdir_template.format(index=index)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(
                    f"{self.name}.{method_name}: invalid outputs_subdir_template "
                    f"{outputs_subdir_template!r}: {exc}"
                ) from exc
            rel_subdir = _validate_shard_subdir(subdir)
            if rel_subdir in seen_subdirs:
                raise ValueError(
                    f"{self.name}.{method_name}: outputs_subdir_template "
                    f"{outputs_subdir_template!r} produced duplicate subdirectory "
                    f"{rel_subdir!r} for shard {index}; include '{{index}}' so shards stay "
                    "isolated."
                )
            seen_subdirs.add(rel_subdir)
            shard_out_rel = str(Path(base_out) / rel_subdir)
            shard_out_abs = (repo_root / shard_out_rel).resolve()
            shard_specs.append((index, pos, kw, shard_out_rel, shard_out_abs))

        if not shard_specs:
            return []

        # Allow the backend to run shared one-time fan-out preparation (e.g.
        # Slurm Apptainer .sif pre-pull, local/SSH Docker image build) before
        # worker threads start concurrently (#258).
        fanout_kwargs = dict(self.app._backend_kwargs)
        prepare_fn = getattr(module, "prepare_fanout", None)
        if callable(prepare_fn):
            prepared = prepare_fn(self.app, self, **fanout_kwargs)
            if isinstance(prepared, dict):
                fanout_kwargs.update(prepared)

        workers = (
            min(max_concurrency, len(shard_specs))
            if max_concurrency is not None
            else min(_DEFAULT_MAP_MAX_CONCURRENCY, len(shard_specs))
        )

        def _run_one(spec: tuple[int, tuple, dict, str, Path]) -> ShardResult:
            from runplz.metrics import read_receipt_metrics

            idx, pos, kw, shard_out_rel, shard_out_abs = spec
            attempt_fn: Function = self
            last_exc: Optional[BaseException] = None
            for attempt in range(1, retries + 2):
                if attempt > 1:
                    if shard_out_abs.exists():
                        shutil.rmtree(shard_out_abs, ignore_errors=True)
                    if retry_delay > 0:
                        jitter = 0.75 + 0.5 * random.random()
                        time.sleep(retry_delay * (retry_backoff ** (attempt - 2)) * jitter)
                try:
                    val = self.app._dispatch(
                        attempt_fn,
                        list(pos),
                        dict(kw),
                        outputs_dir_override=shard_out_rel,
                        backend_kwargs_override=fanout_kwargs,
                        _attempt=attempt,
                    )
                    return ShardResult(
                        index=idx,
                        args=pos,
                        kwargs=dict(kw),
                        outputs_dir=shard_out_abs,
                        value=val,
                        attempts=attempt,
                        metrics=read_receipt_metrics(shard_out_abs),
                    )
                except Exception as exc:
                    last_exc = exc
                    if isinstance(exc, retry_types) and attempt <= retries:
                        attempt_fn = self._escalate_for_retry(
                            attempt_fn,
                            exc,
                            retry_memory_multiplier=retry_memory_multiplier,
                            max_memory=max_memory,
                            retry_timeout_multiplier=retry_timeout_multiplier,
                        )
                        continue
                    return ShardResult(
                        index=idx,
                        args=pos,
                        kwargs=dict(kw),
                        outputs_dir=shard_out_abs,
                        error=exc,
                        attempts=attempt,
                        metrics=read_receipt_metrics(shard_out_abs),
                    )
            return ShardResult(
                index=idx,
                args=pos,
                kwargs=dict(kw),
                outputs_dir=shard_out_abs,
                error=last_exc,
                attempts=retries + 1,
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
    ):
        self.name = name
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
        self.functions: dict[str, Function] = {}
        self.entrypoint: Optional[Callable] = None

        # Runtime-populated by the CLI before local_entrypoint fires.
        self._backend: Optional[str] = None
        self._backend_kwargs: dict = {}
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
        gpu: Optional[str] = None,
        min_cpu: Optional[float] = None,
        min_memory: Optional[float] = None,
        min_gpu_memory: Optional[float] = None,
        min_disk: Optional[float] = None,
        local_nvme_gb: Optional[float] = None,
        num_gpus: int = 1,
        min_gpus: Optional[int] = None,
        timeout: int = 60 * 60,
        env: Optional[dict] = None,
        preconditions: Optional[dict] = None,
        volumes: Optional[dict] = None,
        outputs: Any = None,
        secrets: Optional[Iterable[str]] = None,
        backend_config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        retries: int = 0,
        retry_delay: float = 2.0,
        retry_backoff: float = 2.0,
        retry_on: Optional[tuple[type[BaseException], ...]] = None,
        retry_memory_multiplier: float = 2.0,
        max_memory: Optional[float] = None,
        retry_timeout_multiplier: float = 1.5,
    ):
        def decorator(fn: Callable) -> Function:
            f = Function(
                self,
                fn,
                image=image,
                gpu=gpu,
                min_cpu=min_cpu,
                min_memory=min_memory,
                min_gpu_memory=min_gpu_memory,
                min_disk=min_disk,
                local_nvme_gb=local_nvme_gb,
                num_gpus=num_gpus,
                min_gpus=min_gpus,
                timeout=timeout,
                env=env or {},
                preconditions=preconditions,
                volumes=volumes,
                outputs=outputs,
                secrets=secrets,
                backend_config=backend_config,
                retries=retries,
                retry_delay=retry_delay,
                retry_backoff=retry_backoff,
                retry_on=retry_on,
                retry_memory_multiplier=retry_memory_multiplier,
                max_memory=max_memory,
                retry_timeout_multiplier=retry_timeout_multiplier,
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

    def bind(
        self,
        backend: str,
        *,
        instance: Optional[str] = None,
        host: Optional[str] = None,
        outputs_dir: str = "out",
        build: bool = True,
        detach: Optional[bool] = None,
        repo_root: Optional[Path] = None,
    ) -> "App":
        """Attach a backend to this App from pure Python, no CLI needed.

        Args:
          backend: one of `runplz.backends.registry.names()` — local, brev,
            modal, ssh, gcp, aws, colab, cloudflare.
          instance: optional for `backend="brev"` (omit for ephemeral); rejected for others.
          host: required for `backend="ssh"`; rejected for others. The
            ssh endpoint (hostname, user@host, or an ssh config alias).
          outputs_dir: host dir to collect `/out` (or `.runplz/publication.json`
            when `outputs=` is declared) into. Applies to all backends.
          build: local-only. `False` skips `docker build` and reuses the last
            tagged image. Rejected for non-local backends.
          detach: override detach mode on backends that support it (modal,
            cloudflare). Return after submission; collect later with `runplz collect`.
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
        spec = registry.get(backend)
        if detach is not None:
            if not isinstance(detach, bool):
                raise ValueError("detach must be a bool or None.")
            if not spec.accepts_detach:
                supported = ", ".join(n for n, s in registry.BACKENDS.items() if s.accepts_detach)
                raise ValueError(
                    f"--detach / --no-detach only applies to backends that support detached "
                    f"runs ({supported}); got backend={backend!r}."
                )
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
        # Recomputed from scratch on every bind, in precedence order, so no
        # branch can leave a stale value behind from a previous call.
        if repo_root is not None:
            self._repo_root_value = _coerce_repo_root(repo_root, "repo_root")
        elif self._repo_root_assigned is not None:
            self._repo_root_value = self._repo_root_assigned
        else:
            any_fn = next(iter(self.functions.values()))
            self._repo_root_value = repo_root_for(Path(any_fn.module_file))
        self._backend = backend
        self._backend_kwargs = {"outputs_dir": outputs_dir}
        if spec.accepts_detach and detach is not None:
            self._backend_kwargs["detach"] = detach
        # Which selector each backend takes comes from the registry too, so
        # this stays right when a backend is added.
        if spec.accepts_instance:
            self._backend_kwargs["instance"] = instance
        if spec.accepts_host:
            self._backend_kwargs["host"] = host
        if spec.accepts_no_build and not build:
            self._backend_kwargs["build"] = False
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

    @property
    def _entrypoint(self):
        """Deprecated alias for :attr:`entrypoint` (renamed in 3.20.0).

        Kept because the failure without it is silent, not loud: a script
        doing `app._entrypoint = driver` would leave `entrypoint` unset, and
        the CLI would synthesize a default from the single @app.function and
        dispatch *that* instead — a different job, no error.
        """
        return self.entrypoint

    @_entrypoint.setter
    def _entrypoint(self, value) -> None:
        warnings.warn(
            "App._entrypoint was renamed to App.entrypoint in 3.20.0; "
            "assign that instead. This alias goes away in 4.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.entrypoint = value

    @property
    def _repo_root(self) -> Optional[Path]:
        """Deprecated alias for :attr:`repo_root` (renamed in 3.20.0).

        Assigning the old name used to write the field directly, which now
        also means skipping the validation the public setter added.
        """
        return self._repo_root_value

    @_repo_root.setter
    def _repo_root(self, value) -> None:
        warnings.warn(
            "App._repo_root was renamed to App.repo_root in 3.20.0; assign "
            "that instead. This alias goes away in 4.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.repo_root = value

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
        return module, repo_root

    def resolve_config(self, backend: str, function: Optional[Function] = None) -> Any:
        """Return the effective backend config for ``(self, backend, function)``."""
        return resolve_backend_config(self, backend, function)

    def _is_detached_dispatch(self, call_kwargs: dict, function: Optional[Function] = None) -> bool:
        detach = call_kwargs.get("detach")
        if detach is not None:
            return bool(detach)
        if self._backend in ("modal", "cloudflare", "slurm", "colab"):
            cfg = resolve_backend_config(self, self._backend, function)
            return bool(getattr(cfg, "detach", False))
        return False

    def _dispatch(
        self,
        function: Function,
        args: list,
        kwargs: dict,
        *,
        outputs_dir_override: Optional[str] = None,
        backend_kwargs_override: Optional[Mapping[str, Any]] = None,
        _attempt: int = 1,
    ):
        from runplz.metrics import (
            clear_run_metrics,
            merge_metrics,
            read_receipt_metrics,
            read_run_metrics,
            update_receipt_metrics,
        )
        from runplz.storage.runtime import clear_rpc_result, read_rpc_result

        module, repo_root = self._validate_dispatch_target(function)
        call_kwargs = (
            dict(backend_kwargs_override)
            if backend_kwargs_override is not None
            else dict(self._backend_kwargs)
        )
        if outputs_dir_override is not None:
            call_kwargs["outputs_dir"] = outputs_dir_override
        outputs_dir = call_kwargs.get("outputs_dir", "out")
        resolved_out = (repo_root / outputs_dir).resolve()
        detached = self._is_detached_dispatch(call_kwargs, function)
        active_cfg = (
            resolve_backend_config(self, self._backend, function)
            if self._backend in BACKEND_CONFIG_TYPES
            else None
        )
        dry_run = bool(getattr(active_cfg, "dry_run", False))
        if not detached:
            clear_rpc_result(outputs_dir)
            clear_run_metrics(outputs_dir)
            if resolved_out != Path(outputs_dir).resolve():
                clear_rpc_result(resolved_out)
                clear_run_metrics(resolved_out)

        started_mono = time.monotonic()
        run_exc: Optional[BaseException] = None
        try:
            ret = module.run(self, function, args, kwargs, **call_kwargs)
        except BaseException as exc:
            run_exc = exc
            raise
        finally:
            if not detached and not dry_run:
                elapsed_s = round(max(0.0, time.monotonic() - started_mono), 3)
                target_out = resolved_out if resolved_out.is_dir() else Path(outputs_dir).resolve()
                if target_out.is_dir():
                    worker_metrics = read_run_metrics(target_out)
                    backend_metrics = read_receipt_metrics(target_out)
                    fallback = {
                        "elapsed_seconds": elapsed_s,
                        "backend_state": "succeeded" if run_exc is None else "failed",
                    }
                    merged = merge_metrics(
                        fallback,
                        worker_metrics,
                        backend_metrics,
                        {"attempts": _attempt},
                    )
                    update_receipt_metrics(
                        target_out,
                        merged,
                        backend=self._backend,
                        function=function.name,
                    )

        if ret is not None:
            return ret
        found, decoded = read_rpc_result(outputs_dir)
        if found:
            return decoded
        if resolved_out != Path(outputs_dir).resolve():
            found, decoded = read_rpc_result(resolved_out)
            if found:
                return decoded
        return None


def _validate_retry_policy(
    label: str,
    *,
    retries: Any,
    retry_delay: Any,
    retry_backoff: Any,
    retry_on: Any,
    retry_memory_multiplier: Any,
    max_memory: Any,
    retry_timeout_multiplier: Any,
) -> tuple[type[BaseException], ...]:
    """Validate retry and resource-escalation parameters identically for .remote() and .map()."""
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f"{label}(retries=...) must be a non-negative int; got {retries!r}.")
    if (
        isinstance(retry_delay, bool)
        or not isinstance(retry_delay, (int, float))
        or retry_delay < 0
    ):
        raise ValueError(
            f"{label}(retry_delay=...) must be a non-negative number; got {retry_delay!r}."
        )
    if (
        isinstance(retry_backoff, bool)
        or not isinstance(retry_backoff, (int, float))
        or retry_backoff < 1.0
    ):
        raise ValueError(f"{label}(retry_backoff=...) must be >= 1.0; got {retry_backoff!r}.")
    if (
        isinstance(retry_memory_multiplier, bool)
        or not isinstance(retry_memory_multiplier, (int, float))
        or retry_memory_multiplier < 1.0
    ):
        raise ValueError(
            f"{label}(retry_memory_multiplier=...) must be >= 1.0; got {retry_memory_multiplier!r}."
        )
    if (
        isinstance(retry_timeout_multiplier, bool)
        or not isinstance(retry_timeout_multiplier, (int, float))
        or retry_timeout_multiplier < 1.0
    ):
        raise ValueError(
            f"{label}(retry_timeout_multiplier=...) must be >= 1.0; "
            f"got {retry_timeout_multiplier!r}."
        )
    if max_memory is not None and (
        isinstance(max_memory, bool) or not isinstance(max_memory, (int, float)) or max_memory <= 0
    ):
        raise ValueError(
            f"{label}(max_memory=...) must be a positive number (GB) or None; got {max_memory!r}."
        )
    if retry_on is None:
        from runplz.storage.errors import StorageTransientError

        return (RuntimeError, OSError, StorageTransientError)
    if (
        not isinstance(retry_on, tuple)
        or not retry_on
        or not all(isinstance(t, type) and issubclass(t, BaseException) for t in retry_on)
    ):
        raise ValueError(
            f"{label}(retry_on=...) must be a non-empty tuple of exception classes; "
            f"got {retry_on!r}."
        )
    return retry_on


def _validate_shard_subdir(subdir: str) -> str:
    cleaned = subdir.strip()
    if not cleaned:
        raise ValueError("Shard output subdirectory must be non-empty.")
    posix = PurePosixPath(cleaned.replace("\\", "/"))
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(
            f"Shard output subdirectory must be a safe relative path without '..'; got {subdir!r}."
        )
    return str(posix)


def _ensure_json_safe(args, kwargs):
    from runplz.storage.runtime import encode_rpc_value

    try:
        json.dumps(encode_rpc_value([list(args), dict(kwargs)]))
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Function.remote(...) args must be JSON-serializable (or runplz.storage "
            "descriptors like StorageRef / VolumeSpec / OutputDestination / PublicationReceipt). "
            f"Use primitives/lists/dicts, not closures or custom objects. ({exc})"
        ) from exc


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


def _validate_resources(
    *,
    fn_name: str,
    gpu: Optional[str],
    min_cpu: Optional[float],
    min_memory: Optional[float],
    min_gpu_memory: Optional[float],
    min_disk: Optional[float],
    local_nvme_gb: Optional[float] = None,
    num_gpus: int,
    timeout: int,
):
    if gpu is not None and (not isinstance(gpu, str) or not gpu.strip()):
        raise ValueError(f"@app.function({fn_name}): gpu must be a non-empty string or None.")
    positive = {
        "min_cpu": min_cpu,
        "min_memory": min_memory,
        "min_gpu_memory": min_gpu_memory,
        "min_disk": min_disk,
        "local_nvme_gb": local_nvme_gb,
    }
    for label, value in positive.items():
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0
        ):
            raise ValueError(
                f"@app.function({fn_name}): {label} must be > 0 when set; got {value!r}."
            )
    if not isinstance(num_gpus, int) or num_gpus < 1:
        raise ValueError(
            f"@app.function({fn_name}): min_gpus / num_gpus must be a positive int; "
            f"got {num_gpus!r}."
        )
    # Multi-GPU without an explicit model is fine *if* the user has at least
    # told the selector what kind of GPU to look for (via min_gpu_memory).
    # Otherwise the request is too vague — refuse to provision random GPUs.
    if num_gpus > 1 and gpu is None and min_gpu_memory is None:
        raise ValueError(
            f"@app.function({fn_name}): min_gpus={num_gpus} without gpu=... "
            "needs at least min_gpu_memory= so the selector can filter sensibly."
        )
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValueError(
            f"@app.function({fn_name}): timeout must be a positive int (seconds); got {timeout!r}."
        )


# Precondition keys we know how to probe. Adding a new key is a two-place
# change: list it here so user-supplied values are validated, then teach
# `check_preconditions` how to probe and compare it.
PRECONDITION_KEYS = ("shm_gb", "disk_free_gb", "gpu_count", "gpu_memory_gb")


def _coalesce_min_gpus(fn_name: str, *, min_gpus: Optional[int], num_gpus: int) -> int:
    """Reconcile the new ``min_gpus`` and the legacy ``num_gpus`` kwargs.

    `num_gpus` defaults to 1; treat that default as "unset" so a user passing
    only `min_gpus=4` doesn't trip a spurious conflict. If both are passed
    explicitly with different values, refuse silently picking one — the user
    is asking for two different things.
    """
    if min_gpus is None:
        return num_gpus
    if not isinstance(min_gpus, int) or min_gpus < 1:
        raise ValueError(
            f"@app.function({fn_name}): min_gpus must be a positive int; got {min_gpus!r}."
        )
    if num_gpus != 1 and num_gpus != min_gpus:
        raise ValueError(
            f"@app.function({fn_name}): conflicting min_gpus={min_gpus} and "
            f"num_gpus={num_gpus}. Pass only one (prefer min_gpus going forward)."
        )
    return min_gpus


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
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(
                f"@app.function({fn_name}): precondition {key}={value!r} must be a positive number."
            )
        cleaned[key] = float(value)
    return cleaned
