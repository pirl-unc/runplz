"""Typed job-failure exceptions and shared cross-backend failure classification (#257).

All failure classes inherit from :class:`RuntimeError` so existing callers
catching ``RuntimeError`` remain 100% backwards compatible, while retry and
resource-escalation logic can distinguish:

- :class:`GpuOutOfMemoryError` — escalate GPU VRAM tier (``min_gpu_memory``) without
  inflating host RAM
- :class:`OutOfMemoryError` — escalate host ``min_memory`` (clamped to ``max_memory``)
- :class:`ContainerLaunchError` — retryable host/container runtime init failure
  (for example missing ``/run/nvidia-persistenced/socket``) before user code starts
- :class:`DiskFullError` — escalate ``min_disk`` / ``local_nvme_gb`` (clamped to ``max_disk``)
- :class:`JobTimeoutError` — escalate ``timeout`` (and ``max_runtime_seconds``)
- :class:`PreemptedError` — retry with identical resources (no inflation)
"""

from __future__ import annotations

__all__ = [
    "FinalizationError",
    "on_completion",
    "JobFailureError",
    "OutOfMemoryError",
    "GpuOutOfMemoryError",
    "ContainerLaunchError",
    "DiskFullError",
    "JobTimeoutError",
    "PreemptedError",
    "classify_failure",
]

import re
import sys
from contextlib import contextmanager
from typing import Optional

_OOM_STATES = frozenset({"OUT_OF_MEMORY", "OOM", "OOMKILLED", "OOM_KILL"})
_GPU_OOM_STATES = frozenset({"GPU_OUT_OF_MEMORY", "GPU_OOM", "CUDA_OOM"})
_DISK_FULL_STATES = frozenset({"DISK_FULL", "ENOSPC", "NO_SPACE"})
_TIMEOUT_STATES = frozenset({"TIMEOUT", "DEADLINE", "TIMED_OUT", "RUNTIME_CAP_REACHED"})
_PREEMPTED_STATES = frozenset(
    {"PREEMPTED", "NODE_FAIL", "SPOT_PREEMPTED", "SPOT_TERMINATED", "DISCONNECTED"}
)

_GPU_OOM_MARKERS = (
    "cuda out of memory",
    "torch.cuda.outofmemoryerror",
    "torch.outofmemoryerror",
    "hip out of memory",
    "mps backend out of memory",
    "xpu out of memory",
    "cuda error: out of memory",
    "cudaerroroutofmemory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "oom when allocating tensor",
)
_GPU_CAPACITY_RE = re.compile(
    r"gpu\s+\d+\s+has\s+a\s+total\s+capacity\s+of\s+(\d+(?:\.\d+)?)\s*gib",
    re.IGNORECASE,
)
_OOM_MARKERS = (
    "out_of_memory",
    "out of memory",
    "oom_kill",
    "oom-kill",
    "oomkilled",
    "memory limit exceeded",
    "cannot allocate memory",
)
_DISK_FULL_MARKERS = (
    "no space left on device",
    "enospc",
    "disk quota exceeded",
    "not enough space",
    "insufficient disk space",
)
_TIMEOUT_MARKERS = (
    "functiontimeouterror",
    "exceeded max_runtime_seconds",
    "exceeded timeout",
    "timed out",
)
_PREEMPTED_MARKERS = (
    "spotinstancetermination",
    "spot instance termination",
    "preempted",
    "inputcancellation",
    "node_fail",
)


class FinalizationError(RuntimeError):
    """The backend completed but the launcher could not finalize its output."""


@contextmanager
def on_completion(finalize):
    """Finalize once. Never replace a backend error or turn cleanup into a job retry."""
    primary = None
    try:
        yield
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            finalize(primary)
        except Exception as exc:
            if primary is None:
                raise FinalizationError(f"Job completed but finalization failed: {exc}") from exc
            print(f"[runplz] Job finalization also failed: {exc}", file=sys.stderr, flush=True)


class JobFailureError(RuntimeError):
    """Base class for classified compute-job failures across all backends."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: Optional[int] = None,
        backend: Optional[str] = None,
        backend_state: Optional[str] = None,
    ):
        super().__init__(message)
        self.exit_code = exit_code
        self.backend = backend
        self.backend_state = backend_state


class OutOfMemoryError(JobFailureError):
    """Raised when a remote/container job was terminated for exceeding memory."""


class GpuOutOfMemoryError(OutOfMemoryError):
    """Raised when a remote/container job exhausted GPU/accelerator VRAM."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: Optional[int] = None,
        backend: Optional[str] = None,
        backend_state: Optional[str] = None,
        gpu_capacity_gb: Optional[float] = None,
    ):
        super().__init__(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state,
        )
        self.gpu_capacity_gb = gpu_capacity_gb


class ContainerLaunchError(JobFailureError):
    """Raised when container runtime startup fails before user code executes."""


class DiskFullError(JobFailureError):
    """Raised when a remote/container job failed due to disk space exhaustion (ENOSPC)."""


class JobTimeoutError(JobFailureError):
    """Raised when a remote/container job exceeded its wall-clock time limit."""


class PreemptedError(JobFailureError):
    """Raised when a job was interrupted by spot/queue preemption or node loss."""


def classify_failure(
    message: str,
    *,
    exit_code: Optional[int] = None,
    backend: Optional[str] = None,
    backend_state: Optional[str] = None,
    oom_killed: Optional[bool] = None,
    stderr: str = "",
    infer_from_text: bool = True,
) -> RuntimeError:
    """Return the most specific typed exception for a backend job failure.

    Falls back to plain :class:`RuntimeError` for ordinary application failures
    so non-OOM/non-timeout errors never trigger unintended resource escalation.
    """
    state_norm = (backend_state or "").strip().upper()
    haystack = f"{message}\n{stderr}".lower() if infer_from_text else ""

    if state_norm in _GPU_OOM_STATES or (
        oom_killed is not True
        and exit_code != 137
        and any(marker in haystack for marker in _GPU_OOM_MARKERS)
    ):
        match = _GPU_CAPACITY_RE.search(haystack)
        capacity_gb = float(match.group(1)) if match else None
        return GpuOutOfMemoryError(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state or "GPU_OUT_OF_MEMORY",
            gpu_capacity_gb=capacity_gb,
        )

    if (
        oom_killed is True
        or state_norm in _OOM_STATES
        or exit_code == 137
        or any(marker in haystack for marker in _OOM_MARKERS)
    ):
        return OutOfMemoryError(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state or "OUT_OF_MEMORY",
        )

    if (
        state_norm in _TIMEOUT_STATES
        or exit_code == 124
        or any(marker in haystack for marker in _TIMEOUT_MARKERS)
    ):
        return JobTimeoutError(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state or "TIMEOUT",
        )

    if state_norm in _PREEMPTED_STATES or any(marker in haystack for marker in _PREEMPTED_MARKERS):
        return PreemptedError(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state or "PREEMPTED",
        )

    if state_norm in _DISK_FULL_STATES or any(marker in haystack for marker in _DISK_FULL_MARKERS):
        return DiskFullError(
            message,
            exit_code=exit_code,
            backend=backend,
            backend_state=backend_state or "DISK_FULL",
        )

    return RuntimeError(message)
