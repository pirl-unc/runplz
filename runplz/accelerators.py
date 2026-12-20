"""Portable requirements, provider device descriptions and offline matching."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

__all__ = ["Accelerator", "Device", "resolve", "slurm_device", "cuda_features"]


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][\w.+-]*", value, re.ASCII):
        raise ValueError("Expected a nonempty capability identifier")
    return value.lower()


def _tokens(values):
    if not isinstance(values, (tuple, list)):
        raise ValueError("Use a list or tuple of capability identifiers")
    return tuple(dict.fromkeys(_token(v) for v in values))


def _validate(obj, memory, cc):
    if type(obj.count) is not int or obj.count < 1:
        raise ValueError("Accelerator count must be a positive integer")
    if memory is not None and (
        type(memory) not in (float, int) or not math.isfinite(memory) or memory <= 0
    ):
        raise ValueError("Expected positive finite per-device memory in GB")
    if cc is not None and (
        not isinstance(cc, tuple)
        or len(cc) != 2
        or any(type(n) is not int or n < 0 for n in cc)
        or cc[0] < 1
    ):
        raise ValueError("CUDA compute capability must be a (major, minor) tuple")
    object.__setattr__(obj, "kind", _token(obj.kind))
    object.__setattr__(obj, "features", _tokens(obj.features))


@dataclass(frozen=True)
class Device:
    """One homogeneous offering. Count is per node, memory is per device."""

    name: str
    runtime: str
    memory_gb: float | None = None
    count: int = 1
    kind: str = "gpu"
    features: tuple[str, ...] = ()
    cuda_cc: tuple[int, int] | None = None
    model: str | None = None

    def __post_init__(self):
        _validate(self, self.memory_gb, self.cuda_cc)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Device name is required")
        if self.model is not None and (
            not isinstance(self.model, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 +()._\[\]-]{0,95}", self.model)
        ):
            raise ValueError("Invalid physical device model")
        object.__setattr__(self, "runtime", _token(self.runtime))
        if self.cuda_cc and self.runtime != "cuda":
            raise ValueError("Only a CUDA device can declare cuda_cc")


@dataclass(frozen=True)
class Accelerator:
    """Require a device kind, any listed runtime, and all listed features."""

    kind: str = "gpu"
    runtimes: tuple[str, ...] = ()
    min_memory_gb: float | None = None
    count: int = 1
    features: tuple[str, ...] = ()
    min_cuda_cc: tuple[int, int] | None = None

    def __post_init__(self):
        _validate(self, self.min_memory_gb, self.min_cuda_cc)
        object.__setattr__(self, "runtimes", _tokens(self.runtimes))
        if self.min_cuda_cc and (self.kind != "gpu" or self.runtimes not in ((), ("cuda",))):
            raise ValueError("min_cuda_cc requires a CUDA-only GPU request")

    def mismatches(self, device: Device) -> tuple[str, ...]:
        """Explain missing or insufficient capabilities without consulting a provider."""
        reasons = []
        if self.kind != device.kind:
            reasons.append("kind")
        if self.runtimes and device.runtime not in self.runtimes:
            reasons.append("runtime")
        if self.count > device.count:
            reasons.append("count")
        if self.min_memory_gb and (
            device.memory_gb is None or device.memory_gb < self.min_memory_gb
        ):
            reasons.append("per-device memory")
        if self.min_cuda_cc and (device.cuda_cc is None or device.cuda_cc < self.min_cuda_cc):
            reasons.append("CUDA compute capability")
        reasons.extend(f"feature {f}" for f in self.features if f not in device.features)
        return tuple(reasons)

    def matches(self, device: Device) -> bool:
        return not self.mismatches(device)


# Only include known hardware. These are arithmetic capabilities, independent
# of the user image, library versions, availability or expected performance.
_CUDA_CC = {
    "V100": (7, 0),
    "T4": (7, 5),
    "A100-40GB": (8, 0),
    "A100-80GB": (8, 0),
    "A10G": (8, 6),
    "A10": (8, 6),
    "H200": (9, 0),
    "B200": (10, 0),
    "L4": (8, 9),
    "L40S": (8, 9),
    "H100": (9, 0),
    "G4": (12, 0),
}


def cuda_features(cc: tuple[int, int]) -> tuple[str, ...]:
    """Arithmetic capabilities shared by the catalog and measured devices."""
    features = []
    if cc >= (7, 0):
        features.append("fp16")
    if cc >= (8, 0):
        features.extend(["bf16", "tf32"])
    if cc >= (8, 9):
        features.append("fp8")
    return tuple(features)


def slurm_device(request: Accelerator, cfg) -> Device:
    """Select one typed resource from an administrator-provided site catalog."""
    if cfg.gres or any(
        re.search(r"--(?:gres|gpus)|(?:^|\s)-G", arg) for arg in cfg.extra_sbatch_args
    ):
        raise ValueError("Do not combine accelerator with explicit Slurm GRES or GPU flags")
    for device in cfg.devices:
        if not request.matches(device):
            continue
        if cfg.runtime == "host" or (
            device.kind == "gpu"
            and (
                device.runtime == "cuda"
                or (cfg.runtime == "apptainer" and device.runtime == "rocm")
            )
        ):
            return device
    raise ValueError(f"No matching Slurm device for {request} and runtime={cfg.runtime}")


def _cloud_model(fn, backend, cfg, label):
    from runplz.backends import aws, gcp, provisioning
    from runplz.planning import hardware
    from runplz.storage.runtime import function_local_nvme_gb

    count = fn.min_gpus
    if backend == "modal":
        if count > (4 if label == "A10" else 8):
            raise ValueError("unsupported device count")
        return
    if backend == "gcp":
        entry = provisioning.GCP_GPUS[label]
        if cfg.accelerator and (not entry.attached or cfg.accelerator != entry.accelerator):
            raise ValueError("incompatible accelerator pin")
        machine, accelerator = gcp.resolve_shape(cfg, fn)
        if entry.attached and count not in provisioning.n1_attachment_counts(machine, label):
            raise ValueError("unsupported attachment count")
        gcp.placement_policy(cfg, machine, accelerator, function_local_nvme_gb(fn))
    else:
        machine, accelerator = aws.resolve_instance_type(cfg, fn), None
    shape = hardware(backend, machine, accelerator)
    if (
        shape["gpu"] != label
        or shape["gpu_count"] != count
        or (shape["vcpus"] or 0) < (fn.min_cpu or 0)
        or (shape["memory_gb"] or 0) < (fn.min_memory or 0)
    ):
        raise ValueError("machine does not satisfy device, count or host requirements")


def _worker_env(function, request, runtime):
    return {
        **function.env,
        "RUNPLZ_ACCELERATOR_KIND": request.kind,
        "RUNPLZ_ACCELERATOR_RUNTIME": runtime,
        "RUNPLZ_ACCELERATOR_COUNT": str(request.count),
    }


def resolve(function, backend):
    """Compile a request into a backend-specific function copy and plan evidence."""
    from runplz.backends import provisioning as p

    request = getattr(function, "accelerator", None)
    if request is None:
        return function, {}
    cfg = function.app.resolve_config(backend, function)
    report = {"accelerator_request": asdict(request)}
    if backend == "slurm":
        device = slurm_device(request, cfg)
        concrete = function.with_options(env=_worker_env(function, request, device.runtime))
        return concrete, {**report, "accelerator_source": "site", "devices": [asdict(device)]}
    if backend not in ("gcp", "aws", "modal") or not cfg:
        raise ValueError(f"{backend} needs a supported accelerator catalog and configuration")
    models = {
        "gcp": tuple(p.GCP_GPUS),
        "aws": tuple(p.AWS_GPUS),
        "modal": ("T4", "L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200"),
    }[backend]
    excluded = {}
    matched = []
    # Prefer smaller qualifying devices, preserving provider order for ties.
    for label in sorted(models, key=lambda model: p.gpu_vram_gb(model) or 0):
        cc = _CUDA_CC.get(label)
        if not cc:
            excluded[label] = "unknown capabilities"
            continue
        device = Device(
            label,
            "cuda",
            p.gpu_vram_gb(label),
            request.count,
            features=cuda_features(cc),
            cuda_cc=cc,
        )
        reasons = request.mismatches(device)
        if reasons:
            excluded[label] = ", ".join(reasons)
            continue
        candidate = function.with_options(
            accelerator=None,
            gpu=label,
            min_gpus=request.count,
            min_gpu_memory=request.min_memory_gb,
        )
        try:
            _cloud_model(candidate, backend, cfg, label)
        except (ValueError, p.CloudCliError) as error:
            excluded[label] = str(error)
            continue
        matched.append(device)
    if not matched:
        raise ValueError(f"No matching {backend} accelerator for {request}. Exclusions: {excluded}")
    concrete = function.with_options(
        accelerator=None,
        gpu=[d.name for d in matched],
        env=_worker_env(function, request, "cuda"),
        min_gpus=request.count,
        min_gpu_memory=request.min_memory_gb,
    )
    return concrete, {
        **report,
        "accelerator_source": "catalog",
        "devices": [asdict(d) for d in matched],
        "excluded_accelerators": excluded,
    }
