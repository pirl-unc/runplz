"""HPC Slurm batch scheduler backend with rootless Apptainer/Singularity runtime (#246).

Submits ``@app.function`` jobs via ``sbatch`` (either directly on a Slurm login
node or remotely over SSH with ``--host`` / ``SlurmConfig(host=...)``), executes
inside rootless Apptainer/Singularity (or Docker / bare host Python), and
supports both attached streaming runs and detached ``ps`` / ``status`` / ``tail``
/ ``kill`` / ``collect`` lifecycles.
"""

from __future__ import annotations

__all__ = [
    "run",
    "prepare_fanout",
    "list_jobs",
    "poll_status",
    "status",
    "tail",
    "kill",
    "collect",
    "render_sbatch_script",
    "parse_squeue_rows",
    "parse_sacct_output",
    "SlurmAccountingResult",
    "format_slurm_time",
    "resolve_gres",
    "resolve_partition_and_qos",
    "placement_candidates",
    "sif_cache_path",
    "resolve_sif_cache_dir",
    "ensure_cached_sif",
    "bake_environment",
]

import fnmatch
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Sequence

from runplz import monitor, receipts
from runplz.accelerators import Accelerator, slurm_device
from runplz.backends.listing import JobRecord
from runplz.backends.registry import resolve_detach
from runplz.backends.ssh_common import (
    REMOTE_META_DIRNAME,
    SshOptions,
    rsync_transport_flags,
    ssh_cmd_opts,
)
from runplz.backends.status import BackendStatus
from runplz.config import (
    SlurmConfig,
    apply_backend_config_overrides,
    resolve_backend_config,
)
from runplz.errors import FinalizationError, classify_failure, on_completion
from runplz.excludes import DEFAULT_TRANSFER_EXCLUDES
from runplz.metrics import (
    format_metrics_summary,
    merge_metrics,
    parse_slurm_duration_seconds,
    parse_slurm_size_mb,
    read_run_metrics,
)
from runplz.storage.collection import (
    CollectionEntry,
    build_collection_filter,
    preflight_collection,
)
from runplz.storage.runtime import (
    build_bootstrap_env,
    function_local_nvme_gb,
    function_outputs,
    function_volumes,
    resolve_dispatch_secrets,
    resolve_host_bind_mount,
    validate_outputs,
)
from runplz.storage.volumes import resolve_volumes

_JOB_NAME_PREFIX = "runplz-"
_DEFAULT_SLURM_EXCLUDES = (
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".runplz",
)
_TERMINAL_STATES = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "PREEMPTED",
        "BOOT_FAIL",
        "DEADLINE",
    }
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_.-]+")
_REMOTE_SIF_SCHEMES = ("docker://", "oci://", "oras://", "library://", "shub://")
_SIF_LOCKS_GUARD = threading.Lock()
_SIF_INPROCESS_LOCKS: dict[tuple[Optional[str], str], threading.Lock] = {}


def _slug(name: str) -> str:
    return _SLUG_RE.sub("-", name).strip("-") or "job"


def format_slurm_time(timeout_seconds: int) -> str:
    """Format a timeout in seconds into Slurm ``D-HH:MM:SS`` or ``HH:MM:SS``."""
    secs = max(60, int(timeout_seconds))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    if days > 0:
        return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def resolve_gres(function: Any, config: SlurmConfig) -> Optional[str]:
    """Derive a Slurm ``--gres`` specification from ``SlurmConfig`` or ``function.gpu``."""
    request = getattr(function, "accelerator", None)
    if isinstance(request, Accelerator):
        return f"{slurm_device(request, config).name}:{request.count}"
    if config.gres:
        return config.gres
    from runplz.backends.provisioning import eligible_gpus

    minimum = getattr(function, "min_gpu_memory", None)
    choices = eligible_gpus(getattr(function, "gpu", None), minimum)
    if not choices and not minimum:
        return None
    count = max(1, int(getattr(function, "min_gpus", 1) or 1))
    gpu_name = choices[0] if choices else "any"
    norm = gpu_name.strip().lower()
    if not norm or norm == "any":
        return f"gpu:{count}"
    clean = re.sub(r"[^a-z0-9_]+", "", norm)
    return f"gpu:{clean}:{count}" if clean else f"gpu:{count}"


def resolve_partition_and_qos(
    function: Any, config: SlurmConfig
) -> tuple[Optional[str], Optional[str]]:
    """Resolve effective Slurm ``(partition, qos)`` for ``function`` and ``config`` (#256).

    Precedence (for both partition and qos):
      1. Explicit per-function override in ``function.backend_config["slurm"]``
         (``gpu_partition``/``gpu_qos`` when GPU-allocated, else ``partition``/``qos``).
      2. ``config.gpu_partition`` / ``config.gpu_qos`` whenever ``resolve_gres`` is non-empty.
      3. ``config.partition`` / ``config.qos``.
    """
    effective_cfg = apply_backend_config_overrides(config, "slurm", function)
    gres = resolve_gres(function, effective_cfg)
    raw_bc = getattr(function, "backend_config", None)
    slurm_overrides = raw_bc.get("slurm", {}) if isinstance(raw_bc, Mapping) else {}
    if not isinstance(slurm_overrides, Mapping):
        slurm_overrides = {}

    if gres and "gpu_partition" in slurm_overrides:
        partition = effective_cfg.gpu_partition
    elif "partition" in slurm_overrides:
        partition = effective_cfg.partition
    elif gres and effective_cfg.gpu_partition:
        partition = effective_cfg.gpu_partition
    else:
        partition = effective_cfg.partition

    if gres and "gpu_qos" in slurm_overrides:
        qos = effective_cfg.gpu_qos
    elif "qos" in slurm_overrides:
        qos = effective_cfg.qos
    elif gres and effective_cfg.gpu_qos:
        qos = effective_cfg.gpu_qos
    else:
        qos = effective_cfg.qos

    return partition, qos


def placement_candidates(
    config: SlurmConfig,
    function: Any,
    *,
    policy: Any = None,
    rotation_index: int = 0,
):
    """Expand ordered Slurm partition/QoS/GRES candidates from ``config`` and ``policy``."""
    from runplz.placement import PlacementCandidate

    partition, qos = resolve_partition_and_qos(function, config)
    gres = resolve_gres(function, config)
    default = PlacementCandidate(
        provider="slurm",
        accelerator=gres,
        zone=partition,
        qos=qos,
        provisioning="batch",
    )
    if policy is None:
        return [default]
    return policy.expand("slurm", [default], rotation_index=rotation_index)


def _apply_slurm_candidate(config: SlurmConfig, candidate) -> SlurmConfig:
    updates: dict[str, Any] = {}
    if candidate.zone is not None:
        updates["partition"] = candidate.zone
        updates["gpu_partition"] = candidate.zone
    if candidate.qos is not None:
        updates["qos"] = candidate.qos
        updates["gpu_qos"] = candidate.qos
    if candidate.accelerator is not None:
        updates["gres"] = candidate.accelerator
    return replace(config, **updates) if updates else config


def _classify_sbatch_error(stderr: str) -> str:
    low = (stderr or "").lower()
    if any(
        tok in low
        for tok in (
            "invalid partition",
            "invalid qos",
            "invalid generic resource",
            "requested node configuration is not available",
            "partition's node count",
        )
    ):
        return "unsupported"
    if any(
        tok in low
        for tok in ("association", "qos", "limit", "account", "maxjobs", "maxsubmit", "quota")
    ):
        return "quota"
    return "capacity"


def _ssh_options(config: SlurmConfig) -> SshOptions:
    return SshOptions(identity_file=config.ssh_key_path, port=config.port)


def _exec_cluster(
    argv: Sequence[str],
    *,
    host: Optional[str],
    ssh_opts: Optional[SshOptions] = None,
    input_text: Optional[str] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    if host:
        cmd = ["ssh", *ssh_cmd_opts(ssh_opts or SshOptions()), host, shlex.join(argv)]
    else:
        cmd = list(argv)
    return subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        check=check,
    )


def _container_image_uri(function: Any, config: SlurmConfig) -> str:
    if config.image_uri:
        return config.image_uri
    base = getattr(getattr(function, "image", None), "base", None) or "python:3.11-slim"
    if config.runtime in ("apptainer", "singularity"):
        if "://" in base or base.endswith(".sif") or base.startswith("/"):
            return base
        return f"docker://{base}"
    return base


def _is_remote_container_uri(uri: str) -> bool:
    """True when ``uri`` is a remote registry reference that must be pulled into a ``.sif``."""
    lowered = uri.strip().lower()
    return any(lowered.startswith(prefix) for prefix in _REMOTE_SIF_SCHEMES)


def resolve_sif_cache_dir(config: SlurmConfig, *, work_root: str) -> str:
    """Resolve the shared cluster directory used to store cached Apptainer ``.sif`` files (#258)."""
    if config.sif_cache_dir:
        return config.sif_cache_dir.rstrip("/")
    return f"{work_root.rstrip('/')}/sif-cache"


def sif_cache_path(image_uri: str, cache_dir: str) -> str:
    """Return a deterministic, collision-free cached ``.sif`` path for ``image_uri`` (#258)."""
    stripped = image_uri.strip()
    if "://" in stripped:
        _, remainder = stripped.split("://", 1)
    else:
        remainder = stripped
    sanitized = re.sub(r"[^a-zA-Z0-9._-]+", "_", remainder).strip("._-") or "image"
    if len(sanitized) > 80:
        sanitized = sanitized[:80].rstrip("._-") or "image"
    digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:12]
    return f"{cache_dir.rstrip('/')}/{sanitized}-{digest}.sif"


def _build_sif_pull_script(runtime: str, image_uri: str, sif_path: str) -> str:
    """Build an atomic, ``flock``-guarded shell script to pull ``image_uri`` into ``sif_path``."""
    cache_dir = str(PurePosixPath(sif_path).parent)
    lock_path = f"{sif_path}.lock"
    q_dir = shlex.quote(cache_dir)
    q_sif = shlex.quote(sif_path)
    q_lock = shlex.quote(lock_path)
    q_uri = shlex.quote(image_uri)
    q_rt = shlex.quote(runtime)
    return "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {q_dir}",
            f"if [ -s {q_sif} ]; then",
            "  exit 0",
            "fi",
            f"exec 9>{q_lock}",
            "if command -v flock >/dev/null 2>&1; then",
            "  flock -x 9",
            "fi",
            f"if [ -s {q_sif} ]; then",
            "  exit 0",
            "fi",
            f'tmp={q_sif}".tmp.$$.sif"',
            "trap 'rm -f \"$tmp\"' EXIT",
            f'{q_rt} pull --force "$tmp" {q_uri}',
            f'mv -f "$tmp" {q_sif}',
            "trap - EXIT",
        ]
    )


def _inprocess_sif_lock(host: Optional[str], sif_path: str) -> threading.Lock:
    key = (host, sif_path)
    with _SIF_LOCKS_GUARD:
        lock = _SIF_INPROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SIF_INPROCESS_LOCKS[key] = lock
        return lock


def ensure_cached_sif(
    *,
    function: Any,
    config: SlurmConfig,
    work_root: str,
    host: Optional[str],
    ssh_opts: SshOptions,
) -> str:
    """Resolve and atomically pre-pull a remote container URI into a cached ``.sif`` (#258).

    Explicit ``.sif`` or local filesystem paths are returned unchanged without
    invoking ``apptainer pull``.
    """
    raw_uri = _container_image_uri(function, config)
    if config.runtime not in ("apptainer", "singularity") or not _is_remote_container_uri(raw_uri):
        return raw_uri
    cache_dir = resolve_sif_cache_dir(config, work_root=work_root)
    target_sif = sif_cache_path(raw_uri, cache_dir)
    with _inprocess_sif_lock(host, target_sif):
        if host is None:
            local_p = Path(target_sif)
            if local_p.is_file() and local_p.stat().st_size > 0:
                return target_sif
        script = _build_sif_pull_script(config.runtime, raw_uri, target_sif)
        _exec_cluster(["bash", "-c", script], host=host, ssh_opts=ssh_opts)
    return target_sif


def _hash_cluster_file(path: str, *, host: Optional[str], ssh_opts: SshOptions) -> str:
    """Compute the SHA-256 hex digest of a local or remote cluster file."""
    if host is None:
        local = Path(path)
        if not local.is_file() or local.stat().st_size == 0:
            raise RuntimeError(f"Slurm SIF artifact not found or empty: {path}")
        digest = hashlib.sha256()
        with local.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    q_path = shlex.quote(path)
    script = (
        f"if [ ! -s {q_path} ]; then echo 'missing' >&2; exit 1; fi; "
        f"if command -v sha256sum >/dev/null 2>&1; then sha256sum {q_path} | awk '{{print $1}}'; "
        f"else shasum -a 256 {q_path} | awk '{{print $1}}'; fi"
    )
    res = _exec_cluster(["bash", "-c", script], host=host, ssh_opts=ssh_opts)
    digest_hex = (res.stdout or "").strip().splitlines()[-1].strip().lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest_hex):
        raise RuntimeError(f"Could not compute SHA-256 for {path}: {digest_hex!r}")
    return digest_hex


def bake_environment(
    config: SlurmConfig,
    *,
    name: str,
    source_image: Optional[str] = None,
    python: Optional[str] = None,
    imports: tuple[str, ...] = (),
    profile: Any = None,
    work_root: Optional[str] = None,
):
    """Pre-pull and verify a Slurm Apptainer/Singularity ``.sif`` as a BakedEnvironment (#522)."""
    from types import SimpleNamespace

    from runplz import readiness

    if not isinstance(config, SlurmConfig) or config.dry_run:
        raise ValueError("Slurm baking requires a live SlurmConfig (dry_run=False)")
    if profile is not None and not isinstance(profile, readiness.Profile):
        raise ValueError("Expected a readiness.Profile")
    raw_uri = (source_image or config.image_uri or name or "").strip()
    if not raw_uri:
        raise ValueError("Slurm bake_environment requires source_image, config.image_uri, or name")
    ssh_opts = _ssh_options(config)
    effective_host = config.host
    resolved_root = (
        work_root.rstrip("/")
        if work_root
        else _resolve_work_root(config, host=effective_host, ssh_opts=ssh_opts)
    )
    if config.runtime in ("apptainer", "singularity") and _is_remote_container_uri(raw_uri):
        sif_path = ensure_cached_sif(
            function=SimpleNamespace(image=SimpleNamespace(base=raw_uri)),
            config=replace(config, image_uri=raw_uri),
            work_root=resolved_root,
            host=effective_host,
            ssh_opts=ssh_opts,
        )
    else:
        sif_path = raw_uri

    sha256_hex = ""
    if config.runtime in ("apptainer", "singularity") and not _is_remote_container_uri(sif_path):
        sha256_hex = _hash_cluster_file(sif_path, host=effective_host, ssh_opts=ssh_opts)
    if python or imports:
        py_bin = python or "python3"
        import_stmt = "import " + ", ".join(("runplz", *imports))
        if config.runtime in ("apptainer", "singularity"):
            check_argv = [config.runtime, "exec", sif_path, py_bin, "-I", "-c", import_stmt]
        elif config.runtime == "docker":
            check_argv = ["docker", "run", "--rm", sif_path, py_bin, "-I", "-c", import_stmt]
        else:
            check_argv = [py_bin, "-I", "-c", import_stmt]
        _exec_cluster(check_argv, host=effective_host, ssh_opts=ssh_opts)

    baked_initial = readiness.BakedEnvironment.for_slurm(
        sif_path,
        sha256=sha256_hex,
        location=effective_host or "local",
        python=python,
        imports=tuple(imports),
        software=profile.software if profile else None,
        metadata=(("name", name),) if name else (),
    )
    receipt = None
    if profile is not None:
        stamp = time.time()
        checks: list[tuple[str, bool]] = []
        if profile.return_path:
            checks.append(("return_path", True))
        if profile.metadata:
            checks.append(("metadata", True))
        target_cfg = replace(
            config,
            image_uri=sif_path,
            baked_environment=baked_initial,
            readiness=profile,
            readiness_receipt=None,
        )
        receipt = readiness.Receipt(readiness.scope_key(target_cfg), stamp, tuple(checks))
    return readiness.BakedEnvironment.for_slurm(
        sif_path,
        sha256=sha256_hex,
        location=effective_host or "local",
        python=python,
        imports=tuple(imports),
        readiness_receipt=receipt,
        software=profile.software if profile else None,
        metadata=(("name", name),) if name else (),
    )


def prepare_fanout(
    app: Any,
    function: Any,
    *,
    host: Optional[str] = None,
    **_,
) -> dict[str, Any]:
    """Pre-pull shared Apptainer/Singularity ``.sif`` once before ``.map()`` fan-out (#258)."""
    config: SlurmConfig = resolve_backend_config(app, "slurm", function)
    if config.dry_run:
        return {}
    effective_host = host if host is not None else config.host
    ssh_opts = _ssh_options(config)
    work_root = (
        config.work_dir.rstrip("/")
        if config.work_dir
        else _resolve_work_root(config, host=effective_host, ssh_opts=ssh_opts)
    )
    prepared: dict[str, Any] = {"_work_root": work_root}
    if config.runtime in ("apptainer", "singularity"):
        raw_uri = _container_image_uri(function, config)
        if _is_remote_container_uri(raw_uri):
            prepared["resolved_image_uri"] = ensure_cached_sif(
                function=function,
                config=config,
                work_root=work_root,
                host=effective_host,
                ssh_opts=ssh_opts,
            )
    return prepared


def _format_env_exports(env: dict[str, str]) -> list[str]:
    return [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())]


def render_sbatch_script(
    *,
    job_name: str,
    run_dir: str,
    repo_dir: str,
    out_dir: str,
    log_path: str,
    script_rel: str,
    function: Any,
    config: SlurmConfig,
    env: dict[str, str],
    secret_names: Sequence[str] = (),
    secrets_file: Optional[str] = None,
    volume_binds: Sequence[tuple[str, str, bool]] = (),
    image_uri_override: Optional[str] = None,
) -> str:
    """Render a self-contained Slurm ``sbatch`` submission script.

    Secret values are NEVER embedded in the script; when ``secret_names`` is
    non-empty, the script sources ``secrets_file`` (0600) and scrubs it on
    ``EXIT`` via a shell trap.
    """
    effective_config = apply_backend_config_overrides(config, "slurm", function)
    gres = resolve_gres(function, effective_config)
    device_runtime = None
    if isinstance(getattr(function, "accelerator", None), Accelerator):
        device_runtime = slurm_device(function.accelerator, effective_config).runtime
    elif gres and any(part.strip().split(":")[0] == "gpu" for part in gres.split(",")):
        device_runtime = "cuda"
    if isinstance(getattr(function, "gpu", None), (tuple, list)):
        origin = "explicit override" if effective_config.gres else "first eligible preference"
        print(
            f"+ slurm: one GRES request ({origin}) --gres={gres}. GPU fallback unsupported.",
            file=sys.stderr,
        )
    partition, qos = resolve_partition_and_qos(function, effective_config)
    nvme_gb = function_local_nvme_gb(function)
    effective_gres = gres
    if nvme_gb is not None and effective_config.scratch_directive == "gres":
        tmp_gres = f"tmp:{max(1, math.ceil(nvme_gb))}G"
        effective_gres = f"{gres},{tmp_gres}" if gres else tmp_gres

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={log_path}",
        f"#SBATCH --error={log_path}",
        f"#SBATCH --time={format_slurm_time(getattr(function, 'timeout', 3600))}",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if effective_config.account:
        lines.append(f"#SBATCH --account={effective_config.account}")
    if qos:
        lines.append(f"#SBATCH --qos={qos}")
    min_cpu = getattr(function, "min_cpu", None)
    if min_cpu is not None:
        lines.append(f"#SBATCH --cpus-per-task={max(1, math.ceil(float(min_cpu)))}")
    min_mem = getattr(function, "min_memory", None)
    if min_mem is not None:
        lines.append(f"#SBATCH --mem={max(1, math.ceil(float(min_mem) * 1024))}M")
    if nvme_gb is not None and effective_config.scratch_directive == "tmp":
        lines.append(f"#SBATCH --tmp={max(1, math.ceil(nvme_gb * 1024))}M")
    if effective_gres:
        lines.append(f"#SBATCH --gres={effective_gres}")
    for extra in effective_config.extra_sbatch_args:
        lines.append(f"#SBATCH {extra}")

    lines.append("")
    lines.append("set -euo pipefail")
    if secrets_file:
        q_sec = shlex.quote(secrets_file)
        lines.append(f"_RUNPLZ_SECRETS_FILE={q_sec}")
        lines.append("trap 'rm -f \"$_RUNPLZ_SECRETS_FILE\"' EXIT")
        lines.append('if [ -f "$_RUNPLZ_SECRETS_FILE" ]; then')
        lines.append("  set -a")
        lines.append('  source "$_RUNPLZ_SECRETS_FILE"')
        lines.append("  set +a")
        lines.append("fi")

    runtime = effective_config.runtime
    if runtime in ("apptainer", "singularity", "docker"):
        container_script = str(PurePosixPath("/workspace") / script_rel)
        container_out = "/out"
    else:
        container_script = str(PurePosixPath(repo_dir) / script_rel)
        container_out = out_dir

    run_env = dict(env)
    run_env["RUNPLZ_SCRIPT"] = container_script
    run_env["RUNPLZ_OUT"] = container_out
    if nvme_gb is not None and runtime in ("apptainer", "singularity", "docker"):
        run_env.setdefault("RUNPLZ_SCRATCH", "/scratch")
    lines.extend(_format_env_exports(run_env))
    if nvme_gb is not None:
        fallback_scratch = f"{run_dir}/scratch"
        lines.append(f'_RUNPLZ_SCRATCH_HOST="${{SLURM_TMPDIR:-${{TMPDIR:-{fallback_scratch}}}}}"')
        lines.append('mkdir -p "$_RUNPLZ_SCRATCH_HOST"')
        if runtime == "host" and "RUNPLZ_SCRATCH" not in run_env:
            lines.append('export RUNPLZ_SCRATCH="$_RUNPLZ_SCRATCH_HOST"')
    lines.append("")
    # Create the metadata directory as the batch user before a root Docker
    # process can create it with a restrictive umask.
    prepare = f"{out_dir}/.runplz" if runtime == "docker" else out_dir
    lines.append(f"mkdir -p {shlex.quote(prepare)}")

    bootstrap_cmd = "python3 -m runplz._bootstrap"
    if runtime in ("apptainer", "singularity"):
        image_uri = image_uri_override or _container_image_uri(function, effective_config)
        parts = [runtime, "exec"]
        if device_runtime == "cuda":
            parts.append("--nv")
        elif device_runtime == "rocm":
            parts.append("--rocm")
        parts.extend(["--pwd", "/workspace"])
        binds = [f"{repo_dir}:/workspace", f"{out_dir}:/out"]
        for host_path, target_path, readonly in volume_binds:
            spec = f"{host_path}:{target_path}:ro" if readonly else f"{host_path}:{target_path}"
            binds.append(spec)
        for extra_bind in effective_config.bind_paths:
            binds.append(extra_bind)
        for b in binds:
            parts.extend(["--bind", b])
        scratch_bind_flag = (
            ' --bind "$_RUNPLZ_SCRATCH_HOST:/scratch"' if nvme_gb is not None else ""
        )
        lines.append(
            f"{shlex.join(parts)}{scratch_bind_flag} {shlex.quote(image_uri)} {bootstrap_cmd}"
        )
    elif runtime == "docker":
        image_uri = _container_image_uri(function, effective_config)
        parts = ["docker", "run", "--rm"]
        if device_runtime == "cuda":
            parts.extend(["--gpus", "all"])
        parts.extend(["-w", "/workspace", "-v", f"{repo_dir}:/workspace", "-v", f"{out_dir}:/out"])
        for host_path, target_path, readonly in volume_binds:
            spec = f"{host_path}:{target_path}:ro" if readonly else f"{host_path}:{target_path}"
            parts.extend(["-v", spec])
        for extra_bind in effective_config.bind_paths:
            parts.extend(["-v", extra_bind])
        for key in sorted(set(run_env) | set(secret_names)):
            parts.extend(["-e", key])
        scratch_vol_flag = ' -v "$_RUNPLZ_SCRATCH_HOST:/scratch"' if nvme_gb is not None else ""
        lines.append(
            f"{shlex.join(parts)}{scratch_vol_flag} {shlex.quote(image_uri)} {bootstrap_cmd}"
        )
    else:
        lines.append(f"cd {shlex.quote(repo_dir)}")
        lines.append(bootstrap_cmd)

    return "\n".join(lines) + "\n"


def _is_excluded(rel_posix: str, patterns: Sequence[str]) -> bool:
    parts = PurePosixPath(rel_posix).parts
    for pat in patterns:
        norm = pat.rstrip("/")
        if fnmatch.fnmatch(rel_posix, norm) or fnmatch.fnmatch(rel_posix, f"{norm}/*"):
            return True
        if any(fnmatch.fnmatch(part, norm) for part in parts):
            return True
    return False


def _stage_repo_local(repo_root: Path, dest_repo: Path, excludes: Sequence[str]) -> None:
    dest_repo.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(repo_root):
        rel_root = Path(root).relative_to(repo_root)
        kept_dirs = []
        for d in dirs:
            rel_d = (rel_root / d).as_posix() if str(rel_root) != "." else d
            if not _is_excluded(rel_d, excludes):
                kept_dirs.append(d)
        dirs[:] = kept_dirs
        for fname in files:
            rel_f = (rel_root / fname).as_posix() if str(rel_root) != "." else fname
            if _is_excluded(rel_f, excludes):
                continue
            src = Path(root) / fname
            dst = dest_repo / rel_f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _stage_repo_ssh(
    repo_root: Path,
    *,
    host: str,
    remote_repo: str,
    excludes: Sequence[str],
    ssh_opts: SshOptions,
) -> None:
    cmd = ["rsync", "-az", *rsync_transport_flags(ssh_opts)]
    for pat in excludes:
        cmd.extend(["--exclude", pat])
    cmd.extend([f"{str(repo_root).rstrip('/')}/", f"{host}:{remote_repo}/"])
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _write_cluster_file(
    path: str,
    content: str,
    *,
    host: Optional[str],
    ssh_opts: SshOptions,
    mode: int = 0o644,
) -> None:
    if host:
        mode_oct = format(mode, "o")
        script = (
            f"mkdir -p {shlex.quote(str(PurePosixPath(path).parent))} && "
            f"umask 077 && cat > {shlex.quote(path)} && chmod {mode_oct} {shlex.quote(path)}"
        )
        _exec_cluster(["bash", "-c", script], host=host, ssh_opts=ssh_opts, input_text=content)
    else:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        os.chmod(p, mode)


def _read_cluster_log_chunk(
    log_path: str,
    *,
    offset: int,
    host: Optional[str],
    ssh_opts: SshOptions,
) -> tuple[str, int]:
    if host:
        q_log = shlex.quote(log_path)
        r = _exec_cluster(
            ["bash", "-c", f"if [ -f {q_log} ]; then tail -c +{offset + 1} {q_log}; fi"],
            host=host,
            ssh_opts=ssh_opts,
            check=False,
        )
        chunk = r.stdout or ""
        return chunk, offset + len(chunk.encode("utf-8"))
    p = Path(log_path)
    if not p.is_file():
        return "", offset
    data = p.read_bytes()
    if offset >= len(data):
        return "", offset
    new_bytes = data[offset:]
    return new_bytes.decode("utf-8", errors="replace"), len(data)


def _query_squeue_state(
    job_id: str,
    *,
    host: Optional[str],
    ssh_opts: SshOptions,
) -> Optional[str]:
    r = _exec_cluster(
        ["squeue", "-h", "-j", job_id, "-o", "%T"],
        host=host,
        ssh_opts=ssh_opts,
        check=False,
    )
    if r.returncode != 0:
        return "UNKNOWN"
    line = (r.stdout or "").strip().splitlines()
    return line[0].strip().upper() if line and line[0].strip() else None


_SACCT_FIELDS = "JobID,State,ExitCode,ElapsedRaw,MaxRSS,TotalCPU,AllocCPUS,ReqMem,NodeList"


@dataclass(frozen=True)
class SlurmAccountingResult:
    """Structured telemetry parsed from multi-step Slurm ``sacct`` output (#259)."""

    state: str = "UNKNOWN"
    exit_code: int = 0
    elapsed_seconds: Optional[float] = None
    max_rss_mb: Optional[float] = None
    cpu_total_seconds: Optional[float] = None
    alloc_cpus: Optional[int] = None
    req_mem: Optional[str] = None
    node: Optional[str] = None

    def to_metrics(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "slurm_state": self.state,
            "backend_state": self.state,
            "exit_code": self.exit_code,
        }
        if self.elapsed_seconds is not None:
            payload["elapsed_seconds"] = self.elapsed_seconds
        if self.max_rss_mb is not None:
            payload["max_rss_mb"] = self.max_rss_mb
        if self.cpu_total_seconds is not None:
            payload["cpu_total_seconds"] = self.cpu_total_seconds
        if self.alloc_cpus is not None:
            payload["alloc_cpus"] = self.alloc_cpus
        if self.req_mem:
            payload["req_mem"] = self.req_mem
        if self.node:
            payload["node"] = self.node
        return merge_metrics(payload)


def _parse_sacct_exit_code(raw: str) -> int:
    text = (raw or "").strip()
    try:
        code, signal = map(int, text.split(":"))
        return code or (128 + signal if signal else 0)
    except ValueError:
        return 1


def parse_sacct_output(stdout: str, *, job_id: Optional[str] = None) -> SlurmAccountingResult:
    """Parse multi-step ``sacct -n -P -o JobID,State,ExitCode,ElapsedRaw,MaxRSS,...`` output.

    Also accepts legacy 2-column ``State|ExitCode`` rows for compatibility.
    Aggregates ``MaxRSS`` as the maximum across all job steps (e.g. ``.batch``,
    ``.0``) while taking the parent allocation row's state, exit code, elapsed
    walltime, requested memory, CPU allocation, and node list. If a sub-step
    was killed with ``OUT_OF_MEMORY`` while the parent reports ``FAILED``,
    preserves ``OUT_OF_MEMORY`` as the effective state.
    """
    raw_lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    if not raw_lines:
        return SlurmAccountingResult()

    first_parts = raw_lines[0].split("|")
    # Legacy 2-column State|ExitCode format (e.g. older mocks or simplified output).
    if len(first_parts) < 3:
        state = first_parts[0].strip().split()[0].upper() if first_parts[0].strip() else "UNKNOWN"
        exit_code = _parse_sacct_exit_code(first_parts[1]) if len(first_parts) > 1 else 1
        return SlurmAccountingResult(state=state, exit_code=exit_code)

    parent_row: Optional[list[str]] = None
    all_rows: list[list[str]] = []
    for ln in raw_lines:
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 3:
            continue
        all_rows.append(parts)
        row_job_id = parts[0]
        if parent_row is None:
            if job_id is not None and row_job_id == str(job_id):
                parent_row = parts
            elif job_id is None and "." not in row_job_id:
                parent_row = parts

    if not all_rows:
        return SlurmAccountingResult()
    if parent_row is None and job_id is not None:
        # A successful batch step or another job cannot confirm this job.
        return SlurmAccountingResult()
    if parent_row is None:
        # Prefer first non-step row if present, else first row.
        parent_row = next((r for r in all_rows if "." not in r[0]), all_rows[0])

    state_tok = (
        parent_row[1].split()[0].upper() if len(parent_row) > 1 and parent_row[1] else "UNKNOWN"
    )
    exit_code = _parse_sacct_exit_code(parent_row[2]) if len(parent_row) > 2 else 0

    elapsed_seconds: Optional[float] = None
    if len(parent_row) > 3 and parent_row[3]:
        elapsed_seconds = parse_slurm_duration_seconds(parent_row[3])

    cpu_total_seconds: Optional[float] = None
    if len(parent_row) > 5 and parent_row[5]:
        cpu_total_seconds = parse_slurm_duration_seconds(parent_row[5])

    alloc_cpus: Optional[int] = None
    if len(parent_row) > 6 and parent_row[6]:
        try:
            alloc_cpus = int(parent_row[6])
        except ValueError:
            alloc_cpus = None

    req_mem = parent_row[7] if len(parent_row) > 7 and parent_row[7] else None
    node = parent_row[8] if len(parent_row) > 8 and parent_row[8] else None

    # MaxRSS lives on step rows (.batch, .0, ...); take the maximum across all rows.
    max_rss_vals: list[float] = []
    step_oom = False
    for row in all_rows:
        if len(row) > 1 and row[1]:
            row_state = row[1].split()[0].upper()
            if row_state == "OUT_OF_MEMORY":
                step_oom = True
        if len(row) > 4 and row[4]:
            mb = parse_slurm_size_mb(row[4])
            if mb is not None:
                max_rss_vals.append(mb)
        if cpu_total_seconds is None and len(row) > 5 and row[5]:
            cpu_total_seconds = parse_slurm_duration_seconds(row[5])

    if step_oom and state_tok in ("FAILED", "UNKNOWN", "CANCELLED"):
        state_tok = "OUT_OF_MEMORY"

    max_rss_mb = max(max_rss_vals) if max_rss_vals else None
    return SlurmAccountingResult(
        state=state_tok,
        exit_code=exit_code,
        elapsed_seconds=elapsed_seconds,
        max_rss_mb=max_rss_mb,
        cpu_total_seconds=cpu_total_seconds,
        alloc_cpus=alloc_cpus,
        req_mem=req_mem,
        node=node,
    )


def _query_sacct_accounting(
    job_id: str,
    *,
    host: Optional[str],
    ssh_opts: SshOptions,
    settle_delay_s: float = 0.0,
) -> SlurmAccountingResult:
    """Query multi-step Slurm ``sacct`` telemetry for ``job_id``."""
    attempts = 3 if settle_delay_s > 0 else 1
    result = SlurmAccountingResult()
    for idx in range(attempts):
        r = _exec_cluster(
            ["sacct", "-j", job_id, "-n", "-P", "-o", _SACCT_FIELDS],
            host=host,
            ssh_opts=ssh_opts,
            check=False,
        )
        if r.returncode == 0 and r.stdout:
            result = parse_sacct_output(r.stdout, job_id=job_id)
            if result.state in _TERMINAL_STATES:
                return result
        if idx + 1 < attempts:
            time.sleep(settle_delay_s)
    return result


def _query_sacct_result(
    job_id: str,
    *,
    host: Optional[str],
    ssh_opts: SshOptions,
) -> tuple[str, int]:
    acct = _query_sacct_accounting(job_id, host=host, ssh_opts=ssh_opts)
    return acct.state, acct.exit_code


def _sync_outputs_back(
    remote_out: str,
    local_out: Path,
    *,
    host: Optional[str],
    ssh_opts: SshOptions,
    metadata_only: bool = False,
) -> None:
    local_out.mkdir(parents=True, exist_ok=True)
    if host:
        cmd = ["rsync", "-az", *rsync_transport_flags(ssh_opts)]
        if metadata_only:
            cmd.extend(["--include=.runplz/", "--include=.runplz/***", "--exclude=*"])
        cmd.extend([f"{host}:{remote_out.rstrip('/')}/", f"{str(local_out).rstrip('/')}/"])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return
    src_root = Path(remote_out)
    if not src_root.is_dir():
        return
    if metadata_only:
        src_meta = src_root / REMOTE_META_DIRNAME
        if src_meta.is_dir():
            dst_meta = local_out / REMOTE_META_DIRNAME
            dst_meta.mkdir(parents=True, exist_ok=True)
            for item in src_meta.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(src_meta)
                    dst = dst_meta / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dst)
        return
    for item in src_root.rglob("*"):
        if item.is_file():
            rel = item.relative_to(src_root)
            dst = local_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst)


def _write_receipt(outputs_dir: Path, receipt: dict[str, Any]) -> Path:
    dest = outputs_dir / REMOTE_META_DIRNAME / "run.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return dest


def _read_receipt(outputs_dir: Path) -> dict[str, Any]:
    path = outputs_dir / REMOTE_META_DIRNAME / "run.json"
    if not path.is_file():
        raise RuntimeError(f"No Slurm run receipt found at {path}.")
    data = receipts.read(path)
    if not isinstance(data, dict) or data.get("backend") != "slurm":
        raise RuntimeError(f"Manifest at {path} is not a Slurm run receipt.")
    return data


def _resolve_work_root(config: SlurmConfig, *, host: Optional[str], ssh_opts: SshOptions) -> str:
    if config.work_dir:
        return config.work_dir.rstrip("/")
    if host:
        r = _exec_cluster(
            ["bash", "-c", 'printf "%s" "${SCRATCH:-$HOME}/runplz-slurm"'],
            host=host,
            ssh_opts=ssh_opts,
        )
        return (r.stdout or "").strip().rstrip("/") or "runplz-slurm"
    base = os.environ.get("SCRATCH") or str(Path.home())
    return str(Path(base) / "runplz-slurm")


def run(
    app: Any,
    function: Any,
    args: list,
    kwargs: dict,
    *,
    host: Optional[str] = None,
    outputs_dir: str = "out",
    detach: Optional[bool] = None,
    resolved_image_uri: Optional[str] = None,
    _work_root: Optional[str] = None,
    **_,
) -> Optional[dict[str, Any]]:
    """Submit and run ``function`` as a Slurm batch job."""
    from runplz import readiness

    config: SlurmConfig = resolve_backend_config(app, "slurm", function)
    assessment = readiness.assess(config)
    if assessment["status"] not in ("not_required", "ready"):
        raise RuntimeError(f"Slurm readiness check failed ({assessment['status']})")
    policy = (
        app.resolve_placement_policy("slurm", function)
        if hasattr(app, "resolve_placement_policy")
        else config.placement_policy
    )
    rotation = app.next_placement_rotation() if hasattr(app, "next_placement_rotation") else 0
    candidates = placement_candidates(config, function, policy=policy, rotation_index=rotation)
    active_config = _apply_slurm_candidate(config, candidates[0]) if len(candidates) > 1 else config
    partition, qos = resolve_partition_and_qos(function, active_config)
    effective_host = host if host is not None else config.host
    effective_detach = resolve_detach("slurm", detach, config.detach)
    ssh_opts = _ssh_options(config)

    repo_root = app.require_repo_root(context=f"{function.name}.remote(...)")
    script_rel = Path(function.module_file).resolve().relative_to(repo_root).as_posix()

    # Validate volumes, outputs, and runtime secrets before submitting.
    resolved_volumes = resolve_volumes("slurm", function_volumes(function))
    output_dests = function_outputs(function)
    validate_outputs(output_dests)
    secret_names, resolved_secrets = resolve_dispatch_secrets(function, args=args, kwargs=kwargs)

    run_id = f"slurm-{_slug(function.name)}-{uuid.uuid4().hex[:8]}"
    job_name = f"{_JOB_NAME_PREFIX}{_slug(function.name)}-{run_id[-8:]}"
    if _work_root:
        work_root = _work_root.rstrip("/")
    elif config.work_dir:
        work_root = config.work_dir.rstrip("/")
    elif config.dry_run:
        work_root = "$SCRATCH/runplz-slurm"
    else:
        work_root = _resolve_work_root(config, host=effective_host, ssh_opts=ssh_opts)
    run_dir = f"{work_root}/{run_id}"
    repo_dir = f"{run_dir}/repo"
    remote_out = f"{run_dir}/out"
    log_path = f"{run_dir}/slurm.log"
    sbatch_path = f"{run_dir}/job.sbatch"
    secrets_file = f"{run_dir}/.runplz-secrets.env" if resolved_secrets else None

    volume_binds: list[tuple[str, str, bool]] = []
    staged_or_published = []
    for rv in resolved_volumes:
        if rv.delivery == "mount":
            host_mount = resolve_host_bind_mount(rv)
            volume_binds.append((host_mount, rv.target, rv.access == "ro"))
        else:
            staged_or_published.append(rv)

    if config.runtime in ("apptainer", "singularity", "docker"):
        container_script = str(PurePosixPath("/workspace") / script_rel)
        container_out = "/out"
    else:
        container_script = str(PurePosixPath(repo_dir) / script_rel)
        container_out = remote_out

    env = build_bootstrap_env(
        script_path=container_script,
        function_name=function.name,
        args=args,
        kwargs=kwargs,
        out_path=container_out,
        preconditions=getattr(function, "preconditions", None),
        user_env=getattr(function, "env", None) or {},
        run_id=run_id,
        staged_volumes=staged_or_published,
        outputs=output_dests,
        storage_schemes=[rv.source.scheme for rv in resolved_volumes],
    )

    image_uri_override = resolved_image_uri
    if (
        not config.dry_run
        and image_uri_override is None
        and config.runtime in ("apptainer", "singularity")
    ):
        raw_uri = _container_image_uri(function, config)
        if _is_remote_container_uri(raw_uri):
            image_uri_override = ensure_cached_sif(
                function=function,
                config=config,
                work_root=work_root,
                host=effective_host,
                ssh_opts=ssh_opts,
            )
    if (
        not config.dry_run
        and config.baked_environment is not None
        and config.baked_environment.artifact_id
        and config.runtime in ("apptainer", "singularity")
    ):
        effective_sif = image_uri_override or _container_image_uri(function, config)
        if not _is_remote_container_uri(effective_sif):
            observed_sha = _hash_cluster_file(effective_sif, host=effective_host, ssh_opts=ssh_opts)
            if observed_sha != config.baked_environment.artifact_id:
                raise RuntimeError(
                    f"Slurm baked SIF checksum mismatch for {effective_sif}: "
                    f"expected {config.baked_environment.artifact_id}, got {observed_sha}"
                )

    sbatch_script = render_sbatch_script(
        job_name=job_name,
        run_dir=run_dir,
        repo_dir=repo_dir,
        out_dir=remote_out,
        log_path=log_path,
        script_rel=script_rel,
        function=function,
        config=active_config,
        env=env,
        secret_names=secret_names,
        secrets_file=secrets_file,
        volume_binds=volume_binds,
        image_uri_override=image_uri_override,
    )

    if config.dry_run:
        print(sbatch_script)
        return None

    excludes = _DEFAULT_SLURM_EXCLUDES + tuple(DEFAULT_TRANSFER_EXCLUDES) + tuple(config.exclude)
    if effective_host:
        _exec_cluster(
            ["mkdir", "-p", repo_dir, remote_out],
            host=effective_host,
            ssh_opts=ssh_opts,
        )
        _stage_repo_ssh(
            repo_root,
            host=effective_host,
            remote_repo=repo_dir,
            excludes=excludes,
            ssh_opts=ssh_opts,
        )
    else:
        Path(repo_dir).mkdir(parents=True, exist_ok=True)
        Path(remote_out).mkdir(parents=True, exist_ok=True)
        _stage_repo_local(repo_root, Path(repo_dir), excludes)

    if secrets_file and resolved_secrets:
        secrets_body = "\n".join(_format_env_exports(resolved_secrets)) + "\n"
        _write_cluster_file(
            secrets_file,
            secrets_body,
            host=effective_host,
            ssh_opts=ssh_opts,
            mode=0o600,
        )

    if len(candidates) > 1:
        from runplz.placement import AttemptOutcome, StockoutLedger, failover_allocate

        ledger = getattr(app, "stockout_ledger", None) or StockoutLedger()

        def _try_slurm_candidate(cand, _attempt, _waited):
            cand_cfg = _apply_slurm_candidate(config, cand)
            cand_script = render_sbatch_script(
                job_name=job_name,
                run_dir=run_dir,
                repo_dir=repo_dir,
                out_dir=remote_out,
                log_path=log_path,
                script_rel=script_rel,
                function=function,
                config=cand_cfg,
                env=env,
                secret_names=secret_names,
                secrets_file=secrets_file,
                volume_binds=volume_binds,
                image_uri_override=image_uri_override,
            )
            _write_cluster_file(
                sbatch_path,
                cand_script,
                host=effective_host,
                ssh_opts=ssh_opts,
                mode=0o755,
            )
            try:
                res = _exec_cluster(
                    ["sbatch", "--parsable", sbatch_path],
                    host=effective_host,
                    ssh_opts=ssh_opts,
                )
                return AttemptOutcome("allocated", value=(cand_cfg, res))
            except subprocess.CalledProcessError as exc:
                kind = _classify_sbatch_error(exc.stderr or "")
                print(
                    f"+ slurm: {cand.display()} rejected by sbatch ({kind}); trying next candidate",
                    flush=True,
                )
                return AttemptOutcome(kind, error=exc)

        _, (active_config, submit), _, _ = failover_allocate(
            candidates,
            try_candidate=_try_slurm_candidate,
            ledger=ledger,
            capacity_wait_seconds=policy.capacity_wait_seconds if policy else 0,
            stockout_cooldown_seconds=policy.stockout_cooldown_seconds if policy else 300.0,
            quota_cooldown_seconds=policy.quota_cooldown_seconds if policy else 60.0,
            failover_on_quota=bool(policy.failover_on_quota) if policy else True,
            provider_label="slurm",
        )
        partition, qos = resolve_partition_and_qos(function, active_config)
    else:
        _write_cluster_file(
            sbatch_path,
            sbatch_script,
            host=effective_host,
            ssh_opts=ssh_opts,
            mode=0o755,
        )
        submit = _exec_cluster(
            ["sbatch", "--parsable", sbatch_path],
            host=effective_host,
            ssh_opts=ssh_opts,
        )
    raw_job_id = (submit.stdout or "").strip().splitlines()
    if not raw_job_id or not raw_job_id[0].strip():
        raise FinalizationError(f"sbatch returned empty job ID (stderr: {submit.stderr.strip()})")
    slurm_job_id = raw_job_id[0].strip().split(";", 1)[0]

    out_path = (repo_root / outputs_dir).resolve()
    metadata_only = bool(output_dests)
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "backend": "slurm",
        "run_id": run_id,
        "slurm_job_id": slurm_job_id,
        "job_name": job_name,
        "function": function.name,
        "host": effective_host,
        "ssh_key_path": config.ssh_key_path,
        "port": config.port,
        "runtime": config.runtime,
        **({"partition": partition} if partition else {}),
        **({"qos": qos} if qos else {}),
        "remote_run_dir": run_dir,
        "remote_out_dir": remote_out,
        "remote_log_path": log_path,
        "metadata_only": metadata_only,
    }
    # Once sbatch accepted the job, only a confirmed compute failure can
    # justify another submission. Preserve the job ID through every local error.
    try:
        _write_receipt(out_path, receipt)
        monitor.event("queued")
        if effective_detach:
            print(
                f"[runplz slurm] submitted job {slurm_job_id} ({run_id}); "
                f"track with runplz status {outputs_dir} and collect with "
                f"runplz collect {outputs_dir}."
            )
            return receipt

        acct = _wait_for_job(
            slurm_job_id, log_path, effective_host, ssh_opts, config.poll_interval_s
        )
    except Exception as exc:
        raise FinalizationError(
            f"Cannot confirm Slurm job {slurm_job_id}. Check its status before retrying. {exc}"
        ) from exc

    def collect_result(_error):
        receipt.update(slurm_state=acct.state, exit_code=acct.exit_code, metrics=acct.to_metrics())
        _write_receipt(out_path, receipt)
        try:
            _sync_outputs_back(
                remote_out,
                out_path,
                host=effective_host,
                ssh_opts=ssh_opts,
                metadata_only=metadata_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Slurm job {slurm_job_id} output sync failed. Retry with runplz collect "
                f"--outputs-dir {shlex.quote(str(out_path))}. {exc}"
            ) from exc
        receipt["metrics"] = merge_metrics(read_run_metrics(out_path), acct.to_metrics())
        _write_receipt(out_path, receipt)

    with on_completion(collect_result):
        if acct.state != "COMPLETED" or acct.exit_code != 0:
            raise classify_failure(
                f"Slurm job {slurm_job_id} ({run_id}) ended with state={acct.state} "
                f"exit_code={acct.exit_code}.",
                exit_code=acct.exit_code,
                backend="slurm",
                backend_state=acct.state,
            )
    return None


def _wait_for_job(slurm_job_id, log_path, host, ssh_opts, poll_interval_s) -> SlurmAccountingResult:
    """Require terminal evidence, allowing accounting to lag the queue."""
    offset = 0
    observed_running = False
    while True:
        chunk, offset = _read_cluster_log_chunk(
            log_path, offset=offset, host=host, ssh_opts=ssh_opts
        )
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()
        state = _query_squeue_state(slurm_job_id, host=host, ssh_opts=ssh_opts)
        if state == "RUNNING" and not observed_running:
            monitor.event("running", allocated=True)
            observed_running = True
        if state in (None, "UNKNOWN") or state in _TERMINAL_STATES:
            break
        time.sleep(poll_interval_s)

    monitor.event("publishing", teardown="released" if state in _TERMINAL_STATES else "unknown")
    # Final log flush after job leaves the queue.
    chunk, offset = _read_cluster_log_chunk(log_path, offset=offset, host=host, ssh_opts=ssh_opts)
    if chunk:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    acct = _query_sacct_accounting(
        slurm_job_id,
        host=host,
        ssh_opts=ssh_opts,
        settle_delay_s=min(0.5, float(poll_interval_s)),
    )
    if state in _TERMINAL_STATES and state != "COMPLETED":
        if acct.state not in _TERMINAL_STATES or acct.state == "COMPLETED":
            return replace(acct, state=state, exit_code=acct.exit_code or 1)
    if acct.state not in _TERMINAL_STATES:
        raise RuntimeError(f"squeue={state or 'empty'}, sacct={acct.state}")
    return acct


def parse_squeue_rows(
    stdout: str,
    *,
    host: Optional[str] = None,
) -> list[JobRecord]:
    """Parse ``squeue -h -o '%i|%j|%T|%P|%M|%r'`` output into :class:`JobRecord`s."""
    records: list[JobRecord] = []
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw or "|" not in raw:
            continue
        parts = raw.split("|")
        if len(parts) < 5:
            continue
        job_id, job_name, state, partition, elapsed = (p.strip() for p in parts[:5])
        if not job_name.startswith(_JOB_NAME_PREFIX):
            continue
        display_name = f"{host}:{job_id}:{job_name}" if host else f"{job_id}:{job_name}"
        fn_guess = job_name[len(_JOB_NAME_PREFIX) :].rsplit("-", 1)[0]
        records.append(
            JobRecord(
                backend="slurm",
                name=display_name,
                function=fn_guess,
                started=elapsed,
                status=f"{state} ({partition})",
            )
        )
    return records


def list_jobs(
    *,
    slurm_host: Optional[str] = None,
    partition: Optional[str] = None,
    ssh_key_path: Optional[str] = None,
    port: Optional[int] = None,
) -> list[JobRecord]:
    """List active ``runplz-*`` Slurm jobs via ``squeue --me``."""
    argv = ["squeue", "--me", "-h", "-o", "%i|%j|%T|%P|%M|%r"]
    if partition:
        argv.extend(["-p", partition])
    ssh_opts = SshOptions(identity_file=ssh_key_path, port=port)
    r = _exec_cluster(argv, host=slurm_host, ssh_opts=ssh_opts, check=False)
    if r.returncode != 0:
        return []
    return parse_squeue_rows(r.stdout or "", host=slurm_host)


def _probe_status(receipt: dict) -> tuple[BackendStatus, Optional[SlurmAccountingResult]]:
    job_id = str(receipt["slurm_job_id"])
    host = receipt.get("host")
    ssh_opts = SshOptions(identity_file=receipt.get("ssh_key_path"), port=receipt.get("port"))
    qstate = _query_squeue_state(job_id, host=host, ssh_opts=ssh_opts)
    if qstate is not None and qstate != "UNKNOWN":
        return BackendStatus(qstate), None
    acct = _query_sacct_accounting(job_id, host=host, ssh_opts=ssh_opts)
    if acct.state == "UNKNOWN":
        return BackendStatus("UNKNOWN"), None
    return BackendStatus(acct.state, acct.exit_code), acct


def poll_status(outputs_dir: Path) -> BackendStatus:
    """Read the scheduler state, falling back to accounting after queue exit."""
    return _probe_status(_read_receipt(outputs_dir))[0]


def status(outputs_dir: Path) -> int:
    """Print status for a detached or completed Slurm run."""
    receipt = _read_receipt(outputs_dir)
    result, acct = _probe_status(receipt)
    label = f"slurm job {receipt['slurm_job_id']} ({receipt.get('run_id')}): {result.state}"
    if acct is None:
        print(label)
        return 0
    print(f"{label} (exit={result.exit_code})")
    existing_metrics = (
        receipt.get("metrics") if isinstance(receipt.get("metrics"), Mapping) else None
    )
    merged_metrics = merge_metrics(
        existing_metrics, read_run_metrics(outputs_dir), acct.to_metrics()
    )
    summary = format_metrics_summary(merged_metrics)
    if summary:
        print(f"metrics: {summary}")
    return 0


def tail(outputs_dir: Path, *, lines: int = 50, follow: bool = False) -> int:
    """Show or follow stdout/stderr logs for a Slurm run."""
    receipt = _read_receipt(outputs_dir)
    log_path = str(receipt["remote_log_path"])
    host = receipt.get("host")
    ssh_opts = SshOptions(identity_file=receipt.get("ssh_key_path"), port=receipt.get("port"))
    flags = ["-F", "-n", str(int(lines))] if follow else ["-n", str(int(lines))]
    argv = ["tail", *flags, log_path]
    if host:
        cmd = ["ssh", *ssh_cmd_opts(ssh_opts), host, shlex.join(argv)]
    else:
        cmd = argv
    r = subprocess.run(cmd, check=False)
    return int(r.returncode)


def kill(outputs_dir: Path) -> int:
    """Cancel a Slurm job via ``scancel``."""
    receipt = _read_receipt(outputs_dir)
    job_id = str(receipt["slurm_job_id"])
    host = receipt.get("host")
    ssh_opts = SshOptions(identity_file=receipt.get("ssh_key_path"), port=receipt.get("port"))
    r = _exec_cluster(["scancel", job_id], host=host, ssh_opts=ssh_opts, check=False)
    if r.returncode != 0:
        print(r.stderr.strip() or f"scancel failed for job {job_id}", file=sys.stderr)
        return int(r.returncode)
    print(f"Cancelled Slurm job {job_id} ({receipt.get('run_id')}).")
    return 0


def collect(
    outputs_dir: Path,
    *,
    timeout: int = 3600,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    profile: Optional[str] = None,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
    dry_run: bool = False,
) -> int:
    """Collect outputs from a Slurm run with optional selective filters."""
    del timeout  # Slurm collect inspects the job's out directory immediately.
    receipt = _read_receipt(outputs_dir)
    remote_out = str(receipt["remote_out_dir"])
    host = receipt.get("host")
    ssh_opts = SshOptions(identity_file=receipt.get("ssh_key_path"), port=receipt.get("port"))

    has_filter = bool(
        include
        or exclude
        or profile
        or min_free_bytes is not None
        or max_bytes is not None
        or dry_run
    )
    if not has_filter:
        _sync_outputs_back(
            remote_out,
            outputs_dir,
            host=host,
            ssh_opts=ssh_opts,
            metadata_only=bool(receipt.get("metadata_only")),
        )
        _write_receipt(outputs_dir, receipt)
        return 0

    # Enumerate candidate files in remote_out so preflight_collection enforces budgets.
    if host:
        probe = (
            "python3 -c "
            + shlex.quote(
                "import json, os, sys; root = sys.argv[1]; rows = []; "
                "for dp, dirs, files in os.walk(root): "
                "  dirs[:] = sorted(d for d in dirs if d != '.runplz'); "
                "  for f in sorted(files): "
                "    p = os.path.join(dp, f); "
                "    rel = os.path.relpath(p, root).replace(os.sep, '/'); "
                "    rows.append((rel, os.path.getsize(p))); "
                "print(json.dumps(rows))"
            )
            + " "
            + shlex.quote(remote_out)
        )
        r = _exec_cluster(["bash", "-c", probe], host=host, ssh_opts=ssh_opts)
        raw_rows = json.loads(r.stdout or "[]")
        entries = [CollectionEntry(path=str(p), size=int(sz)) for p, sz in raw_rows]
    else:
        src_root = Path(remote_out)
        entries = []
        if src_root.is_dir():
            for item in sorted(src_root.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(src_root).as_posix()
                if PurePosixPath(rel).parts[0] == REMOTE_META_DIRNAME:
                    continue
                entries.append(CollectionEntry(path=rel, size=item.stat().st_size))

    filt = build_collection_filter(
        include=tuple(include or ()),
        exclude=tuple(exclude or ()),
        profile=profile,
    )
    plan = preflight_collection(
        entries,
        filt,
        dest_dir=outputs_dir,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
    )
    if not plan.ok:
        raise RuntimeError(plan.reason or "Collection preflight failed.")
    if dry_run:
        print(
            f"[runplz slurm] dry-run: would collect {plan.selected_files} file(s) "
            f"({plan.selected_bytes} bytes), skipping {plan.skipped_files}."
        )
        return 0

    outputs_dir.mkdir(parents=True, exist_ok=True)
    if host:
        if plan.selected_paths:
            rel_list = "\n".join(plan.selected_paths) + "\n"
            cmd = [
                "rsync",
                "-az",
                "--files-from=-",
                *rsync_transport_flags(ssh_opts),
                f"{host}:{remote_out.rstrip('/')}/",
                f"{str(outputs_dir).rstrip('/')}/",
            ]
            subprocess.run(cmd, input=rel_list, text=True, capture_output=True, check=True)
    else:
        src_root = Path(remote_out)
        for rel_path in plan.selected_paths:
            src = src_root / rel_path
            dst = outputs_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    _write_receipt(outputs_dir, receipt)
    return 0
