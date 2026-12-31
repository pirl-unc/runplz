"""Unified resource telemetry across all runplz compute backends (#259).

Provides one canonical metrics schema shared by:
- In-container / remote worker collection in :mod:`runplz.bootstrap`
  (writing ``<RUNPLZ_OUT>/.runplz/metrics.json``).
- Scheduler-level accounting (e.g. Slurm multi-step ``sacct`` ``MaxRSS``,
  ``ElapsedRaw``, ``TotalCPU``, ``AllocCPUS``, ``ReqMem``, ``NodeList``).
- Orchestrator receipt merging into ``<outputs_dir>/.runplz/run.json``.
- Compact display formatting for ``runplz status`` and :class:`runplz.ShardResult`.
"""

from __future__ import annotations

__all__ = [
    "METRICS_RELPATH",
    "RECEIPT_RELPATH",
    "rusage_maxrss_to_mb",
    "parse_slurm_size_mb",
    "parse_slurm_duration_seconds",
    "probe_gpu_peak_vram_mb",
    "normalize_metrics",
    "merge_metrics",
    "write_metadata",
    "atomic_write_json",
    "write_run_metrics",
    "read_run_metrics",
    "clear_run_metrics",
    "update_receipt_metrics",
    "read_receipt_metrics",
    "record_execution",
    "format_metrics_summary",
]

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union

METRICS_RELPATH = ".runplz/metrics.json"
RECEIPT_RELPATH = ".runplz/run.json"

_SLURM_SIZE_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTPE]?i?B?)?\s*([cn])?\s*$",
    re.IGNORECASE,
)

_UNIT_TO_MB: dict[str, float] = {
    "": 1.0 / (1024.0 * 1024.0),  # bare bytes
    "b": 1.0 / (1024.0 * 1024.0),
    "k": 1.0 / 1024.0,
    "kb": 1.0 / 1024.0,
    "ki": 1.0 / 1024.0,
    "kib": 1.0 / 1024.0,
    "m": 1.0,
    "mb": 1.0,
    "mi": 1.0,
    "mib": 1.0,
    "g": 1024.0,
    "gb": 1024.0,
    "gi": 1024.0,
    "gib": 1024.0,
    "t": 1024.0 * 1024.0,
    "tb": 1024.0 * 1024.0,
    "ti": 1024.0 * 1024.0,
    "tib": 1024.0 * 1024.0,
    "p": 1024.0 * 1024.0 * 1024.0,
    "pb": 1024.0 * 1024.0 * 1024.0,
    "pi": 1024.0 * 1024.0 * 1024.0,
    "pib": 1024.0 * 1024.0 * 1024.0,
}


def rusage_maxrss_to_mb(ru_maxrss: int, *, platform: Optional[str] = None) -> float:
    """Convert ``resource.getrusage(...).ru_maxrss`` into MiB.

    macOS reports ``ru_maxrss`` in bytes; Linux and other POSIX systems report
    it in KiB.
    """
    plat = sys.platform if platform is None else platform
    val = max(0, int(ru_maxrss))
    divisor = (1024.0 * 1024.0) if plat == "darwin" else 1024.0
    return round(val / divisor, 2)


def parse_slurm_size_mb(raw: Optional[str]) -> Optional[float]:
    """Parse a Slurm size string (e.g. ``'4096K'``, ``'2.5G'``, ``'512Mc'``) into MiB.

    Returns ``None`` for blank/unrecorded fields.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() in {"N/A", "NONE", "-"}:
        return None
    m = _SLURM_SIZE_RE.match(text)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    factor = _UNIT_TO_MB.get(unit)
    if factor is None:
        return None
    return round(num * factor, 2)


def parse_slurm_duration_seconds(raw: Optional[str]) -> Optional[float]:
    """Parse Slurm duration fields (``D-HH:MM:SS``, ``HH:MM:SS``, ``MM:SS.mmm``, or seconds)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() in {"N/A", "NONE", "-", "INVALID", "UNLIMITED"}:
        return None
    try:
        if ":" not in text and "-" not in text:
            return round(max(0.0, float(text)), 3)
        days = 0
        rest = text
        if "-" in rest:
            day_str, rest = rest.split("-", 1)
            days = int(day_str)
        parts = rest.split(":")
        if len(parts) == 3:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
        elif len(parts) == 2:
            hours = 0
            minutes = int(parts[0])
            seconds = float(parts[1])
        else:
            return None
        total = days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds
        return round(max(0.0, total), 3)
    except ValueError:
        return None


def probe_gpu_peak_vram_mb() -> Optional[float]:
    """Best-effort GPU peak VRAM probe in MiB; never raises or imports heavy packages."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available():
                count = int(cuda.device_count())
                if count > 0:
                    peak_bytes = max(int(cuda.max_memory_allocated(i)) for i in range(count))
                    if peak_bytes > 0:
                        return round(peak_bytes / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                vals: list[float] = []
                for line in res.stdout.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        vals.append(float(s))
                    except ValueError:
                        continue
                if vals:
                    return round(max(vals), 2)
        except Exception:
            pass
    return None


def normalize_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean, JSON-serializable canonical metrics dict."""
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if val is None:
            continue
        out[key] = val

    if "max_rss_mb" in out and isinstance(out["max_rss_mb"], (int, float)):
        mb = round(max(0.0, float(out["max_rss_mb"])), 2)
        out["max_rss_mb"] = mb
        out["max_rss_gb"] = round(mb / 1024.0, 4)
    elif "max_rss_gb" in out and isinstance(out["max_rss_gb"], (int, float)):
        gb = round(max(0.0, float(out["max_rss_gb"])), 4)
        out["max_rss_gb"] = gb
        out["max_rss_mb"] = round(gb * 1024.0, 2)

    for sec_key in (
        "elapsed_seconds",
        "cpu_user_seconds",
        "cpu_system_seconds",
        "cpu_total_seconds",
    ):
        if sec_key in out and isinstance(out[sec_key], (int, float)):
            out[sec_key] = round(max(0.0, float(out[sec_key])), 3)

    if "peak_vram_mb" in out and isinstance(out["peak_vram_mb"], (int, float)):
        out["peak_vram_mb"] = round(max(0.0, float(out["peak_vram_mb"])), 2)

    if (
        "attempts" in out
        and isinstance(out["attempts"], int)
        and not isinstance(out["attempts"], bool)
    ):
        out["attempts"] = max(1, out["attempts"])

    return out


def merge_metrics(*layers: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge multiple telemetry layers in increasing precedence order.

    Later non-None values override earlier ones, except ``max_rss_mb`` and
    ``peak_vram_mb`` keep the maximum positive measurement across layers so
    scheduler-level RSS and in-process RSS never underreport each other.
    """
    merged: dict[str, Any] = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        norm = normalize_metrics(layer)
        for key, val in norm.items():
            if key in ("max_rss_mb", "peak_vram_mb") and isinstance(val, (int, float)):
                prev = merged.get(key)
                if isinstance(prev, (int, float)):
                    merged[key] = max(float(prev), float(val))
                else:
                    merged[key] = float(val)
            elif key == "max_rss_gb":
                # Recomputed from merged max_rss_mb at the end.
                continue
            else:
                merged[key] = val
    return normalize_metrics(merged)


# The launcher owns .runplz on the Docker host. Its SSH user must be able
# to read these files even if the container replaces them as root.
_WORKER_FILES = {"metrics.json", "publication.json", "result.json", "cache.json"}


def write_metadata(dest: Path, text: str, *, sync: bool = False) -> Path:
    """Atomically publish metadata, keeping launcher records private.

    Parameters
    ----------
    dest : Path
        Output file. Only worker files in a different user's output
        directory need read access across the Docker user boundary.
    text : str
        Serialized contents to write as UTF-8.
    sync : bool
        Flush the completed file to disk before replacing the old version.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=dest.parent, prefix=f".{dest.name}.", delete=False, encoding="utf-8"
    )
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            if (
                dest.parent.name == ".runplz"
                and dest.name in _WORKER_FILES
                and hasattr(os, "fchmod")
                and dest.parent.parent.stat().st_uid != os.geteuid()
            ):
                os.fchmod(tmp.fileno(), 0o644)
            if sync:
                os.fsync(tmp.fileno())
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dest


def atomic_write_json(dest: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically replace a JSON receipt. Launcher records remain private."""
    return write_metadata(dest, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_run_metrics(out_dir: Union[str, Path], metrics: Mapping[str, Any]) -> Path:
    """Atomically write worker telemetry to ``<out_dir>/.runplz/metrics.json``."""
    dest = Path(out_dir) / METRICS_RELPATH
    return atomic_write_json(dest, normalize_metrics(metrics))


def read_run_metrics(out_dir: Union[str, Path]) -> Optional[dict[str, Any]]:
    """Read ``<out_dir>/.runplz/metrics.json`` if present and valid."""
    path = Path(out_dir) / METRICS_RELPATH
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return normalize_metrics(data)


def clear_run_metrics(out_dir: Union[str, Path]) -> None:
    """Remove any stale ``<out_dir>/.runplz/metrics.json`` before an attached run."""
    path = Path(out_dir) / METRICS_RELPATH
    try:
        path.unlink()
    except OSError:
        pass


def update_receipt_metrics(
    outputs_dir: Union[str, Path],
    metrics: Mapping[str, Any],
    *,
    backend: Optional[str] = None,
    function: Optional[str] = None,
    execution: Optional[dict] = None,
    reuse_receipt: bool = True,
) -> dict[str, Any]:
    """Merge ``metrics`` into ``<outputs_dir>/.runplz/run.json`` and persist atomically."""
    receipt_path = Path(outputs_dir) / RECEIPT_RELPATH
    receipt: dict[str, Any] = {}
    if reuse_receipt and receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                receipt = loaded
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            receipt = {}

    receipt.setdefault("schema_version", 1)
    if backend:
        receipt.setdefault("backend", backend)
    if function:
        receipt.setdefault("function", function)

    existing = receipt.get("metrics") if isinstance(receipt.get("metrics"), Mapping) else None
    if execution is None:
        merged = merge_metrics(existing, metrics)
    else:
        # Current scheduler accounting takes precedence over worker estimates.
        merged = merge_metrics(metrics, existing)
        for field in ("hardware", "performance_id", "callable_seconds", "attempts"):
            if field in metrics:
                merged[field] = metrics[field]
            else:
                merged.pop(field, None)
        receipt["execution"] = execution
    receipt["metrics"] = merged
    # Only the idempotent local write may be repeated after compute finishes.
    try:
        atomic_write_json(receipt_path, receipt)
    except OSError:
        atomic_write_json(receipt_path, receipt)
    return merged


def record_execution(out_dir, execution):
    """Augment a detached receipt without creating or replacing the authority record."""
    path = Path(out_dir) / RECEIPT_RELPATH
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            atomic_write_json(path, {**data, "execution": execution})
    except (OSError, ValueError):
        return


def read_receipt_metrics(outputs_dir: Union[str, Path]) -> Optional[dict[str, Any]]:
    """Read normalized ``metrics`` from ``run.json`` (falling back to ``metrics.json``)."""
    receipt_path = Path(outputs_dir) / RECEIPT_RELPATH
    if receipt_path.is_file():
        try:
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("metrics"), Mapping):
                return normalize_metrics(data["metrics"])
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    return read_run_metrics(outputs_dir)


def format_metrics_summary(metrics: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Format a compact one-line summary suitable for ``runplz status`` and ``ShardResult``."""
    if not isinstance(metrics, Mapping) or not metrics:
        return None
    norm = normalize_metrics(metrics)
    parts: list[str] = []
    if "elapsed_seconds" in norm:
        parts.append(f"elapsed={norm['elapsed_seconds']:.1f}s")
    if "max_rss_mb" in norm:
        mb = float(norm["max_rss_mb"])
        gb = float(norm.get("max_rss_gb", mb / 1024.0))
        if mb >= 1024.0:
            parts.append(f"max_rss={mb:.1f}MB ({gb:.2f}GB)")
        else:
            parts.append(f"max_rss={mb:.1f}MB")
    if "cpu_total_seconds" in norm:
        parts.append(f"cpu={norm['cpu_total_seconds']:.1f}s")
    if "peak_vram_mb" in norm:
        parts.append(f"peak_vram={norm['peak_vram_mb']:.1f}MB")
    if "req_mem" in norm:
        parts.append(f"req_mem={norm['req_mem']}")
    if "alloc_cpus" in norm:
        parts.append(f"cpus={norm['alloc_cpus']}")
    if "node" in norm:
        parts.append(f"node={norm['node']}")
    state = norm.get("slurm_state") or norm.get("backend_state")
    if state:
        parts.append(f"state={state}")
    if "attempts" in norm:
        parts.append(f"attempts={norm['attempts']}")
    return " ".join(parts) if parts else None
