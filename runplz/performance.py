"""Observed callable runtimes for exact, explicitly versioned workloads."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import statistics
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from runplz import hardware
from runplz.accelerators import Device
from runplz.monitor import label

__all__ = ["Workload", "cpu_target", "record", "compare", "estimate", "observe"]

_WINDOW = 30 * 86400
_MIN_SAMPLES = 3
_KEEP = 51


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Workload:
    """A versioned comparison group. Only equal batch sizes share observations."""

    key: str
    units: int = 1
    unit: str = "job"

    def __post_init__(self):
        if (
            not label(self.key)
            or not label(self.unit)
            or type(self.units) is not int
            or not 1 <= self.units < 2**63
        ):
            raise ValueError("Supply a workload key, unit name and positive integer unit count")


def _path():
    return (
        Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        / "runplz"
        / "performance.sqlite"
    )


def _group(workload):
    return json.dumps([workload.key, workload.unit, workload.units])


def cpu_target(logical_cpus: int, architecture: str) -> Device:
    """Describe one CPU worker by the actual logical CPU count and ISA."""
    if not isinstance(architecture, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", architecture
    ):
        raise ValueError("A CPU target needs an architecture")
    arch = architecture.lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    return Device(arch, "cpu", count=logical_cpus, kind="cpu")


def _target(device, backend, machine):
    name = device.model or device.name
    if not label(backend) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 +()._:\[\]-]{0,95}", name):
        raise ValueError("Expected a model and backend identifier")
    if device.kind == "cpu" or device.runtime == "cpu":
        if device.kind != device.runtime or not label(machine):
            raise ValueError("CPU history requires a machine, CPU kind and CPU runtime")
        arch = cpu_target(device.count, name).name
        return dict(
            backend=backend,
            machine=machine,
            model=arch,
            kind="cpu",
            runtime="cpu",
            count=device.count,
            logical_cpus=device.count,
            architecture=arch,
        )
    return dict(
        backend=backend,
        machine=label(machine),
        model=name,
        kind=device.kind,
        runtime=device.runtime,
        count=device.count,
    )


def record(
    workload: Workload,
    device: Device,
    seconds: float,
    *,
    backend: str,
    sample_id: str,
    machine: str | None = None,
    observed_at: float | None = None,
) -> bool:
    """Add one trusted successful benchmark. Returns False on a duplicate sample."""
    now = time.time()
    stamp = now if observed_at is None else observed_at
    if not label(sample_id) or not _positive(seconds) or not _positive(stamp) or stamp > now:
        raise ValueError("Expected a unique sample ID, valid timestamp and positive duration")
    target = json.dumps(_target(device, backend, machine))
    key = _group(workload)
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS measurements_v1 (
            workload TEXT, target TEXT, sample TEXT, stamp REAL, seconds REAL,
            PRIMARY KEY(workload,sample))""")
        db.execute("CREATE INDEX IF NOT EXISTS by_target ON measurements_v1(workload,target,stamp)")
        added = db.execute(
            "INSERT OR IGNORE INTO measurements_v1 VALUES(?,?,?,?,?)",
            (key, target, sample_id, stamp, seconds),
        ).rowcount
        if added:
            db.execute(
                """DELETE FROM measurements_v1 WHERE rowid IN (
                SELECT rowid FROM measurements_v1 WHERE workload=? AND target=?
                ORDER BY stamp DESC,rowid DESC LIMIT -1 OFFSET ?)""",
                (key, target, _KEEP),
            )
    return bool(added)


def _summary(workload, target, rows):
    result = dict(
        **target,
        workload=workload.key,
        status="unknown",
        samples=len(rows),
        unit=workload.unit,
        units=workload.units,
        median_seconds=None,
        duration_seconds=None,
        units_per_second=None,
        observed_at=rows[0][0] if rows else None,
    )
    if rows:
        result["status"] = "limited"
    if len(rows) >= _MIN_SAMPLES:
        values = [t for _, t in rows]
        median = statistics.median(values)
        result.update(
            status="estimated",
            median_seconds=median,
            duration_seconds=[min(values), max(values)],
            units_per_second=workload.units / median,
        )
    return result


def compare(workload: Workload, *, now=None) -> list[dict]:
    """Compare fresh observations, with limited evidence after measured targets."""
    path = _path()
    if not path.is_file():
        return []
    now = time.time() if now is None else now
    groups = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        rows = db.execute(
            """SELECT target,stamp,seconds FROM measurements_v1
            WHERE workload=? AND stamp BETWEEN ? AND ? ORDER BY stamp DESC""",
            (_group(workload), now - _WINDOW, now),
        )
        for target, stamp, seconds in rows:
            if _positive(stamp) and _positive(seconds):
                groups.setdefault(target, []).append((stamp, seconds))
    reports = [
        _summary(workload, json.loads(target), samples) for target, samples in groups.items()
    ]
    return sorted(reports, key=lambda row: row["median_seconds"] or math.inf)


def estimate(
    workload: Workload, device: Device, *, backend: str, machine: str | None = None, reports=None
) -> dict:
    """Look up a matching target. Never extrapolate across device counts or models."""
    target = _target(device, backend, machine)
    now = time.time()
    for row in compare(workload, now=now) if reports is None else reports:
        if not 0 <= now - row["observed_at"] <= _WINDOW:
            continue
        if (row.get("workload"), row.get("unit"), row.get("units")) != (
            workload.key,
            workload.unit,
            workload.units,
        ):
            continue
        if all(row.get(k) == v for k, v in target.items()):
            return row
    return _summary(workload, target, [])


def observe(workload: Workload, execution, metrics, *, expected_count=None) -> str:
    """Accept only a successful first attempt and its own homogeneous worker evidence."""
    if (
        execution.get("state") != "succeeded"
        or execution.get("attempt") != 1
        or not execution.get("invocation_id")
        or metrics.get("performance_id") != execution["invocation_id"]
        or metrics.get("backend_state") != "succeeded"
        or metrics.get("exit_code") != 0
    ):
        return "skipped"
    try:
        report = metrics.get("hardware", {})
        found = hardware.devices(report)
        backend = execution["backend"]
        machine = execution.get("machine")
        if not found and not execution.get("gpu") and expected_count in (None, 0):
            if not machine or execution.get("gpu_count") not in (None, 0):
                return "ambiguous"
            device = cpu_target(report["logical_cpus"], report["architecture"])
            if execution.get("vcpus") not in (None, device.count):
                return "mismatch"
        else:
            if expected_count == 0:
                return "ambiguous"
            if backend not in ("aws", "gcp"):
                machine = None
            if (
                len(found) != 1
                or report["probes"].get(found[0].runtime) != "observed"
                or "partial" in report["probes"].values()
            ):
                return "ambiguous"
            device = found[0]
            if device.model is not None:
                return "ambiguous"
            if any(
                count is not None and count != device.count
                for count in (expected_count, execution.get("gpu_count"))
            ):
                return "mismatch"
            if execution.get("gpu") and execution["gpu"] != device.name:
                return "mismatch"
            if backend in ("aws", "gcp") and not (machine and execution.get("gpu")):
                return "ambiguous"
        added = record(
            workload,
            device,
            metrics["callable_seconds"],
            backend=backend,
            sample_id=execution["invocation_id"],
            machine=machine,
        )
        return "recorded" if added else "duplicate"
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError, sqlite3.Error):
        return "unavailable"
