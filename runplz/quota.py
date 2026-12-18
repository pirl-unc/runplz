"""Opt-in GCE quota observations and process-local reservation accounting.

Quota headroom is not an availability probe. Missing data never grants a slot.
"""

import json
import math
import subprocess
import threading
import time
import uuid

__all__ = ["snapshot", "assess", "Reservations"]


def _read(project, *route):
    try:
        result = subprocess.run(
            [
                "gcloud",
                "compute",
                *route,
                "--project=" + project,
                "--format=json(quotas)",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        rows = json.loads(result.stdout)["quotas"]
        return {r["metric"]: {"limit": r["limit"], "usage": r["usage"]} for r in rows}
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return None


def snapshot(candidate):
    """Explicit live read. Share this result across candidates in the same project and region."""
    provider, project, region = (candidate[k] for k in ("provider", "project", "region"))
    result = dict(
        schema_version=1,
        provider=provider,
        project=project,
        region=region,
        observed_at=time.time(),
        global_quotas=None,
        regional_quotas=None,
    )
    if provider == "gcp" and project and region:
        result["global_quotas"] = _read(project, "project-info", "describe")
        result["regional_quotas"] = _read(project, "regions", "describe", region)
    return result


def _requirements(c, data):
    regional = {"INSTANCES": 1}
    global_quotas = {}
    spot = c["provisioning"] == "spot"
    prefix = "PREEMPTIBLE_" if spot else ""
    machine = (c["machine"] or "").split("-", 1)[0].upper()
    # G2 and A2/A3 consume accelerator quota instead of ordinary vCPU pools.
    if not c["gpu_bundled"]:
        cpu = "CPUS" if spot or machine in ("N1", "E2") else f"{machine}_CPUS"
        regional[prefix + cpu] = c["vcpus"]
        if "CPUS_ALL_REGIONS" in (data.get("global_quotas") or {}):
            global_quotas["CPUS_ALL_REGIONS"] = c["vcpus"]
    if c["gpu_count"] != 0:
        model = {"A100-40GB": "A100", "A100-80GB": "A100_80GB"}.get(c["gpu"], c["gpu"])
        regional[f"{prefix}NVIDIA_{model}_GPUS"] = c["gpu_count"]
        if "GPUS_ALL_REGIONS" in (data.get("global_quotas") or {}):
            global_quotas["GPUS_ALL_REGIONS"] = c["gpu_count"]
    if c["local_ssd_gb"]:
        regional[f"LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/{machine}"] = c["local_ssd_gb"]
    disk = {
        "pd-standard": "DISKS_TOTAL_GB",
        "pd-balanced": "SSD_TOTAL_GB",
        "pd-ssd": "SSD_TOTAL_GB",
    }.get(c["boot_type"])
    regional[disk or "BOOT_DISK_UNKNOWN"] = c["boot_gb"]
    return {"global_quotas": global_quotas, "regional_quotas": regional}


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def assess(candidate, data, *, pending=(), max_age=300, now=None):
    """Compare one request with a snapshot. Pending entries are unreflected placements."""
    if not _valid(max_age):
        raise ValueError("quota max_age must be finite and nonnegative")
    key = {k: candidate[k] for k in ("provider", "project", "region", "gpu", "provisioning")}
    stamp = data.get("observed_at")
    result: dict = dict(
        **key, observed_at=stamp, status="unknown", availability="unknown", checks=[]
    )
    if candidate["provider"] != "gcp" or not candidate["region"] or not candidate["project"]:
        return {**result, "reason": "unsupported provider or missing placement"}
    if data.get("schema_version") != 1 or any(
        candidate[k] != data.get(k) for k in ("project", "region", "provider")
    ):
        return {**result, "reason": "snapshot scope mismatch"}
    if not _valid(stamp) or not 0 <= (time.time() if now is None else now) - stamp <= max_age:
        return {**result, "reason": "stale or invalid timestamp"}
    unknown = not isinstance(data.get("global_quotas"), dict)
    exhausted = False
    others = [
        (p["region"], _requirements(p, data))
        for p in pending
        if p["project"] == key["project"] and p["provider"] == key["provider"]
    ]
    for scope, requests in _requirements(candidate, data).items():
        rows = data.get(scope)
        for metric, count in requests.items():
            entry = rows.get(metric) if isinstance(rows, dict) else None
            entry = entry if isinstance(entry, dict) else {}
            limit, usage = entry.get("limit"), entry.get("usage")
            amounts = [
                r[scope].get(metric, 0)
                for region, r in others
                if scope == "global_quotas" or region == key["region"]
            ]
            reserved = sum(amounts) if all(_valid(v) for v in amounts) else None
            headroom = None
            if (
                limit is not None
                and usage is not None
                and reserved is not None
                and all(_valid(v) for v in (limit, usage, count, reserved))
            ):
                headroom = max(0, limit - usage - reserved)
                exhausted |= count > headroom
            else:
                unknown = True
            result["checks"].append(
                dict(
                    scope=scope,
                    metric=metric,
                    requested=count,
                    limit=limit,
                    usage=usage,
                    pending=reserved,
                    headroom=headroom,
                )
            )
    result["status"] = "exhausted" if exhausted else "unknown" if unknown else "fits"
    if unknown:
        result["reason"] = "missing quota, usage, permissions or resource size"
    return result


class Reservations:
    """Atomically account for caller-selected candidates in one driver process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = {}

    def reserve(self, candidate, data, *, max_age=300):
        with self._lock:
            result = assess(candidate, data, pending=self._pending.values(), max_age=max_age)
            if result["status"] == "fits":
                token = uuid.uuid4().hex
                self._pending[token] = dict(candidate)
                result["reservation"] = token
            return result

    def release(self, token):
        """Release once cancelled or observed in the next snapshot's usage."""
        with self._lock:
            self._pending.pop(token, None)
