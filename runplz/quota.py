"""Opt-in GCE and EC2 quota observations and local reservation accounting.

Quota headroom is not an availability probe. Missing data never grants a slot.
"""

import json
import math
import sqlite3
import subprocess
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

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


def _ec2_pool(candidate):
    family = (candidate.get("machine") or "").partition(".")[0]
    group = {
        "g": "G and VT",
        "p": "P",
        "m": "Standard (A, C, D, H, I, M, R, T, Z)",
    }.get(family[:1])
    if group and candidate.get("provisioning") == "spot":
        return f"All {group} Spot Instance Requests"
    if group and candidate.get("provisioning") == "on_demand":
        return f"Running On-Demand {group} instances"
    return "UNKNOWN_EC2_POOL"


def snapshot(candidate, *, scope=None, alternatives=()):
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
    if provider == "aws" and scope is not None:
        from runplz.inventory import ec2_quota

        targets = (candidate, *alternatives)
        if any(
            (c["provider"], c["project"], c["region"])
            != (scope.provider, scope.account, scope.region)
            or c["zone"] not in scope.zones
            for c in targets
        ):
            raise ValueError("EC2 quota request outside approved scope")
        result["global_quotas"] = {}
        result["regional_quotas"] = ec2_quota(scope, {_ec2_pool(c) for c in targets})
    return result


def _cloud_quota_metric(metric):
    # These dimensions can be absent even on a successful regional read.
    return metric.startswith("LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/") or metric in (
        "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS",
        "GPU_FAMILY:NVIDIA_RTX_PRO_6000",
        "HDB_TOTAL_GB",
        "HDB-TOTAL-GB",
    )


def _requirements(c, data):
    if c["provider"] == "aws":
        from runplz.planning import hardware

        metric = _ec2_pool(c)
        vcpus = hardware("aws", c["machine"], None)["vcpus"]
        if metric == "UNKNOWN_EC2_POOL" or c.get("vcpus") != vcpus:
            vcpus = None
        return {"global_quotas": {}, "regional_quotas": {metric: vcpus}}
    regional = {"INSTANCES": 1}
    global_quotas = {}
    spot = c["provisioning"] in ("spot", "flex_start")
    prefix = "PREEMPTIBLE_" if spot else ""
    machine = (c["machine"] or "").split("-", 1)[0].upper()
    # G2 and A2/A3 consume accelerator quota instead of ordinary vCPU pools.
    if not c["gpu_bundled"]:
        cpu = "CPUS" if spot or machine in ("N1", "E2") else f"{machine}_CPUS"
        regional[prefix + cpu] = c["vcpus"]
        if "CPUS_ALL_REGIONS" in (data.get("global_quotas") or {}):
            global_quotas["CPUS_ALL_REGIONS"] = c["vcpus"]
    if c.get("gpu") and c.get("gpu_count") != 0:
        model = {"A100-40GB": "A100", "A100-80GB": "A100_80GB"}.get(c["gpu"], c["gpu"])
        model = "RTX_PRO_6000" if model == "G4" else model
        metric = f"{prefix}NVIDIA_{model}_GPUS"
        family = f"GPU_FAMILY:NVIDIA_{model}"
        if not spot and (model == "RTX_PRO_6000" or family in (data.get("regional_quotas") or {})):
            metric = family
        regional[metric] = c["gpu_count"]
        if "GPUS_ALL_REGIONS" in (data.get("global_quotas") or {}):
            global_quotas["GPUS_ALL_REGIONS"] = c["gpu_count"]
    if c["local_ssd_gb"] and not c.get("bundled_ssd"):
        regional[f"LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/{machine}"] = c["local_ssd_gb"]
        if spot:
            # One preemptible pool spans all machine families in the region.
            regional["PREEMPTIBLE_LOCAL_SSD_GB"] = c["local_ssd_gb"]
    disk = {
        "hyperdisk-balanced": "HDB-TOTAL-GB"
        if "HDB-TOTAL-GB" in (data.get("regional_quotas") or {})
        else "HDB_TOTAL_GB",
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
    if (
        candidate["provider"] not in ("gcp", "aws")
        or not candidate["region"]
        or not candidate["project"]
    ):
        return {**result, "reason": "unsupported provider or missing placement"}
    if data.get("schema_version") != 1 or any(
        candidate[k] != data.get(k) for k in ("project", "region", "provider")
    ):
        return {**result, "reason": "snapshot scope mismatch"}
    now = time.time() if now is None else now
    if not _valid(stamp) or not 0 <= now - stamp <= max_age:
        return {**result, "reason": "stale or invalid timestamp"}
    unknown = not isinstance(data.get("global_quotas"), dict)
    exhausted = False
    stale_usage = False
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
            evidence = {}
            fresh = True
            if (
                candidate["provider"] == "gcp"
                and scope == "regional_quotas"
                and isinstance(rows, dict)
                and metric not in rows
                and _cloud_quota_metric(metric)
            ):
                evidence["source"] = "cloud_quotas_unobserved"
            if candidate["provider"] == "aws":
                observed = entry.get("usage_observed_at")
                fresh = observed is not None and _valid(observed) and 0 <= now - observed <= max_age
                stale_usage |= observed is not None and not fresh
                evidence.update(usage_observed_at=observed, quota_code=entry.get("code"))
            if (
                fresh
                and limit is not None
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
                    **evidence,
                )
            )
    result["status"] = "exhausted" if exhausted else "unknown" if unknown else "fits"
    if unknown:
        result["reason"] = (
            "stale or invalid usage timestamp"
            if stale_usage
            else "missing quota, usage, permissions or resource size"
        )
    return result


class Reservations:
    """Track pending placements across threads or drivers using one local database.

    Each operation uses a fresh connection so processes do not inherit a shared
    connection. Claims persist until release, including after a driver crash.
    """

    def __init__(self, path=None):
        self._lock = threading.Lock()
        self._pending = {}
        self._path = Path(path).expanduser().resolve() if path is not None else None
        if self._path:
            with self._transaction() as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS runplz_pending_v1 "
                    "(token TEXT PRIMARY KEY, candidate TEXT NOT NULL, created_at REAL NOT NULL)"
                )

    @contextmanager
    def _transaction(self):
        if self._path is None:
            with self._lock:
                yield None
        else:
            with closing(sqlite3.connect(self._path, timeout=10)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                yield db

    def _rows(self, db):
        if db is None:
            return {key: dict(value) for key, value in self._pending.items()}
        rows = db.execute("SELECT token, candidate FROM runplz_pending_v1")
        return {key: json.loads(value) for key, value in rows}

    def pending(self):
        """Return tokens and placement fields for reconciliation by trusted drivers."""
        with self._transaction() as db:
            return self._rows(db)

    def reserve(self, candidate, data, *, max_age=300):
        with self._transaction() as db:
            result = assess(candidate, data, pending=self._rows(db).values(), max_age=max_age)
            if result["status"] == "fits":
                token = uuid.uuid4().hex
                # Don't persist arbitrary plan annotations, arguments or billing data.
                claim = {
                    key: candidate[key]
                    for key in (
                        "provider",
                        "project",
                        "region",
                        "provisioning",
                        "machine",
                        "gpu",
                        "gpu_count",
                        "gpu_bundled",
                        "vcpus",
                        "boot_type",
                        "boot_gb",
                        "local_ssd_gb",
                    )
                }
                if candidate.get("bundled_ssd"):
                    claim["bundled_ssd"] = True
                if db is None:
                    self._pending[token] = claim
                else:
                    db.execute(
                        "INSERT INTO runplz_pending_v1 VALUES (?, ?, ?)",
                        (token, json.dumps(claim, allow_nan=False), time.time()),
                    )
                result["reservation"] = token
            return result

    def release_if_unallocated(self, token, future) -> bool:
        """Release a claim only for a finished call known to have started no worker."""
        from runplz.backends.provisioning import CapacityExhausted

        if not future.done() or future.attempts > 1:
            return False
        if future.cancelled() and any(
            event["allocation"] in ("pending", "allocated", "uncertain")
            for event in future.events()
        ):
            return False
        if not future.cancelled() and not isinstance(future.exception(), CapacityExhausted):
            return False
        self.release(token)
        return True

    def release(self, token):
        """Release once cancelled or observed in a fresh quota snapshot."""
        with self._transaction() as db:
            if db is None:
                self._pending.pop(token, None)
            else:
                db.execute("DELETE FROM runplz_pending_v1 WHERE token = ?", (token,))
