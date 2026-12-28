"""Per-invocation placement and list-price estimates. No implicit provider calls."""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import date

from runplz.backends import provisioning as prov
from runplz.prices import SOURCES, list_prices
from runplz.storage.planning import plan_transfers, preflight_plan
from runplz.storage.runtime import function_local_nvme_gb

__all__ = ["plan_call", "placements_for", "hardware"]


def hardware(backend, machine, accelerator):
    from runplz.backends import gcp

    table = prov.GCP_GPUS if backend == "gcp" else prov.AWS_GPUS
    cpu = prov.GCP_CPU_SHAPES if backend == "gcp" else prov.AWS_CPU_SHAPES
    gpu = gcp.placement_gpu(machine, accelerator) if backend == "gcp" else None
    count = int(accelerator.rsplit("=", 1)[1]) if accelerator else None
    shape = next((item for item in cpu if item.name == machine), None)
    pinned = (prov.GCP_PINNED_CPU if backend == "gcp" else prov.AWS_PINNED_CPU).get(machine)
    shape = pinned or shape
    for label, entry in table.items():
        if entry.attached and label != gpu:
            continue
        match = next((s for s in entry.offerings if s.name == machine), None)
        if match:
            shape = match
            if not entry.attached:
                gpu, count = label, shape.gpus
            break
    cores = shape.vcpus if shape else None
    memory = shape.memory_gb if shape else None
    if backend == "gcp" and re.fullmatch("n1-highmem-(2|4|8|16|32|64|96)", machine):
        cores = int(machine.rsplit("-", 1)[1])
        memory = 6.5 * cores
    result = dict(
        vcpus=cores,
        memory_gb=memory,
        gpu=gpu,
        gpu_count=count if count is not None else (0 if shape else None),
        gpu_bundled=bool(gpu and not accelerator),
        gpu_memory_gb=table[gpu].vram_gb if gpu in table else None,
    )
    if shape and not gpu and not count:
        # The current CPU catalogs contain only x86_64 VM shapes.
        result["architecture"] = "x86_64"
    if pinned and backend == "gcp":
        result["bundled_nvme_gb"] = pinned.bundled_nvme_gb
    return result


def placements_for(fn, worker):
    """Expand the backend's actual ordered selection, including disk rounding."""
    from runplz.backends import aws

    backend = worker["backend"]
    cfg = fn.app.resolve_config(backend, fn)
    requested = function_local_nvme_gb(fn)
    base = dict(
        provider=backend,
        region=None,
        zone=None,
        machine=None,
        provisioning=None,
        boot_gb=None,
        boot_type=None,
        scratch_gb=requested,
        local_ssd_gb=None,
        vcpus=None,
        memory_gb=None,
        gpu=None,
        gpu_count=None,
        gpu_bundled=None,
        selection="delegated",
        project=None,
    )
    if cfg is None or backend not in ("aws", "gcp") or "error" in worker:
        return [base]
    base.update(provisioning="spot" if cfg.spot else "on_demand", selection="provisional")
    if backend == "aws":
        base.update(
            region=cfg.region,
            project=cfg.placement.scope.account if cfg.placement else None,
            zone=cfg.placement.zone if cfg.placement else None,
            zone_id=cfg.placement.zone_id if cfg.placement else None,
            subnet_id=cfg.subnet_id,
            survives_launcher_loss=worker["lifetime"]["survives_launcher_loss"],
            boot_type="gp3" if not cfg.ami else None,
            boot_gb=None if cfg.ami else aws.root_volume_gb(cfg, fn),
            local_ssd_gb=0,
        )
        return [{**base, "machine": m, **hardware(backend, m, None)} for m in worker["placement"]]
    boot = cfg.boot_disk_gb or fn.min_disk
    base.update(
        project=cfg.project,
        boot_type=cfg.boot_disk_type or "default",
        boot_gb=int(boot) if boot else None,
        worker_lifetime_seconds=worker["lifetime"]["worker_lifetime_seconds"],
        termination_action=worker["lifetime"]["termination_action"],
    )
    return [
        {
            **base,
            **item,
            "region": item["zone"][:-2]
            if re.fullmatch(r"[a-z][a-z0-9-]*[0-9]-[a-z]", item["zone"])
            else None,
            **hardware(backend, item["machine"], item["accelerator"]),
        }
        for item in worker["placement"]
    ]


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Expected a finite nonnegative rate or duration, got {value!r}")
    return value


def _estimate(candidate, transfers, prices, duration):
    reasons = []
    region = candidate["region"]
    key = "/".join(
        (candidate["provider"], region or "unknown", candidate["provisioning"] or "unknown")
    )
    rates = prices.get("rates", {}).get(key, {}) if region else {}
    if not region:
        reasons.append("Unknown worker region")
    if not rates:
        reasons.append("Missing dated rates for " + key)

    def rate(component, price, units):
        if units == 0:
            return 0
        if price is None or units is None:
            reasons.append(f"Unknown {component} rate or quantity")
            return None
        return _number(price) * units

    hourly = {
        "machine": rate("machine", rates.get("machines", {}).get(candidate["machine"]), 1),
        "accelerators": rate(
            "GPU",
            rates.get("gpus", {}).get(candidate["gpu"]),
            0 if candidate["gpu_bundled"] else candidate["gpu_count"],
        ),
        "boot": rate(
            "boot disk", rates.get("boot_gb", {}).get(candidate["boot_type"]), candidate["boot_gb"]
        ),
        "scratch": rate(
            "local SSD",
            rates.get("local_ssd_gb"),
            0 if candidate.get("bundled_ssd") else candidate["local_ssd_gb"],
        ),
    }
    startup = rates.get("startup_seconds")
    minimum = rates.get("minimum_seconds")
    quantum = rates.get("rounding_seconds")
    billable = compute = None
    if duration is None:
        reasons.append("No predicted duration supplied")
    elif None in (startup, minimum, quantum):
        reasons.append("Unknown startup or billing rules")
    else:
        if not _number(quantum):
            raise ValueError("rounding_seconds must be positive")
        billable = [
            math.ceil(max(_number(minimum), t + _number(startup)) / quantum) * quantum
            for t in duration
        ]
        if None not in hourly.values():
            compute = [sum(hourly.values()) * seconds / 3600 for seconds in billable]

    transfer = 0.0
    for t in transfers:
        if t.cost_class in ("none", "local_io") or t.estimated_bytes == 0:
            continue
        price = rates.get("transfer_per_gib", {}).get(t.cost_class)
        if t.cost_class == "unknown" or price is None or t.estimated_bytes is None or t.blocked:
            reasons.append("Unknown transfer cost for " + t.target_path)
            transfer = None
            break
        transfer += _number(price) * t.estimated_bytes / (2**30)
    return dict(
        kind="list_price",
        currency="USD",
        as_of=prices.get("as_of"),
        rate_key=key,
        reference_only=rates.get("reference_only", False),
        hourly_usd=hourly,
        duration_seconds=duration,
        startup_seconds=startup,
        minimum_seconds=minimum,
        rounding_seconds=quantum,
        billable_seconds=billable,
        allocation_usd=compute,
        transfer_usd=transfer,
        total_usd=[n + transfer for n in compute]
        if compute is not None and transfer is not None
        else None,
        unknowns=reasons,
    )


def plan_call(
    fn,
    backend,
    *,
    duration_seconds=None,
    prices=None,
    detach=None,
    worker_lifetime_seconds=None,
    preflight=False,
    write_probe=False,
    reuse=None,
    quota_snapshot=None,
    live_quota=False,
    quota_max_age=300,
    **transfer_options,
):
    """Return the same JSON-compatible object as runplz plan --json."""
    if not backend:
        raise ValueError("Bind the app or specify a backend.")
    supplied = prices is not None
    if prices is None:
        prices = list_prices()
    else:
        if not isinstance(prices, dict) or not isinstance(prices.get("rates"), dict):
            raise ValueError("Expected dated prices with a rates mapping")
        date.fromisoformat(str(prices.get("as_of")))
    if duration_seconds is not None:
        if not isinstance(duration_seconds, (tuple, list)):
            duration_seconds = [duration_seconds, duration_seconds]
        duration_seconds = list(map(_number, duration_seconds))
        if len(duration_seconds) != 2 or duration_seconds[0] > duration_seconds[1]:
            raise ValueError("Use an ordered duration range in seconds.")
    from runplz.backends import registry

    if reuse is None and fn.app.worker_pool:
        reuse = fn.app.worker_pool.policy
    if reuse:
        bound = (
            fn.app._backend_kwargs.get("worker_lifetime_seconds")
            if backend == fn.app._backend
            else None
        )
        worker_lifetime_seconds = min(
            v for v in (worker_lifetime_seconds, bound, reuse.lifetime_seconds) if v is not None
        )
    worker: dict
    try:
        if reuse and not registry.get(backend).supports_reuse:
            raise ValueError(f"{backend} does not support scoped worker reuse")
        worker = fn.worker_plan(
            backend, detach=detach, worker_lifetime_seconds=worker_lifetime_seconds
        )
        if reuse:
            reuse.validate(backend, fn.app.resolve_config(backend, fn), worker["detached"])
            if reuse.preserve_on_error:
                worker["lifetime"].update(
                    termination_action="STOP",
                    storage="Preserve boot disk on deadline. Local SSD is discarded.",
                )
    except (ValueError, prov.CloudCliError) as exc:
        worker = {"backend": backend, "error": str(exc)}
    worker["reuse_supported"] = registry.get(backend).supports_reuse
    worker["reuse"] = reuse.describe(on_finish=worker.get("on_finish")) if reuse else None
    candidates = placements_for(fn, worker)
    devices = {d["name"]: d for d in worker.get("devices", ())}
    for candidate in candidates:
        if candidate["gpu"] in devices:
            candidate["device"] = devices[candidate["gpu"]]
        elif backend == "slurm" and devices:
            candidate["device"] = next(iter(devices.values()))
    if reuse and "error" not in worker:
        try:
            reuse.validate_candidates(fn, candidates)
        except ValueError as exc:
            worker["error"] = str(exc)
    workload = getattr(fn, "workload", None)
    if workload is not None:
        from runplz import performance
        from runplz.accelerators import Device

        try:
            reports = performance.compare(workload)
        except (OSError, sqlite3.Error, ValueError, TypeError):
            reports = []
            worker["performance_error"] = "unavailable history"
        if backend == "modal" and devices:
            worker["performance"] = [
                performance.estimate(workload, Device(**spec), backend=backend, reports=reports)
                for spec in devices.values()
            ]
        cpu_only = not (fn.gpu or fn.min_gpu_memory or fn.accelerator)
        for item in candidates:
            spec = item.get("device")
            if spec and backend == "slurm":
                device = Device(**{**spec, "count": fn.accelerator.count})
            elif cpu_only and item.get("architecture") and item["gpu_count"] == 0:
                device = performance.cpu_target(item["vcpus"], item["architecture"])
            elif not cpu_only and item.get("gpu") and item.get("gpu_count"):
                device = Device(item["gpu"], "cuda", count=item["gpu_count"])
            else:
                item["performance"] = {"status": "unknown", "reason": "no single known device"}
                continue
            item["performance"] = performance.estimate(
                workload, device, backend=backend, machine=item["machine"], reports=reports
            )
    first = candidates[0]
    # A function can try many accelerator models per zone. Only the
    # location changes transfer locality. Avoid repeating large manifests.
    by_zone = {}
    for item in candidates:
        zone = item["zone"]
        if zone not in by_zone:
            by_zone[zone] = plan_transfers(
                backend,
                dict(fn.volumes or {}),
                fn_name=fn.name,
                outputs=fn.outputs,
                worker_region=item["region"],
                worker_zone=zone,
                **transfer_options,
            )
        duration = duration_seconds
        if workload is not None and duration is None:
            duration = item["performance"].get("duration_seconds")
        estimate = _estimate(item, by_zone[zone].transfers, prices, duration)
        if workload is not None:
            estimate["duration_source"] = (
                "explicit" if duration_seconds else "history" if duration else "unknown"
            )
        estimate["rate_source"] = "supplied" if supplied else "bundled"
        estimate["rate_available"] = estimate["hourly_usd"]["machine"] is not None
        estimate["rate_urls"] = [] if supplied else list(SOURCES)
        item["estimate"] = estimate
    plan = by_zone[first["zone"]]
    if preflight:
        plan = preflight_plan(
            plan,
            write_probe=write_probe,
            composite_parts=(fn.env or {}).get("RUNPLZ_GCS_COMPOSITE_PARTS"),
        )
    if live_quota or quota_snapshot is not None:
        from runplz.quota import assess, snapshot

        if live_quota and quota_snapshot is not None:
            raise ValueError("Choose a snapshot or an explicit live read")
        if live_quota and backend == "aws" and first.get("project"):
            scope = fn.app.resolve_config(backend, fn).placement.scope
            data = snapshot(first, scope=scope, alternatives=candidates[1:])
        else:
            data = snapshot(first) if live_quota else quota_snapshot
        for item in candidates:
            item["quota"] = assess(item, data, max_age=quota_max_age)
    return {
        **plan.to_dict(),
        "ok": plan.ok
        and "error" not in worker
        and all(
            c.get("readiness", {}).get("status") in (None, "not_required", "ready")
            for c in candidates
        ),
        "worker": worker,
        "candidates": candidates,
    }
