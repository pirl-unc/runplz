"""Per-invocation placement and list-price estimates. No implicit provider calls."""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import date

from runplz.app import DEFAULT_MAP_MAX_CONCURRENCY
from runplz.backends import provisioning as prov
from runplz.prices import SOURCES, list_prices
from runplz.storage.planning import plan_transfers, preflight_plan
from runplz.storage.runtime import function_local_nvme_gb

__all__ = ["plan_worker", "plan_call", "summarize_plans", "placements_for", "hardware"]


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


def _modal_placements(fn, placement, base):
    from runplz.backends.modal import memory_mib_for

    # The Modal cpu= argument is in physical cores. The scheduler can grant
    # more CPU and memory than these billed request floors.
    base.update(
        provisioning="on_demand",
        vcpus=2 * max(0.125, _number(fn.min_cpu or 0)),
        memory_gb=max(128, memory_mib_for(fn) or 0) / 1024,
        gpu_bundled=False,
    )
    if placement is None:
        return [dict(base, gpu_count=0)]
    candidates = []
    for spec in prov.gpu_candidates(placement):
        model, sep, count = spec.upper().partition(":")
        if sep and (not count.isdecimal() or int(count) < 1):
            raise ValueError(f"Invalid Modal GPU count in {spec!r}")
        model = {"A100": "A100-40GB", "H100!": "H100"}.get(model, model)
        candidates.append(dict(base, gpu=model, gpu_count=int(count) if sep else 1))
    return candidates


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
    if backend == "modal" and "error" not in worker:
        return _modal_placements(fn, worker["placement"], base)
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


def _estimate(candidate, transfers, prices, duration, supplied):
    reasons = []
    modal = candidate["provider"] == "modal"
    # "default" selects a rate card, never a location for data transfers.
    region = "default" if modal else candidate["region"]
    key = "/".join(
        (candidate["provider"], region or "unknown", candidate["provisioning"] or "unknown")
    )
    rates = prices.get("rates", {}).get(key, {}) if region else {}
    as_of = rates.get("as_of", prices["as_of"])
    if "as_of" in rates:
        date.fromisoformat(str(as_of))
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
        return _number(price) * units * (3600 if modal else 1)

    if modal:
        gpus = rates.get("gpu_second", {})
        model = candidate["gpu"]
        if model == "A10" and model not in gpus:
            model = "A10G"
        hourly = {
            "cpu": rate("CPU", rates.get("vcpu_second"), candidate["vcpus"]),
            "memory": rate("memory", rates.get("memory_gib_second"), candidate["memory_gb"]),
            "accelerators": rate("GPU", gpus.get(model), candidate["gpu_count"]),
        }
        available = None not in hourly.values()
    else:
        hourly = {
            "machine": rate("machine", rates.get("machines", {}).get(candidate["machine"]), 1),
            "accelerators": rate(
                "GPU",
                rates.get("gpus", {}).get(candidate["gpu"]),
                0 if candidate["gpu_bundled"] else candidate["gpu_count"],
            ),
            "boot": rate(
                "boot disk",
                rates.get("boot_gb", {}).get(candidate["boot_type"]),
                candidate["boot_gb"],
            ),
            "scratch": rate(
                "local SSD",
                rates.get("local_ssd_gb"),
                0 if candidate.get("bundled_ssd") else candidate["local_ssd_gb"],
            ),
        }
        available = hourly["machine"] is not None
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
    urls = []
    if not supplied and rates:
        urls = [rates["source_url"]] if modal else list(SOURCES)
    return dict(
        kind="list_price",
        currency="USD",
        as_of=as_of,
        rate_key=key,
        rate_available=available,
        rate_source="supplied" if supplied else "bundled",
        rate_urls=urls,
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


def _shard_summary(candidates, n_shards, max_concurrency, reuse=None):
    slots = 1
    if reuse:
        slots = reuse.calls_per_worker
        max_concurrency = min(max_concurrency, reuse.max_workers * slots)
    full, tail = divmod(n_shards, max_concurrency)
    # Assume cold workers in each wave. Compute is billed per VM, but
    # transfers are still per call, including in a partially filled wave.
    allocations = full * ((max_concurrency + slots - 1) // slots) + (tail + slots - 1) // slots
    batches = full + bool(tail)

    def bounds(field, multiplier):
        # Placements are alternatives. An unpriced fallback prevents a
        # spending bound even when the preferred placement has a price.
        values = [item["estimate"][field] for item in candidates]
        if None in values:
            return None
        if field == "transfer_usd":
            return [min(values) * multiplier, max(values) * multiplier]
        return [
            min(v[0] for v in values) * multiplier,
            max(v[1] for v in values) * multiplier,
        ]

    compute = bounds("allocation_usd", allocations)
    transfer = bounds("transfer_usd", n_shards)
    total = None
    if compute is not None and transfer is not None:
        total = [compute[i] + transfer[i] for i in (0, 1)]
    return dict(
        n_shards=n_shards,
        max_concurrency=max_concurrency,
        batches=batches,
        allocation_usd=compute,
        transfer_usd=transfer,
        total_usd=total if slots > 1 else bounds("total_usd", n_shards),
        wall_seconds=bounds("duration_seconds", batches),
    )


def summarize_plans(waves):
    """Sum successive waves of plan_call results. Group parallel plans in a list or tuple.

    For example, [a, [b, c]] runs a first, then b and c concurrently. Costs
    add across all plans. Each wave takes as long as its slowest branch.
    Unknown intervals stay unknown independently of the other components.
    """
    groups = []
    for wave in waves:
        group = wave if isinstance(wave, (list, tuple)) else [wave]
        if not group:
            raise ValueError("Each wave must contain at least one plan")
        groups.append(group)
    if not groups:
        raise ValueError("Supply at least one wave")

    def combine(field, within_wave=sum):
        total = [0, 0]
        for group in groups:
            bounds = [plan["summary"][field] for plan in group]
            if None in bounds:
                return None
            for i in (0, 1):
                total[i] += within_wave(pair[i] for pair in bounds)
        return total

    return dict(
        ok=all(plan["ok"] for group in groups for plan in group),
        n_waves=len(groups),
        n_shards=sum(plan["summary"]["n_shards"] for group in groups for plan in group),
        allocation_usd=combine("allocation_usd"),
        transfer_usd=combine("transfer_usd"),
        total_usd=combine("total_usd"),
        wall_seconds=combine("wall_seconds", max),
    )


def plan_worker(fn, backend=None, *, detach=None, worker_lifetime_seconds=None):
    """Describe the effective VM, including active pool sizing and deadlines.

    Invalid placements raise immediately. Use Function.plan for a report
    that also includes blocked placements, costs and transfers.
    """
    selected = backend or fn.app._backend
    if not selected:
        raise ValueError("Specify a backend or bind the app before planning.")
    return _placement(fn, selected, detach, worker_lifetime_seconds, None, strict=True)[1]


def _placement(fn, backend, detach, worker_lifetime_seconds, reuse, *, strict):
    from runplz.backends import registry
    from runplz.backends.worker_plan import plan_worker as describe_worker

    binding = fn.app._backend_kwargs if backend == fn.app._backend else {}
    if detach is None:
        detach = binding.get("detach")
    bound = binding.get("worker_lifetime_seconds")
    if worker_lifetime_seconds is None:
        worker_lifetime_seconds = bound
    if reuse is None and fn.app.worker_pool:
        reuse = fn.app.worker_pool.policy
    if reuse and backend == "gcp":
        worker_lifetime_seconds = min(
            v for v in (worker_lifetime_seconds, bound, reuse.lifetime_seconds) if v is not None
        )
    worker: dict
    try:
        if reuse and not registry.get(backend).supports_reuse:
            raise ValueError(f"{backend} does not support scoped worker reuse")
        if reuse:
            if backend == "brev" and binding.get("instance") is not None:
                raise ValueError("Brev worker pools create their own VMs. Omit instance=.")
            fn = reuse.placement_function(fn)
        worker = describe_worker(
            fn, backend, detach=detach, worker_lifetime_seconds=worker_lifetime_seconds
        )
        if reuse:
            reuse.validate(backend, fn.app.resolve_config(backend, fn), worker["detached"])
            if backend == "brev":
                worker["on_finish"] = "delete"  # ephemeral Brev VM
            if backend == "gcp" and reuse.preserve_on_error:
                worker["lifetime"].update(
                    termination_action="STOP",
                    storage="Preserve boot disk on deadline. Local SSD is discarded.",
                )
    except (ValueError, prov.CloudCliError) as exc:
        if strict:
            raise
        worker = {"backend": backend, "error": str(exc)}
    worker["reuse_supported"] = registry.get(backend).supports_reuse
    worker["reuse"] = (
        reuse.describe(on_finish=worker.get("on_finish"), backend=backend) if reuse else None
    )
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
            if strict:
                raise
            worker["error"] = str(exc)
    return fn, worker, candidates, reuse


def plan_call(
    fn,
    backend,
    *,
    duration_seconds=None,
    n_shards=1,
    max_concurrency=None,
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
    """Return the same JSON-compatible object as runplz plan --json.

    Candidates describe one VM for a pool, or one shard otherwise.
    The summary covers all shards, using
    the Function.map concurrency default when no limit is supplied.
    """
    if not backend:
        raise ValueError("Bind the app or specify a backend.")
    if max_concurrency is None:
        max_concurrency = DEFAULT_MAP_MAX_CONCURRENCY
    for name, value in (("n_shards", n_shards), ("max_concurrency", max_concurrency)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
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
    fn, worker, candidates, reuse = _placement(
        fn, backend, detach, worker_lifetime_seconds, reuse, strict=False
    )
    devices = {d["name"]: d for d in worker.get("devices", ())}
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
        estimate = _estimate(item, by_zone[zone].transfers, prices, duration, supplied)
        if workload is not None:
            estimate["duration_source"] = (
                "explicit" if duration_seconds else "history" if duration else "unknown"
            )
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
        "summary": _shard_summary(candidates, n_shards, max_concurrency, reuse),
    }
