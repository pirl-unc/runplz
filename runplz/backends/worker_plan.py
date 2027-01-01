"""Offline worker policy. Task timeouts are distinct from resource expiry."""

from runplz import accelerators
from runplz.backends import provisioning, registry


def _lifetime(backend, cfg, function, detached, requested):
    if requested is not None and backend != "gcp":
        raise ValueError(f"{backend} cannot guarantee a worker lifetime after launcher loss")

    runtime = getattr(cfg, "max_runtime_seconds", None)
    result = {
        "worker_lifetime_seconds": None,
        "worker_bound_supported": backend == "gcp" and cfg is not None and cfg.on_finish != "leave",
        "survives_launcher_loss": False,
        "enforcer": "none",
        "clock_start": None,
        "resource": "no worker expiry",
        "storage": "no provider cleanup guaranteed",
        "termination_action": None,
        "execution_timeout_seconds": runtime,
    }
    if backend == "gcp" and cfg is not None:
        from runplz.backends.gcp import worker_deadline

        limit, action = worker_deadline(cfg, detached, requested)
        if detached:
            result["execution_timeout_seconds"] = None
        if limit is not None:
            result.update(
                worker_lifetime_seconds=limit,
                survives_launcher_loss=True,
                enforcer="Compute Engine",
                clock_start="each transition to RUNNING, including setup",
                resource="new GCE VM",
                termination_action=action,
                storage=(
                    "auto-delete disks removed"
                    if action == "DELETE"
                    else "persistent disks retained and billable, local SSD discarded"
                ),
            )
            return result
    if backend in ("gcp", "aws") and cfg is None:
        if requested is not None:
            raise ValueError("GcpConfig required for a worker lifetime")
        result.update(enforcer="unknown (missing configuration)", survives_launcher_loss=None)
    elif backend == "slurm":
        result.update(
            enforcer="Slurm scheduler",
            clock_start="allocation start",
            resource="job allocation only",
            execution_timeout_seconds=max(60, function.timeout),
            storage="site policy",
            survives_launcher_loss=True,
        )
    elif backend == "modal":
        result.update(
            enforcer="Modal",
            clock_start="function execution",
            resource="function invocation only",
            execution_timeout_seconds=function.timeout,
            storage="volume policy",
            survives_launcher_loss=True,
        )
    elif backend in ("cloudflare", "colab"):
        result.update(
            enforcer="backend execution timeout",
            clock_start="command execution",
            resource="command only",
            execution_timeout_seconds=runtime or function.timeout,
            survives_launcher_loss=None,
            storage="backend policy",
        )
    elif backend == "local":
        result.update(storage="user-owned host directory")
    elif runtime is not None:
        result.update(
            enforcer="launcher",
            clock_start="remote execution monitoring",
            resource="command only",
            storage="normal finish policy requires a live launcher",
        )
    return result


def plan_worker(function, backend, detach=None, worker_lifetime_seconds=None):
    """Describe one function without contacting a provider, SSH or a scheduler."""
    function, evidence = accelerators.resolve(function, backend)
    cfg = function.app.resolve_config(backend, function)
    detached = registry.resolve_detach(backend, detach, getattr(cfg, "detach", False))
    if detached and backend in ("modal", "cloudflare"):
        from runplz.storage.volumes import resolve_volumes

        resolve_volumes(backend, function.volumes, fn_name=function.name, detached=True)
    plan = {
        **evidence,
        "backend": backend,
        "detached": detached,
        "on_finish": getattr(cfg, "on_finish", None),
        "lifetime": _lifetime(backend, cfg, function, detached, worker_lifetime_seconds),
        "gpu_preferences": provisioning.gpu_candidates(function.gpu),
        "min_gpu_memory_gb": function.min_gpu_memory,
        "min_gpus": function.min_gpus,
        "gpu_validation": "per device before user code, unknown hardware requires nvidia-smi"
        if function.min_gpu_memory
        else None,
    }
    eligible = provisioning.eligible_gpus(function.gpu, function.min_gpu_memory)
    excluded = {
        n: "below per-device memory minimum" for n in plan["gpu_preferences"] if n not in eligible
    }
    plan["excluded_gpus"] = excluded
    if backend in ("gcp", "aws"):
        from runplz.backends import aws, gcp

        table = provisioning.GCP_GPUS if backend == "gcp" else provisioning.AWS_GPUS
        for n in eligible:
            if provisioning.resolve_gpu_in_table(n, table, function.min_gpu_memory) is None:
                excluded[n] = "unmapped model"
        if cfg is None:
            plan["placement"] = "unknown (missing configuration)"
        elif backend == "gcp":
            if detached and cfg.native_environment:
                raise ValueError("Offline native workers require attached execution")
            policy = function.app.resolve_placement_policy("gcp", function)
            plan["capacity_wait_seconds"] = (
                policy.capacity_wait_seconds
                if policy is not None and policy.capacity_wait_seconds > 0
                else cfg.capacity_wait_seconds
            )
            plan["provisioning"] = cfg.provisioning
            plan["spot_fallback_to_on_demand"] = cfg.spot_fallback_to_on_demand
            for n in eligible:
                if gcp.gpu_excluded(
                    cfg, provisioning.resolve_gpu_in_table(n, table, function.min_gpu_memory)
                ):
                    excluded[n] = "excluded by GcpConfig"
            from runplz.storage.runtime import function_local_nvme_gb

            if detached:
                gcp.validate_detached_outputs(cfg, function)
            cands = gcp.placement_candidates(cfg, function, policy=policy)
            plan["placement"] = [
                {
                    "machine": cand.machine,
                    "gpu": gcp.placement_gpu(cand.machine, cand.accelerator),
                    "accelerator": cand.accelerator,
                    "zone": cand.zone,
                    **gcp.placement_policy(
                        gcp.apply_candidate(cfg, cand) if policy is not None else cfg,
                        cand.machine,
                        cand.accelerator,
                        function_local_nvme_gb(function),
                    ),
                }
                for cand in cands
            ]
            if (cfg.machine_type or cfg.accelerator) and not (policy and policy.candidates):
                plan["fallback"] = "pinned machine or accelerator, no model fallback"
        else:
            if cfg.placement:
                cfg.placement.validate()
            if detached:
                aws.validate_detached_outputs(cfg, function)
            policy = function.app.resolve_placement_policy("aws", function)
            aws_cands = aws.placement_candidates(cfg, function, policy=policy)
            plan["placement"] = [c.machine for c in aws_cands]
            if policy is not None or cfg.fallback_subnets or cfg.spot_fallback_to_on_demand:
                plan["placement_candidates"] = [
                    {
                        "machine": c.machine,
                        "region": c.region,
                        "subnet_id": c.subnet_id,
                        "provisioning": c.provisioning,
                    }
                    for c in aws_cands
                ]
                plan["spot_fallback_to_on_demand"] = cfg.spot_fallback_to_on_demand
                plan["capacity_wait_seconds"] = (
                    policy.capacity_wait_seconds
                    if policy is not None and policy.capacity_wait_seconds > 0
                    else cfg.capacity_wait_seconds
                )
            if cfg.instance_type and not (policy and policy.candidates):
                plan["fallback"] = "pinned instance type, no model fallback"
    elif backend == "brev":
        plan["placement"] = cfg.instance_type or eligible
        plan["fallback"] = (
            "pinned type only"
            if cfg.instance_type
            else f"up to {cfg.instance_type_fallback_count} types, one per model first."
        )
    elif backend == "slurm":
        from runplz.backends.slurm import placement_candidates as slurm_candidates
        from runplz.backends.slurm import resolve_gres

        if evidence:
            request = function.accelerator
            plan.update(
                min_gpus=request.count if request.kind == "gpu" else None,
                min_gpu_memory_gb=request.min_memory_gb if request.kind == "gpu" else None,
                gpu_validation="site-declared typed GRES" if request.kind == "gpu" else None,
            )
        policy = function.app.resolve_placement_policy("slurm", function)
        slurm_cands = slurm_candidates(cfg, function, policy=policy)
        plan["placement"] = slurm_cands[0].accelerator if policy else resolve_gres(function, cfg)
        if policy is not None:
            plan["placement_candidates"] = [
                {"partition": c.zone, "qos": c.qos, "gres": c.accelerator} for c in slurm_cands
            ]
        plan["fallback"] = (
            f"{len(slurm_cands)} ordered Slurm placement candidate(s)"
            if policy is not None and len(slurm_cands) > 1
            else (
                "one GRES request only, "
                + ("explicit override" if cfg.gres else "first eligible preference")
            )
        )
    elif backend == "modal":
        from runplz.backends.modal import gpu_for, validate_disk

        validate_disk(function)
        plan["placement"] = gpu_for(function)
    elif backend == "colab":
        from runplz.backends.colab import gpu_memory_gb, resolve_resources

        plan["placement"], plan["tpu"], plan["high_mem"] = resolve_resources(function, cfg)
        for n in eligible:
            if function.min_gpu_memory and gpu_memory_gb(n) < function.min_gpu_memory:
                excluded[n] = "below per-device memory minimum on Colab"
    elif backend == "cloudflare":
        from runplz.backends.cloudflare import select_instance_type

        plan["placement"] = select_instance_type(function, cfg)
    else:
        plan["placement"] = (
            getattr(cfg, "instance_type", None) or "existing host or provider allocation"
        )
        plan["fallback"] = "no GPU model fallback"
    return plan
