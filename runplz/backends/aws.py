"""AWS backend: provision an EC2 instance, run one function on it, terminate it.

Shells out to the `aws` CLI. Auth is whatever the CLI already has — a
profile, environment variables, or an SSO/instance role.

EC2 has no `gcloud compute config-ssh` equivalent, so unlike the GCP
backend there is no alias to lean on: `key_name` is required and the ssh
target is built from the instance's public IP. Point
`AwsConfig.ssh_key_path` at the private half of that key pair; runplz passes
it to ssh and to rsync's transport.

Networking is pinned, never created. The security group in play must allow
inbound TCP 22 from wherever runplz is running, or the run will sit in the
ssh wait until it times out.
"""

import json
import math
import re
import shlex
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from runplz import monitor, readiness
from runplz.backends.listing import JobRecord
from runplz.backends.provisioning import (
    AWS_CPU_SHAPES,
    AWS_GPUS,
    AWS_RETRY_POLICY,
    AWS_TEARDOWN_POLICY,
    NO_RETRIES,
    CapacityExhausted,
    CloudCliError,
    ProvisioningError,
    apply_teardown,
    build_publication_guard_shell,
    detached_publication_status,
    gpu_candidates,
    gpu_count,
    is_capacity_error,
    launch_state_path,
    load_detached_launch,
    make_instance_name,
    recover_detached_publication,
    resolve_gpu_label,
    resolve_gpu_labels,
    run_cli,
    save_detached_launch,
    select_machine,
    split_instance_name,
    validate_detached_durable_outputs,
)
from runplz.backends.registry import resolve_detach
from runplz.backends.ssh_common import SshOptions, run_on_provisioned_vm, ssh_exec
from runplz.backends.status import BackendStatus
from runplz.config import resolve_backend_config
from runplz.storage.runtime import function_outputs

# `run` and `list_jobs` are the driver contract the registry calls; the
# rest is this driver's own testable surface.
__all__ = [
    "run",
    "resolve_instance_type",
    "resolve_instance_types",
    "placement_candidates",
    "root_volume_gb",
    "instance_type_has_gpu",
    "resolve_ami",
    "build_run_instances_command",
    "build_ec2_self_finish_hook",
    "validate_detached_outputs",
    "apply_on_finish",
    "load_launch",
    "launch_ssh_options",
    "instance_state",
    "recover_publication",
    "publication_status",
    "status",
    "kill",
    "DEFAULT_ROOT_DEVICE",
    "list_jobs",
]

# Deep Learning AMI ids are region-specific and roll monthly, so resolve the
# current one from SSM instead of hardcoding something that rots.
_DLAMI_SSM_PARAM = (
    "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
)
# CPU-only runs don't need the (large, GPU-driver-laden) DLAMI.
# Both AMIs runplz resolves are Ubuntu-based and root on /dev/sda1.
DEFAULT_ROOT_DEVICE = "/dev/sda1"
_UBUNTU_SSM_PARAM = (
    "/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id"
)


def list_jobs(*, region: str) -> list[JobRecord]:
    """List active runplz-tagged EC2 instances through the real AWS CLI.

    `region` is required rather than defaulted: where it may come from — a
    flag, `AWS_DEFAULT_REGION`, `AWS_REGION` — is declared once in the
    registry's `ListingSpec` and resolved before this driver is reached, so
    the fallback chain exists in one place instead of two.
    """
    r = subprocess.run(
        [
            "aws",
            "ec2",
            "describe-instances",
            "--region",
            region,
            "--filters",
            "Name=tag:runplz,Values=1",
            "Name=instance-state-name,Values=pending,running,stopping,stopped",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise RuntimeError(
            f"aws describe-instances failed (rc={r.returncode}): {(r.stderr or '').strip()[:300]}"
        )
    try:
        payload = json.loads(r.stdout)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("aws describe-instances returned malformed JSON") from exc
    # Valid JSON that isn't an object — `[]`, `null` — parses fine and then
    # dies on `.get` with an AttributeError that escapes the handler above.
    if not isinstance(payload, dict):
        raise RuntimeError("aws describe-instances returned malformed JSON")
    reservations = payload.get("Reservations", [])
    rows = []
    for reservation in reservations:
        for instance in reservation.get("Instances", []):
            tags = {tag.get("Key"): tag.get("Value") for tag in instance.get("Tags", [])}
            name = tags.get("Name") or instance.get("InstanceId", "")
            app_name, fn_name = split_instance_name(name)
            rows.append(
                JobRecord(
                    backend="aws",
                    name=name,
                    app=app_name,
                    function=fn_name,
                    started=instance.get("LaunchTime", ""),
                    status=instance.get("State", {}).get("Name", ""),
                )
            )
    return rows


def _profile(cfg):
    return (
        ["--profile", cfg.placement.scope.profile]
        if cfg.placement and cfg.placement.scope.profile
        else []
    )


def _verify_instance(cfg, instance, name, instance_id, machine):
    placement = cfg.placement
    if not isinstance(instance, dict) or (
        instance.get("InstanceId") != instance_id
        or instance.get("ClientToken") != name
        or instance.get("SubnetId") != placement.subnet_id
        or (instance.get("Placement") or {}).get("AvailabilityZone") != placement.zone
        or instance.get("InstanceType") != machine
    ):
        raise ProvisioningError("EC2 instance identity or placement could not be confirmed")


def run(app, function, args, kwargs, *, outputs_dir: str = "out", detach=None, pool=None):
    if pool is None:
        return _run(app, function, args, kwargs, outputs_dir, function, detach=detach)
    cfg = resolve_backend_config(app, "aws", function)

    def healthy(meta):
        # A stopped instance can start again with a different public IP.
        # Never send inputs to an address that no longer belongs to it.
        return _public_ip(cfg, meta["instance_id"]) == meta["ip"]

    with pool.call(function, outputs_dir, healthy, detach=detach) as (worker, lease, placement):
        return _run(
            app, function, args, kwargs, outputs_dir, placement, worker, lease, detach=detach
        )


def _classify_aws_spot_termination(cfg, instance_id):
    """Inspect EC2 instance state after a dispatch error to detect Spot preemption."""
    if not cfg.spot or not instance_id:
        return None
    r = subprocess.run(
        [
            "aws",
            "ec2",
            "describe-instances",
            "--region",
            cfg.region,
            *_profile(cfg),
            "--instance-ids",
            instance_id,
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if r.returncode != 0:
        return None
    try:
        payload = json.loads(r.stdout)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for res in payload.get("Reservations", []):
        for inst in res.get("Instances", []):
            reason_code = str((inst.get("StateReason") or {}).get("Code", ""))
            state_name = str((inst.get("State") or {}).get("Name", "")).lower()
            if "spot" in reason_code.lower() or state_name in (
                "shutting-down",
                "terminated",
                "stopping",
                "stopped",
            ):
                return "PREEMPTED"
    return None


def placement_candidates(cfg, function, *, policy=None, rotation_index: int = 0):
    """Expand EC2 placement candidates from ``function`` / ``cfg`` and optional ``policy``."""
    from runplz.placement import PlacementCandidate

    if policy is not None and policy.candidates:
        expanded = policy.expand("aws", [], rotation_index=rotation_index)
        validated = []
        for cand in expanded:
            if not cand.machine:
                raise ValueError(f"AWS PlacementCandidate requires machine: {cand!r}")
            validated.append(
                replace(
                    cand,
                    region=cand.region or cfg.region,
                    subnet_id=cand.subnet_id or cfg.subnet_id,
                )
            )
        return validated

    if len(gpu_candidates(getattr(function, "gpu", None))) > 1 and not cfg.instance_type:
        types = resolve_instance_types(cfg, function)
    else:
        types = [resolve_instance_type(cfg, function)]
    subnets = (
        tuple(dict.fromkeys(s for s in (cfg.subnet_id, *cfg.fallback_subnets) if s))
        if (cfg.subnet_id or cfg.fallback_subnets)
        else (None,)
    )
    provisioning = "spot" if cfg.spot else "on_demand"
    defaults = [
        PlacementCandidate(
            provider="aws",
            machine=inst_type,
            region=cfg.region,
            zone=cfg.placement.zone if cfg.placement else None,
            subnet_id=subnet,
            provisioning=provisioning,
        )
        for inst_type in types
        for subnet in subnets
    ]
    if policy is not None:
        return policy.expand("aws", defaults, rotation_index=rotation_index)
    return defaults


def _allocate_aws_worker(
    cfg,
    placement,
    *,
    app,
    name: str,
    candidates: list,
    policy,
    state: dict,
    reused: bool,
    worker,
    release_fn,
    detached: bool = False,
) -> tuple:
    """Provision or reuse an EC2 worker via the shared failover_allocate engine (#522)."""
    from runplz.placement import AttemptOutcome, StockoutLedger, failover_allocate
    from runplz.planning import hardware
    from runplz.teardown import active_teardown_pool

    if reused and worker is not None:
        monitor.event(
            "provisioning",
            machine=state["machine"],
            region=cfg.region,
            zone=state["zone"],
            provisioning="spot" if cfg.spot else "on_demand",
            **hardware("aws", state["machine"], None),
        )
        monitor.event(allocation="reused", allocated_at=worker.allocated_at, no_worker_created=0)
        return worker.connection
    ami = cfg.ami or resolve_ami(cfg, placement)
    ledger = getattr(app, "stockout_ledger", None)
    if ledger is None:
        ledger = StockoutLedger()
    wait_budget = (
        policy.capacity_wait_seconds
        if policy is not None and policy.capacity_wait_seconds > 0
        else cfg.capacity_wait_seconds
    )
    stockout_cd = policy.stockout_cooldown_seconds if policy is not None else 300.0
    quota_cd = policy.quota_cooldown_seconds if policy is not None else 60.0
    failover_on_quota = bool(policy.failover_on_quota) if policy is not None else False
    has_explicit_policy = policy is not None and bool(policy.candidates or policy.purchase_models)

    def _drain_same_zone_quota(cand) -> bool:
        target_zone = cand.zone or (cfg.placement.zone if cfg.placement else cfg.region)
        if active_teardown_pool().pending_count(backend="aws", zone=target_zone) > 0:
            print(
                f"+ aws: quota limit in {target_zone} with pending background teardowns; "
                "waiting for terminations to complete before retrying",
                flush=True,
            )
            active_teardown_pool().wait(backend="aws", zone=target_zone)
            return True
        return False

    def _try_one(cand, attempt_num, waited_s):
        cand_type = cand.machine
        cand_spot = cand.provisioning == "spot"
        cand_subnet = cand.subnet_id or cfg.subnet_id
        cand_cfg = replace(
            cfg,
            spot=cand_spot,
            spot_fallback_to_on_demand=False,
            subnet_id=cand_subnet,
            placement=cfg.placement if cand_subnet == cfg.subnet_id else None,
        )
        monitor.event(
            "provisioning",
            machine=cand_type,
            provisioning="spot" if cand_spot else "on_demand",
            capacity_attempts=attempt_num,
            capacity_wait_seconds=waited_s,
            region=cand_cfg.region,
            zone=cand.zone or (cand_cfg.placement.zone if cand_cfg.placement else None),
            zone_id=cand_cfg.placement.zone_id if cand_cfg.placement else None,
            **hardware("aws", cand_type, None),
        )
        if cand_cfg.placement:
            cand_cfg.placement.validate(live=not cand_cfg.dry_run)
        try:
            created = run_cli(
                build_run_instances_command(
                    cand_cfg,
                    placement,
                    name=name,
                    instance_type=cand_type,
                    ami=ami,
                    # Known only for the AMIs runplz resolves itself.
                    root_device=None if cand_cfg.ami else DEFAULT_ROOT_DEVICE,
                    detached=detached,
                ),
                label=f"aws ec2 run-instances ({name})",
                timeout=900,
                policy=NO_RETRIES,
                dry_run=cand_cfg.dry_run,
                parse_json=True,
            )
        except (CloudCliError, OSError) as exc:
            if isinstance(exc, CloudCliError) and exc.kind == "quota":
                monitor.event(allocation="rejected", reason="quota")
                return AttemptOutcome("quota", error=ProvisioningError(str(exc)))
            stockout = (
                isinstance(exc, CloudCliError)
                and exc.kind == "capacity"
                and is_capacity_error(str(exc).split("  stderr: ", 1)[-1], "aws")
            )
            monitor.event(
                allocation="rejected" if stockout else "uncertain",
                reason=exc.kind if isinstance(exc, CloudCliError) else "unknown",
                no_worker_created=1 if stockout else None,
            )
            if stockout:
                print(f"+ aws: {cand.display()} unavailable (capacity)", flush=True)
                return AttemptOutcome("capacity", error=exc)
            raise ProvisioningError(str(exc)) from exc
        try:
            instance_id = _instance_id_from(created, dry_run=cand_cfg.dry_run)
            if cand_cfg.placement and not cand_cfg.dry_run:
                assert isinstance(created, dict)
                _verify_instance(cand_cfg, created["Instances"][0], name, instance_id, cand_type)
        except ProvisioningError:
            monitor.event(allocation="uncertain", no_worker_created=None)
            raise
        return AttemptOutcome("allocated", value=(cand_cfg, cand_type, instance_id, created))

    try:
        _, (chosen_cfg, chosen_type, instance_id, created), _, _ = failover_allocate(
            candidates,
            try_candidate=_try_one,
            ledger=ledger,
            capacity_wait_seconds=wait_budget,
            stockout_cooldown_seconds=stockout_cd,
            quota_cooldown_seconds=quota_cd,
            failover_on_quota=failover_on_quota,
            on_quota_wait=_drain_same_zone_quota,
            provider_label="aws",
        )
    except CapacityExhausted as spot_exc:
        if cfg.spot and cfg.spot_fallback_to_on_demand and not has_explicit_policy:
            on_demand_cands = [replace(c, provisioning="on_demand") for c in candidates]
            print("+ aws: Spot capacity exhausted; falling back to on-demand", flush=True)
            _, (chosen_cfg, chosen_type, instance_id, created), _, _ = failover_allocate(
                on_demand_cands,
                try_candidate=_try_one,
                ledger=ledger,
                capacity_wait_seconds=0,
                stockout_cooldown_seconds=stockout_cd,
                quota_cooldown_seconds=quota_cd,
                failover_on_quota=failover_on_quota,
                on_quota_wait=_drain_same_zone_quota,
                provider_label="aws",
                prior_attempts=spot_exc.attempts,
                prior_waited_seconds=spot_exc.waited_seconds,
            )
        else:
            raise

    state.update(instance_id=instance_id, machine=chosen_type)
    if not instance_id:
        raise ProvisioningError("No EC2 instance was confirmed")
    zone = created["Instances"][0].get("Placement", {}).get("AvailabilityZone") if created else None
    state["zone"] = zone
    monitor.event(allocated=True, zone=zone)
    try:
        _wait_running(chosen_cfg, instance_id)
        ip = _public_ip(chosen_cfg, instance_id)
    except (CloudCliError, OSError) as exc:
        raise ProvisioningError(str(exc)) from exc
    # The target is only knowable after the box exists, so the options
    # travel back with it.
    connection = (f"{chosen_cfg.ssh_user}@{ip}", SshOptions(identity_file=chosen_cfg.ssh_key_path))
    if worker is not None:
        state.update(ip=ip, zone=zone)
        worker.meta = state
        worker.allocated_at = time.time()
        worker.release = release_fn
        worker.connection = connection
    return connection


def _release_aws_worker(
    cfg,
    state: dict,
    *,
    name: str,
    confirm: bool = False,
    preserve: bool = False,
    allow_async: bool = False,
) -> bool:
    """Release an EC2 instance synchronously or via TeardownPool (#521)."""
    from runplz.teardown import active_teardown_pool, is_async_teardown_active

    finish = replace(cfg, on_finish="stop") if preserve else cfg
    instance_id = state["instance_id"]
    machine = state["machine"]
    zone = state.get("zone") or cfg.region
    if (
        allow_async
        and not preserve
        and not cfg.dry_run
        and finish.on_finish != "leave"
        and instance_id is not None
        and is_async_teardown_active(finish)
    ):
        monitor.event(teardown="requested")
        reporter = monitor.capture_teardown_reporter()
        active_teardown_pool().submit(
            backend="aws",
            target=instance_id,
            action=finish.on_finish,
            zone=zone,
            release_fn=lambda: bool(
                apply_on_finish(finish, instance_id, name=name, machine=machine, confirm=confirm)
            ),
            reporter=reporter,
        )
        return True
    return apply_on_finish(finish, instance_id, name=name, machine=machine, confirm=confirm)


def _run(app, function, args, kwargs, outputs_dir, placement, worker=None, lease=None, detach=None):
    cfg = resolve_backend_config(app, "aws", function)
    detached = resolve_detach("aws", detach, cfg.detach)
    if detached and cfg.max_inactivity_seconds is not None:
        raise ValueError("AWS detach does not support max_inactivity_seconds")
    assessment = readiness.assess(cfg)
    if assessment["status"] not in ("not_required", "ready"):
        raise ProvisioningError(f"EC2 readiness check failed ({assessment['status']})")
    if not (cfg.key_name or "").strip():
        # Raise before anything is created: no billable state exists yet, so
        # this must not go through the teardown path.
        raise RuntimeError(
            "AwsConfig.key_name is required — EC2 gives you no way to ssh in "
            "without a key pair, so runplz would provision a box it cannot "
            "reach.\n"
            "  - List your key pairs: aws ec2 describe-key-pairs "
            f"--region {cfg.region or '<region>'}\n"
            "  - Then: AwsConfig(region=..., key_name='my-key', "
            "ssh_key_path='~/.ssh/my-key.pem')\n"
            "  - ssh_key_path is optional if the key is already agent-loaded "
            "or named in your ~/.ssh/config."
        )
    if detached and cfg.on_finish != "leave":
        durable = validate_detached_outputs(cfg, function)
        if not durable:
            print(
                "+ WARNING: VM-local outputs will be inaccessible after teardown. "
                "Set outputs= to durable storage or use on_finish='leave' for SSH collection.",
                file=sys.stderr,
                flush=True,
            )

    reused = worker is not None and worker.connection is not None
    name = worker.meta["name"] if reused else make_instance_name(app.name, function.name)
    policy = (
        app.resolve_placement_policy("aws", function)
        if hasattr(app, "resolve_placement_policy")
        else cfg.placement_policy
    )
    rotation = app.next_placement_rotation() if hasattr(app, "next_placement_rotation") else 0
    candidates = placement_candidates(cfg, placement, policy=policy, rotation_index=rotation)
    instance_type = candidates[0].machine
    state = (
        worker.meta
        if reused
        else {
            "instance_id": None,
            "machine": None,
            "name": name,
            "region": cfg.region,
            "zone": None,
            "profile": cfg.placement.scope.profile if cfg.placement else None,
            "on_finish": cfg.on_finish,
            "provisioning": "spot" if cfg.spot else "on_demand",
            "protected_outputs": detached and not cfg.discard_outputs and cfg.on_finish == "delete",
        }
    )

    print(
        f"+ aws: name={name} region={cfg.region} instance-type={instance_type}"
        + (" detach=true" if detached else "")
        + f" on_finish={cfg.on_finish}",
        flush=True,
    )

    submission: dict = {}

    def record_launch(host_out, manifest, opts):
        _save_launch(host_out, manifest, opts, function_outputs(function))
        submission.update({key: manifest[key] for key in ("run_id", "backend", "target", "aws")})
        submission["launch_state"] = "submitted"

    def release(preserve=False, *, allow_async=False):
        return _release_aws_worker(
            cfg,
            state,
            name=name,
            confirm=worker is not None,
            preserve=preserve,
            allow_async=allow_async,
        )

    def provision():
        return _allocate_aws_worker(
            cfg,
            placement,
            app=app,
            name=name,
            candidates=candidates,
            policy=policy,
            state=state,
            reused=reused,
            worker=worker,
            release_fn=release,
            detached=detached,
        )

    def teardown():
        if worker is None or worker.connection is None:
            allow_async = sys.exc_info()[0] is None and worker is None
            release(allow_async=allow_async)

    if cfg.dry_run:
        # Show the whole command sequence without creating or dispatching
        # anything. state["instance_id"] stays None and the renderers below
        # substitute a placeholder.
        provision()
        if detached:
            print(
                f"+ [dry-run] detached mode: EC2 instance would handle "
                f"on_finish={cfg.on_finish!r} for {name} on exit",
                flush=True,
            )
        else:
            teardown()
        print("+ [dry-run] nothing was created; no dispatch attempted", flush=True)
        return

    baked_check = (
        cfg.baked_environment.check_command()
        if cfg.baked_environment is not None and not cfg.use_docker
        else None
    )

    def verify_worker(target, opts, timeout_s=60):
        if baked_check:
            ssh_exec(
                target,
                "command -v rsync >/dev/null && " + baked_check,
                ssh_opts=opts,
                timeout_s=timeout_s,
            )

    def guest_hook():
        iid = state["instance_id"]
        assert isinstance(iid, str)
        return build_ec2_self_finish_hook(
            cfg,
            iid,
            required_outputs=tuple(d.name for d in function_outputs(function) if d.required),
        )

    manifest_extra: dict = {"detached": detached, "aws": state}
    if lease:
        manifest_extra["worker"] = lease

    run_on_provisioned_vm(
        app=app,
        function=function,
        args=args,
        kwargs=kwargs,
        backend="aws",
        label=name,
        manifest_extra=manifest_extra,
        worker=worker,
        provision=provision,
        teardown=teardown,
        outputs_dir=outputs_dir,
        mode="docker" if cfg.use_docker else "native",
        max_runtime_seconds=cfg.max_runtime_seconds,
        max_inactivity_seconds=cfg.max_inactivity_seconds,
        inactivity_action=cfg.inactivity_action,
        ssh_ready_wait_seconds=cfg.ssh_ready_wait_seconds,
        verify_worker=verify_worker if baked_check else None,
        classify_termination=(
            (lambda: _classify_aws_spot_termination(cfg, state["instance_id"]))
            if cfg.spot
            else None
        ),
        detach=detached,
        post_exit_hook=guest_hook if detached else None,
        record_launch=record_launch if detached else None,
    )
    if detached:
        print(
            f"+ aws: detached run launched on {state['instance_id']} (region={cfg.region}, "
            f"on_finish={cfg.on_finish}); follow with `runplz status` / `runplz tail`",
            flush=True,
        )
        return submission


def resolve_instance_types(cfg, function) -> list[str]:
    """Return ordered EC2 instance types matching ``function.gpu`` fallback list (#272)."""
    if cfg.instance_type:
        return [resolve_instance_type(cfg, function)]
    labels = resolve_gpu_labels(function, AWS_GPUS)
    if not labels:
        return [select_machine(function, AWS_CPU_SHAPES, cloud="EC2").name]
    count = gpu_count(function)
    types: list[str] = []
    last_err = None
    for label in labels:
        try:
            picked = select_machine(
                function,
                AWS_GPUS[label].offerings,
                cloud="EC2",
                gpus=count,
                gpu_label=label,
            ).name
        except CloudCliError as exc:
            last_err = exc
            continue
        if picked not in types:
            types.append(picked)
    if not types and last_err is not None:
        raise last_err
    return types


def resolve_instance_type(cfg, function) -> str:
    """Pick an EC2 instance type for the function's resource request."""
    if cfg.instance_type:
        from runplz.backends.provisioning import validate_pinned_machine

        validate_pinned_machine("aws", cfg.instance_type, function)
        return cfg.instance_type

    label = resolve_gpu_label(function, AWS_GPUS)
    if label is None:
        return select_machine(function, AWS_CPU_SHAPES, cloud="EC2").name
    return select_machine(
        function,
        AWS_GPUS[label].offerings,
        cloud="EC2",
        gpus=gpu_count(function),
        gpu_label=label,
    ).name


def instance_type_has_gpu(instance_type: str) -> bool:
    """True when an EC2 instance type is a GPU shape."""
    family = (instance_type or "").split(".", 1)[0]
    return any(family == entry.family for entry in AWS_GPUS.values())


def resolve_ami(cfg, function) -> str:
    """Resolve the current Deep Learning (or plain Ubuntu) AMI via SSM."""
    # Follow the instance type we are actually launching, not just the
    # function's gpu= field: an explicitly pinned GPU instance_type with no
    # gpu= would otherwise get a driverless Ubuntu AMI and run on CPU.
    wants_gpu = bool(getattr(function, "gpu", None) or getattr(function, "min_gpu_memory", None))
    if not wants_gpu:
        wants_gpu = instance_type_has_gpu(resolve_instance_type(cfg, function))
    param = _DLAMI_SSM_PARAM if wants_gpu else _UBUNTU_SSM_PARAM
    result = run_cli(
        [
            "aws",
            "ssm",
            "get-parameter",
            "--region",
            cfg.region,
            *_profile(cfg),
            "--name",
            param,
            "--query",
            "Parameter.Value",
            "--output",
            "text",
        ],
        label="aws ssm get-parameter (resolve AMI)",
        timeout=120,
        policy=AWS_RETRY_POLICY,
        dry_run=cfg.dry_run,
    )
    if result is None:  # dry-run
        return "<ami-resolved-at-run-time>"
    ami = (result.stdout or "").strip()
    if not ami.startswith("ami-"):
        raise CloudCliError(
            f"Could not resolve an AMI from SSM parameter {param!r} in "
            f"{cfg.region}; got {ami[:200]!r}. Pass AwsConfig(ami='ami-...') "
            f"to pin one yourself."
        )
    return ami


def root_volume_gb(cfg, function):
    from runplz.storage.runtime import function_local_nvme_gb

    nvme_gb = function_local_nvme_gb(function)
    min_disk = getattr(function, "min_disk", None)
    if not isinstance(min_disk, (int, float)) or isinstance(min_disk, bool):
        min_disk = None
    if cfg.volume_gb:
        volume_gb = cfg.volume_gb
    elif min_disk and nvme_gb:
        volume_gb = min_disk + nvme_gb
    else:
        volume_gb = min_disk or nvme_gb
    return math.ceil(volume_gb) if volume_gb else None


def build_run_instances_command(
    cfg, function, *, name, instance_type, ami, root_device=None, detached: bool = False
) -> list:
    """Assemble the `aws ec2 run-instances` argv."""
    cmd = [
        "aws",
        "ec2",
        "run-instances",
        "--region",
        cfg.region,
        *_profile(cfg),
        "--image-id",
        ami,
        "--instance-type",
        instance_type,
        "--key-name",
        cfg.key_name,
        "--count",
        "1",
        # Makes RunInstances idempotent for 24h. Without it, a retry after a
        # launch whose *response* was lost starts a second instance that
        # nothing tears down — an extra p4d.24xlarge billing forever. The
        # run name is unique per dispatch, which is exactly the scope wanted.
        "--client-token",
        name,
        # runplz tags every instance it makes so a leak is greppable in the
        # console and in Cost Explorer.
        "--tag-specifications",
        (f"ResourceType=instance,Tags=[{{Key=Name,Value={name}}},{{Key=runplz,Value=1}}]"),
        "--output",
        "json",
    ]
    if cfg.subnet_id:
        cmd += ["--subnet-id", cfg.subnet_id]
    if cfg.security_group_id:
        cmd += ["--security-group-ids", cfg.security_group_id]
    if cfg.iam_instance_profile:
        cmd += ["--iam-instance-profile", f"Name={cfg.iam_instance_profile}"]

    volume_gb = root_volume_gb(cfg, function)
    # The mapping is what pins DeleteOnTermination, so on_finish="delete"
    # takes the disk rather than leaving a billed EBS volume behind.
    #
    # It only works when DeviceName matches the AMI's actual root device:
    # naming the wrong one attaches a *second* volume and leaves the real
    # root on the AMI's own settings. We know the device for the Deep
    # Learning / Ubuntu AMIs runplz resolves; for a user-supplied `ami=` we
    # don't, so send nothing rather than silently attaching a stray disk.
    if cfg.ami and root_device is None:
        if volume_gb:
            print(
                f"+ warning: ignoring disk size {int(volume_gb)}GB — runplz "
                f"cannot tell the root device name of a user-supplied AMI "
                f"({cfg.ami}). Bake the size into the AMI, or drop ami= to "
                f"let runplz resolve one.",
                flush=True,
            )
    else:
        cmd += [
            "--block-device-mappings",
            (
                "[{"
                f'"DeviceName":"{root_device or DEFAULT_ROOT_DEVICE}",'
                '"Ebs":{'
                + (f'"VolumeSize":{int(volume_gb)},' if volume_gb else "")
                + '"DeleteOnTermination":true,"VolumeType":"gp3"'
                "}}]"
            ),
        ]
    if cfg.spot:
        cmd += [
            "--instance-market-options",
            '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}',
        ]
    if detached and cfg.on_finish == "delete" and cfg.discard_outputs:
        cmd += ["--instance-initiated-shutdown-behavior", "terminate"]
    if cfg.on_finish != "leave":
        from runplz.backends.ssh_common import disable_unattended_upgrades_script

        cmd += ["--user-data", disable_unattended_upgrades_script(use_sudo=False)]
    return cmd


def _instance_id_from(created, *, dry_run=False) -> str:
    if dry_run:
        return "<instance-id-assigned-at-run-time>"
    rows = created.get("Instances") if isinstance(created, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ProvisioningError("Inconclusive EC2 launch response")
    instance_id = rows[0].get("InstanceId")
    if (
        not isinstance(instance_id, str)
        or not re.fullmatch(r"i-[a-zA-Z0-9]+", instance_id)
        or not isinstance(rows[0].get("Placement", {}), dict)
    ):
        raise ProvisioningError("Invalid EC2 instance identity")
    print(f"+ aws: launched {instance_id}", flush=True)
    return instance_id


def _wait_running(cfg, instance_id: str) -> None:
    run_cli(
        [
            "aws",
            "ec2",
            "wait",
            "instance-running",
            "--region",
            cfg.region,
            *_profile(cfg),
            "--instance-ids",
            instance_id,
        ],
        label=f"aws ec2 wait instance-running {instance_id}",
        timeout=900,
        dry_run=cfg.dry_run,
    )


def _public_ip(cfg, instance_id: str) -> str:
    result = run_cli(
        [
            "aws",
            "ec2",
            "describe-instances",
            "--region",
            cfg.region,
            *_profile(cfg),
            "--instance-ids",
            instance_id,
            "--query",
            "Reservations[0].Instances[0].PublicIpAddress",
            "--output",
            "text",
        ],
        label=f"aws ec2 describe-instances {instance_id}",
        timeout=120,
        policy=AWS_RETRY_POLICY,
        dry_run=cfg.dry_run,
    )
    if result is None:  # dry-run
        return "<public-ip-assigned-at-run-time>"
    ip = (result.stdout or "").strip()
    if not ip or ip == "None":
        raise CloudCliError(
            f"{instance_id} came up with no public IP. runplz reaches the box "
            f"over ssh, so it needs one: launch into a subnet that "
            f"auto-assigns public IPs, or pass a subnet_id that does."
        )
    print(f"+ aws: {instance_id} reachable at {ip}", flush=True)
    return ip


def apply_on_finish(cfg, instance_id, *, name: str, machine=None, confirm=False) -> bool:
    """Terminate / stop / leave the instance per `cfg.on_finish`."""
    if instance_id is None and not cfg.dry_run:
        # run-instances never got far enough to return an id. Nothing to
        # clean up, but say so — silence here reads as "cleaned up".
        print(
            f"+ on_finish={cfg.on_finish}: no instance id recorded for {name}; "
            f"nothing to tear down. If run-instances did launch something, "
            f"check: aws ec2 describe-instances --region {cfg.region} "
            f"{' '.join(_profile(cfg))} "
            f"--filters Name=tag:Name,Values={name}",
            flush=True,
        )
        return False

    released = False

    def _act(on_finish: str) -> None:
        nonlocal released
        if cfg.placement and not cfg.dry_run:
            response = run_cli(
                [
                    "aws",
                    "ec2",
                    "describe-instances",
                    "--region",
                    cfg.region,
                    *_profile(cfg),
                    "--instance-ids",
                    instance_id,
                    "--output",
                    "json",
                ],
                label="verify EC2 ownership",
                timeout=60,
                parse_json=True,
            )
            (reservation,) = response["Reservations"]
            (instance,) = reservation["Instances"]
            if reservation["OwnerId"] != cfg.placement.scope.account:
                raise ProvisioningError("Refusing cleanup outside approved EC2 account")
            _verify_instance(cfg, instance, name, instance_id, machine)
        action = "terminate-instances" if on_finish == "delete" else "stop-instances"
        run_cli(
            [
                "aws",
                "ec2",
                action,
                "--region",
                cfg.region,
                *_profile(cfg),
                "--instance-ids",
                instance_id,
                "--output",
                "json",
            ],
            label=f"aws ec2 {action} {instance_id}",
            timeout=600,
            # One quick retry for a blip; every second of backoff here is
            # a second in which a Ctrl-C abandons the terminate.
            policy=AWS_TEARDOWN_POLICY,
            dry_run=cfg.dry_run,
        )
        monitor.event(teardown="requested")
        if (cfg.placement or confirm) and not cfg.dry_run:
            terminal = "instance-terminated" if on_finish == "delete" else "instance-stopped"
            run_cli(
                [
                    "aws",
                    "ec2",
                    "wait",
                    terminal,
                    "--region",
                    cfg.region,
                    *_profile(cfg),
                    "--instance-ids",
                    instance_id,
                ],
                label=f"confirm EC2 {terminal}",
                timeout=660,
            )
            released = True
            monitor.event(teardown="released")
        elif not cfg.dry_run:
            released = True

    apply_teardown(
        on_finish=cfg.on_finish,
        target=instance_id,
        run_action=_act,
        where=f" in {cfg.region}",
        check_hint=(
            f"aws ec2 describe-instances --region {cfg.region} "
            f"{' '.join(_profile(cfg))} --instance-ids {instance_id}"
        ),
    )
    return released


def validate_detached_outputs(cfg, function) -> bool:
    """Require a durable output destination before scheduling automatic EC2 termination."""
    return validate_detached_durable_outputs(cfg, function, backend_label="AWS")


def build_ec2_self_finish_hook(
    cfg, instance_id: str, *, required_outputs: tuple[str, ...] = ()
) -> Optional[str]:
    """Shell snippet run on an EC2 instance after a detached workload exits."""
    if cfg.on_finish == "leave":
        return None
    delete = cfg.on_finish == "delete"
    action = "terminate-instances" if delete else "stop-instances"
    iid_q = shlex.quote(instance_id)
    region_q = shlex.quote(cfg.region)
    guard = (
        build_publication_guard_shell(required_outputs)
        if (delete and not cfg.discard_outputs)
        else ""
    )
    return rf"""
runplz_finish() {{{guard}
  for attempt in 1 2 3; do
    if command -v aws >/dev/null 2>&1 &&
       timeout 60 aws ec2 {action} --region {region_q} \
         --instance-ids {iid_q} --output json >/dev/null; then
      return 0
    fi
    echo "runplz: EC2 {action} attempt $attempt failed" >&2
    sleep "$attempt"
  done
  echo "runplz: EC2 {action} failed, attempting shutdown. Check retained volumes." >&2
  runplz_event self_teardown_failed || true
  sudo -n shutdown -h now
}}
runplz_finish
"""


def _state_path(outputs_dir: Path) -> Path:
    return launch_state_path("aws", outputs_dir)


def _save_launch(out: Path, manifest: dict, opts, outputs) -> None:
    save_detached_launch("aws", "aws", out, manifest, opts, outputs)


def load_launch(outputs_dir: Path) -> dict:
    """Load and verify local launcher metadata for a detached EC2 run."""
    return load_detached_launch("aws", "aws", outputs_dir)


def launch_ssh_options(outputs_dir: Path) -> SshOptions:
    state = load_launch(outputs_dir)
    return SshOptions(identity_file=state.get("identity_file"))


def _meta_profile_args(meta: dict) -> list[str]:
    profile = meta.get("profile")
    return ["--profile", profile] if profile else []


def instance_state(meta: dict) -> str:
    """Query EC2 state for a verified, runplz-owned detached instance."""
    iid = meta.get("instance_id")
    region = meta.get("region")
    if not iid or not region:
        return "UNKNOWN"
    cmd = [
        "aws",
        "ec2",
        "describe-instances",
        "--region",
        region,
        *_meta_profile_args(meta),
        "--instance-ids",
        iid,
        "--output",
        "json",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if r.returncode:
            low = (r.stderr or "").lower()
            if "invalidinstanceid.notfound" in low:
                return "DELETED"
            return "UNKNOWN"
        payload = json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return "UNKNOWN"
    if not isinstance(payload, dict):
        return "UNKNOWN"
    instances = [
        inst
        for res in payload.get("Reservations", [])
        for inst in res.get("Instances", [])
        if isinstance(inst, dict)
    ]
    if not instances:
        return "DELETED"
    inst = instances[0]
    tags = {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) if isinstance(t, dict)}
    if (
        inst.get("InstanceId") != iid
        or tags.get("runplz") != "1"
        or (meta.get("name") and tags.get("Name") != meta["name"])
    ):
        raise RuntimeError("EC2 instance identity changed. Refusing to act on a different VM.")
    state_name = str((inst.get("State") or {}).get("Name", "")).upper()
    return state_name or "UNKNOWN"


def recover_publication(launch: dict, destination: Optional[str]):
    """Rebuild a collection receipt from a detached EC2 run's committed output manifest."""
    return recover_detached_publication(launch, destination, backend="aws")


def publication_status(launch: dict) -> tuple[BackendStatus, list]:
    """Recover a detached EC2 job outcome when durable receipts cover required outputs."""
    return detached_publication_status(launch, recover_fn=recover_publication)


def status(outputs_dir: Path) -> int:
    """Report live SSH status for a detached EC2 run, falling back to EC2 state after teardown."""
    launch = load_launch(outputs_dir)
    meta = launch["aws"]
    vm_state = instance_state(meta)
    if vm_state in ("DELETED", "STOPPED", "TERMINATED"):
        monitor.observe(outputs_dir, "unknown", teardown="released")
    iid = meta.get("instance_id") or meta.get("name") or "?"
    if vm_state == "RUNNING":
        from runplz import runs

        rc = runs.status(
            outputs_dir=outputs_dir, host_override=launch["target"], run_id_override=None
        )
        print(
            f"instance: {iid} ({vm_state}, region={meta['region']}, on_finish={meta['on_finish']})"
        )
        return rc
    print(
        f"backend: aws\ninstance: {iid} ({vm_state})\nregion: {meta['region']}\n"
        f"run_id: {launch['run_id']}\non_finish: {meta['on_finish']}"
    )
    result, delivered = publication_status(launch)
    if result.detail:
        print(result.detail)
    if result.state != "unknown":
        outcome = result.state
        monitor.observe(
            outputs_dir,
            outcome,
            compute=outcome,
            delivery="succeeded",
            published_bytes=sum(f.size for r in delivered for d in r.destinations for f in d.files),
        )
    return 0


def kill(outputs_dir: Path) -> int:
    """Terminate or stop a verified, launcher-owned detached EC2 instance."""
    try:
        launch = load_launch(outputs_dir)
        meta = launch["aws"]
        state = instance_state(meta)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    iid, region, verb = meta["instance_id"], meta["region"], meta["on_finish"]
    if state in ("DELETED", "TERMINATED"):
        print(f"aws instance {iid}: already terminated")
        return 0
    if state == "UNKNOWN" or verb not in ("leave", "stop", "delete"):
        print("Cannot verify the EC2 instance or finish policy.", file=sys.stderr)
        return 2
    if verb != "delete" and state in ("STOPPING", "STOPPED"):
        print(f"aws instance {iid}: already stopped")
        return 0
    if verb == "leave":
        from runplz import runs

        return runs.kill(
            outputs_dir=outputs_dir, host_override=launch["target"], run_id_override=None
        )
    action = "terminate-instances" if verb == "delete" else "stop-instances"
    cmd = [
        "aws",
        "ec2",
        action,
        "--region",
        region,
        *_meta_profile_args(meta),
        "--instance-ids",
        iid,
        "--output",
        "json",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        if "invalidinstanceid.notfound" in err.lower():
            print(f"aws instance {iid}: already terminated")
            return 0
        print(err or f"aws ec2 {action} {iid} failed", file=sys.stderr)
        return int(r.returncode)
    monitor.observe(outputs_dir, "unknown", teardown="released")
    past = "stopped" if verb == "stop" else "terminated"
    print(f"aws instance {iid}: {past} (region={region})")
    return 0
