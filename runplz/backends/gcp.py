"""GCP backend: provision a GCE VM, run one function on it, tear it down.

Shells out to `gcloud`. Auth is whatever the CLI already has — ADC or
`gcloud auth login`; runplz never touches credentials.

SSH access rides on `gcloud compute config-ssh` (for VMs with an external IP),
which writes a `NAME.ZONE.PROJECT` alias per instance into `~/.ssh/config`, or
on Identity-Aware Proxy (`gcloud compute start-iap-tunnel` via OpenSSH
`ProxyCommand`) when `no_address=True` or `iap_tunnel=True`.

When `detach=True`, runplz launches the workload, syncs `.runplz/run.json`
locally, and returns immediately; `on_finish` (`delete`/`stop`) is delegated to
a VM-side post-exit hook (plus GCE `--max-run-duration` when
`max_runtime_seconds` is configured).

Networking is pinned, never created. Pass an existing `network`/`subnet`
if the default VPC isn't right; runplz will not open firewall rules for
you, and a VPC with no inbound 22 (and IAP disabled) will hang the ssh wait.
"""

import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from runplz.backends.listing import JobRecord
from runplz.backends.provisioning import (
    ALREADY_EXISTS,
    GCP_CPU_SHAPES,
    GCP_GPUS,
    GCP_RETRY_POLICY,
    GCP_TEARDOWN_POLICY,
    CloudCliError,
    apply_teardown,
    gpu_candidates,
    gpu_count,
    is_capacity_error,
    make_instance_name,
    resolve_gpu_label,
    resolve_gpu_labels,
    run_cli,
    select_machine,
    split_instance_name,
)
from runplz.backends.ssh_common import (
    REMOTE_META_DIRNAME,
    SshOptions,
    run_on_provisioned_vm,
)
from runplz.config import resolve_backend_config

# `run` and `list_jobs` are the driver contract the registry calls; the
# rest is this driver's own testable surface.
__all__ = [
    "run",
    "ssh_alias",
    "uses_iap",
    "iap_proxy_command",
    "parse_gcloud_ssh_dry_run",
    "build_vm_self_finish_hook",
    "resolve_shape",
    "resolve_shapes",
    "build_create_command",
    "local_ssd_count_for",
    "apply_on_finish",
    "list_jobs",
    "status",
    "kill",
]


def list_jobs(*, project: str, zone: str | None = None) -> list[JobRecord]:
    """List active runplz-labelled GCE instances through the real gcloud CLI.

    `project` is required rather than defaulted: where it and `zone` may come
    from — flags, `GOOGLE_CLOUD_PROJECT`, `GCLOUD_PROJECT`,
    `CLOUDSDK_COMPUTE_ZONE` — is declared once in the registry's
    `ListingSpec` and resolved before this driver is reached.
    """
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "list",
        f"--project={project}",
        "--filter=labels.runplz=1",
        "--format=json",
    ]
    if zone:
        cmd.append(f"--zones={zone}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(
            f"gcloud instances list failed (rc={r.returncode}): {(r.stderr or '').strip()[:300]}"
        )
    try:
        instances = json.loads(r.stdout)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("gcloud instances list returned malformed JSON") from exc
    # `{}` or `null` from a degraded gcloud used to fall through to an empty
    # list, which reports "no jobs" — the one answer a listing must never
    # invent. An unreadable response is an error, the same as it is for aws.
    if not isinstance(instances, list):
        raise RuntimeError("gcloud instances list returned malformed JSON")
    rows = []
    for instance in instances:
        name = instance.get("name", "")
        app_name, fn_name = split_instance_name(name)
        rows.append(
            JobRecord(
                backend="gcp",
                name=name,
                app=app_name,
                function=fn_name,
                started=instance.get("creationTimestamp", ""),
                status=instance.get("status", ""),
            )
        )
    return rows


def run(
    app,
    function,
    args,
    kwargs,
    *,
    outputs_dir: str = "out",
    detach: Optional[bool] = None,
):
    cfg = resolve_backend_config(app, "gcp", function)
    detached = cfg.detach if detach is None else bool(detach)
    iap = uses_iap(cfg)
    name = make_instance_name(app.name, function.name)
    if len(gpu_candidates(getattr(function, "gpu", None))) > 1 and not cfg.machine_type:
        shape_candidates = resolve_shapes(cfg, function)
    else:
        shape_candidates = [resolve_shape(cfg, function)]
    machine_type, accelerator = shape_candidates[0]

    print(
        f"+ gcp: instance={name} zone={cfg.zone} machine-type={machine_type}"
        + (f" accelerator={accelerator}" if accelerator else "")
        + (" no-address=true" if cfg.no_address else "")
        + (" iap=true" if iap else "")
        + (" detach=true" if detached else "")
        + f" on_finish={cfg.on_finish}",
        flush=True,
    )

    created = {"ok": False}

    def provision():
        last_exc: Optional[CloudCliError] = None
        for idx, (cand_machine, cand_accel) in enumerate(shape_candidates):
            try:
                run_cli(
                    build_create_command(
                        cfg,
                        function,
                        name=name,
                        machine_type=cand_machine,
                        accelerator=cand_accel,
                        detached=detached,
                    ),
                    label=f"gcloud compute instances create {name}",
                    timeout=900,
                    dry_run=cfg.dry_run,
                    policy=GCP_RETRY_POLICY,
                )
                break
            except CloudCliError as exc:
                if ALREADY_EXISTS in str(exc).lower():
                    # A retried create whose first attempt actually landed. The box
                    # exists and is billing, so it must be torn down — reporting
                    # "was never created" here would be actively wrong.
                    print(
                        f"+ gcp: {name} already exists — an earlier attempt landed; "
                        "continuing with it",
                        flush=True,
                    )
                    break
                last_exc = exc
                if idx + 1 < len(shape_candidates) and is_capacity_error(str(exc), "gcp"):
                    next_m, next_a = shape_candidates[idx + 1]
                    print(
                        f"+ gcp: {cand_machine}"
                        + (f" ({cand_accel})" if cand_accel else "")
                        + f" unavailable (capacity); failing over to {next_m}"
                        + (f" ({next_a})" if next_a else "")
                        + "...",
                        flush=True,
                    )
                    continue
                raise last_exc
        created["ok"] = True
        if iap:
            return _resolve_iap_ssh(cfg, name)
        _config_ssh(cfg)
        opts = SshOptions(identity_file=cfg.ssh_key_path) if cfg.ssh_key_path else None
        alias = ssh_alias(cfg, name)
        target = f"{cfg.ssh_user}@{alias}" if cfg.ssh_user else alias
        return (target, opts)

    def teardown():
        # run_on_provisioned_vm always calls teardown, including when
        # provision() died before the create landed. Deleting a name that
        # was never created would warn about a phantom billing leak.
        if not created["ok"]:
            print(
                f"+ on_finish={cfg.on_finish}: {name} was never created; nothing to tear down.",
                flush=True,
            )
            return
        apply_on_finish(cfg, name)

    if cfg.dry_run:
        # Walk the provisioning and teardown commands without dispatching:
        # there is no box to ssh to, and the point is to show what a config
        # would do before it costs anything.
        provision()
        if detached:
            print(
                f"+ [dry-run] detached mode: VM would handle on_finish={cfg.on_finish!r} "
                f"for {name} on exit",
                flush=True,
            )
        else:
            teardown()
        print("+ [dry-run] nothing was created; no dispatch attempted", flush=True)
        return

    def classify_termination() -> Optional[str]:
        if not cfg.spot or not created["ok"]:
            return None
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                name,
                f"--project={cfg.project}",
                f"--zone={cfg.zone}",
                "--format=json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if r.returncode != 0:
            return None
        try:
            info = json.loads(r.stdout)
        except (TypeError, ValueError):
            return None
        status_str = str(info.get("status", "")).upper() if isinstance(info, dict) else ""
        if status_str in ("TERMINATED", "STOPPING", "STOPPED"):
            return "PREEMPTED"
        return None

    post_exit_hook = build_vm_self_finish_hook(cfg, name) if detached else None
    manifest_extra = {
        "detached": detached,
        "gcp": {
            "instance": name,
            "project": cfg.project,
            "zone": cfg.zone,
            "on_finish": cfg.on_finish,
            "iap_tunnel": iap,
        },
    }

    run_on_provisioned_vm(
        app=app,
        function=function,
        args=args,
        kwargs=kwargs,
        backend="gcp",
        label=name,
        provision=provision,
        teardown=teardown,
        outputs_dir=outputs_dir,
        mode="docker" if cfg.use_docker else "native",
        max_runtime_seconds=cfg.max_runtime_seconds,
        max_inactivity_seconds=cfg.max_inactivity_seconds,
        inactivity_action=cfg.inactivity_action,
        ssh_ready_wait_seconds=cfg.ssh_ready_wait_seconds,
        # Re-run config-ssh while waiting on external-IP instances: the alias
        # only resolves once the instance has an external IP, which lags create.
        # IAP tunnels resolve by instance name directly and need no refresh.
        refresh_callback=None if iap else (lambda: _config_ssh(cfg, quiet=True)),
        classify_termination=classify_termination if cfg.spot else None,
        detach=detached,
        post_exit_hook=post_exit_hook,
        manifest_extra=manifest_extra,
    )
    if detached:
        print(
            f"+ gcp: detached run launched on {name} (zone={cfg.zone}, "
            f"on_finish={cfg.on_finish}); follow with `runplz status` / `runplz tail`",
            flush=True,
        )


def ssh_alias(cfg, name: str) -> str:
    """The alias `gcloud compute config-ssh` writes for this instance."""
    return f"{name}.{cfg.zone}.{cfg.project}"


def uses_iap(cfg) -> bool:
    """Whether SSH and rsync should tunnel through GCP Identity-Aware Proxy."""
    if getattr(cfg, "iap_tunnel", None) is not None:
        return bool(cfg.iap_tunnel)
    return bool(getattr(cfg, "no_address", False))


def iap_proxy_command(cfg, name: str) -> str:
    """OpenSSH ``ProxyCommand`` that tunnels port 22 over GCP IAP."""
    return (
        f"gcloud compute start-iap-tunnel {shlex.quote(name)} %p "
        f"--listen-on-stdin "
        f"--project={shlex.quote(cfg.project)} "
        f"--zone={shlex.quote(cfg.zone)} "
        f"--verbosity=warning"
    )


_SSH_FLAGS_WITH_ARG = frozenset(
    {
        "-B",
        "-b",
        "-c",
        "-D",
        "-E",
        "-e",
        "-F",
        "-I",
        "-i",
        "-J",
        "-L",
        "-l",
        "-m",
        "-O",
        "-o",
        "-p",
        "-Q",
        "-R",
        "-S",
        "-W",
        "-w",
    }
)


def parse_gcloud_ssh_dry_run(output: str) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(ssh_user, identity_file)`` from ``gcloud compute ssh --dry-run``."""
    text = (output or "").strip()
    if not text:
        return (None, None)
    # gcloud may emit warnings before the ssh command; pick the last command line.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cmd_line = next((ln for ln in reversed(lines) if "ssh" in ln), lines[-1])
    try:
        tokens = shlex.split(cmd_line)
    except ValueError:
        return (None, None)
    user: Optional[str] = None
    identity_file: Optional[str] = None
    i = 1  # skip ssh binary itself
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            break
        if tok == "-i" and i + 1 < len(tokens):
            identity_file = tokens[i + 1]
            i += 2
            continue
        if tok == "-l" and i + 1 < len(tokens):
            user = tokens[i + 1]
            i += 2
            continue
        if tok in _SSH_FLAGS_WITH_ARG and i + 1 < len(tokens):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if "@" in tok and not user:
            user = tok.split("@", 1)[0] or None
        break
    return (user, identity_file)


def build_vm_self_finish_hook(cfg, name: str) -> Optional[str]:
    """Shell snippet run on the VM after a detached workload exits.

    Tries ``gcloud compute instances delete|stop`` first, then falls back to
    the GCE metadata server REST API via ``curl`` so self-teardown still works
    on minimal images without the Cloud SDK installed.
    """
    if cfg.on_finish == "leave":
        return None
    name_q = shlex.quote(name)
    project_q = shlex.quote(cfg.project)
    zone_q = shlex.quote(cfg.zone)
    base_url = (
        f"https://compute.googleapis.com/compute/v1/projects/{cfg.project}"
        f"/zones/{cfg.zone}/instances/{name}"
    )
    token_cmd = (
        'runplz_tok=$(curl -sf -H "Metadata-Flavor: Google" '
        '"http://metadata.google.internal/computeMetadata/v1/instance/'
        'service-accounts/default/token" '
        '| sed -n \'s/.*"access_token":"\\([^"]*\\)".*/\\1/p\')'
    )
    if cfg.on_finish == "delete":
        return (
            "if command -v gcloud >/dev/null 2>&1; then "
            f"gcloud compute instances delete {name_q} "
            f"--project={project_q} --zone={zone_q} --delete-disks=all --quiet "
            ">/dev/null 2>&1 || true; "
            "elif command -v curl >/dev/null 2>&1; then "
            f"{token_cmd}; "
            '[ -n "$runplz_tok" ] && curl -sf -X DELETE '
            '-H "Authorization: Bearer $runplz_tok" '
            f"{shlex.quote(base_url)} >/dev/null 2>&1 || true; "
            "fi"
        )
    if cfg.on_finish == "stop":
        stop_url = f"{base_url}/stop"
        return (
            "if command -v gcloud >/dev/null 2>&1; then "
            f"gcloud compute instances stop {name_q} "
            f"--project={project_q} --zone={zone_q} --quiet "
            ">/dev/null 2>&1 || true; "
            "elif command -v curl >/dev/null 2>&1; then "
            f"{token_cmd}; "
            '[ -n "$runplz_tok" ] && curl -sf -X POST '
            '-H "Authorization: Bearer $runplz_tok" '
            f"{shlex.quote(stop_url)} >/dev/null 2>&1 "
            "|| sudo shutdown -h now >/dev/null 2>&1 || true; "
            "else sudo shutdown -h now >/dev/null 2>&1 || true; "
            "fi"
        )
    return None


def resolve_shapes(cfg, function) -> list[tuple]:
    """Return ordered ``(machine_type, accelerator_or_None)`` candidates (#272)."""
    if cfg.machine_type:
        return [resolve_shape(cfg, function)]
    labels = resolve_gpu_labels(function, GCP_GPUS)
    if not labels:
        return [(select_machine(function, GCP_CPU_SHAPES, cloud="GCE").name, None)]
    count = gpu_count(function)
    shapes: list[tuple] = []
    last_err: Optional[CloudCliError] = None
    for label in labels:
        entry = GCP_GPUS[label]
        try:
            selected = select_machine(
                function,
                entry.offerings,
                cloud="GCE",
                gpus=count,
                gpu_label=label,
            )
        except CloudCliError as exc:
            last_err = exc
            continue
        accel = _accelerator_value(entry.accelerator, count) if entry.attached else None
        pair = (selected.name, accel)
        if pair not in shapes:
            shapes.append(pair)
    if not shapes and last_err is not None:
        raise last_err
    return shapes


def resolve_shape(cfg, function) -> tuple:
    """Return (machine_type, accelerator_flag_value or None).

    An explicit `machine_type` wins outright — that's the escape hatch for
    shapes runplz has no table entry for.
    """
    label = resolve_gpu_label(function, GCP_GPUS)
    count = gpu_count(function)

    if cfg.machine_type:
        accelerator = cfg.accelerator
        if _has_builtin_gpus(cfg.machine_type):
            # a2/a3/g2 ship their accelerators attached. Passing
            # --accelerator on top is rejected by GCE, so drop it even when
            # the user set one explicitly — which is what the config says
            # happens ("ignored when the machine type has GPUs built in").
            if accelerator:
                print(
                    f"+ gcp: ignoring accelerator={accelerator!r} — "
                    f"{cfg.machine_type} already includes its GPUs",
                    flush=True,
                )
            return (cfg.machine_type, None)
        if accelerator is None and label:
            accelerator = GCP_GPUS[label].accelerator
        return (cfg.machine_type, _accelerator_value(accelerator, count))

    if label is None:
        return (select_machine(function, GCP_CPU_SHAPES, cloud="GCE").name, None)

    entry = GCP_GPUS[label]
    selected = select_machine(
        function,
        entry.offerings,
        cloud="GCE",
        gpus=count,
        gpu_label=label,
    )
    accelerator = None
    if entry.attached:
        accelerator = _accelerator_value(cfg.accelerator or entry.accelerator, count)
    return (selected.name, accelerator)


def _has_builtin_gpus(machine_type: str) -> bool:
    return machine_type.startswith(("a2-", "a3-", "g2-"))


def _accelerator_value(accelerator: Optional[str], count: int) -> Optional[str]:
    if not accelerator:
        return None
    return f"type={accelerator},count={count}"


_GCP_LOCAL_SSD_PARTITION_GB = 375
_GCP_VALID_LOCAL_SSD_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 24)


def local_ssd_count_for(local_nvme_gb: float) -> int:
    """Map requested GB of fast local NVMe scratch to GCE 375 GB Local SSD partitions (#266)."""
    needed = max(1, math.ceil(float(local_nvme_gb) / _GCP_LOCAL_SSD_PARTITION_GB))
    for allowed in _GCP_VALID_LOCAL_SSD_COUNTS:
        if allowed >= needed:
            return allowed
    max_gb = _GCP_VALID_LOCAL_SSD_COUNTS[-1] * _GCP_LOCAL_SSD_PARTITION_GB
    raise ValueError(
        f"local_nvme_gb={local_nvme_gb!r} exceeds GCE's maximum Local SSD attachment "
        f"({max_gb} GB across {_GCP_VALID_LOCAL_SSD_COUNTS[-1]}x{_GCP_LOCAL_SSD_PARTITION_GB} GB "
        f"NVMe partitions)."
    )


def build_create_command(
    cfg, function, *, name, machine_type, accelerator, detached: bool = False
) -> list:
    """Assemble the `gcloud compute instances create` argv."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        f"--project={cfg.project}",
        f"--zone={cfg.zone}",
        f"--machine-type={machine_type}",
        f"--image-family={cfg.image_family}",
        f"--image-project={cfg.image_project}",
        # runplz labels every box it makes so a leak is greppable in the
        # console and in billing exports.
        "--labels=runplz=1",
        "--format=json",
        "--quiet",
    ]
    if accelerator:
        cmd.append(f"--accelerator={accelerator}")
        # GPU instances cannot live-migrate; without this GCP rejects the
        # create outright.
        cmd.append("--maintenance-policy=TERMINATE")
    disk_gb = cfg.boot_disk_gb or getattr(function, "min_disk", None)
    if disk_gb:
        cmd.append(f"--boot-disk-size={int(disk_gb)}GB")
    if cfg.boot_disk_type:
        cmd.append(f"--boot-disk-type={cfg.boot_disk_type}")
    from runplz.storage.runtime import function_local_nvme_gb

    nvme_gb = function_local_nvme_gb(function)
    if nvme_gb is not None:
        for _ in range(local_ssd_count_for(nvme_gb)):
            cmd.append("--local-ssd=interface=NVME")
    if cfg.network:
        cmd.append(f"--network={cfg.network}")
    if cfg.subnet:
        cmd.append(f"--subnet={cfg.subnet}")
    if getattr(cfg, "no_address", False):
        cmd.append("--no-address")
    if cfg.service_account:
        cmd.append(f"--service-account={cfg.service_account}")
    scopes = cfg.scopes
    if scopes is None and detached and cfg.on_finish in ("delete", "stop"):
        # Default GCE scopes lack Compute Engine write access, which would
        # cause VM-side self-delete/stop to fail with HTTP 403.
        scopes = "cloud-platform"
    if scopes:
        cmd.append(f"--scopes={scopes}")
    if cfg.spot:
        cmd.append("--provisioning-model=SPOT")
        # Spot instances that GCP reclaims should stay down; a restart
        # would resume a box with no job on it and bill for it.
        cmd.append("--no-restart-on-failure")
    if detached and cfg.max_runtime_seconds and cfg.on_finish in ("delete", "stop"):
        cmd.append(f"--max-run-duration={int(cfg.max_runtime_seconds)}s")
        term_action = "DELETE" if cfg.on_finish == "delete" else "STOP"
        cmd.append(f"--instance-termination-action={term_action}")
    return cmd


def _resolve_iap_ssh(cfg, name: str) -> tuple[str, SshOptions]:
    """Prepare SSH keys/OS Login via ``gcloud compute ssh --dry-run`` and build IAP options."""
    dry_run_cmd = [
        "gcloud",
        "compute",
        "ssh",
        name,
        f"--project={cfg.project}",
        f"--zone={cfg.zone}",
        "--tunnel-through-iap",
        "--dry-run",
        "--quiet",
    ]
    result = run_cli(
        dry_run_cmd,
        label=f"gcloud compute ssh --dry-run {name}",
        timeout=120,
        dry_run=cfg.dry_run,
        check=False,
    )
    stdout = getattr(result, "stdout", "") if result is not None else ""
    parsed_user, parsed_key = parse_gcloud_ssh_dry_run(stdout)
    user = getattr(cfg, "ssh_user", None) or parsed_user
    identity_file = (
        getattr(cfg, "ssh_key_path", None) or parsed_key or "~/.ssh/google_compute_engine"
    )
    target = f"{user}@{name}" if user else name
    opts = SshOptions(
        identity_file=identity_file,
        proxy_command=iap_proxy_command(cfg, name),
    )
    return (target, opts)


def _config_ssh(cfg, *, quiet: bool = False) -> None:
    """Publish ssh aliases for the project's instances into ~/.ssh/config."""
    run_cli(
        ["gcloud", "compute", "config-ssh", f"--project={cfg.project}", "--quiet"],
        label="gcloud compute config-ssh",
        timeout=120,
        dry_run=cfg.dry_run,
        # During the ssh wait this runs every poll; a transient failure
        # there should not abort a run that is otherwise coming up fine.
        check=not quiet,
    )


def apply_on_finish(cfg, name: str) -> None:
    """Stop / delete / leave the instance per `cfg.on_finish`."""

    def _act(on_finish: str) -> None:
        verb = "delete" if on_finish == "delete" else "stop"
        cmd = [
            "gcloud",
            "compute",
            "instances",
            verb,
            name,
            f"--project={cfg.project}",
            f"--zone={cfg.zone}",
            "--quiet",
        ]
        if verb == "delete":
            # Belt and braces on the "must not leave disks behind" criterion:
            # the boot disk is auto-delete by default, but say so rather than
            # trusting the default.
            cmd.append("--delete-disks=all")
        run_cli(
            cmd,
            label=f"gcloud compute instances {verb} {name}",
            timeout=600,
            # One quick retry for a blip; every second of backoff here is
            # a second in which a Ctrl-C abandons the delete.
            policy=GCP_TEARDOWN_POLICY,
            # Without this a dry run would really delete things — the one
            # thing dry-run exists to prevent.
            dry_run=cfg.dry_run,
        )

    apply_teardown(
        on_finish=cfg.on_finish,
        target=name,
        run_action=_act,
        where=f" in {cfg.zone}",
        check_hint=(
            f"gcloud compute instances list --project={cfg.project} --filter='name={name}'"
        ),
    )


def _read_gcp_manifest(outputs_dir: Path) -> dict:
    manifest_path = Path(outputs_dir) / REMOTE_META_DIRNAME / "run.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"No run manifest at {manifest_path}.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _describe_instance_state(project: str, zone: str, instance: str) -> str:
    r = subprocess.run(
        [
            "gcloud",
            "compute",
            "instances",
            "describe",
            instance,
            f"--project={project}",
            f"--zone={zone}",
            "--format=json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if r.returncode != 0:
        err = (r.stderr or "").lower()
        if "was not found" in err or "not_found" in err or "not found" in err:
            return "DELETED"
        return "UNKNOWN"
    try:
        info = json.loads(r.stdout)
    except (TypeError, ValueError):
        return "UNKNOWN"
    if isinstance(info, dict) and info.get("status"):
        return str(info["status"]).upper()
    return "UNKNOWN"


def status(outputs_dir: Path) -> int:
    """Report status for a detached GCP run (live SSH when running, GCE state otherwise)."""
    manifest = _read_gcp_manifest(outputs_dir)
    raw_meta = manifest.get("gcp")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    instance = str(meta.get("instance") or "")
    project = str(meta.get("project") or "")
    zone = str(meta.get("zone") or "")
    on_finish = str(meta.get("on_finish") or "")

    vm_state = (
        _describe_instance_state(project, zone, instance)
        if (instance and project and zone)
        else "UNKNOWN"
    )
    if vm_state == "RUNNING" and manifest.get("target"):
        from runplz import runs

        rc = runs.status(
            outputs_dir=Path(outputs_dir),
            host_override=str(manifest["target"]),
            run_id_override=None,
            ssh_overrides=None,
        )
        print(f"instance: {instance} ({vm_state}, zone={zone}, on_finish={on_finish})")
        return rc

    lines = [
        "backend: gcp",
        f"instance: {instance or '(unknown)'} ({vm_state})",
    ]
    if project:
        lines.append(f"project: {project}")
    if zone:
        lines.append(f"zone: {zone}")
    if manifest.get("run_id"):
        lines.append(f"run_id: {manifest['run_id']}")
    if manifest.get("function"):
        lines.append(f"function: {manifest['function']}")
    if on_finish:
        lines.append(f"on_finish: {on_finish}")
    print("\n".join(lines))
    return 0


def kill(outputs_dir: Path) -> int:
    """Stop or delete a detached GCP run's VM (idempotent when already deleted)."""
    manifest = _read_gcp_manifest(outputs_dir)
    raw_meta = manifest.get("gcp")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    instance = str(meta.get("instance") or "")
    project = str(meta.get("project") or "")
    zone = str(meta.get("zone") or "")
    on_finish = str(meta.get("on_finish") or "delete")

    if on_finish == "leave" and manifest.get("target"):
        from runplz import runs

        return runs.kill(
            outputs_dir=Path(outputs_dir),
            host_override=str(manifest["target"]),
            run_id_override=None,
            ssh_overrides=None,
        )
    if not (instance and project and zone):
        print("gcp manifest is missing instance/project/zone metadata.", file=sys.stderr)
        return 2

    verb = "stop" if on_finish == "stop" else "delete"
    cmd = [
        "gcloud",
        "compute",
        "instances",
        verb,
        instance,
        f"--project={project}",
        f"--zone={zone}",
        "--quiet",
    ]
    if verb == "delete":
        cmd.append("--delete-disks=all")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        lower = err.lower()
        if "was not found" in lower or "not_found" in lower or "not found" in lower:
            print(f"gcp instance {instance}: already deleted")
            return 0
        print(err or f"gcloud compute instances {verb} {instance} failed", file=sys.stderr)
        return int(r.returncode)
    past = "stopped" if verb == "stop" else "deleted"
    print(f"gcp instance {instance}: {past} (project={project}, zone={zone})")
    return 0
