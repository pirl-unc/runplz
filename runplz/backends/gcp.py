"""GCP backend: provision a GCE VM, run one function on it, tear it down.

Shells out to `gcloud`. Auth is whatever the CLI already has — ADC or
`gcloud auth login`; runplz never touches credentials.

SSH access rides on `gcloud compute config-ssh` (for VMs with an external IP),
which writes a `NAME.ZONE.PROJECT` alias per instance into `~/.ssh/config`, or
on Identity-Aware Proxy (`gcloud compute start-iap-tunnel` via OpenSSH
`ProxyCommand`) when `no_address=True` or `iap_tunnel=True`.

With `detach=True`, runplz writes the local receipt before starting the
workload. The VM handles `on_finish` after a confirmed exit. A native GCE
runtime limit backs up the guest hook for deletion and stopping.

Networking is pinned, never created. Pass an existing `network`/`subnet`
if the default VPC isn't right; runplz will not open firewall rules for
you, and a VPC with no inbound 22 (and IAP disabled) will hang the ssh wait.
"""

import hashlib
import ipaddress
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any, Optional

from runplz import monitor, receipts
from runplz.backends.listing import JobRecord
from runplz.backends.provisioning import (
    ALREADY_EXISTS,
    GCP_CPU_SHAPES,
    GCP_GPUS,
    GCP_PINNED_CPU,
    GCP_RETRY_POLICY,
    GCP_TEARDOWN_POLICY,
    CapacityExhausted,
    CloudCliError,
    ProvisioningError,
    RetryPolicy,
    WorkerBootError,
    apply_teardown,
    gpu_count,
    is_capacity_error,
    make_instance_name,
    resolve_gpu_label,
    resolve_gpu_labels,
    run_cli,
    select_machine,
    split_instance_name,
)
from runplz.backends.registry import resolve_detach
from runplz.backends.ssh_common import (
    REMOTE_META_DIRNAME,
    SshOptions,
    run_on_provisioned_vm,
)
from runplz.backends.status import BackendStatus
from runplz.config import resolve_backend_config
from runplz.storage.runtime import function_local_nvme_gb, function_outputs

# Provider-side insurance against guest crashes or loss of API access.
_DEFAULT_DETACHED_RUNTIME = 7 * 24 * 3600

# `run` and `list_jobs` are the driver contract the registry calls; the
# rest is this driver's own testable surface.
__all__ = [
    "DEFAULT_CPU_IMAGE",
    "DEFAULT_GPU_IMAGE_580",
    "DEFAULT_GPU_IMAGE_595",
    "DEAD_BOOT_SERIAL_GRACE_SECONDS",
    "DEAD_BOOT_SERIAL_PROBE_INTERVAL_SECONDS",
    "MAX_DEAD_BOOT_REPLACEMENTS",
    "dns_fallback_script",
    "ensure_worker_dns",
    "is_serial_console_silent",
    "run",
    "ssh_alias",
    "verify_owned",
    "validate_ssh_fields",
    "resolve_private_ssh",
    "resource_not_found",
    "accelerator_value",
    "uses_iap",
    "placements",
    "placement_candidates",
    "apply_candidate",
    "placement_policy",
    "boot_disk_gb",
    "gpu_excluded",
    "placement_gpu",
    "worker_deadline",
    "validate_detached_outputs",
    "iap_proxy_command",
    "parse_gcloud_ssh_dry_run",
    "build_vm_self_finish_hook",
    "resolve_shape",
    "resolve_shapes",
    "build_create_command",
    "local_ssd_count_for",
    "apply_on_finish",
    "list_jobs",
    "publication_status",
    "status",
    "load_launch",
    "recover_publication",
    "launch_ssh_options",
    "instance_state",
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


def worker_deadline(
    cfg, detached: bool, requested: Optional[int] = None
) -> tuple[Optional[int], Optional[str]]:
    """Return the GCE duration and termination action, independent of SSH timeouts."""
    if requested is not None and (type(requested) is not int or not 30 <= requested <= 120 * 86400):
        raise ValueError("GCE worker_lifetime_seconds must be between 30 seconds and 120 days")
    if cfg.flex_start:
        if detached:
            raise ValueError("Flex-start supports attached workers only")
        requested = min(cfg.flex_start.max_run_seconds, requested or cfg.flex_start.max_run_seconds)
        if requested < 600:
            raise ValueError("Flex-start requires at least 600 seconds of worker lifetime")
    if detached:
        if cfg.max_inactivity_seconds is not None:
            raise ValueError("GCP detach does not support max_inactivity_seconds")
        if cfg.on_finish == "leave" and cfg.max_runtime_seconds is not None:
            raise ValueError("GCP detach with on_finish='leave' cannot enforce max_runtime_seconds")
    if cfg.on_finish == "leave":
        if requested is not None:
            raise ValueError("Cannot guarantee worker lifetime with on_finish='leave'")
        return None, None
    limit = requested
    if detached:
        runtime = cfg.max_runtime_seconds or _DEFAULT_DETACHED_RUNTIME
        if not 30 <= runtime <= 120 * 86400:
            raise ValueError("GCE max_runtime_seconds must be between 30 seconds and 120 days")
        limit = min(runtime, requested) if requested is not None else runtime
    if limit is None:
        return None, None
    # GCE cannot inspect delivery receipts. Preserve the persistent boot disk
    # if the guest is interrupted while it still owns the only copy.
    protect = detached and not cfg.discard_outputs
    return limit, "STOP" if protect or cfg.on_finish == "stop" else "DELETE"


def validate_detached_outputs(cfg, function) -> bool:
    """Require a recovery destination before scheduling automatic deletion."""
    durable = any(
        d.target.scheme not in ("file", "local") and d.retention == "retain" and d.required
        for d in function_outputs(function)
    )
    if not durable and cfg.on_finish == "delete" and not cfg.discard_outputs:
        raise ValueError(
            "Detached GCP deletion needs a required, retained remote outputs= "
            "destination. Set discard_outputs=True for a disposable job or "
            "use on_finish='leave' for SSH collection."
        )
    return durable


def placement_gpu(machine, accelerator):
    """Identify the selected model, including GPUs bundled with a GCE machine."""
    for name, entry in GCP_GPUS.items():
        if entry.attached:
            if accelerator and accelerator.startswith(f"type={entry.accelerator},"):
                return name
        elif any(o.name == machine for o in entry.offerings):
            return name
    return accelerator


def gpu_excluded(cfg, label):
    from runplz.backends.provisioning import resolve_gpu_in_table

    if not label:
        return False
    for raw in cfg.exclude_gpus:
        if raw.upper() == "A100" and label.startswith("A100-"):
            return True
        mapped = resolve_gpu_in_table(raw, GCP_GPUS, None)
        if not mapped:
            raise ValueError(f"Unknown excluded GCE GPU {raw!r}")
        if mapped == label:
            return True
    return False


def _boot_disk(machine, requested):
    # Bootable disk types (data-only types are intentionally excluded).
    # https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines
    # https://docs.cloud.google.com/compute/docs/general-purpose-machines
    pd = ("pd-balanced", "pd-ssd")
    hyper = ("hyperdisk-balanced",)
    family = machine.split("-", 1)[0]
    allowed = {
        "n1": (*pd, "pd-standard"),
        "n2": (*pd, "pd-standard", *hyper),
        "n2d": (*pd, "pd-standard", *hyper),
        "c2d": (*pd, "pd-standard", *hyper),
        "g2": pd,
        "a2": pd,
        "a3": hyper if machine.startswith("a3-ultragpu-") else (*pd, *hyper),
        "c3": (*hyper, *pd),
        "c4": hyper,
        "g4": hyper,
    }.get(family)
    if not allowed:
        if requested in ("balanced", "fast"):
            raise ValueError(f"No portable boot disk mapping for {machine}")
        return requested
    if requested is None:
        return None if family == "n2" else allowed[0]
    if requested in ("balanced", "fast"):
        return "pd-ssd" if requested == "fast" and "pd-ssd" in allowed else allowed[0]
    if requested not in allowed:
        raise ValueError(
            f"{machine} cannot boot from {requested}. Choose from {', '.join(allowed)}"
        )
    return requested


DEFAULT_CPU_IMAGE = ("ubuntu-os-cloud", "ubuntu-2404-lts-amd64")
DEFAULT_GPU_IMAGE_580 = ("deeplearning-platform-release", "common-cu129-ubuntu-2404-nvidia-580")
DEFAULT_GPU_IMAGE_595 = (
    "ubuntu-os-accelerator-images",
    "ubuntu-accelerator-2404-amd64-with-nvidia-595",
)


def _boot_image(cfg, label):
    """Resolve the effective image pair and GPU driver floor for one placement."""
    project, family = cfg.image_project, cfg.image_family
    requested = cfg.minimum_driver_major if label else None
    floor = max(requested or 0, 580 if label == "G4" else 0) or None
    if cfg.native_environment:
        return project or cfg.project, None, floor
    if not family:
        if not label:
            return DEFAULT_CPU_IMAGE[0], DEFAULT_CPU_IMAGE[1], None
        if not floor or floor <= 580:
            return DEFAULT_GPU_IMAGE_580[0], DEFAULT_GPU_IMAGE_580[1], floor
        if floor <= 595:
            return DEFAULT_GPU_IMAGE_595[0], DEFAULT_GPU_IMAGE_595[1], floor
        raise ValueError(
            f"No automatic GCE image for NVIDIA driver >= {floor}. "
            "Supply a compatible image_project and image_family or native_environment."
        )
    if floor and project in ("ubuntu-os-accelerator-images", "deeplearning-platform-release"):
        pinned = re.search(r"-nvidia-(\d+)$", family)
        if pinned and int(pinned[1]) < floor:
            raise ValueError(f"{family} is below the required NVIDIA driver {floor}")
    return project, family, floor


def _verify_driver(target, opts, minimum, *, timeout_s):
    """Check every reported GPU on the selected worker before staging a job."""
    from runplz.backends.ssh_common import ssh_cmd_opts

    cmd = [
        "ssh",
        *ssh_cmd_opts(opts),
        "-o",
        "BatchMode=yes",
        target,
        "nvidia-smi --query-gpu=driver_version --format=csv,noheader",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ProvisioningError(f"Cannot verify NVIDIA driver >= {minimum} on {target}") from exc
    versions = [line.strip() for line in result.stdout.splitlines()]
    if not versions or not all(re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]+)*", v) for v in versions):
        raise ProvisioningError(f"No valid NVIDIA driver report on {target}, required >= {minimum}")
    for version in versions:
        if int(version.partition(".")[0]) < minimum:
            raise ProvisioningError(
                f"NVIDIA driver {version} on {target} is below required {minimum}"
            )


def _image_registry_host(image) -> Optional[str]:
    """Return the container registry hostname from an ``Image`` base ref, if explicit."""
    base = getattr(image, "base", None) or ""
    if "/" not in base:
        return None
    head = base.split("/", 1)[0]
    if "." not in head or head == "localhost":
        return None
    host = head.split(":", 1)[0]
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        return None
    return host


def dns_fallback_script(
    hosts: tuple[str, ...] = ("storage.googleapis.com",),
    fallback_nameservers: tuple[str, ...] = ("8.8.8.8", "8.8.4.4"),
    *,
    resolv_conf: str = "/etc/resolv.conf",
    probe_port: int = 53,
) -> str:
    """Build a POSIX-sh script that verifies worker DNS and installs fallback nameservers.

    Probes each host in ``hosts`` using the worker's active resolver. When all
    resolve, emits ``DNS_OK`` without modifying ``resolv_conf``. When a lookup
    fails (e.g. a cross-region VM on a VPC with region-scoped private Cloud DNS
    root peering), probes ``fallback_nameservers`` over UDP and prepends any
    working resolvers ahead of existing nameservers in ``resolv_conf``.
    """
    probe_hosts = tuple(h for h in hosts if h and re.fullmatch(r"[A-Za-z0-9.-]+", h)) or (
        "storage.googleapis.com",
    )
    fallback_str = ",".join(fallback_nameservers)
    hosts_str = ",".join(probe_hosts)
    probe_py = (
        "import os, socket, struct, sys, threading\n"
        "hosts = sys.argv[1].split(',')\n"
        "ns_list = [n for n in sys.argv[2].split(',') if n]\n"
        "resolv = sys.argv[3]\n"
        "port = int(sys.argv[4])\n"
        # A socket timeout does not constrain the system resolver. Never let
        # a stalled NSS lookup consume the SSH deadline before the UDP probes.
        "def resolves(h):\n"
        "    ok = threading.Event()\n"
        "    def lookup():\n"
        "        try:\n"
        "            socket.getaddrinfo(h, 443, type=socket.SOCK_STREAM)\n"
        "        except OSError:\n"
        "            return\n"
        "        ok.set()\n"
        "    thread = threading.Thread(target=lookup, daemon=True)\n"
        "    thread.start()\n"
        "    thread.join(2.0)\n"
        "    return ok.is_set()\n"
        "def udp_probe(ns, host):\n"
        "    parts = host.rstrip('.').split('.')\n"
        "    labels = b''.join(bytes([len(p)]) + p.encode('ascii') for p in parts)\n"
        "    hdr = b'\\x12\\x34\\x01\\x00\\x00\\x01\\x00\\x00\\x00\\x00\\x00\\x00'\n"
        "    query = hdr + labels + b'\\x00\\x00\\x01\\x00\\x01'\n"
        "    fam = socket.AF_INET6 if ':' in ns else socket.AF_INET\n"
        "    sock = socket.socket(fam, socket.SOCK_DGRAM)\n"
        "    sock.settimeout(3.0)\n"
        "    try:\n"
        "        sock.sendto(query, (ns, port))\n"
        "        data, _ = sock.recvfrom(512)\n"
        "        ok_hdr = len(data) >= 12 and data[:2] == b'\\x12\\x34'\n"
        "        return ok_hdr and struct.unpack('!H', data[6:8])[0] > 0\n"
        "    except OSError:\n"
        "        return False\n"
        "    finally:\n"
        "        sock.close()\n"
        "failed = [h for h in hosts if not resolves(h)]\n"
        "if not failed:\n"
        "    print('DNS_OK')\n"
        "    sys.exit(0)\n"
        "working = [ns for ns in ns_list if udp_probe(ns, failed[0])]\n"
        "if not working:\n"
        "    print('DNS_UNREACHABLE=' + failed[0])\n"
        "    sys.exit(2)\n"
        "keep_other, keep_ns = [], []\n"
        "if os.path.exists(resolv):\n"
        "    with open(resolv, encoding='utf-8', errors='replace') as fh:\n"
        "        for raw in fh:\n"
        "            line = raw.strip()\n"
        "            if not line or line.startswith('#'):\n"
        "                continue\n"
        "            parts = line.split()\n"
        "            if parts[0] == 'nameserver' and len(parts) >= 2:\n"
        "                if parts[1] not in working and not parts[1].startswith('127.'):\n"
        "                    keep_ns.append(parts[1])\n"
        "            elif parts[0] in ('search', 'domain', 'options'):\n"
        "                keep_other.append(line)\n"
        "lines = [*keep_other, *(f'nameserver {n}' for n in [*working, *keep_ns])]\n"
        "print('DNS_WORKING=' + ','.join(working))\n"
        "print('DNS_CONTENT_START')\n"
        "print('\\n'.join(lines))\n"
        "print('DNS_CONTENT_END')\n"
    )
    # Replace a possible systemd-resolved symlink without touching its target.
    # Keep the original in place if staging or installation fails.
    install_py = (
        "import os, sys, tempfile\n"
        "dest = os.path.abspath(sys.argv[1])\n"
        "with tempfile.TemporaryDirectory(dir=os.path.dirname(dest)) as directory:\n"
        "    path = os.path.join(directory, 'resolv.conf')\n"
        "    with open(path, 'wb') as out:\n"
        "        out.write(sys.stdin.buffer.read())\n"
        "        os.fchmod(out.fileno(), 0o644)\n"
        "    os.replace(path, dest)\n"
    )
    sudo_prefix = "sudo " if resolv_conf == "/etc/resolv.conf" else ""
    q_resolv = shlex.quote(resolv_conf)
    q_hosts_loop = " ".join(shlex.quote(h) for h in probe_hosts)
    return (
        # A minimal image without Python can still prove healthy DNS via
        # getent. Never run an unbounded getent before Python's fallback.
        "if ! command -v python3 >/dev/null 2>&1; then "
        "if command -v getent >/dev/null 2>&1; then "
        f"ok=1; for h in {q_hosts_loop}; do "
        'getent ahosts "$h" >/dev/null 2>&1 || { ok=0; break; }; '
        "done; "
        'if [ "$ok" -eq 1 ]; then echo DNS_OK; exit 0; fi; '
        "fi; "
        f"echo DNS_UNREACHABLE={shlex.quote(probe_hosts[0])}; exit 2; "
        "fi; "
        f"out=$(python3 -c {shlex.quote(probe_py)} "
        f"{shlex.quote(hosts_str)} {shlex.quote(fallback_str)} {q_resolv} {int(probe_port)}); "
        "rc=$?; "
        'if [ "$rc" -ne 0 ]; then printf \'%s\\n\' "$out"; exit "$rc"; fi; '
        'case "$out" in DNS_OK*) printf \'%s\\n\' "$out"; exit 0;; esac; '
        "applied=$(printf '%s\\n' \"$out\" | sed -n 's/^DNS_WORKING=//p'); "
        "body=$(printf '%s\\n' \"$out\" | sed -n '/^DNS_CONTENT_START$/,/^DNS_CONTENT_END$/p' "
        "| sed '1d;$d'); "
        '[ -n "$applied" ] && [ -n "$body" ] || exit 1; '
        f"printf '%s\\n' \"$body\" | {sudo_prefix}python3 -c {shlex.quote(install_py)} "
        f"{q_resolv} || exit 1; "
        "printf 'DNS_FALLBACK_APPLIED=%s\\n' \"$applied\""
    )


def ensure_worker_dns(
    target: str,
    opts,
    *,
    hosts: tuple[str, ...] = ("storage.googleapis.com",),
    fallback_nameservers: tuple[str, ...] = ("8.8.8.8", "8.8.4.4"),
    timeout_s: int = 30,
) -> str:
    """Verify DNS resolution on a GCE worker and install fallback nameservers if needed."""
    from runplz.backends.ssh_common import ssh_cmd_opts

    script = dns_fallback_script(hosts=hosts, fallback_nameservers=fallback_nameservers)
    cmd = [
        "ssh",
        *ssh_cmd_opts(opts),
        "-o",
        "BatchMode=yes",
        target,
        script,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProvisioningError(f"Cannot verify DNS resolution on {target}") from exc
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if result.returncode == 0:
        for line in lines:
            if line == "DNS_OK":
                return "ok"
            if line.startswith("DNS_FALLBACK_APPLIED="):
                applied = line.split("=", 1)[1]
                print(
                    f"+ gcp: worker DNS lookup failed on default resolver on {target}; "
                    f"configured fallback nameservers ({applied})",
                    flush=True,
                )
                monitor.event(dns_fallback=applied)
                return "fallback"
        raise ProvisioningError(f"Unexpected DNS probe output on {target}")
    for line in lines:
        if line.startswith("DNS_UNREACHABLE="):
            host = line.split("=", 1)[1]
            raise ProvisioningError(
                f"Worker DNS lookup failed for {host} on {target} with both the default "
                f"resolver and fallback nameservers ({', '.join(fallback_nameservers)}). "
                "Check VPC Cloud DNS peering and Cloud NAT connectivity."
            )
    raise ProvisioningError(
        f"Worker DNS check failed on {target} (rc={result.returncode}): "
        f"{(result.stderr or result.stdout or '').strip()[:200]}"
    )


def placement_policy(cfg, machine, accelerator, scratch):
    """Validate a specific GCE choice and return its effective disk and network policy."""
    label = placement_gpu(machine, accelerator)
    if gpu_excluded(cfg, label):
        raise ValueError(f"Excluded GCE GPU {label}")
    if cfg.flex_start:
        from runplz.backends.provisioning import n1_attachment_counts

        entry = GCP_GPUS.get(label)
        if not entry or not (
            any(s.name == machine for s in entry.offerings)
            if not entry.attached
            else any(
                accelerator == accelerator_value(entry.accelerator, n)
                for n in n1_attachment_counts(machine, label)
            )
        ):
            raise ValueError("Flex-start requires a supported GPU machine")
    if machine in ("a3-highgpu-1g", "a3-highgpu-2g", "a3-highgpu-4g") and not (
        cfg.spot or cfg.flex_start
    ):
        raise ValueError(f"{machine} requires Spot or Flex-start")
    boot = _boot_disk(machine, cfg.boot_disk_type)
    if machine.startswith("g4-") and label != "G4":
        raise ValueError("Only full-device G4 shapes are supported")
    fixed_cpu = machine.startswith(("c3-", "c4-"))
    bundled = machine.startswith(("a3-highgpu-", "a2-ultragpu-"))
    if fixed_cpu:
        shape = GCP_PINNED_CPU.get(machine)
        if shape is None and "-lssd" in machine:
            raise ValueError(f"Unknown bundled SSD capacity for {machine}")
        capacity = shape.bundled_nvme_gb if shape else 0
        bundled = bool(capacity)
        count = capacity // 375
        if scratch and scratch > capacity:
            raise ValueError(f"{machine} has only {capacity} GiB of fixed scratch")
    elif bundled:
        count = int(machine.rsplit("-", 1)[1][:-1]) * (2 if machine.startswith("a3-") else 1)
        if scratch and scratch > count * 375:
            raise ValueError(f"{machine} has only {count * 375} GiB of bundled scratch")
    elif label == "G4" and scratch:
        count = int(machine.rsplit("-", 1)[1]) // 12
        if scratch > count * 375:
            raise ValueError(f"{machine} supports at most {count * 375} GiB of scratch")
    else:
        count = local_ssd_count_for(scratch) if scratch else 0
    image_project, image_family, driver = _boot_image(cfg, label)
    from runplz.readiness import assess

    return dict(
        readiness=assess(cfg, image_family=image_family, image_project=image_project),
        image_project=image_project,
        image_family=image_family,
        native_image_id=cfg.native_environment.image_id if cfg.native_environment else None,
        boot_type=boot or "default",
        local_ssd_gb=count * 375,
        bundled_ssd=bundled,
        nic_type="GVNIC" if fixed_cpu or machine.startswith(("a3-", "g4-")) else None,
        minimum_driver_major=driver,
        provisioning=cfg.provisioning,
        quota_class="preemptible" if cfg.spot or cfg.flex_start else "standard",
        request_valid_for_seconds=cfg.flex_start.request_valid_for_seconds
        if cfg.flex_start
        else None,
    )


def apply_candidate(cfg, candidate):
    """Apply a PlacementCandidate's zone and purchase model onto a GcpConfig copy."""
    zone = candidate.zone or cfg.zone
    if candidate.provisioning == "flex_start":
        fs = candidate.flex_start or cfg.flex_start
        if fs is None:
            raise ValueError(
                f"GCP candidate {candidate.display()} uses flex_start without FlexStart limits."
            )
        return replace(
            cfg,
            zone=zone,
            fallback_zones=(),
            spot=False,
            spot_fallback_to_on_demand=False,
            flex_start=fs,
        )
    if candidate.provisioning == "spot":
        return replace(
            cfg,
            zone=zone,
            fallback_zones=(),
            spot=True,
            spot_fallback_to_on_demand=False,
            flex_start=None,
        )
    return replace(
        cfg,
        zone=zone,
        fallback_zones=(),
        spot=False,
        spot_fallback_to_on_demand=False,
        flex_start=None,
    )


def placement_candidates(cfg, function, *, policy=None, rotation_index: int = 0):
    """Expand GCE placement candidates from ``function`` / ``cfg`` and optional ``policy``."""
    from runplz.placement import PlacementCandidate

    if policy is not None and policy.candidates:
        expanded = policy.expand("gcp", [], rotation_index=rotation_index)
        scratch = function_local_nvme_gb(function)
        validated = []
        for cand in expanded:
            if not cand.machine:
                raise ValueError(f"GCP PlacementCandidate requires machine: {cand!r}")
            zone = cand.zone or cfg.zone
            accel = cand.accelerator
            if accel and not accel.startswith("type="):
                accel = accelerator_value(accel, gpu_count(function))
            normalized = replace(cand, zone=zone, accelerator=accel)
            cand_cfg = apply_candidate(cfg, normalized)
            placement_policy(cand_cfg, normalized.machine, normalized.accelerator, scratch)
            validated.append(normalized)
        return validated

    defaults = [
        PlacementCandidate(
            provider="gcp",
            machine=machine,
            accelerator=accel,
            zone=zone,
            provisioning=cfg.provisioning,
            flex_start=cfg.flex_start,
        )
        for machine, accel, zone in placements(cfg, function)
    ]
    if policy is not None:
        expanded = policy.expand("gcp", defaults, rotation_index=rotation_index)
        scratch = function_local_nvme_gb(function)
        for cand in expanded:
            cand_cfg = apply_candidate(cfg, cand)
            placement_policy(cand_cfg, cand.machine, cand.accelerator, scratch)
        return expanded
    return defaults


def placements(cfg, function):
    shapes = resolve_shapes(cfg, function)
    for machine, accelerator in shapes:
        placement_policy(cfg, machine, accelerator, function_local_nvme_gb(function))
    return [
        (machine, accelerator, zone)
        for machine, accelerator in shapes
        for zone in (cfg.zone, *cfg.fallback_zones)
    ]


def run(
    app,
    function,
    args,
    kwargs,
    *,
    outputs_dir="out",
    detach=None,
    worker_lifetime_seconds=None,
    pool=None,
    warm_cancel=None,
):
    if pool is None:
        return _run(
            app,
            function,
            args,
            kwargs,
            outputs_dir=outputs_dir,
            detach=detach,
            worker_lifetime_seconds=worker_lifetime_seconds,
        )

    def healthy(meta):
        state = instance_state(meta)
        if state not in ("RUNNING", "STOPPED", "TERMINATED", "DELETED"):
            from runplz.workers import WorkerLost

            raise WorkerLost("Worker state is uncertain. Check the VM before replacing it.")
        return state == "RUNNING"

    with pool.call(
        function,
        outputs_dir,
        healthy,
        warm=warm_cancel is not None,
        detach=detach,
        worker_lifetime_seconds=worker_lifetime_seconds,
    ) as (worker, lease, placement):
        _run(
            app,
            function,
            args,
            kwargs,
            outputs_dir=outputs_dir,
            detach=False,
            worker_lifetime_seconds=worker.lifetime,
            worker=worker,
            lease=lease,
            placement=placement,
            preserve_at_deadline=pool.policy.preserve_on_error,
            warm_cancel=warm_cancel,
        )
        if warm_cancel is not None:
            return worker.id


# Speculative warm-up should free its slot promptly on a stalled control plane.
# Leave the provider's configured Flex-start queue window intact.
_WARM_READ_POLICY = replace(GCP_RETRY_POLICY, waits=(0, 1))
_WARM_READ_TIMEOUT = 10
_WARM_SSH_SECONDS = 180


def _owned(meta, launch_id, *, warm=False):
    info = run_cli(
        _describe_command(meta),
        label=f"verify {meta['instance']}",
        timeout=_WARM_READ_TIMEOUT if warm else 30,
        parse_json=True,
        policy=_WARM_READ_POLICY if warm else GCP_RETRY_POLICY,
    )
    return verify_owned(info, meta, launch_id)


def verify_owned(info, meta, launch_id):
    """Verify a described instance and pin its numeric identity for later checks."""
    if (
        not isinstance(info, dict)
        or not re.fullmatch(r"[0-9]+", str(info.get("id", "")))
        or not launch_id
        or meta.get("launch_id", launch_id) != launch_id
        or info.get("name") != meta["instance"]
        or not isinstance(info.get("labels"), dict)
        or info["labels"].get("runplz") != "1"
        or info["labels"].get("runplz-launch") != launch_id
        or ("instance_id" in meta and str(info["id"]) != meta["instance_id"])
    ):
        raise CloudCliError(
            f"Cannot establish ownership of {meta['instance']}. Check GCE manually."
        )
    meta.update(instance_id=str(info["id"]), launch_id=launch_id)
    return info.get("status")


def _flex_result(operation, meta, launch_id, start, warm_cancel=None):
    """Follow exactly one zonal insert. Only terminal provider errors prove rejection."""
    if isinstance(operation, list) and len(operation) == 1:
        operation = operation[0]
    if not isinstance(operation, dict):
        operation = {}
    op_name = operation.get("name")
    if not isinstance(op_name, str) or not re.fullmatch(r"operation-[a-zA-Z0-9_-]+", op_name):
        op_name = None
    zone = meta["zone"]
    deadline = start + meta["request_valid_for_seconds"] + 300
    with monitor.pending_request() as cancel:
        while True:
            monitor.event(allocation="pending", queue_elapsed_seconds=monotonic() - start)
            if op_name:
                if not isinstance(operation, dict) or operation.get("name") != op_name:
                    raise ProvisioningError("Unexpected GCE operation response")
                target = operation.get("targetLink", "")
                if (
                    not str(target).endswith(f"/zones/{zone}/instances/{meta['instance']}")
                    or operation.get("operationType", "insert") != "insert"
                    or (
                        "/projects/" in str(target)
                        and f"/projects/{meta['project']}/zones/" not in str(target)
                    )
                ):
                    raise ProvisioningError("Unexpected GCE insert target")
                # Pin the insert target even if a later poll is lost.
                if operation.get("targetId") is not None:
                    ident = str(operation["targetId"])
                    if meta.setdefault("instance_id", ident) != ident:
                        raise ProvisioningError("GCE insert target ID changed")
                if operation.get("status") == "DONE":
                    if operation.get("error"):
                        error = operation["error"]
                        errors = error.get("errors") if isinstance(error, dict) else None
                        if not isinstance(errors, list) or not all(
                            isinstance(e, dict) and isinstance(e.get("code"), str) for e in errors
                        ):
                            raise ProvisioningError("Malformed GCE insert result")
                        codes = {item["code"] for item in errors}
                        if codes and codes <= {
                            "ZONE_RESOURCE_POOL_EXHAUSTED",
                            "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS",
                        }:
                            return CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
                        if codes and all("QUOTA" in str(code) for code in codes):
                            return CloudCliError("GCE quota rejected the insert")
                        raise ProvisioningError("Unconfirmed GCE insert failure")
                    op_name = None
            if not op_name:
                state = _owned(meta, launch_id, warm=warm_cancel is not None)
                if state == "RUNNING":
                    return None
                if state not in ("PENDING", "PROVISIONING", "STAGING"):
                    raise ProvisioningError("Flex-start worker is not running")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ProvisioningError("GCE queue outcome unconfirmed after deadline")
            if warm_cancel is not None and warm_cancel.is_set():
                raise CancelledError()
            if cancel.wait(min(5, remaining)):
                break
            if op_name:
                operation = run_cli(
                    [
                        "gcloud",
                        "compute",
                        "operations",
                        "describe",
                        op_name,
                        "--project=" + meta["project"],
                        "--zone=" + zone,
                        "--format=json",
                    ],
                    label="GCE insert status",
                    timeout=_WARM_READ_TIMEOUT if warm_cancel is not None else 30,
                    parse_json=True,
                    policy=_WARM_READ_POLICY if warm_cancel is not None else GCP_RETRY_POLICY,
                )
    return None


def _missing_zonal_hardware(reason, machine, accelerator, zone):
    """Recognize only a definitive GCE rejection of this exact placement."""
    if len(reason) >= 2000:  # run_cli may have truncated another diagnostic
        return False
    match = re.fullmatch(
        r"(?:error: \(gcloud\.compute\.instances\.create\) could not fetch resource:\s*-\s*)?"
        r"(?:invalid value for field 'resource\.(?:machinetype|guestaccelerators[^']*)': "
        r"'[^'\n]*'\.\s*)?"
        r"(machine|accelerator) type (?:with name )?'?([\w-]+)'? does not exist in zone "
        r"'?([\w-]+)'?\.?",
        reason.strip(),
    )
    if not match or match[3] != zone:
        return False
    if match[1] == "machine":
        return match[2] == machine
    return bool(accelerator and accelerator.startswith(f"type={match[2]},"))


@dataclass
class _GcpRunState:
    """Mutable per-dispatch GCE instance state shared across allocate/release/teardown."""

    cfg: Any
    name: str
    launch_id: str
    meta: dict
    local_ssd: bool = False
    creation: str = "none"
    warm_ssh_deadline: Optional[float] = None


def _classify_gcp_spot_termination(cfg, name: str, creation: str) -> Optional[str]:
    """Query GCE instance state after an error to detect Spot preemption."""
    if not cfg.spot or creation != "owned":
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


def _verify_gcp_native_boot_image(cfg, name: str) -> None:
    """Confirm the created boot disk matches the requested native image ID."""
    try:
        disk = run_cli(
            [
                "gcloud",
                "compute",
                "disks",
                "describe",
                name,
                f"--zone={cfg.zone}",
                f"--project={cfg.project}",
                "--format=json(sourceImageId)",
            ],
            label="verify boot image",
            parse_json=True,
            timeout=30,
        )
        if (
            not isinstance(disk, dict)
            or str(disk.get("sourceImageId")) != cfg.native_environment.image_id
        ):
            raise ProvisioningError("Unverified native boot image")
    except (CloudCliError, OSError):
        monitor.event(setup="failed", reason="environment")
        raise


def _perform_gcp_release(
    cfg,
    name: str,
    meta: dict,
    launch_id: str,
    *,
    local_ssd: bool,
    uncertain: bool,
    preserve: bool,
    dead_boot: bool,
    worker=None,
    emit_monitor: bool = True,
) -> bool:
    """Verify ownership and execute GCE stop/delete, optionally confirming terminal state."""
    state = None
    if not cfg.dry_run and cfg.on_finish != "leave":
        try:
            if uncertain:
                # Lost create response, cancellation or failed verification.
                # Reconcile only this exact launch, never dispatch or retry it.
                _owned(meta, launch_id, warm=True)
            state = instance_state(meta)
            if state == "UNKNOWN":
                # A transport failure at retirement can strand an otherwise
                # verified worker. A fresh read must still match both pins.
                state = instance_state(meta)
        except (RuntimeError, OSError) as exc:
            if emit_monitor:
                monitor.event(teardown="unknown" if uncertain else "failed")
            print(
                f"+ WARNING: {name} in {cfg.project}/{cfg.zone} might still be billing. {exc}",
                file=sys.stderr,
            )
            return False
        if state == "DELETED":
            if emit_monitor:
                monitor.event(teardown="released")
            return True
        if state == "UNKNOWN":
            if emit_monitor:
                monitor.event(teardown="unknown")
            print(f"+ WARNING: cannot verify {name}. Check GCE billing.", file=sys.stderr)
            return False
    # Host preparation can fail before a new Docker worker has any
    # output. Keep the flag for the VM's entire lifetime, across slots.
    if worker is not None and cfg.use_docker and cfg.on_finish == "delete":
        preserve = preserve and worker.launch_attempted
    finish = replace(cfg, on_finish="stop", native_environment=None) if preserve else cfg
    if cfg.flex_start and state == "PENDING":
        finish = replace(cfg, on_finish="delete")
    if preserve:
        print(
            f"+ preserving {name} boot disk after failure. Disk charges may continue.",
            file=sys.stderr,
        )
    if local_ssd:
        released = apply_on_finish(finish, name, local_ssd=True)
    else:
        released = apply_on_finish(finish, name)
    confirm = dead_boot or uncertain or cfg.flex_start or cfg.native_environment
    if confirm and not cfg.dry_run and released:
        try:
            observed = instance_state(meta)
        except RuntimeError:
            observed = "UNKNOWN"
        released = observed == "DELETED" or (
            finish.on_finish == "stop" and observed in ("STOPPED", "TERMINATED")
        )
        if not released:
            if emit_monitor:
                monitor.event(teardown="failed", released_at=None)
            print(f"+ WARNING: unconfirmed GCE cleanup for {name}", file=sys.stderr)
    if released and emit_monitor:
        monitor.event(teardown="released")
    return released and (not dead_boot or finish.on_finish == "delete")


def _release_gcp_worker(
    state: _GcpRunState,
    *,
    worker=None,
    preserve: bool = False,
    dead_boot: bool = False,
    allow_async: bool = False,
) -> bool:
    """Release a GCE worker synchronously or in the background TeardownPool (#521)."""
    if state.creation == "retired":
        return False
    if state.creation == "none":
        print(
            f"+ on_finish={state.cfg.on_finish}: {state.name} was never created; "
            "nothing to tear down.",
            flush=True,
        )
        return False

    # The boot handler and finally block share one teardown. Never
    # reissue a delete by name if confirmation failed or identity changed.
    uncertain = state.creation == "unverified"
    state.creation = "retired"
    cfg = state.cfg
    name = state.name
    meta = dict(state.meta)
    launch_id = state.launch_id
    local_ssd = state.local_ssd

    from runplz.teardown import active_teardown_pool, is_async_teardown_active

    if (
        allow_async
        and not preserve
        and not dead_boot
        and not uncertain
        and not cfg.dry_run
        and cfg.on_finish != "leave"
        and is_async_teardown_active(cfg)
    ):
        monitor.event(teardown="requested")
        reporter = monitor.capture_teardown_reporter()
        active_teardown_pool().submit(
            backend="gcp",
            target=name,
            action=cfg.on_finish,
            zone=cfg.zone,
            release_fn=lambda: _perform_gcp_release(
                cfg,
                name,
                meta,
                launch_id,
                local_ssd=local_ssd,
                uncertain=False,
                preserve=False,
                dead_boot=False,
                worker=worker,
                emit_monitor=False,
            ),
            reporter=reporter,
        )
        return True

    return _perform_gcp_release(
        cfg,
        name,
        meta,
        launch_id,
        local_ssd=local_ssd,
        uncertain=uncertain,
        preserve=preserve,
        dead_boot=dead_boot,
        worker=worker,
        emit_monitor=True,
    )


def _try_gcp_insert_candidate(
    state: _GcpRunState,
    placement,
    base_cfg,
    candidate,
    attempt_num: int,
    waited_s: float,
    *,
    detached: bool,
    reused: bool,
    preserve_at_deadline: bool,
    worker_lifetime_seconds: Optional[int],
    worker=None,
    warm_cancel=None,
):
    """Attempt one GCE placement insert and return an :class:`AttemptOutcome`."""
    from runplz.placement import AttemptOutcome
    from runplz.planning import hardware

    if warm_cancel is not None and warm_cancel.is_set():
        raise CancelledError()
    cfg = apply_candidate(base_cfg, candidate)
    cand_machine = candidate.machine
    cand_accel = candidate.accelerator
    zone = cfg.zone
    state.cfg = cfg
    choice = placement_policy(cfg, cand_machine, cand_accel, function_local_nvme_gb(placement))
    state.local_ssd = bool(choice["local_ssd_gb"])
    if cfg.minimum_driver_major is not None:
        state.meta["minimum_driver_major"] = choice["minimum_driver_major"]
    state.meta.update(
        instance=state.name,
        zone=zone,
        machine_type=cand_machine,
        accelerator=cand_accel,
        local_ssd=state.local_ssd,
        provisioning=cfg.provisioning,
        request_valid_for_seconds=(
            cfg.flex_start.request_valid_for_seconds if cfg.flex_start else None
        ),
    )
    monitor.event(
        "provisioning",
        allocated_at=None,
        released_at=None,
        teardown="unknown",
        capacity_attempts=0 if reused else attempt_num,
        provisioning=cfg.provisioning,
        request_valid_for_seconds=state.meta["request_valid_for_seconds"],
        capacity_wait_seconds=waited_s,
        zone=zone,
        region=zone.rsplit("-", 1)[0],
        machine=cand_machine,
        **hardware("gcp", cand_machine, cand_accel),
    )
    if cfg.readiness:
        readiness_status = choice["readiness"]["status"]
        monitor.event(readiness=readiness_status)
        if readiness_status != "ready":
            monitor.event(
                setup="failed",
                reason="environment",
                allocation="rejected",
                no_worker_created=1,
            )
            raise ProvisioningError(
                f"Environment setup blocked by {readiness_status} readiness evidence"
            )
    if worker is not None and reused:
        state.creation = "owned"
        monitor.event(
            allocated_at=worker.allocated_at,
            allocation="reused",
            no_worker_created=0,
        )
        return AttemptOutcome("allocated", value=("reused", worker.connection))

    command = build_create_command(
        cfg,
        placement,
        name=state.name,
        machine_type=cand_machine,
        accelerator=cand_accel,
        detached=detached,
        launch_id=state.launch_id,
        preserve_at_deadline=preserve_at_deadline,
        worker_lifetime_seconds=worker_lifetime_seconds,
    )
    # Only rejection or confirmed deletion gets us to another
    # insert. Keep the dict shared with the receipt, but scope
    # every identity pin to this insert, including replacements.
    state.meta.pop("instance_id", None)
    state.meta.pop("launch_id", None)
    start = monotonic()
    if not cfg.dry_run:
        state.creation = "unverified"
    failure = None
    operation = None
    try:
        operation = run_cli(
            command,
            label=f"gcloud compute instances create {state.name}",
            timeout=max(
                900,
                (cfg.flex_start.request_valid_for_seconds if cfg.flex_start else 0) + 300,
            ),
            dry_run=cfg.dry_run,
            parse_json=True,
            # A lost response must not be followed by a second allocation.
            policy=RetryPolicy(),
        )
    except CloudCliError as exc:
        reason = str(exc).lower().split("  stderr: ", 1)[-1]
        if "returned output that is not json" in reason:
            # A malformed response may describe an accepted request.
            monitor.event(allocation="uncertain", reason="transport")
        elif _missing_zonal_hardware(reason, cand_machine, cand_accel, zone):
            state.creation = "none"
            monitor.event(allocation="rejected", reason="validation", no_worker_created=1)
            print(f"+ gcp: skipping unsupported {cand_machine} in {zone}", flush=True)
            return AttemptOutcome("unsupported", error=exc)
        elif exc.kind in ("quota", "validation"):
            failure = exc
        elif (
            ALREADY_EXISTS in reason
            or "timed out" in reason
            or GCP_RETRY_POLICY.transient(reason.replace("try again", ""))
            or "timeout" in reason
        ):
            print(f"+ gcp: verifying uncertain create for {state.name} in {zone}", flush=True)
            monitor.event(allocation="uncertain", reason="transport")
        elif len(reason) < 2000 and is_capacity_error(reason, "gcp"):
            failure = exc
        else:
            raise
    if cfg.flex_start and not cfg.dry_run and failure is None:
        # Errors from a status read cannot establish that the insert failed.
        failure = _flex_result(operation, state.meta, state.launch_id, start, warm_cancel)
        monitor.event(queue_elapsed_seconds=monotonic() - start)
    if failure is None:
        return AttemptOutcome("allocated", value=("created", operation))
    state.creation = "none"
    if failure.kind == "quota":
        monitor.event(allocation="rejected", reason="quota")
        return AttemptOutcome("quota", error=failure)
    monitor.event(
        allocation="rejected",
        reason=failure.kind,
        no_worker_created=1 if failure.kind == "capacity" else None,
    )
    if failure.kind != "capacity":
        raise failure
    print(f"+ gcp: {cand_machine} unavailable in {zone}", flush=True)
    return AttemptOutcome("capacity", error=failure)


def _allocate_gcp_worker(
    state: _GcpRunState,
    *,
    app,
    function,
    placement,
    candidates: list,
    policy,
    detached: bool,
    private_ssh: bool,
    reused: bool,
    preserve_at_deadline: bool,
    worker_lifetime_seconds: Optional[int],
    worker,
    warm_cancel,
    release_fn,
) -> tuple:
    """Run provider-agnostic failover allocation, ownership checks, and dead-boot retry."""
    from runplz.placement import StockoutLedger, failover_allocate
    from runplz.teardown import active_teardown_pool

    def warm_ssh_budget():
        assert worker is not None
        remaining = min(_WARM_SSH_SECONDS, state.cfg.ssh_ready_wait_seconds, worker.remaining())
        if state.warm_ssh_deadline is not None:
            remaining = min(remaining, state.warm_ssh_deadline - monotonic())
        if remaining <= 0:
            raise ProvisioningError("SSH readiness deadline expired during warm-up")
        return math.ceil(remaining)

    base_cfg = state.cfg
    ledger = getattr(app, "stockout_ledger", None)
    if ledger is None or reused:
        ledger = StockoutLedger(clock=lambda: monotonic())
    wait_budget = (
        policy.capacity_wait_seconds
        if policy is not None and policy.capacity_wait_seconds > 0
        else base_cfg.capacity_wait_seconds
    )
    stockout_cd = policy.stockout_cooldown_seconds if policy is not None else 300.0
    quota_cd = policy.quota_cooldown_seconds if policy is not None else 60.0
    dead_boot_cd = policy.dead_boot_cooldown_seconds if policy is not None else 600.0
    max_boot_replacements = (
        policy.max_dead_boot_replacements if policy is not None else MAX_DEAD_BOOT_REPLACEMENTS
    )
    failover_on_quota = bool(policy.failover_on_quota) if policy is not None else False
    has_explicit_policy = policy is not None and bool(policy.candidates or policy.purchase_models)

    def _drain_same_zone_quota(cand) -> bool:
        zone = cand.zone or base_cfg.zone
        if active_teardown_pool().pending_count(backend="gcp", zone=zone) > 0:
            print(
                f"+ gcp: quota limit in {zone} with pending background teardowns; "
                "waiting for same-zone deletions to complete before retrying",
                flush=True,
            )
            active_teardown_pool().wait(backend="gcp", zone=zone)
            return True
        return False

    boot_replacements = 0
    while True:

        def _try_one(cand, attempt_num, waited_s):
            return _try_gcp_insert_candidate(
                state,
                placement,
                base_cfg,
                cand,
                attempt_num,
                waited_s,
                detached=detached,
                reused=reused,
                preserve_at_deadline=preserve_at_deadline,
                worker_lifetime_seconds=worker_lifetime_seconds,
                worker=worker,
                warm_cancel=warm_cancel,
            )

        try:
            chosen, result_pair, _, _ = failover_allocate(
                candidates,
                try_candidate=_try_one,
                ledger=ledger,
                capacity_wait_seconds=wait_budget,
                stockout_cooldown_seconds=stockout_cd,
                quota_cooldown_seconds=quota_cd,
                failover_on_quota=failover_on_quota,
                on_quota_wait=_drain_same_zone_quota,
                clock=lambda: monotonic(),
                uniform_fn=lambda lo, hi: random.uniform(lo, hi),
                provider_label="gcp",
            )
        except CapacityExhausted as spot_exc:
            if (
                base_cfg.spot
                and base_cfg.spot_fallback_to_on_demand
                and not reused
                and not has_explicit_policy
            ):
                on_demand_cands = [
                    replace(c, provisioning="on_demand", flex_start=None)
                    for c in candidates
                    if c.machine not in ("a3-highgpu-1g", "a3-highgpu-2g", "a3-highgpu-4g")
                ]
                if not on_demand_cands:
                    raise
                print("+ gcp: Spot capacity exhausted; falling back to on-demand", flush=True)
                chosen, result_pair, _, _ = failover_allocate(
                    on_demand_cands,
                    try_candidate=_try_one,
                    ledger=ledger,
                    capacity_wait_seconds=0,
                    stockout_cooldown_seconds=stockout_cd,
                    quota_cooldown_seconds=quota_cd,
                    failover_on_quota=failover_on_quota,
                    on_quota_wait=_drain_same_zone_quota,
                    clock=lambda: monotonic(),
                    uniform_fn=lambda lo, hi: random.uniform(lo, hi),
                    provider_label="gcp",
                    prior_attempts=spot_exc.attempts,
                    prior_waited_seconds=spot_exc.waited_seconds,
                )
            else:
                raise

        kind, payload = result_pair
        if kind == "reused":
            return payload
        operation = payload
        cfg = state.cfg
        if not cfg.dry_run and not cfg.flex_start:
            # A synchronous insert may return the new VM. Pin its ID,
            # but always require live launch labels before dispatch.
            if isinstance(operation, list) and len(operation) == 1:
                operation = operation[0]
            if isinstance(operation, dict) and operation.get("name") == state.name:
                if operation.get("id") is not None:
                    state.meta["instance_id"] = str(operation["id"])
            _owned(state.meta, state.launch_id, warm=warm_cancel is not None)
        state.creation = "owned"
        if not cfg.dry_run:
            if worker is not None and cfg.flex_start:
                worker.started = monotonic()
            monitor.event(allocated=True, reason="unknown")
        if cfg.native_environment and not cfg.dry_run:
            _verify_gcp_native_boot_image(cfg, state.name)
        if warm_cancel is not None and warm_cancel.is_set():
            raise CancelledError()
        ssh_cfg = cfg
        if warm_cancel is not None:
            # Registration and the final SSH probe share one budget per
            # VM, starting only once the provider has allocated it.
            state.warm_ssh_deadline = monotonic() + min(
                _WARM_SSH_SECONDS, cfg.ssh_ready_wait_seconds
            )
            ssh_cfg = replace(cfg, ssh_ready_wait_seconds=warm_ssh_budget())
        if private_ssh:
            try:
                connection = resolve_private_ssh(ssh_cfg, state.name)
            except WorkerBootError as boot_exc:
                monitor.event(
                    allocation="boot_failed",
                    reason=boot_exc.reason,
                    zone=cfg.zone,
                    machine=state.meta["machine_type"],
                )
                if not release_fn(dead_boot=True):
                    raise WorkerBootError(
                        str(boot_exc), worker_released=False, reason=boot_exc.reason
                    ) from boot_exc
                ledger.record_dead_boot(chosen, cooldown_seconds=dead_boot_cd)
                if boot_replacements < max_boot_replacements and not (
                    warm_cancel is not None and warm_cancel.is_set()
                ):
                    boot_replacements += 1
                    old_name = state.name
                    state.name = make_instance_name(app.name, function.name)
                    state.launch_id = uuid.uuid4().hex
                    print(
                        f"+ gcp: dead-boot worker {old_name} confirmed deleted; "
                        f"launching replacement {state.name} "
                        f"({boot_replacements}/{max_boot_replacements})",
                        flush=True,
                    )
                    continue
                raise WorkerBootError(
                    str(boot_exc), worker_released=True, reason=boot_exc.reason
                ) from boot_exc
        else:
            _config_ssh(ssh_cfg)
            connection = (ssh_alias(cfg, state.name), None)
        if worker is not None:
            import time

            worker.connection = connection
            worker.meta = state.meta
            worker.allocated_at = time.time()
            worker.release = release_fn
        return connection


def _warm_gcp_worker(
    state: _GcpRunState,
    *,
    function,
    placement,
    worker,
    warm_cancel,
    private_ssh: bool,
    needs_verify: bool,
    provision_fn,
    verify_worker_fn,
    teardown_fn,
) -> None:
    """Prepare one pooled GCE worker asynchronously without dispatching a job."""
    from runplz.backends import ssh_common as ssh

    def warm_ssh_budget():
        assert worker is not None
        remaining = min(_WARM_SSH_SECONDS, state.cfg.ssh_ready_wait_seconds, worker.remaining())
        if state.warm_ssh_deadline is not None:
            remaining = min(remaining, state.warm_ssh_deadline - monotonic())
        if remaining <= 0:
            raise ProvisioningError("SSH readiness deadline expired during warm-up")
        return math.ceil(remaining)

    def budget():
        assert worker is not None
        if warm_cancel.is_set():
            raise CancelledError()
        seconds = int(worker.remaining())
        if seconds < 1:
            raise ProvisioningError("Worker lifetime expired during warm-up")
        return seconds

    def refresh():
        _config_ssh(replace(state.cfg, ssh_ready_wait_seconds=warm_ssh_budget()), quiet=True)

    try:
        target, opts = provision_fn()
        ssh.wait_until_ssh_reachable(
            target,
            ssh_opts=opts,
            max_wait_s=min(budget(), warm_ssh_budget()),
            refresh_callback=None if private_ssh else refresh,
        )
        if needs_verify:
            verify_worker_fn(target, opts, min(budget(), 60))
        assert worker is not None
        scratch = None
        if function_local_nvme_gb(placement) is not None:
            scratch = ssh.prepare_local_nvme_scratch(target, ssh_opts=opts)
        worker.cache_dir = ssh.worker_cache_dir(worker.id, scratch)
        if state.cfg.native_environment:
            worker.cache_python = state.cfg.native_environment.python
            command = (
                "command -v rsync >/dev/null && " + state.cfg.native_environment.check_command()
            )
        else:
            ssh.ensure_docker(target, timeout_s=min(budget(), 420), ssh_opts=opts)
            base = function.image.base
            if not base:
                budget()
                return
            command = "sudo docker pull -- " + shlex.quote(base)
        ssh.ssh_exec(target, command, ssh_opts=opts, timeout_s=budget())
        budget()
    finally:
        teardown_fn()


def _run(
    app,
    function,
    args,
    kwargs,
    *,
    outputs_dir: str = "out",
    detach: Optional[bool] = None,
    worker_lifetime_seconds: Optional[int] = None,
    worker=None,
    preserve_at_deadline=False,
    lease=None,
    placement=None,
    warm_cancel=None,
):
    placement = placement or function
    cfg = resolve_backend_config(app, "gcp", function)
    detached = resolve_detach("gcp", detach, cfg.detach)
    if detached and cfg.native_environment:
        raise ProvisioningError("Offline native workers require attached execution")
    limit, action = worker_deadline(cfg, detached, worker_lifetime_seconds)
    iap = uses_iap(cfg)
    private_ssh = iap or cfg.no_address or bool(cfg.ssh_key_path or cfg.ssh_user)
    if private_ssh:
        validate_ssh_fields(cfg)
    if detached and cfg.on_finish != "leave":
        durable = validate_detached_outputs(cfg, function)
        print(
            f"+ gcp: provider runtime limit {limit}s from VM startup ({action}). "
            f"Ensure the VM service account can {cfg.on_finish} the instance.",
            flush=True,
        )
        if not durable:
            print(
                "+ WARNING: VM-local outputs will be inaccessible after teardown. "
                "Set outputs= to durable storage or use on_finish='leave' for SSH collection.",
                file=sys.stderr,
                flush=True,
            )
    reused = worker is not None and worker.connection is not None
    name = worker.meta["instance"] if reused else make_instance_name(app.name, function.name)
    policy = (
        app.resolve_placement_policy("gcp", function)
        if hasattr(app, "resolve_placement_policy")
        else cfg.placement_policy
    )
    rotation = app.next_placement_rotation() if hasattr(app, "next_placement_rotation") else 0
    if reused:
        from runplz.placement import PlacementCandidate

        cfg = replace(cfg, zone=worker.meta["zone"], fallback_zones=())
        candidates = [
            PlacementCandidate(
                provider="gcp",
                machine=worker.meta["machine_type"],
                accelerator=worker.meta["accelerator"],
                zone=cfg.zone,
                provisioning=cfg.provisioning,
                flex_start=cfg.flex_start,
            )
        ]
    else:
        candidates = placement_candidates(cfg, placement, policy=policy, rotation_index=rotation)
    first_cand = candidates[0]
    machine_type, accelerator = first_cand.machine, first_cand.accelerator
    if cfg.dry_run or len(candidates) > 1:
        mixed_models = len({c.provisioning for c in candidates}) > 1
        for i, cand in enumerate(candidates, 1):
            gpu = placement_gpu(cand.machine, cand.accelerator)
            suffix = f" provisioning={cand.provisioning}" if mixed_models else ""
            print(
                f"+ gcp: placement {i}: {cand.machine} gpu={gpu} zone={cand.zone}{suffix}",
                flush=True,
            )

    print(
        f"+ gcp: instance={name} zone={cfg.zone} machine-type={machine_type}"
        + (f" accelerator={accelerator}" if accelerator else "")
        + (" no-address=true" if cfg.no_address else "")
        + (" iap=true" if iap else "")
        + (" detach=true" if detached else "")
        + f" on_finish={cfg.on_finish}",
        flush=True,
    )

    local_ssd = function_local_nvme_gb(placement) is not None
    meta = {
        "instance": name,
        "project": cfg.project,
        "zone": cfg.zone,
        "on_finish": cfg.on_finish,
        "provisioning": cfg.provisioning,
        "request_valid_for_seconds": cfg.flex_start.request_valid_for_seconds
        if cfg.flex_start
        else None,
        "iap_tunnel": iap,
        "local_ssd": local_ssd,
        "worker_lifetime_seconds": limit,
        "termination_action": action,
        "protected_outputs": detached and not cfg.discard_outputs and cfg.on_finish == "delete",
    }
    if worker is not None:
        if preserve_at_deadline:
            meta.update(termination_action="STOP", protected_outputs=True)
        if reused:
            meta.update(worker.meta)
    state = _GcpRunState(
        cfg=cfg,
        name=name,
        launch_id=uuid.uuid4().hex,
        meta=meta,
        local_ssd=local_ssd,
    )
    submission = {}

    def record_launch(host_out, manifest, opts):
        _save_launch(host_out, manifest, opts, function_outputs(function))
        submission.update({key: manifest[key] for key in ("run_id", "backend", "target", "gcp")})
        submission["launch_state"] = "submitted"

    def release(preserve=False, *, dead_boot=False, allow_async=False):
        return _release_gcp_worker(
            state,
            worker=worker,
            preserve=preserve,
            dead_boot=dead_boot,
            allow_async=allow_async,
        )

    def provision():
        try:
            return _allocate_gcp_worker(
                state,
                app=app,
                function=function,
                placement=placement,
                candidates=candidates,
                policy=policy,
                detached=detached,
                private_ssh=private_ssh,
                reused=reused,
                preserve_at_deadline=preserve_at_deadline,
                worker_lifetime_seconds=worker_lifetime_seconds,
                worker=worker,
                warm_cancel=warm_cancel,
                release_fn=release,
            )
        except (CapacityExhausted, ProvisioningError):
            raise
        except (CloudCliError, OSError) as exc:
            if state.creation == "unverified":
                monitor.event(allocation="uncertain", reason="transport")
            # A job-level retry cannot safely replay a create or an
            # inconclusive ownership check, even for a single placement.
            raise ProvisioningError(str(exc)) from exc

    def teardown():
        if worker is None or worker.connection is None:
            allow_async = sys.exc_info()[0] is None and worker is None
            release(allow_async=allow_async)

    if cfg.dry_run:
        # Walk the provisioning and teardown commands without dispatching:
        # there is no box to ssh to, and the point is to show what a config
        # would do before it costs anything.
        provision()
        if detached:
            print(
                f"+ [dry-run] detached mode: VM would handle on_finish={state.cfg.on_finish!r} "
                f"for {state.name} on exit",
                flush=True,
            )
        else:
            teardown()
        print("+ [dry-run] nothing was created; no dispatch attempted", flush=True)
        return

    dns_hosts = ("storage.googleapis.com",)
    reg_host = _image_registry_host(getattr(function, "image", None))
    if reg_host and reg_host not in dns_hosts:
        dns_hosts = (*dns_hosts, reg_host)

    def verify_worker(target, opts, timeout_s=60):
        minimum = state.meta.get("minimum_driver_major")
        if minimum is not None:
            _verify_driver(target, opts, minimum, timeout_s=timeout_s)
        if state.cfg.dns_fallback_nameservers:
            ensure_worker_dns(
                target,
                opts,
                hosts=dns_hosts,
                fallback_nameservers=state.cfg.dns_fallback_nameservers,
                timeout_s=min(timeout_s, 30),
            )

    needs_verify = cfg.minimum_driver_major is not None or bool(cfg.dns_fallback_nameservers)
    if warm_cancel is not None:
        _warm_gcp_worker(
            state,
            function=function,
            placement=placement,
            worker=worker,
            warm_cancel=warm_cancel,
            private_ssh=private_ssh,
            needs_verify=needs_verify,
            provision_fn=provision,
            verify_worker_fn=verify_worker,
            teardown_fn=teardown,
        )
        return

    def guest_hook():
        return build_vm_self_finish_hook(
            state.cfg,
            state.name,
            local_ssd=state.local_ssd,
            required_outputs=tuple(d.name for d in function_outputs(function) if d.required),
        )

    # The selected zone/instance is not known until provision() returns.
    post_exit_hook = (
        (guest_hook if (cfg.fallback_zones or private_ssh or len(candidates) > 1) else guest_hook())
        if detached
        else None
    )
    manifest_extra = {"detached": detached, "gcp": state.meta}
    if worker is not None:
        manifest_extra["worker"] = lease

    run_on_provisioned_vm(
        app=app,
        function=function,
        args=args,
        kwargs=kwargs,
        backend="gcp",
        label=state.name,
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
        refresh_callback=None if private_ssh else (lambda: _config_ssh(state.cfg, quiet=True)),
        verify_worker=verify_worker if needs_verify else None,
        classify_termination=(
            (lambda: _classify_gcp_spot_termination(state.cfg, state.name, state.creation))
            if cfg.spot
            else None
        ),
        detach=detached,
        post_exit_hook=post_exit_hook,
        manifest_extra=manifest_extra,
        worker=worker,
        record_launch=record_launch if detached or iap else None,
    )
    if detached:
        print(
            f"+ gcp: detached run launched on {state.name} (zone={state.cfg.zone}, "
            f"on_finish={state.cfg.on_finish}); follow with `runplz status` / `runplz tail`",
            flush=True,
        )
        return submission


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
    validate_ssh_fields(cfg)
    if not re.fullmatch(r"[a-z][a-z0-9-]*", name):
        raise ValueError("Invalid IAP instance name")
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


# The VM host may only have system Python (Docker jobs). Fail closed on
# malformed receipts, stale runs, incomplete destination sets or a missing interpreter.
_PUBLICATION_CHECK = """
import json, sys
path, run, names = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    receipt = json.load(f)
required = sorted(json.loads(names))
published = []
for d in receipt["destinations"]:
    if d["required"] is True:
        if d["status"] != "published" or not d.get("manifest_uri"):
            sys.exit(1)
        published.append(d["name"])
sys.exit(0 if required and sorted(published) == required
    and receipt["schema_version"] == 2 and receipt["delivery_ok"] is True
    and receipt["run_id"] == run and receipt["attempt_id"] == "detached" else 1)
"""


def build_vm_self_finish_hook(
    cfg, name: str, *, local_ssd: bool = False, required_outputs: tuple[str, ...] = ()
) -> Optional[str]:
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
    delete = cfg.on_finish == "delete"
    verb = "delete" if delete else "stop"
    method = "DELETE" if delete else "POST"
    url = shlex.quote(base_url if delete else base_url + "/stop")
    disks = " --delete-disks=all" if delete else ""
    if local_ssd and not delete:
        url = shlex.quote(base_url + "/stop?discardLocalSsd=true")
        disks = " --discard-local-ssd=true"
    guard = ""
    if delete and not cfg.discard_outputs:
        from runplz.storage.publication import PUBLICATION_RECEIPT_RELPATH

        # Docker may write the atomic 0600 receipt as root. Run only the
        # fixed, isolated validator as root in that case. Never source it.
        guard = rf"""
  local receipt="$RUNPLZ_WORKER_OUT/{PUBLICATION_RECEIPT_RELPATH}"
  local -a reader=(python3 -IS)
  if [[ -f "$receipt" && ! -r "$receipt" ]]; then
    reader=(sudo -n /usr/bin/python3 -IS)
  fi
  if ! "${{reader[@]}}" -c {shlex.quote(_PUBLICATION_CHECK)} \
    "$receipt" "$RUNPLZ_RUN_ID" {shlex.quote(json.dumps(required_outputs))}; then
    runplz_event publication_unconfirmed || true
    echo "runplz: publication unconfirmed. Use runplz collect --vm-local." >&2
    return 0
  fi"""
    # Keep diagnostics in run_driver.log. Avoid exposing the bearer token
    # in argv, and let an installed but broken CLI fall through to REST.
    return rf"""
runplz_finish() {{{guard}
  for attempt in 1 2 3; do
    if command -v gcloud >/dev/null 2>&1 &&
       timeout 60 gcloud compute instances {verb} {name_q} --project={project_q} \
         --zone={zone_q}{disks} --quiet; then
      return 0
    fi
    if command -v curl >/dev/null 2>&1 &&
       tok=$(curl -fsS --max-time 10 -H "Metadata-Flavor: Google" \
       http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token |
         sed -n 's/.*"access_token"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p') &&
       [ -n "$tok" ] &&
       printf 'Authorization: Bearer %s\n' "$tok" |
         curl -fsS --max-time 30 -X {method} -H @- {url}; then
      return 0
    fi
    echo "runplz: VM {verb} attempt $attempt failed" >&2
    sleep "$attempt"
  done
  echo "runplz: VM {verb} failed, attempting shutdown. Check retained disks." >&2
  runplz_event self_teardown_failed || true
  sudo -n shutdown -h now
}}
runplz_finish
"""


def resolve_shapes(cfg, function) -> list[tuple]:
    """Return ordered ``(machine_type, accelerator_or_None)`` candidates (#272)."""
    if cfg.machine_type or cfg.accelerator:
        return [resolve_shape(cfg, function)]
    labels = resolve_gpu_labels(function, GCP_GPUS)
    if not labels:
        return [(select_machine(function, GCP_CPU_SHAPES, cloud="GCE").name, None)]
    count = gpu_count(function)
    shapes: list[tuple] = []
    last_err: Optional[CloudCliError] = None
    for label in labels:
        if gpu_excluded(cfg, label):
            continue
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
        accel = accelerator_value(entry.accelerator, count) if entry.attached else None
        pair = (selected.name, accel)
        if pair not in shapes:
            shapes.append(pair)
    if not shapes:
        raise last_err or CloudCliError("All requested GCE GPUs are excluded")
    return shapes


def _pinned_gpu_label(accelerator, function):
    """Select the host family from a standalone provider accelerator pin."""
    for label, entry in GCP_GPUS.items():
        if entry.accelerator != accelerator:
            continue
        minimum = getattr(function, "min_gpu_memory", None)
        if minimum and entry.vram_gb < minimum:
            raise CloudCliError(f"Pinned {label} cannot meet min_gpu_memory={minimum}")
        if getattr(function, "gpu", None) and label not in resolve_gpu_labels(function, GCP_GPUS):
            raise CloudCliError(
                f"Pinned accelerator {accelerator!r} conflicts with gpu={function.gpu!r}"
            )
        return label
    raise CloudCliError(
        f"Unknown GCE accelerator {accelerator!r}. Supply machine_type for a custom placement."
    )


def resolve_shape(cfg, function) -> tuple:
    """Return (machine_type, accelerator_flag_value or None).

    An explicit `machine_type` wins outright — that's the escape hatch for
    shapes runplz has no table entry for.
    """
    from runplz.backends.provisioning import validate_pinned_machine

    count = gpu_count(function)
    label = (
        _pinned_gpu_label(cfg.accelerator, function)
        if cfg.accelerator and not cfg.machine_type
        else resolve_gpu_label(function, GCP_GPUS)
    )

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
            validate_pinned_machine("gcp", cfg.machine_type, function)
            return (cfg.machine_type, None)
        if accelerator is None and label:
            accelerator = GCP_GPUS[label].accelerator
        validate_pinned_machine("gcp", cfg.machine_type, function, accelerator)
        return (cfg.machine_type, accelerator_value(accelerator, count))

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
        accelerator = accelerator_value(cfg.accelerator or entry.accelerator, count)
    return (selected.name, accelerator)


def _has_builtin_gpus(machine_type: str) -> bool:
    return machine_type.startswith(("a2-", "a3-", "g2-", "g4-"))


def accelerator_value(accelerator: Optional[str], count: int) -> Optional[str]:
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


def boot_disk_gb(cfg, function):
    """Return the whole GB requested for the GCE boot disk, or the image default."""
    size = cfg.boot_disk_gb or getattr(function, "min_disk", None)
    return math.ceil(size) if size else None


def build_create_command(
    cfg,
    function,
    *,
    name,
    machine_type,
    accelerator,
    detached: bool = False,
    launch_id: Optional[str] = None,
    preserve_at_deadline: bool = False,
    worker_lifetime_seconds: Optional[int] = None,
) -> list:
    """Assemble the `gcloud compute instances create` argv."""
    policy = placement_policy(cfg, machine_type, accelerator, function_local_nvme_gb(function))
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        f"--project={cfg.project}",
        f"--zone={cfg.zone}",
        f"--machine-type={machine_type}",
        *(
            ["--image=" + cfg.native_environment.image, "--boot-disk-auto-delete"]
            if cfg.native_environment
            else ["--image-family=" + policy["image_family"]]
        ),
        "--image-project=" + policy["image_project"],
        # runplz labels every box it makes so a leak is greppable in the
        # console and in billing exports.
        "--labels=runplz=1" + (f",runplz-launch={launch_id}" if launch_id else ""),
        "--format=json",
        "--quiet",
    ]
    if accelerator:
        cmd.append(f"--accelerator={accelerator}")
    if accelerator or _has_builtin_gpus(machine_type):
        # GPU instances cannot live-migrate; without this GCP rejects the
        # create outright.
        cmd.append("--maintenance-policy=TERMINATE")
    disk_gb = boot_disk_gb(cfg, function)
    if disk_gb:
        cmd.append(f"--boot-disk-size={disk_gb}GB")
    if policy["boot_type"] != "default":
        cmd.append("--boot-disk-type=" + policy["boot_type"])
    nvme_gb = policy["local_ssd_gb"]
    if not policy["bundled_ssd"]:
        cmd.extend(["--local-ssd=interface=NVME"] * (nvme_gb // 375))
    if policy["nic_type"]:
        interface = ["nic-type=GVNIC"]
        for key, value in (("network", cfg.network), ("subnet", cfg.subnet)):
            if value:
                if "," in value:
                    raise ValueError("Invalid network interface value")
                interface.append(f"{key}={value}")
        if cfg.no_address:
            interface.append("no-address")
        cmd.append("--network-interface=" + ",".join(interface))
    else:
        if cfg.network:
            cmd.append(f"--network={cfg.network}")
        if cfg.subnet:
            cmd.append(f"--subnet={cfg.subnet}")
        if cfg.no_address:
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
    if cfg.flex_start:
        cmd.extend(
            [
                "--provisioning-model=FLEX_START",
                f"--request-valid-for-duration={cfg.flex_start.request_valid_for_seconds}s",
                "--no-restart-on-failure",
                "--async",
            ]
        )
    if cfg.spot:
        cmd.append("--provisioning-model=SPOT")
        # Spot instances that GCP reclaims should stay down; a restart
        # would resume a box with no job on it and bill for it.
        cmd.append("--no-restart-on-failure")
    limit, term_action = worker_deadline(cfg, detached, worker_lifetime_seconds)
    if limit is not None:
        if preserve_at_deadline:
            term_action = "STOP"
        cmd.append(f"--max-run-duration={limit}s")
        cmd.append(f"--instance-termination-action={term_action}")
        if nvme_gb and term_action == "STOP":
            cmd.append("--discard-local-ssds-at-termination-timestamp=true")
    return cmd


def validate_ssh_fields(cfg):
    for field in (cfg.zone, cfg.project):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", field):
            raise ValueError("Invalid GCP project or zone")
    user = getattr(cfg, "ssh_user", None)
    if user and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", user):
        raise ValueError("Invalid GCP ssh_user")


# Even compute ssh --dry-run can generate keys and update OS Login before
# printing the command. config-ssh shares the same local key files. Guard
# individual gcloud attempts, never the retry sleeps or the worker session.
_SSH_SETUP_LOCK = threading.Lock()
DEAD_BOOT_SERIAL_GRACE_SECONDS = 120
DEAD_BOOT_SERIAL_PROBE_INTERVAL_SECONDS = 30
MAX_DEAD_BOOT_REPLACEMENTS = 1


def is_serial_console_silent(cfg, name: str, *, timeout: int = 20) -> Optional[bool]:
    """Return True on explicit 0-byte serial port 1 output, False if output exists, else None."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "get-serial-port-output",
        name,
        f"--project={cfg.project}",
        f"--zone={cfg.zone}",
        "--port=1",
        "--start=0",
        "--format=json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads(proc.stdout)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    contents = payload.get("contents")
    next_offset = payload.get("next")
    if isinstance(contents, str) and contents == "" and next_offset == 0:
        return True
    if isinstance(contents, str) and (
        len(contents) > 0 or (isinstance(next_offset, int) and next_offset > 0)
    ):
        return False
    return None


def _is_ssh_unreachable_error(message: str) -> bool:
    """True when authorize-SSH failed from boot/reachability rather than IAM, key, or lock error."""
    lower = message.lower()
    if (
        "timed out waiting for another cli operation" in lower
        or "retry deadline reached before launch" in lower
        or "multiple concurrent mutations were attempted" in lower
        or "was not found" in lower
    ):
        return False
    if CloudCliError(message).kind in ("quota", "validation"):
        return False
    return (
        "timed out after" in lower
        or bool(re.search(r"\b(?:return code|exit code|exit status)\s*\[?255\b", lower))
        or any(
            token in lower
            for token in ("connection refused", "timed out", "failed to connect to backend")
        )
    )


def _ssh_setup_policy(budget, *, connect=False, should_abort=None):
    def transient(err):
        message = err.lower()
        if "multiple concurrent mutations were attempted" in message:
            return True
        # A numeric account or instance identifier can also contain 255.
        return connect and (
            bool(re.search(r"\b(?:return code|exit code|exit status)\s*\[?255\b", message))
            or any(
                word in message
                for word in ("connection refused", "timed out", "failed to connect to backend")
            )
        )

    return RetryPolicy(
        waits=(0, 1, 2, 4) + ((10,) * (budget // 10) if connect else ()),
        deadline_s=budget,
        retry_timeouts=connect,
        is_transient=transient,
        attempt_lock=_SSH_SETUP_LOCK,
        should_abort=should_abort,
    )


def resolve_private_ssh(cfg, name: str) -> tuple[str, SshOptions]:
    """Have gcloud enroll the selected key and use its resolved login for SSH."""
    iap = uses_iap(cfg)
    cmd = [
        "gcloud",
        "compute",
        "ssh",
        f"{cfg.ssh_user}@{name}" if cfg.ssh_user else name,
        f"--project={cfg.project}",
        f"--zone={cfg.zone}",
        "--quiet",
    ]
    if iap:
        cmd.append("--tunnel-through-iap")
    elif cfg.no_address:
        cmd.append("--internal-ip")
    if cfg.ssh_key_path:
        cmd.append(f"--ssh-key-file={Path(cfg.ssh_key_path).expanduser().resolve()}")
    # Dry-run alone returns before gcloud installs project/instance keys.
    # Retry SSH readiness failures while the newly created guest boots, aborting
    # early if GCE explicitly confirms 0 bytes on serial port 1 after grace (#465).
    budget = cfg.ssh_ready_wait_seconds
    deadline = monotonic() + budget
    aborted_reason: list[Optional[str]] = [None]
    last_serial_probe: list[float] = [0.0]

    def _dead_boot_probe(elapsed_s: float, _last_err: str) -> Optional[str]:
        if elapsed_s < DEAD_BOOT_SERIAL_GRACE_SECONDS:
            return None
        if (
            last_serial_probe[0] > 0.0
            and elapsed_s - last_serial_probe[0] < DEAD_BOOT_SERIAL_PROBE_INTERVAL_SECONDS
        ):
            return None
        last_serial_probe[0] = elapsed_s
        timeout = min(20, math.ceil(budget - elapsed_s))
        if timeout > 0 and is_serial_console_silent(cfg, name, timeout=timeout) is True:
            aborted_reason[0] = "dead_boot_silent_serial"
            return (
                f"instance {name} in {cfg.zone} produced 0 bytes on serial port 1 "
                f"after {elapsed_s:.0f}s (dead boot)"
            )
        return None

    probe_fn = (
        _dead_boot_probe if (not cfg.dry_run and budget >= DEAD_BOOT_SERIAL_GRACE_SECONDS) else None
    )
    try:
        run_cli(
            [*cmd, "--command=true", "--ssh-flag=-oBatchMode=yes"],
            label=f"authorize SSH on {name}",
            timeout=min(budget, 45),
            dry_run=cfg.dry_run,
            policy=_ssh_setup_policy(budget, connect=True, should_abort=probe_fn),
        )
    except CloudCliError as exc:
        if aborted_reason[0] is not None:
            raise WorkerBootError(
                str(exc), worker_released=False, reason=aborted_reason[0]
            ) from exc
        if _is_ssh_unreachable_error(str(exc)):
            raise WorkerBootError(
                str(exc), worker_released=False, reason="ssh_unreachable"
            ) from exc
        raise
    remaining = min(120, math.ceil(deadline - monotonic()))
    if remaining <= 0:
        raise CloudCliError(f"SSH readiness deadline expired while authorizing {name}")
    result = run_cli(
        [*cmd, "--dry-run"],
        label=f"resolve SSH on {name}",
        timeout=remaining,
        dry_run=cfg.dry_run,
        policy=_ssh_setup_policy(remaining),
    )
    if cfg.dry_run:
        return name, SshOptions()
    user, key = parse_gcloud_ssh_dry_run(result.stdout)
    user = cfg.ssh_user or user
    key = str(Path(cfg.ssh_key_path).expanduser().resolve()) if cfg.ssh_key_path else key
    if not user or user.startswith("-") or not key:
        raise CloudCliError(f"Could not resolve SSH identity for {name} from gcloud")
    address = name
    if not iap:
        # No external-IP config-ssh alias exists for an internal-only VM.
        address = str(
            ipaddress.ip_address(
                shlex.split(result.stdout.strip().splitlines()[-1])[-1].rsplit("@", 1)[-1]
            )
        )
    return f"{user}@{address}", SshOptions(
        identity_file=key, proxy_command=iap_proxy_command(cfg, name) if iap else None
    )


def _config_ssh(cfg, *, quiet: bool = False) -> None:
    """Publish ssh aliases for the project's instances into ~/.ssh/config."""
    budget = min(120, cfg.ssh_ready_wait_seconds)
    run_cli(
        ["gcloud", "compute", "config-ssh", f"--project={cfg.project}", "--quiet"],
        label="gcloud compute config-ssh",
        timeout=budget,
        policy=_ssh_setup_policy(budget),
        dry_run=cfg.dry_run,
        # During the ssh wait this runs every poll; a transient failure
        # there should not abort a run that is otherwise coming up fine.
        check=not quiet,
    )


def apply_on_finish(cfg, name: str, *, local_ssd: bool = False) -> bool:
    """Stop / delete / leave the instance per `cfg.on_finish`."""

    released = False

    def _act(on_finish: str) -> None:
        nonlocal released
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
        elif local_ssd:
            cmd.append("--discard-local-ssd=true")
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
        released = True
        # The caller owns confirmation. A premature "released" would mask
        # a failed post-delete check when the group history is replayed.
        monitor.event(teardown="requested")

    apply_teardown(
        on_finish=cfg.on_finish,
        target=name,
        run_action=_act,
        where=f" in {cfg.zone}",
        check_hint=(
            f"gcloud compute instances list --project={cfg.project} --filter='name={name}'"
        ),
    )
    return released


def _state_path(outputs_dir: Path) -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    digest = hashlib.sha256(os.fsencode(outputs_dir.resolve())).hexdigest()
    return root / "runplz" / "gcp" / f"{digest}.json"


def _write_record(path: Path, data: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, indent=2).encode())
    os.replace(f.name, path)


def _save_launch(out: Path, manifest: dict, opts, outputs) -> None:
    """Keep the authority for reconnect and teardown out of the worker's files."""
    path = _state_path(out)
    if path.resolve().is_relative_to(out.resolve()):
        raise ValueError("GCP launch state must be outside the outputs directory")
    state = {key: manifest[key] for key in ("run_id", "target", "gcp", "detached", "remote_paths")}
    state["identity_file"] = str(opts.identity_file) if opts and opts.identity_file else None
    state["outputs"] = [dest.to_dict() for dest in outputs]
    _write_record(path, state)
    _write_record(out / REMOTE_META_DIRNAME / "run.json", manifest)


def load_launch(outputs_dir: Path) -> dict:
    """Refuse stale, imported or inconsistent launch metadata."""
    manifest_path = outputs_dir / REMOTE_META_DIRNAME / "run.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"No run manifest at {manifest_path}.")
    manifest = receipts.read(manifest_path)
    try:
        state = json.loads(_state_path(outputs_dir).read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("Missing or unreadable local GCP launch record.") from exc
    if (
        not isinstance(state, dict)
        or manifest.get("backend") != "gcp"
        or any(
            state.get(k) != manifest.get(k)
            for k in ("run_id", "target", "gcp", "detached", "remote_paths")
        )
    ):
        raise RuntimeError("GCP manifest does not match the local launch record.")
    return state


def launch_ssh_options(outputs_dir: Path) -> SshOptions:
    state = load_launch(outputs_dir)
    meta = state["gcp"]
    proxy = (
        iap_proxy_command(SimpleNamespace(**meta), meta["instance"]) if meta["iap_tunnel"] else None
    )
    return SshOptions(identity_file=state["identity_file"], proxy_command=proxy)


def _describe_command(meta):
    return [
        "gcloud",
        "compute",
        "instances",
        "describe",
        meta["instance"],
        f"--project={meta['project']}",
        f"--zone={meta['zone']}",
        "--format=json",
    ]


def resource_not_found(stderr):
    text = (stderr or "").lower()
    return "was not found" in text or "not_found" in text


def instance_state(meta: dict) -> str:
    try:
        r = subprocess.run(
            _describe_command(meta), capture_output=True, text=True, timeout=30, check=False
        )
        if r.returncode:
            # An absent project or another missing resource cannot confirm
            # deletion and authorize a replacement.
            missing = resource_not_found(r.stderr) and re.search(
                rf"(?<![\w-]){re.escape(meta['instance'])}(?![\w-])", r.stderr
            )
            return "DELETED" if missing else "UNKNOWN"
        info = json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return "UNKNOWN"
    if not isinstance(info, dict) or not isinstance(info.get("status"), str) or not info["status"]:
        return "UNKNOWN"
    labels = info.get("labels") or {}
    if (
        not isinstance(labels, dict)
        or not meta.get("instance_id")
        or str(info.get("id")) != meta["instance_id"]
        or not meta.get("launch_id")
        or labels.get("runplz-launch") != meta["launch_id"]
        or labels.get("runplz") != "1"
        or info.get("name") != meta["instance"]
    ):
        raise RuntimeError("GCE instance identity changed. Refusing to act on a different VM.")
    return str(info["status"]).upper()


def publication_status(launch: dict) -> tuple[BackendStatus, list]:
    """Recover a job outcome only when durable receipts cover all required outputs."""
    delivered = []
    messages = []
    missing_required = False
    for output in launch["outputs"]:
        name = output["name"]
        try:
            receipt = recover_publication(launch, name)
        except (OSError, RuntimeError, ValueError) as exc:
            missing_required |= output.get("required", True)
            messages.append(f"publication {name}: unavailable ({exc})")
        else:
            delivered.append(receipt)
            messages.append(f"publication {name}: complete (compute {receipt.compute_status})")
    detail = "\n".join(messages)
    if not delivered or missing_required:
        return BackendStatus("unknown", detail=detail), delivered
    for receipt in delivered:
        if receipt.compute_status != "succeeded" or receipt.compute_exit_code:
            return BackendStatus("failed", receipt.compute_exit_code, detail), delivered
    return BackendStatus("succeeded", 0, detail), delivered


def status(outputs_dir: Path) -> int:
    """Report live SSH status, falling back to GCE state after teardown."""
    launch = load_launch(outputs_dir)
    meta = launch["gcp"]
    vm_state = instance_state(meta)
    if vm_state in ("DELETED", "STOPPED", "TERMINATED"):
        monitor.observe(outputs_dir, "unknown", teardown="released")
    instance = meta["instance"]
    if vm_state == "RUNNING":
        from runplz import runs

        rc = runs.status(
            outputs_dir=outputs_dir, host_override=launch["target"], run_id_override=None
        )
        print(
            f"instance: {instance} ({vm_state}, zone={meta['zone']}, on_finish={meta['on_finish']})"
        )
        if meta.get("protected_outputs"):
            print(
                f"GCE will stop the VM at {meta['worker_lifetime_seconds']}s from startup. "
                f"For missing outputs use runplz collect --vm-local --outputs-dir "
                f"{shlex.quote(str(outputs_dir))}. "
                "Verify files before runplz kill."
            )
        return rc
    print(
        f"backend: gcp\ninstance: {instance} ({vm_state})\nproject: {meta['project']}\n"
        f"zone: {meta['zone']}\nrun_id: {launch['run_id']}\non_finish: {meta['on_finish']}"
    )
    if meta.get("protected_outputs") and vm_state in ("TERMINATED", "STOPPED", "STOPPING"):
        print(
            "Persistent disk retained. Restart the verified instance to use "
            "runplz collect --vm-local. Disk charges may continue."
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
    """Only act on a verified, launcher-owned VM."""
    try:
        launch = load_launch(outputs_dir)
        meta = launch["gcp"]
        state = instance_state(meta)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    instance, project, zone = meta["instance"], meta["project"], meta["zone"]
    verb = meta["on_finish"]
    if state == "DELETED":
        print(f"gcp instance {instance}: already deleted")
        return 0
    if state == "UNKNOWN" or verb not in ("leave", "stop", "delete"):
        print("Cannot verify the GCE instance or finish policy.", file=sys.stderr)
        return 2
    if verb != "delete" and state in ("TERMINATED", "STOPPING", "STOPPED"):
        print(f"gcp instance {instance}: already stopped")
        return 0
    if verb == "leave":
        from runplz import runs

        return runs.kill(
            outputs_dir=outputs_dir, host_override=launch["target"], run_id_override=None
        )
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
    elif meta.get("local_ssd"):
        cmd.append("--discard-local-ssd=true")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        if resource_not_found(err):
            print(f"gcp instance {instance}: already deleted")
            return 0
        print(err or f"gcloud compute instances {verb} {instance} failed", file=sys.stderr)
        return int(r.returncode)
    monitor.observe(outputs_dir, "unknown", teardown="released")
    past = "stopped" if verb == "stop" else "deleted"
    print(f"gcp instance {instance}: {past} (project={project}, zone={zone})")
    return 0


def recover_publication(launch: dict, destination: Optional[str]):
    """Rebuild a collection receipt from this run's committed output manifest."""
    from runplz.storage.publication import (
        MANIFEST_FILENAME,
        DestinationStatus,
        OutputDestination,
        PublicationReceipt,
        PublishedFile,
    )
    from runplz.storage.registry import resolve_provider
    from runplz.storage.types import redact_uri

    outputs = [OutputDestination.from_dict(d) for d in launch["outputs"]]
    name = destination or (outputs[0].name if len(outputs) == 1 else "default")
    dest = next((d for d in outputs if d.name == name), None)
    if dest is None:
        raise ValueError("Choose --destination from " + ", ".join(d.name for d in outputs))
    run_id = launch["run_id"]
    root = dest.attempt_root(run_id, "detached")
    ref = root.join(MANIFEST_FILENAME)
    provider, profile = resolve_provider(ref)
    with provider.open_read(ref, profile=profile) as stream:
        data = json.load(stream)
    if (
        not isinstance(data, dict)
        or data.get("run_id") != run_id
        or data.get("attempt_id") != "detached"
        or not isinstance(data.get("files"), list)
        or not isinstance(data.get("compute_status"), str)
        or not isinstance(data.get("published_at"), str)
        or (
            data.get("compute_exit_code") is not None and type(data["compute_exit_code"]) is not int
        )
        or data.get("destination") != name
        or data.get("complete") is not True
    ):
        raise RuntimeError("No completed publication for the current GCP run.")
    try:
        files = tuple(PublishedFile.from_dict(f) for f in data["files"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Invalid published file record.") from exc
    for f in files:
        if (
            f.path.startswith(("/", ".runplz/"))
            or f.uri != redact_uri(root.join(f.path).uri)
            or f.profile != root.profile
            or not f.sha256
        ):
            raise RuntimeError("Published file does not match this output destination.")
    result = DestinationStatus(
        name=name,
        status="published",
        required=dest.required,
        retention=dest.retention,
        target_uri=root.uri,
        target_profile=root.profile,
        manifest_uri=ref.uri,
        volume_id=dest.volume_id,
        files=files,
    )
    return PublicationReceipt(
        run_id=run_id,
        attempt_id="detached",
        compute_status=data["compute_status"],
        compute_exit_code=data.get("compute_exit_code"),
        destinations=(result,),
        backend="gcp",
        created_at=data["published_at"],
    )
