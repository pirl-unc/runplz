"""GCE native image creation. No resources are touched on import."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from runplz import readiness
from runplz.backends import gcp
from runplz.backends.provisioning import CloudCliError, ProvisioningError
from runplz.backends.ssh_common import ssh_cmd_opts
from runplz.config import GcpConfig
from runplz.metrics import atomic_write_json


def _journal(token):
    if not re.fullmatch("[a-f0-9]{32}", token):
        raise ValueError("Expected a builder launch ID")
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return root / "runplz" / "builders" / (token + ".json")


def _resource(meta, resource, verb, *flags, timeout=120):
    image = resource == "images"
    name = meta["image"] if image else meta["instance"]
    args = ["gcloud", "compute", resource, verb, name, "--project=" + meta["project"]]
    if not image:
        args.append("--zone=" + meta["zone"])
    args.extend([*flags, "--quiet", "--format=json"])
    try:
        result = gcp.run_cli(
            args, label=f"{verb} {resource} {name}", timeout=timeout, parse_json=verb == "describe"
        )
        if verb == "describe" and not isinstance(result, dict):
            raise ProvisioningError(f"Cannot verify {resource} {name}")
        return result
    except CloudCliError as exc:
        if (
            verb == "describe"
            and gcp.resource_not_found(str(exc))
            and f"/{resource}/{name}" in str(exc)
        ):
            return None
        raise


def _verified_disk(meta, disk):
    if not isinstance(disk, dict) or disk.get("name") != meta["instance"]:
        raise ProvisioningError("Missing builder disk")
    ident = str(disk.get("id", ""))
    if not re.fullmatch("[0-9]+", ident) or meta.get("disk_id", ident) != ident:
        raise ProvisioningError("Builder disk identity changed")
    return ident


def _inspect(meta, vm, *, expected=None):
    status = gcp.verify_owned(vm, meta, meta["launch_id"])
    atomic_write_json(_journal(meta["launch_id"]), meta)
    if expected and status != expected:
        raise ProvisioningError(f"Expected builder state {expected}, found {status}")
    name = meta["instance"]
    prefix = f"/projects/{meta['project']}/zones/{meta['zone']}/"
    disks = [d for d in vm.get("disks", ()) if d.get("type") != "SCRATCH"]
    if (
        len(disks) != 1
        or disks[0].get("boot") is not True
        or disks[0].get("autoDelete") is not True
        or not str(disks[0].get("source")).endswith(prefix + "disks/" + name)
    ):
        raise ProvisioningError("Expected the builder's single auto-deleting boot disk")
    disk = _resource(meta, "disks", "describe")
    ident = _verified_disk(meta, disk)
    users = disk.get("users", [])
    if len(users) != 1 or not str(users[0]).endswith(prefix + "instances/" + name):
        raise ProvisioningError("Cannot verify builder disk attachment")
    meta["disk_id"] = ident
    atomic_write_json(_journal(meta["launch_id"]), meta)
    return disk


def _release(meta):
    vm = _resource(meta, "instances", "describe")
    if vm is not None:
        _inspect(meta, vm)
        # Only the verified, auto-deleting boot disk may be removed with the VM.
        _resource(meta, "instances", "delete", timeout=600)
        if _resource(meta, "instances", "describe") is not None:
            raise ProvisioningError("Unconfirmed builder deletion")
    disk = _resource(meta, "disks", "describe")
    if disk is not None:
        if not meta.get("disk_id") or disk.get("users"):
            raise ProvisioningError("Cannot verify unowned or attached disk")
        _verified_disk(meta, disk)
        _resource(meta, "disks", "delete", timeout=300)
        if _resource(meta, "disks", "describe") is not None:
            raise ProvisioningError("Unconfirmed builder disk deletion")


def cleanup(token):
    path = _journal(token)
    if not path.exists():
        return
    meta = json.loads(path.read_text())
    if (
        meta.get("launch_id") != token
        or meta.get("instance") != "runplz-bake-" + token
        or not all(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.:-]*", meta[k]) for k in ("project", "zone")
        )
    ):
        raise ValueError("Invalid builder recovery record")
    try:
        _release(meta)
    except Exception as exc:
        raise ProvisioningError(
            f"Check {meta['instance']} and its disk. Cleanup unconfirmed. "
            f"Retry readiness.cleanup_native_builder('{token}') after inspection."
        ) from exc
    path.unlink(missing_ok=True)


_TAIL_BYTES = 16 * 1024
_TAIL_LINES = 60


@contextmanager
def _capture(tail, log):
    """Drain output while subprocess.run sends stdin and enforces the timeout."""
    io_error = None
    stopped = threading.Event()

    def drain(reader):
        nonlocal io_error
        try:
            with reader:
                # Bound bytes before lines. A progress line can be arbitrarily long.
                while chunk := reader.read1(_TAIL_BYTES):
                    if stopped.is_set():
                        return
                    tail.extend(chunk)
                    del tail[:-_TAIL_BYTES]
                    if log is not None:
                        log.write(chunk)
                        log.flush()
        except OSError as exc:
            io_error = exc

    read, write = os.pipe()
    stream = threading.Thread(target=drain, args=(os.fdopen(read, "rb"),), daemon=True)
    try:
        with os.fdopen(write, "wb") as writer:
            stream.start()
            yield writer
    finally:
        # An orphaned SSH proxy can hold a copy of stderr after a timeout.
        if stream.ident is not None:
            stream.join(timeout=2)
            stopped.set()
    if stream.is_alive():
        raise OSError("Builder output did not close")
    if io_error:
        raise io_error


def _script(connection, script, timeout, label, log=None):
    target, opts = connection
    # Only the command's output is captured. Pass scripts over stdin as before.
    cmd = ["ssh", *ssh_cmd_opts(opts), "-o", "BatchMode=yes", target, "bash -euo pipefail -s"]
    tail = bytearray()
    try:
        with _capture(tail, log) as writer:
            subprocess.run(
                cmd,
                input=script.encode(),
                stdout=writer,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
            )
        return
    except subprocess.CalledProcessError as exc:
        reason = f"failed with exit code {exc.returncode}"
    except subprocess.TimeoutExpired:
        reason = f"timed out after {timeout}s"
    except OSError as exc:
        reason = f"I/O failed ({exc})"
    except subprocess.SubprocessError:
        reason = "could not run SSH"
    lines = tail.decode("utf-8", errors="replace").splitlines()[-_TAIL_LINES:]
    detail = "\n" + "\n".join(lines) if lines else ""
    raise ProvisioningError(f"Builder {label} {reason}{detail}") from None


def _checks(profile, python, checks, execute):
    result = []
    if profile and profile.endpoints:
        endpoints = [asdict(e) for e in profile.endpoints]
        execute(
            f"""{python} -I - <<'PY'
from runplz.readiness import Endpoint, probe_endpoint
for endpoint in {endpoints!r}:
    recorded = probe_endpoint(Endpoint(**endpoint), timeout=5)
    if not recorded.get("http") or not all(recorded.values()):
        raise SystemExit(1)
PY
""",
            "endpoint checks",
        )
        result.extend(
            (f"{i}.{k}", True)
            for i in range(len(endpoints))
            for k in ("dns", "route", "tls", "http")
        )
    for key, script in checks.items():
        if script is not None:
            execute(script, key)
            result.append((key, True))
    return tuple(result)


def bake(
    cfg,
    image,
    setup,
    python,
    imports,
    lifetime,
    profile,
    metadata_check,
    return_path_check,
    log_path=None,
):
    if not isinstance(cfg, GcpConfig) or cfg.dry_run or cfg.detach or cfg.flex_start:
        raise ValueError("Baking requires a live, attached GCE configuration without Flex-start")
    if (
        type(lifetime) is not int
        or not 30 <= lifetime <= 120 * 86400
        or not isinstance(setup, str)
        or not setup.strip()
        or isinstance(imports, str)
        or not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", image)
    ):
        raise ValueError("Check setup, imports, GCE image name and 30s–120d builder lifetime")
    if profile is not None and not isinstance(profile, readiness.Profile):
        raise ValueError("Expected a readiness.Profile")
    checks = dict(metadata=metadata_check, return_path=return_path_check)
    for key, script in checks.items():
        required = bool(profile and getattr(profile, key))
        if (
            script is not None
            and (not required or not isinstance(script, str) or not script.strip())
        ) or (required and script is None):
            raise ValueError(f"Supply {key}_check exactly when required by the output profile")
    template = readiness.NativeEnvironment(image, "0", python, tuple(imports))
    cfg = replace(cfg, on_finish="delete")
    gcp.validate_ssh_fields(cfg)
    machine = cfg.machine_type or "n2-standard-2"
    if cfg.accelerator and not machine.startswith("n1-"):
        raise ValueError("Pin an N1 builder for an attached accelerator")
    accelerator = gcp.accelerator_value(cfg.accelerator, 1)
    policy = gcp.placement_policy(cfg, machine, accelerator, None)
    if policy["readiness"]["status"] not in ("not_required", "ready"):
        raise ProvisioningError("Base image readiness not confirmed")
    token = uuid.uuid4().hex
    name = "runplz-bake-" + token
    meta = dict(project=cfg.project, zone=cfg.zone, instance=name, launch_id=token, image=image)
    create = gcp.build_create_command(
        cfg,
        None,
        name=name,
        machine_type=machine,
        accelerator=accelerator,
        launch_id=token,
        worker_lifetime_seconds=lifetime,
    )
    if "--boot-disk-auto-delete" not in create:
        create.append("--boot-disk-auto-delete")
    if _resource(meta, "images", "describe") is not None:
        raise ValueError(f"Image {image} already exists in {cfg.project}")
    deadline = time.monotonic() + lifetime

    def remaining():
        budget = int(deadline - time.monotonic())
        if budget <= 0:
            raise ProvisioningError("Builder lifetime expired")
        return budget

    # A stopped VM loses its provider termination timestamp. Retain the
    # ownership record until the VM and disk have both been observed absent.
    with ExitStack() as stack:
        log = None
        if log_path is not None:
            # Never overwrite an existing log or follow a symlink to another file.
            log = stack.enter_context(
                open(
                    Path(log_path).expanduser(),
                    "xb",
                    opener=lambda p, flags: os.open(p, flags, 0o600),
                )
            )
        atomic_write_json(_journal(token), meta)
        stack.callback(cleanup, token)
        gcp.run_cli(create, label="create image builder", timeout=min(900, remaining()))
        disk = _inspect(meta, _resource(meta, "instances", "describe"), expected="RUNNING")
        if (
            cfg.native_environment
            and str(disk.get("sourceImageId")) != cfg.native_environment.image_id
        ):
            raise ProvisioningError("Unverified native base image")
        connection = gcp.resolve_private_ssh(
            replace(cfg, ssh_ready_wait_seconds=min(cfg.ssh_ready_wait_seconds, remaining())), name
        )

        def execute(script, label):
            _script(connection, script, remaining(), label, log)

        execute(setup, "setup")
        execute(
            "command -v rsync >/dev/null && " + template.check_command(), "interpreter and imports"
        )
        stamp = time.time()
        verified = _checks(profile, python, checks, execute)
        _inspect(meta, _resource(meta, "instances", "describe"), expected="RUNNING")
        flags = ["--discard-local-ssd=true"] if policy["local_ssd_gb"] else []
        _resource(meta, "instances", "stop", *flags, timeout=min(600, remaining()))
        _inspect(meta, _resource(meta, "instances", "describe"), expected="TERMINATED")
        _resource(
            meta,
            "images",
            "create",
            "--source-disk=" + name,
            "--source-disk-zone=" + cfg.zone,
            "--labels=runplz-bake=" + token,
            timeout=remaining(),
        )
        row = _resource(meta, "images", "describe")
        if (
            not isinstance(row, dict)
            or row.get("status") != "READY"
            or row.get("name") != image
            or str(row.get("sourceDiskId")) != meta["disk_id"]
            or (row.get("labels") or {}).get("runplz-bake") != token
            or not str(row.get("id", "")).isdigit()
        ):
            raise ProvisioningError(
                f"Could not verify image {image}. Inspect the image before using it."
            )
        native = replace(template, image_id=str(row["id"]))
        receipt = None
        if profile:
            target = replace(
                cfg,
                native_environment=native,
                image_project=cfg.project,
                use_docker=False,
                readiness=profile,
                readiness_receipt=None,
            )
            receipt = readiness.Receipt(readiness.scope_key(target), stamp, verified)
        return readiness.BakedEnvironment(cfg.project, native, receipt)
