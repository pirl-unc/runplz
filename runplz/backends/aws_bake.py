"""EC2 AMI creation for generalized BakedEnvironment (#522).

Mirrors :mod:`runplz.backends.gcp_bake`: writes a local ownership journal before
launching a temporary builder instance, runs setup + interpreter/import +
readiness checks over SSH via :mod:`runplz.backends.bake_common`, stops the
builder, snapshots an AMI tagged with the opaque bake token, verifies the AMI
reaches ``available``, and guarantees builder termination on normal exit or
interruption. No cloud resources are touched on import.
"""

from __future__ import annotations

import json
import re
import shlex
import time
import uuid
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from runplz import readiness
from runplz.backends import aws, bake_common
from runplz.backends.provisioning import NO_RETRIES, ProvisioningError, run_cli
from runplz.backends.ssh_common import SshOptions
from runplz.config import AwsConfig
from runplz.metrics import atomic_write_json

_AMI_NAME_RE = re.compile(r"^[A-Za-z0-9()./_ -]{3,128}$")
_INSTANCE_ID_RE = re.compile(r"^i-[a-zA-Z0-9]+$")
_AMI_ID_RE = re.compile(r"^ami-[a-zA-Z0-9]+$")


def journal_path(token: str) -> Path:
    return bake_common.builder_journal_path(token, namespace="aws-builders")


def _profile_args(meta: dict[str, Any]) -> list[str]:
    profile = meta.get("profile")
    return ["--profile", profile] if profile else []


def _describe_builder(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    args = [
        "aws",
        "ec2",
        "describe-instances",
        "--region",
        meta["region"],
        *_profile_args(meta),
        "--filters",
        f"Name=tag:runplz-bake,Values={meta['launch_id']}",
        "Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down",
        "--output",
        "json",
    ]
    if meta.get("instance_id"):
        args = [
            "aws",
            "ec2",
            "describe-instances",
            "--region",
            meta["region"],
            *_profile_args(meta),
            "--instance-ids",
            meta["instance_id"],
            "--output",
            "json",
        ]
    payload = run_cli(args, label="describe EC2 image builder", timeout=60, parse_json=True)
    if not isinstance(payload, dict):
        raise ProvisioningError("Cannot verify EC2 image builder state")
    instances = [
        inst
        for res in payload.get("Reservations", [])
        for inst in res.get("Instances", [])
        if isinstance(inst, dict)
    ]
    if not instances:
        return None
    if len(instances) != 1:
        raise ProvisioningError("Ambiguous EC2 image builder match")
    return instances[0]


def _verify_builder(
    meta: dict[str, Any], inst: dict[str, Any], *, expected_state: Optional[str] = None
) -> str:
    tags = {t.get("Key"): t.get("Value") for t in inst.get("Tags", []) if isinstance(t, dict)}
    iid = inst.get("InstanceId")
    if (
        not isinstance(iid, str)
        or not _INSTANCE_ID_RE.fullmatch(iid)
        or (meta.get("instance_id") and iid != meta["instance_id"])
        or tags.get("Name") != meta["instance_name"]
        or tags.get("runplz-bake") != meta["launch_id"]
        or tags.get("runplz") != "1"
    ):
        raise ProvisioningError("EC2 image builder ownership verification failed")
    meta["instance_id"] = iid
    atomic_write_json(journal_path(meta["launch_id"]), meta)
    state = str((inst.get("State") or {}).get("Name", "")).lower()
    if expected_state and state != expected_state:
        raise ProvisioningError(f"Expected EC2 builder state {expected_state!r}, found {state!r}")
    return state


def _describe_ami_by_name(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    payload = run_cli(
        [
            "aws",
            "ec2",
            "describe-images",
            "--region",
            meta["region"],
            *_profile_args(meta),
            "--owners",
            "self",
            "--filters",
            f"Name=name,Values={meta['ami_name']}",
            "--output",
            "json",
        ],
        label=f"describe AMI {meta['ami_name']}",
        timeout=60,
        parse_json=True,
    )
    if not isinstance(payload, dict):
        raise ProvisioningError(f"Cannot verify AMI {meta['ami_name']}")
    images = payload.get("Images", [])
    return images[0] if isinstance(images, list) and images else None


def _describe_ami_by_id(meta: dict[str, Any], ami_id: str) -> Optional[dict[str, Any]]:
    payload = run_cli(
        [
            "aws",
            "ec2",
            "describe-images",
            "--region",
            meta["region"],
            *_profile_args(meta),
            "--image-ids",
            ami_id,
            "--output",
            "json",
        ],
        label=f"describe AMI {ami_id}",
        timeout=60,
        parse_json=True,
    )
    if not isinstance(payload, dict):
        raise ProvisioningError(f"Cannot verify AMI {ami_id}")
    images = payload.get("Images", [])
    return images[0] if isinstance(images, list) and images else None


def _release_builder(meta: dict[str, Any]) -> None:
    inst = _describe_builder(meta)
    if inst is None:
        return
    state = _verify_builder(meta, inst)
    if state == "terminated":
        return
    iid = meta["instance_id"]
    run_cli(
        [
            "aws",
            "ec2",
            "terminate-instances",
            "--region",
            meta["region"],
            *_profile_args(meta),
            "--instance-ids",
            iid,
            "--output",
            "json",
        ],
        label=f"terminate EC2 builder {iid}",
        timeout=300,
    )
    run_cli(
        [
            "aws",
            "ec2",
            "wait",
            "instance-terminated",
            "--region",
            meta["region"],
            *_profile_args(meta),
            "--instance-ids",
            iid,
        ],
        label=f"confirm EC2 builder terminated {iid}",
        timeout=600,
    )


def cleanup(token: str) -> None:
    """Reconcile an active or interrupted EC2 AMI builder recorded under ``token``."""
    path = journal_path(token)
    if not path.exists():
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (
        meta.get("launch_id") != token
        or meta.get("instance_name") != "runplz-bake-" + token
        or not isinstance(meta.get("region"), str)
        or not meta["region"].strip()
    ):
        raise ValueError("Invalid AWS builder recovery record")
    try:
        _release_builder(meta)
    except Exception as exc:
        raise ProvisioningError(
            f"Check EC2 builder {meta.get('instance_id') or meta['instance_name']} in "
            f"{meta['region']}. Cleanup unconfirmed. "
            f"Retry readiness.cleanup_builder('{token}', backend='aws') after inspection."
        ) from exc
    path.unlink(missing_ok=True)


def bake(
    cfg: AwsConfig,
    name: str,
    setup: str,
    python: Optional[str] = None,
    imports: tuple[str, ...] = (),
    lifetime: int = 3600,
    profile: Optional[readiness.Profile] = None,
    metadata_check: Optional[str] = None,
    return_path_check: Optional[str] = None,
    log_path: Path | str | None = None,
) -> readiness.BakedEnvironment:
    """Create a verified EC2 AMI from a temporary builder instance in ``cfg.region``."""
    if not isinstance(cfg, AwsConfig) or cfg.dry_run or cfg.detach:
        raise ValueError("Baking requires a live, attached AwsConfig")
    if not (cfg.key_name or "").strip():
        raise ValueError("AwsConfig.key_name is required to SSH into the AMI builder")
    if not isinstance(name, str) or not _AMI_NAME_RE.fullmatch(name):
        raise ValueError("EC2 AMI name must be 3–128 characters matching [A-Za-z0-9()./_ -]")
    checks, normalized_imports = bake_common.validate_bake_inputs(
        setup=setup,
        imports=imports,
        lifetime=lifetime,
        profile=profile,
        metadata_check=metadata_check,
        return_path_check=return_path_check,
    )
    if python is not None and (
        not isinstance(python, str)
        or not re.fullmatch(r"/[a-zA-Z0-9._/-]+", python)
        or ".." in python.split("/")
    ):
        raise ValueError("Expected an absolute Python path for EC2 bake")
    if profile and profile.endpoints and not python:
        raise ValueError("Baking with endpoint checks requires an absolute python interpreter path")

    base_assessment = readiness.assess(cfg)
    if base_assessment["status"] not in ("not_required", "ready"):
        raise ProvisioningError(f"Base AMI readiness not confirmed ({base_assessment['status']})")

    token = uuid.uuid4().hex
    instance_name = "runplz-bake-" + token
    profile_name = cfg.placement.scope.profile if cfg.placement else None
    meta: dict[str, Any] = {
        "region": cfg.region,
        "profile": profile_name,
        "instance_name": instance_name,
        "instance_id": None,
        "launch_id": token,
        "ami_name": name,
    }
    if _describe_ami_by_name(meta) is not None:
        raise ValueError(f"AMI {name!r} already exists in {cfg.region}")

    base_ami = cfg.ami or aws.resolve_ami(cfg, None)
    instance_type = cfg.instance_type or "m6i.large"
    builder_cfg = replace(cfg, on_finish="delete", spot=False, spot_fallback_to_on_demand=False)
    create_cmd = aws.build_run_instances_command(
        builder_cfg,
        None,
        name=instance_name,
        instance_type=instance_type,
        ami=base_ami,
        root_device=None if builder_cfg.ami else aws.DEFAULT_ROOT_DEVICE,
    )
    # Tag the builder with the opaque bake token so cleanup can identify it even
    # if the run-instances response is lost in transit.
    tag_idx = create_cmd.index("--tag-specifications") + 1
    create_cmd[tag_idx] = (
        f"ResourceType=instance,Tags=[{{Key=Name,Value={instance_name}}},"
        f"{{Key=runplz,Value=1}},{{Key=runplz-bake,Value={token}}}]"
    )

    deadline = time.monotonic() + lifetime

    def remaining() -> int:
        budget = int(deadline - time.monotonic())
        if budget <= 0:
            raise ProvisioningError("Builder lifetime expired")
        return budget

    with ExitStack() as stack:
        log = bake_common.open_builder_log(stack, log_path)
        atomic_write_json(journal_path(token), meta)
        stack.callback(cleanup, token)

        created = run_cli(
            create_cmd,
            label=f"create EC2 AMI builder ({instance_name})",
            timeout=min(900, remaining()),
            policy=NO_RETRIES,
            parse_json=True,
        )
        rows = created.get("Instances") if isinstance(created, dict) else None
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise ProvisioningError("Inconclusive EC2 builder launch response")
        iid = rows[0].get("InstanceId")
        if not isinstance(iid, str) or not _INSTANCE_ID_RE.fullmatch(iid):
            raise ProvisioningError("Invalid EC2 builder instance ID")
        meta["instance_id"] = iid
        atomic_write_json(journal_path(token), meta)

        run_cli(
            [
                "aws",
                "ec2",
                "wait",
                "instance-running",
                "--region",
                cfg.region,
                *_profile_args(meta),
                "--instance-ids",
                iid,
            ],
            label=f"wait EC2 builder running {iid}",
            timeout=min(900, remaining()),
        )
        inst = _describe_builder(meta)
        if inst is None:
            raise ProvisioningError("EC2 builder disappeared before setup")
        _verify_builder(meta, inst, expected_state="running")
        ip = str(inst.get("PublicIpAddress") or "").strip()
        if not ip:
            raise ProvisioningError(
                f"EC2 builder {iid} has no public IP; pass a subnet with public IP assignment"
            )
        connection = (f"{cfg.ssh_user}@{ip}", SshOptions(identity_file=cfg.ssh_key_path))

        def execute(script: str, label: str) -> None:
            bake_common.run_builder_script(connection, script, remaining(), label, log)

        execute(setup, "setup")
        if python is not None:
            imports_stmt = "import " + ", ".join(("runplz", *normalized_imports))
            execute(
                f"command -v rsync >/dev/null && {python} -I -c {shlex.quote(imports_stmt)}",
                "interpreter and imports",
            )
        stamp = time.time()
        verified = bake_common.run_builder_checks(profile, python or "python3", checks, execute)
        inst_after = _describe_builder(meta)
        if inst_after is None:
            raise ProvisioningError("EC2 builder disappeared before snapshot")
        _verify_builder(meta, inst_after, expected_state="running")

        run_cli(
            [
                "aws",
                "ec2",
                "stop-instances",
                "--region",
                cfg.region,
                *_profile_args(meta),
                "--instance-ids",
                iid,
                "--output",
                "json",
            ],
            label=f"stop EC2 builder {iid}",
            timeout=min(300, remaining()),
        )
        run_cli(
            [
                "aws",
                "ec2",
                "wait",
                "instance-stopped",
                "--region",
                cfg.region,
                *_profile_args(meta),
                "--instance-ids",
                iid,
            ],
            label=f"wait EC2 builder stopped {iid}",
            timeout=min(600, remaining()),
        )
        inst_stopped = _describe_builder(meta)
        if inst_stopped is None:
            raise ProvisioningError("EC2 builder disappeared before create-image")
        _verify_builder(meta, inst_stopped, expected_state="stopped")

        created_ami = run_cli(
            [
                "aws",
                "ec2",
                "create-image",
                "--region",
                cfg.region,
                *_profile_args(meta),
                "--instance-id",
                iid,
                "--name",
                name,
                "--tag-specifications",
                f"ResourceType=image,Tags=[{{Key=runplz,Value=1}},{{Key=runplz-bake,Value={token}}}]",
                "--output",
                "json",
            ],
            label=f"create AMI {name}",
            timeout=min(600, remaining()),
            parse_json=True,
        )
        ami_id = created_ami.get("ImageId") if isinstance(created_ami, dict) else None
        if not isinstance(ami_id, str) or not _AMI_ID_RE.fullmatch(ami_id):
            raise ProvisioningError(f"Could not read created AMI ID for {name!r}")

        run_cli(
            [
                "aws",
                "ec2",
                "wait",
                "image-available",
                "--region",
                cfg.region,
                *_profile_args(meta),
                "--image-ids",
                ami_id,
            ],
            label=f"wait AMI available {ami_id}",
            timeout=remaining(),
        )
        row = _describe_ami_by_id(meta, ami_id)
        ami_tags = (
            {t.get("Key"): t.get("Value") for t in row.get("Tags", []) if isinstance(t, dict)}
            if isinstance(row, dict)
            else {}
        )
        if (
            not isinstance(row, dict)
            or row.get("State") != "available"
            or row.get("ImageId") != ami_id
            or row.get("Name") != name
            or ami_tags.get("runplz-bake") != token
        ):
            raise ProvisioningError(
                f"Could not verify AMI {ami_id} ({name!r}). Inspect it before using it."
            )

        baked_initial = readiness.BakedEnvironment.for_aws(
            ami_id,
            cfg.region,
            name=name,
            python=python,
            imports=normalized_imports,
            software=profile.software if profile else None,
        )
        receipt = None
        if profile is not None:
            target_cfg = replace(
                cfg,
                ami=ami_id,
                baked_environment=baked_initial,
                use_docker=python is None and cfg.use_docker,
                readiness=profile,
                readiness_receipt=None,
            )
            receipt = readiness.Receipt(readiness.scope_key(target_cfg), stamp, verified)
        return readiness.BakedEnvironment.for_aws(
            ami_id,
            cfg.region,
            name=name,
            python=python,
            imports=normalized_imports,
            readiness_receipt=receipt,
            software=profile.software if profile else None,
        )
