"""Opt-in execution-site checks, generalized baked environments, and readiness receipts."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import shlex
import socket
import ssl
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "VALID_BAKED_BACKENDS",
    "Endpoint",
    "Profile",
    "Receipt",
    "NativeEnvironment",
    "probe",
    "probe_endpoint",
    "assess",
    "scope_key",
    "BakedEnvironment",
    "bake_environment",
    "bake_native_environment",
    "cleanup_builder",
    "cleanup_native_builder",
]

VALID_BAKED_BACKENDS: tuple[str, ...] = ("gcp", "aws", "modal", "slurm")
_IMPORT_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_ABS_PATH_RE = re.compile(r"/[a-zA-Z0-9._/-]+")
_AMI_ID_RE = re.compile(r"ami-[a-zA-Z0-9]+")
_SHA256_RE = re.compile(r"[a-fA-F0-9]{64}")


@dataclass(frozen=True)
class Endpoint:
    """A required HTTPS resource. Accept only the declared unauthenticated status codes."""

    url: str
    expected: tuple[int, ...] = (200,)

    def __post_init__(self):
        parts = urlsplit(self.url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.port not in (None, 443)
            or parts.query
            or parts.fragment
            or not self.expected
            or any(type(x) is not int or not 100 <= x <= 599 for x in self.expected)
        ):
            raise ValueError("Use an HTTPS endpoint without credentials, query or fragment")
        object.__setattr__(self, "expected", tuple(self.expected))


@dataclass(frozen=True)
class Profile:
    """Name a versioned software stack and the requirements for this kind of work."""

    software: str
    endpoints: tuple[Endpoint, ...] = ()
    metadata: bool = False
    return_path: bool = True
    ttl_seconds: int = 600

    def __post_init__(self):
        if (
            not self.software
            or type(self.ttl_seconds) is not int
            or self.ttl_seconds <= 0
            or not all(isinstance(e, Endpoint) for e in self.endpoints)
            or not (self.endpoints or self.metadata or self.return_path)
        ):
            raise ValueError("Specify a software version, requirements and positive TTL")
        object.__setattr__(self, "endpoints", tuple(self.endpoints))


@dataclass(frozen=True)
class NativeEnvironment:
    """An existing GCE image and its immutable numeric ID, with a preinstalled interpreter."""

    image: str
    image_id: str
    python: str
    imports: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not re.fullmatch("[a-z][a-z0-9-]*", self.image)
            or not re.fullmatch("[0-9]+", self.image_id)
            or not _ABS_PATH_RE.fullmatch(self.python)
            or ".." in self.python.split("/")
            or not all(_IMPORT_RE.fullmatch(m) for m in self.imports)
        ):
            raise ValueError("Expected an image name, numeric ID, absolute Python path and modules")
        object.__setattr__(self, "imports", tuple(self.imports))

    def check_command(self):
        """Verify imports in the same isolated interpreter used at dispatch."""
        imports = "import " + ", ".join(("runplz", *self.imports))
        return f"{self.python} -I -c {shlex.quote(imports)}"


@dataclass(frozen=True)
class Receipt:
    scope: str
    observed_at: float
    checks: tuple[tuple[str, bool], ...]

    def __post_init__(self):
        object.__setattr__(self, "checks", tuple((k, v) for k, v in self.checks))
        if (
            type(self.observed_at) not in (float, int)
            or not math.isfinite(self.observed_at)
            or len(dict(self.checks)) != len(self.checks)
            or any(type(v) is not bool for k, v in self.checks)
        ):
            raise ValueError("Invalid readiness receipt")


def _config_backend_kind(cfg: Any) -> str:
    cls_name = type(cfg).__name__
    if cls_name == "GcpConfig" or (hasattr(cfg, "project") and hasattr(cfg, "zone")):
        return "gcp"
    if cls_name == "AwsConfig" or (hasattr(cfg, "region") and hasattr(cfg, "ami")):
        return "aws"
    if cls_name == "SlurmConfig" or (hasattr(cfg, "runtime") and hasattr(cfg, "sif_cache_dir")):
        return "slurm"
    if cls_name == "ModalConfig" or (
        hasattr(cfg, "exclude") and hasattr(cfg, "detach") and not hasattr(cfg, "on_finish")
    ):
        return "modal"
    raise TypeError(
        f"Unsupported config type for readiness scope_key: {cls_name}. "
        "Expected GcpConfig, AwsConfig, SlurmConfig, or ModalConfig."
    )


def scope_key(cfg, *, image_family=None, image_project=None):
    """Bind checks to placement and software without revealing private endpoint names."""
    kind = _config_backend_kind(cfg)
    if kind == "gcp":
        native = cfg.native_environment
        data: list[Any] = [
            cfg.project,
            cfg.zone.rsplit("-", 1)[0],
            cfg.network,
            cfg.subnet,
            cfg.no_address,
            cfg.service_account,
            cfg.scopes,
            image_project or cfg.image_project or (cfg.project if native else None),
            cfg.use_docker,
            asdict(native) if native else image_family or cfg.image_family,
            asdict(cfg.readiness),
        ]
    elif kind == "aws":
        baked = getattr(cfg, "baked_environment", None)
        ami = (
            cfg.ami
            or (baked.artifact_id or baked.artifact_ref if baked is not None else None)
            or image_family
        )
        data = [
            "aws",
            cfg.region,
            cfg.subnet_id,
            cfg.security_group_id,
            cfg.iam_instance_profile,
            cfg.use_docker,
            ami,
            baked.artifact_id if baked is not None else None,
            baked.python if baked is not None else None,
            list(baked.imports) if baked is not None else [],
            asdict(cfg.readiness),
        ]
    elif kind == "slurm":
        baked = getattr(cfg, "baked_environment", None)
        image_ref = (
            cfg.image_uri or (baked.artifact_ref if baked is not None else None) or image_family
        )
        data = [
            "slurm",
            cfg.host,
            cfg.partition,
            cfg.gpu_partition,
            cfg.account,
            cfg.runtime,
            image_ref,
            baked.artifact_id if baked is not None else None,
            asdict(cfg.readiness),
        ]
    else:
        baked = getattr(cfg, "baked_environment", None)
        image_ref = (baked.artifact_ref if baked is not None else None) or image_family
        data = [
            "modal",
            image_ref,
            baked.artifact_id if baked is not None else None,
            asdict(cfg.readiness),
        ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def probe_endpoint(endpoint: Endpoint, timeout: float = 5):
    """Test one HTTPS endpoint from the current host without following redirects."""
    if not isinstance(endpoint, Endpoint) or not 0 < timeout <= 60:
        raise ValueError("Expected an Endpoint and a bounded timeout")
    parts = urlsplit(endpoint.url)
    assert parts.hostname is not None  # Validated by Endpoint.
    stage = "dns"
    result = {}
    try:
        socket.getaddrinfo(parts.hostname, 443, type=socket.SOCK_STREAM)
        result[stage] = True
        stage = "route"
        with socket.create_connection((parts.hostname, 443), timeout=timeout) as raw:
            result[stage] = True
            stage = "tls"
            with ssl.create_default_context().wrap_socket(
                raw, server_hostname=parts.hostname
            ) as tls:
                result[stage] = True
                stage = "http"
                conn = http.client.HTTPSConnection(parts.hostname, timeout=timeout)
                conn.sock = tls
                conn.request("HEAD", parts.path or "/")
                with conn.getresponse() as response:
                    result[stage] = response.status in endpoint.expected
    except (OSError, ValueError, http.client.HTTPException):
        result[stage] = False
    return result


def probe(
    cfg, *, image_family=None, image_project=None, metadata=None, return_path=None, timeout=5
):
    """Run explicitly on a representative worker. Optional callbacks return booleans."""
    if not cfg.readiness or not 0 < timeout <= 60:
        raise ValueError("Configure readiness and a bounded timeout")
    stamp = time.time()
    results = {}
    for index, endpoint in enumerate(cfg.readiness.endpoints):
        results.update({f"{index}.{k}": v for k, v in probe_endpoint(endpoint, timeout).items()})
    for key, check in (("metadata", metadata), ("return_path", return_path)):
        if getattr(cfg.readiness, key) and check:
            try:
                results[key] = check() is True
            except Exception:
                results[key] = False
    return Receipt(
        scope_key(cfg, image_family=image_family, image_project=image_project),
        stamp,
        tuple(results.items()),
    )


def assess(cfg, *, image_family=None, image_project=None, now=None):
    """Evaluate only the required checks. Unknowns and stale observations never pass."""
    spec = getattr(cfg, "readiness", None)
    if spec is None:
        return {"status": "not_required"}
    receipt = getattr(cfg, "readiness_receipt", None)
    expected = [
        f"{i}.{stage}"
        for i in range(len(spec.endpoints))
        for stage in ("dns", "route", "tls", "http")
    ]
    expected.extend(k for k in ("metadata", "return_path") if getattr(spec, k))
    checks = dict(receipt.checks) if receipt else {}
    failed = [k for k in expected if checks.get(k) is False]
    missing = [k for k in expected if k not in checks]
    scope = scope_key(cfg, image_family=image_family, image_project=image_project)
    if receipt is None:
        status = "missing"
    elif receipt.scope != scope:
        status = "mismatch"
    elif not 0 <= (time.time() if now is None else now) - receipt.observed_at < spec.ttl_seconds:
        status = "stale"
    else:
        status = "failed" if failed else "missing" if missing else "ready"
    return dict(
        status=status,
        scope=scope,
        observed_at=receipt.observed_at if receipt else None,
        ttl_seconds=spec.ttl_seconds,
        missing=missing,
        failed=failed,
    )


def _normalize_metadata(raw: Any) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        items = raw.items()
    else:
        items = raw
    out: list[tuple[str, str]] = []
    for k, v in items:
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            raise ValueError("BakedEnvironment.metadata entries must be (str, str) pairs")
        out.append((k, v))
    return tuple(out)


@dataclass(frozen=True)
class BakedEnvironment:
    """Provider-verified baked environment artifact and optional readiness evidence (#522).

    Covers GCE disk images (``backend="gcp"``), EC2 AMIs (``backend="aws"``),
    Modal container images (``backend="modal"``), and Slurm Apptainer/Singularity
    ``.sif`` bundles (``backend="slurm"``).

    The first three fields keep the legacy positional signature
    ``BakedEnvironment(image_project, native_environment, readiness_receipt)``
    used by :func:`bake_native_environment`.
    """

    image_project: str = ""
    native_environment: NativeEnvironment | None = None
    readiness_receipt: Receipt | None = None
    backend: str = "gcp"
    artifact_ref: str = ""
    artifact_id: str = ""
    location: str = ""
    python: str | None = None
    imports: tuple[str, ...] = ()
    software: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.backend not in VALID_BAKED_BACKENDS:
            raise ValueError(
                f"BakedEnvironment.backend must be one of {VALID_BAKED_BACKENDS}; "
                f"got {self.backend!r}."
            )
        if self.native_environment is not None and not isinstance(
            self.native_environment, NativeEnvironment
        ):
            raise ValueError("BakedEnvironment.native_environment must be a NativeEnvironment")
        if self.readiness_receipt is not None and not isinstance(self.readiness_receipt, Receipt):
            raise ValueError("BakedEnvironment.readiness_receipt must be a readiness.Receipt")

        if self.backend == "gcp" and self.native_environment is not None:
            if not self.artifact_ref:
                object.__setattr__(self, "artifact_ref", self.native_environment.image)
            if not self.artifact_id:
                object.__setattr__(self, "artifact_id", self.native_environment.image_id)
            if not self.location and self.image_project:
                object.__setattr__(self, "location", self.image_project)
            if self.python is None:
                object.__setattr__(self, "python", self.native_environment.python)
            if not self.imports:
                object.__setattr__(self, "imports", self.native_environment.imports)

        if isinstance(self.imports, str):
            raise ValueError("BakedEnvironment.imports must be a sequence of module names")
        normalized_imports = tuple(self.imports)
        if not all(isinstance(m, str) and _IMPORT_RE.fullmatch(m) for m in normalized_imports):
            raise ValueError("BakedEnvironment.imports must contain valid Python module names")
        object.__setattr__(self, "imports", normalized_imports)

        if self.python is not None and (
            not isinstance(self.python, str)
            or not _ABS_PATH_RE.fullmatch(self.python)
            or ".." in self.python.split("/")
        ):
            raise ValueError("BakedEnvironment.python must be an absolute path or None")

        object.__setattr__(self, "metadata", _normalize_metadata(self.metadata))

        if not (self.artifact_ref or self.artifact_id):
            raise ValueError("BakedEnvironment requires a non-empty artifact_ref or artifact_id")
        if self.backend == "aws":
            ami = self.artifact_id or self.artifact_ref
            if not _AMI_ID_RE.fullmatch(ami):
                raise ValueError(f"AWS BakedEnvironment requires an AMI ID (ami-...); got {ami!r}")
            if not self.location:
                raise ValueError("AWS BakedEnvironment requires a non-empty AWS region in location")
        if (
            self.backend == "slurm"
            and self.artifact_id
            and not _SHA256_RE.fullmatch(self.artifact_id)
        ):
            raise ValueError(
                "Slurm BakedEnvironment.artifact_id must be a 64-hex SHA-256 digest or empty"
            )

    @classmethod
    def for_gcp(
        cls,
        image_project: str,
        native_environment: NativeEnvironment,
        readiness_receipt: Receipt | None = None,
        *,
        software: str | None = None,
        metadata: Any = (),
    ) -> "BakedEnvironment":
        """Construct a verified GCE baked environment."""
        if not isinstance(image_project, str) or not image_project.strip():
            raise ValueError("GCE BakedEnvironment requires a non-empty image_project")
        return cls(
            image_project=image_project,
            native_environment=native_environment,
            readiness_receipt=readiness_receipt,
            backend="gcp",
            artifact_ref=native_environment.image,
            artifact_id=native_environment.image_id,
            location=image_project,
            python=native_environment.python,
            imports=native_environment.imports,
            software=software,
            metadata=metadata,
        )

    @classmethod
    def for_aws(
        cls,
        ami_id: str,
        region: str,
        *,
        name: str = "",
        python: str | None = None,
        imports: tuple[str, ...] = (),
        readiness_receipt: Receipt | None = None,
        software: str | None = None,
        metadata: Any = (),
    ) -> "BakedEnvironment":
        """Construct a verified EC2 AMI baked environment."""
        return cls(
            image_project="",
            native_environment=None,
            readiness_receipt=readiness_receipt,
            backend="aws",
            artifact_ref=name or ami_id,
            artifact_id=ami_id,
            location=region,
            python=python,
            imports=imports,
            software=software,
            metadata=metadata,
        )

    @classmethod
    def for_slurm(
        cls,
        sif_path: str,
        *,
        sha256: str = "",
        location: str = "",
        python: str | None = None,
        imports: tuple[str, ...] = (),
        readiness_receipt: Receipt | None = None,
        software: str | None = None,
        metadata: Any = (),
    ) -> "BakedEnvironment":
        """Construct a verified Slurm Apptainer/Singularity ``.sif`` baked environment."""
        if not isinstance(sif_path, str) or not sif_path.strip():
            raise ValueError("Slurm BakedEnvironment requires a non-empty sif_path or image URI")
        return cls(
            image_project="",
            native_environment=None,
            readiness_receipt=readiness_receipt,
            backend="slurm",
            artifact_ref=sif_path.strip(),
            artifact_id=sha256.lower() if sha256 else "",
            location=location,
            python=python,
            imports=imports,
            software=software,
            metadata=metadata,
        )

    @classmethod
    def for_modal(
        cls,
        image_ref: str,
        *,
        digest: str = "",
        python: str | None = None,
        imports: tuple[str, ...] = (),
        readiness_receipt: Receipt | None = None,
        software: str | None = None,
        metadata: Any = (),
    ) -> "BakedEnvironment":
        """Construct a verified Modal container image baked environment."""
        if not isinstance(image_ref, str) or not image_ref.strip():
            raise ValueError("Modal BakedEnvironment requires a non-empty image_ref")
        return cls(
            image_project="",
            native_environment=None,
            readiness_receipt=readiness_receipt,
            backend="modal",
            artifact_ref=image_ref.strip(),
            artifact_id=digest.strip() if digest else "",
            location="",
            python=python,
            imports=imports,
            software=software,
            metadata=metadata,
        )

    def check_command(self) -> str | None:
        """Return an isolated Python import verification command, or None if unset."""
        if self.native_environment is not None:
            return self.native_environment.check_command()
        if self.python:
            imports = "import " + ", ".join(("runplz", *self.imports))
            return f"{self.python} -I -c {shlex.quote(imports)}"
        return None

    def apply_to_config(self, cfg: Any, *, profile: Profile | None = None) -> Any:
        """Return a new backend config wired to use this baked environment."""
        kind = _config_backend_kind(cfg)
        if kind != self.backend:
            raise ValueError(
                f"Cannot apply {self.backend!r} BakedEnvironment to {type(cfg).__name__}"
            )
        updates: dict[str, Any] = {"baked_environment": self}
        if profile is not None:
            updates["readiness"] = profile
            updates["readiness_receipt"] = self.readiness_receipt
        elif getattr(cfg, "readiness", None) is not None and self.readiness_receipt is not None:
            updates["readiness_receipt"] = self.readiness_receipt

        if kind == "gcp":
            if self.native_environment is None:
                raise ValueError("GCE BakedEnvironment requires native_environment")
            updates.update(
                image_project=self.image_project or self.location or cfg.project,
                image_family=None,
                native_environment=self.native_environment,
                use_docker=False,
                on_finish="delete",
            )
        elif kind == "aws":
            if self.location and cfg.region != self.location:
                raise ValueError(
                    f"AWS BakedEnvironment is in region {self.location!r}, not {cfg.region!r}"
                )
            updates["ami"] = self.artifact_id or self.artifact_ref
        elif kind == "slurm":
            updates["image_uri"] = self.artifact_ref
        return replace(cfg, **updates)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "BakedEnvironment":
        """Deserialize a :class:`BakedEnvironment` from :meth:`to_json`."""
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object for BakedEnvironment")
        native_raw = data.get("native_environment")
        native = (
            NativeEnvironment(
                image=native_raw["image"],
                image_id=native_raw["image_id"],
                python=native_raw["python"],
                imports=tuple(native_raw.get("imports") or ()),
            )
            if native_raw is not None
            else None
        )
        receipt_raw = data.get("readiness_receipt")
        receipt = (
            Receipt(
                scope=receipt_raw["scope"],
                observed_at=receipt_raw["observed_at"],
                checks=tuple((k, v) for k, v in receipt_raw["checks"]),
            )
            if receipt_raw is not None
            else None
        )
        return cls(
            image_project=data.get("image_project", ""),
            native_environment=native,
            readiness_receipt=receipt,
            backend=data.get("backend", "gcp"),
            artifact_ref=data.get("artifact_ref", ""),
            artifact_id=data.get("artifact_id", ""),
            location=data.get("location", ""),
            python=data.get("python"),
            imports=tuple(data.get("imports") or ()),
            software=data.get("software"),
            metadata=tuple((k, v) for k, v in (data.get("metadata") or ())),
        )


def bake_environment(
    cfg: Any,
    *,
    name: str,
    setup: str = "",
    python: str | None = None,
    imports: tuple[str, ...] = (),
    lifetime_seconds: int = 3600,
    profile: Profile | None = None,
    metadata_check: str | None = None,
    return_path_check: str | None = None,
    log_path: Path | str | None = None,
    source_image: str | None = None,
    work_root: str | None = None,
) -> BakedEnvironment:
    """Build or verify a reusable :class:`BakedEnvironment` for ``cfg`` (#522).

    Dispatches by backend config type:
    - :class:`GcpConfig`: creates a verified GCE boot image via :mod:`runplz.backends.gcp_bake`.
    - :class:`AwsConfig`: creates a verified EC2 AMI via :mod:`runplz.backends.aws_bake`.
    - :class:`SlurmConfig`: pre-pulls/verifies an Apptainer/Singularity ``.sif`` and SHA-256.
    - :class:`ModalConfig`: validates a container image reference and optional readiness receipt.
    """
    kind = _config_backend_kind(cfg)
    if kind == "gcp":
        if not python:
            raise ValueError("GCE baking requires an absolute python interpreter path")
        return bake_native_environment(
            cfg,
            image=name,
            setup=setup,
            python=python,
            imports=imports,
            lifetime_seconds=lifetime_seconds,
            profile=profile,
            metadata_check=metadata_check,
            return_path_check=return_path_check,
            log_path=log_path,
        )
    if kind == "aws":
        from runplz.backends.aws_bake import bake as bake_aws

        return bake_aws(
            cfg,
            name,
            setup,
            python=python,
            imports=tuple(imports),
            lifetime=lifetime_seconds,
            profile=profile,
            metadata_check=metadata_check,
            return_path_check=return_path_check,
            log_path=log_path,
        )
    if kind == "slurm":
        from runplz.backends.slurm import bake_environment as bake_slurm

        return bake_slurm(
            cfg,
            name=name,
            source_image=source_image,
            python=python,
            imports=tuple(imports),
            profile=profile,
            work_root=work_root,
        )
    from runplz.backends.modal import bake_environment as bake_modal

    return bake_modal(
        cfg,
        name=name,
        source_image=source_image,
        python=python,
        imports=tuple(imports),
        profile=profile,
    )


def bake_native_environment(
    cfg,
    *,
    image: str,
    setup: str,
    python: str,
    imports=(),
    lifetime_seconds: int = 3600,
    profile: Profile | None = None,
    metadata_check: str | None = None,
    return_path_check: str | None = None,
    log_path: Path | str | None = None,
) -> BakedEnvironment:
    """Create a billable GCE image from a temporary builder in cfg.project.

    setup and optional check scripts run as the SSH user under bash -euo
    pipefail. Use trusted scripts and never bake secrets into an image.
    Checks must exit zero to attest success. The output profile is independent
    of any preconditions configured for the base image.

    A failed SSH stage includes a bounded tail of its combined output. Set
    log_path to a new local file for the full output of every SSH stage.
    Avoid printing credentials in setup or checks.
    """
    from runplz.backends.gcp_bake import bake

    return bake(
        cfg,
        image,
        setup,
        python,
        imports,
        lifetime_seconds,
        profile,
        metadata_check,
        return_path_check,
        log_path=log_path,
    )


def cleanup_builder(launch_id: str, *, backend: str = "gcp") -> None:
    """Reconcile a recorded, interrupted image builder for ``backend`` (``gcp`` or ``aws``)."""
    if backend == "gcp":
        from runplz.backends.gcp_bake import cleanup

        cleanup(launch_id)
        return
    if backend == "aws":
        from runplz.backends.aws_bake import cleanup as aws_cleanup

        aws_cleanup(launch_id)
        return
    raise ValueError(f"cleanup_builder supports 'gcp' or 'aws'; got {backend!r}")


def cleanup_native_builder(launch_id: str) -> None:
    """Reconcile a recorded, interrupted GCE bake after its driver has exited."""
    cleanup_builder(launch_id, backend="gcp")
