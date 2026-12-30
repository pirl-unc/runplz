"""Unified ``runplz.storage`` API for files, object stores, and volumes.

The user-facing surface is four core verbs plus their descriptor and error types:

- :func:`ref` — create a serializable :class:`StorageRef` for a local path or URI
  (``s3://``, ``r2://``, ``b2://``, ``gs://``, ``https://``, ``shared://``, ``ssh://``).
- :func:`volume` — attach a read-only or read-write :class:`VolumeSpec` to
  ``@app.function(volumes=...)``.
- :func:`output` — declare direct remote publication via ``@app.function(outputs=...)``.
- :func:`profile` — build (and optionally register) a non-secret :class:`StorageProfile`.

Example::

    from runplz import storage

    src = storage.ref("r2://my-bucket/input.bin", endpoint_url="https://acct.r2.cloudflarestorage.com")
    vol = storage.volume(src, access="ro", mode="stage")
    out = storage.output("r2://my-bucket/out", endpoint_url="https://acct.r2.cloudflarestorage.com")

Provider implementations, transfer planners, and backend runtime plumbing live
under their dedicated submodules (``runplz.storage.object_store``,
``runplz.storage.volumes``, ``runplz.storage.publication``,
``runplz.storage.planning``, ``runplz.storage.cluster``, ``runplz.storage.https``,
``runplz.storage.collection``, ``runplz.storage.runtime``).
"""

__all__ = [
    # 4 core verbs
    "ref",
    "volume",
    "output",
    "profile",
    # Profile registry
    "register_profile",
    "unregister_profile",
    "get_profile",
    "list_profiles",
    # Core descriptors & receipts
    "StorageRef",
    "VolumeSpec",
    "OutputDestination",
    "PublicationReceipt",
    "StorageProfile",
    "ObjectInfo",
    "RetentionProfile",
    # Typed errors
    "StorageError",
    "StorageConfigError",
    "StorageNotFoundError",
    "StoragePermissionError",
    "StorageUnsupportedError",
    "StorageConflictError",
    "StorageTransientError",
    "StorageIntegrityError",
]

import hashlib
import importlib
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
)
from runplz.storage.publication import OutputDestination, PublicationReceipt
from runplz.storage.registry import (
    get_profile,
    list_profiles,
    parse_ref,
    register_profile,
    register_provider,
    unregister_profile,
)
from runplz.storage.retention import RetentionProfile
from runplz.storage.types import (
    ObjectInfo,
    StorageProfile,
    StorageRef,
    VolumeSpec,
)

# Submodules searched lazily by ``__getattr__`` for advanced/plumbing imports so
# ``dir(storage)`` and ``storage.__all__`` stay focused on the user-facing symbols.
_SUBMODULES = (
    "runplz.storage.types",
    "runplz.storage.registry",
    "runplz.storage.object_store",
    "runplz.storage.obstore_bridge",
    "runplz.storage.volumes",
    "runplz.storage.publication",
    "runplz.storage.collection",
    "runplz.storage.cluster",
    "runplz.storage.https",
    "runplz.storage.planning",
    "runplz.storage.runtime",
    "runplz.storage.local",
    "runplz.storage.fake",
)


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    for mod_name in _SUBMODULES:
        mod = importlib.import_module(mod_name)
        mod_all = getattr(mod, "__all__", ())
        if name in mod_all:
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


def _register_inline_endpoint_profile(
    parsed_ref: StorageRef,
    endpoint_url: str,
) -> str:
    """Register a deterministic non-secret profile for an inline ``endpoint_url=`` (#266)."""
    from runplz.storage.object_store import b2_profile, gcs_profile, r2_profile, s3_profile

    ep = endpoint_url.strip().rstrip("/") if isinstance(endpoint_url, str) else ""
    if not ep:
        raise StorageConfigError("endpoint_url must be a non-empty http(s):// URL string.")
    scheme = parsed_ref.scheme
    if scheme not in ("s3", "r2", "b2", "gs"):
        raise StorageConfigError(
            f"endpoint_url=... is only supported for object-store URIs (s3://, r2://, b2://, "
            f"gs://); got {parsed_ref.uri!r}."
        )
    digest = hashlib.sha256(f"{scheme}:{ep}".encode("utf-8")).hexdigest()[:12]
    prof_name = f"auto-{scheme}-{digest}"
    if scheme == "r2":
        prof = r2_profile(prof_name, endpoint_url=ep)
    elif scheme == "s3":
        prof = s3_profile(prof_name, endpoint_url=ep)
    elif scheme == "b2":
        prof = b2_profile(prof_name, region="auto", endpoint_url=ep)
    else:
        prof = gcs_profile(prof_name, endpoint_url=ep)
    register_profile(prof, replace=True)
    return prof_name


def ref(
    target: Union[str, Path, StorageRef],
    *,
    profile: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    kind: Optional[str] = None,
    version: Optional[str] = None,
    digest: Optional[str] = None,
) -> StorageRef:
    """Create a validated, serializable :class:`StorageRef`."""
    if endpoint_url is not None and profile is not None:
        raise StorageConfigError(
            "Pass either profile=... or endpoint_url=..., not both on the same storage ref."
        )
    parsed = parse_ref(target, profile=profile, kind=kind, version=version, digest=digest)
    if endpoint_url is not None:
        if parsed.profile is not None:
            raise StorageConfigError(
                "Cannot override an existing StorageRef.profile with endpoint_url=... ."
            )
        auto_prof = _register_inline_endpoint_profile(parsed, endpoint_url)
        return parse_ref(
            parsed,
            profile=auto_prof,
            kind=kind,
            version=version,
            digest=digest,
        )
    return parsed


def volume(
    source: Union[str, Path, StorageRef],
    *,
    access: str = "ro",
    mode: str = "auto",
    lifetime: str = "persistent",
    create_if_missing: bool = False,
    allow_fallback: bool = False,
    target_path: Optional[str] = None,
    profile: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    kind: Optional[str] = None,
) -> VolumeSpec:
    """Create a validated, serializable :class:`VolumeSpec` from a ref, path, or URI."""
    resolved_ref = ref(source, profile=profile, endpoint_url=endpoint_url, kind=kind)
    return VolumeSpec(
        source=resolved_ref,
        access=access,
        mode=mode,
        lifetime=lifetime,
        create_if_missing=create_if_missing,
        allow_fallback=allow_fallback,
        target_path=target_path,
    )


def output(
    target: Union[str, Path, StorageRef],
    *,
    name: str = "default",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    collection_profile: Optional[str] = None,
    profile: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    required: bool = True,
    retention: Literal["retain", "ephemeral"] = "retain",
    conflict_policy: str = "fail",
    isolate_runs: bool = True,
    volume_id: Optional[str] = None,
) -> OutputDestination:
    """Create a validated, serializable :class:`OutputDestination` from a ref, path, or URI.

    Use ``retention="retain"`` (default) or ``"ephemeral"`` for temporary outputs.
    """
    resolved_ref = ref(target, profile=profile, endpoint_url=endpoint_url, kind="prefix")
    return OutputDestination(
        name=name,
        target=resolved_ref,
        include=tuple(include),
        exclude=tuple(exclude),
        collection_profile=collection_profile,
        required=required,
        retention=retention,
        conflict_policy=conflict_policy,
        isolate_runs=isolate_runs,
        volume_id=volume_id,
    )


def profile(
    name: str,
    scheme: str,
    *,
    register: bool = False,
    replace: bool = False,
    **kwargs: Any,
) -> StorageProfile:
    """Unified builder for named non-secret :class:`StorageProfile` objects.

    Supported schemes: ``"s3"``, ``"r2"``, ``"b2"``, ``"gs"`` (alias ``"gcs"``),
    ``"shared"`` (alias ``"cluster"``), ``"ssh"`` (aliases ``"sftp"``, ``"rsync"``),
    and ``"https"`` (alias ``"http"``). Set ``register=True`` to register the
    profile immediately in the process registry.
    """
    from runplz.storage.cluster import shared_filesystem_profile, ssh_storage_profile
    from runplz.storage.https import https_profile
    from runplz.storage.object_store import b2_profile, gcs_profile, r2_profile, s3_profile

    if not isinstance(scheme, str) or not scheme.strip():
        raise StorageConfigError("storage.profile() requires a non-empty scheme string.")
    norm = scheme.strip().lower()
    if norm == "s3":
        prof = s3_profile(name, **kwargs)
    elif norm == "r2":
        prof = r2_profile(name, **kwargs)
    elif norm == "b2":
        prof = b2_profile(name, **kwargs)
    elif norm in ("gs", "gcs"):
        prof = gcs_profile(name, **kwargs)
    elif norm in ("shared", "cluster"):
        prof = shared_filesystem_profile(name, scheme=norm, **kwargs)
    elif norm in ("ssh", "sftp", "rsync"):
        prof = ssh_storage_profile(name, scheme=norm, **kwargs)
    elif norm in ("https", "http"):
        if norm == "http":
            kwargs.setdefault("allow_http", True)
        prof = https_profile(name, scheme=norm, **kwargs)
    else:
        raise StorageConfigError(
            f"Unsupported profile scheme {scheme!r}. Supported: s3, r2, b2, gs, shared, ssh, https."
        )
    if register:
        register_profile(prof, replace=replace)
    return prof


def _register_builtin_providers() -> None:
    from runplz.storage.cluster import (
        SharedFilesystemProvider,
        SshStorageProvider,
        WorkerPathProvider,
    )
    from runplz.storage.fake import FakeStorageProvider
    from runplz.storage.https import HttpsStorageProvider
    from runplz.storage.local import LocalStorageProvider
    from runplz.storage.object_store import GCSProvider, S3CompatibleProvider
    from runplz.storage.registry import NativeVolumeProvider

    register_provider(LocalStorageProvider(), replace=True)
    register_provider(NativeVolumeProvider("volume", ("volume",)), replace=True)
    register_provider(NativeVolumeProvider("modal", ("modal",)), replace=True)
    register_provider(NativeVolumeProvider("drive", ("drive",)), replace=True)
    register_provider(FakeStorageProvider(name="memory", schemes=("memory",)), replace=True)
    register_provider(S3CompatibleProvider(name="s3", schemes=("s3",)), replace=True)
    register_provider(S3CompatibleProvider(name="r2", schemes=("r2",)), replace=True)
    register_provider(S3CompatibleProvider(name="b2", schemes=("b2",)), replace=True)
    register_provider(GCSProvider(), replace=True)
    register_provider(WorkerPathProvider(), replace=True)
    register_provider(SharedFilesystemProvider(), replace=True)
    register_provider(SshStorageProvider(), replace=True)
    register_provider(HttpsStorageProvider(), replace=True)


_register_builtin_providers()
