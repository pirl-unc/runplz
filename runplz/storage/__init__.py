"""Unified ``runplz.storage`` API for files, object stores, and volumes.

Provides serializable :class:`StorageRef` and :class:`VolumeSpec` descriptors,
a typed capability and error model, a central provider/profile registry, a
local POSIX filesystem adapter (:class:`LocalStorageProvider`), and an
in-memory configurable fake adapter (:class:`FakeStorageProvider`) for offline
conformance testing.

Example::

    from runplz import storage

    src = storage.ref("/path/to/input.bin")
    info = src.stat()
    with src.open("rb", offset=0, length=64) as reader:
        header = reader.read()

    vol = storage.volume(src, access="ro", mode="stage")
"""

__all__ = [
    # Primary entry points (4 core verbs: ref, volume, output, profile)
    "ref",
    "volume",
    "output",
    "profile",
    # Core types
    "StorageRef",
    "VolumeSpec",
    "StorageProfile",
    "StorageProvider",
    "ProviderCapabilities",
    "ObjectInfo",
    "ListPage",
    "MaterializeResult",
    "SyncResult",
    # Constants & helpers
    "VALID_REF_KINDS",
    "VALID_ACCESS_MODES",
    "VALID_DELIVERY_MODES",
    "VALID_LIFETIMES",
    "VALID_CONFLICT_POLICIES",
    "parse_digest",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "verify_digest_value",
    "redact_uri",
    # Errors
    "StorageError",
    "StorageConfigError",
    "StorageNotFoundError",
    "StoragePermissionError",
    "StorageUnsupportedError",
    "StorageConflictError",
    "StorageTransientError",
    "StorageIntegrityError",
    # Registry
    "register_provider",
    "unregister_provider",
    "list_providers",
    "register_profile",
    "unregister_profile",
    "get_profile",
    "list_profiles",
    "resolve_provider",
    # Built-in providers & profile helpers
    "LocalStorageProvider",
    "FakeStorageProvider",
    "NativeVolumeProvider",
    "S3CompatibleProvider",
    "GCSProvider",
    "HttpResponse",
    "DEFAULT_MULTIPART_MAX_CONCURRENCY",
    "VALID_STORAGE_ENGINES",
    "ObstoreAdapter",
    "obstore_available",
    "resolve_storage_engine",
    "clear_metadata_credential_cache",
    "sign_sigv4",
    "s3_profile",
    "r2_profile",
    "b2_profile",
    "gcs_profile",
    # Generalized volumes= resolution & staging
    "BackendVolumeCapabilities",
    "ResolvedVolume",
    "StageContext",
    "BACKEND_VOLUME_CAPABILITIES",
    "RESERVED_MOUNT_PATHS",
    "validate_volume_map",
    "resolve_volumes",
    "stage_volumes_for_run",
    "publish_volumes_after_run",
    "stage_into_container_paths",
    # Selective artifact collection & preflight
    "COLLECTION_PROFILES",
    "CollectionEntry",
    "CollectionFilter",
    "CollectionPreflight",
    "HashingWriter",
    "build_collection_filter",
    "match_collection_glob",
    "preflight_collection",
    # Cluster filesystems, worker paths & SSH/SFTP/rsync storage
    "SharedFilesystemProvider",
    "WorkerPathProvider",
    "SshStorageProvider",
    "TransferRoute",
    "shared_filesystem_profile",
    "ssh_storage_profile",
    "classify_location_scope",
    "build_container_bind",
    "resolve_transfer_route",
    # Bounded HTTPS reads, verified mirrors & resumable input caching
    "HttpStreamResponse",
    "HttpsStorageProvider",
    "https_profile",
    "MirrorAttempt",
    "MirrorFetchResult",
    "MirrorSet",
    "CacheResult",
    "InputCache",
    # Offline transfer planning, preflight checks & policy enforcement
    "TransferPolicy",
    "PlannedTransfer",
    "PreflightCheck",
    "TransferPlan",
    "plan_transfers",
    "preflight_plan",
    # Direct verified remote output publication & recovery
    "MANIFEST_FILENAME",
    "PUBLICATION_RECEIPT_RELPATH",
    "OutputDestination",
    "PublishedFile",
    "DestinationStatus",
    "PublicationReceipt",
    "detect_destination_overlaps",
    "publish_outputs",
    "resume_publication",
    "resolve_published_artifact",
    "collect_from_receipt",
    "read_publication_receipt",
    "write_publication_receipt",
    # Shared cross-backend runtime helpers
    "ENV_STORAGE_PROFILES",
    "ENV_VOLUMES",
    "ENV_OUTPUTS",
    "ENV_RUN_ID",
    "RPC_RESULT_RELPATH",
    "encode_rpc_value",
    "decode_rpc_value",
    "write_rpc_result",
    "read_rpc_result",
    "clear_rpc_result",
    "normalize_outputs",
    "validate_outputs",
    "normalize_secrets",
    "resolve_runtime_secrets",
    "resolve_dispatch_secrets",
    "required_secret_env_vars",
    "function_local_nvme_gb",
    "collect_runtime_profiles",
    "rehydrate_runtime_profiles",
    "build_bootstrap_env",
]

from pathlib import Path
from typing import Any, Optional, Sequence, Union

from runplz.storage.cluster import (
    SharedFilesystemProvider,
    SshStorageProvider,
    TransferRoute,
    WorkerPathProvider,
    build_container_bind,
    classify_location_scope,
    resolve_transfer_route,
    shared_filesystem_profile,
    ssh_storage_profile,
)
from runplz.storage.collection import (
    COLLECTION_PROFILES,
    CollectionEntry,
    CollectionFilter,
    CollectionPreflight,
    HashingWriter,
    build_collection_filter,
    match_collection_glob,
    preflight_collection,
)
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
from runplz.storage.fake import FakeStorageProvider
from runplz.storage.https import (
    CacheResult,
    HttpsStorageProvider,
    HttpStreamResponse,
    InputCache,
    MirrorAttempt,
    MirrorFetchResult,
    MirrorSet,
    https_profile,
)
from runplz.storage.local import LocalStorageProvider
from runplz.storage.object_store import (
    DEFAULT_MULTIPART_MAX_CONCURRENCY,
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    b2_profile,
    clear_metadata_credential_cache,
    gcs_profile,
    r2_profile,
    s3_profile,
    sign_sigv4,
)
from runplz.storage.obstore_bridge import (
    VALID_STORAGE_ENGINES,
    ObstoreAdapter,
    obstore_available,
    resolve_storage_engine,
)
from runplz.storage.planning import (
    PlannedTransfer,
    PreflightCheck,
    TransferPlan,
    TransferPolicy,
    plan_transfers,
    preflight_plan,
)
from runplz.storage.publication import (
    MANIFEST_FILENAME,
    PUBLICATION_RECEIPT_RELPATH,
    DestinationStatus,
    OutputDestination,
    PublicationReceipt,
    PublishedFile,
    collect_from_receipt,
    detect_destination_overlaps,
    publish_outputs,
    read_publication_receipt,
    resolve_published_artifact,
    resume_publication,
    write_publication_receipt,
)
from runplz.storage.registry import (
    NativeVolumeProvider,
    get_profile,
    list_profiles,
    list_providers,
    parse_ref,
    register_profile,
    register_provider,
    resolve_provider,
    unregister_profile,
    unregister_provider,
)
from runplz.storage.runtime import (
    ENV_OUTPUTS,
    ENV_RUN_ID,
    ENV_STORAGE_PROFILES,
    ENV_VOLUMES,
    RPC_RESULT_RELPATH,
    build_bootstrap_env,
    clear_rpc_result,
    collect_runtime_profiles,
    decode_rpc_value,
    encode_rpc_value,
    function_local_nvme_gb,
    normalize_outputs,
    normalize_secrets,
    read_rpc_result,
    rehydrate_runtime_profiles,
    required_secret_env_vars,
    resolve_dispatch_secrets,
    resolve_runtime_secrets,
    validate_outputs,
    write_rpc_result,
)
from runplz.storage.types import (
    VALID_ACCESS_MODES,
    VALID_CONFLICT_POLICIES,
    VALID_DELIVERY_MODES,
    VALID_LIFETIMES,
    VALID_REF_KINDS,
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    StorageProfile,
    StorageProvider,
    StorageRef,
    SyncResult,
    VolumeSpec,
    compute_sha256_bytes,
    compute_sha256_file,
    parse_digest,
    redact_uri,
    verify_digest_value,
)
from runplz.storage.volumes import (
    BACKEND_VOLUME_CAPABILITIES,
    RESERVED_MOUNT_PATHS,
    BackendVolumeCapabilities,
    ResolvedVolume,
    StageContext,
    publish_volumes_after_run,
    resolve_volumes,
    stage_into_container_paths,
    stage_volumes_for_run,
    validate_volume_map,
)


def _register_inline_endpoint_profile(
    parsed_ref: StorageRef,
    endpoint_url: str,
) -> str:
    """Register a deterministic non-secret profile for an inline ``endpoint_url=`` (#266)."""
    import hashlib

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
    retention: str = "retain",
    conflict_policy: str = "fail",
    isolate_runs: bool = True,
    volume_id: Optional[str] = None,
) -> OutputDestination:
    """Create a validated, serializable :class:`OutputDestination` from a ref, path, or URI."""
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
