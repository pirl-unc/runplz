"""Direct verified output publication, manifest-last commits, and recovery (#215).

Allows a worker to publish named subsets of ``RUNPLZ_OUT`` directly to one or
more durable storage destinations and return only a small redacted
:class:`PublicationReceipt` to the submitter — without packaging multi-GB
artifacts into a function response or downloading them to a laptop.

Key properties:
- Preserves existing local output collection by default (opt-in destinations).
- Independent storage profiles, selection filters (reusing :mod:`runplz.storage.collection`),
  retention policies, conflict policies, and required vs optional semantics.
- Run and attempt isolation so concurrent writers and retries never collide.
- Manifest-last publication: uploads and verifies every object's SHA-256 before
  publishing ``.runplz-manifest.json``, so interrupted attempts never look complete.
- Separate compute, per-destination publication, and local collection statuses
  (a successful job with a failed required destination surfaces a delivery failure).
- Safe resume after worker loss: skips already-verified remote objects, retries
  only missing/incomplete transfers, and can rebuild a smaller bundle directly
  from a retained durable archive without rerunning user code.
"""

from __future__ import annotations

__all__ = [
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
]

import concurrent.futures
import contextvars
import json
import os
import tempfile
import unicodedata
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, Union

from runplz import telemetry
from runplz.storage.collection import (
    CollectionEntry,
    CollectionFilter,
    build_collection_filter,
    preflight_collection,
)
from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageError,
    StorageIntegrityError,
    StorageNotFoundError,
)
from runplz.storage.registry import parse_ref, resolve_provider
from runplz.storage.types import (
    ObjectInfo,
    StorageRef,
    compute_sha256_bytes,
    redact_uri,
    stream_object,
    verify_digest_value,
)

MANIFEST_FILENAME = ".runplz-manifest.json"
PUBLICATION_RECEIPT_RELPATH = ".runplz/publication.json"
_VALID_RETENTIONS = ("retain", "ephemeral")
_VALID_CONFLICTS = ("fail", "overwrite", "skip_verified")


@dataclass(frozen=True)
class OutputDestination:
    """Opt-in durable publication target for a named subset of ``RUNPLZ_OUT``."""

    name: str
    target: StorageRef
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    collection_profile: Optional[str] = None
    required: bool = True
    retention: str = "retain"
    conflict_policy: str = "fail"
    isolate_runs: bool = True
    volume_id: Optional[str] = None
    retention_profile: Optional[str] = None
    grace_seconds: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise StorageConfigError("OutputDestination.name must be a non-empty string.")
        if self.retention not in _VALID_RETENTIONS:
            raise StorageConfigError(
                f"OutputDestination.retention must be one of {_VALID_RETENTIONS}; "
                f"got {self.retention!r}."
            )
        if self.conflict_policy not in _VALID_CONFLICTS:
            raise StorageConfigError(
                f"OutputDestination.conflict_policy must be one of {_VALID_CONFLICTS}; "
                f"got {self.conflict_policy!r}."
            )
        if self.grace_seconds is not None and (
            not self.retention_profile
            or type(self.grace_seconds) is not int
            or self.grace_seconds < 0
            or self.retention != "ephemeral"
            or not self.isolate_runs
            or self.conflict_policy == "overwrite"
        ):
            raise StorageConfigError(
                "Expiry requires isolated ephemeral output and a nonnegative grace period."
            )
        # Validate filter eagerly
        _ = self.selection_filter

    @property
    def selection_filter(self) -> CollectionFilter:
        return build_collection_filter(
            include=self.include,
            exclude=self.exclude,
            profile=self.collection_profile,
        )

    def attempt_root(self, run_id: str, attempt_id: str) -> StorageRef:
        root = self.target
        if self.isolate_runs:
            root = root.join("runs", run_id, "attempts", attempt_id, kind="prefix")
        return root.resolved()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target.to_dict(),
            "include": list(self.include),
            "exclude": list(self.exclude),
            "collection_profile": self.collection_profile,
            "required": self.required,
            "retention": self.retention,
            "retention_profile": self.retention_profile,
            "grace_seconds": self.grace_seconds,
            "conflict_policy": self.conflict_policy,
            "isolate_runs": self.isolate_runs,
            "volume_id": self.volume_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OutputDestination":
        return cls(
            name=str(data["name"]),
            target=StorageRef.from_dict(data["target"]),
            include=tuple(str(p) for p in (data.get("include") or ())),
            exclude=tuple(str(p) for p in (data.get("exclude") or ())),
            collection_profile=data.get("collection_profile"),
            required=bool(data.get("required", True)),
            retention=str(data.get("retention", "retain")),
            retention_profile=data.get("retention_profile"),
            grace_seconds=data.get("grace_seconds"),
            conflict_policy=str(data.get("conflict_policy", "fail")),
            isolate_runs=bool(data.get("isolate_runs", True)),
            volume_id=data.get("volume_id"),
        )


@dataclass(frozen=True)
class PublishedFile:
    """Verified inventory record for one published output file."""

    path: str
    size: int
    sha256: str
    uri: str
    profile: Optional[str] = None
    version: Optional[str] = None
    etag: Optional[str] = None
    verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "sha256": self.sha256,
            "uri": redact_uri(self.uri),
            "profile": self.profile,
            "version": self.version,
            "etag": self.etag,
            "verified": self.verified,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PublishedFile":
        return cls(
            path=str(data["path"]),
            size=int(data["size"]),
            sha256=str(data["sha256"]),
            uri=str(data["uri"]),
            profile=data.get("profile"),
            version=data.get("version"),
            etag=data.get("etag"),
            verified=bool(data.get("verified", True)),
        )


class _InventoryFile(NamedTuple):
    """Expected content, independent of transfer progress or location."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class DestinationStatus:
    """Independent publication status for one declared :class:`OutputDestination`."""

    name: str
    status: str  # "published" | "partial" | "failed" | "pending"
    required: bool
    retention: str
    target_uri: str
    target_profile: Optional[str]
    manifest_uri: Optional[str] = None
    volume_id: Optional[str] = None
    files: tuple[PublishedFile, ...] = ()
    bytes_uploaded: int = 0
    bytes_skipped: int = 0
    error: Optional[str] = None
    retry_requires_original_worker: bool = False
    retention_profile: Optional[str] = None
    grace_seconds: Optional[int] = None
    manifest_version: Optional[str] = None
    manifest_sha256: Optional[str] = None
    exclusive: bool = False
    isolate_runs: Optional[bool] = None
    selection: Optional[CollectionFilter] = None
    # None means the original inventory is unknown, distinct from empty output.
    inventory: Optional[tuple[_InventoryFile, ...]] = None
    profile_identity: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "required": self.required,
            "retention": self.retention,
            "retention_profile": self.retention_profile,
            "grace_seconds": self.grace_seconds,
            "target_uri": redact_uri(self.target_uri),
            "target_profile": self.target_profile,
            "profile_identity": self.profile_identity,
            "manifest_uri": redact_uri(self.manifest_uri) if self.manifest_uri else None,
            "volume_id": self.volume_id,
            "files": [f.to_dict() for f in self.files],
            "bytes_uploaded": self.bytes_uploaded,
            "bytes_skipped": self.bytes_skipped,
            "error": self.error,
            "retry_requires_original_worker": self.retry_requires_original_worker,
            "manifest_version": self.manifest_version,
            "manifest_sha256": self.manifest_sha256,
            "exclusive": self.exclusive,
            "isolate_runs": self.isolate_runs,
            "selection": self.selection.to_dict() if self.selection is not None else None,
            "inventory": (
                [item._asdict() for item in self.inventory] if self.inventory is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DestinationStatus":
        return cls(
            name=str(data["name"]),
            status=str(data["status"]),
            required=bool(data.get("required", True)),
            retention=str(data.get("retention", "retain")),
            retention_profile=data.get("retention_profile"),
            grace_seconds=data.get("grace_seconds"),
            target_uri=str(data["target_uri"]),
            target_profile=data.get("target_profile"),
            profile_identity=data.get("profile_identity"),
            manifest_uri=data.get("manifest_uri"),
            volume_id=data.get("volume_id"),
            files=tuple(PublishedFile.from_dict(f) for f in data.get("files") or ()),
            bytes_uploaded=int(data.get("bytes_uploaded", 0)),
            bytes_skipped=int(data.get("bytes_skipped", 0)),
            error=data.get("error"),
            retry_requires_original_worker=bool(data.get("retry_requires_original_worker", False)),
            manifest_version=data.get("manifest_version"),
            manifest_sha256=data.get("manifest_sha256"),
            exclusive=data.get("exclusive") is True,
            isolate_runs=data.get("isolate_runs"),
            selection=(
                CollectionFilter.from_dict(data["selection"])
                if data.get("selection") is not None
                else None
            ),
            inventory=(
                tuple(_InventoryFile(**item) for item in data["inventory"])
                if data.get("inventory") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class PublicationReceipt:
    """Small redacted run receipt separating compute, publication, and local collection."""

    run_id: str
    attempt_id: str
    compute_status: str  # "succeeded" | "failed" | "interrupted" | "unknown"
    compute_exit_code: Optional[int]
    destinations: tuple[DestinationStatus, ...]
    local_collection_status: str = "not_requested"  # "not_requested"|"partial"|"complete"|"failed"
    overlaps: tuple[tuple[str, tuple[str, ...]], ...] = ()
    backend: str = "generic"
    created_at: str = ""
    schema_version: int = 2
    legacy_receipt: Optional[dict[str, Any]] = None
    progress: Optional[dict] = None

    @property
    def delivery_ok(self) -> bool:
        return all(d.status == "published" for d in self.destinations if d.required)

    @property
    def overall_status(self) -> str:
        if not self.delivery_ok:
            return "delivery_failed"
        if self.compute_status == "succeeded":
            return "succeeded"
        return self.compute_status

    def destination(self, name: str) -> DestinationStatus:
        for d in self.destinations:
            if d.name == name:
                return d
        raise StorageNotFoundError(f"Destination {name!r} not found in receipt {self.run_id}.")

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "backend": self.backend,
            "created_at": self.created_at,
            "compute_status": self.compute_status,
            "compute_exit_code": self.compute_exit_code,
            "delivery_ok": self.delivery_ok,
            "overall_status": self.overall_status,
            "local_collection_status": self.local_collection_status,
            "overlaps": {path: list(names) for path, names in self.overlaps},
            "destinations": [d.to_dict() for d in self.destinations],
        }
        if self.progress is not None:
            doc["progress"] = self.progress
        if self.legacy_receipt is not None:
            doc["legacy_receipt"] = self.legacy_receipt
        return doc

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PublicationReceipt":
        if not isinstance(data, dict):
            raise StorageConfigError("PublicationReceipt.from_dict expects a dict.")
        sv = data.get("schema_version", 1)
        if sv == 1:
            # Backward-compatible reader for legacy Modal / Cloudflare v1 detached receipts!
            return cls(
                run_id=str(data.get("run_id") or "legacy"),
                attempt_id="legacy-1",
                compute_status=str(data.get("launch_state") or "unknown"),
                compute_exit_code=None,
                destinations=(),
                local_collection_status="not_requested",
                backend=str(data.get("backend") or "legacy"),
                created_at=str(data.get("created_at") or ""),
                schema_version=1,
                legacy_receipt=dict(data),
            )
        if sv != 2:
            raise StorageConfigError(f"Unsupported PublicationReceipt schema_version: {sv!r}.")
        raw_overlaps = data.get("overlaps") or {}
        overlaps = tuple(
            (str(k), tuple(str(n) for n in v)) for k, v in sorted(raw_overlaps.items())
        )
        return cls(
            run_id=str(data["run_id"]),
            attempt_id=str(data["attempt_id"]),
            compute_status=str(data["compute_status"]),
            compute_exit_code=data.get("compute_exit_code"),
            destinations=tuple(
                DestinationStatus.from_dict(d) for d in data.get("destinations") or ()
            ),
            local_collection_status=str(data.get("local_collection_status", "not_requested")),
            overlaps=overlaps,
            backend=str(data.get("backend", "generic")),
            created_at=str(data.get("created_at", "")),
            schema_version=2,
            legacy_receipt=data.get("legacy_receipt"),
            progress=data.get("progress"),
        )


def detect_destination_overlaps(
    rel_paths: Sequence[str],
    destinations: Sequence[OutputDestination],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Explicitly report every relative output path matched by more than one destination."""
    overlaps: list[tuple[str, tuple[str, ...]]] = []
    for rel in sorted(rel_paths):
        matched = tuple(d.name for d in destinations if d.selection_filter.matches(rel))
        if len(matched) > 1:
            overlaps.append((rel, matched))
    return tuple(overlaps)


def _reserved_output(rel: str) -> bool:
    return rel.partition("/")[0].casefold() in (".runplz", MANIFEST_FILENAME)


def _scan_output_tree(out_dir: Path) -> list[tuple[str, Path]]:
    root = Path(out_dir).resolve()
    if not root.exists():
        return []
    items: list[tuple[str, Path]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if _reserved_output(rel):
            continue
        if "\\" in rel or rel.rstrip() != rel:
            raise StorageConfigError(f"Cannot represent output path {rel!r} without changing it.")
        items.append((rel, path))
    return items


def _verify_remote_object(
    ref: StorageRef,
    expected: Union[_InventoryFile, PublishedFile],
    info: ObjectInfo,
    provider: Any,
    profile: Any,
    *,
    existing: bool = False,
) -> None:
    if info.is_dir or (info.size is not None and info.size != expected.size):
        raise StorageIntegrityError(f"Wrong size for {expected.path!r}.")
    composite = (
        existing and ref.scheme == "gs" and os.environ.get("RUNPLZ_GCS_COMPOSITE_PARTS", "0") != "0"
    )
    if composite and (not info.version or info.size is None):
        raise StorageIntegrityError(f"Cannot verify generation for {expected.path!r}.")
    if info.digest is not None and not composite:
        verify_digest_value(expected.sha256, info.digest, label=expected.path)
        return
    pinned = replace(ref, version=info.version, digest=expected.sha256)
    stream_object(pinned, provider, profile, size=expected.size)


def _transfer_file(
    ref: StorageRef,
    expected: _InventoryFile,
    source: Union[Path, PublishedFile, None],
    provider: Any,
    profile: Any,
    overwrite: bool,
) -> ObjectInfo:
    if source is None:
        raise StorageNotFoundError(f"No verified source for required file {expected.path!r}.")
    if isinstance(source, Path):
        return provider.put(
            ref,
            source,
            overwrite=overwrite,
            if_none_match=not overwrite,
            expected_digest=expected.sha256,
            profile=profile,
        )

    src = parse_ref(
        source.uri, profile=source.profile, digest=expected.sha256, version=source.version
    )
    return src.copy_to(ref, overwrite=overwrite, if_none_match=not overwrite)


def _publish_single_file(
    expected: _InventoryFile,
    source: Union[Path, PublishedFile, None],
    *,
    dest: OutputDestination,
    dest_root: StorageRef,
    provider: Any,
    profile: Any,
    resuming: bool,
) -> tuple[PublishedFile, int, int]:
    ref = dest_root.join(expected.path)
    overwrite = dest.conflict_policy == "overwrite"
    info = None
    if resuming or dest.conflict_policy == "skip_verified":
        try:
            existing = provider.stat(ref, profile=profile)
        except StorageNotFoundError:
            # A competing create after stat must still be detected.
            overwrite = False
        else:
            try:
                with telemetry.timed("verification"):
                    _verify_remote_object(ref, expected, existing, provider, profile, existing=True)
            except StorageIntegrityError as exc:
                if not overwrite:
                    raise StorageConflictError(
                        f"Conflicting object at {redact_uri(ref.uri)}."
                    ) from exc
            else:
                info = existing

    skipped = info is not None
    if info is None:
        with telemetry.timed("upload"):
            info = _transfer_file(ref, expected, source, provider, profile, overwrite)
        with telemetry.timed("verification"):
            _verify_remote_object(ref, expected, info, provider, profile)

    return (
        PublishedFile(
            path=expected.path,
            size=expected.size,
            sha256=expected.sha256,
            uri=redact_uri(ref.uri),
            profile=ref.profile,
            version=info.version,
            etag=info.etag,
        ),
        0 if skipped else expected.size,
        expected.size if skipped else 0,
    )


def _matching_manifest(ref, provider, profile, payload, limit, *, shared_retry):
    """A lost commit response may leave a matching manifest. Never replace it."""
    info = provider.stat(ref, profile=profile)
    if info.size is None or info.size > limit:
        raise StorageConflictError(f"Conflicting manifest at {redact_uri(ref.uri)}.")
    with provider.open_read(replace(ref, version=info.version), profile=profile) as reader:
        data = bytearray()
        while chunk := reader.read(min(65536, limit + 1 - len(data))):
            data.extend(chunk)
            if len(data) > limit:
                raise StorageConflictError(f"Conflicting manifest at {redact_uri(ref.uri)}.")
    try:
        current = json.loads(data)
    except ValueError:
        current = None
    if not isinstance(current, dict) or len(data) != info.size:
        raise StorageConflictError(f"Conflicting manifest at {redact_uri(ref.uri)}.")
    # An idempotent publication to a shared prefix can span attempts of one run.
    ignore = {"published_at", "rebuilt_from"}
    if "compute_exit_code" not in current:  # Manifests through 5.25.1 omitted it.
        ignore.add("compute_exit_code")
    if shared_retry and current.get("attempt_id"):
        ignore.add("attempt_id")
    if {k: v for k, v in current.items() if k not in ignore} != {
        k: v for k, v in payload.items() if k not in ignore
    }:
        raise StorageConflictError(f"Conflicting manifest at {redact_uri(ref.uri)}.")
    return info, bytes(data)


def _commit_manifest(dest, payload, ref, provider, profile, resuming):
    # A resumed publication never acquires deletion authority.
    owned = dest.grace_seconds is not None and dest.conflict_policy == "fail" and not resuming
    if dest.retention_profile:
        payload.update(
            exclusive=owned,
            retention=dest.retention,
            retention_profile=dest.retention_profile,
            grace_seconds=dest.grace_seconds,
            isolated=dest.isolate_runs,
        )
    data = json.dumps(payload, indent=2).encode("utf-8")
    overwrite = dest.conflict_policy == "overwrite"
    try:
        info = provider.put(
            ref, data, overwrite=overwrite, if_none_match=not overwrite, profile=profile
        )
    except StorageConflictError:
        if dest.grace_seconds is not None or not (
            resuming or dest.conflict_policy == "skip_verified"
        ):
            raise
        info, data = _matching_manifest(
            ref,
            provider,
            profile,
            payload,
            len(data) + 4096,
            shared_retry=not resuming and not dest.isolate_runs,
        )
    return dict(
        exclusive=owned,
        manifest_version=info.version,
        manifest_sha256=compute_sha256_bytes(data),
        retention_profile=dest.retention_profile,
        grace_seconds=dest.grace_seconds,
    )


def _publish_one_destination(
    dest: OutputDestination,
    status: DestinationStatus,
    sources: Optional[Mapping[str, Union[Path, PublishedFile]]],
    *,
    run_id: str,
    attempt_id: str,
    compute_status: str,
    compute_exit_code: Optional[int],
    max_workers: int,
    resuming: bool = False,
    rebuilt_from: Union[str, list[str], None] = None,
) -> DestinationStatus:
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise StorageConfigError(f"max_workers must be a positive int; got {max_workers!r}.")
    inventory = status.inventory
    if inventory is None:
        raise StorageConfigError(f"No original inventory for {dest.name!r}.")
    root = dest.attempt_root(run_id, attempt_id)
    provider, profile = resolve_provider(root)
    if (
        redact_uri(root.uri) != status.target_uri
        or provider._location_identity(root, profile) != status.profile_identity
    ):
        raise StorageConflictError(f"Destination changed before transfer for {dest.name!r}.")
    results: dict[str, tuple[PublishedFile, int, int]] = {}

    def publish(item: _InventoryFile) -> tuple[PublishedFile, int, int]:
        return _publish_single_file(
            item,
            sources.get(item.path) if sources is not None else None,
            dest=dest,
            dest_root=root,
            provider=provider,
            profile=profile,
            resuming=resuming,
        )

    def progress() -> dict[str, Any]:
        return dict(
            files=tuple(results[item.path][0] for item in inventory if item.path in results),
            bytes_uploaded=sum(up for _, up, _ in results.values()),
            bytes_skipped=sum(skip for _, _, skip in results.values()),
        )

    try:
        if max_workers == 1 or len(inventory) <= 1:
            for item in inventory:
                results[item.path] = publish(item)
        else:
            first_error = None
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(max_workers, len(inventory))
            ) as pool:
                futures = {
                    pool.submit(contextvars.copy_context().run, publish, item): item.path
                    for item in inventory
                }
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        results[futures[fut]] = fut.result()
                    except (StorageError, OSError) as exc:
                        if first_error is None:
                            first_error = exc
            if first_error is not None:
                raise first_error

        # Every inventory entry has a verified result before the commit.
        completed = progress()
        manifest_ref = root.join(MANIFEST_FILENAME)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "destination": dest.name,
            "complete": True,
            "compute_status": compute_status,
            "compute_exit_code": compute_exit_code,
            "volume_id": dest.volume_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "total_bytes": sum(item.size for item in inventory),
            "files": [f.to_dict() for f in completed["files"]],
        }
        if rebuilt_from is not None:
            payload["rebuilt_from"] = rebuilt_from
        with telemetry.timed("manifest"):
            commit = _commit_manifest(dest, payload, manifest_ref, provider, profile, resuming)
        return replace(
            status,
            **completed,
            **commit,
            status="published",
            error=None,
            manifest_uri=redact_uri(manifest_ref.uri),
            retry_requires_original_worker=False,
        )
    except (StorageError, OSError) as exc:
        if sources is None and isinstance(exc, StorageNotFoundError):
            raise StorageNotFoundError(
                f"Cannot resume {dest.name!r} without the original worker or a retained source."
            ) from exc
        return replace(
            status,
            **progress(),
            status="partial" if results else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )


def _destination_identity(root: StorageRef) -> Optional[str]:
    provider, profile = resolve_provider(root)
    return provider._location_identity(root, profile)


def _plan_destinations(
    files: Mapping[str, Path],
    destinations: Sequence[OutputDestination],
    rid: str,
    aid: str,
    ephemeral_worker: bool,
) -> list[DestinationStatus]:
    # Snapshot each selected file once, before any destination can change it.
    snapshots: dict[str, Union[_InventoryFile, Exception]] = {}
    plans = []
    for dest in destinations:
        selection = dest.selection_filter
        root = dest.attempt_root(rid, aid)
        inventory = []
        error = None
        for rel, path in files.items():
            if not selection.matches(rel):
                continue
            if rel not in snapshots:
                try:
                    with telemetry.timed("digest"):
                        info = parse_ref(path).stat()
                    if info.size is None or not info.digest:
                        raise StorageIntegrityError(f"Cannot snapshot {rel!r}.")
                    snapshots[rel] = _InventoryFile(rel, info.size, info.digest)
                except (StorageError, OSError) as exc:
                    snapshots[rel] = exc
            snapshot = snapshots[rel]
            if isinstance(snapshot, Exception):
                error = f"{type(snapshot).__name__}: {snapshot}"
                break
            inventory.append(snapshot)
        plans.append(
            DestinationStatus(
                name=dest.name,
                status="failed" if error else "pending",
                error=error,
                required=dest.required,
                retention=dest.retention,
                retention_profile=dest.retention_profile,
                grace_seconds=dest.grace_seconds,
                target_uri=redact_uri(root.uri),
                target_profile=root.profile,
                profile_identity=_destination_identity(root),
                volume_id=dest.volume_id,
                isolate_runs=dest.isolate_runs,
                selection=selection,
                inventory=None if error else tuple(inventory),
                retry_requires_original_worker=ephemeral_worker,
            )
        )
    return plans


def _available_files(status: DestinationStatus) -> dict[_InventoryFile, PublishedFile]:
    return {_InventoryFile(f.path, f.size, f.sha256): f for f in status.files if f.verified}


def _validate_names(destinations: Sequence[Union[OutputDestination, DestinationStatus]]) -> None:
    names = [d.name for d in destinations]
    if len(names) != len(set(names)):
        raise StorageConfigError("OutputDestination names must be unique.")


def _aliases(left: Path, right: Path) -> bool:
    """Ask the destination filesystem only when two spellings could collide."""
    parent = Path(left.anchor)
    for a, b in zip(left.parts[1:], right.parts[1:]):
        if a != b:
            if (parent / a).exists() or (parent / b).exists():
                try:
                    if not (parent / a).samefile(parent / b):
                        return False
                except FileNotFoundError:
                    return False
            else:
                # Probe absent spellings on the same filesystem without creating either target.
                existing = next(p for p in (parent, *parent.parents) if p.is_dir())
                with tempfile.TemporaryDirectory(dir=existing) as scratch:
                    (Path(scratch) / a).touch()
                    if not (Path(scratch) / b).exists():
                        return False
        parent /= a
    return True


def _validate_output_layout(plans: Sequence[DestinationStatus]) -> None:
    """Reserve every payload and commit marker, including omitted retry destinations."""
    owners: dict[tuple[tuple[str, Optional[str]], str], list[tuple[str, str]]] = {}
    for plan in plans:
        root = parse_ref(plan.target_uri, profile=plan.target_profile, kind="prefix")
        provider, profile = resolve_provider(root)
        local_root = provider.resolve_local_path(root, profile=profile)
        namespace = (
            ("file", None)
            if local_root is not None
            else provider.publication_namespace(root, profile=profile)
        )
        entries = plan.inventory if plan.inventory is not None else plan.files
        for path in (MANIFEST_FILENAME, *(item.path for item in entries)):
            if local_root is not None:
                location = str((local_root / path).resolve())
            else:
                location = root.join(path).location
            key = (
                namespace,
                unicodedata.normalize("NFC", location).casefold()
                if local_root is not None
                else location,
            )
            matches = owners.setdefault(key, [])
            for previous, name in matches:
                if previous == location or _aliases(Path(previous), Path(location)):
                    raise StorageConfigError(
                        f"Destinations {name!r} and {plan.name!r} share a payload or manifest "
                        f"at {path!r}."
                    )
            matches.append((location, plan.name))


def publish_outputs(
    out_dir: Union[str, Path],
    destinations: Sequence[OutputDestination],
    *,
    run_id: Optional[str] = None,
    attempt_id: Optional[str] = None,
    compute_status: str = "succeeded",
    compute_exit_code: Optional[int] = 0,
    backend: str = "generic",
    ephemeral_worker: bool = True,
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]] = None,
    max_workers: int = 4,
) -> PublicationReceipt:
    """Publish outputs from ``out_dir`` directly to each declared destination.

    Returns a compact, redacted :class:`PublicationReceipt` with independent
    compute and per-destination statuses. Never deletes local or retained data.
    """
    _validate_names(destinations)
    rid = run_id or uuid.uuid4().hex
    aid = attempt_id or f"attempt-{uuid.uuid4().hex[:8]}"
    files = dict(_scan_output_tree(Path(out_dir)))
    overlaps = detect_destination_overlaps(list(files), destinations)

    with telemetry.measure() as stats:
        plans = _plan_destinations(files, destinations, rid, aid, ephemeral_worker)
        _validate_output_layout(plans)
        statuses: list[DestinationStatus] = []
        for dest, plan in zip(destinations, plans):
            if plan.error is not None:
                statuses.append(plan)
                continue
            if dest.volume_id is not None and volume_id_resolver is not None:
                live_id = volume_id_resolver(dest.attempt_root(rid, aid))
                if live_id != dest.volume_id:
                    statuses.append(
                        replace(
                            plan,
                            status="failed",
                            error=(
                                f"Volume identity changed: expected {dest.volume_id!r}, "
                                f"got {live_id!r} (refusing to publish into recreated volume)."
                            ),
                        )
                    )
                    continue
            statuses.append(
                _publish_one_destination(
                    dest,
                    plan,
                    files,
                    run_id=rid,
                    attempt_id=aid,
                    compute_status=compute_status,
                    compute_exit_code=compute_exit_code,
                    max_workers=max_workers,
                )
            )

    retained = set().union(
        *(
            _available_files(s)
            for s in statuses
            if s.status == "published" and s.retention == "retain"
        )
    )
    for idx, status in enumerate(statuses):
        if (
            status.retry_requires_original_worker
            and status.inventory is not None
            and set(status.inventory) <= retained.union(_available_files(status))
        ):
            statuses[idx] = replace(status, retry_requires_original_worker=False)

    return PublicationReceipt(
        run_id=rid,
        attempt_id=aid,
        compute_status=compute_status,
        compute_exit_code=compute_exit_code,
        destinations=tuple(statuses),
        progress=stats.data,
        local_collection_status="not_requested",
        overlaps=overlaps,
        backend=backend,
        created_at=datetime.now(timezone.utc).isoformat(),
        schema_version=2,
    )


def _verify_published(root: StorageRef, status: DestinationStatus) -> None:
    """Check the live head, not a historic version that may still be readable."""
    provider, profile = resolve_provider(root)

    def current(
        path: str, uri: Optional[str], version: Optional[str]
    ) -> tuple[StorageRef, ObjectInfo]:
        ref = root.join(path)
        if redact_uri(ref.uri) != uri:
            raise StorageConflictError(f"Invalid receipt for {path!r}.")
        info = provider.stat(ref, profile=profile)
        if info.is_dir or (version is not None and info.version != version):
            raise StorageConflictError(f"Version changed for {path!r}.")
        return ref, info

    try:
        marker, info = current(MANIFEST_FILENAME, status.manifest_uri, status.manifest_version)
        if not status.manifest_sha256:
            raise StorageConflictError("Missing manifest digest.")
        pinned = replace(marker, version=info.version, digest=status.manifest_sha256)
        stream_object(pinned, provider, profile, size=info.size)
        for item in status.files:
            if item.profile != root.profile:
                raise StorageConflictError(f"Profile changed for {item.path!r}.")
            ref, info = current(item.path, item.uri, item.version)
            _verify_remote_object(ref, item, info, provider, profile, existing=True)
    except (StorageNotFoundError, StorageConflictError, StorageIntegrityError) as exc:
        raise StorageConflictError(
            f"Cannot verify published destination {status.name!r}: {exc}"
        ) from exc


def _validate_retry(
    receipt: PublicationReceipt,
    destinations: Sequence[OutputDestination],
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]],
) -> None:
    _validate_names(destinations)
    _validate_names(receipt.destinations)
    _validate_output_layout(receipt.destinations)
    statuses = {s.name: s for s in receipt.destinations}
    for dest in destinations:
        old = statuses.get(dest.name)
        if old is None:
            raise StorageConfigError(f"Unknown publication destination {dest.name!r}.")
        root = dest.attempt_root(receipt.run_id, receipt.attempt_id)
        if old.inventory is None or old.selection is None or old.isolate_runs is None:
            raise StorageConfigError(
                f"Cannot resume {dest.name!r} without its original inventory and selection."
            )
        if (
            old.target_uri != redact_uri(root.uri)
            or old.target_profile != root.profile
            or old.profile_identity != _destination_identity(root)
            or old.volume_id != dest.volume_id
            or old.isolate_runs != dest.isolate_runs
            or old.selection != dest.selection_filter
            or old.required != dest.required
            or old.retention != dest.retention
            or old.retention_profile != dest.retention_profile
            or old.grace_seconds != dest.grace_seconds
        ):
            raise StorageConflictError(
                f"Destination identity or selection changed for {dest.name!r}."
            )
        if dest.volume_id is not None and volume_id_resolver is not None:
            live_id = volume_id_resolver(root)
            if live_id != dest.volume_id:
                raise StorageConflictError(
                    f"Volume identity changed for {dest.name!r}: "
                    f"expected {dest.volume_id!r}, got {live_id!r}."
                )
        paths = {item.path for item in old.inventory}
        if (
            len(paths) != len(old.inventory)
            or any(_reserved_output(path) for path in paths)
            or old.status == "published"
            and (len(old.files) != len(paths) or set(old.inventory) != _available_files(old).keys())
        ):
            raise StorageConflictError(f"Invalid publication inventory for {dest.name!r}.")
        if old.status == "published":
            _verify_published(root, old)


def resume_publication(
    receipt: PublicationReceipt,
    destinations: Sequence[OutputDestination],
    *,
    durable_source_destination: Optional[str] = None,
    out_dir: Optional[Union[str, Path]] = None,
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]] = None,
    max_workers: int = 4,
) -> PublicationReceipt:
    """Resume only the original inventory, reusing verified destination files.

    Validate all requested destinations before writing. Prefer a retained
    archive covering the entire selection, even if a smaller one came first.
    """
    _validate_retry(receipt, destinations, volume_id_resolver)
    specs = {d.name: d for d in destinations}
    retained = {
        s.name: _available_files(s)
        for s in receipt.destinations
        if s.status == "published" and s.retention == "retain"
    }
    if out_dir is None and durable_source_destination is not None:
        if durable_source_destination not in retained:
            raise StorageNotFoundError(
                f"Durable source destination {durable_source_destination!r} "
                "is not published or retained."
            )
        retained = {durable_source_destination: retained[durable_source_destination]}

    updated: list[DestinationStatus] = []
    for old in receipt.destinations:
        dest = specs.get(old.name)
        if dest is None or old.status == "published":
            updated.append(old)
            continue
        assert old.inventory is not None  # checked by _validate_retry
        sources: dict[str, Union[Path, PublishedFile]] = {}
        rebuilt_from = None
        if out_dir is not None:
            selection = dest.selection_filter
            sources.update(
                (rel, path)
                for rel, path in _scan_output_tree(Path(out_dir))
                if selection.matches(rel)
            )
            extra = sources.keys() - {item.path for item in old.inventory}
            if extra:
                updated.append(replace(old, error=f"Unexpected output file {min(extra)!r}."))
                continue
        else:
            # Prefer one complete source. Otherwise fill gaps from filtered
            # archives and require verified existing objects for any missing paths.
            selected = next(
                (
                    name
                    for name, available in retained.items()
                    if all(item in available for item in old.inventory)
                ),
                None,
            )
            contributors = []
            for name, available in retained.items():
                if selected is not None and name != selected:
                    continue
                missing = [
                    item for item in old.inventory if item.path not in sources and item in available
                ]
                if missing:
                    contributors.append(name)
                    sources.update((item.path, available[item]) for item in missing)
            if contributors:
                rebuilt_from = contributors[0] if len(contributors) == 1 else contributors

        updated.append(
            _publish_one_destination(
                dest,
                old,
                sources if out_dir is not None or retained else None,
                run_id=receipt.run_id,
                attempt_id=receipt.attempt_id,
                compute_status=receipt.compute_status,
                compute_exit_code=receipt.compute_exit_code,
                max_workers=max_workers,
                resuming=True,
                rebuilt_from=rebuilt_from,
            )
        )

    return replace(receipt, destinations=tuple(updated))


def resolve_published_artifact(
    receipt: PublicationReceipt,
    destination_name: str,
    rel_path: Optional[str] = None,
) -> StorageRef:
    """Resolve a published destination (or pinned file) by reference for downstream jobs."""
    dest = receipt.destination(destination_name)
    if dest.status != "published":
        raise StorageNotFoundError(
            f"Destination {destination_name!r} is in state {dest.status!r}, not 'published'."
        )
    if rel_path is None:
        return parse_ref(dest.target_uri, profile=dest.target_profile, kind="prefix")
    norm = rel_path.lstrip("/")
    for f in dest.files:
        if f.path == norm and f.verified:
            return parse_ref(
                f.uri, profile=f.profile, kind="file", digest=f.sha256, version=f.version
            )
    raise StorageNotFoundError(
        f"Artifact {norm!r} not found in published destination {destination_name!r}."
    )


def collect_from_receipt(
    receipt: PublicationReceipt,
    destination_name: str,
    dest_dir: Union[str, Path],
    *,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    profile: Optional[str] = None,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
    dry_run: bool = False,
) -> PublicationReceipt:
    """Selectively download verified artifacts from a published destination (#177 + #215)."""
    dest_status = receipt.destination(destination_name)
    if dest_status.status != "published":
        raise StorageNotFoundError(
            f"Destination {destination_name!r} is {dest_status.status!r}; cannot collect."
        )
    filt = build_collection_filter(include=include, exclude=exclude, profile=profile)
    candidates = [CollectionEntry(path=f.path, size=f.size) for f in dest_status.files]
    out_root = Path(dest_dir).resolve()
    preflight = preflight_collection(
        candidates,
        filt,
        out_root,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
    )
    if not preflight.ok:
        raise ValueError(preflight.reason or "Selective collection preflight failed.")
    if dry_run:
        return receipt

    out_root.mkdir(parents=True, exist_ok=True)
    for pf in dest_status.files:
        if not filt.matches(pf.path):
            continue
        ref = parse_ref(
            pf.uri, profile=pf.profile, kind="file", digest=pf.sha256, version=pf.version
        )
        provider, prof = resolve_provider(ref)
        target = (out_root / pf.path).resolve()
        target.relative_to(out_root)
        provider.materialize(ref, target, overwrite=True, verify_digest=True, profile=prof)

    new_local_status = (
        "complete" if (filt.is_unfiltered and preflight.skipped_files == 0) else "partial"
    )
    return replace(receipt, local_collection_status=new_local_status)


def write_publication_receipt(path: Union[str, Path], receipt: PublicationReceipt) -> Path:
    """Atomically write a redacted :class:`PublicationReceipt` to ``path``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=str(dest.parent), prefix=".runplz-receipt-", delete=False, encoding="utf-8"
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp as fh:
            fh.write(receipt.to_json())
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        return dest
    finally:
        tmp_path.unlink(missing_ok=True)


def read_publication_receipt(path: Union[str, Path]) -> PublicationReceipt:
    """Read a v2 :class:`PublicationReceipt` or legacy v1 detached run receipt."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return PublicationReceipt.from_dict(raw)
