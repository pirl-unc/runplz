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
import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional, Sequence, Union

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
    StorageNotFoundError,
)
from runplz.storage.registry import parse_ref, resolve_provider
from runplz.storage.types import (
    StorageRef,
    compute_sha256_bytes,
    compute_sha256_file,
    redact_uri,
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
        if not self.isolate_runs:
            return self.target
        return self.target.join("runs", run_id, "attempts", attempt_id, kind="prefix")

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
        return json.dumps(self.to_dict(), indent=2)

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


def _scan_output_tree(out_dir: Path) -> list[tuple[str, Path]]:
    root = Path(out_dir).resolve()
    if not root.exists():
        return []
    items: list[tuple[str, Path]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if PurePosixPath(rel).parts[0].casefold() == ".runplz":
            continue
        items.append((rel, path))
    return items


def _verify_remote_object(
    ref: StorageRef,
    expected_sha256: str,
    *,
    info_digest: Optional[str],
    provider: Any,
    profile: Any,
) -> None:
    if info_digest is not None:
        verify_digest_value(expected_sha256, info_digest, label=redact_uri(ref.uri))
        return
    # Re-read remote bytes when provider does not return a strong SHA-256 digest on put()
    with provider.open_read(ref, profile=profile) as reader:
        actual = compute_sha256_bytes(reader.read())
    verify_digest_value(expected_sha256, actual, label=redact_uri(ref.uri))


def _check_existing_verified(
    ref: StorageRef, expected_sha256: str, provider: Any, profile: Any
) -> Optional[tuple[Optional[str], Optional[str]]]:
    try:
        info = provider.stat(ref, profile=profile)
    except StorageNotFoundError:
        return None
    if ref.scheme == "gs" and os.environ.get("RUNPLZ_GCS_COMPOSITE_PARTS", "0") != "0":
        # Caller metadata alone cannot prove a previously published generation.
        from runplz.storage.ranges import worker_budget

        if not info.version or info.size is None:
            return None
        pinned = replace(ref, version=info.version)
        budget = worker_budget()
        size = min(8 * 1024**2, budget.max_bytes)
        digest = hashlib.sha256()
        with telemetry.timed("verification"):
            for pos in range(0, info.size, size):
                length = min(size, info.size - pos)
                with (
                    budget.stream(length, None),
                    provider.open_read(
                        pinned, profile=profile, offset=pos, length=length
                    ) as stream,
                ):
                    chunk = stream.read(length)
                    if len(chunk) != length:
                        return None
                    digest.update(chunk)
                    del chunk
        return (
            (info.version, info.etag) if "sha256:" + digest.hexdigest() == expected_sha256 else None
        )
    if info.digest is not None:
        if info.digest == expected_sha256:
            return info.version, info.etag
        return None
    try:
        with provider.open_read(ref, profile=profile) as reader:
            actual = compute_sha256_bytes(reader.read())
        if actual == expected_sha256:
            return info.version, info.etag
    except StorageError:
        return None
    return None


def _publish_single_file(
    rel: str,
    local_path: Path,
    *,
    dest: OutputDestination,
    dest_root: StorageRef,
    provider: Any,
    profile: Any,
) -> tuple[PublishedFile, int, int]:
    """Upload or skip-verify one file, returning ``(PublishedFile, uploaded, skipped)``."""
    with telemetry.timed("digest"):
        expected_digest = compute_sha256_file(local_path)
    size = local_path.stat().st_size
    obj_ref = dest_root.join(rel)

    if dest.conflict_policy == "skip_verified":
        existing = _check_existing_verified(obj_ref, expected_digest, provider, profile)
        if existing is not None:
            return (
                PublishedFile(
                    path=rel,
                    size=size,
                    sha256=expected_digest,
                    uri=redact_uri(obj_ref.uri),
                    profile=obj_ref.profile,
                    version=existing[0],
                    etag=existing[1],
                    verified=True,
                ),
                0,
                size,
            )

    overwrite = dest.conflict_policy == "overwrite"
    with telemetry.timed("upload"):
        info = provider.put(
            obj_ref,
            local_path,
            overwrite=overwrite,
            if_none_match=not overwrite,
            expected_digest=expected_digest,
            profile=profile,
        )
    with telemetry.timed("verification"):
        _verify_remote_object(
            obj_ref,
            expected_digest,
            info_digest=info.digest,
            provider=provider,
            profile=profile,
        )
    return (
        PublishedFile(
            path=rel,
            size=size,
            sha256=expected_digest,
            uri=redact_uri(obj_ref.uri),
            profile=obj_ref.profile,
            version=info.version,
            etag=info.etag,
            verified=True,
        ),
        size,
        0,
    )


def _commit_manifest(dest, payload, ref, provider, profile):
    # A verified preexisting object may belong to somebody else. A resumed
    # or reconstructed publication never grants new deletion authority.
    owned = (
        dest.grace_seconds is not None
        and dest.conflict_policy == "fail"
        and "rebuilt_from" not in payload
    )
    if dest.retention_profile:
        payload.update(
            exclusive=owned,
            retention=dest.retention,
            retention_profile=dest.retention_profile,
            grace_seconds=dest.grace_seconds,
            isolated=dest.isolate_runs,
        )
    data = json.dumps(payload, indent=2).encode("utf-8")
    exclusive = dest.grace_seconds is not None
    info = provider.put(
        ref, data, overwrite=not exclusive, if_none_match=exclusive, profile=profile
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
    files: Sequence[tuple[str, Path]],
    *,
    run_id: str,
    attempt_id: str,
    compute_status: str,
    ephemeral_worker: bool,
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]] = None,
    max_workers: int = 4,
) -> DestinationStatus:
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise StorageConfigError(f"max_workers must be a positive int; got {max_workers!r}.")
    dest_root = dest.attempt_root(run_id, attempt_id)
    provider, profile = resolve_provider(dest_root)

    if dest.volume_id is not None and volume_id_resolver is not None:
        live_vol_id = volume_id_resolver(dest_root)
        if live_vol_id != dest.volume_id:
            return DestinationStatus(
                name=dest.name,
                status="failed",
                required=dest.required,
                retention=dest.retention,
                target_uri=redact_uri(dest_root.uri),
                target_profile=dest_root.profile,
                volume_id=dest.volume_id,
                error=(
                    f"Destination volume identity changed: expected {dest.volume_id!r}, "
                    f"got {live_vol_id!r} (refusing to publish into recreated volume)."
                ),
                retry_requires_original_worker=ephemeral_worker,
            )

    filt = dest.selection_filter
    selected = [(rel, p) for rel, p in files if filt.matches(rel)]
    published_files: list[PublishedFile] = []
    bytes_uploaded = 0
    bytes_skipped = 0

    try:
        if max_workers == 1 or len(selected) <= 1:
            for rel, local_path in selected:
                pf, up_b, sk_b = _publish_single_file(
                    rel,
                    local_path,
                    dest=dest,
                    dest_root=dest_root,
                    provider=provider,
                    profile=profile,
                )
                bytes_uploaded += up_b
                bytes_skipped += sk_b
                published_files.append(pf)
        else:
            results_by_idx: dict[int, tuple[PublishedFile, int, int]] = {}
            first_error: Optional[BaseException] = None
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(max_workers, len(selected))
            ) as pool:
                future_to_idx = {
                    pool.submit(
                        contextvars.copy_context().run,
                        _publish_single_file,
                        rel,
                        local_path,
                        dest=dest,
                        dest_root=dest_root,
                        provider=provider,
                        profile=profile,
                    ): idx
                    for idx, (rel, local_path) in enumerate(selected)
                }
                for fut in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        results_by_idx[idx] = fut.result()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
            # Preserve deterministic order for both succeeded and partial statuses
            for idx in sorted(results_by_idx):
                pf, up_b, sk_b = results_by_idx[idx]
                bytes_uploaded += up_b
                bytes_skipped += sk_b
                published_files.append(pf)
            if first_error is not None:
                raise first_error

        # Publish completion manifest LAST so interrupted uploads never look complete!
        manifest_ref = dest_root.join(MANIFEST_FILENAME)
        manifest_payload = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "destination": dest.name,
            "complete": True,
            "compute_status": compute_status,
            "volume_id": dest.volume_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "total_bytes": sum(f.size for f in published_files),
            "files": [f.to_dict() for f in published_files],
        }
        with telemetry.timed("manifest"):
            commit = _commit_manifest(dest, manifest_payload, manifest_ref, provider, profile)
        return DestinationStatus(
            **commit,
            name=dest.name,
            status="published",
            required=dest.required,
            retention=dest.retention,
            target_uri=redact_uri(dest_root.uri),
            target_profile=dest_root.profile,
            manifest_uri=redact_uri(manifest_ref.uri),
            volume_id=dest.volume_id,
            files=tuple(published_files),
            bytes_uploaded=bytes_uploaded,
            bytes_skipped=bytes_skipped,
            error=None,
            retry_requires_original_worker=False,
        )
    except (StorageError, OSError) as exc:
        partial_status = "partial" if published_files else "failed"
        return DestinationStatus(
            name=dest.name,
            status=partial_status,
            required=dest.required,
            retention=dest.retention,
            target_uri=redact_uri(dest_root.uri),
            target_profile=dest_root.profile,
            manifest_uri=None,  # manifest deliberately NOT written on failure!
            volume_id=dest.volume_id,
            files=tuple(published_files),
            bytes_uploaded=bytes_uploaded,
            bytes_skipped=bytes_skipped,
            error=f"{type(exc).__name__}: {exc}",
            retry_requires_original_worker=ephemeral_worker,
        )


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
    names = [d.name for d in destinations]
    if len(names) != len(set(names)):
        raise StorageConfigError("OutputDestination names must be unique.")

    rid = run_id or uuid.uuid4().hex
    aid = attempt_id or f"attempt-{uuid.uuid4().hex[:8]}"
    files = _scan_output_tree(Path(out_dir))
    overlaps = detect_destination_overlaps([rel for rel, _ in files], destinations)

    with telemetry.measure() as stats:
        statuses: list[DestinationStatus] = []
        for dest in destinations:
            statuses.append(
                _publish_one_destination(
                    dest,
                    files,
                    run_id=rid,
                    attempt_id=aid,
                    compute_status=compute_status,
                    ephemeral_worker=ephemeral_worker,
                    volume_id_resolver=volume_id_resolver,
                    max_workers=max_workers,
                )
            )

    # If at least one durable retained destination succeeded with all files, retry
    # of other destinations does NOT require the original ephemeral worker!
    all_rel_paths = {rel for rel, _ in files}
    durable_complete_exists = any(
        s.status == "published"
        and s.retention == "retain"
        and all_rel_paths.issubset({f.path for f in s.files})
        for s in statuses
    )
    if durable_complete_exists:
        statuses = [
            replace(s, retry_requires_original_worker=False) if s.status != "published" else s
            for s in statuses
        ]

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


def resume_publication(
    receipt: PublicationReceipt,
    destinations: Sequence[OutputDestination],
    *,
    durable_source_destination: Optional[str] = None,
    out_dir: Optional[Union[str, Path]] = None,
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]] = None,
    max_workers: int = 4,
) -> PublicationReceipt:
    """Safely resume incomplete destination uploads without rerunning user code.

    Skips already-verified objects on each target. When the original worker is
    gone (``out_dir is None``), rebuilds incomplete destinations from a retained
    durable destination (e.g. the full remote archive). Raises clearly when no
    durable source exists because the original source was ephemeral.
    """
    dest_by_name = {d.name: d for d in destinations}
    status_by_name = {s.name: s for s in receipt.destinations}

    # Find durable source destination if worker local directory is unavailable
    source_dest_status: Optional[DestinationStatus] = None
    if out_dir is None:
        if durable_source_destination is not None:
            cand = status_by_name.get(durable_source_destination)
            if cand is None or cand.status != "published":
                raise StorageNotFoundError(
                    f"Durable source destination {durable_source_destination!r} is not published."
                )
            source_dest_status = cand
        else:
            for cand in receipt.destinations:
                if cand.status == "published" and cand.retention == "retain" and cand.files:
                    source_dest_status = cand
                    break

    updated: list[DestinationStatus] = []
    for old_status in receipt.destinations:
        if old_status.status == "published":
            # Verify destination volume identity hasn't changed if resolver provided
            dest_spec = dest_by_name.get(old_status.name)
            if (
                dest_spec is not None
                and dest_spec.volume_id is not None
                and volume_id_resolver is not None
            ):
                live_id = volume_id_resolver(
                    dest_spec.attempt_root(receipt.run_id, receipt.attempt_id)
                )
                if live_id != dest_spec.volume_id:
                    raise StorageConflictError(
                        f"Volume identity changed for {old_status.name!r}: "
                        f"expected {dest_spec.volume_id!r}, got {live_id!r}."
                    )
            updated.append(old_status)
            continue

        dest_spec = dest_by_name.get(old_status.name)
        if dest_spec is None:
            updated.append(old_status)
            continue

        if out_dir is not None:
            resumed_spec = replace(dest_spec, conflict_policy="skip_verified")
            files = _scan_output_tree(Path(out_dir))
            updated.append(
                _publish_one_destination(
                    resumed_spec,
                    files,
                    run_id=receipt.run_id,
                    attempt_id=receipt.attempt_id,
                    compute_status=receipt.compute_status,
                    ephemeral_worker=False,
                    volume_id_resolver=volume_id_resolver,
                    max_workers=max_workers,
                )
            )
            continue

        if source_dest_status is None:
            raise StorageNotFoundError(
                f"Cannot resume destination {old_status.name!r}: original worker source was "
                "ephemeral and no published durable source destination is available "
                "(retry requires original worker or rerunning the job)."
            )

        updated.append(
            _rebuild_destination_from_durable(
                dest_spec,
                source_dest_status,
                receipt=receipt,
                volume_id_resolver=volume_id_resolver,
            )
        )

    return replace(receipt, destinations=tuple(updated))


def _rebuild_destination_from_durable(
    dest: OutputDestination,
    source_status: DestinationStatus,
    *,
    receipt: PublicationReceipt,
    volume_id_resolver: Optional[Callable[[StorageRef], Optional[str]]],
) -> DestinationStatus:
    dest_root = dest.attempt_root(receipt.run_id, receipt.attempt_id)
    dst_provider, dst_profile = resolve_provider(dest_root)

    if dest.volume_id is not None and volume_id_resolver is not None:
        live_id = volume_id_resolver(dest_root)
        if live_id != dest.volume_id:
            raise StorageConflictError(
                f"Volume identity changed for {dest.name!r}: "
                f"expected {dest.volume_id!r}, got {live_id!r}."
            )

    filt = dest.selection_filter
    matching = [f for f in source_status.files if filt.matches(f.path)]
    published: list[PublishedFile] = []
    bytes_uploaded = 0
    bytes_skipped = 0

    try:
        for src_file in matching:
            obj_ref = dest_root.join(src_file.path)
            existing = _check_existing_verified(obj_ref, src_file.sha256, dst_provider, dst_profile)
            if existing is not None:
                bytes_skipped += src_file.size
                published.append(
                    PublishedFile(
                        path=src_file.path,
                        size=src_file.size,
                        sha256=src_file.sha256,
                        uri=redact_uri(obj_ref.uri),
                        profile=obj_ref.profile,
                        version=existing[0],
                        etag=existing[1],
                        verified=True,
                    )
                )
                continue

            src_ref = parse_ref(
                src_file.uri,
                profile=src_file.profile,
                digest=src_file.sha256,
                version=src_file.version,
            )
            src_provider, src_profile = resolve_provider(src_ref)
            same_prov = src_provider.name == dst_provider.name and src_ref.scheme == obj_ref.scheme
            if same_prov and dst_provider.capabilities(dst_profile).remote_copy:
                info = dst_provider.copy(
                    src_ref,
                    obj_ref,
                    overwrite=True,
                    src_profile=src_profile,
                    dst_profile=dst_profile,
                )
            else:
                with src_provider.open_read(src_ref, profile=src_profile) as reader:
                    raw = reader.read()
                verify_digest_value(src_file.sha256, compute_sha256_bytes(raw), label=src_file.path)
                info = dst_provider.put(
                    obj_ref,
                    raw,
                    overwrite=True,
                    expected_digest=src_file.sha256,
                    profile=dst_profile,
                )
            _verify_remote_object(
                obj_ref,
                src_file.sha256,
                info_digest=info.digest,
                provider=dst_provider,
                profile=dst_profile,
            )
            bytes_uploaded += src_file.size
            published.append(
                PublishedFile(
                    path=src_file.path,
                    size=src_file.size,
                    sha256=src_file.sha256,
                    uri=redact_uri(obj_ref.uri),
                    profile=obj_ref.profile,
                    version=info.version,
                    etag=info.etag,
                    verified=True,
                )
            )

        manifest_ref = dest_root.join(MANIFEST_FILENAME)
        manifest_payload = {
            "schema_version": 1,
            "run_id": receipt.run_id,
            "attempt_id": receipt.attempt_id,
            "destination": dest.name,
            "complete": True,
            "compute_status": receipt.compute_status,
            "rebuilt_from": source_status.name,
            "volume_id": dest.volume_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "total_bytes": sum(f.size for f in published),
            "files": [f.to_dict() for f in published],
        }
        commit = _commit_manifest(dest, manifest_payload, manifest_ref, dst_provider, dst_profile)
        return DestinationStatus(
            **commit,
            name=dest.name,
            status="published",
            required=dest.required,
            retention=dest.retention,
            target_uri=redact_uri(dest_root.uri),
            target_profile=dest_root.profile,
            manifest_uri=redact_uri(manifest_ref.uri),
            volume_id=dest.volume_id,
            files=tuple(published),
            bytes_uploaded=bytes_uploaded,
            bytes_skipped=bytes_skipped,
            error=None,
            retry_requires_original_worker=False,
        )
    except (StorageError, OSError) as exc:
        return DestinationStatus(
            name=dest.name,
            status="partial" if published else "failed",
            required=dest.required,
            retention=dest.retention,
            target_uri=redact_uri(dest_root.uri),
            target_profile=dest_root.profile,
            manifest_uri=None,
            volume_id=dest.volume_id,
            files=tuple(published),
            bytes_uploaded=bytes_uploaded,
            bytes_skipped=bytes_skipped,
            error=f"{type(exc).__name__}: {exc}",
            retry_requires_original_worker=False,
        )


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
