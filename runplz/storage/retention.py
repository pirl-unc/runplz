"""Opt-in expiry for isolated, committed outputs. Never discover objects by listing."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import replace
from datetime import datetime

from runplz.storage.errors import StorageError, StorageNotFoundError
from runplz.storage.publication import MANIFEST_FILENAME, OutputDestination
from runplz.storage.registry import parse_ref, resolve_provider
from runplz.storage.types import StorageRef, compute_sha256_bytes, redact_uri

__all__ = ["RetentionProfile"]


def _stamp(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Use a nonnegative Unix timestamp")
    return value


def _pinned(version):
    return isinstance(version, str) and version.strip() == version and version not in ("", "null")


def _references(values):
    if isinstance(values, (StorageRef, str)):
        values = (values,)
    refs = set()
    for ref in values:
        uri = ref.uri if isinstance(ref, StorageRef) else ref
        if not isinstance(uri, str) or not uri.strip():
            raise ValueError("Expected nonempty names or storage references")
        refs.add(uri.rstrip("/"))
    return refs


def _protected(refs, receipt, dest):
    root = dest.target_uri.rstrip("/")
    return any(
        v in (receipt.run_id, dest.name, root)
        or v.startswith(root + "/")
        or root.startswith(v + "/")
        for v in refs
    )


class RetentionProfile:
    """Map destination classes to trusted roots and optional grace periods in seconds."""

    def __init__(self, name, classes):
        if not name or not classes:
            raise ValueError("Expected a named profile with at least one retention class")
        self.name = name
        self._classes = {}
        roots = set()
        for label, (root, grace) in classes.items():
            target = parse_ref(root, kind="prefix")
            if (
                target.uri in roots
                or target.version
                or target.digest
                or target.uri != redact_uri(target.uri)
            ):
                raise ValueError("Require distinct, unversioned roots without credentials")
            roots.add(target.uri)
            self._classes[label] = OutputDestination(
                name=label,
                target=target,
                retention="retain" if grace is None else "ephemeral",
                retention_profile=name,
                grace_seconds=grace,
            )

    def output(self, label, *, required=True, include=(), exclude=(), collection_profile=None):
        """Build a serializable destination. Only the selected root travels to the worker."""
        return replace(
            self._classes[label],
            required=required,
            include=tuple(include),
            exclude=tuple(exclude),
            collection_profile=collection_profile,
        )

    def _exclusion(self, rc, d, live, held, released, now):
        if (
            rc.schema_version != 2
            or rc.compute_status != "succeeded"
            or rc.compute_exit_code not in (None, 0)
        ):
            return "unsuccessful or unknown compute"
        if not rc.delivery_ok or any(s.status != "published" for s in rc.destinations):
            return "incomplete delivery"
        if d.retention != "ephemeral":
            return "retained"
        rule = self._classes.get(d.name)
        if (
            not rule
            or d.retention_profile != self.name
            or rule.grace_seconds is None
            or d.grace_seconds != rule.grace_seconds
        ):
            return "no matching expiry policy"
        if _protected(held, rc, d):
            return "held"
        if _protected(live, rc, d):
            return "active reader"
        if released is None:
            return "awaiting release"
        try:
            stamp = datetime.fromisoformat(rc.created_at)
            if not stamp.tzinfo:
                return "unknown publication time"
            if now < max(stamp.timestamp(), released) + rule.grace_seconds:
                return "grace period"
        except (ValueError, TypeError, OverflowError):
            return "unknown publication time"
        if any(
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value)
            for value in (rc.run_id, rc.attempt_id)
        ):
            return "invalid run or attempt"
        root = rule.attempt_root(rc.run_id, rc.attempt_id)
        if (
            not d.exclusive
            or d.target_uri != root.uri
            or d.target_profile != root.profile
            or d.volume_id is not None
            or d.manifest_uri != root.join(MANIFEST_FILENAME).uri
            or sum(other.target_uri == d.target_uri for other in rc.destinations) != 1
        ):
            return "ambiguous ownership"
        provider, profile = resolve_provider(root)
        if provider._location_identity(root, profile) != d.profile_identity:
            return "storage location changed"
        if not provider.supports_version_delete(profile):
            return "no conditional deletion"
        if not _pinned(d.manifest_version) or not d.manifest_sha256:
            return "unverified manifest"
        seen = {MANIFEST_FILENAME}
        for f in d.files:
            if not f.verified or not _pinned(f.version) or not f.sha256 or f.size < 0:
                return "unverified object identity"
            if (
                f.path in seen
                or f.profile != root.profile
                or "\\" in f.path
                or any(p in ("", ".", "..") for p in f.path.split("/"))
                or f.uri != root.join(f.path).uri
            ):
                return "ambiguous object"
            seen.add(f.path)
        return None

    def preview(
        self, receipt, *, released_at=None, terminal_at=None, live_refs=(), holds=(), now=None
    ):
        """Offline preview for one attempt. Caller owns the consumer graph and timestamps."""
        now = time.time() if now is None else _stamp(now)
        released = max(
            (_stamp(v) for v in (released_at, terminal_at) if v is not None), default=None
        )
        live, held = _references(live_refs), _references(holds)
        rows: list[dict] = []
        for d in receipt.destinations:
            try:
                reason = self._exclusion(receipt, d, live, held, released, now)
            except (StorageError, ValueError, TypeError):
                reason = "unverifiable provider or identity"
            rows.append(
                dict(
                    destination=d.name,
                    eligible=reason is None,
                    reason=reason,
                    bytes=sum(f.size for f in d.files),
                    objects=[f.to_dict() for f in d.files],
                    manifest=redact_uri(d.manifest_uri) if d.manifest_uri else None,
                    manifest_version=d.manifest_version,
                )
            )
        return dict(
            run_id=receipt.run_id,
            attempt_id=receipt.attempt_id,
            destinations=rows,
            eligible_bytes=sum(row["bytes"] for row in rows if row["eligible"]),
        )

    def cleanup(
        self, receipt, *, confirm=False, released_at=None, terminal_at=None, live_refs=(), holds=()
    ):
        """Re-evaluate policy and remove only committed versions. Never act on a preview."""
        if confirm is not True:
            raise ValueError("Cleanup requires confirm=True. Use preview() to inspect.")
        result = self.preview(
            receipt,
            released_at=released_at,
            terminal_at=terminal_at,
            live_refs=live_refs,
            holds=holds,
        )
        for row, d in zip(result["destinations"], receipt.destinations):
            row.update(status="skipped", deleted_bytes=0)
            if row["eligible"]:
                try:
                    self._remove(receipt, d, row)
                except (StorageError, ValueError, TypeError, OSError) as exc:
                    row.update(status="incomplete", reason=type(exc).__name__)
        result["deleted_bytes"] = sum(row["deleted_bytes"] for row in result["destinations"])
        return result

    def _remove(self, rc, d, row):
        root = self._classes[d.name].attempt_root(rc.run_id, rc.attempt_id)
        provider, profile = resolve_provider(root)
        marker = root.join(MANIFEST_FILENAME, kind="file")
        try:
            version = provider.stat(marker, profile=profile).version
        except StorageNotFoundError:
            row.update(status="absent", reason="manifest absent")
            return
        if version != d.manifest_version:
            row.update(reason="manifest changed")
            return
        marker = replace(marker, version=version)
        with provider.open_read(marker, profile=profile) as stream:
            data = stream.read()
        manifest = json.loads(data)
        expected = dict(
            schema_version=1,
            run_id=rc.run_id,
            attempt_id=rc.attempt_id,
            destination=d.name,
            retention="ephemeral",
            retention_profile=self.name,
            grace_seconds=d.grace_seconds,
            compute_status="succeeded",
            complete=True,
            isolated=True,
            exclusive=True,
            files=[f.to_dict() for f in d.files],
        )
        if (
            compute_sha256_bytes(data) != d.manifest_sha256
            or not isinstance(manifest, dict)
            or any(manifest.get(k) != v for k, v in expected.items())
        ):
            row.update(reason="manifest does not match receipt")
            return
        work = []
        for f in d.files:
            ref = root.join(f.path, kind="file")
            try:
                info = provider.stat(ref, profile=profile)
            except StorageNotFoundError:
                continue
            if (
                info.version != f.version
                or info.size != f.size
                or (info.digest and info.digest != f.sha256)
            ):
                row.update(reason="object changed")
                return
            work.append((replace(ref, version=f.version), f.size))
        for ref, size in work:
            provider.delete_version(ref, profile=profile)
            row["deleted_bytes"] += size
        provider.delete_version(marker, profile=profile)
        row["status"] = "deleted"
