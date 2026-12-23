"""In-memory fake storage provider with configurable capabilities for offline tests."""

__all__ = ["FakeStorageProvider"]

import io
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageNotFoundError,
    StorageUnsupportedError,
)
from runplz.storage.local import write_stream_atomic
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    StorageProfile,
    StorageProvider,
    StorageRef,
    compute_sha256_bytes,
    compute_sha256_file,
    read_payload_bytes,
    verify_digest_value,
)


@dataclass
class _StoredObject:
    data: bytes
    version: str
    digest: str
    modified_at: str


class FakeStorageProvider(StorageProvider):
    """In-memory provider supporting arbitrary reduced capability sets and fault injection.

    Objects are partitioned by ``(profile_name_or_default, location)`` so tests
    can exercise multi-profile isolation without touching the filesystem or
    cloud credentials.
    """

    def __init__(
        self,
        *,
        name: str = "memory",
        schemes: tuple[str, ...] = ("memory",),
        capabilities: Optional[ProviderCapabilities] = None,
    ):
        self.name = name
        self.schemes = schemes
        self._caps = capabilities or ProviderCapabilities(
            read=True,
            write=True,
            stat=True,
            list=True,
            range_read=True,
            mount=False,
            remote_copy=True,
            conditional_write=True,
            resume=False,
            versioning=True,
            checksums=("sha256",),
        )
        self._lock = threading.RLock()
        self._objects: dict[tuple[str, str], _StoredObject] = {}
        self._version_seq = 0
        self._faults: dict[str, list[Exception]] = {}

    def clear(self) -> None:
        with self._lock:
            self._objects.clear()
            self._faults.clear()
            self._version_seq = 0

    def inject_fault(self, operation: str, exc: Exception) -> None:
        """Queue an exception to raise on the next call to ``operation``."""
        with self._lock:
            self._faults.setdefault(operation, []).append(exc)

    def _maybe_fail(self, operation: str) -> None:
        with self._lock:
            queue = self._faults.get(operation)
            if queue:
                raise queue.pop(0)

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        return self._caps

    def supports_version_delete(self, profile=None):
        return self._caps.versioning

    def delete_version(self, ref, *, profile=None):
        if not self.supports_version_delete(profile) or not ref.version:
            raise StorageUnsupportedError("An immutable version is required")
        with self._lock:
            self._maybe_fail("delete")
            self.stat(ref, profile=profile)
            del self._objects[self._key(ref, profile)]

    def _namespace(self, ref: StorageRef, profile: Optional[StorageProfile]) -> str:
        if profile is not None:
            return f"profile:{profile.name}"
        if ref.profile is not None:
            return f"profile:{ref.profile}"
        return "default"

    def _key(self, ref: StorageRef, profile: Optional[StorageProfile]) -> tuple[str, str]:
        return (self._namespace(ref, profile), ref.location.rstrip("/"))

    def _make_info(self, ref: StorageRef, obj: _StoredObject) -> ObjectInfo:
        return ObjectInfo(
            ref=StorageRef(
                scheme=ref.scheme,
                location=ref.location.rstrip("/"),
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=obj.version,
                digest=obj.digest,
            ),
            size=len(obj.data),
            is_dir=False,
            version=obj.version,
            digest=obj.digest,
            etag=obj.digest.split(":", 1)[1][:16],
            modified_at=obj.modified_at,
        )

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        self._maybe_fail("stat")
        with self._lock:
            obj = self._objects.get(self._key(ref, profile))
        if obj is None:
            raise StorageNotFoundError(f"Object not found: {ref.uri}")
        if ref.version is not None and obj.version != ref.version:
            raise StorageConflictError(
                f"Version mismatch for {ref.uri}: expected {ref.version!r}, got {obj.version!r}."
            )
        if ref.digest is not None:
            verify_digest_value(ref.digest, obj.digest, label=ref.uri)
        return self._make_info(ref, obj)

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        self._maybe_fail("list")
        ns = self._namespace(ref, profile)
        prefix = ref.location.rstrip("/")
        prefix_slash = prefix + "/"
        with self._lock:
            matches = [
                (loc, obj)
                for (obj_ns, loc), obj in self._objects.items()
                if obj_ns == ns and (loc == prefix or loc.startswith(prefix_slash))
            ]
        matches.sort(key=lambda pair: pair[0])
        entries = [
            self._make_info(
                StorageRef(
                    scheme=ref.scheme,
                    location=loc,
                    provider=self.name,
                    profile=ref.profile,
                    kind="file",
                ),
                obj,
            )
            for loc, obj in matches
        ]

        start = 0
        if token is not None:
            try:
                start = int(token)
            except ValueError as exc:
                raise StorageConfigError(f"Invalid pagination token {token!r}.") from exc
            if start < 0:
                raise StorageConfigError(f"Invalid pagination token {token!r}.")

        if page_size is None:
            return ListPage(entries=tuple(entries[start:]), next_token=None, truncated=False)
        end = start + page_size
        sliced = entries[start:end]
        truncated = end < len(entries)
        return ListPage(
            entries=tuple(sliced),
            next_token=str(end) if truncated else None,
            truncated=truncated,
        )

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        self._maybe_fail("open_read")
        with self._lock:
            obj = self._objects.get(self._key(ref, profile))
        if obj is None:
            raise StorageNotFoundError(f"Object not found: {ref.uri}")
        if ref.version is not None and obj.version != ref.version:
            raise StorageConflictError(
                f"Version mismatch for {ref.uri}: expected {ref.version!r}, got {obj.version!r}."
            )
        end = None if length is None else offset + length
        return io.BytesIO(obj.data[offset:end])

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        self._maybe_fail("materialize")
        info = self.stat(ref, profile=profile)
        dest_resolved = dest.expanduser().resolve()
        if dest_resolved.exists() and not overwrite:
            if verify_digest and ref.digest is not None:
                existing = compute_sha256_file(dest_resolved)
                if existing == ref.digest:
                    return MaterializeResult(
                        ref=ref,
                        local_path=dest_resolved,
                        bytes_written=dest_resolved.stat().st_size,
                        digest=existing,
                        version=info.version,
                        skipped=True,
                    )
            raise StorageConflictError(
                f"Destination {dest_resolved} already exists and overwrite=False."
            )
        with self.open_read(ref, profile=profile) as reader:
            staged, actual = write_stream_atomic(
                iter(lambda: reader.read(65536), b""),
                dest_resolved,
                overwrite=overwrite,
                expected_digest=ref.digest if verify_digest else None,
                label=ref.uri,
            )
        return MaterializeResult(
            ref=ref,
            local_path=dest_resolved,
            bytes_written=staged.st_size,
            digest=actual,
            version=info.version,
            skipped=False,
        )

    def put(
        self,
        ref: StorageRef,
        data: Union[bytes, bytearray, Path, BinaryIO],
        *,
        overwrite: bool = True,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
        expected_digest: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ObjectInfo:
        self._maybe_fail("put")
        payload = read_payload_bytes(data)
        actual_digest = compute_sha256_bytes(payload)
        if expected_digest is not None:
            verify_digest_value(expected_digest, actual_digest, label=ref.uri)

        key = self._key(ref, profile)
        with self._lock:
            existing = self._objects.get(key)
            if existing is not None:
                if not overwrite or if_none_match:
                    raise StorageConflictError(f"Object already exists: {ref.uri}")
                if if_match is not None and existing.version != if_match:
                    raise StorageConflictError(
                        f"Conditional write failed for {ref.uri}: expected {if_match!r}, "
                        f"found {existing.version!r}."
                    )
            elif if_match is not None:
                raise StorageConflictError(
                    f"Conditional write failed for {ref.uri}: expected {if_match!r}, "
                    "but object does not exist."
                )
            self._version_seq += 1
            obj = _StoredObject(
                data=payload,
                version=f"v{self._version_seq}",
                digest=actual_digest,
                modified_at=datetime.now(timezone.utc).isoformat(),
            )
            self._objects[key] = obj
        return self._make_info(ref, obj)

    def copy(
        self,
        src: StorageRef,
        dest: StorageRef,
        *,
        overwrite: bool = False,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
        src_profile: Optional[StorageProfile] = None,
        dst_profile: Optional[StorageProfile] = None,
    ) -> ObjectInfo:
        if not self._caps.remote_copy:
            raise StorageUnsupportedError(f"{self.name!r} does not support remote_copy.")
        self._maybe_fail("copy")
        src_info = self.stat(src, profile=src_profile)
        with self._lock:
            obj = self._objects[self._key(src, src_profile)]
            payload = obj.data
        return self.put(
            dest,
            payload,
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
            expected_digest=src_info.digest,
            profile=dst_profile,
        )
