"""Local POSIX filesystem provider for ``runplz.storage``."""

__all__ = ["LocalStorageProvider"]

import io
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageNotFoundError,
    StoragePermissionError,
)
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


def _version_for_stat(st: os.stat_result) -> str:
    return f"mtime:{st.st_mtime_ns}:{st.st_size}"


def _mtime_iso(st: os.stat_result) -> str:
    return datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()


def _resolve_local_path(ref: StorageRef) -> Path:
    return Path(ref.location).expanduser().resolve()


class _BoundedFileReader(io.RawIOBase):
    """Streaming file reader bounded to at most ``remaining`` bytes."""

    def __init__(self, raw: BinaryIO, remaining: Optional[int]):
        self._raw = raw
        self._remaining = remaining

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining is None:
            return self._raw.read(size)
        if self._remaining <= 0:
            return b""
        to_read = self._remaining if size is None or size < 0 else min(size, self._remaining)
        chunk = self._raw.read(to_read)
        self._remaining -= len(chunk)
        return chunk

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


def _atomic_write_bytes(dest: Path, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".runplz-tmp-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class LocalStorageProvider(StorageProvider):
    """Local filesystem adapter implementing the full ``runplz.storage`` contract."""

    name = "local"
    schemes = ("file", "local")

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        return ProviderCapabilities(
            read=True,
            write=True,
            stat=True,
            list=True,
            range_read=True,
            mount=True,
            remote_copy=True,
            conditional_write=True,
            resume=True,
            versioning=True,
            checksums=("sha256",),
        )

    def _info_for_path(
        self, path: Path, *, ref: StorageRef, include_digest: bool = False
    ) -> ObjectInfo:
        try:
            st = path.stat()
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Local storage path not found: {ref.uri}") from exc
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied accessing {ref.uri}") from exc
        is_dir = path.is_dir()
        digest = compute_sha256_file(path) if (include_digest and not is_dir) else None
        return ObjectInfo(
            ref=StorageRef(
                scheme=ref.scheme,
                location=str(path),
                provider=self.name,
                profile=ref.profile,
                kind="prefix" if is_dir else "file",
                version=None if is_dir else _version_for_stat(st),
                digest=digest,
            ),
            size=None if is_dir else st.st_size,
            is_dir=is_dir,
            version=None if is_dir else _version_for_stat(st),
            digest=digest,
            modified_at=_mtime_iso(st),
        )

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        path = _resolve_local_path(ref)
        info = self._info_for_path(path, ref=ref, include_digest=True)
        if ref.version is not None and info.version != ref.version:
            raise StorageConflictError(
                f"Version mismatch for {ref.uri}: expected {ref.version!r}, got {info.version!r}."
            )
        if ref.digest is not None and info.digest is not None:
            verify_digest_value(ref.digest, info.digest, label=ref.uri)
        return info

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        root = _resolve_local_path(ref)
        if not root.exists():
            raise StorageNotFoundError(f"Local storage path not found: {ref.uri}")
        if root.is_file():
            entries = [self._info_for_path(root, ref=ref, include_digest=False)]
        else:
            collected: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames.sort()
                filenames.sort()
                for fname in filenames:
                    p = Path(dirpath) / fname
                    # Never follow symlinks escaping the root directory.
                    if p.is_symlink():
                        try:
                            p.resolve().relative_to(root)
                        except (OSError, ValueError):
                            continue
                    collected.append(p)
            collected.sort(key=lambda p: p.relative_to(root).as_posix())
            entries = [self._info_for_path(p, ref=ref, include_digest=False) for p in collected]

        start = 0
        if token is not None:
            try:
                start = int(token)
            except ValueError as exc:
                raise StorageConfigError(f"Invalid pagination token {token!r}.") from exc
            if start < 0:
                raise StorageConfigError(f"Invalid pagination token {token!r}.")

        if page_size is None:
            sliced = entries[start:]
            return ListPage(entries=tuple(sliced), next_token=None, truncated=False)

        end = start + page_size
        sliced = entries[start:end]
        truncated = end < len(entries)
        next_tok = str(end) if truncated else None
        return ListPage(entries=tuple(sliced), next_token=next_tok, truncated=truncated)

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        path = _resolve_local_path(ref)
        try:
            st = path.stat()
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Local storage path not found: {ref.uri}") from exc
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied accessing {ref.uri}") from exc
        if path.is_dir():
            raise StorageConfigError(f"Cannot open directory {ref.uri} for binary read.")
        if ref.version is not None and _version_for_stat(st) != ref.version:
            raise StorageConflictError(
                f"Version mismatch for {ref.uri}: expected {ref.version!r}, "
                f"got {_version_for_stat(st)!r}."
            )
        try:
            raw = path.open("rb")
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied opening {ref.uri}") from exc
        if offset > 0:
            raw.seek(offset)
        if length is None:
            return raw
        return io.BufferedReader(_BoundedFileReader(raw, length))  # type: ignore[return-value]

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        info = self.stat(ref, profile=profile)
        if info.is_dir:
            raise StorageConfigError(f"Cannot materialize directory {ref.uri} as a single file.")
        dest_resolved = dest.expanduser().resolve()
        if dest_resolved.exists() and not overwrite:
            if verify_digest and ref.digest is not None:
                existing_digest = compute_sha256_file(dest_resolved)
                if existing_digest == ref.digest:
                    return MaterializeResult(
                        ref=ref,
                        local_path=dest_resolved,
                        bytes_written=dest_resolved.stat().st_size,
                        digest=existing_digest,
                        version=info.version,
                        skipped=True,
                    )
            raise StorageConflictError(
                f"Destination {dest_resolved} already exists and overwrite=False."
            )
        src_path = _resolve_local_path(ref)
        payload = src_path.read_bytes()
        actual_digest = compute_sha256_bytes(payload)
        if verify_digest and ref.digest is not None:
            verify_digest_value(ref.digest, actual_digest, label=ref.uri)
        _atomic_write_bytes(dest_resolved, payload)
        return MaterializeResult(
            ref=ref,
            local_path=dest_resolved,
            bytes_written=len(payload),
            digest=actual_digest,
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
        dest = _resolve_local_path(ref)
        payload = read_payload_bytes(data)
        actual_digest = compute_sha256_bytes(payload)
        if expected_digest is not None:
            verify_digest_value(expected_digest, actual_digest, label=ref.uri)

        exists = dest.exists()
        if exists:
            if not overwrite or if_none_match:
                raise StorageConflictError(f"Destination {ref.uri} already exists.")
            if if_match is not None:
                cur_ver = _version_for_stat(dest.stat())
                if cur_ver != if_match:
                    raise StorageConflictError(
                        f"Conditional write failed for {ref.uri}: expected version {if_match!r}, "
                        f"found {cur_ver!r}."
                    )
        elif if_match is not None:
            raise StorageConflictError(
                f"Conditional write failed for {ref.uri}: expected version {if_match!r}, "
                "but destination does not exist."
            )

        try:
            _atomic_write_bytes(dest, payload)
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied writing {ref.uri}") from exc
        return self._info_for_path(dest, ref=ref, include_digest=True)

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
        src_info = self.stat(src, profile=src_profile)
        if src_info.is_dir:
            raise StorageConfigError(f"Cannot copy directory {src.uri} with copy(); use sync_to().")
        src_path = _resolve_local_path(src)
        return self.put(
            dest,
            src_path.read_bytes(),
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
            expected_digest=src.digest,
            profile=dst_profile,
        )
