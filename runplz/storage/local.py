"""Local POSIX filesystem provider for ``runplz.storage``."""

__all__ = ["LocalStorageProvider"]

import fcntl
import hashlib
import io
import os
import stat
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterator, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
)
from runplz.storage.ranges import DownloadStats, check_cancelled
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    StorageProfile,
    StorageProvider,
    StorageRef,
    compute_sha256_file,
    verify_digest_value,
)


def _version_for_stat(st: os.stat_result) -> str:
    # Atomic replacements can have the same size and timestamp.
    return f"mtime:{st.st_mtime_ns}:{st.st_size}:{st.st_ino}"


def _check_version(st: os.stat_result, expected: Optional[str], label: str) -> None:
    # Keep existing mtime:size pins readable.
    actual = _version_for_stat(st)
    if expected is not None and expected not in (actual, actual.rsplit(":", 1)[0]):
        raise StorageConflictError(
            f"Version mismatch for {label}: expected {expected!r}, got {actual!r}."
        )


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


def _check_unchanged(path: Path, before: os.stat_result) -> None:
    after = path.stat()
    if (
        _version_for_stat(before) != _version_for_stat(after)
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise StorageConflictError(f"Source changed during transfer: {path}")


def _payload_chunks(
    data: Union[bytes, bytearray, Path, BinaryIO],
    source_version: Optional[str] = None,
) -> Iterator[Union[bytes, bytearray]]:
    if isinstance(data, Path):
        if data.is_dir():
            raise StorageConfigError(f"Cannot transfer directory {data} as a single file.")
        with data.open("rb") as reader:
            before = os.fstat(reader.fileno())
            _check_version(before, source_version, str(data))
            yield from _payload_chunks(reader)
            _check_unchanged(data, before)
    elif isinstance(data, (bytes, bytearray)):
        for start in range(0, len(data), 65536):
            yield data[start : start + 65536]
    elif hasattr(data, "read"):
        while True:
            block = data.read(65536)
            if not isinstance(block, (bytes, bytearray)):
                raise StorageConfigError("put() stream must yield bytes.")
            if not block:
                break
            yield block
    else:
        raise StorageConfigError("put() expects bytes, Path, or binary stream.")


def commit_staged_file(
    tmp: Path, dest: Path, *, create: bool, if_match: Optional[str] = None
) -> None:
    """Commit a sibling staging file. The caller always cleans up its temporary path."""
    if create:
        if if_match is not None:
            raise StorageConflictError("A create-only write cannot also require a version.")
        try:
            os.link(tmp, dest)
        except FileExistsError as exc:
            raise StorageConflictError(f"Destination {dest} already exists.") from exc
        return

    # Lock a stable inode across rename, including unconditional replacements.
    # Staging and hashing happen outside this short critical section.
    directory = os.open(dest.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if if_match is not None:
            try:
                current = dest.stat()
            except FileNotFoundError as exc:
                raise StorageConflictError(f"Destination {dest} does not exist.") from exc
            _check_version(current, if_match, str(dest))
        os.replace(tmp, dest)
    finally:
        os.close(directory)


def write_stream_atomic(
    chunks: Iterator[Union[bytes, bytearray]],
    dest: Path,
    *,
    overwrite: bool,
    if_match: Optional[str] = None,
    expected_digest: Optional[str] = None,
    label: str = "object",
    expected_size: Optional[int] = None,
    stats: Optional[DownloadStats] = None,
    count_bytes: bool = True,
    cancel: Optional[threading.Event] = None,
) -> tuple[os.stat_result, str]:
    """Stream ``chunks`` to a temp file, verify SHA-256, and atomically commit ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".runplz-tmp-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    hasher = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in chunks:
                if not chunk:
                    continue
                check_cancelled(cancel)
                started = time.perf_counter() if stats else 0
                hasher.update(chunk)
                if stats:
                    stats.verification_seconds += time.perf_counter() - started
                    if count_bytes:
                        stats.received(len(chunk))
                f.write(chunk)
                del chunk
            if expected_size is not None and f.tell() != expected_size:
                raise StorageIntegrityError(f"Download size mismatch for {label}.")
            f.flush()
            os.fsync(f.fileno())
            staged = os.fstat(f.fileno())
        actual_digest = f"sha256:{hasher.hexdigest()}"
        if expected_digest is not None:
            verify_digest_value(expected_digest, actual_digest, label=label)
        check_cancelled(cancel)
        commit_staged_file(tmp_path, dest, create=not overwrite, if_match=if_match)
        return staged, actual_digest
    finally:
        tmp_path.unlink(missing_ok=True)


def copy_cached_input(ref, dest, cache_dir, *, overwrite, cancel):
    """Verify the bytes being copied, leaving ordinary provider reads as the fallback."""
    cached = Path(cache_dir) / ref.digest.removeprefix("sha256:")
    dest = dest.expanduser().resolve()
    if (dest.exists() and not overwrite) or cached.is_symlink() or not cached.is_file():
        return None
    try:
        with cached.open("rb") as stream:
            info, digest = write_stream_atomic(
                iter(lambda: stream.read(1024 * 1024), b""),
                dest,
                overwrite=overwrite,
                expected_digest=ref.digest,
                cancel=cancel,
            )
    except (FileNotFoundError, StorageIntegrityError):
        return None
    return MaterializeResult(
        ref=ref,
        local_path=dest,
        bytes_written=info.st_size,
        digest=digest,
        verified_digest=digest,
        version=ref.version,
        bytes_transferred=0,
    )


class LocalStorageProvider(StorageProvider):
    """Local filesystem adapter implementing the full ``runplz.storage`` contract."""

    name = "local"
    schemes = ("file", "local")

    def resolve_local_path(
        self, ref: StorageRef, *, profile: Optional[StorageProfile] = None
    ) -> Path:
        return _resolve_local_path(ref)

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
        if ref.version is not None and path == _resolve_local_path(ref):
            _check_version(st, ref.version, ref.uri)
        digest = None
        if include_digest and not stat.S_ISDIR(st.st_mode):
            digest = compute_sha256_file(path)
            _check_unchanged(path, st)
        return self._info(path, ref, st, digest)

    def _info(
        self, path: Path, ref: StorageRef, st: os.stat_result, digest: Optional[str]
    ) -> ObjectInfo:
        is_dir = stat.S_ISDIR(st.st_mode)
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
            raw = path.open("rb")
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Local storage path not found: {ref.uri}") from exc
        except IsADirectoryError as exc:
            raise StorageConfigError(f"Cannot open directory {ref.uri} for binary read.") from exc
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied opening {ref.uri}") from exc
        try:
            _check_version(os.fstat(raw.fileno()), ref.version, ref.uri)
        except BaseException:
            raw.close()
            raise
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
        src_path = _resolve_local_path(ref)
        dest_resolved = dest.expanduser().resolve()
        existing = not overwrite and dest_resolved.exists()
        # A skip still requires verifying the source pin. For a transfer the
        # staged write does this in the same pass as the copy.
        info = (
            self.stat(ref, profile=profile) if existing else self._info_for_path(src_path, ref=ref)
        )
        if info.is_dir:
            raise StorageConfigError(f"Cannot materialize directory {ref.uri} as a single file.")
        if existing:
            if verify_digest and ref.digest is not None:
                existing_digest = compute_sha256_file(dest_resolved)
                if existing_digest == ref.digest:
                    return MaterializeResult(
                        ref=ref,
                        local_path=dest_resolved,
                        bytes_written=dest_resolved.stat().st_size,
                        digest=existing_digest,
                        verified_digest=existing_digest,
                        version=info.version,
                        skipped=True,
                    )
            raise StorageConflictError(
                f"Destination {dest_resolved} already exists and overwrite=False."
            )
        staged, digest = write_stream_atomic(
            _payload_chunks(src_path, info.version),
            dest_resolved,
            overwrite=overwrite,
            expected_digest=ref.digest,
            label=ref.uri,
        )
        return MaterializeResult(
            ref=ref,
            local_path=dest_resolved,
            bytes_written=staged.st_size,
            digest=digest,
            verified_digest=digest if ref.digest is not None else None,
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
        try:
            staged, digest = write_stream_atomic(
                _payload_chunks(data),
                dest,
                overwrite=overwrite and not if_none_match,
                label=ref.uri,
                if_match=if_match,
                expected_digest=expected_digest,
            )
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied writing {ref.uri}") from exc
        return self._info(dest, ref, staged, digest)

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
        target = _resolve_local_path(dest)
        try:
            staged, digest = write_stream_atomic(
                _payload_chunks(_resolve_local_path(src), src.version),
                target,
                overwrite=overwrite and not if_none_match,
                label=src.uri,
                if_match=if_match,
                expected_digest=src.digest,
            )
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Local storage path not found: {src.uri}") from exc
        except PermissionError as exc:
            raise StoragePermissionError(f"Permission denied copying {src.uri}") from exc
        return self._info(target, dest, staged, digest)
