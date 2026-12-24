"""Cluster shared filesystems, worker-local paths, and SSH/SFTP/rsync storage (#212).

Distinguishes four storage scopes cleanly:

1. Submitter-local paths (``file://``, ``local://``)
2. Existing paths on the worker (``worker:///path``)
3. Named shared/cluster filesystems (``shared://<fs>/rel``, ``cluster://<fs>/rel``)
   mapped to per-worker mount roots and validated before job launch
4. SSH-accessible paths (``ssh://<host>/abs/path``, ``sftp://<host>/abs/path``)
   where the storage host may differ from the compute host

Security and operational invariants:
- Reuses :class:`~runplz.backends.ssh_common.SshOptions` and host-key verification
  from :mod:`runplz.backends.ssh_common`.
- Never copies SSH private keys or enables implicit agent forwarding
  (always passes ``-o ForwardAgent=no -o BatchMode=yes``).
- Never auto-creates missing shared filesystem mount roots.
- Never deletes unrelated files at the destination on retry or cleanup.
- Routing through the submitting machine (``relay``) requires explicit opt-in.
"""

from __future__ import annotations

__all__ = [
    "SharedFilesystemProvider",
    "WorkerPathProvider",
    "SshStorageProvider",
    "TransferRoute",
    "shared_filesystem_profile",
    "ssh_storage_profile",
    "classify_location_scope",
    "build_container_bind",
    "resolve_transfer_route",
]

import io
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable, Optional, Sequence, Union

from runplz.backends.ssh_common import SshOptions, rsync_ssh_transport
from runplz.excludes import DEFAULT_TRANSFER_EXCLUDES
from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
)
from runplz.storage.local import LocalStorageProvider, commit_staged_file
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    StorageProfile,
    StorageProvider,
    StorageRef,
    SyncResult,
    compute_sha256_file,
    redact_uri,
    verify_digest_value,
)

CommandRunner = Callable[..., subprocess.CompletedProcess[Any]]

_TRANSIENT_RSYNC_CODES = frozenset({10, 12, 23, 24, 30, 35, 255})
_TRANSIENT_STDERR_TOKENS = (
    "connection reset",
    "connection timed out",
    "broken pipe",
    "temporary failure",
    "network is unreachable",
    "kex_exchange_identification",
)
_PERMISSION_STDERR_TOKENS = (
    "permission denied",
    "publickey",
    "authentication failed",
    "host key verification failed",
    "read-only file system",
)
_NOT_FOUND_STDERR_TOKENS = (
    "no such file or directory",
    "not a directory",
    "not found",
    "does not exist",
)


def classify_location_scope(ref: StorageRef) -> str:
    """Return the location scope for a :class:`StorageRef`."""
    if ref.scheme in ("file", "local"):
        return "submitter_local"
    if ref.scheme == "worker":
        return "worker_local"
    if ref.scheme in ("shared", "cluster"):
        return "shared_filesystem"
    if ref.scheme in ("ssh", "sftp"):
        return "ssh_remote"
    return "remote_store"


def build_container_bind(
    host_path: Union[str, Path],
    container_path: str,
    *,
    access: str = "ro",
) -> str:
    """Return a validated container bind-mount spec ``<host>:<container>:<ro|rw>``."""
    if access not in ("ro", "rw"):
        raise StorageConfigError(f"Container bind access must be 'ro' or 'rw'; got {access!r}.")
    host_str = str(Path(host_path))
    if not host_str.startswith("/"):
        raise StorageConfigError(f"Host bind path must be absolute; got {host_str!r}.")
    if not container_path.startswith("/"):
        raise StorageConfigError(f"Container mount path must be absolute; got {container_path!r}.")
    return f"{host_str}:{container_path}:{access}"


def shared_filesystem_profile(
    name: str,
    *,
    roots: dict[str, str],
    default_root: Optional[str] = None,
    scheme: str = "shared",
    read_only: bool = False,
) -> StorageProfile:
    """Build a :class:`StorageProfile` mapping worker IDs to shared filesystem roots."""
    if scheme not in ("shared", "cluster"):
        raise StorageConfigError(
            f"shared_filesystem_profile scheme must be 'shared' or 'cluster'; got {scheme!r}."
        )
    if not isinstance(roots, dict) or (not roots and not default_root):
        raise StorageConfigError(
            "shared_filesystem_profile requires at least one entry in roots or default_root."
        )
    clean_roots: dict[str, str] = {}
    for worker_key, root_val in roots.items():
        if not isinstance(worker_key, str) or not worker_key.strip():
            raise StorageConfigError("Worker ID keys in roots must be non-empty strings.")
        if not isinstance(root_val, str) or not root_val.startswith("/"):
            raise StorageConfigError(
                f"Shared filesystem root for {worker_key!r} must be an absolute path; "
                f"got {root_val!r}."
            )
        clean_roots[worker_key.strip()] = root_val.rstrip("/") or "/"
    if default_root is not None and (
        not isinstance(default_root, str) or not default_root.startswith("/")
    ):
        raise StorageConfigError(f"default_root must be an absolute path; got {default_root!r}.")
    opts: list[tuple[str, str]] = [
        ("roots_json", json.dumps(clean_roots, sort_keys=True)),
        ("read_only", "true" if read_only else "false"),
    ]
    if default_root is not None:
        opts.append(("default_root", default_root.rstrip("/") or "/"))
    return StorageProfile(
        name=name,
        provider="shared",
        scheme=scheme,
        options=tuple(sorted(opts)),
    )


def ssh_storage_profile(
    name: str,
    *,
    host: str,
    user: Optional[str] = None,
    port: Optional[int] = None,
    identity_file: Optional[str] = None,
    known_hosts_file: Optional[str] = None,
    strict_host_key_checking: str = "accept-new",
    transport: str = "rsync",
    max_retries: int = 3,
    scheme: str = "ssh",
    remote_root: Optional[str] = None,
) -> StorageProfile:
    """Build a :class:`StorageProfile` for an SSH/SFTP/rsync storage endpoint."""
    if scheme not in ("ssh", "sftp"):
        raise StorageConfigError(
            f"ssh_storage_profile scheme must be 'ssh' or 'sftp'; got {scheme!r}."
        )
    if not isinstance(host, str) or not host.strip():
        raise StorageConfigError("ssh_storage_profile requires a non-empty host.")
    if "@" in host:
        raise StorageConfigError(
            "Pass user=... separately instead of embedding user@ in ssh_storage_profile host."
        )
    if port is not None and (type(port) is not int or not (1 <= port <= 65535)):
        raise StorageConfigError(f"SSH port must be an integer in 1..65535; got {port!r}.")
    if transport not in ("rsync", "sftp"):
        raise StorageConfigError(
            f"ssh_storage_profile transport must be 'rsync' or 'sftp'; got {transport!r}."
        )
    if type(max_retries) is not int or max_retries < 1:
        raise StorageConfigError(f"max_retries must be a positive integer; got {max_retries!r}.")
    if remote_root is not None and (
        not isinstance(remote_root, str) or not remote_root.startswith("/")
    ):
        raise StorageConfigError(
            f"remote_root must be an absolute POSIX path; got {remote_root!r}."
        )
    opts: list[tuple[str, str]] = [
        ("host", host.strip()),
        ("transport", transport),
        ("max_retries", str(max_retries)),
        ("strict_host_key_checking", strict_host_key_checking),
    ]
    if user:
        opts.append(("user", user.strip()))
    if port is not None:
        opts.append(("port", str(port)))
    if identity_file:
        opts.append(("identity_file", identity_file))
    if known_hosts_file:
        opts.append(("known_hosts_file", known_hosts_file))
    if remote_root:
        opts.append(("remote_root", remote_root.rstrip("/") or "/"))
    return StorageProfile(
        name=name,
        provider="ssh",
        scheme=scheme,
        options=tuple(sorted(opts)),
    )


def _split_shared_location(ref: StorageRef) -> tuple[str, str]:
    loc = ref.location.strip("/")
    fs_name, _, rel = loc.partition("/")
    if not fs_name:
        raise StorageConfigError(f"Shared filesystem ref must include a filesystem name: {ref.uri}")
    return fs_name, rel


def _ensure_within_root(root: Path, candidate: Path, *, ref_uri: str) -> Path:
    root_resolved = root.resolve()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise StorageNotFoundError(f"Cannot resolve shared path {ref_uri}: {exc}") from exc
    if not resolved.is_relative_to(root_resolved):
        raise StoragePermissionError(
            f"Shared path {ref_uri} escapes declared filesystem root {root_resolved}."
        )
    cur = root_resolved
    rel_parts = candidate.relative_to(root).parts if candidate.is_relative_to(root) else ()
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink() and not cur.resolve().is_relative_to(root_resolved):
            raise StoragePermissionError(
                f"Symlink escape detected in shared filesystem for {ref_uri}."
            )
    return resolved


class WorkerPathProvider(StorageProvider):
    """Provider for existing paths already present on the worker (``worker:///abs/path``)."""

    name = "worker"
    schemes = ("worker",)

    def __init__(self) -> None:
        self._local = LocalStorageProvider()

    def resolve_local_path(
        self, ref: StorageRef, *, profile: Optional[StorageProfile] = None
    ) -> Path:
        return Path(self._as_local_ref(ref).location).resolve()

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        del profile
        return ProviderCapabilities(
            read=True,
            write=True,
            stat=True,
            list=True,
            range_read=True,
            mount=True,
            remote_copy=False,
            conditional_write=True,
            resume=True,
            versioning=False,
            checksums=("sha256",),
        )

    def _as_local_ref(self, ref: StorageRef) -> StorageRef:
        if not ref.location.startswith("/"):
            raise StorageConfigError(f"worker:// path must be absolute; got {ref.uri}.")
        return StorageRef(
            scheme="file",
            location=ref.location,
            provider="local",
            kind=ref.kind,
            version=ref.version,
            digest=ref.digest,
        )

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        info = self._local.stat(self._as_local_ref(ref), profile=profile)
        return ObjectInfo(
            ref=ref,
            size=info.size,
            is_dir=info.is_dir,
            modified_at=info.modified_at,
            etag=info.etag,
            version=info.version,
            digest=info.digest,
        )

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        page = self._local.list(
            self._as_local_ref(ref), page_size=page_size, token=token, profile=profile
        )
        entries = tuple(
            ObjectInfo(
                ref=StorageRef(
                    scheme="worker",
                    location=e.ref.location,
                    provider="worker",
                    profile=ref.profile,
                    kind=e.ref.kind,
                ),
                size=e.size,
                is_dir=e.is_dir,
                modified_at=e.modified_at,
                etag=e.etag,
                version=e.version,
                digest=e.digest,
            )
            for e in page.entries
        )
        return ListPage(entries=entries, next_token=page.next_token)

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        return self._local.open_read(
            self._as_local_ref(ref), offset=offset, length=length, profile=profile
        )

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        res = self._local.materialize(
            self._as_local_ref(ref),
            dest,
            overwrite=overwrite,
            verify_digest=verify_digest,
            profile=profile,
        )
        return MaterializeResult(
            ref=ref,
            local_path=res.local_path,
            bytes_written=res.bytes_written,
            digest=res.digest,
            version=res.version,
            skipped=res.skipped,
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
        info = self._local.put(
            self._as_local_ref(ref),
            data,
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
            expected_digest=expected_digest,
            profile=profile,
        )
        return ObjectInfo(
            ref=ref,
            size=info.size,
            is_dir=info.is_dir,
            modified_at=info.modified_at,
            etag=info.etag,
            version=info.version,
            digest=info.digest,
        )


class SharedFilesystemProvider(StorageProvider):
    """Provider mapping named cluster/shared filesystems to per-worker mount roots."""

    name = "shared"
    schemes = ("shared", "cluster")

    def __init__(self, *, default_roots: Optional[dict[str, str]] = None) -> None:
        self._local = LocalStorageProvider()
        self._default_roots: dict[str, str] = dict(default_roots or {})

    def resolve_local_path(
        self, ref: StorageRef, *, profile: Optional[StorageProfile] = None
    ) -> Path:
        return self.resolve_worker_path(ref, profile=profile)[1]

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        is_ro = bool(profile and dict(profile.options).get("read_only") == "true")
        return ProviderCapabilities(
            read=True,
            write=not is_ro,
            stat=True,
            list=True,
            range_read=True,
            mount=True,
            remote_copy=False,
            conditional_write=not is_ro,
            resume=True,
            versioning=False,
            checksums=("sha256",),
        )

    def resolve_worker_path(
        self,
        ref: StorageRef,
        *,
        worker_id: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> tuple[Path, Path]:
        """Resolve ``(declared_root, target_path)`` visible on ``worker_id``."""
        fs_name, rel = _split_shared_location(ref)
        active_worker = worker_id or os.environ.get("RUNPLZ_WORKER_ID")
        root_str: Optional[str] = None

        if profile is not None:
            opts = dict(profile.options)
            roots_map = json.loads(opts.get("roots_json") or "{}")
            if active_worker and active_worker in roots_map:
                root_str = roots_map[active_worker]
            elif "default_root" in opts:
                root_str = opts["default_root"]
        if root_str is None and fs_name in self._default_roots:
            root_str = self._default_roots[fs_name]
        if root_str is None:
            raise StorageConfigError(
                f"No shared filesystem root configured for {ref.uri} "
                f"(worker_id={active_worker!r}, profile={ref.profile!r}). "
                "Register a shared_filesystem_profile(...) with worker root mappings."
            )

        root = Path(root_str)
        if not root.exists() or not root.is_dir():
            raise StorageNotFoundError(
                f"Declared shared filesystem root {root} for {ref.uri} does not exist "
                "(refusing to create an empty mount directory)."
            )
        candidate = root / rel if rel else root
        resolved = _ensure_within_root(root, candidate, ref_uri=ref.uri)
        return root.resolve(), resolved

    def validate_mount(
        self,
        ref: StorageRef,
        *,
        worker_id: Optional[str] = None,
        access: str = "ro",
        profile: Optional[StorageProfile] = None,
        create_if_missing: bool = False,
    ) -> Path:
        """Validate a shared filesystem mount on the worker before launching user code."""
        if access not in ("ro", "rw"):
            raise StorageConfigError(f"Shared mount access must be 'ro' or 'rw'; got {access!r}.")
        root, target = self.resolve_worker_path(ref, worker_id=worker_id, profile=profile)
        is_ro_profile = bool(profile and dict(profile.options).get("read_only") == "true")
        if access == "rw" and is_ro_profile:
            assert profile is not None
            raise StoragePermissionError(
                f"Shared filesystem profile {profile.name!r} is read-only; "
                f"cannot mount {ref.uri} rw."
            )
        if not target.exists():
            if access == "ro" or not create_if_missing:
                raise StorageNotFoundError(
                    f"Shared filesystem path {target} (for {ref.uri}) does not exist."
                )
            probe = target.parent
            while not probe.exists() and probe != root and probe != probe.parent:
                probe = probe.parent
            if not os.access(probe, os.W_OK):
                raise StoragePermissionError(
                    f"Shared filesystem root {probe} is not writable for {ref.uri}."
                )
            return target
        if not os.access(target, os.R_OK):
            raise StoragePermissionError(f"Shared filesystem path {target} is not readable.")
        if access == "rw" and not os.access(target, os.W_OK):
            raise StoragePermissionError(
                f"Shared filesystem path {target} is read-only; cannot mount {ref.uri} rw."
            )
        return target

    def _to_local_ref(
        self,
        ref: StorageRef,
        *,
        profile: Optional[StorageProfile],
        for_write: bool = False,
    ) -> tuple[Path, StorageRef]:
        if for_write and profile and dict(profile.options).get("read_only") == "true":
            raise StoragePermissionError(
                f"Shared filesystem profile {profile.name!r} is read-only; "
                f"write refused for {ref.uri}."
            )
        root, resolved = self.resolve_worker_path(ref, profile=profile)
        local_ref = StorageRef(
            scheme="file",
            location=str(resolved),
            provider="local",
            kind=ref.kind,
            version=ref.version,
            digest=ref.digest,
        )
        return root, local_ref

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        _, local_ref = self._to_local_ref(ref, profile=profile)
        info = self._local.stat(local_ref)
        return ObjectInfo(
            ref=ref,
            size=info.size,
            is_dir=info.is_dir,
            modified_at=info.modified_at,
            etag=info.etag,
            version=info.version,
            digest=info.digest,
        )

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        root, local_ref = self._to_local_ref(ref, profile=profile)
        fs_name, _ = _split_shared_location(ref)
        page = self._local.list(local_ref, page_size=page_size, token=token)
        remapped: list[ObjectInfo] = []
        for entry in page.entries:
            p = Path(entry.ref.location).resolve()
            if not p.is_relative_to(root):
                raise StoragePermissionError(f"Symlink escape detected while listing {ref.uri}.")
            rel = p.relative_to(root).as_posix()
            remapped.append(
                ObjectInfo(
                    ref=StorageRef(
                        scheme=ref.scheme,
                        location=f"{fs_name}/{rel}" if rel != "." else fs_name,
                        provider=self.name,
                        profile=ref.profile,
                        kind=entry.ref.kind,
                    ),
                    size=entry.size,
                    is_dir=entry.is_dir,
                    modified_at=entry.modified_at,
                    etag=entry.etag,
                    version=entry.version,
                    digest=entry.digest,
                )
            )
        return ListPage(entries=tuple(remapped), next_token=page.next_token)

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        _, local_ref = self._to_local_ref(ref, profile=profile)
        return self._local.open_read(local_ref, offset=offset, length=length)

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        _, local_ref = self._to_local_ref(ref, profile=profile)
        res = self._local.materialize(
            local_ref, dest, overwrite=overwrite, verify_digest=verify_digest
        )
        return MaterializeResult(
            ref=ref,
            local_path=res.local_path,
            bytes_written=res.bytes_written,
            digest=res.digest,
            version=res.version,
            skipped=res.skipped,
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
        _, local_ref = self._to_local_ref(ref, profile=profile, for_write=True)
        info = self._local.put(
            local_ref,
            data,
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
            expected_digest=expected_digest,
        )
        return ObjectInfo(
            ref=ref,
            size=info.size,
            is_dir=info.is_dir,
            modified_at=info.modified_at,
            etag=info.etag,
            version=info.version,
            digest=info.digest,
        )


def _split_ssh_location(
    ref: StorageRef, profile: Optional[StorageProfile]
) -> tuple[str, str, SshOptions, str, str, int]:
    """Extract ``(target, remote_path, ssh_opts, strict_host_key, transport, max_retries)``."""
    opts = dict(profile.options) if profile is not None else {}
    loc = ref.location.strip("/")
    uri_host, _, rel_path = loc.partition("/")
    host = opts.get("host") or uri_host
    if not host:
        raise StorageConfigError(f"SSH storage ref requires a host: {ref.uri}")
    if opts.get("host") and uri_host and uri_host != opts["host"]:
        raise StorageConfigError(
            (
                f"SSH ref host {uri_host!r} does not match profile {profile.name!r} "
                f"host {opts['host']!r}."
            )
            if profile is not None
            else f"Conflicting SSH host {uri_host!r}."
        )
    remote_root = opts.get("remote_root")
    if remote_root:
        remote_path = str(PurePosixPath(remote_root) / rel_path) if rel_path else remote_root
    else:
        remote_path = "/" + rel_path if rel_path else "/"
    user = opts.get("user")
    target = f"{user}@{host}" if user else host
    ssh_opts = SshOptions(
        identity_file=opts.get("identity_file"),
        port=int(opts["port"]) if "port" in opts else None,
        known_hosts_file=opts.get("known_hosts_file"),
    )
    strict_host_key = opts.get("strict_host_key_checking", "accept-new")
    transport = opts.get("transport") or ("sftp" if ref.scheme == "sftp" else "rsync")
    max_retries = int(opts.get("max_retries", "3"))
    return target, remote_path, ssh_opts, strict_host_key, transport, max_retries


def _ssh_base_argv(
    ssh_opts: SshOptions, *, strict_host_key: str = "accept-new", batch_mode: bool = True
) -> list[str]:
    """Build hardened ``ssh`` argv: never forwards agent, honors SshOptions."""
    cmd = ["ssh", "-o", "ForwardAgent=no"]
    if batch_mode:
        cmd += ["-o", "BatchMode=yes"]
    if strict_host_key:
        cmd += ["-o", f"StrictHostKeyChecking={strict_host_key}"]
    if ssh_opts.known_hosts_file:
        cmd += ["-o", f"UserKnownHostsFile={ssh_opts.known_hosts_file}"]
    if ssh_opts.identity_file:
        cmd += ["-i", ssh_opts.identity_file]
    if ssh_opts.port is not None:
        cmd += ["-p", str(ssh_opts.port)]
    return cmd


def _sftp_base_argv(ssh_opts: SshOptions, *, strict_host_key: str = "accept-new") -> list[str]:
    """Build hardened ``sftp`` argv with ForwardAgent=no and BatchMode=yes."""
    cmd = ["sftp", "-o", "ForwardAgent=no", "-o", "BatchMode=yes"]
    if strict_host_key:
        cmd += ["-o", f"StrictHostKeyChecking={strict_host_key}"]
    if ssh_opts.known_hosts_file:
        cmd += ["-o", f"UserKnownHostsFile={ssh_opts.known_hosts_file}"]
    if ssh_opts.identity_file:
        cmd += ["-i", ssh_opts.identity_file]
    if ssh_opts.port is not None:
        cmd += ["-P", str(ssh_opts.port)]
    return cmd


def _rsync_transport_str(ssh_opts: SshOptions, *, strict_host_key: str = "accept-new") -> str:
    base = rsync_ssh_transport(ssh_opts)
    extra = f" -o StrictHostKeyChecking={shlex.quote(strict_host_key)}" if strict_host_key else ""
    return f"{base} -o ForwardAgent=no -o BatchMode=yes{extra}"


def _classify_ssh_error(rc: int, stderr: str, *, context: str) -> Exception:
    if rc == 73 and "runplz conflict:" in stderr:
        return StorageConflictError(f"{context}: {stderr.strip()}")
    if rc == 74 and "runplz integrity:" in stderr:
        return StorageIntegrityError(f"{context}: {stderr.strip()}")
    low = (stderr or "").lower()
    if any(tok in low for tok in _PERMISSION_STDERR_TOKENS):
        return StoragePermissionError(f"{context} permission denied (rc={rc}): {stderr.strip()}")
    if any(tok in low for tok in _NOT_FOUND_STDERR_TOKENS):
        return StorageNotFoundError(f"{context} not found (rc={rc}): {stderr.strip()}")
    if rc in _TRANSIENT_RSYNC_CODES or any(tok in low for tok in _TRANSIENT_STDERR_TOKENS):
        return StorageTransientError(f"{context} transient failure (rc={rc}): {stderr.strip()}")
    return StorageTransientError(f"{context} failed (rc={rc}): {stderr.strip()}")


# These snippets run on a POSIX host with Python 3 but no runplz install.
# Paths, versions and digests are always separate, shell-quoted arguments.
_SSH_METADATA = """
import json, os, stat, sys

def version(st):
    return f"{st.st_dev}:{st.st_ino}:{st.st_ctime_ns}:{st.st_mtime_ns}:{st.st_size}"

def metadata(st):
    return dict(size=st.st_size, mtime=st.st_mtime, is_dir=stat.S_ISDIR(st.st_mode),
                version=version(st))

def conflict(message):
    print("runplz conflict: " + message, file=sys.stderr)
    sys.exit(73)
"""

_SSH_COMMIT = (
    _SSH_METADATA
    + """
import fcntl, hashlib

stage, path, mode, expected, digest = sys.argv[1:]
with open(stage, "rb") as source:
    h = hashlib.sha256()
    for block in iter(lambda: source.read(65536), b""):
        h.update(block)
    if "sha256:" + h.hexdigest() != digest:
        print("runplz integrity: staged content changed", file=sys.stderr)
        sys.exit(74)

    # The directory inode survives replacements. Hold the lock for all
    # writers, but only during the comparison and atomic namespace change.
    directory = os.open(os.path.dirname(path), os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if mode == "create":
            try:
                os.link(stage, path)
            except FileExistsError:
                conflict("destination already exists")
            os.unlink(stage)
        else:
            if mode == "update":
                try:
                    current = os.stat(path)
                except FileNotFoundError:
                    conflict("destination does not exist")
                if version(current) != expected:
                    conflict("version mismatch")
            os.replace(stage, path)
        result = metadata(os.fstat(source.fileno()))
    finally:
        os.close(directory)
print(json.dumps(result))
"""
)

_SSH_LIST = (
    _SSH_METADATA
    + """
root = os.path.realpath(sys.argv[1])
out = []
def raise_walk_error(error):
    raise error
for dp, _, names in os.walk(root, onerror=raise_walk_error):
    for name in names:
        path = os.path.join(dp, name)
        if os.path.commonpath([root, os.path.realpath(path)]) != root:
            continue
        out.append(dict(rel=os.path.relpath(path, root), **metadata(os.stat(path))))
print(json.dumps(sorted(out, key=lambda x: x['rel'])))
"""
)

_SSH_READ = (
    _SSH_METADATA
    + """
path, offset, length, expected = sys.argv[1:]
with open(path, "rb") as source:
    if expected and version(os.fstat(source.fileno())) != expected:
        conflict("version mismatch")
    source.seek(int(offset))
    sys.stdout.buffer.write(source.read(int(length)))
"""
)


def _ssh_info(ref: StorageRef, payload: dict, digest: Optional[str] = None) -> ObjectInfo:
    version = payload["version"]
    return ObjectInfo(
        ref=replace(ref, version=version, digest=digest),
        size=int(payload["size"]),
        is_dir=bool(payload["is_dir"]),
        modified_at=str(payload["mtime"]),
        version=version,
        digest=digest,
    )


class SshStorageProvider(StorageProvider):
    """Storage provider for SSH/SFTP/rsync endpoints independent of the compute host."""

    name = "ssh"
    schemes = ("ssh", "sftp")

    def __init__(
        self,
        *,
        runner: Optional[CommandRunner] = None,
        retry_sleep_s: float = 0.05,
    ) -> None:
        self._runner: CommandRunner = runner or subprocess.run
        self._retry_sleep_s = retry_sleep_s

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        del profile
        return ProviderCapabilities(
            read=True,
            write=True,
            stat=True,
            list=True,
            range_read=True,
            mount=False,
            remote_copy=False,
            conditional_write=True,
            resume=True,
            versioning=False,
            checksums=("sha256",),
        )

    def _run_with_retries(
        self,
        cmd: Sequence[str],
        *,
        max_retries: int,
        context: str,
        input_data: Optional[Union[str, bytes]] = None,
        text: bool = True,
        remote_arg: Optional[int] = None,
    ) -> subprocess.CompletedProcess[Any]:
        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            kwargs: dict[str, Any] = {"capture_output": True, "text": text}
            if input_data is not None:
                kwargs["input"] = input_data
            res = self._runner(cmd, **kwargs)
            if res.returncode == 0:
                return res
            stderr_str = (
                res.stderr
                if isinstance(res.stderr, str)
                else (res.stderr or b"").decode("utf-8", errors="replace")
            )
            # Apple openrsync rejects protected arguments before connecting.
            # Quote only the remote path for the legacy remote shell parser.
            if (
                remote_arg is not None
                and "-s" in cmd
                and stderr_str.startswith("rsync: invalid option -- s\n")
            ):
                legacy = list(cmd)
                legacy.remove("-s")
                host, path = legacy[remote_arg].split(":", 1)
                legacy[remote_arg] = f"{host}:{shlex.quote(path)}"
                return self._run_with_retries(legacy, max_retries=max_retries, context=context)
            err = _classify_ssh_error(res.returncode, stderr_str, context=context)
            if not isinstance(err, StorageTransientError) or attempt == max_retries:
                raise err
            last_err = err
            if self._retry_sleep_s > 0:
                time.sleep(self._retry_sleep_s * attempt)
        assert last_err is not None  # pragma: no cover
        raise last_err  # pragma: no cover

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        target, remote_path, ssh_opts, shk, _transport, max_retries = _split_ssh_location(
            ref, profile
        )
        probe = _SSH_METADATA + "print(json.dumps(metadata(os.stat(sys.argv[1]))))"
        remote_cmd = shlex.join(["python3", "-c", probe, remote_path])
        cmd = [*_ssh_base_argv(ssh_opts, strict_host_key=shk), target, remote_cmd]
        res = self._run_with_retries(cmd, max_retries=max_retries, context=f"ssh stat {ref.uri}")
        info = _ssh_info(ref, json.loads(res.stdout))
        if ref.version is not None and ref.version != info.version:
            raise StorageConflictError(f"Version mismatch for {ref.uri}.")
        return info

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        target, remote_path, ssh_opts, shk, _transport, max_retries = _split_ssh_location(
            ref, profile
        )
        remote_cmd = shlex.join(["python3", "-c", _SSH_LIST, remote_path])
        cmd = [*_ssh_base_argv(ssh_opts, strict_host_key=shk), target, remote_cmd]
        res = self._run_with_retries(cmd, max_retries=max_retries, context=f"ssh list {ref.uri}")
        rows = json.loads(res.stdout)
        start = int(token) if token is not None else 0
        end = start + page_size if page_size is not None else len(rows)
        entries = tuple(_ssh_info(ref.join(row["rel"]), row) for row in rows[start:end])
        next_tok = str(end) if end < len(rows) else None
        return ListPage(entries=entries, next_token=next_tok)

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        if offset < 0:
            raise StorageConfigError(f"offset must be >= 0; got {offset!r}.")
        if length is not None and length < 0:
            raise StorageConfigError(f"length must be >= 0; got {length!r}.")
        target, remote_path, ssh_opts, shk, _transport, max_retries = _split_ssh_location(
            ref, profile
        )
        remote_cmd = shlex.join(
            [
                "python3",
                "-c",
                _SSH_READ,
                remote_path,
                str(offset),
                str(length if length is not None else -1),
                ref.version or "",
            ]
        )
        cmd = [*_ssh_base_argv(ssh_opts, strict_host_key=shk), target, remote_cmd]
        res = self._run_with_retries(
            cmd, max_retries=max_retries, context=f"ssh read {ref.uri}", text=False
        )
        raw = res.stdout if isinstance(res.stdout, bytes) else str(res.stdout).encode("utf-8")
        return io.BytesIO(raw)

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        dest_path = Path(dest)
        if dest_path.exists() and not overwrite:
            raise StorageConflictError(
                f"Destination {dest_path} already exists (pass overwrite=True to replace)."
            )
        target, remote_path, ssh_opts, shk, transport, max_retries = _split_ssh_location(
            ref, profile
        )
        if ref.version is not None:
            self.stat(ref, profile=profile)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(
            dir=str(dest_path.parent), prefix=".runplz-ssh-", delete=False
        )
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            if transport == "sftp":
                batch = f"get {shlex.quote(remote_path)} {shlex.quote(str(tmp_path))}\n"
                cmd = [*_sftp_base_argv(ssh_opts, strict_host_key=shk), "-b", "-", target]
                self._run_with_retries(
                    cmd,
                    max_retries=max_retries,
                    context=f"sftp get {ref.uri}",
                    input_data=batch,
                )
            else:
                # Pass --protect-args (-s) so paths with spaces are never re-split remotely.
                cmd = [
                    "rsync",
                    "-az",
                    "-s",
                    "-e",
                    _rsync_transport_str(ssh_opts, strict_host_key=shk),
                    f"{target}:{remote_path}",
                    str(tmp_path),
                ]
                self._run_with_retries(
                    cmd, max_retries=max_retries, context=f"rsync download {ref.uri}", remote_arg=-2
                )
            if ref.version is not None:
                self.stat(ref, profile=profile)
            digest = compute_sha256_file(tmp_path)
            if verify_digest and ref.digest is not None:
                verify_digest_value(ref.digest, digest, label=ref.uri)
            size = tmp_path.stat().st_size
            commit_staged_file(tmp_path, dest_path, create=not overwrite)
            return MaterializeResult(
                ref=ref,
                local_path=dest_path,
                bytes_written=size,
                version=ref.version,
                digest=digest,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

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
        create = not overwrite or if_none_match
        if if_match is not None and create:
            raise StorageConflictError("A create-only write cannot also require a version.")
        mode = "create" if create else "update" if if_match is not None else "replace"
        target, remote_path, ssh_opts, shk, transport, max_retries = _split_ssh_location(
            ref, profile
        )
        ssh = [*_ssh_base_argv(ssh_opts, strict_host_key=shk), target]
        parent = PurePosixPath(remote_path).parent
        stage = str(parent / f".runplz-upload-{uuid.uuid4().hex}")
        with ExitStack() as stack:
            if isinstance(data, Path):
                src_path = data.resolve()
            else:
                tmp = stack.enter_context(tempfile.NamedTemporaryFile(prefix=".runplz-ssh-put-"))
                if isinstance(data, (bytes, bytearray)):
                    tmp.write(data)
                else:
                    shutil.copyfileobj(data, tmp, length=65536)
                tmp.flush()
                src_path = Path(tmp.name)
            digest = compute_sha256_file(src_path)
            if expected_digest is not None:
                verify_digest_value(expected_digest, digest, label=ref.uri)

            self._run_with_retries(
                [*ssh, shlex.join(["mkdir", "-p", str(parent)])],
                max_retries=max_retries,
                context=f"ssh mkdir {ref.uri}",
            )
            try:
                if transport == "sftp":
                    cmd = [*_sftp_base_argv(ssh_opts, strict_host_key=shk), "-b", "-", target]
                    batch = shlex.join(["put", str(src_path), stage]) + "\n"
                    self._run_with_retries(
                        cmd,
                        max_retries=max_retries,
                        context=f"sftp put {ref.uri}",
                        input_data=batch,
                    )
                else:
                    cmd = [
                        "rsync",
                        "-az",
                        "-s",
                        "-e",
                        _rsync_transport_str(ssh_opts, strict_host_key=shk),
                        str(src_path),
                        f"{target}:{stage}",
                    ]
                    self._run_with_retries(
                        cmd,
                        max_retries=max_retries,
                        context=f"rsync upload {ref.uri}",
                        remote_arg=-1,
                    )
                command = shlex.join(
                    [
                        "python3",
                        "-c",
                        _SSH_COMMIT,
                        stage,
                        remote_path,
                        mode,
                        if_match or "",
                        digest,
                    ]
                )
                # A lost reply can mean the rename already happened. Do not
                # replay a mutation or infer success from the current target.
                result = self._run_with_retries(
                    [*ssh, command], max_retries=1, context=f"ssh commit {ref.uri}"
                )
                return _ssh_info(ref, json.loads(result.stdout), digest)
            except BaseException:
                # Cleanup can fail independently if the endpoint is unreachable.
                # Preserve the original error and never remove the final path.
                with suppress(StorageError, OSError):
                    self._run_with_retries(
                        [*ssh, shlex.join(["rm", "-f", stage])],
                        max_retries=max_retries,
                        context=f"ssh cleanup {ref.uri}",
                    )
                raise

    def sync_to_local(
        self,
        ref: StorageRef,
        dest_dir: Path,
        *,
        overwrite: bool = True,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> SyncResult:
        del verify_digest
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        dest_ref = StorageRef(scheme="file", location=str(dest), provider="local", kind="prefix")
        target, remote_path, ssh_opts, shk, transport, max_retries = _split_ssh_location(
            ref, profile
        )
        if transport == "sftp":
            copied: list[ObjectInfo] = []
            total_bytes = 0
            prefix_loc = ref.location.rstrip("/") + "/"
            tok: Optional[str] = None
            while True:
                page = self.list(ref, token=tok, profile=profile)
                for entry in page.entries:
                    if entry.is_dir:
                        continue
                    rel = entry.ref.location
                    if rel.startswith(prefix_loc):
                        rel = rel[len(prefix_loc) :]
                    local_target = dest / rel
                    res = self.materialize(
                        entry.ref, local_target, overwrite=overwrite, profile=profile
                    )
                    copied.append(
                        ObjectInfo(ref=entry.ref, size=res.bytes_written, digest=res.digest)
                    )
                    total_bytes += res.bytes_written
                if page.next_token is None:
                    break
                tok = page.next_token
            return SyncResult(
                source=ref,
                destination=dest_ref,
                copied=tuple(copied),
                bytes_transferred=total_bytes,
            )

        # Notice: NEVER pass --delete so unrelated local files at destination are preserved.
        cmd = [
            "rsync",
            "-az",
            "-s",
            "--partial",
            *([] if overwrite else ["--ignore-existing"]),
            *(f"--exclude={pat}" for pat in DEFAULT_TRANSFER_EXCLUDES),
            "-e",
            _rsync_transport_str(ssh_opts, strict_host_key=shk),
            f"{target}:{remote_path.rstrip('/')}/",
            f"{str(dest).rstrip('/')}/",
        ]
        self._run_with_retries(
            cmd, max_retries=max_retries, context=f"rsync sync_to_local {ref.uri}", remote_arg=-2
        )
        copied_files = tuple(
            ObjectInfo(
                ref=StorageRef(scheme="file", location=str(p), provider="local"),
                size=p.stat().st_size,
            )
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        )
        total_bytes = sum(item.size or 0 for item in copied_files)
        return SyncResult(
            source=ref,
            destination=dest_ref,
            copied=copied_files,
            bytes_transferred=total_bytes,
        )

    def sync_from_local(
        self,
        src_dir: Path,
        ref: StorageRef,
        *,
        overwrite: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> SyncResult:
        src = Path(src_dir)
        if not src.is_dir():
            raise StorageNotFoundError(f"Source directory {src} does not exist.")
        src_ref = StorageRef(scheme="file", location=str(src), provider="local", kind="prefix")
        target, remote_path, ssh_opts, shk, transport, max_retries = _split_ssh_location(
            ref, profile
        )
        mkdir_cmd = [
            *_ssh_base_argv(ssh_opts, strict_host_key=shk),
            target,
            f"mkdir -p {shlex.quote(remote_path)}",
        ]
        self._run_with_retries(mkdir_cmd, max_retries=max_retries, context=f"ssh mkdir {ref.uri}")
        if transport == "sftp":
            copied: list[ObjectInfo] = []
            total_bytes = 0
            for path in sorted(src.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(src).as_posix()
                info = self.put(ref.join(rel), path, overwrite=overwrite, profile=profile)
                copied.append(info)
                total_bytes += info.size or 0
            return SyncResult(
                source=src_ref,
                destination=ref,
                copied=tuple(copied),
                bytes_transferred=total_bytes,
            )

        # Notice: NEVER pass --delete so unrelated remote files at destination are preserved.
        cmd = [
            "rsync",
            "-az",
            "-s",
            "--partial",
            *([] if overwrite else ["--ignore-existing"]),
            *(f"--exclude={pat}" for pat in DEFAULT_TRANSFER_EXCLUDES),
            "-e",
            _rsync_transport_str(ssh_opts, strict_host_key=shk),
            f"{str(src).rstrip('/')}/",
            f"{target}:{remote_path.rstrip('/')}/",
        ]
        self._run_with_retries(
            cmd, max_retries=max_retries, context=f"rsync sync_from_local {ref.uri}", remote_arg=-1
        )
        copied_files = tuple(
            ObjectInfo(
                ref=ref.join(p.relative_to(src).as_posix()),
                size=p.stat().st_size,
            )
            for p in sorted(src.rglob("*"))
            if p.is_file()
        )
        total_bytes = sum(item.size or 0 for item in copied_files)
        return SyncResult(
            source=src_ref,
            destination=ref,
            copied=copied_files,
            bytes_transferred=total_bytes,
        )


@dataclass(frozen=True)
class TransferRoute:
    """Resolved, redacted transfer route for a storage reference on a compute target."""

    strategy: str  # "mount" | "direct" | "relay"
    scope: str
    source_uri: str
    resolved_host: Optional[str] = None
    resolved_path: Optional[str] = None
    requires_upload: bool = False
    via_submitter: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "scope": self.scope,
            "source_uri": redact_uri(self.source_uri),
            "resolved_host": self.resolved_host,
            "resolved_path": self.resolved_path,
            "requires_upload": self.requires_upload,
            "via_submitter": self.via_submitter,
            "detail": self.detail,
        }


def resolve_transfer_route(
    ref: StorageRef,
    *,
    compute_backend: str,
    compute_host: Optional[str] = None,
    worker_id: Optional[str] = None,
    profile: Optional[StorageProfile] = None,
    worker_can_reach_storage: bool = True,
    allow_submitter_relay: bool = False,
) -> TransferRoute:
    """Classify how bytes move between ``ref`` and ``compute_backend`` without leaking secrets.

    Distinguishes existing mounts (zero upload), direct worker-to-store transfers,
    and submitter-relayed transfers (which require explicit ``allow_submitter_relay=True``).
    """
    scope = classify_location_scope(ref)
    safe_uri = redact_uri(ref.uri)

    if scope == "worker_local":
        return TransferRoute(
            strategy="mount",
            scope=scope,
            source_uri=safe_uri,
            resolved_host=compute_host,
            resolved_path=ref.location,
            requires_upload=False,
            via_submitter=False,
            detail="Existing worker-local path; no upload required.",
        )

    if scope == "shared_filesystem":
        fs_name, rel = _split_shared_location(ref)
        active_worker = worker_id or compute_host or os.environ.get("RUNPLZ_WORKER_ID")
        mapped_root: Optional[str] = None
        if profile is not None:
            opts = dict(profile.options)
            roots_map = json.loads(opts.get("roots_json") or "{}")
            if active_worker and active_worker in roots_map:
                mapped_root = roots_map[active_worker]
            elif "default_root" in opts:
                mapped_root = opts["default_root"]
        resolved_path = (
            str(PurePosixPath(mapped_root) / rel) if (mapped_root and rel) else mapped_root
        )
        if mapped_root is not None:
            return TransferRoute(
                strategy="mount",
                scope=scope,
                source_uri=safe_uri,
                resolved_host=compute_host,
                resolved_path=resolved_path,
                requires_upload=False,
                via_submitter=False,
                detail=f"Shared filesystem {fs_name!r} mounted at {mapped_root}; zero upload.",
            )
        raise StorageConfigError(
            f"Shared filesystem {fs_name!r} has no mapped root for worker {active_worker!r}."
        )

    if scope == "ssh_remote":
        target, remote_path, _ssh_opts, _shk, transport, _retries = _split_ssh_location(
            ref, profile
        )
        bare_host = target.split("@", 1)[-1]
        compute_bare = compute_host.split("@", 1)[-1] if compute_host else None
        if compute_bare and bare_host == compute_bare:
            return TransferRoute(
                strategy="mount",
                scope=scope,
                source_uri=safe_uri,
                resolved_host=bare_host,
                resolved_path=remote_path,
                requires_upload=False,
                via_submitter=False,
                detail=(
                    f"Storage host matches compute host {bare_host!r}; "
                    "accessible locally without transfer."
                ),
            )
        if compute_backend in ("ssh", "local") and worker_can_reach_storage:
            return TransferRoute(
                strategy="direct",
                scope=scope,
                source_uri=safe_uri,
                resolved_host=bare_host,
                resolved_path=remote_path,
                requires_upload=True,
                via_submitter=False,
                detail=f"Direct {transport} transfer with storage host {bare_host!r}.",
            )
        if not allow_submitter_relay:
            raise StoragePermissionError(
                f"Accessing {safe_uri} from compute backend {compute_backend!r} requires "
                "relaying bytes through the submitting host; "
                "pass allow_submitter_relay=True to opt in."
            )
        return TransferRoute(
            strategy="relay",
            scope=scope,
            source_uri=safe_uri,
            resolved_host=bare_host,
            resolved_path=remote_path,
            requires_upload=True,
            via_submitter=True,
            detail=(
                f"Submitter-relayed {transport} transfer with {bare_host!r} (explicitly opted in)."
            ),
        )

    if scope == "submitter_local":
        if compute_backend == "local":
            return TransferRoute(
                strategy="mount",
                scope=scope,
                source_uri=safe_uri,
                resolved_host="localhost",
                resolved_path=ref.location,
                requires_upload=False,
                via_submitter=False,
                detail="Local backend bind-mounts submitter-local path directly.",
            )
        return TransferRoute(
            strategy="direct",
            scope=scope,
            source_uri=safe_uri,
            resolved_host=compute_host,
            resolved_path=ref.location,
            requires_upload=True,
            via_submitter=True,
            detail=f"Stage submitter-local path to {compute_backend!r} worker.",
        )

    return TransferRoute(
        strategy="direct",
        scope=scope,
        source_uri=safe_uri,
        resolved_host=None,
        resolved_path=ref.location,
        requires_upload=True,
        via_submitter=False,
        detail=f"Direct worker access to {ref.scheme}:// store.",
    )
