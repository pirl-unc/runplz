"""Serializable data types, capabilities, and provider contract for ``runplz.storage``.

All references (:class:`StorageRef`), profiles (:class:`StorageProfile`), and
volume declarations (:class:`VolumeSpec`) are pure JSON-serializable metadata:
live clients, credentials, and signed query strings are rejected before any
serialization or I/O occurs.
"""

__all__ = [
    "ProviderCapabilities",
    "ObjectInfo",
    "ListPage",
    "MaterializeResult",
    "SyncResult",
    "StorageProfile",
    "profile_identity",
    "StorageRef",
    "VolumeSpec",
    "StorageProvider",
    "VALID_REF_KINDS",
    "VALID_ACCESS_MODES",
    "VALID_DELIVERY_MODES",
    "VALID_LIFETIMES",
    "VALID_CONFLICT_POLICIES",
    "parse_content_range",
    "RangeReader",
    "pinned_version",
    "parse_digest",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "stream_object",
    "verify_digest_value",
    "redact_uri",
    "reject_secrets_in_uri",
    "read_payload_bytes",
]

import hashlib
import io
import json
import os
import re
import tempfile
import threading
import urllib.parse
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageIntegrityError,
    StorageUnsupportedError,
)

VALID_REF_KINDS = ("file", "prefix", "host_path", "volume")
VALID_ACCESS_MODES = ("ro", "rw")
VALID_DELIVERY_MODES = ("auto", "mount", "stage", "publish")
VALID_LIFETIMES = ("persistent", "cache", "scratch")
VALID_CONFLICT_POLICIES = ("skip", "overwrite", "error")

_DIGEST_RE = re.compile(r"^(sha256|sha512|md5):([0-9a-f]{32,128})$")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*$")
_SECRET_QUERY_KEYS = frozenset(
    {
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-security-token",
        "x-goog-signature",
        "x-goog-credential",
        "signature",
        "sig",
        "token",
        "access_token",
        "key",
        "secret",
        "awsaccesskeyid",
    }
)


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def parse_content_range(header_val: Optional[str]) -> tuple[int, int, Optional[int]]:
    if not header_val:
        raise StorageIntegrityError("206 Partial Content response is missing Content-Range header.")
    m = _CONTENT_RANGE_RE.match(header_val.strip())
    if not m:
        raise StorageIntegrityError(f"Invalid Content-Range header: {header_val!r}.")
    start = int(m.group(1))
    end = int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    if end < start:
        raise StorageIntegrityError(f"Invalid Content-Range interval {start}-{end}.")
    if total is not None and end >= total:
        raise StorageIntegrityError(
            f"Content-Range end {end} exceeds total length {total}: {header_val!r}."
        )
    return start, end, total


def parse_digest(digest: str) -> tuple[str, str]:
    """Validate and split a ``"<algo>:<hex>"`` digest string."""
    if not isinstance(digest, str):
        raise StorageConfigError(f"Digest must be a string; got {type(digest).__name__}.")
    norm = digest.strip().lower()
    m = _DIGEST_RE.fullmatch(norm)
    if not m:
        raise StorageConfigError(
            f"Digest must have form '<algo>:<lowercase-hex>' (sha256/sha512/md5); got {digest!r}."
        )
    return m.group(1), m.group(2)


def compute_sha256_bytes(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def verify_digest_value(expected: str, actual: str, *, label: str = "object") -> None:
    exp_algo, exp_hex = parse_digest(expected)
    act_algo, act_hex = parse_digest(actual)
    if exp_algo != act_algo or exp_hex != act_hex:
        raise StorageIntegrityError(
            f"Integrity check failed for {label}: expected {exp_algo}:{exp_hex}, "
            f"got {act_algo}:{act_hex}."
        )


def redact_uri(uri: str) -> str:
    """Strip query strings and userinfo from a URI before printing in diagnostics."""
    parsed = urllib.parse.urlsplit(uri)
    if not parsed.scheme:
        return uri
    netloc = parsed.hostname or ""
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def reject_secrets_in_uri(raw_uri: str) -> None:
    parsed = urllib.parse.urlsplit(raw_uri)
    if parsed.username or parsed.password:
        raise StorageConfigError(
            "Storage references must not embed credentials in URI userinfo; "
            "use a named profile with host-resolved credentials instead."
        )
    if parsed.query:
        params = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        for k, _ in params:
            if k.lower() in _SECRET_QUERY_KEYS:
                raise StorageConfigError(
                    f"Storage references must not contain signed query parameter {k!r}; "
                    "keep signed URLs and credentials out of serializable references."
                )
        raise StorageConfigError(
            "Storage references do not accept URI query strings; "
            "use StorageRef fields or a named StorageProfile."
        )
    if parsed.fragment:
        raise StorageConfigError("Storage references do not accept URI fragments.")


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit capability advertisement for a storage provider or profile."""

    read: bool = True
    write: bool = True
    stat: bool = True
    list: bool = True
    range_read: bool = True
    mount: bool = False
    remote_copy: bool = False
    conditional_write: bool = False
    resume: bool = False
    versioning: bool = False
    checksums: tuple[str, ...] = ("sha256",)

    def require(self, capability: str, *, provider_name: str = "provider") -> None:
        val = getattr(self, capability, False)
        if not val:
            raise StorageUnsupportedError(
                f"Storage provider {provider_name!r} does not support capability {capability!r}."
            )


@dataclass(frozen=True)
class ObjectInfo:
    """Metadata returned by ``stat``, ``list``, ``put``, and ``copy``."""

    ref: "StorageRef"
    size: Optional[int] = None
    is_dir: bool = False
    version: Optional[str] = None
    digest: Optional[str] = None
    etag: Optional[str] = None
    modified_at: Optional[str] = None
    content_type: Optional[str] = None
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref.to_dict(),
            "size": self.size,
            "is_dir": self.is_dir,
            "version": self.version,
            "digest": self.digest,
            "etag": self.etag,
            "modified_at": self.modified_at,
            "content_type": self.content_type,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ListPage:
    """One page of paginated listing results."""

    entries: tuple[ObjectInfo, ...]
    next_token: Optional[str] = None
    truncated: bool = False


@dataclass(frozen=True)
class MaterializeResult:
    """Verification record returned after materializing a ref to local disk."""

    ref: "StorageRef"
    local_path: Path
    bytes_written: int
    digest: Optional[str] = None
    version: Optional[str] = None
    skipped: bool = False
    # Present only if the actual bytes matched a caller-supplied digest.
    verified_digest: Optional[str] = None
    bytes_transferred: Optional[int] = None
    transfer_seconds: Optional[float] = None
    verification_seconds: Optional[float] = None
    retries: int = 0
    peak_concurrency: int = 0


@dataclass(frozen=True)
class SyncResult:
    """Summary returned by non-destructive prefix sync."""

    source: "StorageRef"
    destination: "StorageRef"
    copied: tuple[ObjectInfo, ...] = ()
    skipped: tuple[str, ...] = ()
    bytes_transferred: int = 0


@dataclass(frozen=True)
class StorageProfile:
    """Named, serializable storage profile binding a scheme/provider to an account or endpoint.

    Credentials are NEVER stored here: only non-secret identity metadata and an
    optional ``credentials_env_prefix`` / ``anonymous`` flag resolved on the
    executing host at runtime.
    """

    name: str
    provider: str
    scheme: str
    endpoint: Optional[str] = None
    account_id: Optional[str] = None
    region: Optional[str] = None
    project: Optional[str] = None
    anonymous: bool = False
    addressing_style: Optional[str] = None
    credentials_env_prefix: Optional[str] = None
    options: tuple[tuple[str, str], ...] = ()
    zone: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise StorageConfigError("StorageProfile.name must be a non-empty string.")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise StorageConfigError("StorageProfile.provider must be a non-empty string.")
        if not isinstance(self.scheme, str) or not _SCHEME_RE.fullmatch(self.scheme):
            raise StorageConfigError(f"StorageProfile.scheme is invalid: {self.scheme!r}.")
        if not isinstance(self.anonymous, bool):
            raise StorageConfigError("StorageProfile.anonymous must be a bool.")
        if self.endpoint is not None:
            reject_secrets_in_uri(self.endpoint)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "scheme": self.scheme,
            "endpoint": self.endpoint,
            "account_id": self.account_id,
            "region": self.region,
            "zone": self.zone,
            "project": self.project,
            "anonymous": self.anonymous,
            "addressing_style": self.addressing_style,
            "credentials_env_prefix": self.credentials_env_prefix,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StorageProfile":
        if not isinstance(data, dict):
            raise StorageConfigError("StorageProfile.from_dict expects a dict.")
        raw_opts = {} if data.get("options") is None else data["options"]
        if not isinstance(raw_opts, dict):
            raise StorageConfigError("StorageProfile.options must be a dict.")
        return cls(
            name=str(data["name"]),
            provider=str(data["provider"]),
            scheme=str(data["scheme"]),
            endpoint=data.get("endpoint"),
            account_id=data.get("account_id"),
            region=data.get("region"),
            zone=data.get("zone"),
            project=data.get("project"),
            anonymous=bool(data.get("anonymous", False)),
            addressing_style=data.get("addressing_style"),
            credentials_env_prefix=data.get("credentials_env_prefix"),
            options=tuple(sorted((str(k), str(v)) for k, v in raw_opts.items())),
        )


def _normalize_location(scheme: str, raw_location: str, kind: str) -> str:
    if not isinstance(raw_location, str) or not raw_location.strip():
        raise StorageConfigError("StorageRef.location must be a non-empty string.")
    if "\x00" in raw_location:
        raise StorageConfigError("StorageRef.location must not contain NUL bytes.")
    loc = raw_location.strip()
    if scheme in ("file", "local", "worker"):
        if scheme == "worker":
            raw_parts = [p for p in loc.replace("\\", "/").split("/") if p]
            if any(p in (".", "..") for p in raw_parts):
                raise StorageConfigError(
                    "StorageRef.location must not contain '.' or '..' segments; "
                    f"got {raw_location!r}."
                )
        if kind == "prefix":
            norm = str(PurePosixPath(loc.replace("\\", "/")))
            return norm.rstrip("/") + "/"
        return str(PurePosixPath(loc.replace("\\", "/")))
    # Object stores / named volumes / memory: normalize redundant slashes, forbid '..'
    cleaned = loc.lstrip("/")
    if not cleaned:
        raise StorageConfigError(f"StorageRef.location for {scheme}:// cannot be empty.")
    parts = [p for p in cleaned.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise StorageConfigError(
            f"StorageRef.location must not contain '.' or '..' segments; got {raw_location!r}."
        )
    joined = "/".join(parts)
    if kind == "prefix" and not joined.endswith("/"):
        joined += "/"
    return joined


def profile_identity(profile: Optional[StorageProfile]) -> Optional[str]:
    """Identify the storage location independently of credentials and transfer tuning."""
    if profile is None:
        return None
    # Include the declared mapping, not the active worker's local mount path.
    fields = (
        "provider",
        "scheme",
        "endpoint",
        "account_id",
        "project",
        "region",
        "zone",
        "addressing_style",
    )
    locations = {"roots_json", "default_root", "host", "port", "user", "remote_root"}
    identity = {key: getattr(profile, key) for key in fields}
    identity["options"] = {k: v for k, v in profile.options if k in locations}
    return compute_sha256_bytes(json.dumps(identity, sort_keys=True).encode())


@dataclass(frozen=True)
class StorageRef:
    """Serializable reference to a file, prefix, host path, or named native volume."""

    scheme: str
    location: str
    provider: str = ""
    profile: Optional[str] = None
    kind: str = "file"
    version: Optional[str] = None
    digest: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.scheme, str) or not _SCHEME_RE.fullmatch(self.scheme.lower()):
            raise StorageConfigError(f"Invalid storage scheme: {self.scheme!r}.")
        scheme_norm = self.scheme.lower()
        object.__setattr__(self, "scheme", scheme_norm)
        if self.kind not in VALID_REF_KINDS:
            raise StorageConfigError(
                f"StorageRef.kind must be one of {VALID_REF_KINDS}; got {self.kind!r}."
            )
        norm_loc = _normalize_location(scheme_norm, self.location, self.kind)
        object.__setattr__(self, "location", norm_loc)
        prov = self.provider.strip().lower() if self.provider else scheme_norm
        object.__setattr__(self, "provider", prov)
        if self.profile is not None:
            if not isinstance(self.profile, str) or not self.profile.strip():
                raise StorageConfigError("StorageRef.profile must be a non-empty string (or None).")
            object.__setattr__(self, "profile", self.profile.strip())
        if self.version is not None:
            if not isinstance(self.version, str) or not self.version.strip():
                raise StorageConfigError("StorageRef.version must be a non-empty string (or None).")
            object.__setattr__(self, "version", self.version.strip())
        if self.digest is not None:
            algo, hex_val = parse_digest(self.digest)
            object.__setattr__(self, "digest", f"{algo}:{hex_val}")

    @property
    def sha256_pinned(self) -> bool:
        """Whether this file carries a complete, validated SHA-256 digest."""
        return (
            self.kind == "file"
            and re.fullmatch("sha256:[0-9a-f]{64}", self.digest or "") is not None
        )

    def resolved(self) -> "StorageRef":
        """Bind local references to their absolute path before comparing or reusing them."""
        if self.scheme in ("file", "local"):
            return replace(self, location=str(Path(self.location).expanduser().resolve()))
        return self

    @property
    def uri(self) -> str:
        # Locations are decoded paths. Escape delimiters before redaction or
        # parsing can mistake a filename for a query, fragment or escape.
        authority, sep, path = self.location.partition("/")
        encoded = urllib.parse.quote(path, safe="/:@!$&'()*+,;=")
        return f"{self.scheme}://{authority}{sep}{encoded}"

    def join(self, *parts: str, kind: Optional[str] = None) -> "StorageRef":
        cleaned_parts: list[str] = []
        for p in parts:
            if not isinstance(p, str) or not p.strip():
                raise StorageConfigError(f"join() segment must be a non-empty string; got {p!r}.")
            sub = [s for s in p.replace("\\", "/").split("/") if s]
            if any(s in (".", "..") for s in sub):
                raise StorageConfigError(f"join() segment must not contain '.' or '..'; got {p!r}.")
            cleaned_parts.extend(sub)
        base = self.location.rstrip("/")
        joined = "/".join([base, *cleaned_parts]) if cleaned_parts else self.location
        inferred_kind = kind
        if inferred_kind is None:
            if parts and parts[-1].endswith("/"):
                inferred_kind = "prefix"
            else:
                inferred_kind = "file"
        return StorageRef(
            scheme=self.scheme,
            location=joined,
            provider=self.provider,
            profile=self.profile,
            kind=inferred_kind,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "scheme": self.scheme,
            "provider": self.provider,
            "profile": self.profile,
            "location": self.location,
            "kind": self.kind,
            "version": self.version,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StorageRef":
        if not isinstance(data, dict):
            raise StorageConfigError("StorageRef.from_dict expects a dict.")
        sv = data.get("schema_version", 1)
        if sv != 1:
            raise StorageConfigError(f"Unsupported StorageRef schema_version: {sv!r}.")
        for key in ("scheme", "location"):
            if key not in data:
                raise StorageConfigError(f"StorageRef.from_dict missing required field {key!r}.")
        return cls(
            scheme=data["scheme"],
            location=data["location"],
            provider=data.get("provider", ""),
            profile=data.get("profile"),
            kind=data.get("kind", "file"),
            version=data.get("version"),
            digest=data.get("digest"),
        )

    # --- Operations delegated through the storage provider registry ---

    def _resolve(self) -> tuple["StorageProvider", Optional[StorageProfile]]:
        from runplz.storage.registry import resolve_provider

        return resolve_provider(self)

    def capabilities(self) -> ProviderCapabilities:
        provider, profile = self._resolve()
        return provider.capabilities(profile)

    def stat(self) -> ObjectInfo:
        provider, profile = self._resolve()
        provider.capabilities(profile).require("stat", provider_name=provider.name)
        return provider.stat(self, profile=profile)

    def list(
        self,
        prefix: str = "",
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
    ) -> ListPage:
        provider, profile = self._resolve()
        provider.capabilities(profile).require("list", provider_name=provider.name)
        if page_size is not None and (
            isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0
        ):
            raise StorageConfigError(f"page_size must be a positive int; got {page_size!r}.")
        target = self.join(prefix, kind="prefix") if prefix else self
        return provider.list(target, page_size=page_size, token=token, profile=profile)

    def iter_list(
        self, prefix: str = "", *, page_size: Optional[int] = None
    ) -> Iterator[ObjectInfo]:
        token: Optional[str] = None
        while True:
            page = self.list(prefix=prefix, page_size=page_size, token=token)
            yield from page.entries
            if not page.truncated or page.next_token is None:
                break
            token = page.next_token

    def open(
        self,
        mode: str = "rb",
        *,
        offset: int = 0,
        length: Optional[int] = None,
    ) -> BinaryIO:
        if mode != "rb":
            raise StorageUnsupportedError(
                f"StorageRef.open() supports mode='rb' for streaming/bounded reads; got {mode!r}. "
                "Use put() to write data."
            )
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise StorageConfigError(f"offset must be a non-negative int; got {offset!r}.")
        if length is not None and (
            isinstance(length, bool) or not isinstance(length, int) or length < 0
        ):
            raise StorageConfigError(
                f"length must be a non-negative int (or None); got {length!r}."
            )
        provider, profile = self._resolve()
        caps = provider.capabilities(profile)
        caps.require("read", provider_name=provider.name)
        if offset > 0 or length is not None:
            caps.require("range_read", provider_name=provider.name)
        return provider.open_read(self, offset=offset, length=length, profile=profile)

    def materialize(
        self,
        dest: Union[str, Path],
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        cancel: Optional[threading.Event] = None,
    ) -> MaterializeResult:
        provider, profile = self._resolve()
        provider.capabilities(profile).require("read", provider_name=provider.name)
        dest_path = Path(dest)
        cache = os.environ.get("RUNPLZ_PRESTAGE_CACHE")
        if cache and verify_digest and self.sha256_pinned:
            from runplz.storage.local import copy_cached_input

            result = copy_cached_input(self, dest_path, cache, overwrite=overwrite, cancel=cancel)
            if result is not None:
                return result
        if cancel is not None:
            from runplz.storage.object_store import GCSProvider

            if not isinstance(provider, GCSProvider):
                raise StorageUnsupportedError("Cancellable downloads require the GCS provider")
            return provider.materialize(
                self,
                dest_path,
                overwrite=overwrite,
                verify_digest=verify_digest,
                profile=profile,
                cancel=cancel,
            )
        return provider.materialize(
            self,
            dest_path,
            overwrite=overwrite,
            verify_digest=verify_digest,
            profile=profile,
        )

    def put(
        self,
        data: Union[bytes, bytearray, Path, BinaryIO],
        *,
        overwrite: bool = True,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
        expected_digest: Optional[str] = None,
    ) -> ObjectInfo:
        provider, profile = self._resolve()
        caps = provider.capabilities(profile)
        caps.require("write", provider_name=provider.name)
        if if_match is not None or if_none_match:
            caps.require("conditional_write", provider_name=provider.name)
        if expected_digest is not None:
            parse_digest(expected_digest)
        return provider.put(
            self,
            data,
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
            expected_digest=expected_digest,
            profile=profile,
        )

    def copy_to(
        self,
        dest: "StorageRef",
        *,
        overwrite: bool = False,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
    ) -> ObjectInfo:
        src_prov, src_prof = self._resolve()
        dst_prov, dst_prof = dest._resolve()
        src_caps = src_prov.capabilities(src_prof)
        dst_caps = dst_prov.capabilities(dst_prof)
        if if_match is not None or if_none_match:
            dst_caps.require("conditional_write", provider_name=dst_prov.name)
        if (
            src_prov is dst_prov
            and src_caps.remote_copy
            and self.profile == dest.profile
            and self.scheme == dest.scheme
        ):
            return src_prov.copy(
                self,
                dest,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
                src_profile=src_prof,
                dst_profile=dst_prof,
            )
        return self._copy_via_file(
            dest,
            src_prov,
            src_prof,
            dst_prov,
            dst_prof,
            overwrite=overwrite,
            if_match=if_match,
            if_none_match=if_none_match,
        )

    def _copy_via_file(
        self,
        dest: "StorageRef",
        src_prov: "StorageProvider",
        src_prof: Optional[StorageProfile],
        dst_prov: "StorageProvider",
        dst_prof: Optional[StorageProfile],
        *,
        overwrite: bool,
        if_match: Optional[str],
        if_none_match: bool,
    ) -> ObjectInfo:
        """Stage and verify the source before performing the conditional write."""
        src_caps = src_prov.capabilities(src_prof)
        dst_caps = dst_prov.capabilities(dst_prof)
        src_caps.require("read", provider_name=src_prov.name)
        dst_caps.require("write", provider_name=dst_prov.name)
        source = self
        size = None
        if (
            not self.digest
            and src_caps.stat
            and src_caps.range_read
            and self.scheme not in ("file", "local")
        ):
            info = src_prov.stat(self, profile=src_prof)
            source = replace(self, version=self.version or info.version, digest=info.digest)
            size = info.size
        # Upload engines may buffer non-seekable streams. Give them a verified
        # path and clean it up even if a read, verification or upload fails.
        with tempfile.TemporaryDirectory(prefix="runplz-copy-") as directory:
            staged = Path(directory) / "payload"
            # Without an identity, even two well-formed ranges may be from
            # different objects. Materialize the response in a single stream.
            if (
                size is None
                or src_prov._prefer_stream(src_prof)
                or (not source.digest and not pinned_version(source.version))
            ):
                result = src_prov.materialize(source, staged, profile=src_prof)
                if size is not None and staged.stat().st_size != size:
                    raise StorageIntegrityError(f"Wrong size for {redact_uri(source.uri)}.")
                digest = result.digest or compute_sha256_file(staged)
                if source.digest:
                    verify_digest_value(source.digest, digest, label=redact_uri(source.uri))
            else:
                with staged.open("wb") as out:
                    digest = stream_object(source, src_prov, src_prof, size=size, output=out)
            return dst_prov.put(
                dest,
                staged,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
                expected_digest=digest,
                profile=dst_prof,
            )

    def sync_to(
        self,
        dest: "StorageRef",
        *,
        conflict: str = "skip",
    ) -> SyncResult:
        """Non-destructive sync from ``self`` prefix into ``dest`` prefix.

        Never deletes unrelated destination objects.
        """
        if conflict not in VALID_CONFLICT_POLICIES:
            raise StorageConfigError(
                f"conflict must be one of {VALID_CONFLICT_POLICIES}; got {conflict!r}."
            )
        root = PurePosixPath(self.resolved().location)
        copied: list[ObjectInfo] = []
        skipped: list[str] = []
        total_bytes = 0
        for entry in self.iter_list():
            if entry.is_dir:
                continue
            path = PurePosixPath(entry.ref.location)
            try:
                relative = path.relative_to(root)
            except ValueError as exc:
                raise StorageConfigError(
                    f"Listed path {path} is outside sync root {root}."
                ) from exc
            rel = relative.as_posix() if relative.parts else path.name
            target = dest.join(rel, kind="file")
            exists = False
            try:
                target.stat()
                exists = True
            except FileNotFoundError:
                exists = False
            if exists:
                if conflict == "skip":
                    skipped.append(rel)
                    continue
                if conflict == "error":
                    from runplz.storage.errors import StorageConflictError

                    raise StorageConflictError(
                        f"Destination {target.uri} already exists and conflict='error'."
                    )
            info = entry.ref.copy_to(target, overwrite=(conflict == "overwrite"))
            copied.append(info)
            if info.size is not None:
                total_bytes += info.size
        return SyncResult(
            source=self,
            destination=dest,
            copied=tuple(copied),
            skipped=tuple(skipped),
            bytes_transferred=total_bytes,
        )


@dataclass(frozen=True)
class VolumeSpec:
    """Serializable volume specification describing how a job sees a :class:`StorageRef`."""

    source: StorageRef
    access: str = "ro"
    mode: str = "auto"
    lifetime: str = "persistent"
    create_if_missing: bool = False
    allow_fallback: bool = False
    target_path: Optional[str] = None
    metadata: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.source, StorageRef):
            raise StorageConfigError(
                f"VolumeSpec.source must be a StorageRef; got {type(self.source).__name__}."
            )
        if self.access not in VALID_ACCESS_MODES:
            raise StorageConfigError(
                f"VolumeSpec.access must be one of {VALID_ACCESS_MODES}; got {self.access!r}."
            )
        if self.mode not in VALID_DELIVERY_MODES:
            raise StorageConfigError(
                f"VolumeSpec.mode must be one of {VALID_DELIVERY_MODES}; got {self.mode!r}."
            )
        if self.lifetime not in VALID_LIFETIMES:
            raise StorageConfigError(
                f"VolumeSpec.lifetime must be one of {VALID_LIFETIMES}; got {self.lifetime!r}."
            )
        if not isinstance(self.create_if_missing, bool):
            raise StorageConfigError("VolumeSpec.create_if_missing must be a bool.")
        if not isinstance(self.allow_fallback, bool):
            raise StorageConfigError("VolumeSpec.allow_fallback must be a bool.")
        if self.access == "ro" and self.create_if_missing:
            raise StorageConfigError(
                "Read-only VolumeSpec cannot set create_if_missing=True; missing inputs must fail."
            )
        if self.access == "ro" and self.mode == "publish":
            raise StorageConfigError("VolumeSpec with mode='publish' requires access='rw'.")
        if self.target_path is not None:
            if not isinstance(self.target_path, str) or not self.target_path.startswith("/"):
                raise StorageConfigError(
                    f"VolumeSpec.target_path must be an absolute path; got {self.target_path!r}."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source": self.source.to_dict(),
            "access": self.access,
            "mode": self.mode,
            "lifetime": self.lifetime,
            "create_if_missing": self.create_if_missing,
            "allow_fallback": self.allow_fallback,
            "target_path": self.target_path,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VolumeSpec":
        if not isinstance(data, dict):
            raise StorageConfigError("VolumeSpec.from_dict expects a dict.")
        sv = data.get("schema_version", 1)
        if sv != 1:
            raise StorageConfigError(f"Unsupported VolumeSpec schema_version: {sv!r}.")
        raw_meta = data.get("metadata") or {}
        return cls(
            source=StorageRef.from_dict(data["source"]),
            access=data.get("access", "ro"),
            mode=data.get("mode", "auto"),
            lifetime=data.get("lifetime", "persistent"),
            create_if_missing=bool(data.get("create_if_missing", False)),
            allow_fallback=bool(data.get("allow_fallback", False)),
            target_path=data.get("target_path"),
            metadata=tuple(sorted((str(k), str(v)) for k, v in raw_meta.items())),
        )


class StorageProvider(ABC):
    """Abstract base class implemented by every storage provider adapter."""

    name: str
    schemes: tuple[str, ...]

    def _prefer_stream(self, profile: Optional[StorageProfile]) -> bool:
        """Whether a fresh whole-file transfer should avoid issuing multiple ranges."""
        return False

    def _location_identity(
        self, ref: StorageRef, profile: Optional[StorageProfile]
    ) -> Optional[str]:
        """Bind a retry or cache entry to the location, independent of credentials."""
        return profile_identity(profile)

    def publication_namespace(
        self, ref: StorageRef, *, profile: Optional[StorageProfile] = None
    ) -> tuple[str, Optional[str]]:
        """Identify the remote namespace in which an object location is unique."""
        return ref.scheme, profile_identity(profile)

    def resolve_local_path(
        self, ref: StorageRef, *, profile: Optional[StorageProfile] = None
    ) -> Optional[Path]:
        """Return the worker-visible path for filesystem objects, if any."""
        return None

    @abstractmethod
    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        """Return the capabilities supported by this provider (and profile)."""

    def supports_version_delete(self, profile=None) -> bool:
        """Only providers enforcing immutable identity during deletion can opt in."""
        return False

    def delete_version(self, ref: StorageRef, *, profile=None) -> None:
        raise StorageUnsupportedError(f"{self.name} cannot delete an exact object version")

    @abstractmethod
    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        """Return metadata for ``ref`` or raise :class:`StorageNotFoundError`."""

    @abstractmethod
    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        """List objects under ``ref`` with optional pagination."""

    @abstractmethod
    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        """Open a binary readable stream, optionally bounded to ``[offset, offset + length)``."""

    @abstractmethod
    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        """Copy/download ``ref`` to local ``dest`` atomically with optional digest verification."""

    @abstractmethod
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
        """Write bytes, a file, or a binary stream to ``ref``."""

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
        raise StorageUnsupportedError(
            f"Storage provider {self.name!r} does not implement native remote_copy."
        )


def stream_object(
    ref: StorageRef,
    provider: StorageProvider,
    profile: Optional[StorageProfile],
    *,
    size: Optional[int],
    output: Optional[BinaryIO] = None,
) -> str:
    """Hash, verify and optionally stage an object in bounded blocks."""
    digest = hashlib.sha256()
    total = 0

    def drain(reader: BinaryIO) -> None:
        nonlocal total
        while chunk := reader.read(65536):
            total += len(chunk)
            if size is not None and total > size:
                raise StorageIntegrityError(f"Excess data for {redact_uri(ref.uri)}.")
            digest.update(chunk)
            if output is not None:
                output.write(chunk)

    # Some providers buffer an entire request before returning a reader.
    if size and provider.capabilities(profile).range_read and ref.scheme not in ("file", "local"):
        from runplz.storage.ranges import worker_budget

        budget = worker_budget() if ref.scheme == "gs" else None
        block = 8 * 1024**2
        if budget is not None:
            block = min(block, budget.max_bytes)
        for pos in range(0, size, block):
            length = min(block, size - pos)
            with (
                budget.stream(length, None) if budget else nullcontext(),
                provider.open_read(ref, profile=profile, offset=pos, length=length) as reader,
            ):
                RangeReader.verified_size(reader, size)
                drain(reader)
                if total != pos + length:
                    raise StorageIntegrityError(f"Wrong range size for {redact_uri(ref.uri)}.")
    else:
        with provider.open_read(ref, profile=profile) as reader:
            drain(reader)
    if size is not None and total != size:
        raise StorageIntegrityError(f"Wrong size for {redact_uri(ref.uri)}.")
    actual = "sha256:" + digest.hexdigest()
    if ref.digest is not None:
        verify_digest_value(ref.digest, actual, label=redact_uri(ref.uri))
    return actual


def read_payload_bytes(data: Union[bytes, bytearray, Path, BinaryIO]) -> bytes:
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, Path):
        return data.read_bytes()
    if hasattr(data, "read"):
        raw = data.read()
        if not isinstance(raw, (bytes, bytearray)):
            raise StorageConfigError("put() stream must yield bytes.")
        return bytes(raw)
    raise StorageConfigError(
        f"put() expects bytes, Path, or binary stream; got {type(data).__name__}."
    )


class RangeReader(io.BytesIO):
    """Preserve the whole-object length alongside the bytes of one range."""

    def __init__(self, data: bytes, total: Optional[int]):
        super().__init__(data)
        self.total = total

    @staticmethod
    def verified_size(reader: BinaryIO, expected: Optional[int]) -> Optional[int]:
        if not isinstance(reader, RangeReader) or reader.total is None:
            return expected
        if expected is not None and reader.total != expected:
            raise StorageIntegrityError(
                f"Content-Range total {reader.total} disagrees with object size {expected}."
            )
        return reader.total


def pinned_version(version: Optional[str]) -> Optional[str]:
    """The S3 null version may be replaced without changing its identifier."""
    if not isinstance(version, str) or version.strip() != version or version in ("", "null"):
        return None
    return version
