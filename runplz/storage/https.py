"""Read-only HTTPS adapter, verified mirror failover, and resumable input cache (#213).

Provides:
- :class:`HttpsStorageProvider` + :func:`https_profile`: read-only HTTPS/HTTP
  storage adapter with validated byte-range reads, hard byte consumption caps,
  safe cross-origin redirect handling (never forwarding credentials across
  origins), and signed-URL redaction in all diagnostics.
- :class:`MirrorSet`: ordered list of caller-approved mirrors with a pinned
  cryptographic digest (never falling back on matching size/ETag alone),
  placement policy enforcement, and provenance recording.
- :class:`InputCache`: explicit-root, profile-isolated, version-aware local
  cache with per-key concurrency locking, validator-checked resumable
  downloads, atomic commits, and strict offline reuse.
"""

from __future__ import annotations

__all__ = [
    "HttpStreamResponse",
    "HttpsStorageProvider",
    "https_profile",
    "MirrorAttempt",
    "MirrorFetchResult",
    "MirrorSet",
    "CacheResult",
    "InputCache",
]

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, Callable, Generator, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
)
from runplz.storage.local import commit_staged_file, write_stream_atomic
from runplz.storage.registry import resolve_provider
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    RangeReader,
    StorageProfile,
    StorageProvider,
    StorageRef,
    compute_sha256_file,
    parse_content_range,
    parse_digest,
    pinned_version,
    redact_uri,
    verify_digest_value,
)

_CONTENT_RANGE_UNSAT_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization", "x-api-key"})


@dataclass
class HttpStreamResponse:
    """Streaming HTTP response used by :class:`HttpsStorageProvider`."""

    status: int
    headers: dict[str, str]
    body: Any
    bytes_consumed: int = 0
    closed: bool = False

    def header(self, name: str, default: Optional[str] = None) -> Optional[str]:
        low = name.lower()
        for k, v in self.headers.items():
            if k.lower() == low:
                return v
        return default

    @property
    def version(self) -> Optional[str]:
        return self.header("ETag") or self.header("Last-Modified")

    def read(self, size: int = -1) -> bytes:
        chunk = self.body.read(size)
        self.bytes_consumed += len(chunk)
        return chunk

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.body.close()
            except Exception:
                pass


HttpStreamTransport = Callable[[str, str, dict[str, str], float], HttpStreamResponse]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_HTTPS_RETRY_WAITS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


def _default_stream_transport(
    method: str, url: str, headers: dict[str, str], timeout: float
) -> HttpStreamResponse:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, method=method, headers=headers)
    for idx, delay in enumerate(_HTTPS_RETRY_WAITS):
        if delay > 0:
            time.sleep(delay)
        try:
            resp = opener.open(req, timeout=timeout)
            hdrs = {k: v for k, v in resp.headers.items()}
            return HttpStreamResponse(status=int(resp.status), headers=hdrs, body=resp)
        except urllib.error.HTTPError as exc:
            hdrs = {k: v for k, v in exc.headers.items()} if exc.headers else {}
            return HttpStreamResponse(status=int(exc.code), headers=hdrs, body=exc)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if idx + 1 >= len(_HTTPS_RETRY_WAITS):
                raise StorageTransientError(
                    f"HTTP transport error for {redact_uri(url)}: {exc}"
                ) from exc
    raise AssertionError("unreachable")  # pragma: no cover


def https_profile(
    name: str,
    *,
    scheme: str = "https",
    allow_http: bool = False,
    auth_header_env: Optional[str] = None,
    auth_scheme: str = "Bearer",
    max_redirects: int = 5,
    timeout_s: float = 30.0,
    allow_full_fallback: bool = False,
) -> StorageProfile:
    """Build a :class:`StorageProfile` for read-only HTTPS/HTTP access."""
    if scheme not in ("https", "http"):
        raise StorageConfigError(f"https_profile scheme must be 'https' or 'http'; got {scheme!r}.")
    if scheme == "http" and not allow_http:
        raise StorageConfigError(
            "Plain http:// requires explicit allow_http=True on https_profile(...)."
        )
    if type(max_redirects) is not int or max_redirects < 0:
        raise StorageConfigError(f"max_redirects must be >= 0; got {max_redirects!r}.")
    if timeout_s <= 0:
        raise StorageConfigError(f"timeout_s must be positive; got {timeout_s!r}.")
    opts: list[tuple[str, str]] = [
        ("allow_http", "true" if allow_http else "false"),
        ("max_redirects", str(max_redirects)),
        ("timeout_s", str(timeout_s)),
        ("allow_full_fallback", "true" if allow_full_fallback else "false"),
        ("auth_scheme", auth_scheme),
    ]
    if auth_header_env:
        opts.append(("auth_header_env", auth_header_env.strip()))
    return StorageProfile(
        name=name,
        provider="https",
        scheme=scheme,
        anonymous=auth_header_env is None,
        options=tuple(sorted(opts)),
    )


def _origin(url: str) -> tuple[str, str, int]:
    p = urllib.parse.urlsplit(url)
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower()
    port = p.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _strip_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE_HEADERS}


def _raise_for_http_status(status: int, url: str) -> None:
    safe = redact_uri(url)
    if status in (401, 403):
        raise StoragePermissionError(f"HTTP {status} access denied for {safe}.")
    if status in (404, 410):
        label = "expired (410 Gone)" if status == 410 else "not found (404)"
        raise StorageNotFoundError(f"HTTP resource {label} for {safe}.")
    if status in (408, 429) or status >= 500:
        raise StorageTransientError(f"HTTP {status} transient error for {safe}.")
    raise StorageIntegrityError(f"Unexpected HTTP {status} response for {safe}.")


class _RangeIgnored(StorageUnsupportedError):
    """A server returned a full object to a strict range request."""


class HttpsStorageProvider(StorageProvider):
    """Read-only HTTPS/HTTP storage provider with strict bounded-range validation."""

    name = "https"
    schemes = ("https", "http")

    def __init__(
        self,
        *,
        transport: Optional[HttpStreamTransport] = None,
        allow_http: bool = False,
        max_redirects: int = 5,
        timeout_s: float = 30.0,
    ) -> None:
        self._transport: HttpStreamTransport = transport or _default_stream_transport
        self._allow_http = allow_http
        self._max_redirects = max_redirects
        self._timeout_s = timeout_s

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        del profile
        return ProviderCapabilities(
            read=True,
            write=False,
            stat=True,
            list=False,
            range_read=True,
            mount=False,
            remote_copy=False,
            conditional_write=False,
            resume=True,
            versioning=True,
            checksums=("sha256",),
        )

    def _opts(self, profile: Optional[StorageProfile]) -> dict[str, str]:
        return dict(profile.options) if profile is not None else {}

    def _prefer_stream(self, profile: Optional[StorageProfile]) -> bool:
        return self._opts(profile).get("allow_full_fallback") == "true"

    def _validate_url(self, ref: StorageRef, profile: Optional[StorageProfile]) -> str:
        opts = self._opts(profile)
        allow_http = self._allow_http or opts.get("allow_http") == "true"
        if ref.scheme == "http" and not allow_http:
            raise StoragePermissionError(
                f"Plain http:// read refused for {redact_uri(ref.uri)}; "
                "use https:// or opt in via https_profile(..., allow_http=True)."
            )
        return ref.uri

    def _auth_headers(self, profile: Optional[StorageProfile]) -> dict[str, str]:
        opts = self._opts(profile)
        env_var = opts.get("auth_header_env")
        if not env_var:
            return {}
        secret = os.environ.get(env_var)
        if not secret:
            raise StoragePermissionError(
                f"Required HTTPS auth environment variable {env_var!r} is not set."
            )
        scheme = opts.get("auth_scheme", "Bearer")
        return {"Authorization": f"{scheme} {secret}" if scheme else secret}

    @contextmanager
    def _response(
        self,
        method: str,
        ref: StorageRef,
        profile: Optional[StorageProfile],
        headers: Optional[dict[str, str]] = None,
    ) -> Generator[tuple[HttpStreamResponse, str], None, None]:
        """Follow redirects and validate the final response before exposing its body."""
        url = self._validate_url(ref, profile)
        opts = self._opts(profile)
        allow_http = self._allow_http or opts.get("allow_http") == "true"
        max_redir = int(opts.get("max_redirects", str(self._max_redirects)))
        timeout = float(opts.get("timeout_s", str(self._timeout_s)))

        cur_url = url
        cur_headers = {**self._auth_headers(profile), **(headers or {})}
        orig_origin = _origin(cur_url)

        for hop in range(max_redir + 1):
            resp = self._transport(method, cur_url, cur_headers, timeout)
            if resp.status in _REDIRECT_CODES:
                loc = resp.header("Location")
                resp.close()
                if not loc:
                    raise StorageIntegrityError(
                        f"HTTP {resp.status} redirect missing Location header "
                        f"for {redact_uri(cur_url)}."
                    )
                next_url = urllib.parse.urljoin(cur_url, loc)
                parsed_next = urllib.parse.urlsplit(next_url)
                if parsed_next.scheme.lower() == "http" and not allow_http:
                    raise StoragePermissionError(
                        f"Refusing HTTPS->HTTP downgrade redirect to {redact_uri(next_url)}."
                    )
                if parsed_next.scheme.lower() not in ("https", "http"):
                    raise StoragePermissionError(
                        f"Refusing redirect to unsupported scheme {parsed_next.scheme!r}."
                    )
                # NEVER forward credentials across unrelated origins!
                if _origin(next_url) != orig_origin:
                    cur_headers = _strip_sensitive_headers(cur_headers)
                cur_url = next_url
                if hop == max_redir:
                    raise StorageTransientError(
                        f"Exceeded max_redirects={max_redir} fetching {redact_uri(url)}."
                    )
                continue
            try:
                if ref.version is not None and 200 <= resp.status < 300:
                    if ref.version != resp.version:
                        raise StorageConflictError(
                            f"Missing or changed HTTP version for {redact_uri(cur_url)}."
                        )
                yield resp, cur_url
                return
            finally:
                resp.close()
        raise StorageTransientError(f"Redirect loop for {redact_uri(url)}.")  # pragma: no cover

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        with self._response("HEAD", ref, profile) as (resp, final_url):
            if resp.status != 200:
                _raise_for_http_status(resp.status, final_url)
            raw_len = resp.header("Content-Length")
            size = int(raw_len) if raw_len is not None and raw_len.isdigit() else None
            etag = resp.header("ETag")
            last_mod = resp.header("Last-Modified")
            accept_ranges = resp.header("Accept-Ranges", "")
            meta: list[tuple[str, str]] = []
            if accept_ranges:
                meta.append(("accept_ranges", accept_ranges))
            return ObjectInfo(
                ref=ref,
                size=size,
                is_dir=False,
                version=resp.version,
                etag=etag,
                modified_at=last_mod,
                content_type=resp.header("Content-Type"),
                metadata=tuple(meta),
            )

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        del ref, page_size, token, profile
        raise StorageUnsupportedError(
            "HttpsStorageProvider is read-only and does not support list()."
        )

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
        allow_full_fallback: Optional[bool] = None,
        max_bytes: Optional[int] = None,
        if_range: Optional[str] = None,
    ) -> BinaryIO:
        if offset < 0:
            raise StorageConfigError(f"offset must be >= 0; got {offset!r}.")
        if length is not None and length < 0:
            raise StorageConfigError(f"length must be >= 0; got {length!r}.")
        if length == 0:
            return io.BytesIO(b"")

        fallback_ok = (
            self._prefer_stream(profile) if allow_full_fallback is None else allow_full_fallback
        )
        headers: dict[str, str] = {}
        ranged = offset > 0 or length is not None
        if ranged:
            if length is not None:
                headers["Range"] = f"bytes={offset}-{offset + length - 1}"
            else:
                headers["Range"] = f"bytes={offset}-"
            if if_range:
                headers["If-Range"] = if_range

        with self._response("GET", ref, profile, headers) as (resp, final_url):
            if resp.status == 416:
                cr = resp.header("Content-Range") or ""
                m = _CONTENT_RANGE_UNSAT_RE.match(cr.strip())
                if ranged and m and offset >= int(m.group(1)):
                    if ref.version and (ref.version != resp.version or offset > int(m.group(1))):
                        raise StorageConflictError(
                            f"Unverified HTTP EOF for {redact_uri(final_url)}."
                        )
                    return RangeReader(b"", int(m.group(1)))
                raise StorageIntegrityError(
                    f"HTTP 416 Range Not Satisfiable ({cr!r}) for {redact_uri(final_url)}."
                )

            if ranged and resp.status == 200:
                if not fallback_ok:
                    raise _RangeIgnored(
                        f"Server ignored Range request and returned 200 OK for "
                        f"{redact_uri(final_url)} (aborted with 0 bytes consumed; pass "
                        "allow_full_fallback=True to explicitly authorize full download)."
                    )
                # An explicit slice may skip a large prefix. Retain only the requested bytes.
                total = self._whole_size(resp)
                end = offset + length if length is not None else None
                data = bytearray()
                pos = 0
                for chunk in self._body_chunks(
                    resp, expected_len=total, max_bytes=max_bytes, url=final_url
                ):
                    start = max(0, offset - pos)
                    stop = len(chunk) if end is None else max(0, end - pos)
                    data.extend(chunk[start:stop])
                    pos += len(chunk)
                return RangeReader(bytes(data), pos)

            if ranged:
                if resp.status != 206:
                    _raise_for_http_status(resp.status, final_url)
                start, end, total = parse_content_range(resp.header("Content-Range"))
                if start != offset:
                    raise StorageIntegrityError(
                        f"Content-Range start {start} != requested offset {offset} "
                        f"for {redact_uri(final_url)}."
                    )
                expected = end - start + 1
                if length is not None:
                    if expected > length:
                        raise StorageIntegrityError(
                            f"Content-Range length {expected} exceeds requested length {length}."
                        )
                    if total is not None and offset + length <= total and expected != length:
                        raise StorageIntegrityError(
                            f"Content-Range returned {expected} bytes, expected {length}."
                        )
                declared = resp.header("Content-Length")
                if declared is not None and (not declared.isdecimal() or int(declared) != expected):
                    raise StorageIntegrityError("HTTP range length disagrees with Content-Length.")
                cap = min(expected, max_bytes) if max_bytes is not None else expected
                data = self._read_bounded(resp, expected_len=expected, max_bytes=cap, url=final_url)
                return RangeReader(data, total)

            if resp.status != 200:
                _raise_for_http_status(resp.status, final_url)
            expected_cl = self._whole_size(resp)
            data = self._read_bounded(
                resp, expected_len=expected_cl, max_bytes=max_bytes, url=final_url
            )
            return io.BytesIO(data)

    @staticmethod
    def _whole_size(resp: HttpStreamResponse) -> Optional[int]:
        if resp.header("Content-Range") is not None:
            raise StorageIntegrityError("Unexpected Content-Range on a full HTTP response.")
        raw = resp.header("Content-Length")
        if raw is None:
            return None
        if not raw.isascii() or not raw.isdecimal():
            raise StorageIntegrityError("Invalid HTTP Content-Length.")
        return int(raw)

    def _read_bounded(
        self,
        resp: HttpStreamResponse,
        *,
        expected_len: Optional[int],
        max_bytes: Optional[int],
        url: str,
    ) -> bytes:
        return b"".join(
            self._body_chunks(resp, expected_len=expected_len, max_bytes=max_bytes, url=url)
        )

    @staticmethod
    def _body_chunks(
        resp: HttpStreamResponse, *, expected_len: Optional[int], max_bytes: Optional[int], url: str
    ) -> Generator[bytes, None, None]:
        total = 0
        while True:
            to_read = 65536
            if max_bytes is not None:
                remaining = max_bytes - total
                if remaining <= 0:
                    # Do not spend an extra byte probing past a validated range.
                    if total == expected_len:
                        break
                    # Full fallback may have no declared length.
                    extra = resp.read(1)
                    if extra:
                        raise StorageIntegrityError(
                            f"HTTP response exceeded hard byte cap ({max_bytes} B) "
                            f"for {redact_uri(url)}."
                        )
                    break
                to_read = min(to_read, remaining)
            chunk = resp.read(to_read)
            if not chunk:
                break
            total += len(chunk)
            yield chunk
        if expected_len is not None and total != expected_len:
            raise StorageTransientError(
                f"Truncated HTTP stream for {redact_uri(url)}: "
                f"received {total} of {expected_len} expected bytes."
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
        dest_path = Path(dest)
        if dest_path.exists() and not overwrite:
            raise StorageConflictError(
                f"Destination {dest_path} already exists (pass overwrite=True to replace)."
            )
        with self._response("GET", ref, profile) as (resp, final_url):
            if resp.status != 200:
                _raise_for_http_status(resp.status, final_url)
            length = self._whole_size(resp)
            chunks = self._body_chunks(resp, expected_len=length, max_bytes=None, url=final_url)
            staged, digest = write_stream_atomic(
                chunks,
                dest_path,
                overwrite=overwrite,
                expected_digest=ref.digest if verify_digest else None,
                label=redact_uri(ref.uri),
            )
            return MaterializeResult(
                ref=ref, local_path=dest_path, bytes_written=staged.st_size, digest=digest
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
        del ref, data, overwrite, if_match, if_none_match, expected_digest, profile
        raise StorageUnsupportedError(
            "HttpsStorageProvider is read-only and does not support put()."
        )


@dataclass(frozen=True)
class MirrorAttempt:
    """Provenance record for a single mirror attempt."""

    uri: str
    profile: Optional[str]
    outcome: str  # "succeeded" | "disallowed" | "failed" | "digest_mismatch"
    detail: str = ""


@dataclass(frozen=True)
class MirrorFetchResult:
    """Result returned after fetching from a :class:`MirrorSet`."""

    local_path: Optional[Path]
    source_uri: str
    source_profile: Optional[str]
    digest: Optional[str]
    bytes_transferred: int
    from_cache: bool
    whole_file_verified: bool
    attempts: tuple[MirrorAttempt, ...] = ()


@dataclass(frozen=True)
class MirrorSet:
    """Ordered caller-approved locations sharing a pinned cryptographic digest."""

    locations: tuple[StorageRef, ...]
    digest: str
    allowed_schemes: Optional[tuple[str, ...]] = None
    allowed_profiles: Optional[tuple[str, ...]] = None
    allowed_hosts: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        locs = tuple(self.locations)
        if not locs:
            raise StorageConfigError("MirrorSet requires at least one StorageRef location.")
        algo, hex_val = parse_digest(self.digest)
        object.__setattr__(self, "locations", locs)
        object.__setattr__(self, "digest", f"{algo}:{hex_val}")
        if self.allowed_schemes is not None:
            object.__setattr__(
                self, "allowed_schemes", tuple(s.lower() for s in self.allowed_schemes)
            )
        if self.allowed_profiles is not None:
            object.__setattr__(self, "allowed_profiles", tuple(self.allowed_profiles))
        if self.allowed_hosts is not None:
            object.__setattr__(self, "allowed_hosts", tuple(h.lower() for h in self.allowed_hosts))

    def _policy_check(self, ref: StorageRef) -> Optional[str]:
        if self.allowed_schemes is not None and ref.scheme not in self.allowed_schemes:
            return f"scheme {ref.scheme!r} not in allowed_schemes={self.allowed_schemes}"
        if self.allowed_profiles is not None and ref.profile not in self.allowed_profiles:
            return f"profile {ref.profile!r} not in allowed_profiles={self.allowed_profiles}"
        if self.allowed_hosts is not None:
            host = (urllib.parse.urlsplit(ref.uri).hostname or "").lower()
            if host not in self.allowed_hosts:
                return f"host {host!r} not in allowed_hosts={self.allowed_hosts}"
        return None

    def open_read(
        self, *, offset: int = 0, length: Optional[int] = None
    ) -> tuple[bytes, MirrorFetchResult]:
        """Read a byte range from a single eligible mirror; never splices across mirrors."""
        attempts: list[MirrorAttempt] = []
        last_err: Optional[Exception] = None
        for ref in self.locations:
            safe = redact_uri(ref.uri)
            violation = self._policy_check(ref)
            if violation is not None:
                attempts.append(MirrorAttempt(safe, ref.profile, "disallowed", violation))
                continue
            try:
                provider, profile = resolve_provider(ref)
                with provider.open_read(ref, offset=offset, length=length, profile=profile) as r:
                    data = r.read()
                attempts.append(MirrorAttempt(safe, ref.profile, "succeeded"))
                return data, MirrorFetchResult(
                    local_path=None,
                    source_uri=safe,
                    source_profile=ref.profile,
                    digest=None,  # range reads never claim whole-file verification
                    bytes_transferred=len(data),
                    from_cache=False,
                    whole_file_verified=False,
                    attempts=tuple(attempts),
                )
            except Exception as exc:
                last_err = exc
                attempts.append(MirrorAttempt(safe, ref.profile, "failed", str(exc)))
        if last_err is not None:
            raise last_err
        raise StoragePermissionError(
            "No eligible mirror satisfied placement policy: "
            + "; ".join(f"{a.uri}: {a.detail}" for a in attempts)
        )

    def materialize(
        self,
        dest: Path,
        *,
        overwrite: bool = False,
    ) -> MirrorFetchResult:
        """Download and verify full object against ``self.digest``, failing over across mirrors."""
        dest_path = Path(dest)
        if dest_path.exists() and not overwrite:
            raise StorageConflictError(
                f"Destination {dest_path} already exists (pass overwrite=True to replace)."
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        attempts: list[MirrorAttempt] = []
        last_err: Optional[Exception] = None

        for ref in self.locations:
            safe = redact_uri(ref.uri)
            violation = self._policy_check(ref)
            if violation is not None:
                attempts.append(MirrorAttempt(safe, ref.profile, "disallowed", violation))
                continue
            tmp = tempfile.NamedTemporaryFile(
                dir=str(dest_path.parent), prefix=".runplz-mirror-", delete=False
            )
            tmp_path = Path(tmp.name)
            tmp.close()
            try:
                provider, profile = resolve_provider(ref)
                pinned_ref = StorageRef(
                    scheme=ref.scheme,
                    location=ref.location,
                    provider=ref.provider,
                    profile=ref.profile,
                    kind=ref.kind,
                    version=ref.version,
                    digest=self.digest,
                )
                res = provider.materialize(
                    pinned_ref,
                    tmp_path,
                    overwrite=True,
                    verify_digest=True,
                    profile=profile,
                )
                actual = compute_sha256_file(tmp_path)
                verify_digest_value(self.digest, actual, label=safe)
                commit_staged_file(tmp_path, dest_path, create=not overwrite)
                attempts.append(MirrorAttempt(safe, ref.profile, "succeeded"))
                return MirrorFetchResult(
                    local_path=dest_path,
                    source_uri=safe,
                    source_profile=ref.profile,
                    digest=actual,
                    bytes_transferred=res.bytes_written,
                    from_cache=False,
                    whole_file_verified=True,
                    attempts=tuple(attempts),
                )
            except StorageIntegrityError as exc:
                last_err = exc
                attempts.append(MirrorAttempt(safe, ref.profile, "digest_mismatch", str(exc)))
            except Exception as exc:
                last_err = exc
                attempts.append(MirrorAttempt(safe, ref.profile, "failed", str(exc)))
            finally:
                tmp_path.unlink(missing_ok=True)

        if last_err is not None:
            raise last_err
        raise StoragePermissionError(
            "No eligible mirror satisfied placement policy: "
            + "; ".join(f"{a.uri}: {a.detail}" for a in attempts)
        )


@dataclass(frozen=True)
class CacheResult:
    """Outcome of an :class:`InputCache` fetch, separating cache hits from network transfer."""

    path: Path
    cache_key: str
    digest: str
    size: int
    from_cache: bool
    bytes_transferred: int
    resumed_from_bytes: int = 0
    source_uri: str = ""
    attempts: tuple[MirrorAttempt, ...] = field(default_factory=tuple)


class _CacheEntry:
    """One key's lock, verified file, and resumable staging area."""

    def __init__(self, root: Path, key: str):
        directory = root / key[:2]
        directory.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.path = directory / f"{key}.blob"
        self.meta = directory / f"{key}.meta.json"
        self.part = directory / f"{key}.part"
        self.checkpoint = directory / f"{key}.part.meta.json"
        self.hasher = hashlib.sha256()

    @contextmanager
    def locked(self) -> Generator[None, None, None]:
        with self.path.with_suffix(".lock").open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def verified_hit(self, expected_digest: Optional[str]) -> Optional[CacheResult]:
        if not self.path.is_file() or not self.meta.is_file():
            return None
        try:
            meta = json.loads(self.meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        size = self.path.stat().st_size
        if not isinstance(meta, dict) or meta.get("size") != size:
            return None
        actual = compute_sha256_file(self.path)
        if actual != meta.get("digest") or (
            expected_digest is not None and actual != expected_digest
        ):
            return None
        return CacheResult(
            path=self.path,
            cache_key=self.key,
            digest=actual,
            size=size,
            from_cache=True,
            bytes_transferred=0,
            source_uri=str(meta.get("source_uri") or ""),
        )

    def discard_partial(self) -> None:
        self.part.unlink(missing_ok=True)
        self.checkpoint.unlink(missing_ok=True)

    def resume_offset(self, version: Optional[str], size: Optional[int]) -> int:
        if version and self.part.is_file() and self.checkpoint.is_file():
            try:
                offset = self.part.stat().st_size
                saved = json.loads(self.checkpoint.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and (size is None or offset <= size):
                    digest = saved.pop("sha256", None)
                    if saved == {"version": version, "size": size, "bytes": offset}:
                        # Rebuild the rolling hash once per resume, never once per block.
                        with self.part.open("rb") as reader:
                            while block := reader.read(65536):
                                self.hasher.update(block)
                        if self.hasher.hexdigest() == digest:
                            return offset
            except (OSError, ValueError):
                pass
        self.discard_partial()
        self.hasher = hashlib.sha256()
        return 0

    def save_checkpoint(self, version: str, size: Optional[int], offset: int) -> None:
        self.checkpoint.write_text(
            json.dumps(
                {
                    "version": version,
                    "size": size,
                    "bytes": offset,
                    "sha256": self.hasher.hexdigest(),
                }
            ),
            encoding="utf-8",
        )

    def commit(self, result: CacheResult) -> CacheResult:
        tmp = self.meta.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "digest": result.digest,
                        "size": result.size,
                        "source_uri": result.source_uri,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(self.part, self.path)
            os.replace(tmp, self.meta)
            self.checkpoint.unlink(missing_ok=True)
            return result
        finally:
            tmp.unlink(missing_ok=True)


class InputCache:
    """Explicit-root, profile-isolated, version-aware, resumable local cache."""

    def __init__(self, root: Union[str, Path], *, chunk_size: int = 65536) -> None:
        self.root = Path(root).resolve()
        if chunk_size <= 0:
            raise StorageConfigError("Cache chunk_size must be positive.")
        self.chunk_size = chunk_size
        self.root.mkdir(parents=True, exist_ok=True)

    def cache_key_for(
        self,
        target: Union[StorageRef, MirrorSet],
        *,
        profile_scope: Optional[str] = None,
    ) -> str:
        """Compute an access-isolated, version-aware cache key."""
        if isinstance(target, MirrorSet):
            primary = target.locations[0].resolved()
            scope = profile_scope or primary.profile or "__anonymous__"
            payload = {
                "kind": "mirror",
                "scope": scope,
                "digest": target.digest,
                "primary": redact_uri(primary.uri),
            }
        else:
            target = target.resolved()
            return self._ref_key(target, profile_scope, *resolve_provider(target))
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _ref_key(
        target: StorageRef,
        profile_scope: Optional[str],
        provider: StorageProvider,
        profile: Optional[StorageProfile],
    ) -> str:
        # Do not reuse entries from before range/version verification.
        payload = {
            "kind": "ref",
            "scope": profile_scope or target.profile or "__anonymous__",
            "profile": provider._location_identity(target, profile),
            "scheme": target.scheme,
            "location": target.location,
            "version": target.version,
            "digest": target.digest,
        }
        if target.scheme in ("s3", "r2", "b2", "gs", "http", "https") and not target.digest:
            # Older digest-free entries could contain mixed versions or truncated ranges.
            payload["range_validation"] = "whole-size-v2"
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def fetch(
        self,
        target: Union[StorageRef, MirrorSet],
        *,
        offline: bool = False,
        profile_scope: Optional[str] = None,
        max_bytes_this_attempt: Optional[int] = None,
    ) -> CacheResult:
        """Fetch ``target`` into the cache, supporting offline reuse and verified resume.

        ``max_bytes_this_attempt`` is an optional byte budget for a single fetch
        call (useful for bounded transfers or testing mid-download interruption
        followed by resume). Cold mirror sets do not support a shared transfer budget.
        """
        if isinstance(target, MirrorSet):
            key = self.cache_key_for(target, profile_scope=profile_scope)
        else:
            target = target.resolved()
            provider, profile = resolve_provider(target)
            key = self._ref_key(target, profile_scope, provider, profile)
        entry = _CacheEntry(self.root, key)
        with entry.locked():
            hit = entry.verified_hit(target.digest)
            if hit is not None:
                return hit
            if offline:
                primary = target.locations[0] if isinstance(target, MirrorSet) else target
                raise StorageNotFoundError(
                    f"Cold cache miss in offline mode for {redact_uri(primary.uri)} "
                    f"(key={key[:12]}): no network requests attempted."
                )

            if isinstance(target, MirrorSet) and max_bytes_this_attempt is not None:
                raise StorageUnsupportedError(
                    "Cannot enforce max_bytes_this_attempt across mirror attempts."
                )
            try:
                if isinstance(target, MirrorSet):
                    res = target.materialize(entry.part, overwrite=True)
                    result = CacheResult(
                        path=entry.path,
                        cache_key=key,
                        digest=target.digest,
                        size=entry.part.stat().st_size,
                        from_cache=False,
                        bytes_transferred=res.bytes_transferred,
                        source_uri=redact_uri(res.source_uri),
                        attempts=res.attempts,
                    )
                else:
                    result = self._fetch_ref(
                        entry, target, provider, profile, max_bytes_this_attempt
                    )
                return entry.commit(result)
            except StorageTransientError:
                # Only a checkpointed range can be used on the next attempt.
                if not entry.checkpoint.is_file():
                    entry.discard_partial()
                raise
            except Exception:
                entry.discard_partial()
                raise

    def _fetch_ref(
        self,
        entry: _CacheEntry,
        ref: StorageRef,
        provider: StorageProvider,
        profile: Optional[StorageProfile],
        budget: Optional[int],
    ) -> CacheResult:
        info = provider.stat(ref, profile=profile)
        source = replace(ref, version=ref.version or info.version, digest=ref.digest or info.digest)
        version = pinned_version(source.version)
        resumed = entry.resume_offset(version, info.size)
        # A whole-file fallback belongs to the transfer, never to each chunk.
        stream = provider._prefer_stream(profile)
        use_ranges = (
            budget is not None
            or resumed > 0
            or (version is not None and info.size is not None and not stream)
        )
        discarded = 0
        if use_ranges:
            try:
                self._download_ranges(entry, source, provider, profile, info.size, resumed, budget)
            except _RangeIgnored:
                if budget is not None or not stream:
                    raise
                # The server stopped supporting range reads during resume.
                discarded = entry.part.stat().st_size - resumed
                entry.discard_partial()
                resumed = 0
                use_ranges = False

        if use_ranges:
            digest = compute_sha256_file(entry.part)
            verify_digest_value("sha256:" + entry.hasher.hexdigest(), digest, label="cache staging")
        else:
            transfer = provider.materialize(source, entry.part, overwrite=True, profile=profile)
            digest = transfer.digest or compute_sha256_file(entry.part)
        size = entry.part.stat().st_size
        if info.size is not None and size != info.size:
            raise StorageIntegrityError(f"Wrong size for {redact_uri(ref.uri)}.")
        if source.digest is not None:
            verify_digest_value(source.digest, digest, label=redact_uri(ref.uri))
        return CacheResult(
            path=entry.path,
            cache_key=entry.key,
            digest=digest,
            size=size,
            from_cache=False,
            bytes_transferred=discarded + size - resumed,
            resumed_from_bytes=resumed,
            source_uri=redact_uri(ref.uri),
        )

    def _download_ranges(
        self,
        entry: _CacheEntry,
        source: StorageRef,
        provider: StorageProvider,
        profile: Optional[StorageProfile],
        size: Optional[int],
        start: int,
        budget: Optional[int],
    ) -> None:
        version = pinned_version(source.version)
        offset = start
        with entry.part.open("ab") as out:
            while size is None or offset < size:
                step = self.chunk_size if size is None else min(self.chunk_size, size - offset)
                if budget is not None:
                    remaining = budget - (offset - start)
                    if remaining <= 0:
                        raise StorageTransientError(
                            f"Download interrupted after {offset - start} bytes."
                        )
                    step = min(step, remaining)
                if offset and not version and not source.digest:
                    raise StorageUnsupportedError("Multiple ranges need a version or digest.")
                if isinstance(provider, HttpsStorageProvider):
                    reader = provider.open_read(
                        source,
                        offset=offset,
                        length=step,
                        profile=profile,
                        allow_full_fallback=False,
                        max_bytes=step if budget is not None else None,
                    )
                else:
                    reader = provider.open_read(source, offset=offset, length=step, profile=profile)
                with reader:
                    size = RangeReader.verified_size(reader, size)
                    chunk = reader.read(step + 1)
                if len(chunk) > step or (
                    size is not None and len(chunk) != min(step, size - offset)
                ):
                    raise StorageIntegrityError(f"Wrong range size for {redact_uri(source.uri)}.")
                if not chunk:
                    break
                out.write(chunk)
                entry.hasher.update(chunk)
                offset += len(chunk)
                if version:
                    out.flush()
                    entry.save_checkpoint(version, size, offset)

    def copy_to(
        self,
        target: Union[StorageRef, MirrorSet],
        dest: Path,
        *,
        offline: bool = False,
        overwrite: bool = False,
        profile_scope: Optional[str] = None,
    ) -> CacheResult:
        """Fetch into cache and copy atomically to ``dest``."""
        dest_path = Path(dest)
        if dest_path.exists() and not overwrite:
            raise StorageConflictError(
                f"Destination {dest_path} already exists (pass overwrite=True to replace)."
            )
        res = self.fetch(target, offline=offline, profile_scope=profile_scope)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest_path.parent, delete=False) as stage:
            tmp = Path(stage.name)
        try:
            shutil.copy2(res.path, tmp)
            commit_staged_file(tmp, dest_path, create=not overwrite)
        finally:
            tmp.unlink(missing_ok=True)
        return res
