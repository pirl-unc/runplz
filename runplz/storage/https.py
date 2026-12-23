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
from dataclasses import dataclass, field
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
    StorageProfile,
    StorageProvider,
    StorageRef,
    compute_sha256_file,
    parse_digest,
    redact_uri,
    verify_digest_value,
)

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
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


def _parse_content_range(header_val: Optional[str]) -> tuple[int, int, Optional[int]]:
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

    def _request_with_redirects(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        *,
        profile: Optional[StorageProfile],
    ) -> tuple[HttpStreamResponse, str]:
        opts = self._opts(profile)
        allow_http = self._allow_http or opts.get("allow_http") == "true"
        max_redir = int(opts.get("max_redirects", str(self._max_redirects)))
        timeout = float(opts.get("timeout_s", str(self._timeout_s)))

        cur_url = url
        cur_headers = dict(headers)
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
            return resp, cur_url
        raise StorageTransientError(f"Redirect loop for {redact_uri(url)}.")  # pragma: no cover

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        url = self._validate_url(ref, profile)
        headers = self._auth_headers(profile)
        resp, final_url = self._request_with_redirects("HEAD", url, headers, profile=profile)
        try:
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
                version=etag or last_mod,
                etag=etag,
                modified_at=last_mod,
                content_type=resp.header("Content-Type"),
                metadata=tuple(meta),
            )
        finally:
            resp.close()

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

        url = self._validate_url(ref, profile)
        opts = self._opts(profile)
        fallback_ok = (
            allow_full_fallback
            if allow_full_fallback is not None
            else (opts.get("allow_full_fallback") == "true")
        )
        headers = self._auth_headers(profile)
        ranged = offset > 0 or length is not None
        if ranged:
            if length is not None:
                headers["Range"] = f"bytes={offset}-{offset + length - 1}"
            else:
                headers["Range"] = f"bytes={offset}-"
            if if_range:
                headers["If-Range"] = if_range

        resp, final_url = self._request_with_redirects("GET", url, headers, profile=profile)
        try:
            if resp.status == 416:
                cr = resp.header("Content-Range") or ""
                m = _CONTENT_RANGE_UNSAT_RE.match(cr.strip())
                if m and offset >= int(m.group(1)):
                    return io.BytesIO(b"")
                raise StorageIntegrityError(
                    f"HTTP 416 Range Not Satisfiable ({cr!r}) for {redact_uri(final_url)}."
                )

            if ranged and resp.status == 200:
                if not fallback_ok:
                    raise StorageUnsupportedError(
                        f"Server ignored Range request and returned 200 OK for "
                        f"{redact_uri(final_url)} (aborted with 0 bytes consumed; pass "
                        "allow_full_fallback=True to explicitly authorize full download)."
                    )
                # Explicit full fallback: still enforce max_bytes if set
                full = self._read_bounded(
                    resp, expected_len=None, max_bytes=max_bytes, url=final_url
                )
                sliced = full[offset:] if length is None else full[offset : offset + length]
                return io.BytesIO(sliced)

            if ranged:
                if resp.status != 206:
                    _raise_for_http_status(resp.status, final_url)
                start, end, total = _parse_content_range(resp.header("Content-Range"))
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
                cap = min(expected, max_bytes) if max_bytes is not None else expected
                data = self._read_bounded(resp, expected_len=expected, max_bytes=cap, url=final_url)
                return io.BytesIO(data)

            if resp.status != 200:
                _raise_for_http_status(resp.status, final_url)
            raw_cl = resp.header("Content-Length")
            expected_cl = int(raw_cl) if raw_cl is not None and raw_cl.isdigit() else None
            data = self._read_bounded(
                resp, expected_len=expected_cl, max_bytes=max_bytes, url=final_url
            )
            return io.BytesIO(data)
        finally:
            resp.close()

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
                    # Peek 1 byte to detect server sending more than authorized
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
        url = self._validate_url(ref, profile)
        resp, final_url = self._request_with_redirects(
            "GET", url, self._auth_headers(profile), profile=profile
        )
        try:
            if resp.status != 200:
                _raise_for_http_status(resp.status, final_url)
            raw = resp.header("Content-Length")
            length = int(raw) if raw is not None and raw.isdigit() else None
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
        finally:
            resp.close()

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


class InputCache:
    """Explicit-root, profile-isolated, version-aware, resumable local cache."""

    def __init__(self, root: Union[str, Path], *, chunk_size: int = 65536) -> None:
        self.root = Path(root).resolve()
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
            primary = target.locations[0]
            scope = profile_scope or primary.profile or "__anonymous__"
            payload = {
                "kind": "mirror",
                "scope": scope,
                "digest": target.digest,
                "primary": redact_uri(primary.uri),
            }
        else:
            scope = profile_scope or target.profile or "__anonymous__"
            payload = {
                "kind": "ref",
                "scope": scope,
                "scheme": target.scheme,
                "location": target.location,
                "version": target.version,
                "digest": target.digest,
            }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _entry_paths(self, key: str) -> tuple[Path, Path, Path, Path, Path]:
        bucket_dir = self.root / key[:2]
        bucket_dir.mkdir(parents=True, exist_ok=True)
        final_path = bucket_dir / f"{key}.blob"
        meta_path = bucket_dir / f"{key}.meta.json"
        part_path = bucket_dir / f"{key}.part"
        part_meta_path = bucket_dir / f"{key}.part.meta.json"
        lock_path = bucket_dir / f"{key}.lock"
        return final_path, meta_path, part_path, part_meta_path, lock_path

    @contextmanager
    def _key_lock(self, lock_path: Path) -> Generator[None, None, None]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _read_verified_hit(
        self,
        final_path: Path,
        meta_path: Path,
        expected_digest: Optional[str],
    ) -> Optional[tuple[str, int, str]]:
        if not (final_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        recorded = meta.get("digest")
        if not isinstance(recorded, str):
            return None
        actual = compute_sha256_file(final_path)
        if actual != recorded:
            return None
        if expected_digest is not None and actual != expected_digest:
            return None
        return actual, final_path.stat().st_size, str(meta.get("source_uri") or "")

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
        followed by resume).
        """
        key = self.cache_key_for(target, profile_scope=profile_scope)
        final_path, meta_path, part_path, part_meta_path, lock_path = self._entry_paths(key)
        expected_digest = target.digest if isinstance(target, MirrorSet) else target.digest

        with self._key_lock(lock_path):
            hit = self._read_verified_hit(final_path, meta_path, expected_digest)
            if hit is not None:
                digest, size, src_uri = hit
                return CacheResult(
                    path=final_path,
                    cache_key=key,
                    digest=digest,
                    size=size,
                    from_cache=True,
                    bytes_transferred=0,
                    resumed_from_bytes=0,
                    source_uri=src_uri,
                )

            if offline:
                label = (
                    redact_uri(target.locations[0].uri)
                    if isinstance(target, MirrorSet)
                    else redact_uri(target.uri)
                )
                raise StorageNotFoundError(
                    f"Cold cache miss in offline mode for {label} (key={key[:12]}): "
                    "no network requests attempted."
                )

            if isinstance(target, MirrorSet):
                tmp_final = final_path.with_suffix(".tmp")
                try:
                    res = target.materialize(tmp_final, overwrite=True)
                    assert res.digest is not None
                    size = tmp_final.stat().st_size
                    self._commit_cache_entry(
                        tmp_final, final_path, meta_path, res.digest, size, res.source_uri
                    )
                    return CacheResult(
                        path=final_path,
                        cache_key=key,
                        digest=res.digest,
                        size=size,
                        from_cache=False,
                        bytes_transferred=res.bytes_transferred,
                        resumed_from_bytes=0,
                        source_uri=res.source_uri,
                        attempts=res.attempts,
                    )
                finally:
                    tmp_final.unlink(missing_ok=True)

            # Single StorageRef with validator-checked resumable download
            return self._fetch_resumable_ref(
                target,
                key=key,
                final_path=final_path,
                meta_path=meta_path,
                part_path=part_path,
                part_meta_path=part_meta_path,
                max_bytes_this_attempt=max_bytes_this_attempt,
            )

    def _commit_cache_entry(
        self,
        src_tmp: Path,
        final_path: Path,
        meta_path: Path,
        digest: str,
        size: int,
        source_uri: str,
    ) -> None:
        meta_tmp = meta_path.with_suffix(".meta.tmp")
        try:
            meta_tmp.write_text(
                json.dumps(
                    {
                        "digest": digest,
                        "size": size,
                        "source_uri": redact_uri(source_uri),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(src_tmp, final_path)
            os.replace(meta_tmp, meta_path)
        finally:
            meta_tmp.unlink(missing_ok=True)

    def _fetch_resumable_ref(
        self,
        ref: StorageRef,
        *,
        key: str,
        final_path: Path,
        meta_path: Path,
        part_path: Path,
        part_meta_path: Path,
        max_bytes_this_attempt: Optional[int],
    ) -> CacheResult:
        provider, profile = resolve_provider(ref)
        info = provider.stat(ref, profile=profile)
        validator = info.etag or info.version or info.modified_at or ""
        total_size = info.size

        resumed_from = 0
        if part_path.is_file() and part_meta_path.is_file():
            try:
                pmeta = json.loads(part_meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pmeta = {}
            prev_validator = pmeta.get("validator")
            if validator and prev_validator == validator:
                resumed_from = part_path.stat().st_size
                if total_size is not None and resumed_from > total_size:
                    resumed_from = 0
                    part_path.unlink(missing_ok=True)
            else:
                # Source validator changed -> invalidate stale partial file!
                part_path.unlink(missing_ok=True)
                part_meta_path.unlink(missing_ok=True)

        bytes_transferred = 0
        mode = "r+b" if resumed_from > 0 and part_path.is_file() else "wb"
        with part_path.open(mode) as out_f:
            if resumed_from > 0:
                out_f.seek(resumed_from)
            offset = resumed_from
            while True:
                if total_size is not None and offset >= total_size:
                    break
                step = self.chunk_size
                if total_size is not None:
                    step = min(step, total_size - offset)
                if max_bytes_this_attempt is not None:
                    rem_budget = max_bytes_this_attempt - bytes_transferred
                    if rem_budget <= 0:
                        out_f.flush()
                        part_meta_path.write_text(
                            json.dumps({"validator": validator, "bytes": offset}),
                            encoding="utf-8",
                        )
                        raise StorageTransientError(
                            f"Download interrupted after {bytes_transferred} bytes "
                            f"(partial saved at {offset} bytes for resume)."
                        )
                    step = min(step, rem_budget)
                if offset == 0 and total_size is None and max_bytes_this_attempt is None:
                    with provider.open_read(ref, profile=profile) as reader:
                        chunk = reader.read()
                    if chunk:
                        out_f.write(chunk)
                        offset += len(chunk)
                        bytes_transferred += len(chunk)
                    break
                with provider.open_read(ref, offset=offset, length=step, profile=profile) as reader:
                    chunk = reader.read()
                if not chunk:
                    break
                out_f.write(chunk)
                out_f.flush()
                offset += len(chunk)
                bytes_transferred += len(chunk)
                part_meta_path.write_text(
                    json.dumps({"validator": validator, "bytes": offset}),
                    encoding="utf-8",
                )

        actual_digest = compute_sha256_file(part_path)
        if ref.digest is not None:
            try:
                verify_digest_value(ref.digest, actual_digest, label=redact_uri(ref.uri))
            except StorageIntegrityError:
                part_path.unlink(missing_ok=True)
                part_meta_path.unlink(missing_ok=True)
                raise

        size = part_path.stat().st_size
        self._commit_cache_entry(part_path, final_path, meta_path, actual_digest, size, ref.uri)
        part_meta_path.unlink(missing_ok=True)
        return CacheResult(
            path=final_path,
            cache_key=key,
            digest=actual_digest,
            size=size,
            from_cache=False,
            bytes_transferred=bytes_transferred,
            resumed_from_bytes=resumed_from,
            source_uri=redact_uri(ref.uri),
        )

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
