"""Object-store profiles and stdlib drivers for S3, Cloudflare R2, Backblaze B2, and GCS.

Implements:
- Profile builders (:func:`s3_profile`, :func:`r2_profile`, :func:`b2_profile`,
  :func:`gcs_profile`) with isolated per-profile endpoints, signing regions,
  addressing modes, and host-resolved credentials (never mutating global env).
- Pure-stdlib AWS Signature Version 4 (:func:`sign_sigv4`) and
  :class:`S3CompatibleProvider` shared across Amazon S3, Cloudflare R2,
  Backblaze B2, and custom S3-compatible endpoints — zero mandatory third-party
  dependencies.
- :class:`GCSProvider` targeting the Google Cloud Storage JSON API with
  explicit anonymous access, generations, conditional writes, bounded reads,
  and native server-side copy.
- Explicit anonymous reads: private profiles never silently downgrade to
  unsigned requests, and secrets are never included in specs, logs, or errors.
"""

from __future__ import annotations

__all__ = [
    "HttpResponse",
    "urllib_transport",
    "urllib_stream_transport",
    "DEFAULT_MULTIPART_THRESHOLD_BYTES",
    "DEFAULT_MULTIPART_PART_SIZE_BYTES",
    "DEFAULT_MULTIPART_MAX_CONCURRENCY",
    "DEFAULT_STREAM_CHUNK_BYTES",
    "clear_metadata_credential_cache",
    "sign_sigv4",
    "s3_profile",
    "r2_profile",
    "b2_profile",
    "gcs_profile",
    "S3CompatibleProvider",
    "GCSProvider",
    "gcs_soft_delete_seconds",
]

import base64
import concurrent.futures
import contextvars
import hashlib
import hmac
import http.client
import io
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, Optional, Union

from runplz import telemetry
from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
)
from runplz.storage.local import write_stream_atomic
from runplz.storage.ranges import (
    DownloadStats,
    TransferBudget,
    check_cancelled,
    ordered_ranges,
    worker_budget,
)
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    RangeReader,
    StorageProfile,
    StorageProvider,
    StorageRef,
    compute_sha256_bytes,
    compute_sha256_file,
    parse_content_range,
    pinned_version,
    read_payload_bytes,
    redact_uri,
    verify_digest_value,
)

_HTTP_TIMEOUT_S = 60
_METADATA_TIMEOUT_S = 2
_METADATA_REFRESH_BUFFER_S = 300.0
DEFAULT_MULTIPART_THRESHOLD_BYTES = 64 * 1024 * 1024
DEFAULT_MULTIPART_PART_SIZE_BYTES = 16 * 1024 * 1024
DEFAULT_MULTIPART_MAX_CONCURRENCY = 4
DEFAULT_STREAM_CHUNK_BYTES = 256 * 1024
_S3_MAX_PARTS = 10_000
_PART_UPLOAD_RETRIES = 3
_EC2_IMDS_BASE = "http://169.254.169.254"
_ECS_CREDS_BASE = "http://169.254.170.2"
_GCE_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)
_GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
_R2_HOST_SUFFIX = ".r2.cloudflarestorage.com"
_TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_VALID_ADDRESSING_STYLES = ("virtual", "path")

_METADATA_CACHE_LOCK = threading.Lock()
_METADATA_CACHE: dict[str, tuple[float, Any]] = {}


def clear_metadata_credential_cache() -> None:
    """Clear cached cloud IAM metadata-server credentials (EC2/ECS/GCE)."""
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE.clear()


def _metadata_auth_enabled(metadata_transport: Optional[TransportFn]) -> bool:
    if metadata_transport is not None:
        return True
    return os.environ.get("RUNPLZ_DISABLE_METADATA_AUTH", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    )


def _parse_iso_expiry(raw: Optional[str], *, default_ttl_s: float = 900.0) -> float:
    now = time.time()
    if not raw or not isinstance(raw, str):
        return now + default_ttl_s
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ttl = dt.timestamp() - now
        if ttl <= 0:
            return now
        buffer_s = min(_METADATA_REFRESH_BUFFER_S, ttl / 2.0)
        return now + max(1.0, ttl - buffer_s)
    except ValueError:
        return now + default_ttl_s


def _is_safe_ecs_full_uri(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "https":
        return bool(parsed.hostname)
    if parsed.scheme == "http":
        return parsed.hostname in ("127.0.0.1", "localhost", "169.254.170.2", "::1")
    return False


def _resolve_aws_metadata_credentials(
    transport: TransportFn,
) -> Optional[tuple[str, str, Optional[str]]]:
    """Resolve AWS IAM credentials from ECS task metadata or EC2 IMDSv2/v1 (#232)."""
    now = time.time()
    rel_uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "").strip()
    full_uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI", "").strip()
    cache_key = f"aws:ecs:{rel_uri or full_uri}" if (rel_uri or full_uri) else "aws:ec2"

    with _METADATA_CACHE_LOCK:
        cached = _METADATA_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]

    creds_data: Optional[dict[str, Any]] = None
    try:
        if rel_uri or full_uri:
            url = f"{_ECS_CREDS_BASE}{rel_uri}" if rel_uri else full_uri
            if not rel_uri and not _is_safe_ecs_full_uri(url):
                return None
            headers: dict[str, str] = {}
            auth_tok = os.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN", "").strip()
            if auth_tok:
                headers["Authorization"] = auth_tok
            resp = transport("GET", url, headers, None, _METADATA_TIMEOUT_S)
            if resp.status == 200:
                creds_data = json.loads(resp.body.decode("utf-8"))
        else:
            imds_headers: dict[str, str] = {}
            tok_resp = transport(
                "PUT",
                f"{_EC2_IMDS_BASE}/latest/api/token",
                {"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
                None,
                _METADATA_TIMEOUT_S,
            )
            if tok_resp.status == 200 and tok_resp.body:
                imds_headers["X-aws-ec2-metadata-token"] = tok_resp.body.decode("utf-8").strip()
            elif tok_resp.status not in (403, 404, 405):
                return None
            roles_resp = transport(
                "GET",
                f"{_EC2_IMDS_BASE}/latest/meta-data/iam/security-credentials/",
                imds_headers,
                None,
                _METADATA_TIMEOUT_S,
            )
            if roles_resp.status != 200:
                return None
            role_lines = [
                ln.strip() for ln in roles_resp.body.decode("utf-8").splitlines() if ln.strip()
            ]
            if not role_lines:
                return None
            role = urllib.parse.quote(role_lines[0], safe="")
            cred_resp = transport(
                "GET",
                f"{_EC2_IMDS_BASE}/latest/meta-data/iam/security-credentials/{role}",
                imds_headers,
                None,
                _METADATA_TIMEOUT_S,
            )
            if cred_resp.status == 200:
                creds_data = json.loads(cred_resp.body.decode("utf-8"))
    except Exception:
        return None

    if not isinstance(creds_data, dict):
        return None
    ak = str(creds_data.get("AccessKeyId") or "").strip()
    sk = str(creds_data.get("SecretAccessKey") or "").strip()
    tok = str(creds_data.get("Token") or "").strip() or None
    if not (ak and sk):
        return None
    creds = (ak, sk, tok)
    expires_at = _parse_iso_expiry(creds_data.get("Expiration"))
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE[cache_key] = (expires_at, creds)
    return creds


def _resolve_gcs_metadata_token(transport: TransportFn) -> Optional[str]:
    """Resolve a GCE metadata-server OAuth2 bearer token with TTL caching (#232)."""
    now = time.time()
    cache_key = "gcs:gce"
    with _METADATA_CACHE_LOCK:
        cached = _METADATA_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]
    try:
        resp = transport(
            "GET",
            _GCE_METADATA_TOKEN_URL,
            {"Metadata-Flavor": "Google"},
            None,
            _METADATA_TIMEOUT_S,
        )
        if resp.status != 200:
            return None
        data = json.loads(resp.body.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    token = str(data.get("access_token") or "").strip()
    if not token:
        return None
    ttl = float(data.get("expires_in") or 900.0)
    buffer_s = min(_METADATA_REFRESH_BUFFER_S, ttl / 2.0)
    expires_at = now + max(1.0, ttl - buffer_s)
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE[cache_key] = (expires_at, token)
    return token


@dataclass(frozen=True)
class HttpResponse:
    """Minimal HTTP response returned by a pluggable transport."""

    status: int
    headers: dict[str, str]
    body: bytes

    def header(self, name: str) -> Optional[str]:
        target = name.lower()
        for k, v in self.headers.items():
            if k.lower() == target:
                return v
        return None


TransportFn = Callable[[str, str, dict[str, str], Optional[bytes], int], HttpResponse]
StreamTransportFn = Callable[
    [str, str, dict[str, str], int],
    tuple[int, dict[str, str], Iterator[bytes]],
]


_TRANSPORT_RETRY_WAITS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
_IDEMPOTENT_HTTP_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE"})


def _is_retryable_transport_error(exc: BaseException, method: str) -> bool:
    """Return True when a stdlib transport error is safe to retry with backoff (#355)."""
    if method.upper() in _IDEMPOTENT_HTTP_METHODS:
        return True
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, (socket.gaierror, ConnectionRefusedError))


def _urlopen_with_retry(
    req: urllib.request.Request,
    *,
    method: str,
    timeout: int,
    waits: Optional[tuple[float, ...]] = None,
    sleep: Optional[Callable[[float], None]] = None,
):
    """Open a urllib request with bounded exponential backoff on transient DNS/socket faults."""
    schedule = waits if waits is not None else _TRANSPORT_RETRY_WAITS
    nap = sleep or time.sleep
    last_exc: Optional[BaseException] = None
    for idx, delay in enumerate(schedule):
        if delay > 0:
            nap(delay)
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_exc = exc
            if idx + 1 >= len(schedule) or not _is_retryable_transport_error(exc, method):
                raise
    assert last_exc is not None  # pragma: no cover
    raise last_exc


def urllib_stream_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    timeout: int = _HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, str], Iterator[bytes]]:
    """Streaming stdlib HTTP transport yielding bounded chunks (O(chunk_size) RAM)."""
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        resp = _urlopen_with_retry(req, method=method, timeout=timeout)
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        with exc:
            body = exc.read(DEFAULT_STREAM_CHUNK_BYTES)
        return int(exc.code), resp_headers, iter((body,) if body else ())
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise StorageTransientError(
            f"HTTP {method} {redact_uri(url)} transport failure: {exc}"
        ) from exc

    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
    status = int(resp.status)

    def _chunks() -> Iterator[bytes]:
        try:
            # Prime the finally block so rejecting headers before the first
            # body read can still close the response immediately.
            yield b""
            while True:
                chunk = resp.read(DEFAULT_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
                del chunk
        finally:
            resp.close()

    chunks = _chunks()
    next(chunks)
    return status, resp_headers, chunks


def urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: Optional[bytes],
    timeout: int = _HTTP_TIMEOUT_S,
) -> HttpResponse:
    """Default stdlib HTTP transport used when no fake transport is injected."""
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    byte_range = req.get_header("Range") if method == "GET" else None
    try:
        with _urlopen_with_retry(req, method=method, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            status = int(resp.status)
            if byte_range:
                # A server may ignore Range and send the entire object. Let the
                # provider classify the status without consuming that body.
                if status != 206:
                    return HttpResponse(status, resp_headers, b"")
                start, _, end = byte_range.removeprefix("bytes=").partition("-")
                if end:
                    limit = int(end) - int(start) + 1
                    return HttpResponse(status, resp_headers, resp.read(limit))
            return HttpResponse(status, resp_headers, resp.read())
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        with exc:
            return HttpResponse(int(exc.code), resp_headers, b"" if byte_range else exc.read())
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise StorageTransientError(
            f"HTTP {method} {redact_uri(url)} transport failure: {exc}"
        ) from exc


def _raise_for_http_status(resp: HttpResponse, *, method: str, url: str) -> None:
    if 200 <= resp.status < 300:
        return
    safe_url = redact_uri(url)
    snippet = resp.body.decode("utf-8", errors="replace").strip()[:200]
    if resp.status == 404:
        raise StorageNotFoundError(f"Object not found ({method} {safe_url}): HTTP 404")
    if resp.status in (401, 403):
        raise StoragePermissionError(f"Access denied ({method} {safe_url}): HTTP {resp.status}")
    if resp.status in (409, 412):
        raise StorageConflictError(
            f"Precondition or version conflict ({method} {safe_url}): HTTP {resp.status}"
        )
    if resp.status == 416:
        raise StorageConfigError(
            f"Requested byte range not satisfiable ({method} {safe_url}): HTTP 416"
        )
    if resp.status == 501:
        raise StorageUnsupportedError(
            f"Operation not supported by remote store ({method} {safe_url}): HTTP 501"
        )
    if resp.status in _TRANSIENT_STATUSES:
        raise StorageTransientError(
            f"Transient store error ({method} {safe_url}): HTTP {resp.status}"
        )
    raise StorageConfigError(
        f"Unexpected store error ({method} {safe_url}): HTTP {resp.status} {snippet}"
    )


# ---------------------------------------------------------------------------
# AWS Signature Version 4 (pure stdlib)
# ---------------------------------------------------------------------------


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_sigv4(
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    payload_sha256: str,
    access_key: str,
    secret_key: str,
    region: str,
    service: str = "s3",
    session_token: Optional[str] = None,
    now: Optional[datetime] = None,
) -> dict[str, str]:
    """Return a new header dict signed with AWS Signature Version 4."""
    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = ts.strftime("%Y%m%d")

    parsed = urllib.parse.urlsplit(url)
    host = parsed.netloc
    canonical_uri = urllib.parse.quote(urllib.parse.unquote(parsed.path or "/"), safe="/-_.~")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_pairs.sort()
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}"
        for k, v in query_pairs
    )

    signed_in = {k.lower(): v.strip() for k, v in headers.items()}
    signed_in["host"] = host
    signed_in["x-amz-date"] = amz_date
    signed_in["x-amz-content-sha256"] = payload_sha256
    if session_token:
        signed_in["x-amz-security-token"] = session_token

    sorted_keys = sorted(signed_in)
    canonical_headers = "".join(f"{k}:{signed_in[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_sha256,
        ]
    )

    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    k_date = _hmac_sha256(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out = dict(headers)
    out["Host"] = host
    out["x-amz-date"] = amz_date
    out["x-amz-content-sha256"] = payload_sha256
    if session_token:
        out["x-amz-security-token"] = session_token
    out["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return out


# ---------------------------------------------------------------------------
# Profile builder helpers
# ---------------------------------------------------------------------------


def _profile_transfer_options(
    *,
    engine: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> tuple[tuple[str, str], ...]:
    opts: list[tuple[str, str]] = []
    if engine is not None:
        from runplz.storage.obstore_bridge import VALID_STORAGE_ENGINES

        norm_engine = engine.strip().lower() if isinstance(engine, str) else ""
        if norm_engine not in VALID_STORAGE_ENGINES:
            raise StorageConfigError(
                f"engine must be one of {VALID_STORAGE_ENGINES}; got {engine!r}."
            )
        opts.append(("engine", norm_engine))
    if max_concurrency is not None:
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise StorageConfigError(
                f"max_concurrency must be a positive int; got {max_concurrency!r}."
            )
        opts.append(("max_concurrency", str(max_concurrency)))
    return tuple(opts)


def _coalesce_endpoint(
    endpoint: Optional[str],
    endpoint_url: Optional[str],
    *,
    label: str,
) -> Optional[str]:
    ep = endpoint.strip().rstrip("/") if isinstance(endpoint, str) and endpoint.strip() else None
    ep_url = (
        endpoint_url.strip().rstrip("/")
        if isinstance(endpoint_url, str) and endpoint_url.strip()
        else None
    )
    if endpoint is not None and ep is None:
        raise StorageConfigError(f"{label}: endpoint must be a non-empty URL string.")
    if endpoint_url is not None and ep_url is None:
        raise StorageConfigError(f"{label}: endpoint_url must be a non-empty URL string.")
    if ep and ep_url and ep != ep_url:
        raise StorageConfigError(
            f"{label}: conflicting endpoint={ep!r} and endpoint_url={ep_url!r}."
        )
    chosen = ep or ep_url
    if chosen is not None:
        parsed = urllib.parse.urlsplit(chosen)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise StorageConfigError(
                f"{label}: endpoint must be an http(s):// URL; got {chosen!r}."
            )
    return chosen


def s3_profile(
    name: str,
    *,
    region: Optional[str] = None,
    zone: Optional[str] = None,
    endpoint: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    anonymous: bool = False,
    addressing_style: Optional[str] = None,
    credentials_env_prefix: Optional[str] = None,
    engine: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> StorageProfile:
    """Create an Amazon S3 or custom S3-compatible :class:`StorageProfile`.

    The transport defaults to us-east-1 for signing. Only an explicit region
    establishes location for transfer policy.
    """
    resolved_endpoint = _coalesce_endpoint(endpoint, endpoint_url, label="s3_profile()")
    resolved_style = (
        addressing_style
        if addressing_style is not None
        else ("path" if resolved_endpoint else "virtual")
    )
    if resolved_style not in _VALID_ADDRESSING_STYLES:
        raise StorageConfigError(
            f"addressing_style must be one of {_VALID_ADDRESSING_STYLES}; got {resolved_style!r}."
        )
    return StorageProfile(
        name=name,
        provider="s3",
        scheme="s3",
        endpoint=resolved_endpoint,
        region=region,
        zone=zone,
        anonymous=anonymous,
        addressing_style=resolved_style,
        credentials_env_prefix=credentials_env_prefix,
        options=_profile_transfer_options(engine=engine, max_concurrency=max_concurrency),
    )


def r2_profile(
    name: str,
    *,
    account_id: Optional[str] = None,
    endpoint: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    anonymous: bool = False,
    credentials_env_prefix: str = "R2_",
    engine: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> StorageProfile:
    """Create a Cloudflare R2 :class:`StorageProfile` (S3-compatible, zero egress)."""
    acct = account_id.strip() if isinstance(account_id, str) else ""
    explicit_endpoint = _coalesce_endpoint(endpoint, endpoint_url, label="r2_profile()")
    if not acct and explicit_endpoint:
        host = (urllib.parse.urlsplit(explicit_endpoint).hostname or "").lower()
        if host.endswith(_R2_HOST_SUFFIX):
            candidate = host[: -len(_R2_HOST_SUFFIX)].strip(".")
            if candidate and "." not in candidate:
                acct = candidate
    if not acct and not explicit_endpoint:
        raise StorageConfigError(
            "r2_profile() requires either account_id=... or endpoint_url=... ."
        )
    resolved_endpoint = explicit_endpoint or f"https://{acct}{_R2_HOST_SUFFIX}"
    return StorageProfile(
        name=name,
        provider="r2",
        scheme="r2",
        endpoint=resolved_endpoint,
        account_id=acct or None,
        region="auto",
        anonymous=anonymous,
        addressing_style="path",
        credentials_env_prefix=credentials_env_prefix,
        options=_profile_transfer_options(engine=engine, max_concurrency=max_concurrency),
    )


def b2_profile(
    name: str,
    *,
    region: str,
    endpoint: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    anonymous: bool = False,
    credentials_env_prefix: str = "B2_",
    engine: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> StorageProfile:
    """Create a Backblaze B2 S3-compatible :class:`StorageProfile`."""
    reg = region.strip() if isinstance(region, str) else ""
    if not reg:
        raise StorageConfigError("b2_profile() requires a non-empty region (e.g. 'us-west-004').")
    explicit_endpoint = _coalesce_endpoint(endpoint, endpoint_url, label="b2_profile()")
    resolved_endpoint = explicit_endpoint or f"https://s3.{reg}.backblazeb2.com"
    return StorageProfile(
        name=name,
        provider="b2",
        scheme="b2",
        endpoint=resolved_endpoint,
        region=reg,
        anonymous=anonymous,
        addressing_style="path",
        credentials_env_prefix=credentials_env_prefix,
        options=_profile_transfer_options(engine=engine, max_concurrency=max_concurrency),
    )


def gcs_profile(
    name: str,
    *,
    region: Optional[str] = None,
    zone: Optional[str] = None,
    project: Optional[str] = None,
    endpoint: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    anonymous: bool = False,
    credentials_env_prefix: Optional[str] = None,
    engine: Optional[str] = None,
    max_concurrency: Optional[int] = None,
) -> StorageProfile:
    """Create a Google Cloud Storage :class:`StorageProfile`."""
    explicit_endpoint = _coalesce_endpoint(endpoint, endpoint_url, label="gcs_profile()")
    return StorageProfile(
        name=name,
        provider="gcs",
        scheme="gs",
        region=region,
        zone=zone,
        endpoint=explicit_endpoint or "https://storage.googleapis.com",
        project=project,
        anonymous=anonymous,
        credentials_env_prefix=credentials_env_prefix,
        options=_profile_transfer_options(engine=engine, max_concurrency=max_concurrency),
    )


# ---------------------------------------------------------------------------
# Shared S3-compatible driver (S3, Cloudflare R2, Backblaze B2)
# ---------------------------------------------------------------------------


def _canonical_endpoint(endpoint: str) -> str:
    parts = urllib.parse.urlsplit(endpoint)
    host = parts.netloc.lower()
    if (parts.scheme, parts.port) in {("https", 443), ("http", 80)}:
        host = host.rsplit(":", 1)[0]
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path.rstrip("/"), "", ""))


def _split_bucket_key(ref: StorageRef) -> tuple[str, str]:
    loc = ref.location.lstrip("/")
    bucket, _, key = loc.partition("/")
    if not bucket:
        raise StorageConfigError(f"StorageRef {ref.uri} is missing a bucket name.")
    return bucket, key


def _iter_reader_chunks(
    reader: BinaryIO, chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES
) -> Iterator[bytes]:
    while True:
        chunk = reader.read(chunk_size)
        if not chunk:
            break
        yield chunk


def _inspect_upload_source(
    data: Union[bytes, bytearray, Path, BinaryIO],
) -> tuple[int, str, Callable[[], BinaryIO], bool]:
    """Return ``(size, sha256_digest, open_reader, owns_reader)`` without buffering files in RAM."""
    if isinstance(data, Path):
        size = data.stat().st_size
        digest = compute_sha256_file(data)
        return size, digest, lambda: data.open("rb"), True
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        return len(raw), compute_sha256_bytes(raw), lambda: io.BytesIO(raw), True
    seekable = False
    try:
        seekable = bool(data.seekable())
    except Exception:
        seekable = False
    if seekable:
        start_pos = data.tell()
        hasher = hashlib.sha256()
        total = 0
        while True:
            chunk = data.read(DEFAULT_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
        data.seek(start_pos)
        return total, f"sha256:{hasher.hexdigest()}", lambda: data, False
    raw = read_payload_bytes(data)
    return len(raw), compute_sha256_bytes(raw), lambda: io.BytesIO(raw), True


def _verified_blocks(reader: BinaryIO, size: int, digest: str, block_size: int) -> Iterator[bytes]:
    """Hash each submitted block once, in order, before retries or parallel dispatch."""
    hasher = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = bytes(reader.read(min(block_size, remaining)))
        if not chunk or len(chunk) > remaining:
            raise StorageIntegrityError("Source size changed during upload.")
        hasher.update(chunk)
        remaining -= len(chunk)
        if remaining:
            yield chunk
    # Check the last block before yielding it. Some uploads commit with that block.
    if reader.read(1):
        raise StorageIntegrityError("Source grew during upload.")
    verify_digest_value(digest, "sha256:" + hasher.hexdigest(), label="upload source")
    if size:
        yield chunk


def _upload_payload(
    open_reader: Callable[[], BinaryIO], owns_reader: bool, size: int, digest: str
) -> bytes:
    reader = open_reader()
    try:
        return b"".join(_verified_blocks(reader, size, digest, size))
    finally:
        if owns_reader:
            reader.close()


def _effective_part_size(total_size: int, part_size: int) -> int:
    min_for_limit = (total_size + _S3_MAX_PARTS - 1) // _S3_MAX_PARTS
    return max(part_size, min_for_limit)


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _resolve_s3_credentials(
    scheme: str,
    profile: Optional[StorageProfile],
    *,
    metadata_transport: Optional[TransportFn] = None,
) -> Optional[tuple[str, str, Optional[str]]]:
    """Resolve host credentials without mutating ambient env.

    Checks static environment variables first, then AWS ECS/EC2 IAM metadata
    when targeting default ``s3://`` without a custom non-AWS env prefix.
    Returns ``None`` ONLY when ``profile.anonymous`` is explicitly True.
    Private profiles with missing credentials raise :class:`StoragePermissionError`
    so private requests never silently downgrade to anonymous.
    """
    if profile is not None and profile.anonymous:
        return None

    prefixes: list[str] = []
    if profile is not None and profile.credentials_env_prefix:
        prefixes.append(profile.credentials_env_prefix)
    elif scheme == "r2":
        prefixes.extend(["R2_", "AWS_"])
    elif scheme == "b2":
        prefixes.extend(["B2_", "AWS_"])
    else:
        prefixes.append("AWS_")

    for prefix in prefixes:
        ak = os.environ.get(f"{prefix}ACCESS_KEY_ID", "").strip()
        sk = os.environ.get(f"{prefix}SECRET_ACCESS_KEY", "").strip()
        tok = os.environ.get(f"{prefix}SESSION_TOKEN", "").strip() or None
        if ak and sk:
            return ak, sk, tok

    allow_aws_metadata = (
        scheme == "s3"
        and (profile is None or profile.credentials_env_prefix in (None, "AWS_"))
        and _metadata_auth_enabled(metadata_transport)
    )
    if allow_aws_metadata:
        meta_creds = _resolve_aws_metadata_credentials(metadata_transport or urllib_transport)
        if meta_creds is not None:
            return meta_creds

    hint = ", ".join(f"{p}ACCESS_KEY_ID/{p}SECRET_ACCESS_KEY" for p in prefixes)
    label = f"profile {profile.name!r}" if profile else f"scheme {scheme!r}"
    raise StoragePermissionError(
        f"No credentials found for private {label} (checked {hint}"
        + (", AWS IAM metadata" if allow_aws_metadata else "")
        + "). Private profiles never silently retry anonymously; set credentials on the executing "
        "host or register an explicit anonymous=True profile for public objects."
    )


def _extract_sha256_from_headers(resp: HttpResponse) -> Optional[str]:
    meta_sha = resp.header("x-amz-meta-runplz-sha256")
    if meta_sha:
        return meta_sha if meta_sha.startswith("sha256:") else f"sha256:{meta_sha}"
    cs = resp.header("x-amz-checksum-sha256")
    if cs:
        try:
            raw = base64.b64decode(cs)
            if len(raw) == 32:
                return f"sha256:{raw.hex()}"
        except Exception:
            pass
    return None


def _s3_result_etag(resp: HttpResponse, operation: str, url: str) -> str:
    """CompleteMultipartUpload and CopyObject may return an XML error with HTTP 200."""
    method = "POST" if operation == "CompleteMultipartUpload" else "PUT"
    _raise_for_http_status(resp, method=method, url=url)
    etag = resp.header("etag")
    if resp.body.strip():
        try:
            result = ET.fromstring(resp.body.lstrip())
        except ET.ParseError as exc:
            raise StorageIntegrityError(f"Malformed {operation} response.") from exc
        if result.tag.split("}")[-1] != operation + "Result":
            code = result.findtext("{*}Code") or "unexpected result"
            raise StorageIntegrityError(f"{operation} failed for {redact_uri(url)} ({code}).")
        etag = result.findtext("{*}ETag") or etag
    # Some compatible services return the ETag in a header only.
    value = (etag or "").strip().strip('"')
    if not value:
        raise StorageIntegrityError(f"Missing {operation} ETag for {redact_uri(url)}.")
    return value


def _response_version(resp: HttpResponse, ref: StorageRef) -> Optional[str]:
    actual = resp.header("x-goog-generation" if ref.scheme == "gs" else "x-amz-version-id")
    if ref.version is not None and actual is not None and actual != ref.version:
        raise StorageConflictError(
            f"Version mismatch for {ref.uri}: expected {ref.version!r}, got {actual!r}."
        )
    return actual


def _response_size(resp: HttpResponse, url: str) -> Optional[int]:
    length = resp.header("Content-Length")
    if length is None:
        return None
    if not length.isascii() or not length.isdecimal():
        raise StorageIntegrityError(f"Invalid Content-Length for {redact_uri(url)}.")
    return int(length)


def _whole_object_size(resp: HttpResponse, url: str, ref: StorageRef) -> Optional[int]:
    """Reject partial responses and provide the byte count required for commit."""
    _raise_for_http_status(resp, method="GET", url=url)
    if resp.status != 200 or resp.header("Content-Range") is not None:
        raise StorageIntegrityError(f"Expected a whole object for {redact_uri(url)}.")
    _response_version(resp, ref)
    return _response_size(resp, url)


def _validate_range_response(
    resp: HttpResponse, *, offset: int, length: Optional[int], url: str
) -> RangeReader:
    if resp.status == 200:
        raise StorageUnsupportedError(
            f"Remote store ignored byte Range request and returned HTTP 200 for {redact_uri(url)}."
        )
    if resp.status != 206:
        _raise_for_http_status(resp, method="GET", url=url)
        raise StorageIntegrityError(f"Expected a 206 range response for {redact_uri(url)}.")
    count = len(resp.body)
    if length is not None and count > length:
        raise StorageIntegrityError(
            f"Range response returned {count} bytes, exceeding requested length {length}."
        )
    start, end, total = parse_content_range(resp.header("content-range"))
    if start != offset:
        raise StorageIntegrityError(f"Range response started at byte {start}, expected {offset}.")
    if count != end - start + 1:
        raise StorageIntegrityError(
            f"Range response length {count} did not match Content-Range span."
        )
    if _response_size(resp, url) not in (None, count):
        raise StorageIntegrityError("Range response did not match Content-Length.")
    if count != length and end + 1 != total:
        raise StorageIntegrityError("Range response ended before the requested boundary.")
    return RangeReader(resp.body, total)


def _object_reader(
    resp: HttpResponse, ref: StorageRef, url: str, offset: int, length: Optional[int]
) -> BinaryIO:
    if offset or length is not None:
        _response_version(resp, ref)
        return _validate_range_response(resp, offset=offset, length=length, url=url)
    size = _whole_object_size(resp, url, ref)
    data = resp.body
    if size is not None and len(data) != size:
        raise StorageIntegrityError(f"Wrong response length for {redact_uri(url)}.")
    return io.BytesIO(data)


class S3CompatibleProvider(StorageProvider):
    """Shared S3-compatible provider serving Amazon S3, Cloudflare R2, and Backblaze B2."""

    def __init__(
        self,
        *,
        name: str = "s3",
        schemes: tuple[str, ...] = ("s3",),
        transport: Optional[TransportFn] = None,
        stream_transport: Optional[StreamTransportFn] = None,
        metadata_transport: Optional[TransportFn] = None,
        capabilities: Optional[ProviderCapabilities] = None,
        multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD_BYTES,
        multipart_part_size: int = DEFAULT_MULTIPART_PART_SIZE_BYTES,
        multipart_max_concurrency: int = DEFAULT_MULTIPART_MAX_CONCURRENCY,
        obstore_module: Any = None,
    ):
        self.name = name
        self.schemes = schemes
        self._has_custom_transport = transport is not None or stream_transport is not None
        self._transport = transport or urllib_transport
        self._stream_transport = stream_transport or (
            urllib_stream_transport if transport is None else None
        )
        self._metadata_transport = metadata_transport
        self._caps = capabilities or self._default_caps(name)
        self._multipart_threshold = max(1, int(multipart_threshold))
        self._multipart_part_size = max(1, int(multipart_part_size))
        self._multipart_max_concurrency = max(1, int(multipart_max_concurrency))
        self._obstore_module = obstore_module

    def _effective_concurrency(self, profile: Optional[StorageProfile]) -> int:
        if profile is not None:
            opts = dict(profile.options)
            if "max_concurrency" in opts:
                raw = opts["max_concurrency"]
                try:
                    val = int(raw)
                except (TypeError, ValueError) as exc:
                    raise StorageConfigError(
                        f"max_concurrency must be a positive int; got {raw!r}."
                    ) from exc
                if val < 1:
                    raise StorageConfigError(
                        f"max_concurrency must be a positive int; got {raw!r}."
                    )
                return val
        return self._multipart_max_concurrency

    def _maybe_obstore(self, ref: StorageRef, profile: Optional[StorageProfile]):
        from runplz.storage.obstore_bridge import (
            build_s3_obstore_adapter,
            resolve_storage_engine,
        )

        engine = resolve_storage_engine(
            profile,
            has_custom_transport=self._has_custom_transport,
            obstore_module=self._obstore_module,
        )
        if engine != "obstore":
            return None
        bucket, _ = _split_bucket_key(ref)
        endpoint, region, style = self._endpoint_and_region(ref, profile)
        anonymous = bool(profile is not None and profile.anonymous)
        creds = (
            None
            if anonymous
            else _resolve_s3_credentials(
                ref.scheme, profile, metadata_transport=self._metadata_transport
            )
        )
        return build_s3_obstore_adapter(
            ref,
            profile,
            bucket=bucket,
            provider_name=self.name,
            endpoint=endpoint,
            region=region,
            addressing_style=style,
            creds=creds,
            anonymous=anonymous,
            obstore_module=self._obstore_module,
        )

    @staticmethod
    def _default_caps(name: str) -> ProviderCapabilities:
        if name == "r2":
            return ProviderCapabilities(
                read=True,
                write=True,
                stat=True,
                list=True,
                range_read=True,
                mount=True,
                remote_copy=True,
                conditional_write=True,
                resume=False,
                versioning=False,
                checksums=("sha256", "md5"),
            )
        if name == "b2":
            return ProviderCapabilities(
                read=True,
                write=True,
                stat=True,
                list=True,
                range_read=True,
                mount=False,
                remote_copy=True,
                conditional_write=False,
                resume=False,
                versioning=True,
                checksums=("sha256", "md5"),
            )
        return ProviderCapabilities(
            read=True,
            write=True,
            stat=True,
            list=True,
            range_read=True,
            mount=True,
            remote_copy=True,
            conditional_write=True,
            resume=False,
            versioning=True,
            checksums=("sha256", "md5"),
        )

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        return self._caps

    def _endpoint_and_region(
        self, ref: StorageRef, profile: Optional[StorageProfile]
    ) -> tuple[str, str, str]:
        scheme = ref.scheme
        if profile is not None:
            region = profile.region or ("auto" if scheme == "r2" else "us-east-1")
            style = profile.addressing_style or ("path" if profile.endpoint else "virtual")
            if profile.endpoint:
                return profile.endpoint.rstrip("/"), region, style
            return f"https://s3.{region}.amazonaws.com", region, style

        endpoint = self._custom_endpoint(scheme, profile)
        if scheme == "r2":
            if not endpoint:
                raise StorageConfigError(
                    "r2:// requires a named r2_profile(...), R2_ENDPOINT_URL, "
                    "CLOUDFLARE_ACCOUNT_ID, or R2_ACCOUNT_ID in the environment."
                )
            return endpoint, "auto", "path"
        if scheme == "b2":
            if not endpoint:
                raise StorageConfigError(
                    "b2:// requires either a named b2_profile(region=...) or B2_REGION."
                )
            return endpoint, os.environ["B2_REGION"].strip(), "path"
        region = (
            os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        ).strip()
        if endpoint:
            return endpoint, region, "path"
        return f"https://s3.{region}.amazonaws.com", region, "virtual"

    @staticmethod
    def _custom_endpoint(scheme, profile):
        from runplz.storage.runtime import resolve_object_store_endpoint

        # An explicit AWS profile does not inherit unrelated endpoint overrides.
        return profile.endpoint if profile else resolve_object_store_endpoint(scheme)

    def _location_identity(self, ref, profile):
        if profile is not None:
            return super()._location_identity(ref, profile)
        _, endpoint = self.publication_namespace(ref)
        return compute_sha256_bytes(endpoint.encode())

    def publication_namespace(self, ref, *, profile=None):
        endpoint, _, _ = self._endpoint_and_region(ref, profile)
        return "s3", _canonical_endpoint(endpoint)

    def supports_version_delete(self, profile=None):
        # A custom S3-compatible endpoint may ignore versionId entirely.
        return self.name == "s3" and not self._custom_endpoint("s3", profile)

    def delete_version(self, ref, *, profile=None):
        version = pinned_version(ref.version)
        if not self.supports_version_delete(profile) or version is None:
            raise StorageUnsupportedError("An immutable AWS S3 version is required")
        url, region = self._object_url(ref, profile, query={"versionId": version})
        response = self._request("DELETE", url, scheme=ref.scheme, region=region, profile=profile)
        _raise_for_http_status(response, method="DELETE", url=url)

    def _object_url(
        self,
        ref: StorageRef,
        profile: Optional[StorageProfile],
        *,
        query: Optional[dict[str, str]] = None,
        bucket_only: bool = False,
    ) -> tuple[str, str]:
        bucket, key = _split_bucket_key(ref)
        endpoint, region, style = self._endpoint_and_region(ref, profile)
        parsed = urllib.parse.urlsplit(endpoint)
        encoded_key = urllib.parse.quote(key, safe="/-_.~")
        if style == "virtual" and not parsed.path.strip("/"):
            host = f"{bucket}.{parsed.netloc}"
            path = "/" if bucket_only else f"/{encoded_key}"
        else:
            host = parsed.netloc
            base_path = parsed.path.rstrip("/")
            path = f"{base_path}/{bucket}" if bucket_only else f"{base_path}/{bucket}/{encoded_key}"
        qstr = urllib.parse.urlencode(sorted(query.items())) if query else ""
        url = urllib.parse.urlunsplit((parsed.scheme, host, path, qstr, ""))
        return url, region

    def _signed_headers(
        self,
        method: str,
        url: str,
        *,
        scheme: str,
        region: str,
        profile: Optional[StorageProfile],
        headers: Optional[dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> dict[str, str]:
        req_headers = dict(headers or {})
        creds = _resolve_s3_credentials(
            scheme, profile, metadata_transport=self._metadata_transport
        )
        if creds is not None:
            ak, sk, tok = creds
            payload_hash = hashlib.sha256(body or b"").hexdigest()
            req_headers = sign_sigv4(
                method=method,
                url=url,
                headers=req_headers,
                payload_sha256=payload_hash,
                access_key=ak,
                secret_key=sk,
                region=region,
                service="s3",
                session_token=tok,
            )
        return req_headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        scheme: str,
        region: str,
        profile: Optional[StorageProfile],
        headers: Optional[dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> HttpResponse:
        req_headers = self._signed_headers(
            method, url, scheme=scheme, region=region, profile=profile, headers=headers, body=body
        )
        return self._transport(method, url, req_headers, body, _HTTP_TIMEOUT_S)

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        if not ref.version:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                _, key = _split_bucket_key(ref)
                return adapter.stat(ref, key)
        query = {"versionId": ref.version} if ref.version else None
        url, region = self._object_url(ref, profile, query=query)
        resp = self._request("HEAD", url, scheme=ref.scheme, region=region, profile=profile)
        _raise_for_http_status(resp, method="HEAD", url=url)
        size = _response_size(resp, url)
        version = _response_version(resp, ref)
        etag = (resp.header("etag") or "").strip('"') or None
        digest = _extract_sha256_from_headers(resp)
        if ref.digest is not None and digest is not None:
            verify_digest_value(ref.digest, digest, label=ref.uri)
        return ObjectInfo(
            ref=StorageRef(
                scheme=ref.scheme,
                location=ref.location,
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=version or ref.version,
                digest=digest,
            ),
            size=size,
            is_dir=False,
            version=version,
            digest=digest,
            etag=etag,
            modified_at=resp.header("last-modified"),
            content_type=resp.header("content-type"),
        )

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        bucket, prefix = _split_bucket_key(ref)
        adapter = self._maybe_obstore(ref, profile)
        if adapter is not None:
            return adapter.list(ref, prefix, page_size=page_size, token=token)
        query: dict[str, str] = {"list-type": "2"}
        if prefix:
            query["prefix"] = prefix
        if page_size is not None:
            query["max-keys"] = str(page_size)
        if token is not None:
            query["continuation-token"] = token
        url, region = self._object_url(ref, profile, query=query, bucket_only=True)
        resp = self._request("GET", url, scheme=ref.scheme, region=region, profile=profile)
        _raise_for_http_status(resp, method="GET", url=url)

        root = ET.fromstring(resp.body)
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}", 1)[0] + "}"

        entries: list[ObjectInfo] = []
        for item in root.findall(f"{ns}Contents"):
            key_el = item.find(f"{ns}Key")
            if key_el is None or not key_el.text:
                continue
            size_el = item.find(f"{ns}Size")
            etag_el = item.find(f"{ns}ETag")
            mod_el = item.find(f"{ns}LastModified")
            child_ref = StorageRef(
                scheme=ref.scheme,
                location=f"{bucket}/{key_el.text}",
                provider=self.name,
                profile=ref.profile,
                kind="file",
            )
            entries.append(
                ObjectInfo(
                    ref=child_ref,
                    size=int(size_el.text) if size_el is not None and size_el.text else None,
                    is_dir=False,
                    etag=etag_el.text.strip('"') if etag_el is not None and etag_el.text else None,
                    modified_at=mod_el.text if mod_el is not None else None,
                )
            )
        trunc_el = root.find(f"{ns}IsTruncated")
        truncated = trunc_el is not None and (trunc_el.text or "").lower() == "true"
        next_el = root.find(f"{ns}NextContinuationToken")
        next_tok = next_el.text if (truncated and next_el is not None and next_el.text) else None
        return ListPage(entries=tuple(entries), next_token=next_tok, truncated=truncated)

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        if length == 0:
            return io.BytesIO(b"")
        if not ref.version:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                _, key = _split_bucket_key(ref)
                return io.BytesIO(
                    adapter.open_bytes(
                        ref,
                        key,
                        offset=offset if (offset > 0 or length is not None) else None,
                        length=length,
                    )
                )
        query = {"versionId": ref.version} if ref.version else None
        url, region = self._object_url(ref, profile, query=query)
        headers: dict[str, str] = {}
        is_range = offset > 0 or length is not None
        if is_range:
            if length is not None:
                headers["Range"] = f"bytes={offset}-{offset + length - 1}"
            else:
                headers["Range"] = f"bytes={offset}-"
        resp = self._request(
            "GET", url, scheme=ref.scheme, region=region, profile=profile, headers=headers
        )
        return _object_reader(resp, ref, url, offset, length)

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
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
                        version=ref.version,
                        skipped=True,
                    )
            raise StorageConflictError(
                f"Destination {dest_resolved} already exists and overwrite=False."
            )
        expected = ref.digest if verify_digest else None
        if not ref.version:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                _, key = _split_bucket_key(ref)
                return adapter.materialize(
                    ref, key, dest_resolved, expected_digest=expected, overwrite=overwrite
                )
        if self._stream_transport is not None:
            query = {"versionId": ref.version} if ref.version else None
            url, region = self._object_url(ref, profile, query=query)
            req_headers = self._signed_headers(
                "GET", url, scheme=ref.scheme, region=region, profile=profile
            )
            status, resp_headers, chunk_iter = self._stream_transport(
                "GET", url, req_headers, _HTTP_TIMEOUT_S
            )
            try:
                response = HttpResponse(status, resp_headers, b"")
                staged, actual = write_stream_atomic(
                    chunk_iter,
                    dest_resolved,
                    overwrite=overwrite,
                    expected_digest=expected,
                    expected_size=_whole_object_size(response, url, ref),
                    label=ref.uri,
                )
            finally:
                close = getattr(chunk_iter, "close", None)
                if close is not None:
                    close()
        else:
            with self.open_read(ref, profile=profile) as reader:
                staged, actual = write_stream_atomic(
                    _iter_reader_chunks(reader),
                    dest_resolved,
                    overwrite=overwrite,
                    expected_digest=expected,
                    label=ref.uri,
                )
        return MaterializeResult(
            ref=ref,
            local_path=dest_resolved,
            bytes_written=staged.st_size,
            digest=actual,
            version=ref.version,
            skipped=False,
        )

    def _put_multipart(
        self,
        ref: StorageRef,
        *,
        total_size: int,
        actual_digest: str,
        open_reader: Callable[[], BinaryIO],
        owns_reader: bool,
        overwrite: bool,
        if_match: Optional[str],
        if_none_match: bool,
        profile: Optional[StorageProfile],
    ) -> ObjectInfo:
        part_size = _effective_part_size(total_size, self._multipart_part_size)
        init_url, region = self._object_url(ref, profile, query={"uploads": ""})
        init_resp = self._request(
            "POST",
            init_url,
            scheme=ref.scheme,
            region=region,
            profile=profile,
            headers={"x-amz-meta-runplz-sha256": actual_digest},
            body=b"",
        )
        _raise_for_http_status(init_resp, method="POST", url=init_url)
        root = ET.fromstring(init_resp.body)
        upload_id: Optional[str] = None
        for elem in root.iter():
            if elem.tag.split("}")[-1] == "UploadId" and elem.text:
                upload_id = elem.text.strip()
                break
        if not upload_id:
            raise StorageConfigError(
                f"CreateMultipartUpload response missing UploadId for {ref.uri}."
            )

        uploaded_parts: list[tuple[int, str]] = []
        max_concurrency = self._effective_concurrency(profile)

        def _upload_part(part_num: int, chunk: bytes) -> tuple[int, str]:
            part_url, _ = self._object_url(
                ref,
                profile,
                query={"partNumber": str(part_num), "uploadId": upload_id},
            )
            last_exc: Optional[Exception] = None
            part_resp: Optional[HttpResponse] = None
            for _ in range(_PART_UPLOAD_RETRIES):
                try:
                    resp = self._request(
                        "PUT",
                        part_url,
                        scheme=ref.scheme,
                        region=region,
                        profile=profile,
                        headers={"Content-Length": str(len(chunk))},
                        body=chunk,
                    )
                    if resp.status in _TRANSIENT_STATUSES:
                        last_exc = StorageTransientError(
                            f"Transient error uploading part {part_num}: HTTP {resp.status}"
                        )
                        continue
                    _raise_for_http_status(resp, method="PUT", url=part_url)
                    part_resp = resp
                    break
                except StorageTransientError as exc:
                    last_exc = exc
            if part_resp is None:
                assert last_exc is not None
                raise last_exc
            etag = (part_resp.header("etag") or "").strip('"')
            if not etag:
                raise StorageIntegrityError(f"Missing ETag for upload part {part_num}.")
            return part_num, etag

        reader = None
        try:
            reader = open_reader()
            blocks = _verified_blocks(reader, total_size, actual_digest, part_size)
            if max_concurrency <= 1:
                uploaded_parts = [_upload_part(num, chunk) for num, chunk in enumerate(blocks, 1)]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                    pending: set[concurrent.futures.Future[tuple[int, str]]] = set()
                    try:
                        for num, chunk in enumerate(blocks, 1):
                            pending.add(pool.submit(_upload_part, num, chunk))
                            if len(pending) >= max_concurrency:
                                done, pending = concurrent.futures.wait(
                                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                                )
                                uploaded_parts.extend(fut.result() for fut in done)
                        uploaded_parts.extend(fut.result() for fut in pending)
                    finally:
                        for fut in pending:
                            fut.cancel()
                uploaded_parts.sort()

            parts_xml = "".join(
                f"<Part><PartNumber>{num}</PartNumber>"
                f"<ETag>&quot;{_xml_escape(et)}&quot;</ETag></Part>"
                for num, et in uploaded_parts
            )
            complete_body = (
                f"<CompleteMultipartUpload>{parts_xml}</CompleteMultipartUpload>".encode("utf-8")
            )
            comp_url, _ = self._object_url(ref, profile, query={"uploadId": upload_id})
            comp_headers: dict[str, str] = {
                "Content-Type": "application/xml",
                "Content-Length": str(len(complete_body)),
            }
            if if_none_match or not overwrite:
                comp_headers["If-None-Match"] = "*"
            if if_match is not None:
                comp_headers["If-Match"] = if_match
            comp_resp = self._request(
                "POST",
                comp_url,
                scheme=ref.scheme,
                region=region,
                profile=profile,
                headers=comp_headers,
                body=complete_body,
            )
            final_etag = _s3_result_etag(comp_resp, "CompleteMultipartUpload", comp_url)
            version = comp_resp.header("x-amz-version-id")
            return ObjectInfo(
                ref=StorageRef(
                    scheme=ref.scheme,
                    location=ref.location,
                    provider=self.name,
                    profile=ref.profile,
                    kind="file",
                    version=version,
                    digest=actual_digest,
                ),
                size=total_size,
                is_dir=False,
                version=version,
                digest=actual_digest,
                etag=final_etag,
            )
        except Exception:
            try:
                abort_url, _ = self._object_url(ref, profile, query={"uploadId": upload_id})
                self._request(
                    "DELETE",
                    abort_url,
                    scheme=ref.scheme,
                    region=region,
                    profile=profile,
                    body=b"",
                )
            except Exception:
                pass
            raise
        finally:
            if reader is not None and owns_reader:
                reader.close()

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
        adapter = self._maybe_obstore(ref, profile)
        if adapter is not None:
            _, key = _split_bucket_key(ref)
            return adapter.put(
                ref,
                key,
                data,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
                expected_digest=expected_digest,
            )
        total_size, actual_digest, open_reader, owns_reader = _inspect_upload_source(data)
        if expected_digest is not None:
            verify_digest_value(expected_digest, actual_digest, label=ref.uri)
        if total_size > self._multipart_threshold:
            return self._put_multipart(
                ref,
                total_size=total_size,
                actual_digest=actual_digest,
                open_reader=open_reader,
                owns_reader=owns_reader,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
                profile=profile,
            )
        payload = _upload_payload(open_reader, owns_reader, total_size, actual_digest)
        url, region = self._object_url(ref, profile)
        headers: dict[str, str] = {
            "Content-Length": str(len(payload)),
            "x-amz-meta-runplz-sha256": actual_digest,
        }
        if if_none_match or not overwrite:
            headers["If-None-Match"] = "*"
        if if_match is not None:
            headers["If-Match"] = if_match
        resp = self._request(
            "PUT",
            url,
            scheme=ref.scheme,
            region=region,
            profile=profile,
            headers=headers,
            body=payload,
        )
        _raise_for_http_status(resp, method="PUT", url=url)
        version = resp.header("x-amz-version-id")
        etag = (resp.header("etag") or "").strip('"') or None
        return ObjectInfo(
            ref=StorageRef(
                scheme=ref.scheme,
                location=ref.location,
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=version,
                digest=actual_digest,
            ),
            size=len(payload),
            is_dir=False,
            version=version,
            digest=actual_digest,
            etag=etag,
        )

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
        src_ep = self._endpoint_and_region(src, src_profile)
        dst_ep = self._endpoint_and_region(dest, dst_profile)
        if src.digest or src_ep != dst_ep or src.profile != dest.profile:
            return src._copy_via_file(
                dest,
                self,
                src_profile,
                self,
                dst_profile,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
            )
        src_bucket, src_key = _split_bucket_key(src)
        dst_bucket, dst_key = _split_bucket_key(dest)
        if (
            not src.version
            and src_bucket == dst_bucket
            and if_match is None
            and not if_none_match
            and overwrite
        ):
            adapter = self._maybe_obstore(dest, dst_profile)
            if adapter is not None:
                return adapter.copy(src, src_key, dest, dst_key)
        copy_source = f"/{src_bucket}/{urllib.parse.quote(src_key, safe='/-_.~')}"
        if src.version:
            copy_source += f"?versionId={urllib.parse.quote(src.version, safe='')}"
        url, region = self._object_url(dest, dst_profile)
        headers: dict[str, str] = {"x-amz-copy-source": copy_source}
        if if_none_match or not overwrite:
            headers["If-None-Match"] = "*"
        if if_match is not None:
            headers["If-Match"] = if_match
        resp = self._request(
            "PUT",
            url,
            scheme=dest.scheme,
            region=region,
            profile=dst_profile,
            headers=headers,
            body=b"",
        )
        _s3_result_etag(resp, "CopyObject", url)
        return self.stat(dest, profile=dst_profile)


# ---------------------------------------------------------------------------
# Google Cloud Storage JSON API provider (gs://)
# ---------------------------------------------------------------------------


def _load_adc_authorized_user(
    *,
    allow_default_path: bool,
) -> Optional[dict[str, str]]:
    """Load Google Application Default Credentials JSON for ``authorized_user`` refresh (#266)."""
    raw_json = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON", "").strip()
    data: Optional[dict[str, Any]] = None
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            return None
    else:
        cred_path_str = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        if not cred_path_str and allow_default_path:
            default_adc = (
                Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
            )
            if default_adc.is_file():
                cred_path_str = str(default_adc)
        if cred_path_str:
            try:
                parsed = json.loads(Path(cred_path_str).expanduser().read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    data = parsed
            except (OSError, ValueError):
                return None

    if not data or data.get("type") != "authorized_user":
        return None
    client_id = str(data.get("client_id") or "").strip()
    client_secret = str(data.get("client_secret") or "").strip()
    refresh_token = str(data.get("refresh_token") or "").strip()
    if not (client_id and client_secret and refresh_token):
        return None
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
    }


def _resolve_gcs_adc_token(
    transport: TransportFn,
    *,
    allow_default_path: bool,
) -> Optional[str]:
    """Exchange Google ADC ``authorized_user`` refresh token for an OAuth2 bearer token (#266)."""
    adc = _load_adc_authorized_user(allow_default_path=allow_default_path)
    if adc is None:
        return None
    cache_key = (
        "gcs:adc:"
        + hashlib.sha256(f"{adc['client_id']}:{adc['refresh_token']}".encode("utf-8")).hexdigest()[
            :16
        ]
    )
    now = time.time()
    with _METADATA_CACHE_LOCK:
        cached = _METADATA_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]

    form = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": adc["client_id"],
            "client_secret": adc["client_secret"],
            "refresh_token": adc["refresh_token"],
        }
    ).encode("utf-8")
    try:
        resp = transport(
            "POST",
            _GOOGLE_OAUTH_TOKEN_URL,
            {"Content-Type": "application/x-www-form-urlencoded"},
            form,
            _HTTP_TIMEOUT_S,
        )
        if resp.status != 200:
            return None
        payload = json.loads(resp.body.decode("utf-8"))
        token = str(payload.get("access_token") or "").strip()
        if not token:
            return None
        expires_in = float(payload.get("expires_in") or 900.0)
        buffer_s = min(_METADATA_REFRESH_BUFFER_S, max(0.0, expires_in) / 2.0)
        expiry = time.time() + max(1.0, expires_in - buffer_s)
        with _METADATA_CACHE_LOCK:
            _METADATA_CACHE[cache_key] = (expiry, token)
        return token
    except Exception:
        return None


def _resolve_gcs_token(
    profile: Optional[StorageProfile],
    *,
    metadata_transport: Optional[TransportFn] = None,
) -> Optional[str]:
    if profile is not None and profile.anonymous:
        return None
    env_names: list[str] = []
    if profile is not None and profile.credentials_env_prefix:
        env_names.append(f"{profile.credentials_env_prefix}ACCESS_TOKEN")
    env_names.extend(["GCS_ACCESS_TOKEN", "GOOGLE_OAUTH_ACCESS_TOKEN"])
    for var in env_names:
        tok = os.environ.get(var, "").strip()
        if tok:
            return tok
    allow_default_auth = profile is None or not profile.credentials_env_prefix
    if allow_default_auth:
        adc_tok = _resolve_gcs_adc_token(
            metadata_transport or urllib_transport,
            allow_default_path=_metadata_auth_enabled(metadata_transport),
        )
        if adc_tok is not None:
            return adc_tok
    allow_gce_metadata = allow_default_auth and _metadata_auth_enabled(metadata_transport)
    if allow_gce_metadata:
        meta_tok = _resolve_gcs_metadata_token(metadata_transport or urllib_transport)
        if meta_tok is not None:
            return meta_tok
    label = f"profile {profile.name!r}" if profile else "gs://"
    raise StoragePermissionError(
        f"No bearer token found for private GCS {label} (checked {', '.join(env_names)}"
        + (", Google ADC" if allow_default_auth else "")
        + (", GCE metadata" if allow_gce_metadata else "")
        + "). Private profiles never silently retry anonymously."
    )


def gcs_soft_delete_seconds(metadata) -> Optional[int]:
    """Parse a bucket policy. Only explicit zero proves soft delete is disabled."""
    if not isinstance(metadata, dict):
        return None
    policy = metadata.get("softDeletePolicy", metadata.get("soft_delete_policy"))
    if not isinstance(policy, dict):
        return None
    value = policy.get("retentionDurationSeconds", policy.get("retention_duration_seconds"))
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 19:
        value = int(value)
    return value if type(value) is int and value >= 0 else None


class GCSProvider(StorageProvider):
    """Google Cloud Storage provider over the GCS JSON API (``gs://``)."""

    name = "gcs"
    schemes = ("gs",)

    def soft_delete_seconds(self, ref: StorageRef, *, profile=None) -> Optional[int]:
        """Read only the bucket policy using the destination's endpoint and credentials."""
        bucket, _ = _split_bucket_key(ref)
        name = urllib.parse.quote(bucket, safe="")
        url = f"{self._endpoint(profile)}/storage/v1/b/{name}?fields=softDeletePolicy"
        resp = self._request("GET", url, profile=profile)
        _raise_for_http_status(resp, method="GET", url=url)
        return gcs_soft_delete_seconds(json.loads(resp.body))

    def __init__(
        self,
        *,
        transport: Optional[TransportFn] = None,
        stream_transport: Optional[StreamTransportFn] = None,
        metadata_transport: Optional[TransportFn] = None,
        multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD_BYTES,
        multipart_part_size: int = DEFAULT_MULTIPART_PART_SIZE_BYTES,
        obstore_module: Any = None,
        transfer_budget: Optional[TransferBudget] = None,
    ):
        self._has_custom_transport = transport is not None or stream_transport is not None
        self._transport = transport or urllib_transport
        self._stream_transport = stream_transport or (
            urllib_stream_transport if transport is None else None
        )
        self._metadata_transport = metadata_transport
        self._multipart_threshold = max(1, int(multipart_threshold))
        self._multipart_part_size = max(1, int(multipart_part_size))
        self._obstore_module = obstore_module
        self._transfer_budget = transfer_budget

    def _maybe_obstore(self, ref: StorageRef, profile: Optional[StorageProfile]):
        from runplz.storage.obstore_bridge import (
            build_gcs_obstore_adapter,
            resolve_storage_engine,
        )

        engine = resolve_storage_engine(
            profile,
            has_custom_transport=self._has_custom_transport,
            obstore_module=self._obstore_module,
        )
        if engine != "obstore":
            return None
        bucket, _ = _split_bucket_key(ref)
        anonymous = bool(profile is not None and profile.anonymous)
        token = (
            None
            if anonymous
            else _resolve_gcs_token(profile, metadata_transport=self._metadata_transport)
        )
        return build_gcs_obstore_adapter(
            ref,
            profile,
            bucket=bucket,
            endpoint=self._endpoint(profile),
            token=token,
            anonymous=anonymous,
            obstore_module=self._obstore_module,
        )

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
            checksums=("sha256", "md5", "crc32c"),
        )

    def supports_version_delete(self, profile=None):
        return self._endpoint(profile) == "https://storage.googleapis.com"

    def delete_version(self, ref, *, profile=None):
        if (
            not self.supports_version_delete(profile)
            or not ref.version
            or not ref.version.isdigit()
            or int(ref.version) <= 0
        ):
            raise StorageUnsupportedError("A positive GCS generation is required")
        bucket, key = _split_bucket_key(ref)
        path = urllib.parse.quote(key, safe="")
        url = (
            f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o/{path}"
            f"?ifGenerationMatch={ref.version}"
        )
        response = self._request("DELETE", url, profile=profile)
        _raise_for_http_status(response, method="DELETE", url=url)

    def publication_namespace(self, ref, *, profile=None):
        return "gs", _canonical_endpoint(self._endpoint(profile))

    def _endpoint(self, profile: Optional[StorageProfile]) -> str:
        if profile is not None and profile.endpoint:
            return profile.endpoint.rstrip("/")
        return "https://storage.googleapis.com"

    def _request(
        self,
        method: str,
        url: str,
        *,
        profile: Optional[StorageProfile],
        headers: Optional[dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> HttpResponse:
        req_headers = dict(headers or {})
        token = _resolve_gcs_token(profile, metadata_transport=self._metadata_transport)
        if token is not None:
            req_headers["Authorization"] = f"Bearer {token}"
        return self._transport(method, url, req_headers, body, _HTTP_TIMEOUT_S)

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        bucket, key = _split_bucket_key(ref)
        if not ref.version:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                return adapter.stat(ref, key)
        encoded_key = urllib.parse.quote(key, safe="")
        query = f"?generation={urllib.parse.quote(ref.version, safe='')}" if ref.version else ""
        url = f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o/{encoded_key}{query}"
        resp = self._request("GET", url, profile=profile)
        _raise_for_http_status(resp, method="GET", url=url)
        return self._object_info(ref, json.loads(resp.body))

    def _object_info(self, ref: StorageRef, data: dict) -> ObjectInfo:
        gen = str(data.get("generation") or "") or None
        meta = data.get("metadata") or {}
        digest = meta.get("runplz-sha256")
        if ref.version is not None and gen is not None and gen != ref.version:
            raise StorageConflictError(
                f"Generation mismatch for {ref.uri}: expected {ref.version!r}, got {gen!r}."
            )
        if ref.digest is not None and digest is not None:
            verify_digest_value(ref.digest, digest, label=ref.uri)
        size_raw = data.get("size")
        return ObjectInfo(
            ref=StorageRef(
                scheme="gs",
                location=ref.location,
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=gen,
                digest=digest,
            ),
            size=int(size_raw) if size_raw is not None else None,
            is_dir=False,
            version=gen,
            digest=digest,
            etag=data.get("etag"),
            modified_at=data.get("updated"),
            content_type=data.get("contentType"),
            metadata=(("contentEncoding", str(data["contentEncoding"])),)
            if data.get("contentEncoding")
            else (),
        )

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        bucket, prefix = _split_bucket_key(ref)
        adapter = self._maybe_obstore(ref, profile)
        if adapter is not None:
            return adapter.list(ref, prefix, page_size=page_size, token=token)
        params: dict[str, str] = {}
        if prefix:
            params["prefix"] = prefix
        if page_size is not None:
            params["maxResults"] = str(page_size)
        if token is not None:
            params["pageToken"] = token
        qstr = f"?{urllib.parse.urlencode(sorted(params.items()))}" if params else ""
        url = f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o{qstr}"
        resp = self._request("GET", url, profile=profile)
        _raise_for_http_status(resp, method="GET", url=url)
        data = json.loads(resp.body.decode("utf-8"))
        entries: list[ObjectInfo] = []
        for item in data.get("items") or []:
            name = item.get("name")
            if not name:
                continue
            gen = str(item.get("generation") or "") or None
            meta = item.get("metadata") or {}
            entries.append(
                ObjectInfo(
                    ref=StorageRef(
                        scheme="gs",
                        location=f"{bucket}/{name}",
                        provider=self.name,
                        profile=ref.profile,
                        kind="file",
                        version=gen,
                        digest=meta.get("runplz-sha256"),
                    ),
                    size=int(item["size"]) if item.get("size") is not None else None,
                    is_dir=False,
                    version=gen,
                    digest=meta.get("runplz-sha256"),
                    etag=item.get("etag"),
                    modified_at=item.get("updated"),
                )
            )
        next_tok = data.get("nextPageToken") or None
        return ListPage(entries=tuple(entries), next_token=next_tok, truncated=bool(next_tok))

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        if length == 0:
            return io.BytesIO(b"")
        bucket, key = _split_bucket_key(ref)
        if not ref.version:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                return io.BytesIO(
                    adapter.open_bytes(
                        ref,
                        key,
                        offset=offset if (offset > 0 or length is not None) else None,
                        length=length,
                    )
                )
        encoded_key = urllib.parse.quote(key, safe="")
        params = {"alt": "media"}
        if ref.version:
            params["generation"] = ref.version
        qstr = urllib.parse.urlencode(sorted(params.items()))
        url = f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o/{encoded_key}?{qstr}"
        headers: dict[str, str] = {}
        is_range = offset > 0 or length is not None
        if is_range:
            headers["Range"] = (
                f"bytes={offset}-{offset + length - 1}"
                if length is not None
                else f"bytes={offset}-"
            )
        resp = self._request("GET", url, profile=profile, headers=headers)
        return _object_reader(resp, ref, url, offset, length)

    @contextmanager
    def _media(self, ref, profile, url, byte_range=None):
        headers = {}
        if byte_range:
            headers["Range"] = byte_range
            headers["Accept-Encoding"] = "identity"
        token = _resolve_gcs_token(profile, metadata_transport=self._metadata_transport)
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        assert self._stream_transport is not None
        status, received, chunks = self._stream_transport("GET", url, headers, _HTTP_TIMEOUT_S)
        try:
            response = HttpResponse(status, received, b"")
            _raise_for_http_status(response, method="GET", url=url)
            if status != (206 if byte_range else 200):
                raise StorageIntegrityError(f"Unexpected GCS download status {status}")
            if byte_range:
                _response_version(response, ref)
            yield response, chunks
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()

    def _range(self, ref, profile, url, start, length, size, stats, cancel, stop):
        end = start + length - 1
        requested = f"bytes={start}-{end}"
        # Reuse the same allocation across retries, including a mid-body disconnect.
        data = bytearray(length)
        view = memoryview(data)
        for attempt in range(3):
            check_cancelled(cancel)
            check_cancelled(stop)
            try:
                with (
                    stats.request(retry=attempt > 0),
                    self._media(ref, profile, url, requested) as (response, chunks),
                ):
                    count = response.header("Content-Length")
                    if (
                        response.header("Content-Range") != f"bytes {start}-{end}/{size}"
                        or (count is not None and count != str(length))
                        or response.header("Content-Encoding") not in (None, "identity")
                    ):
                        raise StorageIntegrityError("Invalid GCS range headers")
                    pos = 0
                    for chunk in chunks:
                        check_cancelled(cancel)
                        check_cancelled(stop)
                        stats.received(len(chunk))
                        if pos + len(chunk) > length:
                            raise StorageIntegrityError("Oversized GCS range")
                        view[pos : pos + len(chunk)] = chunk
                        pos += len(chunk)
                        del chunk
                    if pos != length:
                        raise StorageIntegrityError("Short GCS range")
                    return data
            except (
                StorageTransientError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                urllib.error.URLError,
            ):
                if attempt == 2:
                    raise StorageTransientError("GCS range failed after three attempts") from None
                stop.wait(0.1 * 2**attempt)

    def _download(self, ref, profile, dest, expected, stats, cancel, *, overwrite):
        bucket, key = _split_bucket_key(ref)
        encoded = urllib.parse.quote(key, safe="")
        params = {"alt": "media"}
        if ref.version:
            params["generation"] = ref.version
        url = (
            f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o/{encoded}"
            f"?{urllib.parse.urlencode(sorted(params.items()))}"
        )
        budget = self._transfer_budget or worker_budget()
        options = dict(profile.options) if profile else {}
        try:
            limit = int(options.get("max_concurrency", DEFAULT_MULTIPART_MAX_CONCURRENCY))
            if limit < 1:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise StorageConfigError("max_concurrency must be a positive integer") from exc
        limit = min(limit, budget.max_concurrency)
        # Each request holds one reusable part and one HTTP read buffer.
        overhead = DEFAULT_STREAM_CHUNK_BYTES
        part = self._multipart_part_size
        size = None
        if (
            limit > 1
            and budget.max_bytes >= 2 * (part + overhead)
            and ref.version
            and ref.version.isascii()
            and ref.version.isdecimal()
            and int(ref.version) > 0
            and expected
            and expected.startswith("sha256:")
            and len(expected) == 71
        ):
            with budget.stream(overhead, cancel):
                info = self.stat(ref, profile=profile)
            if info.version != ref.version:
                raise StorageConflictError("GCS metadata did not confirm the requested generation")
            if not dict(info.metadata).get("contentEncoding"):
                size = info.size
        if size is not None and size >= self._multipart_threshold and size > part:

            def fetch(start, length, stop):
                return self._range(ref, profile, url, start, length, size, stats, cancel, stop)

            chunks = ordered_ranges(
                fetch,
                size=size,
                part_size=part,
                concurrency=limit,
                budget=budget,
                cancel=cancel,
                overhead=overhead,
            )
            try:
                return write_stream_atomic(
                    chunks,
                    dest,
                    overwrite=overwrite,
                    expected_digest=expected,
                    expected_size=size,
                    count_bytes=False,
                    label=ref.uri,
                    stats=stats,
                    cancel=cancel,
                )
            finally:
                chunks.close()
        with (
            budget.stream(overhead, cancel),
            stats.request(),
            self._media(ref, profile, url) as (response, stream),
        ):
            length = _whole_object_size(response, url, ref)
            if size is not None and length is not None and size != length:
                raise StorageIntegrityError("GCS media length disagrees with metadata")
            return write_stream_atomic(
                stream,
                dest,
                overwrite=overwrite,
                expected_digest=expected,
                expected_size=size if size is not None else length,
                label=ref.uri,
                stats=stats,
                cancel=cancel,
            )

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
        cancel: Optional[threading.Event] = None,
    ) -> MaterializeResult:
        check_cancelled(cancel)
        dest_resolved = dest.expanduser().resolve()
        if dest_resolved.exists() and not overwrite:
            if verify_digest and ref.digest is not None:
                start = time.perf_counter()
                existing = compute_sha256_file(dest_resolved)
                check_cancelled(cancel)
                if existing == ref.digest:
                    return MaterializeResult(
                        ref=ref,
                        local_path=dest_resolved,
                        bytes_written=dest_resolved.stat().st_size,
                        digest=existing,
                        version=ref.version,
                        skipped=True,
                        verified_digest=existing,
                        transfer_seconds=0.0,
                        bytes_transferred=0,
                        verification_seconds=time.perf_counter() - start,
                    )
            raise StorageConflictError(
                f"Destination {dest_resolved} already exists and overwrite=False."
            )
        expected = ref.digest if verify_digest else None
        if not ref.version and cancel is None:
            adapter = self._maybe_obstore(ref, profile)
            if adapter is not None:
                _, key = _split_bucket_key(ref)
                return adapter.materialize(
                    ref, key, dest_resolved, expected_digest=expected, overwrite=overwrite
                )
        stats = DownloadStats()
        start = time.perf_counter()
        if self._stream_transport is not None:
            staged, actual = self._download(
                ref, profile, dest_resolved, expected, stats, cancel, overwrite=overwrite
            )
        else:
            with stats.request(), self.open_read(ref, profile=profile) as reader:
                staged, actual = write_stream_atomic(
                    _iter_reader_chunks(reader),
                    dest_resolved,
                    overwrite=overwrite,
                    expected_digest=expected,
                    label=ref.uri,
                    stats=stats,
                    cancel=cancel,
                )
        return MaterializeResult(
            ref=ref,
            local_path=dest_resolved,
            bytes_written=staged.st_size,
            digest=actual,
            version=ref.version,
            verified_digest=actual if expected else None,
            transfer_seconds=time.perf_counter() - start,
            verification_seconds=stats.verification_seconds,
            retries=stats.retries,
            peak_concurrency=stats.peak,
            bytes_transferred=stats.bytes_transferred,
        )

    def _composite(
        self, ref, path, *, parts, budget, profile, expected_digest, precondition, cancel
    ):
        """Compose at most 32 generation-pinned objects after server checksum verification."""
        from uuid import uuid4

        size = path.stat().st_size
        bucket, key = _split_bucket_key(ref)
        base = f"{self._endpoint(profile)}/storage/v1/b/{bucket}/o/"
        upload = uuid4().hex
        block = min(
            self._multipart_part_size, budget.max_bytes // min(parts, budget.max_concurrency)
        )
        chunk_size = max(1, block // DEFAULT_STREAM_CHUNK_BYTES) * DEFAULT_STREAM_CHUNK_BYTES
        span = (size + parts - 1) // parts
        sources = []
        digest = hashlib.sha256()
        # Tie the checksummed component boundaries to the caller's exact SHA-256.
        with telemetry.timed("digest"), path.open("rb") as src, budget.stream(chunk_size, cancel):
            for start in range(0, size, span):
                length = min(span, size - start)
                remaining = length
                md5 = hashlib.md5(usedforsecurity=False)
                while remaining:
                    check_cancelled(cancel)
                    buf = src.read(min(chunk_size, remaining))
                    if not buf:
                        raise StorageIntegrityError("Source changed during upload")
                    md5.update(buf)
                    digest.update(buf)
                    remaining -= len(buf)
                    del buf
                sources.append((start, length, base64.b64encode(md5.digest()).decode()))
        actual = "sha256:" + digest.hexdigest()
        if expected_digest:
            verify_digest_value(expected_digest, actual)
        owned = {}
        stop = threading.Event()
        lock = threading.Lock()

        def send(item):
            start, length, checksum = item
            name = f"{key}.runplz-{upload}-{start}"
            part = StorageRef(scheme="gs", location=bucket + "/" + name, profile=ref.profile)

            def opened():
                f = path.open("rb")
                f.seek(start)
                return f

            def verify(obj):
                gen = str(obj.get("generation", ""))
                if not gen.isdigit():
                    raise StorageIntegrityError("No component generation")
                with lock:
                    owned[name] = gen
                with telemetry.timed("verification"):
                    if obj.get("md5Hash") != checksum or str(obj.get("size")) != str(length):
                        raise StorageIntegrityError("GCS component checksum mismatch")

            check_cancelled(cancel)
            with budget.stream(chunk_size, stop):
                check_cancelled(stop)
                self._put_resumable(
                    part,
                    chunk_size=chunk_size,
                    total_size=length,
                    actual_digest=actual,
                    open_reader=opened,
                    owns_reader=True,
                    overwrite=False,
                    if_match=None,
                    if_none_match=True,
                    profile=profile,
                    cancel=cancel,
                    component=(upload, verify, stop),
                )
            return {"name": name, "generation": owned[name]}

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(parts, 8, budget.max_concurrency)
            ) as pool:
                futures = [pool.submit(contextvars.copy_context().run, send, s) for s in sources]
                try:
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()
                except BaseException:
                    stop.set()
                    for fut in futures:
                        fut.cancel()
                    raise
            check_cancelled(cancel)
            payload = {
                "sourceObjects": [f.result() for f in futures],
                "destination": {"metadata": {"runplz-sha256": actual}},
            }
            url = base + urllib.parse.quote(key, safe="") + "/compose"
            if precondition is not None:
                url += "?" + urllib.parse.urlencode({"ifGenerationMatch": precondition})
            resp = self._request(
                "POST",
                url,
                profile=profile,
                headers={"Content-Type": "application/json"},
                body=json.dumps(payload).encode(),
            )
            _raise_for_http_status(resp, method="POST", url="GCS compose")
            result = json.loads(resp.body)
            gen = str(result.get("generation", ""))
            if not gen.isdigit() or str(result.get("size")) != str(size):
                raise StorageIntegrityError("Invalid GCS compose receipt")
            return ObjectInfo(
                ref=StorageRef(
                    scheme="gs",
                    location=ref.location,
                    provider=self.name,
                    profile=ref.profile,
                    version=gen,
                    digest=actual,
                ),
                size=size,
                is_dir=False,
                version=gen,
                digest=actual,
                etag=result.get("etag"),
            )
        finally:
            # An interrupted final response can hide a committed component.
            # Reconcile only objects with this upload's unique metadata.
            failed = False
            for start, _, _ in sources:
                name = f"{key}.runplz-{upload}-{start}"
                url = base + urllib.parse.quote(name, safe="")
                try:
                    generation = owned.get(name)
                    if not generation:
                        info = self._request("GET", url, profile=profile)
                        if info.status == 404:
                            continue
                        _raise_for_http_status(info, method="GET", url="GCS component")
                        data = json.loads(info.body)
                        if data.get("metadata", {}).get("runplz-upload") != upload:
                            continue
                        generation = str(data["generation"])
                        if not generation.isdigit():
                            raise ValueError()
                    delete = (
                        url
                        + "?"
                        + urllib.parse.urlencode(
                            dict(generation=generation, ifGenerationMatch=generation)
                        )
                    )
                    result = self._request("DELETE", delete, profile=profile)
                    if result.status not in (200, 204, 404):
                        failed = True
                except Exception:
                    failed = True
            if failed:
                raise StorageTransientError(
                    "Unconfirmed GCS component cleanup. Check bucket lifecycle."
                )

    def _put_resumable(
        self,
        ref: StorageRef,
        *,
        chunk_size: int,
        total_size: int,
        actual_digest: str,
        open_reader: Callable[[], BinaryIO],
        owns_reader: bool,
        overwrite: bool,
        if_match: Optional[str],
        if_none_match: bool,
        profile: Optional[StorageProfile],
        cancel=None,
        component=None,
    ) -> ObjectInfo:
        bucket, key = _split_bucket_key(ref)
        params: dict[str, str] = {"uploadType": "resumable", "name": key}
        if if_none_match or not overwrite:
            params["ifGenerationMatch"] = "0"
        elif if_match is not None:
            params["ifGenerationMatch"] = if_match
        init_url = (
            f"{self._endpoint(profile)}/upload/storage/v1/b/{bucket}/o"
            f"?{urllib.parse.urlencode(sorted(params.items()))}"
        )
        metadata = (
            {"runplz-upload": component[0]} if component else {"runplz-sha256": actual_digest}
        )
        meta_body = json.dumps({"metadata": metadata}).encode()
        init_headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "Content-Length": str(len(meta_body)),
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_size),
        }
        init_resp = self._request(
            "POST", init_url, profile=profile, headers=init_headers, body=meta_body
        )
        _raise_for_http_status(init_resp, method="POST", url=init_url)
        session_uri = init_resp.header("location")
        if not session_uri:
            raise StorageConfigError(
                f"GCS resumable upload initiation missing Location header for {ref.uri}."
            )

        reader = open_reader()
        final_resp: Optional[HttpResponse] = None
        try:
            offset = 0
            # Composite slices are independently verified against their server MD5.
            blocks = _verified_blocks(reader, total_size, actual_digest, chunk_size)
            while offset < total_size:
                check_cancelled(cancel)
                if component:
                    check_cancelled(component[2])
                    chunk = reader.read(min(chunk_size, total_size - offset))
                    if not chunk:
                        raise StorageIntegrityError("Source changed during component upload.")
                else:
                    chunk = next(blocks)
                end = offset + len(chunk) - 1
                is_final = (offset + len(chunk)) >= total_size
                put_headers = {
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end}/{total_size}",
                }
                last_exc: Optional[Exception] = None
                resp: Optional[HttpResponse] = None
                for attempt in range(_PART_UPLOAD_RETRIES):
                    check_cancelled(cancel)
                    if attempt:
                        telemetry.progress(retries=1)
                    started = time.monotonic()
                    try:
                        cand = self._request(
                            "PUT",
                            session_uri,
                            profile=profile,
                            headers=put_headers,
                            body=chunk,
                        )
                        if cand.status in _TRANSIENT_STATUSES:
                            last_exc = StorageTransientError(
                                f"Transient error uploading GCS chunk at {offset}: "
                                f"HTTP {cand.status}"
                            )
                            continue
                        if not is_final and cand.status == 308:
                            resp = cand
                            break
                        _raise_for_http_status(cand, method="PUT", url=session_uri)
                        resp = cand
                        break
                    except StorageTransientError as exc:
                        last_exc = exc
                    finally:
                        if attempt:
                            telemetry.progress(retry_seconds=time.monotonic() - started)
                if resp is None:
                    assert last_exc is not None
                    raise last_exc
                if component and (
                    resp.status not in ((200, 201) if is_final else (308,))
                    or (not is_final and resp.header("range") != f"bytes=0-{end}")
                ):
                    raise StorageIntegrityError("Invalid GCS acknowledged range")
                telemetry.progress(uploaded_bytes=len(chunk))
                final_resp = resp
                offset += len(chunk)
                del chunk
        except Exception:
            try:
                self._request("DELETE", session_uri, profile=profile, body=b"")
            except Exception:
                pass
            raise
        finally:
            if owns_reader:
                reader.close()

        obj = (
            json.loads(final_resp.body.decode("utf-8")) if (final_resp and final_resp.body) else {}
        )
        if component:
            component[1](obj)
        gen = str(obj.get("generation") or "") or None
        return ObjectInfo(
            ref=StorageRef(
                scheme="gs",
                location=ref.location,
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=gen,
                digest=actual_digest,
            ),
            size=total_size,
            is_dir=False,
            version=gen,
            digest=actual_digest,
            etag=obj.get("etag"),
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
        cancel=None,
        composite_parts=None,
    ) -> ObjectInfo:
        check_cancelled(cancel)
        if composite_parts is None:
            try:
                composite_parts = int(os.environ.get("RUNPLZ_GCS_COMPOSITE_PARTS", "0"))
            except ValueError as exc:
                raise StorageConfigError("Invalid GCS component count") from exc
        if type(composite_parts) is not int or composite_parts not in (0, *range(2, 33)):
            raise StorageConfigError("Specify 0 or 2–32 GCS components")
        if (
            composite_parts
            and isinstance(data, Path)
            and data.stat().st_size > self._multipart_threshold
        ):
            if data.stat().st_size > 128 * 1024**3:
                raise StorageConfigError("Composite staging exceeds 128 GiB limit")
            try:
                return self._composite(
                    ref,
                    data,
                    parts=composite_parts,
                    budget=self._transfer_budget or worker_budget(),
                    profile=profile,
                    expected_digest=expected_digest,
                    precondition="0" if if_none_match or not overwrite else if_match,
                    cancel=cancel,
                )
            except (ValueError, KeyError, AttributeError, TypeError) as exc:
                raise StorageIntegrityError("Malformed GCS upload response") from exc
        adapter = self._maybe_obstore(ref, profile)
        if adapter is not None:
            _, key = _split_bucket_key(ref)
            return adapter.put(
                ref,
                key,
                data,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
                expected_digest=expected_digest,
            )
        total_size, actual_digest, open_reader, owns_reader = _inspect_upload_source(data)
        if expected_digest is not None:
            verify_digest_value(expected_digest, actual_digest, label=ref.uri)
        budget = self._transfer_budget or worker_budget()
        if total_size > min(self._multipart_threshold, budget.max_bytes):
            # GCS resumable chunks use multiples of 256 KiB. Keep a permit
            # until the body and any retries have been consumed.
            aligned = budget.max_bytes // DEFAULT_STREAM_CHUNK_BYTES * DEFAULT_STREAM_CHUNK_BYTES
            chunk_size = min(self._multipart_part_size, aligned)
            with budget.stream(chunk_size, None):
                return self._put_resumable(
                    ref,
                    chunk_size=chunk_size,
                    cancel=cancel,
                    total_size=total_size,
                    actual_digest=actual_digest,
                    open_reader=open_reader,
                    owns_reader=owns_reader,
                    overwrite=overwrite,
                    if_match=if_match,
                    if_none_match=if_none_match,
                    profile=profile,
                )
        with budget.stream(max(1, total_size), None):
            payload = _upload_payload(open_reader, owns_reader, total_size, actual_digest)
            bucket, key = _split_bucket_key(ref)
            params: dict[str, str] = {"uploadType": "media", "name": key}
            if if_none_match or not overwrite:
                params["ifGenerationMatch"] = "0"
            elif if_match is not None:
                params["ifGenerationMatch"] = if_match
            qstr = urllib.parse.urlencode(sorted(params.items()))
            url = f"{self._endpoint(profile)}/upload/storage/v1/b/{bucket}/o?{qstr}"
            headers = {
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
                "x-goog-meta-runplz-sha256": actual_digest,
            }
            resp = self._request("POST", url, profile=profile, headers=headers, body=payload)
            _raise_for_http_status(resp, method="POST", url=url)
            payload_size = len(payload)
            if isinstance(data, Path):
                telemetry.progress(uploaded_bytes=payload_size)
            del payload
        obj = json.loads(resp.body.decode("utf-8")) if resp.body else {}
        gen = str(obj.get("generation") or "") or None
        return ObjectInfo(
            ref=StorageRef(
                scheme="gs",
                location=ref.location,
                provider=self.name,
                profile=ref.profile,
                kind="file",
                version=gen,
                digest=actual_digest,
            ),
            size=payload_size,
            is_dir=False,
            version=gen,
            digest=actual_digest,
            etag=obj.get("etag"),
        )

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
        if (
            src.digest
            or self._endpoint(src_profile) != self._endpoint(dst_profile)
            or src.profile != dest.profile
        ):
            return src._copy_via_file(
                dest,
                self,
                src_profile,
                self,
                dst_profile,
                overwrite=overwrite,
                if_match=if_match,
                if_none_match=if_none_match,
            )
        sb, sk = _split_bucket_key(src)
        db, dk = _split_bucket_key(dest)
        if not src.version and sb == db and if_match is None and not if_none_match and overwrite:
            adapter = self._maybe_obstore(dest, dst_profile)
            if adapter is not None:
                return adapter.copy(src, sk, dest, dk)
        params: dict[str, str] = {}
        if src.version:
            params["sourceGeneration"] = src.version
        if if_none_match or not overwrite:
            params["ifGenerationMatch"] = "0"
        elif if_match is not None:
            params["ifGenerationMatch"] = if_match
        base = (
            f"{self._endpoint(dst_profile)}/storage/v1/b/{sb}/o/"
            f"{urllib.parse.quote(sk, safe='')}/rewriteTo/b/{db}/o/"
            f"{urllib.parse.quote(dk, safe='')}"
        )
        seen: set[str] = set()
        rewritten = -1
        while True:
            url = base + ("?" + urllib.parse.urlencode(sorted(params.items())) if params else "")
            resp = self._request("POST", url, profile=dst_profile, body=b"")
            _raise_for_http_status(resp, method="POST", url=base)
            try:
                result = json.loads(resp.body)
            except ValueError as exc:
                raise StorageIntegrityError("Malformed GCS rewrite response") from exc
            if not isinstance(result, dict) or type(result.get("done")) is not bool:
                raise StorageIntegrityError("Missing GCS rewrite completion status")
            if result["done"]:
                # A fresh stat could identify a different writer's replacement.
                resource = result.get("resource")
                if (
                    not isinstance(resource, dict)
                    or not resource.get("generation")
                    or resource.get("bucket", db) != db
                    or resource.get("name", dk) != dk
                ):
                    raise StorageIntegrityError("Invalid GCS rewrite destination")
                return self._object_info(dest, resource)
            token = result.get("rewriteToken")
            if not isinstance(token, str) or not token.strip() or token in seen:
                raise StorageIntegrityError("Missing or repeated GCS rewrite token")
            if "totalBytesRewritten" in result:
                count = str(result["totalBytesRewritten"])
                if not count.isdecimal() or int(count) <= rewritten:
                    raise StorageIntegrityError("GCS rewrite made no progress")
                rewritten = int(count)
            seen.add(token)
            params["rewriteToken"] = token
