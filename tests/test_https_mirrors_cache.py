"""Tests for bounded HTTPS reads, verified mirrors, and resumable input caching (#213)."""

from __future__ import annotations

import io
import re
from typing import Any

import pytest

from runplz import storage
from runplz.storage import (
    HttpsStorageProvider,
    HttpStreamResponse,
    InputCache,
    MirrorSet,
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
    compute_sha256_bytes,
    https_profile,
)


class _FakeHttpServer:
    """In-memory HTTP fixture simulating partial responses, errors, redirects, and validators."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, Any]] = {}
        self.redirects: dict[str, tuple[int, str]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.responses: list[HttpStreamResponse] = []

    def add_object(
        self,
        url: str,
        body: bytes,
        *,
        etag: str = '"v1"',
        ignore_range: bool = False,
        bad_content_range: str | None = None,
        truncate_bytes: int = 0,
        status_override: int | None = None,
    ) -> None:
        self.objects[url] = {
            "body": body,
            "etag": etag,
            "ignore_range": ignore_range,
            "bad_content_range": bad_content_range,
            "truncate_bytes": truncate_bytes,
            "status_override": status_override,
        }

    def add_redirect(self, url: str, target: str, *, status: int = 302) -> None:
        self.redirects[url] = (status, target)

    def transport(
        self, method: str, url: str, headers: dict[str, str], timeout: float
    ) -> HttpStreamResponse:
        del timeout
        self.requests.append((method, url, dict(headers)))
        if url in self.redirects:
            code, loc = self.redirects[url]
            resp = HttpStreamResponse(code, {"Location": loc}, io.BytesIO(b""))
            self.responses.append(resp)
            return resp
        obj = self.objects.get(url)
        if obj is None:
            resp = HttpStreamResponse(404, {}, io.BytesIO(b"not found"))
            self.responses.append(resp)
            return resp
        if obj["status_override"] is not None:
            resp = HttpStreamResponse(obj["status_override"], {}, io.BytesIO(b""))
            self.responses.append(resp)
            return resp

        body: bytes = obj["body"]
        etag: str = obj["etag"]
        base_hdrs = {
            "ETag": etag,
            "Accept-Ranges": "bytes",
            "Content-Type": "application/octet-stream",
        }
        if method == "HEAD":
            resp = HttpStreamResponse(
                200, {**base_hdrs, "Content-Length": str(len(body))}, io.BytesIO(b"")
            )
            self.responses.append(resp)
            return resp

        range_hdr = headers.get("Range")
        if range_hdr and not obj["ignore_range"]:
            m = re.match(r"^bytes=(\d+)-(\d*)$", range_hdr)
            assert m is not None
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else len(body) - 1
            if start >= len(body):
                resp = HttpStreamResponse(
                    416, {**base_hdrs, "Content-Range": f"bytes */{len(body)}"}, io.BytesIO(b"")
                )
                self.responses.append(resp)
                return resp
            end = min(end, len(body) - 1)
            sliced = body[start : end + 1]
            if obj["truncate_bytes"]:
                sliced = sliced[: max(0, len(sliced) - obj["truncate_bytes"])]
            cr = obj["bad_content_range"] or f"bytes {start}-{end}/{len(body)}"
            resp = HttpStreamResponse(
                206,
                {**base_hdrs, "Content-Range": cr, "Content-Length": str(end - start + 1)},
                io.BytesIO(sliced),
            )
            self.responses.append(resp)
            return resp

        # Full 200 response
        sent = body[: max(0, len(body) - obj["truncate_bytes"])] if obj["truncate_bytes"] else body
        resp = HttpStreamResponse(
            200, {**base_hdrs, "Content-Length": str(len(body))}, io.BytesIO(sent)
        )
        self.responses.append(resp)
        return resp


def test_https_bounded_reads_ignored_range_invalid_intervals_redirects_and_redaction(
    tmp_path, monkeypatch
):
    server = _FakeHttpServer()
    payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
    server.add_object("https://data.example.com/file.bin", payload, etag='"v1"')
    server.add_object("https://data.example.com/no-range.bin", b"X" * 100_000, ignore_range=True)
    server.add_object(
        "https://data.example.com/bad-range.bin",
        payload,
        bad_content_range="bytes 5-9/36",  # mismatched start when offset=0
    )
    server.add_object("https://data.example.com/truncated.bin", payload, truncate_bytes=4)
    server.add_object("https://data.example.com/expired.bin", b"", status_override=410)
    server.add_object("https://data.example.com/denied.bin", b"", status_override=403)
    server.add_object("https://data.example.com/boom.bin", b"", status_override=503)

    # Cross-origin redirect must strip Authorization header!
    server.add_redirect(
        "https://auth.example.com/private.bin",
        "https://cdn.other-origin.net/signed/private.bin?X-Amz-Signature=SECRET123",
    )
    server.add_object(
        "https://cdn.other-origin.net/signed/private.bin?X-Amz-Signature=SECRET123",
        payload,
    )
    # Downgrade redirect HTTPS -> HTTP must be refused
    server.add_redirect(
        "https://auth.example.com/downgrade.bin", "http://insecure.example.com/downgrade.bin"
    )
    # Redirect loop
    server.add_redirect("https://auth.example.com/loop1", "https://auth.example.com/loop2")
    server.add_redirect("https://auth.example.com/loop2", "https://auth.example.com/loop1")

    provider = HttpsStorageProvider(transport=server.transport)
    caps = provider.capabilities()
    assert caps.read and not caps.write and caps.range_read and caps.resume

    # 1. stat + valid bounded range read + EOF 416
    ref = storage.ref("https://data.example.com/file.bin")
    info = provider.stat(ref)
    assert info.size == len(payload) and info.etag == '"v1"'
    with provider.open_read(ref, offset=10, length=5) as r:
        assert r.read() == b"abcde"
    assert server.responses[-1].bytes_consumed == 5  # hard bound on bytes consumed!

    # EOF range returns empty bytes cleanly
    with provider.open_read(ref, offset=999, length=10) as r:
        assert r.read() == b""
    # Zero-length read makes zero requests
    req_before = len(server.requests)
    with provider.open_read(ref, offset=0, length=0) as r:
        assert r.read() == b""
    assert len(server.requests) == req_before

    # 2. Ignored range (200 OK when Range requested) aborts with ZERO body bytes consumed!
    no_range_ref = storage.ref("https://data.example.com/no-range.bin")
    with pytest.raises(StorageUnsupportedError, match="ignored Range"):
        provider.open_read(no_range_ref, offset=0, length=16)
    assert server.responses[-1].bytes_consumed == 0

    # Explicit opt-in allow_full_fallback=True reads bounded by max_bytes
    with pytest.raises(StorageIntegrityError, match="hard byte cap"):
        provider.open_read(
            no_range_ref, offset=0, length=16, allow_full_fallback=True, max_bytes=1024
        )
    assert server.responses[-1].bytes_consumed <= 1025

    # 3. Invalid Content-Range interval & truncated stream
    with pytest.raises(StorageIntegrityError, match="Content-Range start"):
        provider.open_read(
            storage.ref("https://data.example.com/bad-range.bin"), offset=0, length=5
        )
    with pytest.raises(StorageTransientError, match="Truncated HTTP stream"):
        provider.open_read(
            storage.ref("https://data.example.com/truncated.bin"), offset=0, length=10
        )

    # 4. Expired 410, denied 403, transient 503
    with pytest.raises(StorageNotFoundError, match="410 Gone"):
        provider.stat(storage.ref("https://data.example.com/expired.bin"))
    with pytest.raises(StoragePermissionError, match="403"):
        provider.stat(storage.ref("https://data.example.com/denied.bin"))
    with pytest.raises(StorageTransientError, match="503"):
        provider.stat(storage.ref("https://data.example.com/boom.bin"))

    # 5. Cross-origin redirect strips Authorization; downgrade & loop refused
    monkeypatch.setenv("TEST_HTTPS_TOKEN", "top-secret-bearer")
    auth_prof = https_profile("auth-cdn", auth_header_env="TEST_HTTPS_TOKEN", max_redirects=2)
    storage.register_profile(auth_prof, replace=True)
    try:
        priv_ref = storage.ref("https://auth.example.com/private.bin", profile="auth-cdn")
        with provider.open_read(priv_ref, offset=0, length=4, profile=auth_prof) as r:
            assert r.read() == b"0123"
        # First hop had Authorization; second hop (different origin) did NOT!
        hop1_hdrs = server.requests[-2][2]
        hop2_hdrs = server.requests[-1][2]
        assert hop1_hdrs.get("Authorization") == "Bearer top-secret-bearer"
        assert "Authorization" not in hop2_hdrs

        with pytest.raises(StoragePermissionError, match="downgrade"):
            provider.open_read(
                storage.ref("https://auth.example.com/downgrade.bin", profile="auth-cdn"),
                profile=auth_prof,
            )
        with pytest.raises(StorageTransientError, match="max_redirects"):
            provider.open_read(
                storage.ref("https://auth.example.com/loop1", profile="auth-cdn"),
                profile=auth_prof,
            )
    finally:
        storage.unregister_profile("auth-cdn")

    # 6. Plain http:// refused unless allow_http=True; read-only put/list refused
    with pytest.raises(StoragePermissionError, match="Plain http://"):
        provider.stat(storage.ref("http://data.example.com/file.bin"))
    with pytest.raises(StorageUnsupportedError, match="read-only"):
        provider.put(ref, b"nope")
    with pytest.raises(StorageUnsupportedError, match="read-only"):
        provider.list(ref)

    # 7. Materialize + digest verification + overwrite protection
    pinned = storage.ref("https://data.example.com/file.bin", digest=compute_sha256_bytes(payload))
    dest = tmp_path / "dl.bin"
    mat = provider.materialize(pinned, dest)
    assert dest.read_bytes() == payload and mat.bytes_written == len(payload)
    with pytest.raises(StorageConflictError, match="already exists"):
        provider.materialize(pinned, dest, overwrite=False)

    # Profile validation errors
    with pytest.raises(StorageConfigError, match="scheme"):
        https_profile("bad", scheme="ftp")
    with pytest.raises(StorageConfigError, match="allow_http=True"):
        https_profile("bad", scheme="http", allow_http=False)
    with pytest.raises(StorageConfigError, match="max_redirects"):
        https_profile("bad", max_redirects=-1)
    with pytest.raises(StorageConfigError, match="timeout_s"):
        https_profile("bad", timeout_s=0)


def test_verified_mirrors_failover_policy_and_equal_size_corruption(tmp_path):
    orig_https, _ = storage.resolve_provider(storage.ref("https://example.com/a"))
    server = _FakeHttpServer()
    good_bytes = b"VERIFIED_DATA_0123456789"
    bad_same_size = b"CORRUPTED_DATA_987654321"  # exact same byte length!
    assert len(good_bytes) == len(bad_same_size)
    good_digest = compute_sha256_bytes(good_bytes)

    server.add_object("https://broken.example.com/data.bin", b"", status_override=503)
    server.add_object("https://disallowed.evil.net/data.bin", good_bytes)
    server.add_object("https://corrupt.example.com/data.bin", bad_same_size, etag='"same-etag"')
    server.add_object("https://good.example.com/data.bin", good_bytes, etag='"same-etag"')

    try:
        storage.register_provider(HttpsStorageProvider(transport=server.transport), replace=True)
        mirrors = MirrorSet(
            locations=(
                storage.ref("https://broken.example.com/data.bin"),
                storage.ref("https://disallowed.evil.net/data.bin"),
                storage.ref("https://corrupt.example.com/data.bin"),
                storage.ref("https://good.example.com/data.bin"),
            ),
            digest=good_digest,
            allowed_schemes=("https",),
            allowed_hosts=(
                "broken.example.com",
                "corrupt.example.com",
                "good.example.com",
            ),
        )

        # Materialize skips broken (503), skips disallowed host, rejects equal-size bad digest,
        # and succeeds on the verified good mirror!
        out_path = tmp_path / "verified.bin"
        res = mirrors.materialize(out_path)
        assert out_path.read_bytes() == good_bytes
        assert res.source_uri == "https://good.example.com/data.bin"
        assert res.whole_file_verified is True
        assert res.digest == good_digest
        assert [a.outcome for a in res.attempts] == [
            "failed",
            "disallowed",
            "digest_mismatch",
            "succeeded",
        ]

        # Bounded read never claims whole_file_verified
        chunk, range_res = mirrors.open_read(offset=0, length=8)
        assert len(chunk) == 8
        assert range_res.whole_file_verified is False
        assert range_res.digest is None

        # When only bad mirror exists, existing good file is NEVER overwritten!
        bad_only = MirrorSet(
            locations=(storage.ref("https://corrupt.example.com/data.bin"),),
            digest=good_digest,
        )
        with pytest.raises(StorageIntegrityError):
            bad_only.materialize(out_path, overwrite=True)
        assert out_path.read_bytes() == good_bytes

        # MirrorSet validation
        with pytest.raises(StorageConfigError, match="at least one"):
            MirrorSet(locations=(), digest=good_digest)
        with pytest.raises(StoragePermissionError, match="placement policy"):
            MirrorSet(
                locations=(storage.ref("https://disallowed.evil.net/data.bin"),),
                digest=good_digest,
                allowed_hosts=("good.example.com",),
            ).materialize(tmp_path / "none.bin")
    finally:
        storage.register_provider(orig_https, replace=True)


def test_input_cache_resumable_offline_validator_change_and_profile_isolation(tmp_path):
    orig_https, _ = storage.resolve_provider(storage.ref("https://example.com/a"))
    server = _FakeHttpServer()
    payload = b"ABCDEFGHIJKLMNOPQRSTUVWX" * 10  # 240 bytes
    digest = compute_sha256_bytes(payload)
    url = "https://cache.example.com/dataset.bin"
    server.add_object(url, payload, etag='"v1"')

    prof_a = https_profile("prof-a")
    prof_b = https_profile("prof-b")
    storage.register_profile(prof_a, replace=True)
    storage.register_profile(prof_b, replace=True)
    try:
        storage.register_provider(HttpsStorageProvider(transport=server.transport), replace=True)
        cache = InputCache(tmp_path / "cache", chunk_size=64)
        ref_a = storage.ref(url, profile="prof-a", digest=digest)
        ref_b = storage.ref(url, profile="prof-b", digest=digest)

        # 1. Cold-cache offline mode fails with ZERO network requests!
        req_count = len(server.requests)
        with pytest.raises(StorageNotFoundError, match="offline mode"):
            cache.fetch(ref_a, offline=True)
        assert len(server.requests) == req_count

        # 2. Interrupt full download midway (budget=100 bytes -> 64 bytes written before stop)
        with pytest.raises(StorageTransientError, match="Download interrupted"):
            cache.fetch(ref_a, max_bytes_this_attempt=64)

        # 3. Resume download -> resumes from 64 bytes and transfers only remaining 176 bytes!
        resumed = cache.fetch(ref_a)
        assert resumed.from_cache is False
        assert resumed.resumed_from_bytes == 64
        assert resumed.bytes_transferred == len(payload) - 64
        assert resumed.digest == digest
        assert resumed.path.read_bytes() == payload

        # 4. Offline reuse hits cache with ZERO network requests!
        reqs_before_offline = len(server.requests)
        hit = cache.fetch(ref_a, offline=True)
        assert hit.from_cache is True
        assert hit.bytes_transferred == 0
        assert hit.path == resumed.path
        assert len(server.requests) == reqs_before_offline

        # 5. Profile isolation: prof-b has a distinct cache key and misses offline!
        assert cache.cache_key_for(ref_a) != cache.cache_key_for(ref_b)
        with pytest.raises(StorageNotFoundError, match="offline mode"):
            cache.fetch(ref_b, offline=True)

        # 6. Changed validator invalidates stale partial file and restarts cleanly from byte 0
        with pytest.raises(StorageTransientError, match="Download interrupted"):
            cache.fetch(ref_b, max_bytes_this_attempt=64)
        new_payload = b"0123456789" * 24  # same 240 bytes, new content + new ETag
        new_digest = compute_sha256_bytes(new_payload)
        server.add_object(url, new_payload, etag='"v2"')
        ref_b_v2 = storage.ref(url, profile="prof-b", digest=new_digest)
        # Force same key scenario via unpinned ref to exercise partial invalidation
        ref_b_unpinned = storage.ref(url, profile="prof-b")
        server.add_object(url, payload, etag='"v1"')
        with pytest.raises(StorageTransientError, match="Download interrupted"):
            cache.fetch(ref_b_unpinned, max_bytes_this_attempt=64)
        server.add_object(url, new_payload, etag='"v2"')
        restarted = cache.fetch(ref_b_unpinned)
        assert restarted.resumed_from_bytes == 0  # invalidated stale v1 partial!
        assert restarted.bytes_transferred == len(new_payload)
        assert restarted.digest == new_digest

        # 7. MirrorSet + InputCache integration + copy_to
        mirror = MirrorSet(locations=(ref_b_v2,), digest=new_digest)
        m_res = cache.copy_to(mirror, tmp_path / "exported.bin")
        assert (tmp_path / "exported.bin").read_bytes() == new_payload
        assert m_res.from_cache is False
        # Second copy_to is a pure cache hit
        m_hit = cache.copy_to(mirror, tmp_path / "exported.bin", offline=True, overwrite=True)
        assert m_hit.from_cache is True and m_hit.bytes_transferred == 0

        # Bad digest never replaces verified cache entry
        bad_ref = storage.ref(url, profile="prof-a", digest=compute_sha256_bytes(b"wrong"))
        with pytest.raises(StorageIntegrityError):
            cache.fetch(bad_ref)
        # Original verified ref_a entry is still intact offline
        assert cache.fetch(ref_a, offline=True).path.read_bytes() == payload
    finally:
        storage.register_provider(orig_https, replace=True)
        storage.unregister_profile("prof-a")
        storage.unregister_profile("prof-b")


def test_https_mirrors_and_cache_additional_error_branches(tmp_path):
    server = _FakeHttpServer()
    payload = b"0123456789"
    # Various malformed responses
    server.add_object("https://e.example.com/no-cr", payload, bad_content_range="invalid-cr")
    server.add_object(
        "https://e.example.com/end-lt-start", payload, bad_content_range="bytes 5-2/10"
    )
    server.add_object(
        "https://e.example.com/end-ge-total", payload, bad_content_range="bytes 0-10/10"
    )
    server.add_object("https://e.example.com/too-long", payload, bad_content_range="bytes 0-9/10")
    server.add_object("https://e.example.com/too-short", payload, bad_content_range="bytes 0-2/10")
    server.add_object("https://e.example.com/weird-status", payload, status_override=418)
    server.add_redirect("https://e.example.com/no-loc", "")
    server.add_redirect("https://e.example.com/ftp-redir", "ftp://e.example.com/x")

    provider = HttpsStorageProvider(transport=server.transport)

    with pytest.raises(StorageIntegrityError, match="Invalid Content-Range"):
        provider.open_read(storage.ref("https://e.example.com/no-cr"), offset=0, length=4)
    with pytest.raises(StorageIntegrityError, match="Invalid Content-Range interval"):
        provider.open_read(storage.ref("https://e.example.com/end-lt-start"), offset=5, length=2)
    with pytest.raises(StorageIntegrityError, match="exceeds total length"):
        provider.open_read(storage.ref("https://e.example.com/end-ge-total"), offset=0, length=4)
    with pytest.raises(StorageIntegrityError, match="exceeds requested length"):
        provider.open_read(storage.ref("https://e.example.com/too-long"), offset=0, length=4)
    with pytest.raises(StorageIntegrityError, match="returned 3 bytes, expected 5"):
        provider.open_read(storage.ref("https://e.example.com/too-short"), offset=0, length=5)
    with pytest.raises(StorageIntegrityError, match="Unexpected HTTP 418"):
        provider.stat(storage.ref("https://e.example.com/weird-status"))
    with pytest.raises(StorageIntegrityError, match="missing Location"):
        provider.stat(storage.ref("https://e.example.com/no-loc"))
    with pytest.raises(StoragePermissionError, match="unsupported scheme"):
        provider.stat(storage.ref("https://e.example.com/ftp-redir"))
    with pytest.raises(StorageConfigError, match="offset"):
        provider.open_read(storage.ref("https://e.example.com/no-cr"), offset=-1)
    with pytest.raises(StorageConfigError, match="length"):
        provider.open_read(storage.ref("https://e.example.com/no-cr"), length=-1)

    # Missing auth env var raises StoragePermissionError
    missing_auth = https_profile("missing-auth", auth_header_env="RUNPLZ_UNSET_HTTPS_TOKEN_XYZ")
    storage.register_profile(missing_auth, replace=True)
    try:
        with pytest.raises(StoragePermissionError, match="is not set"):
            provider.stat(
                storage.ref("https://e.example.com/no-cr", profile="missing-auth"),
                profile=missing_auth,
            )
    finally:
        storage.unregister_profile("missing-auth")

    # Open-ended range read & MirrorSet policy for scheme/profile
    server.add_object("https://e.example.com/full", payload)
    with provider.open_read(storage.ref("https://e.example.com/full"), offset=6) as r:
        assert r.read() == b"6789"
    with provider.open_read(storage.ref("https://e.example.com/full")) as r:
        assert r.read() == payload

    # MirrorSet open_read all-disallowed & failed
    good_d = compute_sha256_bytes(payload)
    m_dis = MirrorSet(
        locations=(storage.ref("https://e.example.com/full"),),
        digest=good_d,
        allowed_schemes=("s3",),
        allowed_profiles=("p1",),
    )
    with pytest.raises(StoragePermissionError, match="placement policy"):
        m_dis.open_read(offset=0, length=2)

    # Cache copy_to overwrite=False conflict + corrupted cache metadata self-heal
    orig_https, _ = storage.resolve_provider(storage.ref("https://e.example.com/full"))
    try:
        storage.register_provider(provider, replace=True)
        cache = InputCache(tmp_path / "cache2")
        ref = storage.ref("https://e.example.com/full", digest=good_d)
        dst = tmp_path / "out.bin"
        res = cache.copy_to(ref, dst)
        with pytest.raises(StorageConflictError, match="already exists"):
            cache.copy_to(ref, dst, overwrite=False)
        # Corrupt the cached blob -> cache detects digest mismatch and refetches cleanly!
        res.path.write_bytes(b"TAMPERED!!")
        healed = cache.fetch(ref)
        assert healed.from_cache is False
        assert healed.path.read_bytes() == payload
    finally:
        storage.register_provider(orig_https, replace=True)


def test_https_default_stream_transport_retries_transient_dns_failure(monkeypatch):
    """#355: HTTPS default transport retries transient DNS/socket faults with backoff."""
    import io
    import socket
    import urllib.error
    from unittest import mock

    from runplz.storage import https as https_mod

    sleeps: list[float] = []
    monkeypatch.setattr(https_mod.time, "sleep", sleeps.append)

    class _FakeResp:
        status = 200
        headers = {"Content-Length": "2"}

        def __init__(self):
            self._buf = io.BytesIO(b"ok")

        def read(self, n=-1):
            return self._buf.read(n)

        def close(self):
            pass

    calls = {"n": 0}

    class _FakeOpener:
        def open(self, req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.URLError(
                    socket.gaierror(-3, "Temporary failure in name resolution")
                )
            return _FakeResp()

    with mock.patch.object(https_mod.urllib.request, "build_opener", return_value=_FakeOpener()):
        resp = https_mod._default_stream_transport("GET", "https://example.test/file", {}, 5.0)
    assert resp.status == 200 and resp.body.read() == b"ok"
    assert calls["n"] == 2 and sleeps == [0.25]
