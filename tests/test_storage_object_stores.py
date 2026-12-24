"""Offline contract tests for S3, GCS, Cloudflare R2, and Backblaze B2 profiles (#211)."""

from __future__ import annotations

import base64
import hashlib
import json
import urllib.parse
from datetime import datetime, timezone
from typing import Any

import pytest

from runplz import App, Image, storage
from runplz.storage import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
    b2_profile,
    compute_sha256_bytes,
    gcs_profile,
    r2_profile,
    s3_profile,
    sign_sigv4,
)


class _FakeS3Transport:
    """In-memory multi-endpoint S3-compatible HTTP server for offline contract testing."""

    def __init__(self, *, require_auth_hosts: set[str] | None = None):
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.require_auth_hosts = require_auth_hosts or set()
        self.ignore_range = False
        self.force_status: int | None = None
        self._ver = 0

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: int,
    ) -> HttpResponse:
        self.requests.append((method, url, dict(headers)))
        if self.force_status is not None:
            code = self.force_status
            self.force_status = None
            return HttpResponse(code, {}, b"forced")

        parsed = urllib.parse.urlsplit(url)
        host = parsed.netloc
        auth = headers.get("Authorization") or ""
        if host in self.require_auth_hosts and not auth.startswith("AWS4-HMAC-SHA256 "):
            return HttpResponse(403, {}, b"<Error><Code>AccessDenied</Code></Error>")

        qs = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        path = urllib.parse.unquote(parsed.path).lstrip("/")

        # ListObjectsV2
        if method == "GET" and qs.get("list-type") == "2":
            prefix = qs.get("prefix", "")
            max_keys = int(qs.get("max-keys", "1000"))
            start = int(qs.get("continuation-token", "0"))
            bucket_prefix = path.rstrip("/")
            keys = []
            for (h, p), obj in sorted(self.objects.items()):
                if h != host:
                    continue
                if bucket_prefix:
                    if not p.startswith(bucket_prefix + "/"):
                        continue
                    rel = p[len(bucket_prefix) + 1 :]
                else:
                    rel = p
                if rel.startswith(prefix):
                    keys.append((rel, obj))
            sliced = keys[start : start + max_keys]
            trunc = start + max_keys < len(keys)
            items_xml = "".join(
                f"<Contents><Key>{k}</Key><Size>{len(o['data'])}</Size>"
                f'<ETag>"{o["etag"]}"</ETag><LastModified>2026-12-14T00:00:00Z</LastModified></Contents>'
                for k, o in sliced
            )
            next_xml = (
                f"<NextContinuationToken>{start + max_keys}</NextContinuationToken>"
                if trunc
                else ""
            )
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<IsTruncated>{'true' if trunc else 'false'}</IsTruncated>"
                f"{next_xml}{items_xml}</ListBucketResult>"
            ).encode("utf-8")
            return HttpResponse(200, {"content-type": "application/xml"}, xml)

        key_id = (host, path)

        if method == "PUT":
            copy_src = headers.get("x-amz-copy-source")
            if copy_src is not None:
                src_path = urllib.parse.unquote(copy_src.split("?", 1)[0]).lstrip("/")
                src_obj = self.objects.get((host, src_path))
                if src_obj is None and "/" in src_path:
                    src_bucket, _, src_key = src_path.partition("/")
                    if host.startswith(f"{src_bucket}."):
                        src_obj = self.objects.get((host, src_key))
                if src_obj is None:
                    return HttpResponse(404, {}, b"Not Found")
                payload = src_obj["data"]
                sha = src_obj["sha256"]
            else:
                payload = body or b""
                sha = headers.get("x-amz-meta-runplz-sha256") or compute_sha256_bytes(payload)

            existing = self.objects.get(key_id)
            if headers.get("If-None-Match") == "*" and existing is not None:
                return HttpResponse(412, {}, b"PreconditionFailed")
            if_match = headers.get("If-Match")
            if if_match is not None and (existing is None or existing["version"] != if_match):
                return HttpResponse(412, {}, b"PreconditionFailed")

            self._ver += 1
            ver = f"s3v{self._ver}"
            etag = hashlib.md5(payload).hexdigest()
            self.objects[key_id] = {
                "data": payload,
                "version": ver,
                "etag": etag,
                "sha256": sha,
            }
            return HttpResponse(200, {"etag": f'"{etag}"', "x-amz-version-id": ver}, b"")

        obj = self.objects.get(key_id)
        if obj is None:
            return HttpResponse(404, {}, b"NoSuchKey")
        req_ver = qs.get("versionId")
        if req_ver and req_ver != obj["version"]:
            return HttpResponse(404, {}, b"NoSuchVersion")

        if method == "HEAD":
            sha_b64 = base64.b64encode(hashlib.sha256(obj["data"]).digest()).decode("ascii")
            return HttpResponse(
                200,
                {
                    "content-length": str(len(obj["data"])),
                    "etag": f'"{obj["etag"]}"',
                    "x-amz-version-id": obj["version"],
                    "x-amz-checksum-sha256": sha_b64,
                    "last-modified": "Mon, 14 Dec 2026 00:00:00 GMT",
                },
                b"",
            )

        if method == "GET":
            rng = headers.get("Range")
            if rng and not self.ignore_range:
                span = rng.replace("bytes=", "")
                start_s, end_s = span.split("-", 1)
                start_i = int(start_s)
                total = len(obj["data"])
                end_i = min(total - 1, int(end_s)) if end_s else total - 1
                if start_i >= total:
                    return HttpResponse(416, {}, b"InvalidRange")
                chunk = obj["data"][start_i : end_i + 1]
                return HttpResponse(
                    206,
                    {
                        "content-range": f"bytes {start_i}-{end_i}/{total}",
                        "content-length": str(len(chunk)),
                    },
                    chunk,
                )
            return HttpResponse(
                200,
                {"content-length": str(len(obj["data"])), "etag": f'"{obj["etag"]}"'},
                obj["data"],
            )

        return HttpResponse(501, {}, b"NotImplemented")


class _FakeGCSTransport:
    """In-memory Google Cloud Storage JSON API server for offline contract testing."""

    def __init__(self, *, require_auth: bool = False):
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.require_auth = require_auth
        self._gen = 100

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: int,
    ) -> HttpResponse:
        self.requests.append((method, url, dict(headers)))
        if self.require_auth and not (headers.get("Authorization") or "").startswith("Bearer "):
            return HttpResponse(401, {}, b"Unauthorized")

        parsed = urllib.parse.urlsplit(url)
        qs = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        parts = [p for p in parsed.path.split("/") if p]

        # Upload: /upload/storage/v1/b/{bucket}/o
        if method == "POST" and parts[:4] == ["upload", "storage", "v1", "b"]:
            bucket = parts[4]
            name = qs["name"]
            existing = self.objects.get((bucket, name))
            igm = qs.get("ifGenerationMatch")
            if igm == "0" and existing is not None:
                return HttpResponse(412, {}, b"Precondition Failed")
            if igm is not None and igm != "0":
                if existing is None or existing["generation"] != igm:
                    return HttpResponse(412, {}, b"Precondition Failed")
            self._gen += 1
            gen = str(self._gen)
            payload = body or b""
            sha = headers.get("x-goog-meta-runplz-sha256") or compute_sha256_bytes(payload)
            self.objects[(bucket, name)] = {
                "data": payload,
                "generation": gen,
                "etag": f"etag-{gen}",
                "sha256": sha,
            }
            return HttpResponse(
                200,
                {"content-type": "application/json"},
                json.dumps({"name": name, "generation": gen, "etag": f"etag-{gen}"}).encode(),
            )

        # Rewrite/copy: /storage/v1/b/{sb}/o/{sk}/rewriteTo/b/{db}/o/{dk}
        if method == "POST" and "rewriteTo" in parts:
            sb = parts[3]
            sk = urllib.parse.unquote(parts[5])
            db = parts[8]
            dk = urllib.parse.unquote(parts[10])
            src = self.objects.get((sb, sk))
            if src is None:
                return HttpResponse(404, {}, b"Not Found")
            existing = self.objects.get((db, dk))
            if qs.get("ifGenerationMatch") == "0" and existing is not None:
                return HttpResponse(412, {}, b"Precondition Failed")
            self._gen += 1
            gen = str(self._gen)
            self.objects[(db, dk)] = {
                "data": src["data"],
                "generation": gen,
                "etag": f"etag-{gen}",
                "sha256": src["sha256"],
            }
            return HttpResponse(
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "resource": {
                            "bucket": db,
                            "name": dk,
                            "size": str(len(src["data"])),
                            "generation": gen,
                            "etag": f"etag-{gen}",
                        },
                    }
                ).encode(),
            )

        # List: /storage/v1/b/{bucket}/o
        if method == "GET" and len(parts) == 5 and parts[4] == "o":
            bucket = parts[3]
            prefix = qs.get("prefix", "")
            max_results = int(qs.get("maxResults", "1000"))
            start = int(qs.get("pageToken", "0"))
            matches = [
                (k, o)
                for (b, k), o in sorted(self.objects.items())
                if b == bucket and k.startswith(prefix)
            ]
            sliced = matches[start : start + max_results]
            trunc = start + max_results < len(matches)
            resp_obj: dict[str, Any] = {
                "items": [
                    {
                        "name": k,
                        "size": str(len(o["data"])),
                        "generation": o["generation"],
                        "etag": o["etag"],
                        "metadata": {"runplz-sha256": o["sha256"]},
                    }
                    for k, o in sliced
                ]
            }
            if trunc:
                resp_obj["nextPageToken"] = str(start + max_results)
            return HttpResponse(200, {}, json.dumps(resp_obj).encode())

        # Stat or media download: /storage/v1/b/{bucket}/o/{key}
        if method == "GET" and len(parts) == 6 and parts[4] == "o":
            bucket = parts[3]
            key = urllib.parse.unquote(parts[5])
            obj = self.objects.get((bucket, key))
            if obj is None:
                return HttpResponse(404, {}, b"Not Found")
            if qs.get("alt") == "media":
                rng = headers.get("Range")
                if rng:
                    start_s, end_s = rng.replace("bytes=", "").split("-", 1)
                    s_i = int(start_s)
                    total = len(obj["data"])
                    e_i = min(total - 1, int(end_s)) if end_s else total - 1
                    chunk = obj["data"][s_i : e_i + 1]
                    return HttpResponse(206, {"content-range": f"bytes {s_i}-{e_i}/{total}"}, chunk)
                return HttpResponse(200, {}, obj["data"])
            meta = {
                "name": key,
                "size": str(len(obj["data"])),
                "generation": obj["generation"],
                "etag": obj["etag"],
                "contentType": "application/octet-stream",
                "updated": "2026-12-14T00:00:00Z",
                "metadata": {"runplz-sha256": obj["sha256"]},
            }
            return HttpResponse(200, {}, json.dumps(meta).encode())

        return HttpResponse(501, {}, b"Not Implemented")


# ---------------------------------------------------------------------------
# Profile builders & SigV4 tests
# ---------------------------------------------------------------------------


def test_profile_builders_and_validation():
    p_s3 = s3_profile("pub", region="us-west-2", anonymous=True)
    assert p_s3.scheme == "s3" and p_s3.anonymous is True

    p_r2 = r2_profile("my-r2", account_id="acct42")
    assert p_r2.endpoint == "https://acct42.r2.cloudflarestorage.com"
    assert p_r2.region == "auto" and p_r2.addressing_style == "path"

    p_b2 = b2_profile("my-b2", region="us-west-004")
    assert p_b2.endpoint == "https://s3.us-west-004.backblazeb2.com"

    p_gcs = gcs_profile("my-gcs", project="proj-1", anonymous=True)
    assert p_gcs.scheme == "gs" and p_gcs.project == "proj-1"

    with pytest.raises(StorageConfigError):
        s3_profile("bad", addressing_style="weird")
    with pytest.raises(StorageConfigError):
        r2_profile("bad", account_id="  ")
    with pytest.raises(StorageConfigError):
        b2_profile("bad", region="")


def test_sigv4_produces_deterministic_signature_and_includes_session_token():
    now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    signed = sign_sigv4(
        method="GET",
        url="https://acct.r2.cloudflarestorage.com/bucket/key?list-type=2&prefix=a",
        headers={},
        payload_sha256=hashlib.sha256(b"").hexdigest(),
        access_key="AKIA_TEST",
        secret_key="SECRET_TEST",
        region="auto",
        session_token="TOK123",
        now=now,
    )
    assert signed["x-amz-date"] == "20261214T120000Z"
    assert signed["x-amz-security-token"] == "TOK123"
    assert "Credential=AKIA_TEST/20261214/auto/s3/aws4_request" in signed["Authorization"]
    assert "SECRET_TEST" not in signed["Authorization"]


# ---------------------------------------------------------------------------
# S3 / R2 / B2 shared contract & multi-profile isolation (#211 acceptance)
# ---------------------------------------------------------------------------


def test_s3_anonymous_public_reads_and_private_no_silent_downgrade(monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("PRIV_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("PRIV_SECRET_ACCESS_KEY", raising=False)

    transport = _FakeS3Transport(require_auth_hosts={"priv-bucket.s3.us-east-1.amazonaws.com"})
    transport.objects[("pub-bucket.s3.us-east-1.amazonaws.com", "hello.bin")] = {
        "data": b"0123456789abcdef",
        "version": "v1",
        "etag": "opaque-etag-not-sha256",
        "sha256": compute_sha256_bytes(b"0123456789abcdef"),
    }

    prov = S3CompatibleProvider(name="s3_test", schemes=("s3t",), transport=transport)
    storage.register_provider(prov, replace=True)
    pub_prof = storage.StorageProfile(
        name="s3t-public", provider="s3_test", scheme="s3t", region="us-east-1", anonymous=True
    )
    priv_prof = storage.StorageProfile(
        name="s3t-private",
        provider="s3_test",
        scheme="s3t",
        region="us-east-1",
        anonymous=False,
        credentials_env_prefix="PRIV_",
    )
    storage.register_profile(pub_prof, replace=True)
    storage.register_profile(priv_prof, replace=True)
    try:
        # Unsigned anonymous read succeeds with zero credentials
        pub_ref = storage.ref("s3t://pub-bucket/hello.bin", profile="s3t-public")
        assert pub_ref.stat().size == 16
        assert pub_ref.open("rb", offset=4, length=6).read() == b"456789"
        assert "Authorization" not in transport.requests[-1][2]

        # Private profile with missing creds raises StoragePermissionError immediately
        # and NEVER sends an unsigned request.
        before = len(transport.requests)
        priv_ref = storage.ref("s3t://priv-bucket/hello.bin", profile="s3t-private")
        with pytest.raises(StoragePermissionError, match="never silently retry anonymously"):
            priv_ref.stat()
        assert len(transport.requests) == before
    finally:
        storage.unregister_profile("s3t-public")
        storage.unregister_profile("s3t-private")
        storage.unregister_provider("s3_test")


def test_two_s3_compatible_profiles_same_bucket_key_stay_isolated(monkeypatch, tmp_path):
    """Acceptance #211: identical bucket/key on two different endpoints stay isolated."""
    monkeypatch.setenv("ACCT_A_ACCESS_KEY_ID", "KEY_A")
    monkeypatch.setenv("ACCT_A_SECRET_ACCESS_KEY", "SECRET_A")
    monkeypatch.setenv("ACCT_B_ACCESS_KEY_ID", "KEY_B")
    monkeypatch.setenv("ACCT_B_SECRET_ACCESS_KEY", "SECRET_B")

    transport = _FakeS3Transport(
        require_auth_hosts={"a.r2.cloudflarestorage.com", "b.r2.cloudflarestorage.com"}
    )
    prov = S3CompatibleProvider(name="r2_iso", schemes=("r2iso",), transport=transport)
    storage.register_provider(prov, replace=True)
    prof_a = storage.StorageProfile(
        name="r2-a",
        provider="r2_iso",
        scheme="r2iso",
        endpoint="https://a.r2.cloudflarestorage.com",
        account_id="a",
        region="auto",
        addressing_style="path",
        credentials_env_prefix="ACCT_A_",
    )
    prof_b = storage.StorageProfile(
        name="r2-b",
        provider="r2_iso",
        scheme="r2iso",
        endpoint="https://b.r2.cloudflarestorage.com",
        account_id="b",
        region="auto",
        addressing_style="path",
        credentials_env_prefix="ACCT_B_",
    )
    storage.register_profile(prof_a, replace=True)
    storage.register_profile(prof_b, replace=True)
    try:
        ref_a = storage.ref("r2iso://shared-bucket/model.bin", profile="r2-a")
        ref_b = storage.ref("r2iso://shared-bucket/model.bin", profile="r2-b")

        ref_a.put(b"payload-from-account-a")
        ref_b.put(b"payload-from-account-b")

        assert ref_a.open("rb").read() == b"payload-from-account-a"
        assert ref_b.open("rb").read() == b"payload-from-account-b"

        # Cross-endpoint copy streams between endpoints without mixing credentials
        ref_b_copy = storage.ref("r2iso://shared-bucket/from-a.bin", profile="r2-b")
        ref_a.copy_to(ref_b_copy, overwrite=True)
        assert ref_b_copy.open("rb").read() == b"payload-from-account-a"

        # Verify Authorization headers used separate keys per host and secrets never leaked
        a_reqs = [h for _, u, h in transport.requests if "a.r2.cloudflarestorage.com" in u]
        b_reqs = [h for _, u, h in transport.requests if "b.r2.cloudflarestorage.com" in u]
        assert all("Credential=KEY_A/" in h["Authorization"] for h in a_reqs)
        assert all("Credential=KEY_B/" in h["Authorization"] for h in b_reqs)

        # Materialize with digest verification
        m = storage.ref(ref_a, digest=compute_sha256_bytes(b"payload-from-account-a")).materialize(
            tmp_path / "a.bin"
        )
        assert m.local_path.read_bytes() == b"payload-from-account-a"
    finally:
        storage.unregister_profile("r2-a")
        storage.unregister_profile("r2-b")
        storage.unregister_provider("r2_iso")


def test_s3_pagination_range_errors_conflicts_and_fault_classification(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AK")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SK")

    transport = _FakeS3Transport()
    prov = S3CompatibleProvider(name="s3_ops", schemes=("s3ops",), transport=transport)
    storage.register_provider(prov, replace=True)
    try:
        root = storage.ref("s3ops://bkt/runs/", kind="prefix")
        for i in range(5):
            root.join(f"item-{i}.txt").put(f"val-{i}".encode())

        p1 = root.list(page_size=2)
        assert len(p1.entries) == 2 and p1.truncated is True and p1.next_token is not None
        assert len(list(root.iter_list(page_size=2))) == 5

        item0 = root.join("item-0.txt")
        info = item0.stat()
        # Same-endpoint native server-side copy
        copied = item0.copy_to(root.join("copied.txt"), overwrite=True)
        assert copied.size == 5

        # Conditional write conflict (412 -> StorageConflictError)
        with pytest.raises(StorageConflictError):
            item0.put(b"new", if_none_match=True)
        with pytest.raises(StorageConflictError):
            item0.put(b"new", if_match="wrong-ver")
        updated = item0.put(b"updated", if_match=info.version)
        assert updated.size == 7

        # Server ignoring Range (200 instead of 206) fails safely without reading full body
        transport.ignore_range = True
        with pytest.raises(StorageUnsupportedError, match="ignored byte Range"):
            item0.open("rb", offset=1, length=3)
        transport.ignore_range = False

        # Status classification: 404, 403, 501, 503(retryable)
        with pytest.raises(StorageNotFoundError):
            root.join("missing.txt").stat()
        transport.force_status = 403
        with pytest.raises(StoragePermissionError):
            item0.stat()
        transport.force_status = 501
        with pytest.raises(StorageUnsupportedError):
            item0.stat()
        transport.force_status = 503
        with pytest.raises(StorageTransientError) as exc_info:
            item0.stat()
        assert exc_info.value.retryable is True

        # Expected digest mismatch fails integrity
        bad = "sha256:" + ("f" * 64)
        with pytest.raises(StorageIntegrityError):
            storage.ref(item0, digest=bad).stat()
    finally:
        storage.unregister_provider("s3_ops")


def test_gcs_provider_contract_anonymous_pagination_generations_and_copy(monkeypatch, tmp_path):
    monkeypatch.setenv("GCS_ACCESS_TOKEN", "fake-oauth-token")
    transport = _FakeGCSTransport(require_auth=True)
    prov = GCSProvider(transport=transport)
    storage.register_provider(prov, replace=True)
    try:
        root = storage.ref("gs://my-gcs-bucket/exp/", kind="prefix")
        info1 = root.join("a.bin").put(b"abcdefghij", if_none_match=True)
        assert info1.version is not None
        root.join("b.bin").put(b"12345")
        root.join("c.bin").put(b"67890")

        # Generation conflict on if_none_match / wrong generation
        with pytest.raises(StorageConflictError):
            root.join("a.bin").put(b"overwrite", if_none_match=True)
        with pytest.raises(StorageConflictError):
            root.join("a.bin").put(b"overwrite", if_match="999999")

        # Matching generation succeeds
        info2 = root.join("a.bin").put(b"ABCDEFGHIJ", if_match=info1.version)
        assert info2.version != info1.version

        # Paginated listing
        p1 = root.list(page_size=2)
        assert len(p1.entries) == 2 and p1.truncated is True
        assert len(list(root.iter_list(page_size=2))) == 3

        # Bounded range read & materialize
        assert root.join("a.bin").open("rb", offset=2, length=4).read() == b"CDEF"
        mat = root.join("a.bin").materialize(tmp_path / "a.bin")
        assert mat.local_path.read_bytes() == b"ABCDEFGHIJ"

        # Native GCS rewriteTo copy
        copied = root.join("a.bin").copy_to(root.join("a-copy.bin"), overwrite=True)
        assert copied.size == 10

        # Anonymous profile sends no Authorization header
        anon = gcs_profile("gcs-pub", anonymous=True)
        storage.register_profile(anon, replace=True)
        transport.require_auth = False
        try:
            pub_ref = storage.ref("gs://my-gcs-bucket/exp/a.bin", profile="gcs-pub")
            assert pub_ref.open("rb").read() == b"ABCDEFGHIJ"
            assert "Authorization" not in transport.requests[-1][2]
        finally:
            storage.unregister_profile("gcs-pub")
    finally:
        # Restore default built-in GCSProvider
        storage.register_provider(GCSProvider(), replace=True)


def test_r2_accessible_from_non_cloudflare_worker(monkeypatch):
    """Acceptance #211: R2 works cleanly inside a non-Cloudflare worker (e.g. local)."""
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "R2KEY")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "R2SECRET")

    transport = _FakeS3Transport(require_auth_hosts={"acct99.r2.cloudflarestorage.com"})
    r2_prov = S3CompatibleProvider(name="r2", schemes=("r2",), transport=transport)
    storage.register_provider(r2_prov, replace=True)
    prof = r2_profile("shared-r2", account_id="acct99")
    storage.register_profile(prof, replace=True)
    try:
        app = App("non-cf-worker")

        @app.function(image=Image.from_registry("python:3.12-slim"))
        def read_and_publish():
            src = storage.ref("r2://datasets/input.txt", profile="shared-r2")
            dst = storage.ref("r2://datasets/output.txt", profile="shared-r2")
            data = src.open("rb").read()
            dst.put(data.upper())
            return dst.stat().digest

        storage.ref("r2://datasets/input.txt", profile="shared-r2").put(b"cross-cloud")
        digest = read_and_publish.local()
        assert digest == compute_sha256_bytes(b"CROSS-CLOUD")
        assert (
            storage.ref("r2://datasets/output.txt", profile="shared-r2").open("rb").read()
            == b"CROSS-CLOUD"
        )
    finally:
        storage.unregister_profile("shared-r2")
        storage.register_provider(S3CompatibleProvider(name="r2", schemes=("r2",)), replace=True)


def test_provider_capabilities_reported_separately_per_store():
    s3_caps = S3CompatibleProvider(name="s3", schemes=("s3",)).capabilities()
    r2_caps = S3CompatibleProvider(name="r2", schemes=("r2",)).capabilities()
    b2_caps = S3CompatibleProvider(name="b2", schemes=("b2",)).capabilities()
    gcs_caps = GCSProvider().capabilities()

    assert s3_caps.versioning is True and s3_caps.conditional_write is True
    assert r2_caps.versioning is False and r2_caps.mount is True
    assert b2_caps.conditional_write is False and b2_caps.mount is False
    assert "crc32c" in gcs_caps.checksums and gcs_caps.resume is True


def test_r2_b2_env_fallback_range_validation_and_urllib_transport_errors(monkeypatch, tmp_path):
    import urllib.error
    from unittest import mock

    from runplz.storage import object_store

    # Missing env vars for bare r2:// and b2:// fail clearly
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("B2_REGION", raising=False)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("B2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("B2_SECRET_ACCESS_KEY", "s")

    r2_p = S3CompatibleProvider(name="r2_env", schemes=("r2env",), transport=_FakeS3Transport())
    b2_p = S3CompatibleProvider(name="b2_env", schemes=("b2env",), transport=_FakeS3Transport())
    with pytest.raises(StorageConfigError, match="CLOUDFLARE_ACCOUNT_ID"):
        r2_p._endpoint_and_region(storage.StorageRef(scheme="r2", location="b/k"), None)
    with pytest.raises(StorageConfigError, match="B2_REGION"):
        b2_p._endpoint_and_region(storage.StorageRef(scheme="b2", location="b/k"), None)

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-env")
    monkeypatch.setenv("B2_REGION", "us-west-004")
    assert r2_p._endpoint_and_region(storage.StorageRef(scheme="r2", location="b/k"), None) == (
        "https://acct-env.r2.cloudflarestorage.com",
        "auto",
        "path",
    )
    assert b2_p._endpoint_and_region(storage.StorageRef(scheme="b2", location="b/k"), None) == (
        "https://s3.us-west-004.backblazeb2.com",
        "us-west-004",
        "path",
    )

    # Range response validation edge cases
    with pytest.raises(StorageIntegrityError, match="started at byte"):
        object_store._validate_range_response(
            HttpResponse(206, {"content-range": "bytes 5-9/20"}, b"12345"),
            offset=0,
            length=5,
            url="https://example.invalid/x",
        )
    with pytest.raises(StorageIntegrityError, match="did not match Content-Range span"):
        object_store._validate_range_response(
            HttpResponse(206, {"content-range": "bytes 0-9/20"}, b"123"),
            offset=0,
            length=10,
            url="https://example.invalid/x",
        )
    with pytest.raises(StorageIntegrityError, match="exceeding requested length"):
        object_store._validate_range_response(
            HttpResponse(206, {}, b"0123456789"),
            offset=0,
            length=4,
            url="https://example.invalid/x",
        )
    with pytest.raises(StorageConfigError, match="HTTP 416"):
        object_store._raise_for_http_status(
            HttpResponse(416, {}, b"range"), method="GET", url="https://example.invalid/x"
        )
    with pytest.raises(StorageConfigError, match="HTTP 418"):
        object_store._raise_for_http_status(
            HttpResponse(418, {}, b"teapot"), method="GET", url="https://example.invalid/x"
        )

    # urllib_transport wraps HTTPError and URLError cleanly
    with mock.patch.object(
        object_store.urllib.request,
        "urlopen",
        side_effect=urllib.error.URLError("offline"),
    ):
        with pytest.raises(StorageTransientError):
            object_store.urllib_transport("GET", "https://example.invalid/x", {}, None, 5)

    # Materialize skip & conflict + zero-length read on both S3 and GCS
    t_s3 = _FakeS3Transport()
    s3_p = S3CompatibleProvider(name="s3m", schemes=("s3m",), transport=t_s3)
    storage.register_provider(s3_p, replace=True)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    try:
        r = storage.ref("s3m://b/f.bin")
        r.put(b"hello")
        assert r.open("rb", length=0).read() == b""
        pinned = storage.ref(r, digest=compute_sha256_bytes(b"hello"))
        dest = tmp_path / "f.bin"
        assert pinned.materialize(dest).skipped is False
        assert pinned.materialize(dest, overwrite=False).skipped is True
        dest.write_bytes(b"other")
        with pytest.raises(StorageConflictError):
            pinned.materialize(dest, overwrite=False)
    finally:
        storage.unregister_provider("s3m")

    # GCS missing token, zero-length read, materialize skip/conflict, and cross-profile copy
    monkeypatch.delenv("GCS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_ACCESS_TOKEN", raising=False)
    with pytest.raises(StoragePermissionError, match="No bearer token"):
        object_store._resolve_gcs_token(None)

    monkeypatch.setenv("GCS_ACCESS_TOKEN", "tok")
    t_gcs = _FakeGCSTransport(require_auth=True)
    gcs_p = GCSProvider(transport=t_gcs)
    storage.register_provider(gcs_p, replace=True)
    p1 = gcs_profile("gcs-p1", endpoint="https://gcs1.example.invalid")
    p2 = gcs_profile("gcs-p2", endpoint="https://gcs2.example.invalid")
    storage.register_profile(p1, replace=True)
    storage.register_profile(p2, replace=True)
    try:
        g1 = storage.ref("gs://b/file.bin", profile="gcs-p1")
        g2 = storage.ref("gs://b/file.bin", profile="gcs-p2")
        g1.put(b"gcsdata")
        assert g1.open("rb", length=0).read() == b""
        g1.copy_to(g2, overwrite=True)
        assert g2.open("rb").read() == b"gcsdata"
        gpinned = storage.ref(g1, digest=compute_sha256_bytes(b"gcsdata"))
        gdest = tmp_path / "g.bin"
        assert gpinned.materialize(gdest).skipped is False
        assert gpinned.materialize(gdest, overwrite=False).skipped is True
        gdest.write_bytes(b"stale")
        with pytest.raises(StorageConflictError):
            gpinned.materialize(gdest, overwrite=False)
    finally:
        storage.unregister_profile("gcs-p1")
        storage.unregister_profile("gcs-p2")
        storage.register_provider(GCSProvider(), replace=True)


def test_urllib_transports_retry_transient_dns_and_socket_errors(monkeypatch):
    """#355: transient gaierror / connection resets retry with bounded backoff."""
    import socket
    from unittest import mock

    from runplz.storage import object_store

    sleeps: list[float] = []
    monkeypatch.setattr(object_store.time, "sleep", sleeps.append)

    class _Resp:
        status = 200
        headers = {"Content-Type": "application/octet-stream"}

        def __init__(self, payload: bytes):
            self._chunks = [payload, b""]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            return self._chunks.pop(0) if self._chunks else b""

        def close(self):
            pass

    dns_err = urllib.error.URLError(socket.gaierror(-3, "Temporary failure in name resolution"))
    calls = {"n": 0}

    def flaky_open(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise dns_err if calls["n"] == 1 else ConnectionResetError("reset")
        return _Resp(b"ok")

    with mock.patch.object(object_store.urllib.request, "urlopen", side_effect=flaky_open):
        resp = object_store.urllib_transport("GET", "https://storage.googleapis.com/x", {}, None, 5)
    assert resp.status == 200 and resp.body == b"ok"
    assert calls["n"] == 3 and sleeps == [0.25, 0.5]

    # Streaming transport also retries transient DNS lookup failures.
    calls["n"] = 0
    sleeps.clear()
    with mock.patch.object(object_store.urllib.request, "urlopen", side_effect=flaky_open):
        status, _, chunks = object_store.urllib_stream_transport(
            "GET", "https://storage.googleapis.com/x", {}, 5
        )
        assert status == 200 and b"".join(chunks) == b"ok"
    assert calls["n"] == 3 and sleeps == [0.25, 0.5]

    # POST retries pre-connect gaierror, but does not retry post-connect TimeoutError.
    post_calls = {"n": 0}
    sleeps.clear()

    def post_dns_then_ok(req, timeout=None):
        post_calls["n"] += 1
        if post_calls["n"] == 1:
            raise dns_err
        return _Resp(b"created")

    with mock.patch.object(object_store.urllib.request, "urlopen", side_effect=post_dns_then_ok):
        resp = object_store.urllib_transport("POST", "https://storage.googleapis.com/x", {}, b"d")
    assert resp.status == 200 and post_calls["n"] == 2 and sleeps == [0.25]

    timeout_calls = {"n": 0}
    sleeps.clear()

    def post_timeout(req, timeout=None):
        timeout_calls["n"] += 1
        raise TimeoutError("timed out after write")

    with mock.patch.object(object_store.urllib.request, "urlopen", side_effect=post_timeout):
        with pytest.raises(StorageTransientError):
            object_store.urllib_transport("POST", "https://storage.googleapis.com/x", {}, b"d")
    assert timeout_calls["n"] == 1 and sleeps == []
