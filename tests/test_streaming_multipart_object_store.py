"""Tests for streaming downloads and S3/R2/B2 multipart + GCS resumable uploads (#236)."""

from __future__ import annotations

import io
import json
import urllib.parse
import xml.etree.ElementTree as ET

import pytest

from runplz import storage
from runplz.storage import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    StorageIntegrityError,
    StorageNotFoundError,
    StorageTransientError,
    compute_sha256_bytes,
)
from runplz.storage import object_store as obj_mod


def test_s3_streaming_materialize_verifies_digest_and_cleans_up_on_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIASTREAM")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")

    chunks = [b"chunk-one-", b"chunk-two-", b"chunk-three"]
    full = b"".join(chunks)
    good_digest = compute_sha256_bytes(full)

    def fake_stream(method, url, headers, timeout):
        assert method == "GET"
        assert "Authorization" in headers
        return 200, {"content-length": str(len(full))}, iter(chunks)

    prov = S3CompatibleProvider(stream_transport=fake_stream)
    dest = tmp_path / "out.bin"
    res = prov.materialize(storage.ref("s3://bucket/obj.bin", digest=good_digest), dest)
    assert res.bytes_written == len(full)
    assert res.digest == good_digest
    assert dest.read_bytes() == full

    # Digest mismatch raises StorageIntegrityError and leaves NO temp/target file behind
    bad_dest = tmp_path / "corrupt.bin"
    with pytest.raises(StorageIntegrityError):
        prov.materialize(
            storage.ref("s3://bucket/obj.bin", digest="sha256:" + "0" * 64),
            bad_dest,
        )
    assert not bad_dest.exists()
    assert not list(tmp_path.glob(".runplz-tmp-*"))

    # HTTP 404 from stream transport maps to StorageNotFoundError
    prov_404 = S3CompatibleProvider(stream_transport=lambda m, u, h, t: (404, {}, iter([b"nope"])))
    with pytest.raises(StorageNotFoundError):
        prov_404.materialize(storage.ref("s3://bucket/missing.bin"), tmp_path / "m.bin")


def test_s3_multipart_upload_with_retry_complete_and_abort(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAMULTI")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")

    src_file = tmp_path / "large.bin"
    payload = b"A" * 100 + b"B" * 100 + b"C" * 50  # 250 bytes -> 3 parts of 100/100/50
    src_file.write_bytes(payload)
    expected_sha = compute_sha256_bytes(payload)

    state: dict = {
        "parts": {},
        "part2_attempts": 0,
        "completed_xml": None,
        "aborted": [],
        "init_headers": None,
    }

    def fake_s3(method, url, headers, body, timeout):
        qs = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query, keep_blank_values=True))
        if method == "POST" and "uploads" in qs:
            state["init_headers"] = dict(headers)
            return HttpResponse(
                200,
                {},
                b"<InitiateMultipartUploadResult><UploadId>up-123</UploadId></InitiateMultipartUploadResult>",
            )
        if method == "PUT" and "partNumber" in qs:
            assert qs["uploadId"] == "up-123"
            num = int(qs["partNumber"])
            if num == 2 and state["part2_attempts"] == 0:
                state["part2_attempts"] += 1
                return HttpResponse(503, {}, b"slow down")
            state["parts"][num] = body or b""
            return HttpResponse(200, {"etag": f'"etag-{num}"'}, b"")
        if method == "POST" and "uploadId" in qs:
            assert qs["uploadId"] == "up-123"
            state["completed_xml"] = (body or b"").decode("utf-8")
            assert headers.get("If-None-Match") == "*"
            return HttpResponse(
                200,
                {"x-amz-version-id": "v9"},
                b'<CompleteMultipartUploadResult><ETag>"final-etag-3"</ETag></CompleteMultipartUploadResult>',
            )
        if method == "DELETE" and "uploadId" in qs:
            state["aborted"].append(qs["uploadId"])
            return HttpResponse(204, {}, b"")
        raise AssertionError(f"unexpected S3 call: {method} {url}")

    prov = S3CompatibleProvider(
        transport=fake_s3,
        multipart_threshold=128,
        multipart_part_size=100,
    )
    info = prov.put(
        storage.ref("s3://bucket/large.bin"),
        src_file,
        overwrite=False,
        expected_digest=expected_sha,
    )
    assert info.size == len(payload)
    assert info.digest == expected_sha
    assert info.version == "v9"
    assert info.etag == "final-etag-3"
    assert state["init_headers"]["x-amz-meta-runplz-sha256"] == expected_sha
    assert state["part2_attempts"] == 1
    assert b"".join(state["parts"][i] for i in (1, 2, 3)) == payload
    root = ET.fromstring(state["completed_xml"])
    assert len(root.findall("Part")) == 3
    assert state["aborted"] == []

    # Seekable BinaryIO also works without loading all at once
    stream_buf = io.BytesIO(payload)
    info2 = prov.put(storage.ref("s3://bucket/from-stream.bin"), stream_buf, overwrite=False)
    assert info2.digest == expected_sha

    # Persistent failure on UploadPart aborts the multipart upload cleanly
    aborted: list[str] = []

    def failing_s3(method, url, headers, body, timeout):
        qs = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query, keep_blank_values=True))
        if method == "POST" and "uploads" in qs:
            return HttpResponse(
                200,
                {},
                b"<InitiateMultipartUploadResult><UploadId>up-abort</UploadId></InitiateMultipartUploadResult>",
            )
        if method == "PUT" and "partNumber" in qs:
            return HttpResponse(503, {}, b"unavailable")
        if method == "DELETE" and "uploadId" in qs:
            aborted.append(qs["uploadId"])
            return HttpResponse(204, {}, b"")
        raise AssertionError(f"unexpected: {method} {url}")

    prov_fail = S3CompatibleProvider(
        transport=failing_s3, multipart_threshold=128, multipart_part_size=100
    )
    with pytest.raises(StorageTransientError):
        prov_fail.put(storage.ref("s3://bucket/fail.bin"), src_file)
    assert aborted == ["up-abort"]


def test_gcs_streaming_materialize_and_resumable_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("GCS_ACCESS_TOKEN", "gcs-tok-1")

    chunks = [b"gcs-part-1-", b"gcs-part-2"]
    full = b"".join(chunks)
    good_digest = compute_sha256_bytes(full)

    def fake_stream(method, url, headers, timeout):
        assert headers["Authorization"] == "Bearer gcs-tok-1"
        assert "alt=media" in url
        return 200, {}, iter(chunks)

    prov_dl = GCSProvider(stream_transport=fake_stream)
    dest = tmp_path / "gcs.bin"
    res = prov_dl.materialize(storage.ref("gs://bucket/obj.bin", digest=good_digest), dest)
    assert res.bytes_written == len(full)
    assert dest.read_bytes() == full

    # Resumable upload with retry on transient 503 + Content-Range checks
    src_file = tmp_path / "gcs_large.bin"
    up_payload = b"X" * 100 + b"Y" * 100 + b"Z" * 40
    src_file.write_bytes(up_payload)
    up_sha = compute_sha256_bytes(up_payload)

    ranges: list[str] = []
    received = bytearray()
    retry_once = {"done": False}

    def fake_gcs(method, url, headers, body, timeout):
        if method == "POST" and "uploadType=resumable" in url:
            meta = json.loads((body or b"{}").decode("utf-8"))
            assert meta["metadata"]["runplz-sha256"] == up_sha
            assert "ifGenerationMatch=0" in url
            return HttpResponse(200, {"location": "https://upload.example/session-1"}, b"")
        if method == "PUT" and url == "https://upload.example/session-1":
            cr = headers["Content-Range"]
            if cr.startswith("bytes 100-") and not retry_once["done"]:
                retry_once["done"] = True
                return HttpResponse(503, {}, b"retry me")
            ranges.append(cr)
            received.extend(body or b"")
            if cr.endswith(f"/{len(up_payload)}") and cr.startswith("bytes 200-"):
                return HttpResponse(
                    200,
                    {},
                    json.dumps({"generation": "42", "etag": "gcs-e42"}).encode("utf-8"),
                )
            return HttpResponse(308, {}, b"")
        raise AssertionError(f"unexpected GCS call: {method} {url}")

    prov_up = GCSProvider(transport=fake_gcs, multipart_threshold=128, multipart_part_size=100)
    info = prov_up.put(
        storage.ref("gs://bucket/large.bin"),
        src_file,
        overwrite=False,
        expected_digest=up_sha,
    )
    assert bytes(received) == up_payload
    assert ranges == ["bytes 0-99/240", "bytes 100-199/240", "bytes 200-239/240"]
    assert info.version == "42"
    assert info.etag == "gcs-e42"
    assert info.digest == up_sha

    # Persistent failure aborts GCS resumable session via DELETE
    aborted: list[str] = []

    def failing_gcs(method, url, headers, body, timeout):
        if method == "POST":
            return HttpResponse(200, {"location": "https://upload.example/session-abort"}, b"")
        if method == "PUT":
            return HttpResponse(500, {}, b"boom")
        if method == "DELETE":
            aborted.append(url)
            return HttpResponse(499, {}, b"")
        raise AssertionError(f"unexpected: {method} {url}")

    prov_fail = GCSProvider(transport=failing_gcs, multipart_threshold=128, multipart_part_size=100)
    with pytest.raises(StorageTransientError):
        prov_fail.put(storage.ref("gs://bucket/fail.bin"), src_file)
    assert aborted == ["https://upload.example/session-abort"]


def test_part_size_scaling_for_terabyte_objects():
    # For a 1 TiB object, part size scales up so total parts stay <= 10,000
    one_tib = 1024**4
    ps = obj_mod._effective_part_size(one_tib, obj_mod.DEFAULT_MULTIPART_PART_SIZE_BYTES)
    assert (one_tib + ps - 1) // ps <= 10_000
    assert ps > obj_mod.DEFAULT_MULTIPART_PART_SIZE_BYTES


def test_urllib_stream_transport_and_upload_edge_cases(tmp_path, monkeypatch):
    import urllib.error
    from unittest import mock

    # 1. urllib_stream_transport: 200 stream, HTTPError, and URLError -> StorageTransientError
    class _FakeUrlResp:
        status = 200
        headers = {"Content-Type": "application/octet-stream"}

        def __init__(self):
            self._chunks = [b"abc", b"def", b""]
            self.closed = False

        def read(self, _n=-1):
            return self._chunks.pop(0)

        def close(self):
            self.closed = True

    fake_resp = _FakeUrlResp()
    with mock.patch.object(obj_mod.urllib.request, "urlopen", return_value=fake_resp):
        status, headers, chunks = obj_mod.urllib_stream_transport(
            "GET", "https://example.test/a", {}
        )
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        assert b"".join(chunks) == b"abcdef"
        assert fake_resp.closed is True

    http_err = urllib.error.HTTPError(
        "https://example.test/missing",
        404,
        "Not Found",
        {},
        io.BytesIO(b"missing"),  # type: ignore[arg-type]
    )
    with mock.patch.object(obj_mod.urllib.request, "urlopen", side_effect=http_err):
        status, _, chunks = obj_mod.urllib_stream_transport(
            "GET", "https://example.test/missing", {}
        )
        assert status == 404
        assert b"".join(chunks) == b"missing"

    with mock.patch.object(
        obj_mod.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")
    ):
        with pytest.raises(StorageTransientError):
            obj_mod.urllib_stream_transport("GET", "https://example.test/down", {})

    # 2. Non-seekable stream falls back cleanly in _inspect_upload_source
    class _NonSeekable:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def seekable(self):
            return False

        def read(self, n=-1):
            return self._buf.read(n)

    size, digest, opener, owns = obj_mod._inspect_upload_source(_NonSeekable(b"nonseek"))  # type: ignore[arg-type]
    assert size == 7 and digest == compute_sha256_bytes(b"nonseek") and owns is True
    r = opener()
    assert r.read() == b"nonseek"
    r.close()

    # 3. Missing UploadId on S3 CreateMultipartUpload and missing Location on GCS resumable init
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    s3_bad_init = S3CompatibleProvider(
        transport=lambda m, u, h, b, t: HttpResponse(200, {}, b"<InitiateMultipartUploadResult/>"),
        multipart_threshold=4,
        multipart_part_size=4,
    )
    with pytest.raises(storage.StorageConfigError, match="missing UploadId"):
        s3_bad_init.put(storage.ref("s3://b/k"), b"0123456789")

    monkeypatch.setenv("GCS_ACCESS_TOKEN", "tok")
    gcs_bad_init = GCSProvider(
        transport=lambda m, u, h, b, t: HttpResponse(200, {}, b""),
        multipart_threshold=4,
        multipart_part_size=4,
    )
    with pytest.raises(storage.StorageConfigError, match="missing Location header"):
        gcs_bad_init.put(storage.ref("gs://b/k"), b"0123456789")

    # 4. GCS streaming materialize error mapping (HTTP 404)
    gcs_404 = GCSProvider(stream_transport=lambda m, u, h, t: (404, {}, iter([b"gone"])))
    with pytest.raises(StorageNotFoundError):
        gcs_404.materialize(storage.ref("gs://b/missing"), tmp_path / "m.bin")
