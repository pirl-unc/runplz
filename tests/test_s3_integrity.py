"""Offline contract tests for S3 completion, input identity and ranges."""

import io
from urllib.parse import parse_qs, urlsplit

import pytest

from runplz import storage
from runplz.storage.https import InputCache
from runplz.storage.object_store import HttpResponse, S3CompatibleProvider, s3_profile
from runplz.storage.publication import publish_outputs

PROFILE = s3_profile("audit", anonymous=True, engine="stdlib")
URL = storage.ref("s3://bucket/key")
ERROR = b' \n<Error xmlns="urn:s3"><Code>InternalError</Code></Error>'


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("fault", ["embedded", "changed", "truncated", "malformed", "none"])
def test_commit_requires_exact_upload(tmp_path, workers, fault):
    source = tmp_path / "payload"
    source.write_bytes(b"a" * 8192)
    calls = []

    def transport(method, url, headers, body, timeout):
        parsed = urlsplit(url)
        args = parse_qs(parsed.query, keep_blank_values=True)
        if "uploads" in args:
            if fault == "changed":
                source.write_bytes(b"b" * 8192)
            if fault == "truncated":
                source.write_bytes(b"a")
            return HttpResponse(200, {}, b"<Result><UploadId>abc</UploadId></Result>")
        if method == "DELETE":
            calls.append("abort")
            return HttpResponse(204, {}, b"")
        if "partNumber" in args:
            return HttpResponse(200, {"ETag": '"part"'}, b"")
        if "uploadId" in args:
            calls.append("complete")
            result = (
                b'<CompleteMultipartUploadResult xmlns="urn:s3">'
                b"<ETag>done</ETag></CompleteMultipartUploadResult>"
            )
            if fault == "embedded":
                result = ERROR
            if fault == "malformed":
                result = b"<CompleteMultipartUploadResult>"
            return HttpResponse(200, {"ETag": '"header"'}, result)
        assert parsed.path.endswith(".runplz-manifest.json")
        calls.append("manifest")
        return HttpResponse(200, {"ETag": '"manifest"'}, b"")

    original, _ = storage.resolve_provider(URL)
    provider = S3CompatibleProvider(
        transport=transport,
        multipart_threshold=4096,
        multipart_part_size=2048,
        multipart_max_concurrency=workers,
    )
    storage.register_provider(provider, replace=True)
    storage.register_profile(PROFILE)
    try:
        target = storage.ref("s3://bucket/out/", profile=PROFILE.name, kind="prefix")
        receipt = publish_outputs(tmp_path, [storage.OutputDestination("sink", target)])
    finally:
        storage.unregister_profile(PROFILE.name)
        storage.register_provider(original, replace=True)
    assert receipt.delivery_ok == (fault == "none")
    if fault == "none":
        assert calls == ["complete", "manifest"]
    elif fault in ("changed", "truncated"):
        assert calls == ["abort"]
    else:
        assert calls == ["complete", "abort"]


def test_verify_second_pass_before_single_put():
    class Changed(io.BytesIO):
        def seek(self, *args):
            self.getbuffer()[:] = b"new"
            return super().seek(*args)

    def unexpected(*args):
        pytest.fail("unverified payload sent")

    with pytest.raises(storage.StorageIntegrityError):
        S3CompatibleProvider(transport=unexpected).put(URL, Changed(b"old"), profile=PROFILE)


def test_copy_rejects_embedded_error_even_when_old_object_exists():
    def transport(method, *args):
        if method == "HEAD":
            return HttpResponse(200, {"etag": '"old"', "Content-Length": "3"}, b"")
        return HttpResponse(200, {}, ERROR)

    provider = S3CompatibleProvider(transport=transport)
    with pytest.raises(storage.StorageError):
        provider.copy(
            URL,
            storage.ref("s3://bucket/dest"),
            overwrite=True,
            src_profile=PROFILE,
            dst_profile=PROFILE,
        )


@pytest.mark.parametrize("fault", ["missing", "malformed", "version", "length", "span", "none"])
def test_cache_s3_ranges_are_verified(tmp_path, monkeypatch, fault):
    def transport(method, url, headers, body, timeout):
        if method == "HEAD":
            return HttpResponse(200, {"Content-Length": "8", "x-amz-version-id": "v1"}, b"")
        assert parse_qs(urlsplit(url).query)["versionId"] == ["v1"]
        first = headers["Range"] == "bytes=0-3"
        hdr = {
            "Content-Range": "bytes 0-3/8" if first else "bytes 4-7/8",
            "Content-Length": "4",
            "x-amz-version-id": "v1",
        }
        if not first:
            if fault == "missing":
                del hdr["Content-Range"]
            elif fault == "malformed":
                hdr["Content-Range"] = "nonsense"
            elif fault == "version":
                hdr["x-amz-version-id"] = "v2"
            elif fault == "length":
                hdr["Content-Length"] = "8"
            elif fault == "span":
                hdr["Content-Range"] = "bytes 4-7/7"
        return HttpResponse(206, hdr, b"abcd" if first else b"efgh")

    provider = S3CompatibleProvider(transport=transport)
    monkeypatch.setattr("runplz.storage.https.resolve_provider", lambda ref: (provider, PROFILE))
    cache = InputCache(tmp_path, chunk_size=4)
    if fault == "none":
        assert cache.fetch(URL).path.read_bytes() == b"abcdefgh"
    else:
        with pytest.raises(storage.StorageError):
            cache.fetch(URL)
        with pytest.raises(storage.StorageNotFoundError):
            cache.fetch(URL, offline=True)
        assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("streamed", [True, False])
def test_full_s3_rejects_contradictory_version(tmp_path, streamed):
    dest = tmp_path / "output"
    dest.write_bytes(b"old")
    hdr = {"x-amz-version-id": "v2", "Content-Length": "3"}
    if streamed:
        provider = S3CompatibleProvider(stream_transport=lambda *a: (200, hdr, iter([b"new"])))
    else:
        provider = S3CompatibleProvider(transport=lambda *a: HttpResponse(200, hdr, b"new"))
    with pytest.raises(storage.StorageConflictError):
        provider.materialize(storage.ref(URL, version="v1"), dest, profile=PROFILE, overwrite=True)
    assert dest.read_bytes() == b"old"
