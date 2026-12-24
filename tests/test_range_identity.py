"""The length of a range and the size of the complete object are distinct."""

import io
import json

import pytest

from runplz import storage
from runplz.storage.https import HttpsStorageProvider, HttpStreamResponse, InputCache
from runplz.storage.object_store import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    gcs_profile,
    s3_profile,
)


@pytest.fixture(params=["gs", "s3", "https"])
def source(request):
    scheme = request.param
    version = "7"
    reads = []
    totals = {}

    def transport(method, url, headers, *args):
        if scheme == "gs" and "alt=media" not in url:
            return HttpResponse(200, {}, json.dumps({"size": "8", "generation": version}).encode())
        body = b""
        meta = {
            "Content-Length": "8",
            "ETag": "fixed",
            "x-amz-version-id": version,
            "x-goog-generation": version,
        }
        status = 200
        if method == "GET":
            start, end = map(int, headers["Range"][6:].split("-"))
            reads.append((start, end))
            body = b"abcdefgh"[start : end + 1]
            status = 206
            meta.update(
                {
                    "Content-Range": f"bytes {start}-{end}/{totals.get(start, 8)}",
                    "Content-Length": str(len(body)),
                }
            )
        if scheme == "https":
            return HttpStreamResponse(status, meta, io.BytesIO(body))
        return HttpResponse(status, meta, body)

    cls, profile = {
        "gs": (GCSProvider, gcs_profile("audit-range-gs", anonymous=True, engine="stdlib")),
        "s3": (S3CompatibleProvider, s3_profile("audit-range-s3", anonymous=True, engine="stdlib")),
        "https": (HttpsStorageProvider, None),
    }[scheme]
    ref = storage.ref(f"{scheme}://bucket/key")
    original, _ = storage.resolve_provider(ref)
    storage.register_provider(cls(transport=transport), replace=True)
    try:
        if profile:
            storage.register_profile(profile)
            ref = storage.ref(ref, profile=profile.name)
        yield ref, totals, reads
    finally:
        storage.register_provider(original, replace=True)
        if profile:
            storage.unregister_profile(profile.name)


@pytest.mark.parametrize("resume", [False, True])
def test_conflicting_total_cannot_be_cached(source, tmp_path, resume):
    ref, totals, reads = source
    cache = InputCache(tmp_path, chunk_size=4)
    if resume:
        with pytest.raises(storage.StorageTransientError):
            cache.fetch(ref, max_bytes_this_attempt=4)
    totals[4] = 12
    with pytest.raises(storage.StorageIntegrityError):
        cache.fetch(ref)
    assert reads == [(0, 3), (4, 7)]
    with pytest.raises(storage.StorageNotFoundError):
        cache.fetch(ref, offline=True)
    totals.clear()
    assert cache.fetch(ref).path.read_bytes() == b"abcdefgh"


def test_conflicting_total_cannot_replace_copy(source, tmp_path):
    ref, totals, _ = source
    totals[0] = 12
    dest = tmp_path / "copy"
    dest.write_bytes(b"keep")
    with pytest.raises(storage.StorageIntegrityError):
        ref.copy_to(storage.ref(dest), overwrite=True)
    assert dest.read_bytes() == b"keep"
    totals.clear()
    ref.copy_to(storage.ref(dest), overwrite=True)
    assert dest.read_bytes() == b"abcdefgh"


@pytest.mark.parametrize("budget", [None, 4, 8])
def test_mutable_null_version_never_stitches_or_resumes(tmp_path, monkeypatch, budget):
    reads = []

    def transport(method, url, headers, *args):
        meta = {"Content-Length": "8", "x-amz-version-id": "null", "ETag": "a"}
        if method == "HEAD":
            return HttpResponse(200, meta, b"")
        reads.append(headers.get("Range"))
        if "Range" not in headers:
            return HttpResponse(200, meta, b"AAAAAAAA")
        start, end = map(int, headers["Range"][6:].split("-"))
        meta.update(
            {
                "Content-Range": f"bytes {start}-{end}/8",
                "Content-Length": "4",
                "ETag": "a" if start == 0 else "b",
            }
        )
        return HttpResponse(206, meta, b"AAAA" if start == 0 else b"BBBB")

    s3 = s3_profile("null", anonymous=True, engine="stdlib")
    store = S3CompatibleProvider(transport=transport)
    monkeypatch.setattr("runplz.storage.https.resolve_provider", lambda ref: (store, s3))
    cache = InputCache(tmp_path, chunk_size=4)
    ref = storage.ref("s3://bucket/key")
    if budget is not None:
        with pytest.raises(storage.StorageError):
            cache.fetch(ref, max_bytes_this_attempt=budget)
        with pytest.raises(storage.StorageNotFoundError):
            cache.fetch(ref, offline=True)
        reads.clear()
    result = cache.fetch(ref)
    assert reads == [None]
    assert result.resumed_from_bytes == 0
    assert cache.fetch(ref, offline=True).path.read_bytes() == b"AAAAAAAA"
