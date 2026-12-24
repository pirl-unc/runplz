"""Offline transfer regressions for cross-provider copies and GCS HTTP results."""

import io
import json
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import pytest

from runplz import storage
from runplz.storage.https import HttpsStorageProvider, HttpStreamResponse, InputCache, https_profile
from runplz.storage.object_store import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    gcs_profile,
    s3_profile,
)
from runplz.storage.publication import OutputDestination, publish_outputs
from runplz.storage.types import compute_sha256_bytes

GCS = gcs_profile("audit-gs", anonymous=True, engine="stdlib")
S3 = s3_profile("audit-s3", anonymous=True, engine="stdlib")


def reply(**data):
    return HttpResponse(200, {}, json.dumps(data).encode())


@pytest.mark.parametrize("scheme", ["s3", "https"])
def test_copy_unversioned_object_uses_one_stream(tmp_path, scheme):
    size = 8 * 1024**2 + 8
    reads = []

    def transport(method, url, headers, *args):
        body = b""
        status = 200
        meta = {"Content-Length": str(size)}
        if method == "GET":
            reads.append(headers.get("Range"))
            if "Range" in headers:
                start, end = map(int, headers["Range"][6:].split("-"))
                status = 206
                meta["Content-Range"] = f"bytes {start}-{end}/{size}"
                meta["Content-Length"] = str(end - start + 1)
                body = (b"B" if start else b"A") * (end - start + 1)
            else:
                body = b"A" * size
        if scheme == "s3":
            return HttpResponse(status, meta, body)
        return HttpStreamResponse(status, meta, io.BytesIO(body))

    src = storage.ref(scheme + "://bucket/file")
    original, _ = storage.resolve_provider(src)
    provider = (S3CompatibleProvider if scheme == "s3" else HttpsStorageProvider)(
        transport=transport
    )
    storage.register_provider(provider, replace=True)
    storage.register_profile(S3)
    try:
        if scheme == "s3":
            src = replace(src, profile=S3.name)
        dest = tmp_path / "copy"
        src.copy_to(storage.ref(dest))
        assert reads == [None]
        assert dest.read_bytes() == b"A" * size
    finally:
        storage.register_provider(original, replace=True)
        storage.unregister_profile(S3.name)


@pytest.mark.parametrize("scheme", ["s3", "gs"])
@pytest.mark.parametrize("wrong", [False, True])
def test_native_copy_requires_exact_source_before_writing(scheme, wrong):
    writes = []
    digest = compute_sha256_bytes(b"old")

    def transport(method, url, headers, body, timeout):
        if method in ("HEAD", "GET"):
            if scheme == "gs" and "alt=media" not in url:
                return reply(size="3", generation="7")
            if "Range" in headers:
                return HttpResponse(206, {"Content-Range": "bytes 0-2/3"}, b"old")
            return HttpResponse(200, {"Content-Length": "3"}, b"old" if method == "GET" else b"")
        writes.append((method, dict(headers), url, body))
        if scheme == "gs":
            return reply(done=True, resource={"size": "3", "generation": "8"}, generation="8")
        return HttpResponse(
            200,
            {"ETag": "ok"},
            b"" if body else b"<CopyObjectResult><ETag>ok</ETag></CopyObjectResult>",
        )

    provider, profile = (
        (S3CompatibleProvider(transport=transport), S3)
        if scheme == "s3"
        else (GCSProvider(transport=transport), GCS)
    )
    src = storage.ref(
        scheme + "://bucket/a", digest=compute_sha256_bytes(b"bad") if wrong else digest
    )
    dest = storage.ref(scheme + "://bucket/b")

    def copy():
        return provider.copy(
            src, dest, if_none_match=True, src_profile=profile, dst_profile=profile
        )

    if wrong:
        with pytest.raises(storage.StorageIntegrityError):
            copy()
        assert not writes
    else:
        assert copy().digest == digest
        assert len(writes) == 1 and writes[0][3] == b"old"
        if scheme == "s3":
            assert writes[0][1]["If-None-Match"] == "*"
        else:
            assert "ifGenerationMatch=0" in writes[0][2]


@pytest.mark.parametrize(
    "fault", ["missing", "repeat", "stalled", "malformed", "wrong", "destination", "failed", "ok"]
)
def test_gcs_copy_waits_for_rewrite_completion(fault):
    calls = []

    def transport(method, url, headers, body, timeout):
        if method == "GET":
            return reply(size="3", generation="1")
        qs = parse_qs(urlsplit(url).query)
        assert qs["sourceGeneration"] == ["5"] and qs["ifGenerationMatch"] == ["6"]
        calls.append(qs.get("rewriteToken"))
        assert len(calls) <= 3
        if fault == "missing":
            return reply(done=False)
        if fault == "malformed":
            return HttpResponse(200, {}, b"{")
        if fault == "wrong":
            return reply(done="false")
        if fault == "stalled":
            return reply(done=False, rewriteToken=str(len(calls)), totalBytesRewritten="2")
        if len(calls) == 1 or fault == "repeat":
            return reply(done=False, rewriteToken="a+b/1=")
        if fault == "destination":
            return reply(done=True, resource={"generation": "7", "name": "wrong-file"})
        if fault == "failed":
            return HttpResponse(412, {}, b"")
        return reply(
            done=True, resource={"generation": "7", "size": "8", "name": "b", "bucket": "bucket"}
        )

    provider = GCSProvider(transport=transport)

    def copy():
        return provider.copy(
            storage.ref("gs://bucket/a", version="5"),
            storage.ref("gs://bucket/b"),
            overwrite=True,
            if_match="6",
            src_profile=GCS,
            dst_profile=GCS,
        )

    if fault == "ok":
        result = copy()
        assert (result.version, result.size) == ("7", 8)
        assert calls == [None, ["a+b/1="]]
    elif fault == "failed":
        with pytest.raises(storage.StorageConflictError):
            copy()
    else:
        with pytest.raises(storage.StorageIntegrityError):
            copy()


@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize("fault", ["short", "length", "generation", "partial", "ok"])
def test_gcs_whole_media_preserves_previous_file(tmp_path, streamed, fault):
    path = tmp_path / "dest"
    path.write_bytes(b"previous")
    hdr = {
        "x-goog-generation": "2" if fault == "generation" else "1",
        "Content-Length": "bad" if fault == "length" else "8",
    }
    status = 206 if fault == "partial" else 200
    body = b"abcd" if fault == "short" else b"abcdefgh"
    provider = (
        GCSProvider(stream_transport=lambda *args: (status, hdr, iter([body])))
        if streamed
        else GCSProvider(transport=lambda *args: HttpResponse(status, hdr, body))
    )

    def download():
        provider.materialize(
            storage.ref("gs://bucket/file", version="1"), path, overwrite=True, profile=GCS
        )

    if fault == "ok":
        download()
        assert path.read_bytes() == body
    else:
        with pytest.raises((storage.StorageConflictError, storage.StorageIntegrityError)):
            download()
        assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_gcs_cache_never_commits_a_mixed_generation(tmp_path, monkeypatch):
    def transport(method, url, headers, *args):
        if "alt=media" not in url:
            return reply(generation="1", size="8")
        assert "generation=1" in url
        start = 0 if headers["Range"] == "bytes=0-3" else 4
        return HttpResponse(
            206,
            {
                "Content-Range": f"bytes {start}-{start + 3}/8",
                "x-goog-generation": "2" if start else "1",
            },
            b"BBBB" if start else b"AAAA",
        )

    provider = GCSProvider(transport=transport)
    monkeypatch.setattr("runplz.storage.https.resolve_provider", lambda ref: (provider, GCS))
    cache = InputCache(tmp_path, chunk_size=4)
    ref = storage.ref("gs://bucket/file")
    with pytest.raises(storage.StorageConflictError):
        cache.fetch(ref)
    with pytest.raises(storage.StorageNotFoundError):
        cache.fetch(ref, offline=True)
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("profile", [S3, GCS])
@pytest.mark.parametrize("separate", [False, True])
def test_publication_namespace_is_independent_of_profile_tuning(tmp_path, profile, separate):
    original, _ = storage.resolve_provider(storage.ref(profile.scheme + "://bucket/"))
    calls = []

    def transport(method, url, headers, *args):
        calls.append(url)
        if profile == GCS:
            return reply(generation="1")
        return HttpResponse(200, {"ETag": "ok"}, b"")

    provider = (S3CompatibleProvider if profile == S3 else GCSProvider)(transport=transport)
    storage.register_provider(provider, replace=True)
    specs = []
    try:
        for name in ("one", "two"):
            (tmp_path / name).write_bytes(name.encode())
            p = replace(
                profile,
                name=f"dest-{name}",
                project=name,
                region=name,
                endpoint="https://other.example"
                if name == "two" and separate
                else "https://example.org",
            )
            storage.register_profile(p)
            target = storage.ref(profile.scheme + "://bucket/out/", profile=p.name, kind="prefix")
            specs.append(
                OutputDestination(
                    name, target, include=(name,), conflict_policy="overwrite", isolate_runs=False
                )
            )
        if separate:
            assert publish_outputs(tmp_path, specs).delivery_ok
            assert len(calls) == 4
        else:
            with pytest.raises(storage.StorageConfigError, match="manifest"):
                publish_outputs(tmp_path, specs)
            assert not calls
    finally:
        storage.register_provider(original, replace=True)
        for spec in specs:
            storage.unregister_profile(spec.target.profile)


@pytest.mark.parametrize("ignored", [True, False])
def test_https_cache_budget_disables_full_fallback(tmp_path, monkeypatch, ignored):
    responses = []

    def transport(method, url, headers, timeout):
        hdr = {"Content-Length": "8", "ETag": "v1"}
        if method == "HEAD":
            return HttpStreamResponse(200, hdr, io.BytesIO())
        assert headers["Range"] == "bytes=0-0"
        if not ignored:
            hdr.update({"Content-Range": "bytes 0-0/8", "Content-Length": "1"})
        resp = HttpStreamResponse(
            200 if ignored else 206, hdr, io.BytesIO(b"abcdefgh" if ignored else b"a")
        )
        responses.append(resp)
        return resp

    provider = HttpsStorageProvider(transport=transport)
    profile = https_profile("fallback", allow_full_fallback=True)
    monkeypatch.setattr("runplz.storage.https.resolve_provider", lambda ref: (provider, profile))
    with pytest.raises(storage.StorageError):
        InputCache(tmp_path).fetch(
            storage.ref("https://example.org/file"), max_bytes_this_attempt=1
        )
    assert responses[0].bytes_consumed == (0 if ignored else 1)


@pytest.mark.parametrize("ignored", [True, False])
def test_s3_budget_checks_headers_before_body(tmp_path, monkeypatch, ignored):
    class Response(io.BytesIO):
        consumed = 0

        def __init__(self, status, headers, body):
            super().__init__(body)
            self.status = status
            self.headers = headers

        def read(self, n=-1):
            data = super().read(n)
            self.consumed += len(data)
            return data

    body = (
        Response(200, {"Content-Length": "8"}, b"abcdefgh")
        if ignored
        else Response(206, {"Content-Range": "bytes 0-0/8"}, b"a")
    )

    def urlopen(req, **kwargs):
        if req.get_method() == "HEAD":
            return Response(200, {"Content-Length": "8", "x-amz-version-id": "v1"}, b"")
        assert req.get_header("Range") == "bytes=0-0"
        return body

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(
        "runplz.storage.https.resolve_provider", lambda ref: (S3CompatibleProvider(), S3)
    )
    with pytest.raises(storage.StorageError):
        InputCache(tmp_path).fetch(storage.ref("s3://bucket/file"), max_bytes_this_attempt=1)
    assert body.closed and body.consumed == (0 if ignored else 1)
