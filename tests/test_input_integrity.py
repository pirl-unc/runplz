"""Offline end-to-end checks for input identity and complete transfers."""

import io
import tracemalloc
from dataclasses import replace

import pytest

from runplz import storage
from runplz.storage.https import HttpsStorageProvider, HttpStreamResponse, InputCache
from runplz.storage.object_store import HttpResponse, S3CompatibleProvider, s3_profile

URL = "https://example.org/input"


@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize(
    "status, length, body",
    [(200, 10, b"abc"), (200, 1, b"abc"), (206, 3, b"abc"), (200, 0, b""), (200, 3, b"abc")],
)
def test_whole_object_requires_exact_length(tmp_path, streamed, status, length, body):
    headers = {"Content-Length": str(length)}
    profile = s3_profile("anon", anonymous=True, engine="stdlib")
    if streamed:
        provider = S3CompatibleProvider(stream_transport=lambda *a: (status, headers, iter([body])))
    else:
        provider = S3CompatibleProvider(transport=lambda *a: HttpResponse(status, headers, body))
    dest = tmp_path / "file"
    dest.write_bytes(b"original")
    ref = storage.ref("s3://bucket/key")
    if status == 200 and length == len(body):
        assert (
            provider.materialize(ref, dest, overwrite=True, profile=profile).bytes_written == length
        )
        assert dest.read_bytes() == body
    else:
        with pytest.raises(storage.StorageError):
            provider.materialize(ref, dest, overwrite=True, profile=profile)
        assert dest.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("action", ["stat", "read", "range", "materialize"])
@pytest.mark.parametrize("actual", ['"v2"', None, '"v1"'])
def test_https_checks_version_on_response(tmp_path, action, actual):
    headers = {"Content-Length": "3"}
    if actual:
        headers["ETag"] = actual
    if action == "range":
        headers["Content-Range"] = "bytes 0-2/3"
    response = HttpStreamResponse(206 if action == "range" else 200, headers, io.BytesIO(b"new"))
    provider = HttpsStorageProvider(transport=lambda *a: response)
    ref = storage.ref(URL, version='"v1"')
    dest = tmp_path / "file"
    dest.write_bytes(b"old")

    def run():
        if action == "stat":
            return provider.stat(ref)
        if action == "materialize":
            return provider.materialize(ref, dest, overwrite=True)
        return provider.open_read(ref, length=3 if action == "range" else None).read()

    if actual == ref.version:
        run()
    else:
        with pytest.raises(storage.StorageConflictError):
            run()
        assert response.bytes_consumed == 0 and dest.read_bytes() == b"old"
    assert response.closed


def use_http(monkeypatch, transport):
    provider = HttpsStorageProvider(transport=transport)
    monkeypatch.setattr("runplz.storage.https.resolve_provider", lambda ref: (provider, None))


@pytest.mark.parametrize("change", ["version", "short", "eof", "missing"])
def test_cache_does_not_publish_inconsistent_ranges(tmp_path, monkeypatch, change):
    def transport(method, url, headers, timeout):
        if method == "HEAD":
            return HttpStreamResponse(200, {"Content-Length": "8", "ETag": "v1"}, io.BytesIO())
        if headers["Range"] == "bytes=0-3":
            hdrs = {"Content-Range": "bytes 0-3/8", "ETag": "v1"}
            return HttpStreamResponse(206, hdrs, io.BytesIO(b"AAAA"))
        if change == "eof":
            hdrs = {"Content-Range": "bytes */4", "ETag": "v1"}
            return HttpStreamResponse(416, hdrs, io.BytesIO())
        if change == "short":
            hdrs = {"Content-Range": "bytes 4-5/6", "ETag": "v1"}
            return HttpStreamResponse(206, hdrs, io.BytesIO(b"BB"))
        hdrs = {"Content-Range": "bytes 4-7/8"}
        if change == "version":
            hdrs["ETag"] = "v2"
        return HttpStreamResponse(206, hdrs, io.BytesIO(b"BBBB"))

    use_http(monkeypatch, transport)
    cache = InputCache(tmp_path, chunk_size=4)
    ref = storage.ref(URL)
    with pytest.raises(storage.StorageError):
        cache.fetch(ref)
    with pytest.raises(storage.StorageNotFoundError):
        cache.fetch(ref, offline=True)
    assert not list(tmp_path.rglob("*.blob"))


@pytest.mark.parametrize("size", [4 * 1024**2, 16 * 1024**2])
def test_cache_unknown_size_is_bounded(tmp_path, monkeypatch, size):

    class Body:
        remaining = size

        def read(self, n):
            assert 0 < n <= 65536
            count = min(n, self.remaining)
            self.remaining -= count
            return b"x" * count

        def close(self):
            pass

    use_http(monkeypatch, lambda *a: HttpStreamResponse(200, {"ETag": "v1"}, Body()))
    cache = InputCache(tmp_path)
    ref = storage.ref(URL)
    tracemalloc.start()
    try:
        result = cache.fetch(ref)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.size == size and result.bytes_transferred == size
    assert peak < size // 2
    assert cache.fetch(ref, offline=True).from_cache


@pytest.mark.parametrize("shared", [False, True])
def test_cache_uses_resolved_location(tmp_path, monkeypatch, shared):
    cache = InputCache(tmp_path / "cache")
    try:
        for name in ("first", "second"):
            folder = tmp_path / name
            folder.mkdir()
            (folder / "data").write_text(name)
            if shared:
                profile = storage.shared_filesystem_profile(
                    "remapped", roots={}, default_root=str(folder)
                )
                storage.register_profile(profile, replace=True)
                ref = storage.ref("shared://files/data", profile=profile.name)
            else:
                monkeypatch.chdir(folder)
                ref = storage.ref("data")
            if name == "second":
                with pytest.raises(storage.StorageNotFoundError):
                    cache.fetch(ref, offline=True)
            assert cache.fetch(ref).path.read_text() == name
            if shared:
                storage.register_profile(
                    replace(profile, credentials_env_prefix="NEW"), replace=True
                )
            assert cache.fetch(ref, offline=True).path.read_text() == name
    finally:
        if shared:
            storage.unregister_profile("remapped")


def test_changed_total_invalidates_partial_with_same_last_modified(tmp_path, monkeypatch):
    payload = b"abcdefgh"
    requests = []

    def transport(method, url, headers, timeout):
        hdr = {"Last-Modified": "Mon, 12 Jan 2026 12:00:00 GMT"}
        if method == "HEAD":
            hdr["Content-Length"] = str(len(payload))
            return HttpStreamResponse(200, hdr, io.BytesIO())
        requests.append(headers["Range"])
        start, end = map(int, headers["Range"].split("=")[1].split("-"))
        hdr["Content-Range"] = f"bytes {start}-{end}/{len(payload)}"
        return HttpStreamResponse(206, hdr, io.BytesIO(payload[start : end + 1]))

    use_http(monkeypatch, transport)
    cache = InputCache(tmp_path, chunk_size=4)
    ref = storage.ref(URL)
    with pytest.raises(storage.StorageTransientError):
        cache.fetch(ref, max_bytes_this_attempt=3)
    payload = b"new!"
    result = cache.fetch(ref)
    assert result.resumed_from_bytes == 0 and result.path.read_bytes() == payload
    assert requests == ["bytes=0-2", "bytes=0-3"]


@pytest.mark.parametrize("damage", [True, False])
def test_checkpoint_verifies_prefix(tmp_path, monkeypatch, damage):
    payload = b"abcdefgh"

    def transport(method, url, headers, timeout):
        if method == "HEAD":
            return HttpStreamResponse(200, {"ETag": "v1", "Content-Length": "8"}, io.BytesIO())
        start, end = map(int, headers["Range"].split("=")[1].split("-"))
        hdr = {"ETag": "v1", "Content-Range": f"bytes {start}-{end}/8"}
        return HttpStreamResponse(206, hdr, io.BytesIO(payload[start : end + 1]))

    use_http(monkeypatch, transport)
    cache = InputCache(tmp_path, chunk_size=2)
    ref = storage.ref(URL)
    with pytest.raises(storage.StorageTransientError):
        cache.fetch(ref, max_bytes_this_attempt=4)
    if damage:
        next(tmp_path.rglob("*.part")).write_bytes(b"ZZZZ")
    result = cache.fetch(ref)
    assert result.resumed_from_bytes == (0 if damage else 4)
    assert result.path.read_bytes() == payload
    assert cache.fetch(ref, offline=True).path.read_bytes() == payload


def test_mirror_budget_before_io(tmp_path, monkeypatch):
    from runplz.storage.https import MirrorSet
    from runplz.storage.types import compute_sha256_bytes

    calls = []

    def transport(*args):
        calls.append("GET")
        return HttpStreamResponse(200, {"Content-Length": "8"}, io.BytesIO(b"abcdefgh"))

    use_http(monkeypatch, transport)
    mirrors = MirrorSet((storage.ref(URL),), digest=compute_sha256_bytes(b"abcdefgh"))
    cache = InputCache(tmp_path)
    with pytest.raises(storage.StorageUnsupportedError):
        cache.fetch(mirrors, max_bytes_this_attempt=1)
    assert not calls
    assert cache.fetch(mirrors).size == 8
    assert cache.fetch(mirrors, max_bytes_this_attempt=0).from_cache
    assert calls == ["GET"]


def test_lengthless_copy_streams_and_verifies(tmp_path, monkeypatch):
    from runplz.storage.types import compute_sha256_bytes

    size = 8 * 1024**2

    class Body:
        remaining = size

        def read(self, n):
            assert 0 < n <= 65536
            count = min(self.remaining, n)
            self.remaining -= count
            return b"x" * count

        def close(self):
            pass

    ref = storage.ref(URL)
    dest = storage.ref(tmp_path / "result")
    orig = storage.resolve_provider(ref)[0]
    provider = HttpsStorageProvider(
        transport=lambda *args: HttpStreamResponse(200, {"ETag": "v1"}, Body())
    )
    storage.register_provider(provider, replace=True)
    try:
        tracemalloc.start()
        try:
            result = ref.copy_to(dest)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert result.size == size and peak < size // 2
        with pytest.raises(storage.StorageIntegrityError):
            storage.ref(ref, digest=compute_sha256_bytes(b"bad")).copy_to(dest, overwrite=True)
        assert dest.stat().digest == result.digest
    finally:
        storage.register_provider(orig, replace=True)
