"""Bound the bytes read when a service always returns the whole object."""

import io

import pytest

from runplz import storage
from runplz.storage.https import HttpsStorageProvider, HttpStreamResponse, InputCache, https_profile


@pytest.fixture
def http_source():
    payload = b"a" * (8 * 1024**2) + b"z"
    gets = []
    options = {}

    def transport(method, url, headers, timeout):
        meta = {"Content-Length": str(len(payload)), "ETag": '"v1"'}
        if method == "HEAD":
            return HttpStreamResponse(200, meta, io.BytesIO())
        data = payload
        status = 200
        if (
            options.get("ranges")
            and "Range" in headers
            and not (options.get("stop_after_one") and gets)
        ):
            start, end = map(int, headers["Range"][6:].split("-"))
            data = payload[start : end + 1]
            status = 206
            meta.update(
                {
                    "Content-Length": str(len(data)),
                    "Content-Range": f"bytes {start}-{end}/{len(payload)}",
                }
            )
        elif options.get("invalid"):
            meta["Content-Length"] = "bad"
        elif options.get("partial"):
            meta["Content-Range"] = f"bytes 0-{len(data) - 1}/{len(data) + 1}"
        elif options.get("short"):
            data = data[:-1]
        elif options.get("changed"):
            meta["ETag"] = '"v2"'
        elif options.get("extra"):
            data += b"z"
            meta["Content-Length"] = str(len(data))
        resp = HttpStreamResponse(status, meta, io.BytesIO(data))
        gets.append(resp)
        return resp

    ref = storage.ref("https://example.org/object")
    original, _ = storage.resolve_provider(ref)
    provider = HttpsStorageProvider(transport=transport)
    profile = https_profile("streaming-http", allow_full_fallback=True)
    storage.register_provider(provider, replace=True)
    storage.register_profile(profile)
    try:
        yield storage.ref(ref, profile=profile.name), payload, gets, options
    finally:
        storage.unregister_profile(profile.name)
        storage.register_provider(original, replace=True)


@pytest.mark.parametrize("mode", ["cache", "copy"])
@pytest.mark.parametrize("fault", [None, "changed", "short", "extra", "invalid", "partial"])
def test_full_transfer_streams_once(tmp_path, http_source, mode, fault):
    ref, payload, gets, options = http_source
    options[fault] = True
    cache = InputCache(tmp_path / "cache", chunk_size=1024**2)
    dest = tmp_path / "copy"
    dest.write_bytes(b"old")

    def transfer():
        if mode == "cache":
            return cache.fetch(ref).path.read_bytes()
        ref.copy_to(storage.ref(dest), overwrite=True)
        return dest.read_bytes()

    if fault:
        with pytest.raises(storage.StorageError):
            transfer()
        assert dest.read_bytes() == b"old"
        with pytest.raises(storage.StorageNotFoundError):
            cache.fetch(ref, offline=True)
    else:
        assert transfer() == payload
        assert sum(r.bytes_consumed for r in gets) == len(payload)
    assert len(gets) == 1
    assert gets[0].closed


@pytest.mark.parametrize("ranges", [True, False])
def test_resume_either_uses_ranges_or_restarts_once(tmp_path, http_source, ranges):
    ref, payload, gets, options = http_source
    cache = InputCache(tmp_path, chunk_size=1024**2)
    options["ranges"] = True
    with pytest.raises(storage.StorageTransientError):
        cache.fetch(ref, max_bytes_this_attempt=4)
    assert sum(r.bytes_consumed for r in gets) == 4
    gets.clear()
    options["ranges"] = ranges
    res = cache.fetch(ref)
    assert res.path.read_bytes() == payload
    assert res.resumed_from_bytes == (4 if ranges else 0)
    assert (
        sum(r.bytes_consumed for r in gets)
        == res.bytes_transferred
        == len(payload) - res.resumed_from_bytes
    )
    if not ranges:
        assert len(gets) <= 2


def test_explicit_bounded_slice_does_not_buffer_whole_file(http_source, monkeypatch):
    ref, payload, gets, _ = http_source

    def fail(*args, **kwargs):
        pytest.fail("buffered full object")

    monkeypatch.setattr(HttpsStorageProvider, "_read_bounded", fail)
    with ref.open(offset=len(payload) - 2, length=2) as f:
        assert f.read() == b"az"
    assert len(gets) == 1


def test_fallback_counts_attempted_ranges_and_verifies_digest(tmp_path, http_source):
    ref, payload, gets, options = http_source
    cache = InputCache(tmp_path / "cache", chunk_size=4096)
    options["ranges"] = True
    with pytest.raises(storage.StorageTransientError):
        cache.fetch(ref, max_bytes_this_attempt=1)
    gets.clear()
    options["stop_after_one"] = True
    result = cache.fetch(ref)
    assert result.bytes_transferred == len(payload) + 4096
    assert result.resumed_from_bytes == 0
    assert [r.bytes_consumed for r in gets] == [4096, 0, len(payload)]
    assert result.path.read_bytes() == payload
    bad = storage.ref(ref, digest="sha256:" + "0" * 64)
    with pytest.raises(storage.StorageIntegrityError):
        cache.fetch(bad)
    with pytest.raises(storage.StorageNotFoundError):
        cache.fetch(bad, offline=True)
