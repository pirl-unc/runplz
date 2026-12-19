"""Generation-pinned GCS handoffs with fake JSON and streaming media endpoints."""

import json
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

from runplz import storage
from runplz.storage import ranges, types
from runplz.storage.object_store import (
    DEFAULT_STREAM_CHUNK_BYTES,
    GCSProvider,
    HttpResponse,
    gcs_profile,
)
from runplz.storage.volumes import stage_into_container_paths

PAYLOAD = bytes(range(53))
PIN = storage.ref("gs://bucket/file", version="37", digest=types.compute_sha256_bytes(PAYLOAD))
PROFILE = gcs_profile("reader", anonymous=True)


class Objects:
    def __init__(self):
        self.meta = dict(size=str(len(PAYLOAD)), generation="37")
        self.reads = []
        self.generation = "37"
        self.live = "37"
        self.calls = 0

    def stat(self, method, url, headers, body, timeout):
        assert method == "GET" and parse_qs(urlsplit(url).query) == {"generation": ["37"]}
        self.calls += 1
        self.live = "38"
        return HttpResponse(200, {}, json.dumps(self.meta).encode())

    def stream(self, method, url, headers, timeout):
        query = parse_qs(urlsplit(url).query)
        assert method == "GET" and query["alt"] == ["media"]
        if "Range" not in headers:
            self.reads.append(None)
            return 200, {}, iter([PAYLOAD])
        assert query["generation"] == ["37"] and self.live == "38"
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        self.reads.append(start)
        return self.reply(start, end)

    def reply(self, start, end):
        data = PAYLOAD[start : end + 1]
        return (
            206,
            {
                "CONTENT-range": f"bytes {start}-{end}/{len(PAYLOAD)}",
                "Content-Length": str(len(data)),
                "X-Goog-Generation": self.generation,
            },
            iter([data[:3], data[3:]]),
        )

    def provider(self, **options):
        return GCSProvider(
            transport=self.stat,
            stream_transport=self.stream,
            multipart_threshold=options.pop("threshold", 10),
            multipart_part_size=8,
            **options,
        )


def test_overwritten_object_retries_only_bad_range_and_verifies_once(tmp_path, monkeypatch):
    fake = Objects()
    dest = tmp_path / "result"
    dest.write_bytes(b"previous")
    original = fake.reply
    barrier = threading.Barrier(2)

    def reply(start, end):
        assert dest.read_bytes() == b"previous"
        if start in (0, 8) and fake.reads.count(start) == 1:
            barrier.wait(timeout=3)
            if start == 0:
                return 429, {}, iter([b"ignored"])
        if start == 16 and fake.reads.count(start) == 1:

            def interrupted():
                yield b"bad"
                raise ConnectionResetError()

            return 206, original(start, end)[1], interrupted()
        return original(start, end)

    fake.reply = reply
    monkeypatch.setenv("GCS_ACCESS_TOKEN", "never-print-this")
    result = fake.provider().materialize(PIN, dest, overwrite=True)
    assert dest.read_bytes() == PAYLOAD and fake.calls == 1
    assert sorted(fake.reads) == [0, 0, 8, 16, 16, 24, 32, 40, 48]
    assert result.version == "37" and result.bytes_written == len(PAYLOAD)
    assert result.verified_digest == result.digest == PIN.digest
    assert result.bytes_transferred == len(PAYLOAD) + 3
    assert result.retries == 2 and 2 <= result.peak_concurrency <= 4
    assert result.transfer_seconds >= result.verification_seconds > 0
    assert "never-print-this" not in repr(result)
    skipped = fake.provider().materialize(PIN, dest)
    assert skipped.skipped and skipped.verified_digest == PIN.digest
    assert skipped.bytes_transferred == skipped.peak_concurrency == 0


@pytest.mark.parametrize(
    "fault,kind",
    [
        ("ignored", storage.StorageIntegrityError),
        ("wrong range", storage.StorageIntegrityError),
        ("wrong length", storage.StorageIntegrityError),
        ("short", storage.StorageIntegrityError),
        ("excess", storage.StorageIntegrityError),
        ("corrupt", storage.StorageIntegrityError),
        ("generation", storage.StorageConflictError),
        ("missing metadata generation", storage.StorageConflictError),
        ("deleted", storage.StorageNotFoundError),
        ("forbidden", storage.StoragePermissionError),
        ("transient", storage.StorageTransientError),
        ("interrupt", KeyboardInterrupt),
    ],
)
def test_no_publication_or_fallback(tmp_path, fault, kind):
    fake = Objects()
    original = fake.reply
    if fault == "missing metadata generation":
        del fake.meta["generation"]

    def reply(start, end):
        status, headers, chunks = original(start, end)
        if start == 8:
            if fault == "wrong range":
                headers["CONTENT-range"] = "bytes 8-15/54"
            if fault == "wrong length":
                headers["Content-Length"] = "9"
            if fault == "generation":
                headers["X-Goog-Generation"] = "38"
            if fault == "interrupt":
                raise KeyboardInterrupt
            status = {"ignored": 200, "deleted": 404, "forbidden": 403, "transient": 503}.get(
                fault, status
            )
            if fault in ("short", "excess", "corrupt"):
                chunks = iter([b"!" * {"short": 7, "excess": 9, "corrupt": 8}[fault]])
        return status, headers, chunks

    fake.reply = reply
    dest = tmp_path / "file"
    dest.write_bytes(b"safe")
    with pytest.raises(kind):
        fake.provider().materialize(PIN, dest, overwrite=True, profile=PROFILE)
    assert list(tmp_path.iterdir()) == [dest] and dest.read_bytes() == b"safe"
    assert None not in fake.reads
    assert fake.reads.count(8) == (3 if fault == "transient" else 0 if "metadata" in fault else 1)


@pytest.mark.parametrize("path", ["serial", "small", "unpinned", "unverified", "encoded"])
def test_keep_single_stream(tmp_path, path):
    fake = Objects()
    ref = replace(PIN, version=None) if path == "unpinned" else PIN
    profile = (
        gcs_profile("serial", anonymous=True, max_concurrency=1) if path == "serial" else PROFILE
    )
    if path == "encoded":
        fake.meta["contentEncoding"] = "gzip"
    result = fake.provider(threshold=60 if path == "small" else 10).materialize(
        ref, tmp_path / "data", profile=profile, verify_digest=path != "unverified"
    )
    assert fake.reads == [None] and result.digest == PIN.digest
    assert result.verified_digest == (None if path == "unverified" else PIN.digest)
    assert result.peak_concurrency == 1 and result.retries == 0
    assert fake.calls == int(path in ("small", "encoded"))


@pytest.mark.parametrize("concurrency,slots", [(2, 8), (8, 2)])
def test_stalled_first_range_bounds_buffering_across_providers(tmp_path, concurrency, slots):
    budget = ranges.TransferBudget(concurrency, (DEFAULT_STREAM_CHUNK_BYTES + 8) * slots)
    first, second = Objects(), Objects()
    stalled, advance, following = threading.Event(), threading.Event(), threading.Event()
    original = first.reply

    def reply(start, end):
        if start == 0:
            stalled.set()
            assert advance.wait(5)
        else:
            following.set()
        return original(start, end)

    first.reply = reply
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(
            first.provider(transfer_budget=budget).materialize, PIN, tmp_path / "a", profile=PROFILE
        )
        try:
            assert stalled.wait(3) and following.wait(3)
            b = pool.submit(
                second.provider(transfer_budget=budget).materialize,
                PIN,
                tmp_path / "b",
                profile=PROFILE,
            )
            with pytest.raises(FutureTimeout):
                b.result(timeout=0.1)
            assert sorted(first.reads) == [0, 8] and not second.reads
            assert not (tmp_path / "a").exists()
        finally:
            advance.set()
        assert (
            a.result(timeout=5).verified_digest == b.result(timeout=5).verified_digest == PIN.digest
        )
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes() == PAYLOAD


def test_cancel_mid_read_releases_window_and_closes_body(tmp_path, monkeypatch):
    fake = Objects()
    cancel = threading.Event()
    closed = threading.Event()
    original = fake.reply
    budget = ranges.TransferBudget(2)
    provider = fake.provider(transfer_budget=budget)

    def reply(start, end):
        status, headers, chunks = original(start, end)
        if start == 0:

            def abort():
                try:
                    yield b"bad"
                    cancel.set()
                    yield b"more"
                finally:
                    closed.set()

            return status, headers, abort()
        return status, headers, chunks

    fake.reply = reply
    monkeypatch.setattr(types.StorageRef, "_resolve", lambda self: (provider, PROFILE))
    dest = tmp_path / "data"
    with pytest.raises(CancelledError):
        PIN.materialize(dest, cancel=cancel)
    assert closed.is_set() and not list(tmp_path.iterdir())
    fake.reply = original
    cancel.clear()
    assert PIN.materialize(dest, cancel=cancel).verified_digest == PIN.digest


def test_cache_uses_verified_receipt_and_rechecks_hits(tmp_path, monkeypatch):
    fake = Objects()
    provider = fake.provider()
    monkeypatch.setattr(types.StorageRef, "_resolve", lambda self: (provider, PROFILE))
    target = tmp_path / "result"
    rv = SimpleNamespace(
        source=PIN, target=str(target), delivery="stage", lifetime="cache", access="ro"
    )
    with patch.object(types, "compute_sha256_file", wraps=types.compute_sha256_file) as digest:
        stage_into_container_paths([rv], cache_dir=tmp_path / "cache")
        assert target.read_bytes() == PAYLOAD and not digest.called
        stage_into_container_paths([rv], cache_dir=tmp_path / "cache")
        assert digest.call_count == 1 and fake.calls == 1


def test_process_defaults_and_validation(monkeypatch):
    monkeypatch.setattr(ranges, "_budget", None)
    monkeypatch.setenv("RUNPLZ_GCS_TRANSFER_CONCURRENCY", "bad")
    with pytest.raises(storage.StorageConfigError):
        ranges.worker_budget()
    monkeypatch.setenv("RUNPLZ_GCS_TRANSFER_CONCURRENCY", "2")
    monkeypatch.setenv("RUNPLZ_GCS_TRANSFER_BYTES", "1048576")
    budget = ranges.worker_budget()
    assert budget is ranges.worker_budget()
    assert budget.max_concurrency == 2 and budget.max_bytes == 1048576
    with pytest.raises(storage.StorageConfigError):
        ranges.TransferBudget(0)
    with pytest.raises(storage.StorageConfigError):
        ranges.TransferBudget(max_bytes=1)


def test_upload_admission_shares_default_download_limits(tmp_path, monkeypatch):
    budget = ranges.TransferBudget(1)
    monkeypatch.setattr(ranges, "_budget", budget)
    entered = threading.Event()
    release = threading.Event()

    def post(method, url, headers, body, timeout):
        assert method == "POST" and body == PAYLOAD
        entered.set()
        assert release.wait(5)
        return HttpResponse(200, {}, b'{"generation":"38"}')

    fake = Objects()
    with ThreadPoolExecutor(2) as pool:
        upload = pool.submit(
            GCSProvider(transport=post).put, replace(PIN, version=None), PAYLOAD, profile=PROFILE
        )
        try:
            assert entered.wait(3)
            download = pool.submit(
                fake.provider().materialize, PIN, tmp_path / "file", profile=PROFILE
            )
            with pytest.raises(FutureTimeout):
                download.result(timeout=0.1)
            assert not fake.reads
        finally:
            release.set()
        assert upload.result(timeout=5).version == "38"
        assert download.result(timeout=5).bytes_transferred == len(PAYLOAD)


def test_early_status_rejection_closes_without_reading_body(tmp_path):
    fake = Objects()
    with patch("urllib.request.urlopen") as urlopen:
        response = urlopen.return_value
        response.status = 200
        response.headers = {}
        provider = GCSProvider(
            transport=fake.stat,
            stream_transport=storage.urllib_stream_transport,
            multipart_threshold=10,
            multipart_part_size=8,
        )
        with pytest.raises(storage.StorageIntegrityError):
            provider.materialize(PIN, tmp_path / "file", profile=PROFILE)
    assert response.close.called
    response.read.assert_not_called()


def test_no_false_cancel_support_on_other_backends(tmp_path):
    with pytest.raises(storage.StorageUnsupportedError):
        storage.ref("memory://bucket/data").materialize(tmp_path / "file", cancel=threading.Event())
