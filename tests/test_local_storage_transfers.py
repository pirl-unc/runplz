"""Local commits must be conditional across independent writers and bounded in RAM."""

import io
import multiprocessing
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from runplz import storage
from runplz.storage.types import compute_sha256_bytes


def _compete(path, i, condition, barrier, results):
    target = storage.ref(path)
    barrier.wait(timeout=30)
    try:
        info = target.put(bytes([i]) * 10000, **condition)
    except storage.StorageConflictError:
        results.put(None)
    else:
        results.put((i, info.version, info.digest))


@pytest.mark.parametrize("processes", [False, True])
@pytest.mark.parametrize("mode", ["create", "update", "overwrite"])
def test_competing_writers(tmp_path, processes, mode):
    path = tmp_path / "object"
    target = storage.ref(path)
    condition = {}
    if mode == "create":
        condition = {"if_none_match": True}
    elif mode == "update":
        condition = {"if_match": target.put(b"initial").version}

    count = 4 if processes else 8
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(count) if processes else threading.Barrier(count)
    results = ctx.Queue()
    try:
        if processes:
            writers = [
                ctx.Process(target=_compete, args=(path, i, condition, barrier, results))
                for i in range(count)
            ]
            for writer in writers:
                writer.start()
            for writer in writers:
                writer.join(timeout=40)
                assert writer.exitcode == 0
        else:
            with ThreadPoolExecutor(count) as pool:
                futures = [
                    pool.submit(_compete, path, i, condition, barrier, results)
                    for i in range(count)
                ]
                for future in futures:
                    future.result()
        winners = [r for _ in range(count) if (r := results.get(timeout=5)) is not None]
    finally:
        results.close()
    assert len(winners) == (count if mode == "overwrite" else 1)
    for i, _, digest in winners:
        assert digest == compute_sha256_bytes(bytes([i]) * 10000)
    current = target.stat()
    assert (path.read_bytes()[0], current.version, current.digest) in winners
    assert list(tmp_path.iterdir()) == [path]


class BoundedReader(io.BytesIO):
    def read(self, size=-1):
        assert 0 < size <= 1024 * 1024
        return super().read(min(size, 3))


def test_bounded_stream_and_partial_failure(tmp_path):
    class FailingReader(BoundedReader):
        def read(self, size=-1):
            if self.tell():
                raise OSError("connection lost")
            return super().read(size)

    path = tmp_path / "object"
    target = storage.ref(path)
    payload = b"many small blocks"
    stream = BoundedReader(payload)
    written = target.put(stream)
    assert not stream.closed
    assert written.digest == compute_sha256_bytes(payload)
    with pytest.raises(OSError, match="connection lost"):
        target.put(FailingReader(b"replacement"))
    with pytest.raises(storage.StorageIntegrityError):
        target.put(BoundedReader(b"other"), expected_digest=written.digest)
    assert path.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [path]


def test_local_memory_independent_of_file_size(tmp_path):
    source = tmp_path / "input"
    with source.open("wb") as f:
        f.truncate(16 * 1024**2)
    ref = storage.ref(source)
    tracemalloc.start()
    try:
        mat = ref.materialize(tmp_path / "materialized")
        written = storage.ref(tmp_path / "put").put(source)
        copied = ref.copy_to(storage.ref(tmp_path / "copy"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024**2
    assert mat.digest == written.digest == copied.digest == ref.stat().digest


@pytest.mark.parametrize("operation", ["put", "materialize", "copy"])
def test_source_changes_during_transfer(tmp_path, monkeypatch, operation):
    source = tmp_path / "input"
    source.write_bytes(b"original")
    dest = tmp_path / "dest"
    dest.write_bytes(b"old")
    original_open = Path.open

    class ChangingReader(io.BufferedReader):
        def read(self, size=-1):
            data = super().read(size)
            if data:
                (tmp_path / "new").write_bytes(b"replaced")
                (tmp_path / "new").replace(source)
            return data

    def changing_open(path, mode="r", *args, **kwargs):
        if path == source and mode == "rb":
            return ChangingReader(io.FileIO(source))
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", changing_open)
    with pytest.raises(storage.StorageConflictError):
        if operation == "put":
            storage.ref(dest).put(source)
        elif operation == "materialize":
            storage.ref(source).materialize(dest, overwrite=True)
        else:
            storage.ref(source).copy_to(storage.ref(dest), overwrite=True)
    assert dest.read_bytes() == b"old"
    assert not list(tmp_path.glob(".runplz-*"))


def test_version_detects_replacement_with_identical_timestamp_and_size(tmp_path):
    import os

    path = tmp_path / "object"
    obj = storage.ref(path)
    version = obj.put(b"old").version
    timestamp = path.stat().st_mtime_ns
    other = tmp_path / "new"
    other.write_bytes(b"new")
    os.utime(other, ns=(timestamp, timestamp))
    other.replace(path)
    with pytest.raises(storage.StorageConflictError):
        obj.put(b"bad", if_match=version)
    pinned = storage.ref(obj, version=version)
    with pytest.raises(storage.StorageConflictError):
        pinned.materialize(tmp_path / "copy")
    assert path.read_bytes() == b"new"


def test_materialize_skip_still_validates_source(tmp_path):
    dest = tmp_path / "already"
    dest.write_bytes(b"old")
    digest = compute_sha256_bytes(b"old")
    obj = storage.ref(tmp_path / "object", digest=digest)
    obj.put(b"old")
    assert obj.materialize(dest).verified_digest == digest
    obj.put(b"new")
    with pytest.raises(storage.StorageIntegrityError):
        obj.materialize(dest)
    with pytest.raises(storage.StorageConfigError, match="directory"):
        storage.ref(tmp_path, digest=digest).materialize(dest)
    assert dest.read_bytes() == b"old"
