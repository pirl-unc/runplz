"""Exercise provider transfers at the filesystem boundary with offline transports."""

import io
import shlex
import subprocess
import sys
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from runplz import storage
from runplz.storage.https import HttpsStorageProvider, HttpStreamResponse
from runplz.storage.object_store import GCSProvider, S3CompatibleProvider


@pytest.mark.parametrize("transport", ["rsync", "sftp", "https", "s3", "gs", "obstore"])
def test_concurrent_downloads_commit_only_once(tmp_path, transport, monkeypatch):
    barrier = threading.Barrier(2)
    dest = tmp_path / "out"

    def payload():
        barrier.wait(timeout=10)
        return threading.current_thread().name.encode()

    def ssh(cmd, **kwargs):
        path = cmd[-1] if cmd[0] == "rsync" else shlex.split(kwargs["input"])[-1]
        Path(path).write_bytes(payload())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    profile = None
    scheme = transport
    if transport in ("rsync", "sftp"):
        scheme = "ssh"
        provider = storage.SshStorageProvider(runner=ssh)
        profile = storage.ssh_storage_profile("test", host="box", transport=transport)
    elif transport == "obstore":
        from types import SimpleNamespace

        from runplz.storage.obstore_bridge import ObstoreAdapter

        scheme = "s3"
        provider = S3CompatibleProvider()
        store = SimpleNamespace(get=lambda key: SimpleNamespace(stream=lambda **kw: [payload()]))
        adapter = ObstoreAdapter(
            store, scheme=scheme, provider_name="s3", bucket="box", profile_name=None
        )
        monkeypatch.setattr(provider, "_maybe_obstore", lambda *_: adapter)
    elif transport == "https":
        provider = HttpsStorageProvider(
            transport=lambda *_: HttpStreamResponse(200, {}, io.BytesIO(payload()))
        )
    else:
        cls = S3CompatibleProvider if transport == "s3" else GCSProvider
        provider = cls(transport=lambda *_: pytest.fail("unexpected request"))
        monkeypatch.setattr(provider, "open_read", lambda *a, **kw: io.BytesIO(payload()))

    def download(index):
        ref = storage.ref(f"{scheme}://box/file{index}")
        try:
            provider.materialize(ref, dest, overwrite=False, profile=profile)
        except storage.StorageConflictError:
            return None
        return threading.current_thread().name.encode()

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(download, range(2)))
    assert results.count(None) == 1
    assert dest.read_bytes() in results
    assert list(tmp_path.iterdir()) == [dest]


def test_https_streams_with_bounded_memory_and_cleans_up(tmp_path):
    size = 8 * 1024 * 1024

    class Generated:
        remaining = size

        def read(self, n):
            assert 0 < n <= 65536
            n = min(n, self.remaining)
            self.remaining -= n
            return b"x" * n

        def close(self):
            pass

    dest = tmp_path / "file"
    ref = storage.ref("https://example.org/large")
    response = HttpStreamResponse(200, {"Content-Length": str(size)}, Generated())
    provider = HttpsStorageProvider(transport=lambda *_: response)
    tracemalloc.start()
    try:
        result = provider.materialize(ref, dest)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.bytes_written == size and response.closed
    assert peak < size // 2
    response = HttpStreamResponse(200, {"Content-Length": "20"}, io.BytesIO(b"short"))
    with pytest.raises(storage.StorageTransientError):
        provider.materialize(ref, dest, overwrite=True)
    assert dest.stat().st_size == size and response.closed
    assert list(tmp_path.iterdir()) == [dest]


def test_relative_source_sync(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("src/nested").mkdir(parents=True)
    Path("src/nested/file").write_bytes(b"body")
    src = storage.ref("src", kind="prefix")
    dest = storage.ref("dest", kind="prefix")
    assert len(src.sync_to(dest).copied) == 1
    assert Path("dest/nested/file").read_bytes() == b"body"
    assert src.sync_to(dest).skipped == ("nested/file",)


def test_sftp_empty_directory_is_distinct_from_missing_or_file(tmp_path):
    def execute(cmd, **kwargs):
        args = shlex.split(cmd[-1])
        assert args[:2] == ["python3", "-c"]
        return subprocess.run([sys.executable, *args[1:]], **kwargs)

    provider = storage.SshStorageProvider(runner=execute, retry_sleep_s=0)
    profile = storage.ssh_storage_profile(
        "test", host="box", remote_root=str(tmp_path), transport="sftp"
    )
    ref = storage.ref("ssh://box/source/", kind="prefix")
    source = tmp_path / "source"
    for _ in range(2):
        with pytest.raises(storage.StorageNotFoundError):
            provider.sync_to_local(ref, tmp_path / "dest", profile=profile)
        source.touch()
    source.unlink()
    source.mkdir()
    assert provider.sync_to_local(ref, tmp_path / "dest", profile=profile).copied == ()
