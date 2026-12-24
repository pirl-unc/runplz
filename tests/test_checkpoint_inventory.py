"""A checkpoint baseline belongs to the complete listing that was restored."""

import os
import uuid
from unittest.mock import patch

import pytest

from runplz import bootstrap, storage
from runplz.storage.errors import StorageConfigError, StorageNotFoundError
from runplz.storage.publication import collect_from_receipt, publish_outputs
from runplz.storage.runtime import PeriodicDirSyncer, build_bootstrap_env, sync_dir_from_uri
from runplz.storage.types import ListPage, ObjectInfo


@pytest.fixture
def checkpoint():
    root = storage.ref(f"memory://{uuid.uuid4().hex}/ckpt/", kind="prefix")
    root.join("one").put(b"one")
    root.join("two").put(b"two")
    return root


def worker(tmp_path, root):
    script = tmp_path / "job.py"
    script.write_text("""
from runplz import App, Image
from pathlib import Path
import os
app=App("checkpoints")
@app.function(image=Image.from_registry("python:3.12-slim"))
def job():
    (Path(os.environ["RUNPLZ_OUT"])/"started").touch()
    return (Path(os.environ["RUNPLZ_CHECKPOINT_DIR"])/"one").read_text()
""")
    return build_bootstrap_env(
        script_path=str(script),
        function_name="job",
        args=[],
        kwargs={},
        out_path=str(tmp_path),
        user_env={"RUNPLZ_CHECKPOINT_URI": root.uri, "RUNPLZ_CHECKPOINT_INTERVAL": "0"},
    )


@pytest.mark.parametrize("mode", ["ok", "missing", "repeated", "no-token", "duplicate"])
def test_checkpoint_baseline(tmp_path, checkpoint, mode):
    provider, _ = storage.resolve_provider(checkpoint)
    a, b = provider.list(checkpoint).entries
    first = ListPage((a,), "next", True)
    pages = {
        "ok": [first, ListPage((b,))],
        "missing": [first, StorageNotFoundError("missing page")],
        "repeated": [first, first],
        "no-token": [ListPage((a,), None, True)],
        "duplicate": [first, ListPage((a,))],
    }
    with (
        patch.dict(os.environ, worker(tmp_path, checkpoint), clear=True),
        patch.object(bootstrap, "_populate_gpu_env"),
        patch("runplz.metrics.probe_gpu_peak_vram_mb", return_value=None),
        patch.object(provider, "list", side_effect=pages[mode]),
        patch.object(provider, "put", wraps=provider.put) as put,
    ):
        if mode == "ok":
            bootstrap.main()
            assert (tmp_path / "started").exists()
            assert (tmp_path / "checkpoints/two").read_bytes() == b"two"
        else:
            with pytest.raises((StorageNotFoundError, StorageConfigError)):
                bootstrap.main()
            assert not (tmp_path / "started").exists()
            assert not list((tmp_path / "checkpoints").iterdir())
        put.assert_not_called()


@pytest.mark.parametrize("scheme", ["memory", "file"])
def test_restored_versions_protect_each_flush(tmp_path, checkpoint, scheme, capsys):
    if scheme == "file":
        checkpoint = storage.ref(tmp_path / "remote", kind="prefix")
        checkpoint.join("one").put(b"one")
    state = checkpoint.join("one")
    sync = PeriodicDirSyncer(tmp_path / "local", checkpoint, interval_s=0)
    sync.restore()
    path = sync.local_dir / "one"
    for value in (b"first", b"second"):
        path.write_bytes(value)
        assert sync.flush() == 1
        assert state.open("rb").read() == value
    state.put(b"newer", overwrite=True)
    assert sync.flush() == 0
    assert state.open("rb").read() == b"newer"
    path.write_bytes(b"mine")
    assert sync.stop() == 0
    assert "sync failed" in capsys.readouterr().err
    assert state.open("rb").read() == b"newer"


def test_checkpoint_created_by_another_worker(tmp_path, checkpoint):
    sync = PeriodicDirSyncer(tmp_path, checkpoint, interval_s=0)
    sync.restore()
    checkpoint.join("new").put(b"other worker")
    (tmp_path / "new").write_bytes(b"local")
    assert sync.stop() == 0
    assert checkpoint.join("new").open("rb").read() == b"other worker"


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
def test_inventory_collision_before_first_write(tmp_path, checkpoint, kind):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("one", "two"):
        (src / name).write_text(name)
    receipt = publish_outputs(src, [storage.output(tmp_path / "published")])
    dest = tmp_path / "out"
    dest.mkdir()
    one, two = dest / "one", dest / "two"
    one.write_text("original")
    if kind == "symlink":
        two.symlink_to(one)
    elif kind == "hardlink":
        two.hardlink_to(one)
    else:
        two.mkdir()
    with pytest.raises(StorageConfigError):
        collect_from_receipt(receipt, "default", dest)
    with pytest.raises(StorageConfigError):
        sync_dir_from_uri(checkpoint, dest)
    assert one.read_text() == "original"


@pytest.mark.parametrize("names", [("PART", "part"), ("é", "e\u0301"), ("data", "data/nested")])
def test_restore_respects_destination_filesystem(tmp_path, checkpoint, names):
    for name in names:
        checkpoint.join(name).put(name.encode())
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / names[0]).touch()
    dest = tmp_path / "dest"
    if "/" in names[1] or (probe / names[1]).exists():
        with pytest.raises(StorageConfigError, match="collide"):
            sync_dir_from_uri(checkpoint, dest)
        assert not list(dest.iterdir())
    else:
        assert sync_dir_from_uri(checkpoint, dest) == 4
        for name in names:
            assert (dest / name).read_bytes() == name.encode()


@pytest.mark.parametrize("scheme,expected", [("s3", '"entity"'), ("r2", '"entity"'), ("gs", "123")])
def test_checkpoint_uses_provider_write_condition(tmp_path, scheme, expected):
    root = storage.ref(f"{scheme}://bucket/prefix/", kind="prefix")
    provider, _ = storage.resolve_provider(root)
    item = ObjectInfo(ref=root.join("state"), version="123", etag="entity")

    def download(ref, path, **kwargs):
        path.write_bytes(b"original")

    sync = PeriodicDirSyncer(tmp_path, root, interval_s=0)
    with (
        patch.object(provider, "list", return_value=ListPage((item,))),
        patch.object(provider, "materialize", side_effect=download),
        patch.object(provider, "put", return_value=item) as put,
    ):
        sync.restore()
        (tmp_path / "state").write_bytes(b"updated")
        assert sync.stop() == 1
        assert put.call_args.kwargs["if_match"] == expected
