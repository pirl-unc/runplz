"""Tests for selective detached-run artifact collection and size preflight (#177)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import cli
from runplz.backends import cloudflare_runs, modal_runs
from runplz.storage import (
    COLLECTION_PROFILES,
    CollectionEntry,
    CollectionFilter,
    FakeStorageProvider,
    HashingWriter,
    StorageProfile,
    build_collection_filter,
    match_collection_glob,
    preflight_collection,
    register_profile,
    register_provider,
    unregister_profile,
)


def test_match_collection_glob_basename_and_nested_paths():
    assert match_collection_glob("metrics.csv", "*.csv")
    assert match_collection_glob("nested/dir/metrics.csv", "*.csv")
    assert not match_collection_glob("nested/dir/weights.pkl", "*.csv")
    assert match_collection_glob("fold_1/metrics.csv", "fold_*/metrics.csv")
    assert match_collection_glob("a/b/c/metrics.csv", "**/metrics.csv")
    assert match_collection_glob("metrics.csv", "**/metrics.csv")
    assert match_collection_glob("a/b/c.txt", "a/**/c.txt")
    assert match_collection_glob("a/x.txt", "a/?.txt")
    assert match_collection_glob("a/1.txt", "a/[0-9].txt")
    assert match_collection_glob("a/z.txt", "a/[!0-9].txt")
    assert match_collection_glob("a/[weird.txt", "a/[weird.txt")
    assert match_collection_glob("a/b/c", "a/**")


def test_collection_filter_profiles_and_validation():
    assert set(COLLECTION_PROFILES) >= {"all", "metadata", "tabular", "lightweight"}

    f_all = CollectionFilter()
    assert f_all.is_unfiltered
    assert f_all.matches("anything/weights.pkl")

    f_meta = build_collection_filter(profile="metadata", include=("*.csv",), exclude=("*debug*",))
    assert not f_meta.is_unfiltered
    assert f_meta.matches("run/manifest.json")
    assert f_meta.matches("sub/metrics.csv")
    assert not f_meta.matches("sub/debug_metrics.csv")
    assert not f_meta.matches("weights/model.pkl")

    f_light = CollectionFilter(profile="lightweight")
    assert f_light.matches("metrics.csv")
    assert not f_light.matches("weights/training_init.pkl")
    assert not f_light.matches("checkpoint.pt")

    roundtrip = CollectionFilter.from_dict(f_meta.to_dict())
    assert roundtrip == f_meta
    assert CollectionFilter.from_dict(None) == CollectionFilter()

    with pytest.raises(ValueError, match="Unknown collection profile"):
        CollectionFilter(profile="nonexistent")
    with pytest.raises(ValueError, match="non-empty string"):
        CollectionFilter(include=("",))
    with pytest.raises(ValueError, match="non-empty string"):
        CollectionFilter(exclude=("   ",))


def test_preflight_collection_counts_caps_headroom_and_unknown_sizes(tmp_path, monkeypatch):
    entries = [
        CollectionEntry("metrics.csv", 1_000),
        CollectionEntry("manifest.json", 500),
        CollectionEntry("weights.pkl", 50_000),
    ]
    fake_usage = SimpleNamespace(total=100_000, used=80_000, free=20_000)
    monkeypatch.setattr("runplz.storage.collection.shutil.disk_usage", lambda _p: fake_usage)

    # Full download exceeds headroom (20_000 - 51_500 < 5_000)
    blocked = preflight_collection(
        entries, CollectionFilter(), tmp_path / "new-subdir", min_free_bytes=5_000
    )
    assert not blocked.ok
    assert "Insufficient local disk headroom" in (blocked.reason or "")
    assert "BLOCKED" in blocked.format_summary()
    assert blocked.selected_files == 3
    assert blocked.selected_bytes == 51_500
    assert blocked.to_dict()["ok"] is False

    # Filtered download fits comfortably
    ok = preflight_collection(
        entries,
        CollectionFilter(profile="lightweight"),
        tmp_path,
        min_free_bytes=5_000,
        max_bytes=10_000,
    )
    assert ok.ok
    assert ok.selected_files == 2
    assert ok.skipped_files == 1
    assert ok.selected_bytes == 1_500
    assert ok.skipped_bytes == 50_000
    assert "Preflight: 2 selected" in ok.format_summary()

    # max_bytes exceeded
    over_cap = preflight_collection(entries, CollectionFilter(), tmp_path, max_bytes=10_000)
    assert not over_cap.ok
    assert "exceeding max transfer cap" in (over_cap.reason or "")

    # Unknown sizes fail closed when hard caps are requested
    unknown_entries = [CollectionEntry("mystery.bin", None)]
    unk_max = preflight_collection(unknown_entries, CollectionFilter(), tmp_path, max_bytes=10_000)
    assert not unk_max.ok
    assert "unknown size" in (unk_max.reason or "")
    assert "unknown sizes: 1" in unk_max.format_summary()

    unk_free = preflight_collection(
        unknown_entries, CollectionFilter(), tmp_path, min_free_bytes=1_000
    )
    assert not unk_free.ok
    assert "unknown size" in (unk_free.reason or "")

    # Disk usage failure fails closed when min_free_bytes is set
    monkeypatch.setattr(
        "runplz.storage.collection.shutil.disk_usage",
        mock.Mock(side_effect=OSError("no statvfs")),
    )
    no_disk = preflight_collection(entries, CollectionFilter(), tmp_path, min_free_bytes=1_000)
    assert not no_disk.ok
    assert "Cannot determine local free disk space" in (no_disk.reason or "")

    with pytest.raises(ValueError, match="min_free_bytes"):
        preflight_collection(entries, CollectionFilter(), tmp_path, min_free_bytes=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        preflight_collection(entries, CollectionFilter(), tmp_path, max_bytes=-1)


def test_hashing_writer_computes_sha256_and_byte_count(tmp_path):
    target = tmp_path / "out.bin"
    payload = b"hello selective collection"
    with target.open("wb") as raw:
        w = HashingWriter(raw)
        assert w.write(payload[:10]) == 10
        assert w.write(payload[10:]) == len(payload) - 10
        w.flush()
        assert isinstance(w.fileno(), int)
    assert w.bytes_written == len(payload)
    assert w.sha256 == hashlib.sha256(payload).hexdigest()
    assert target.read_bytes() == payload


def _make_fake_modal_volume(files_map: dict[str, bytes], *, remote_root: str):
    file_type = SimpleNamespace(FILE=1, DIRECTORY=2)

    class FakeVolume:
        object_id = "vo-testvol"

        def hydrate(self):
            return self

        def iterdir(self, root, recursive=True):
            yield SimpleNamespace(path=f"{root}/sub", type=file_type.DIRECTORY, size=0)
            for rel, data in files_map.items():
                yield SimpleNamespace(path=f"{root}/{rel}", type=file_type.FILE, size=len(data))

        def read_file_into_fileobj(self, remote_path, f):
            rel = remote_path.removeprefix(remote_root.lstrip("/") + "/")
            f.write(files_map[rel])

    return FakeVolume(), file_type


def _prepare_modal_receipt(tmp_path: Path) -> Path:
    out_dir = tmp_path / "modal-out"
    path, receipt = modal_runs.prepare_run(out_dir, "demo", "train", "my-vol")
    receipt.update(
        app_id="ap-abc",
        function_id="fu-abc",
        call_id="fc-abc",
        volume_id="vo-testvol",
        environment="main",
        launch_state="submitted",
    )
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return out_dir


def test_modal_selective_download_records_partial_and_checksums(tmp_path, monkeypatch, capsys):
    out_dir = _prepare_modal_receipt(tmp_path)
    receipt = json.loads((out_dir / ".runplz" / "run.json").read_text())
    files_map = {
        "metrics.csv": b"step,loss\n1,0.5\n",
        "sub/manifest.json": b'{"ok": true}\n',
        "weights/init.pkl": b"X" * 4096,
    }
    fake_vol, file_type = _make_fake_modal_volume(files_map, remote_root=receipt["remote_path"])
    monkeypatch.setitem(sys.modules, "modal.volume", SimpleNamespace(FileEntryType=file_type))
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(Volume=SimpleNamespace(from_name=lambda *_a, **_kw: fake_vol)),
    )

    staging = tmp_path / "staging"
    staging.mkdir()

    # Listing worker returns all candidate files with sizes
    listed = modal_runs._worker("list", out_dir)
    assert len(listed["entries"]) == 3

    # Selective download excludes weights.pkl and marks complete=False
    options = {"filter": {"profile": "lightweight", "include": [], "exclude": []}}
    dl = modal_runs._worker("download", out_dir, staging, options)
    assert dl["files"] == 2
    assert dl["skipped_files"] == 1
    assert dl["skipped_bytes"] == 4096
    assert dl["complete"] is False
    assert (out_dir / "metrics.csv").read_bytes() == files_map["metrics.csv"]
    assert (out_dir / "sub" / "manifest.json").read_bytes() == files_map["sub/manifest.json"]
    assert not (out_dir / "weights" / "init.pkl").exists()
    inv_by_path = {item["path"]: item for item in dl["inventory"]}
    assert (
        inv_by_path["metrics.csv"]["sha256"] == hashlib.sha256(files_map["metrics.csv"]).hexdigest()
    )

    # Over-cap download fails BEFORE downloading any files
    with pytest.raises(ValueError, match="exceeding max transfer cap"):
        modal_runs._worker("download", out_dir, staging, {"max_bytes": 5})

    # High-level collect() with dry_run and with selective filter
    def fake_bounded(op, od, *, timeout, options=None):
        if op == "probe":
            return {"state": "succeeded", "exit_code": 0}
        if op == "list":
            return listed
        return modal_runs._worker("download", od, staging, options)

    monkeypatch.setattr(modal_runs, "_bounded_worker", fake_bounded)

    rc_dry = modal_runs.collect(out_dir, profile="lightweight", dry_run=True)
    assert rc_dry == 0
    assert "Preflight: 2 selected" in capsys.readouterr().out

    rc_dry_blocked = modal_runs.collect(out_dir, max_bytes=10, dry_run=True)
    assert rc_dry_blocked == 2
    assert "BLOCKED" in capsys.readouterr().out

    rc_partial = modal_runs.collect(out_dir, include=("*.csv",))
    assert rc_partial == 0
    assert "Partially collected" in capsys.readouterr().out
    col_doc = json.loads((out_dir / ".runplz" / "modal-collection.json").read_text())
    assert col_doc["complete"] is False
    assert col_doc["stats"]["collected_files"] == 1
    assert col_doc["stats"]["skipped_files"] == 2
    assert len(col_doc["files"]) == 1

    # Full unfiltered collection marks complete=True
    rc_full = modal_runs.collect(out_dir)
    assert rc_full == 0
    col_full = json.loads((out_dir / ".runplz" / "modal-collection.json").read_text())
    assert col_full["complete"] is True
    assert col_full["stats"]["collected_files"] == 3
    assert col_full["stats"]["skipped_files"] == 0


def test_modal_collect_validates_negative_limits(tmp_path):
    out_dir = _prepare_modal_receipt(tmp_path)
    with pytest.raises(ValueError, match="min_free_bytes"):
        modal_runs.collect(out_dir, min_free_bytes=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        modal_runs.collect(out_dir, max_bytes=-1)


def test_cloudflare_selective_collect_dry_run_and_inventory(tmp_path, capsys):
    from runplz.storage import ref as storage_ref
    from runplz.storage import resolve_provider

    profile_name = "cf-selective-prof"
    orig_r2, _ = resolve_provider(storage_ref("r2://b/k"))
    fake = FakeStorageProvider(name="r2", schemes=("r2",))
    try:
        register_provider(fake, replace=True)
        register_profile(
            StorageProfile(name=profile_name, provider="r2", scheme="r2"), replace=True
        )
        out_dir = tmp_path / "cf-out"
        token_path = tmp_path / "token"
        token_path.write_text("tok", encoding="utf-8")
        _, receipt = cloudflare_runs.prepare_run(
            out_dir,
            app_name="demo",
            function_name="train",
            worker_name="runplz-demo",
            worker_url="https://runplz-demo.workers.dev",
            token_path=token_path,
            bucket_name="my-bucket",
            profile=profile_name,
        )
        prefix_ref = storage_ref(
            f"r2://my-bucket{receipt['remote_path']}/", profile=profile_name, kind="prefix"
        )
        prefix_ref.join("metrics.csv").put(b"a,b\n1,2\n")
        prefix_ref.join("model.pkl").put(b"Z" * 2048)
        prefix_ref.join(".runplz/other.tmp").put(b"ignored")
        prefix_ref.join(".runplz/cloudflare-result.json").put(
            json.dumps({"run_id": receipt["run_id"], "exit_code": 0}).encode()
        )

        with pytest.raises(ValueError, match="min_free_bytes"):
            cloudflare_runs.collect(out_dir, min_free_bytes=-1)
        with pytest.raises(ValueError, match="max_bytes"):
            cloudflare_runs.collect(out_dir, max_bytes=-1)

        # Dry run passes with lightweight filter and does not download
        rc_dry = cloudflare_runs.collect(out_dir, profile="lightweight", dry_run=True)
        assert rc_dry == 0
        assert not (out_dir / "metrics.csv").exists()
        assert "Preflight: 1 selected" in capsys.readouterr().out

        # Dry run blocks when max_bytes exceeded
        assert cloudflare_runs.collect(out_dir, max_bytes=5, dry_run=True) == 2

        # Real selective collect raises when cap violated before writing anything
        with pytest.raises(ValueError, match="exceeding max transfer cap"):
            cloudflare_runs.collect(out_dir, max_bytes=5)
        assert not (out_dir / "metrics.csv").exists()

        # Selective collect downloads only metrics.csv and marks complete=False
        rc = cloudflare_runs.collect(out_dir, include=("*.csv",))
        assert rc == 0
        assert (out_dir / "metrics.csv").read_bytes() == b"a,b\n1,2\n"
        assert not (out_dir / "model.pkl").exists()
        col_doc = json.loads((out_dir / ".runplz" / "cloudflare-collection.json").read_text())
        assert col_doc["complete"] is False
        assert col_doc["stats"]["collected_files"] == 1
        assert col_doc["stats"]["skipped_files"] == 1
        assert col_doc["files"][0]["sha256"] == hashlib.sha256(b"a,b\n1,2\n").hexdigest()

        # Unfiltered collect downloads everything and marks complete=True
        rc_all = cloudflare_runs.collect(out_dir)
        assert rc_all == 0
        assert (out_dir / "model.pkl").read_bytes() == b"Z" * 2048
        col_all = json.loads((out_dir / ".runplz" / "cloudflare-collection.json").read_text())
        assert col_all["complete"] is True
        assert col_all["stats"]["collected_files"] == 2
    finally:
        unregister_profile(profile_name)
        register_provider(orig_r2, replace=True)


def test_cli_collect_passes_selective_flags_and_validates(tmp_path, monkeypatch):
    collect = mock.Mock(return_value=0)
    monkeypatch.setattr(modal_runs, "collect", collect)

    rc = cli.main(
        [
            "collect",
            "--outputs-dir",
            str(tmp_path),
            "--include",
            "*.csv",
            "--include",
            "*.json",
            "--exclude",
            "*.pkl",
            "--profile",
            "metadata",
            "--min-free-gb",
            "2.5",
            "--max-mb",
            "50",
            "--dry-run",
        ]
    )
    assert rc == 0
    collect.assert_called_once_with(
        tmp_path.resolve(),
        timeout=600,
        include=("*.csv", "*.json"),
        exclude=("*.pkl",),
        profile="metadata",
        min_free_bytes=int(2.5 * (1024**3)),
        max_bytes=int(50 * (1024**2)),
        dry_run=True,
    )

    with pytest.raises(SystemExit):
        cli.main(["collect", "--min-free-gb", "-1"])
    with pytest.raises(SystemExit):
        cli.main(["collect", "--max-mb", "-5"])
    # Unused io check cleanup
    assert isinstance(io.BytesIO(), io.BytesIO)
