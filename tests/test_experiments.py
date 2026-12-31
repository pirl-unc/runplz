"""Exercise the archive over a simulated gcloud process boundary, never a real bucket."""

import csv
import io
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from runplz import App, GcpConfig, Image, cli, experiments
from runplz.experiments import (
    ExperimentArchive,
    format_experiment_folder,
    parse_experiment_folder,
    publish_experiment,
    reindex_experiments_bucket,
)

BUCKET = "gs://test-archive"
FOLDER = "2026-01-01-03h04m05s-baseline"
PREFIX = FOLDER + "/"
UTC = datetime(2026, 1, 1, 3, 4, 5, tzinfo=timezone.utc)


class Bucket(dict):
    """Store the bytes and generations written by the command line under test."""

    def __init__(self):
        super().__init__()
        self.generations = {}
        self.calls = []
        self.after_sync = lambda: None
        self.before_copy = lambda key: None

    def __setitem__(self, key, value):
        self.generations[key] = self.generations.get(key, 0) + 1
        super().__setitem__(key, value)

    def run(self, args, *, input, stdout, check):
        assert args[:2] == ["gcloud", "storage"] and check and stdout == subprocess.PIPE
        self.calls.append(args[2:])
        action = args[2]
        output = b""
        if action == "objects":
            assert args[3] == "list" and args[4].startswith(BUCKET + "/")
            assert args[4].endswith("/**") and "--raw" in args
            prefix = args[4][len(BUCKET) + 1 : -2]
            rows = [
                dict(name=k, size=str(len(v)), generation=str(self.generations[k]))
                for k, v in reversed(self.items())
                if k.startswith(prefix)
            ]
            rows.append(
                dict(name=PREFIX + "removed", size="10", generation="5", timeDeleted="2026")
            )
            output = json.dumps(rows).encode()
        elif action == "cp":
            assert args[-2] == "-" and args[-1].startswith(BUCKET + "/")
            key = args[-1][len(BUCKET) + 1 :]
            self.before_copy(key)
            if f"--if-generation-match={self.generations.get(key, 0)}" not in args:
                raise subprocess.CalledProcessError(1, args)
            self[key] = input
        elif action == "cat":
            key, generation = args[-1][len(BUCKET) + 1 :].rsplit("#", 1)
            assert self.generations[key] == int(generation)
            output = self[key]
        else:
            assert action == "rsync" and "--recursive" in args and "--ignore-symlinks" in args
            source = Path(args[-2])
            prefix = args[-1][len(BUCKET) + 1 :]
            (pattern,) = [s.partition("=")[2] for s in args if s.startswith("--exclude=")]
            # Leading ^...^ is gcloud list delimiter syntax, not an anchor.
            assert not pattern.startswith("^") and "," not in pattern
            for p in source.rglob("*"):
                name = p.relative_to(source).as_posix()
                if p.is_file() and not p.is_symlink() and not re.match(pattern, name):
                    if prefix + name in self:
                        assert "--checksums-only" in args
                    else:
                        assert "--if-generation-match=0" in args or "--checksums-only" in args
                    self[prefix + name] = p.read_bytes()
            self.after_sync()
        return subprocess.CompletedProcess(args, 0, output)


@pytest.fixture
def bucket(monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(experiments.subprocess, "run", bucket.run)
    return bucket


@pytest.fixture
def artifacts(tmp_path):
    directory = tmp_path / FOLDER
    directory.mkdir()
    (directory / "result").write_bytes(b"result")
    return directory


def test_folder_roundtrip():
    for stamp in (UTC, UTC.replace(tzinfo=None), UTC.astimezone(timezone(-timedelta(hours=8)))):
        assert format_experiment_folder("  BASEline++", timestamp=stamp) == FOLDER
    assert format_experiment_folder(FOLDER + "/", timestamp=datetime(2000, 1, 1)) == FOLDER
    assert parse_experiment_folder(FOLDER + "/") == (UTC, "baseline")
    assert parse_experiment_folder(format_experiment_folder("a_B..C"))[1] == "a-b-c"
    for invalid in (
        FOLDER.replace("01-01", "02-29"),
        PREFIX + "extra",
        "2026-01-02",
        FOLDER.upper(),
    ):
        assert parse_experiment_folder(invalid) is None
    with pytest.raises(ValueError, match="letter or digit"):
        format_experiment_folder("//")


def test_publish_filters_and_preserves_source(artifacts, bucket):
    (artifacts / "EXPERIMENT.yaml").write_bytes(b"command: run\nnote: before\n")
    (artifacts / "link").symlink_to(artifacts / "result")
    for key in [
        "__pycache__/keep.out",
        "nested/__pycache__/a.py",
        "nested/.DS_Store",
        ".git/config",
        ".pytest_cache/README",
        ".runplz/result.json",
        "nested/x.pyc",
        "nested/zero",
    ]:
        p = artifacts / key
        p.parent.mkdir(exist_ok=True, parents=True)
        p.touch()
    record = publish_experiment(
        artifacts,
        bucket=BUCKET + "/",
        metadata={
            "note": "a | b\nline 2",
            "folder": "ignored",
            "original_uris": ["gs://from/a", "gs://from/b"],
        },
    )
    assert set(bucket) == {
        PREFIX + "result",
        PREFIX + "nested/zero",
        PREFIX + "EXPERIMENT.yaml",
        "INDEX.yaml",
        "MANIFEST.tsv",
        "README.md",
    }
    header = yaml.safe_load(bucket[PREFIX + "EXPERIMENT.yaml"])
    assert header["note"] == "a | b\nline 2" and header["command"] == "run"
    assert header["timestamp_utc"] == "2026-01-01T03:04:05Z"
    assert record["folder"] == FOLDER and record["verified"] and record["objects"] == 3
    assert record["bytes"] == len(bucket[PREFIX + "EXPERIMENT.yaml"]) + 6
    assert (artifacts / "EXPERIMENT.yaml").read_bytes() == b"command: run\nnote: before\n"
    # Match the indented subset read by earlier archive clients.
    assert b"experiments:\n  - " in bucket["INDEX.yaml"]
    assert b"original_uris:\n      - gs://from/a" in bucket["INDEX.yaml"]
    assert b'note: "a | b\\nline 2"' in bucket["INDEX.yaml"]
    index = yaml.safe_load(bucket["INDEX.yaml"])
    assert index["experiments"] == [record]
    assert index["region"] == "US-EAST1"
    (row,) = list(csv.DictReader(io.StringIO(bucket["MANIFEST.tsv"].decode()), delimiter="\t"))
    assert row["note"] == header["note"] and row["original_uris"] == "gs://from/a;gs://from/b"
    assert r"a \| b line 2" in bucket["README.md"].decode()
    snapshot = dict(bucket)
    assert reindex_experiments_bucket("test-archive") == index
    assert snapshot == bucket


def test_reindex_legacy_curated_fields_live_totals_and_shared_assets(bucket):
    prior = {
        "schema": "custom.v1",
        "region": "EU",
        "experiments": [
            {
                "folder": FOLDER,
                "original_uris": ["gs://from"],
                "note": "curated",
                "bytes": 42,
                "custom": 7,
            },
            {"folder": "deleted", "note": "gone"},
        ],
        "shared_assets": [{"prefix": "shared/a", "note": "cache"}],
    }
    bucket["INDEX.yaml"] = yaml.safe_dump(prior).encode()
    bucket[PREFIX + "out/value"] = b"payload"
    bucket[PREFIX + "EXPERIMENT.yaml"] = b"note: auto\noriginal_uris: []\nother: field\n"
    bucket["2024-02-29-00h00m00s-legacy/old"] = b"old"
    bucket["shared/a/sub/data"] = b"cached"
    bucket["shared/b/ASSET.yaml"] = b"note: other"
    bucket["shared/loose"] = bucket["test/junk"] = bucket["shared/c/"] = b"ignored"
    index = reindex_experiments_bucket(BUCKET)
    legacy, record = index["experiments"]
    assert legacy["bytes"] == 3 and not legacy["verified"]
    assert record["custom"] == 7 and record["other"] == "field"
    assert record["note"] == "curated" and record["original_uris"] == ["gs://from"]
    assert record["bytes"] == len(bucket[PREFIX + "EXPERIMENT.yaml"]) + 7
    assert index["total_bytes"] == record["bytes"] + 3 and index["total_objects"] == 3
    assert index["experiment_count"] == index["shared_asset_count"] == 2
    assert index["schema"] == "custom.v1" and index["region"] == "EU"
    assert index["shared_total_bytes"] == 6 + len(bucket["shared/b/ASSET.yaml"])
    assert [a["note"] for a in index["shared_assets"]] == ["cache", "other"]


def test_refuse_replace_and_allow_explicit_resume(artifacts, bucket):
    bucket[PREFIX + "result"] = b"older!"
    with pytest.raises(FileExistsError, match="allow_overwrite"):
        publish_experiment(artifacts, bucket=BUCKET)
    assert bucket == {PREFIX + "result": b"older!"}
    bucket[PREFIX + "unexpected"] = b""
    with pytest.raises(FileExistsError, match="Extra"):
        publish_experiment(artifacts, bucket=BUCKET, allow_overwrite=True)
    del bucket[PREFIX + "unexpected"]
    publish_experiment(artifacts, bucket=BUCKET, allow_overwrite=True, update_index=False)
    assert bucket[PREFIX + "result"] == b"result" and "INDEX.yaml" not in bucket


@pytest.mark.parametrize("damage", ["missing", "size", "rename", "extra"])
def test_failed_verification_never_updates_index(damage, artifacts, bucket):
    def damage_sync():
        if damage == "missing":
            del bucket[PREFIX + "result"]
        elif damage == "size":
            bucket[PREFIX + "result"] += b"!"
        elif damage == "rename":
            bucket[PREFIX + "other"] = bucket.pop(PREFIX + "result")
        else:
            bucket[PREFIX + "extra"] = b""

    bucket.after_sync = damage_sync
    with pytest.raises(RuntimeError, match="expected 2 objects"):
        publish_experiment(artifacts, bucket=BUCKET)
    assert "INDEX.yaml" not in bucket


@pytest.mark.parametrize("key", [PREFIX + "EXPERIMENT.yaml", "INDEX.yaml"])
def test_conditional_writes_respect_concurrent_uploads(key, artifacts, bucket):
    def race(target):
        if key == target:
            bucket[key] = b"concurrent edit"

    bucket.before_copy = race
    with pytest.raises(subprocess.CalledProcessError):
        publish_experiment(artifacts, bucket=BUCKET)
    assert bucket[key] == b"concurrent edit"


def test_reindex_refuses_invalid_catalog_and_ambiguous_headers(bucket):
    bucket["INDEX.yaml"] = b"not a mapping"
    with pytest.raises(ValueError, match="mapping"):
        reindex_experiments_bucket(BUCKET)
    assert list(bucket) == ["INDEX.yaml"]
    bucket.clear()
    bucket["shared/*/ASSET.yaml"] = b"malformed"
    with pytest.raises(ValueError, match="Ambiguous"):
        reindex_experiments_bucket(BUCKET)


def test_validation_before_gcloud(monkeypatch, tmp_path, bucket):
    with pytest.raises(ValueError, match="bucket"):
        publish_experiment(tmp_path, bucket=BUCKET + "/prefix")
    with pytest.raises(ValueError, match="wildcards"):
        publish_experiment(tmp_path / "*", bucket=BUCKET)
    with pytest.raises(FileNotFoundError):
        publish_experiment(tmp_path / "does-not-exist", bucket=BUCKET)
    with pytest.raises(ValueError, match="empty"):
        publish_experiment(tmp_path, bucket=BUCKET)
    with pytest.raises(ValueError, match="subdirectory"):
        ExperimentArchive(BUCKET, ".")
    (tmp_path / "file").touch()
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(RuntimeError, match="runplz"):
        publish_experiment(tmp_path, bucket=BUCKET)
    assert not bucket.calls


def test_standalone_cli(artifacts, bucket, capsys):
    common = ["--bucket", BUCKET]
    cli.main(
        [
            "experiments",
            "publish",
            str(artifacts),
            *common,
            "--metadata",
            '{"note":"good"}',
            "--no-update-index",
        ]
    )
    assert "INDEX.yaml" not in bucket and PREFIX in capsys.readouterr().out
    cli.main(["experiments", "reindex", *common, "--region", "US-WEST1"])
    assert "INDEX.yaml" in capsys.readouterr().out
    assert yaml.safe_load(bucket["INDEX.yaml"])["region"] == "US-WEST1"
    with pytest.raises(SystemExit):
        cli.main(["experiments", "publish", str(artifacts), *common, "--metadata", "[]"])


@pytest.mark.parametrize("args", [[], ["--no-log-file"]])
def test_app_hook_once_with_or_without_driver_log(artifacts, bucket, monkeypatch, args):
    app = App("demo", experiment_archive=ExperimentArchive(BUCKET, FOLDER, name=FOLDER))
    app.repo_root = artifacts.parent
    script = artifacts.parent / "job.py"
    script.touch()
    monkeypatch.setattr(cli, "_load_app", lambda path: app)

    @app.local_entrypoint()
    def run(steps: int = 1):
        (artifacts / "result").write_text(str(steps))

    cli.main(["local", str(script), *args, "--steps=2"])
    assert bucket[PREFIX + "result"] == b"2"
    assert sum(call[0] == "rsync" for call in bucket.calls) == 1


def test_no_upload_on_failed_driver_or_escaped_path(tmp_path, bucket):
    app = App("test", experiment_archive=ExperimentArchive(BUCKET, "archive"))
    app.bind("local", repo_root=tmp_path)
    with pytest.raises(RuntimeError, match="local_entrypoint"):
        app.run_entrypoint()

    @app.local_entrypoint()
    def run(fail):
        if fail:
            raise LookupError("driver failed")

    with pytest.raises(LookupError):
        app.run_entrypoint(True)
    (tmp_path / "archive").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="stay inside"):
        app.run_entrypoint(False)
    app.bind("modal", repo_root=tmp_path, detach=True)
    with pytest.raises(ValueError, match="attached"):
        app.run_entrypoint(False)
    assert not bucket.calls


@pytest.mark.parametrize("mode", ["dry_run", "detach"])
def test_no_upload_for_nonblocking_config(tmp_path, bucket, mode):
    cfg = GcpConfig(project="test", zone="us-east1-b", **{mode: True})
    app = App("test", gcp_config=cfg, experiment_archive=ExperimentArchive(BUCKET, "archive"))

    @app.function(image=Image.from_registry("test"))
    def work():
        pass

    (tmp_path / "job.py").touch()
    work.module_file = str(tmp_path / "job.py")
    app.bind("gcp", repo_root=tmp_path)

    @app.local_entrypoint()
    def run():
        work.remote()

    with pytest.raises(ValueError, match="attached"):
        app.run_entrypoint()
    assert not bucket.calls


def test_archive_waits_for_spawn_and_stops_on_worker_failure(artifacts, bucket, monkeypatch):
    app = App(FOLDER, experiment_archive=ExperimentArchive(BUCKET, FOLDER))

    @app.function(image=Image.from_registry("test"))
    def work():
        pass

    work.module_file = str(artifacts.parent / "job.py")
    app.bind("local", repo_root=artifacts.parent)

    @app.local_entrypoint()
    def run():
        work.spawn()
        return 17

    def worker(*args, **kwargs):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(type(work), "_execute_with_retries", worker)
    with pytest.raises(RuntimeError, match="worker failed"):
        app.run_entrypoint()
    assert not bucket.calls
    monkeypatch.setattr(type(work), "_execute_with_retries", lambda *a, **kw: (None, 1))
    assert app.run_entrypoint() == 17
    assert bucket[PREFIX + "result"] == b"result"
    app.shutdown_spawn_pool()
