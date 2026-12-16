"""Offline tests for Colab Google Drive and cloud FUSE mounts (#253)."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, ColabConfig, Image, storage
from runplz.backends import colab
from runplz.storage.volumes import resolve_volumes


def test_colab_config_mount_and_fuse_validation():
    cfg = ColabConfig(mount_drive=True, drive_mount_point="/content/drive", fuse_mode="rclone")
    assert cfg.mount_drive is True
    assert cfg.fuse_mode == "rclone"

    with pytest.raises(ValueError, match="ColabConfig.mount_drive"):
        ColabConfig(mount_drive="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ColabConfig.drive_mount_point"):
        ColabConfig(drive_mount_point="relative/path")
    with pytest.raises(ValueError, match="ColabConfig.fuse_mode"):
        ColabConfig(fuse_mode="s3fs")


def test_build_colab_mount_specs_drive_fuse_and_stage_fallback():
    storage.profile("colab-r2", "r2", account_id="acct123", register=True, replace=True)
    storage.profile("colab-gs", "gs", anonymous=True, register=True, replace=True)
    try:
        vols = {
            "/drive_data": storage.volume("drive://MyDrive/openvax", access="rw"),
            "/r2_in": storage.volume("r2://bio-bucket/refs", profile="colab-r2", access="ro"),
            "/gs_in": storage.volume("gs://public-bucket/genome", profile="colab-gs", access="ro"),
            "/http_in": storage.volume("https://example.org/file.tsv", access="ro", mode="stage"),
        }
        resolved = resolve_volumes("colab", vols)

        # Default fuse_mode="auto" + mount_drive=True
        specs, staged = colab.build_colab_mount_specs(resolved, ColabConfig(mount_drive=True))
        kinds = [(s["kind"], s["target"]) for s in specs]
        assert ("drive", "/content/drive") in kinds
        assert ("drive", "/drive_data") in kinds
        assert ("fuse", "/r2_in") in kinds
        assert ("fuse", "/gs_in") in kinds
        assert [rv.target for rv in staged] == ["/http_in"]

        r2_spec = next(s for s in specs if s["target"] == "/r2_in")
        assert r2_spec["scheme"] == "r2"
        assert r2_spec["bucket"] == "bio-bucket"
        assert r2_spec["prefix"] == "refs"
        assert r2_spec["endpoint"] == "https://acct123.r2.cloudflarestorage.com"
        assert r2_spec["credentials_env_prefix"] == "R2_"
        assert r2_spec["access"] == "ro"

        # fuse_mode="stage" demotes cloud buckets to staged_volumes while keeping Drive mounted
        specs_stage, staged_stage = colab.build_colab_mount_specs(
            resolved, ColabConfig(fuse_mode="stage")
        )
        assert [s["target"] for s in specs_stage] == ["/drive_data"]
        assert sorted(rv.target for rv in staged_stage) == ["/gs_in", "/http_in", "/r2_in"]
        assert all(rv.delivery == "stage" for rv in staged_stage)

        # Explicit drive mount at drive_mount_point avoids duplicate mount when mount_drive=True
        root_res = resolve_volumes(
            "colab", {"/content/drive": storage.volume("drive://MyDrive", access="rw")}
        )
        specs_root, _ = colab.build_colab_mount_specs(root_res, ColabConfig(mount_drive=True))
        assert len(specs_root) == 1
    finally:
        storage.unregister_profile("colab-r2")
        storage.unregister_profile("colab-gs")


def _load_worker_mount_helpers(mount_specs: list[dict]) -> dict:
    src = colab._WORKER_TEMPLATE.format(
        workspace="/content/workspace",
        out_dir="/content/out",
        repo_tar="/content/repo.tar.gz",
        out_tar="/content/out.tar.gz",
        result_json="/content/result.json",
        done_flag="/content/done",
        image_ops=[],
        container_env={},
        preconditions={},
        timeout=60,
    )
    src = src.replace("_MOUNT_SPECS = []", f"_MOUNT_SPECS = {mount_specs!r}", 1)
    # Strip trailing `_main()` call to unit-test `_setup_mounts` / `_teardown_mounts` directly.
    src = src.rsplit("_main()", 1)[0]
    ns: dict = {}
    exec(compile(src, "<colab-worker>", "exec"), ns)
    return ns


def test_worker_setup_and_teardown_drive_gcsfuse_and_rclone(tmp_path):
    drive_mp = tmp_path / "drive"
    (drive_mp / "MyDrive" / "openvax").mkdir(parents=True)
    drive_link = tmp_path / "data_link"
    gcs_target = tmp_path / "gcs_mnt"
    r2_target = tmp_path / "r2_mnt"
    gs_rclone_target = tmp_path / "gs_rclone_mnt"

    specs = [
        {
            "kind": "drive",
            "target": str(drive_link),
            "subpath": "MyDrive/openvax",
            "mount_point": str(drive_mp),
            "access": "rw",
        },
        {
            "kind": "fuse",
            "scheme": "gs",
            "bucket": "genomics-bkt",
            "prefix": "hg38",
            "target": str(gcs_target),
            "access": "ro",
            "endpoint": None,
            "region": None,
            "anonymous": False,
            "credentials_env_prefix": None,
            "fuse_mode": "gcsfuse",
        },
        {
            "kind": "fuse",
            "scheme": "r2",
            "bucket": "r2-bkt",
            "prefix": "cohort",
            "target": str(r2_target),
            "access": "ro",
            "endpoint": "https://acct.r2.cloudflarestorage.com",
            "region": "auto",
            "anonymous": False,
            "credentials_env_prefix": "R2_",
            "fuse_mode": "auto",
        },
        {
            "kind": "fuse",
            "scheme": "gs",
            "bucket": "pub-gs",
            "prefix": "",
            "target": str(gs_rclone_target),
            "access": "rw",
            "endpoint": None,
            "region": None,
            "anonymous": True,
            "credentials_env_prefix": None,
            "fuse_mode": "rclone",
        },
    ]
    ns = _load_worker_mount_helpers(specs)

    drive_calls: list[tuple] = []
    fake_drive = types.SimpleNamespace(
        mount=lambda mp, force_remount=False: drive_calls.append((mp, force_remount))
    )
    fake_colab_pkg = types.SimpleNamespace(drive=fake_drive)
    fake_google_pkg = types.SimpleNamespace(colab=fake_colab_pkg)

    subproc_calls: list[tuple[list[str], dict | None]] = []

    def fake_subproc(cmd, **kwargs):
        subproc_calls.append((list(cmd), kwargs.get("env")))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    with (
        mock.patch.dict(
            sys.modules,
            {"google": fake_google_pkg, "google.colab": fake_colab_pkg},
        ),
        mock.patch.object(ns["shutil"], "which", return_value="/usr/bin/tool"),
        mock.patch.object(ns["subprocess"], "run", side_effect=fake_subproc),
    ):
        active = ns["_setup_mounts"](
            {
                "R2_ACCESS_KEY_ID": "r2-id-test",
                "R2_SECRET_ACCESS_KEY": "r2-sec-test",
            }
        )
        assert drive_calls == [(str(drive_mp), False)]
        assert drive_link.is_symlink()
        assert Path(drive_link).resolve() == (drive_mp / "MyDrive" / "openvax").resolve()
        assert active == [str(gcs_target), str(r2_target), str(gs_rclone_target)]

        # Verify gcsfuse call
        gcs_cmd, _ = subproc_calls[0]
        assert gcs_cmd == [
            "gcsfuse",
            "--implicit-dirs",
            "--only-dir",
            "hg38",
            "-o",
            "ro",
            "genomics-bkt",
            str(gcs_target),
        ]

        # Verify rclone R2 call with runtime env credentials
        r2_cmd, r2_env = subproc_calls[1]
        assert r2_cmd == [
            "rclone",
            "mount",
            "--daemon",
            "--vfs-cache-mode",
            "writes",
            "--read-only",
            "runplz:r2-bkt/cohort",
            str(r2_target),
        ]
        assert r2_env is not None
        assert r2_env["RCLONE_CONFIG_RUNPLZ_PROVIDER"] == "Cloudflare"
        assert r2_env["RCLONE_CONFIG_RUNPLZ_ACCESS_KEY_ID"] == "r2-id-test"
        assert r2_env["RCLONE_CONFIG_RUNPLZ_SECRET_ACCESS_KEY"] == "r2-sec-test"

        # Verify anonymous GCS via rclone
        gs_cmd, gs_env = subproc_calls[2]
        assert gs_cmd[-2:] == ["runplz:pub-gs", str(gs_rclone_target)]
        assert gs_env is not None and gs_env["RCLONE_CONFIG_RUNPLZ_ANONYMOUS"] == "true"

        # Teardown unmounts in reverse order
        subproc_calls.clear()
        ns["_teardown_mounts"](active)
        assert [c[0] for c in subproc_calls] == [
            ["fusermount", "-uz", str(gs_rclone_target)],
            ["fusermount", "-uz", str(r2_target)],
            ["fusermount", "-uz", str(gcs_target)],
        ]

    # Missing gcsfuse raises a clear actionable error
    ns_missing = _load_worker_mount_helpers([specs[1]])
    with (
        mock.patch.object(ns_missing["shutil"], "which", return_value=None),
        pytest.raises(RuntimeError, match="gcsfuse is not installed"),
    ):
        ns_missing["_setup_mounts"]({})


def test_colab_run_dry_run_embeds_mount_specs_without_secrets(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    app = App("colab-mnt", colab_config=ColabConfig(mount_drive=True, dry_run=True))

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={"/data": storage.volume("s3://bucket/data", access="ro")},
        secrets=("AWS_SECRET_ACCESS_KEY",),
    )
    def run_fn():
        return "ok"

    run_fn.module_file = str(script)
    app.bind("colab", outputs_dir=str(tmp_path / "out"), repo_root=tmp_path)
    with mock.patch.dict("os.environ", {"AWS_SECRET_ACCESS_KEY": "never-embed-me"}, clear=False):
        assert run_fn.remote() is None
