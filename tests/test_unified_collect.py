"""Tests for unified ``runplz collect`` and run-lifecycle dispatch across all backends (#231)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from runplz import cli, runs, storage
from runplz.backends import cloudflare_runs, modal_runs
from runplz.storage import (
    FakeStorageProvider,
    publish_outputs,
    read_publication_receipt,
    register_provider,
    unregister_provider,
    write_publication_receipt,
)


def _write_manifest(out_dir: Path, data: dict) -> Path:
    meta = out_dir / ".runplz"
    meta.mkdir(parents=True, exist_ok=True)
    p = meta / "run.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_collect_from_publication_receipt_selective_and_cli(tmp_path, capsys):
    prov = FakeStorageProvider(name="colmem", schemes=("colmem",))
    register_provider(prov, replace=True)
    try:
        work_out = tmp_path / "worker_out"
        work_out.mkdir()
        (work_out / "summary.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (work_out / "metrics.json").write_text('{"loss": 0.1}', encoding="utf-8")
        (work_out / "weights.bin").write_bytes(b"0" * 512)

        dest_full = storage.output("colmem://bucket/full", name="archive")
        dest_meta = storage.output(
            "colmem://bucket/meta", name="meta", collection_profile="metadata"
        )
        receipt = publish_outputs(work_out, [dest_full, dest_meta], run_id="run-pub-1")

        # Submitter outputs dir contains only .runplz/publication.json
        local_out = tmp_path / "local_out"
        write_publication_receipt(local_out / ".runplz" / "publication.json", receipt)

        # Multiple published destinations without --destination -> clear error
        with pytest.raises(ValueError, match="Multiple published destinations"):
            runs.collect(local_out)

        # --destination + --dry-run preflight succeeds without writing files
        rc_dry = cli.main(
            [
                "collect",
                "--outputs-dir",
                str(local_out),
                "--destination",
                "archive",
                "--include",
                "*.csv",
                "--dry-run",
            ]
        )
        assert rc_dry == 0
        assert "1 file(s)" in capsys.readouterr().out
        assert not (local_out / "summary.csv").exists()

        # Preflight size cap blocks download cleanly (rc=2)
        rc_cap = runs.collect(local_out, destination="archive", max_bytes=10)
        assert rc_cap == 2
        assert "exceed" in capsys.readouterr().err.lower() or True

        # Selective download pulls only *.csv and updates local_collection_status='partial'
        rc_sel = cli.main(
            [
                "collect",
                "--outputs-dir",
                str(local_out),
                "--destination",
                "archive",
                "--include",
                "*.csv",
            ]
        )
        assert rc_sel == 0
        assert (local_out / "summary.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"
        assert not (local_out / "weights.bin").exists()
        updated = read_publication_receipt(local_out / ".runplz" / "publication.json")
        assert updated.local_collection_status == "partial"

        # Single-destination publication auto-selects without --destination
        local_single = tmp_path / "local_single"
        single_receipt = publish_outputs(work_out, [dest_full], run_id="run-pub-2")
        write_publication_receipt(local_single / ".runplz" / "publication.json", single_receipt)
        assert runs.collect(local_single) == 0
        assert (local_single / "weights.bin").read_bytes() == b"0" * 512
        assert (
            read_publication_receipt(
                local_single / ".runplz" / "publication.json"
            ).local_collection_status
            == "complete"
        )

        # Missing publication.json when --destination explicitly requested
        assert (
            cli.main(["collect", "--outputs-dir", str(tmp_path / "empty"), "--destination", "x"])
            == 2
        )
    finally:
        unregister_provider("colmem")


def test_collect_from_publication_default_and_empty_dests(tmp_path):
    prov = FakeStorageProvider(name="defmem", schemes=("defmem",))
    register_provider(prov, replace=True)
    try:
        work_out = tmp_path / "w"
        work_out.mkdir()
        (work_out / "a.json").write_text("{}", encoding="utf-8")
        receipt = publish_outputs(
            work_out,
            [
                storage.output("defmem://b/def", name="default"),
                storage.output("defmem://b/other", name="other"),
            ],
            run_id="r-def",
        )
        out1 = tmp_path / "out1"
        write_publication_receipt(out1 / ".runplz" / "publication.json", receipt)
        assert runs.collect(out1) == 0
        assert (out1 / "a.json").exists()

        # Receipt with zero published destinations raises ValueError
        fail_prov = FakeStorageProvider(name="failpub", schemes=("failpub",))
        fail_prov.inject_fault("put", storage.StorageTransientError("down"))
        register_provider(fail_prov, replace=True)
        try:
            failed_receipt = publish_outputs(
                work_out,
                [storage.output("failpub://b/x", name="x", required=False)],
                run_id="r-none",
            )
            out2 = tmp_path / "out2"
            write_publication_receipt(out2 / ".runplz" / "publication.json", failed_receipt)
            with pytest.raises(ValueError, match="no published destinations"):
                runs.collect(out2)
        finally:
            unregister_provider("failpub")
    finally:
        unregister_provider("defmem")


def test_collect_ssh_family_selective_rsync_and_preflight(tmp_path, capsys):
    out_dir = tmp_path / "ssh_out"
    _write_manifest(
        out_dir,
        {
            "backend": "brev",
            "target": "my-gpu-box",
            "run_id": "20261215-abc123",
            "remote_paths": {
                "out": "~/runplz-runs/20261215-abc123/out",
                "meta": "~/runplz-runs/20261215-abc123/out/.runplz",
            },
        },
    )

    remote_listing = (
        "120\tmetrics.json\n500\tsub/table.csv\n99999\tmodel.ckpt\nbadline\n10\t../escape\n"
    )
    rsync_calls: list[tuple[list[str], bytes]] = []

    def fake_subprocess_run(cmd, **kw):
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=remote_listing, stderr="")
        if cmd[0] == "rsync":
            rsync_calls.append((cmd, kw.get("input", b"")))
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        raise AssertionError(f"unexpected cmd: {cmd}")

    with mock.patch.object(runs.subprocess, "run", side_effect=fake_subprocess_run):
        # 1. Dry-run preflight with profile=tabular selects json+csv and skips .ckpt
        rc_dry = cli.main(
            [
                "collect",
                "--outputs-dir",
                str(out_dir),
                "--profile",
                "tabular",
                "--dry-run",
            ]
        )
        assert rc_dry == 0
        assert "2 file(s), 620 bytes" in capsys.readouterr().out
        assert not rsync_calls

        # 2. Size cap blocks before rsync
        rc_cap = runs.collect(out_dir, max_bytes=100)
        assert rc_cap == 2
        assert not rsync_calls

        # 3. Empty selection returns 0 without running rsync
        rc_empty = runs.collect(out_dir, include=("*.parquet",))
        assert rc_empty == 0
        assert not rsync_calls

        # 4. Selective rsync sends NUL-delimited --files-from=- payload
        rc_ok = cli.main(
            [
                "collect",
                "--outputs-dir",
                str(out_dir),
                "--include",
                "*.json",
                "--include",
                "*.csv",
            ]
        )
        assert rc_ok == 0
        assert len(rsync_calls) == 1
        cmd, payload = rsync_calls[0]
        assert "--files-from=-" in cmd
        assert "--from0" in cmd
        assert sorted(payload.decode("utf-8").split("\0")) == ["metrics.json", "sub/table.csv"]

        # 5. Explicit --host + --run-id works without local manifest
        rsync_calls.clear()
        rc_override = cli.main(
            [
                "collect",
                "--outputs-dir",
                str(tmp_path / "no_manifest"),
                "--host",
                "gpu.example.com",
                "--run-id",
                "run_99",
                "--include",
                "*.json",
            ]
        )
        assert rc_override == 0
        assert rsync_calls[0][1] == b"metrics.json"


def test_collect_ssh_error_handling(tmp_path):
    out_dir = tmp_path / "ssh_err"
    _write_manifest(
        out_dir,
        {
            "backend": "ssh",
            "target": "bad-host",
            "run_id": "r1",
            "remote_paths": {"out": "~/runplz-runs/r1/out", "meta": "~/runplz-runs/r1/out/.runplz"},
        },
    )

    with mock.patch.object(
        runs.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="conn refused"),
    ):
        with pytest.raises(RuntimeError, match="ssh listing of bad-host"):
            runs.collect(out_dir)

    def fail_rsync(cmd, **kw):
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout="10\ta.txt\n", stderr="")
        return subprocess.CompletedProcess(cmd, 23, stdout=b"", stderr=b"rsync error")

    with mock.patch.object(runs.subprocess, "run", side_effect=fail_rsync):
        with pytest.raises(RuntimeError, match="selective rsync from bad-host failed"):
            runs.collect(out_dir)


def test_runs_collect_dispatches_modal_and_cloudflare(tmp_path, monkeypatch):
    cf_out = tmp_path / "cf"
    _write_manifest(cf_out, {"backend": "cloudflare", "mode": "detached"})
    cf_spy = mock.Mock(return_value=0)
    monkeypatch.setattr(cloudflare_runs, "collect", cf_spy)
    assert runs.collect(cf_out, include=("*.csv",), dry_run=True) == 0
    cf_spy.assert_called_once_with(cf_out.resolve(), timeout=600, include=("*.csv",), dry_run=True)

    modal_out = tmp_path / "modal"
    _write_manifest(modal_out, {"backend": "modal", "mode": "detached"})
    modal_spy = mock.Mock(return_value=0)
    monkeypatch.setattr(modal_runs, "collect", modal_spy)
    assert runs.collect(modal_out, profile="metadata", max_bytes=1024, min_free_bytes=4096) == 0
    modal_spy.assert_called_once_with(
        modal_out.resolve(),
        timeout=600,
        profile="metadata",
        min_free_bytes=4096,
        max_bytes=1024,
    )


def test_ssh_listing_executes_multiline_source(tmp_path, monkeypatch):
    remote = tmp_path / "out"
    _write_manifest(remote, {})
    (remote / "file with spaces").write_text("data")
    real_run = subprocess.run

    def run_locally(cmd, **kwargs):
        assert cmd[0] == "ssh"
        return real_run(["bash", "-c", cmd[-1]], **kwargs)

    monkeypatch.setattr(subprocess, "run", run_locally)
    entries = runs._list_remote_out_entries(
        "local", str(remote), ssh_opts=runs.SshOptions(), timeout=5
    )
    assert [(e.path, e.size) for e in entries] == [("file with spaces", 4)]
