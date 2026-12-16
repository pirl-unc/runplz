"""Tests for structured RPC return values from Function.remote() and Function.map() (#244)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest import mock

from runplz import App, CloudflareConfig, Image, ModalConfig, _bootstrap, storage
from runplz.backends import registry
from runplz.storage.publication import DestinationStatus, PublicationReceipt, PublishedFile
from runplz.storage.runtime import (
    RPC_RESULT_RELPATH,
    clear_rpc_result,
    read_rpc_result,
    write_rpc_result,
)


def test_write_and_read_rpc_result_typed_and_fallback(tmp_path):
    ref = storage.ref("s3://bucket/outputs/sample.bam")
    vol = storage.volume("r2://bucket/data", access="ro", mode="stage")
    dest = storage.output("gs://bucket/results", name="primary")
    receipt = PublicationReceipt(
        run_id="run-42",
        attempt_id="att-1",
        compute_status="succeeded",
        compute_exit_code=0,
        destinations=(
            DestinationStatus(
                name="primary",
                status="published",
                required=True,
                retention="retain",
                target_uri="s3://bucket/results",
                target_profile="my-s3",
                manifest_uri="s3://bucket/results/runs/run-42/attempts/att-1/.runplz-manifest.json",
                files=(
                    PublishedFile(
                        path="summary.json",
                        uri="s3://bucket/results/runs/run-42/attempts/att-1/summary.json",
                        profile="my-s3",
                        size=12,
                        sha256="a" * 64,
                    ),
                ),
            ),
        ),
    )

    payload = {"ref": ref, "vol": vol, "dest": dest, "receipt": receipt, "count": 3}
    written = write_rpc_result(tmp_path, payload)
    assert written == tmp_path / RPC_RESULT_RELPATH

    found, decoded = read_rpc_result(tmp_path)
    assert found is True
    assert decoded["ref"] == ref
    assert decoded["vol"] == vol
    assert decoded["dest"] == dest
    assert decoded["receipt"] == receipt
    assert decoded["count"] == 3

    # Non-serializable objects write a marker without raising, and read returns (False, None).
    class _Opaque:
        pass

    write_rpc_result(tmp_path, _Opaque())
    raw = json.loads((tmp_path / RPC_RESULT_RELPATH).read_text(encoding="utf-8"))
    assert raw["serializable"] is False
    assert raw["type"] == "_Opaque"
    assert read_rpc_result(tmp_path) == (False, None)

    # Corrupt file returns (False, None).
    (tmp_path / RPC_RESULT_RELPATH).write_text("{not-json", encoding="utf-8")
    assert read_rpc_result(tmp_path) == (False, None)

    clear_rpc_result(tmp_path)
    assert not (tmp_path / RPC_RESULT_RELPATH).exists()
    assert read_rpc_result(tmp_path) == (False, None)


def test_bootstrap_writes_rpc_result_and_excludes_from_publication(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text(
        textwrap.dedent(
            """
            import os
            from pathlib import Path
            from runplz import App, Image, storage

            app = App("rpc-ret")
            img = Image.from_registry("ubuntu:22.04")

            @app.function(image=img)
            def produce(sample_id):
                out = Path(os.environ["RUNPLZ_OUT"])
                (out / f"{sample_id}.txt").write_text("ok", encoding="utf-8")
                return {
                    "sample": sample_id,
                    "artifact": storage.ref(f"s3://bucket/{sample_id}.txt"),
                }
            """
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pub_target = tmp_path / "published"
    dest = storage.output(pub_target, name="archive")

    env = {
        "RUNPLZ_SCRIPT": str(script),
        "RUNPLZ_FUNCTION": "produce",
        "RUNPLZ_ARGS": json.dumps(["S1"]),
        "RUNPLZ_KWARGS": json.dumps({}),
        "RUNPLZ_OUT": str(out_dir),
        "RUNPLZ_OUTPUTS": json.dumps([dest.to_dict()]),
        "RUNPLZ_RUN_ID": "run-pub-1",
    }
    with mock.patch.dict("os.environ", env, clear=False):
        _bootstrap.main()

    assert "[runplz] result:" in capsys.readouterr().out
    found, val = read_rpc_result(out_dir)
    assert found is True
    assert val["sample"] == "S1"
    assert isinstance(val["artifact"], storage.StorageRef)
    assert val["artifact"].uri == "s3://bucket/S1.txt"

    # Remote publication must NOT upload .runplz/result.json
    published_files = [p.name for p in pub_target.rglob("*") if p.is_file()]
    assert "S1.txt" in published_files
    assert "result.json" not in published_files


def test_remote_and_map_return_typed_values_and_clear_stale(tmp_path):
    app = App("chain")
    img = Image.from_registry("ubuntu:22.04")

    @app.function(image=img)
    def stage1(name: str):
        return storage.ref(f"r2://bucket/{name}.vcf")

    @app.function(image=img)
    def returns_none():
        return None

    stage1.module_file = str(tmp_path / "pipeline.py")
    returns_none.module_file = str(tmp_path / "pipeline.py")
    (tmp_path / "pipeline.py").write_text("# stub\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    write_rpc_result(out_dir, "stale-value-from-old-run")

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        target_out = Path(call_kwargs["outputs_dir"])
        if fn.name == "stage1":
            write_rpc_result(target_out, fn.local(*args, **kwargs))
        # returns_none intentionally writes nothing to prove stale result.json was cleared
        return None

    fake_backend = mock.Mock()
    fake_backend.run.side_effect = fake_run

    app.bind("local", outputs_dir=str(out_dir), repo_root=tmp_path)
    with mock.patch.object(registry, "load", return_value=fake_backend):
        # Stale result must be cleared when function doesn't write a result.json
        assert returns_none.remote() is None

        # Attached .remote() returns decoded StorageRef directly
        ref = stage1.remote("patient-1")
        assert isinstance(ref, storage.StorageRef)
        assert ref.uri == "r2://bucket/patient-1.vcf"

        # Function.map() populates ShardResult.value with decoded StorageRef per shard
        shards = stage1.map(["p1", "p2", "p3"], max_concurrency=2)
        assert [s.value.uri for s in shards] == [
            "r2://bucket/p1.vcf",
            "r2://bucket/p2.vcf",
            "r2://bucket/p3.vcf",
        ]


def test_detached_dispatch_preserves_receipt_and_does_not_clear_result(tmp_path):
    app = App(
        "detach-app",
        modal_config=ModalConfig(detach=True),
        cloudflare_config=CloudflareConfig(detach=True),
    )
    img = Image.from_registry("ubuntu:22.04")

    @app.function(image=img)
    def job():
        return "ignored"

    job.module_file = str(tmp_path / "job.py")
    (tmp_path / "job.py").write_text("# stub\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    write_rpc_result(out_dir, "keep-me")
    receipt = {"run_id": "modal-123", "status": "submitted"}
    fake_backend = mock.Mock()
    fake_backend.run.return_value = receipt

    app.bind("modal", outputs_dir=str(out_dir), repo_root=tmp_path)
    with mock.patch.object(registry, "load", return_value=fake_backend):
        ret = job.remote()
    assert ret == receipt
    assert (out_dir / RPC_RESULT_RELPATH).is_file()

    # Also verify cloudflare config detach path
    app.bind("cloudflare", outputs_dir=str(out_dir), repo_root=tmp_path)
    with mock.patch.object(registry, "load", return_value=fake_backend):
        ret_cf = job.remote()
    assert ret_cf == receipt
