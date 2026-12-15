"""Tests for direct verified output publication, receipts, and recovery (#215)."""

from __future__ import annotations

import json
import shutil
from typing import Any

import pytest

from runplz import storage
from runplz.storage import (
    MANIFEST_FILENAME,
    FakeStorageProvider,
    OutputDestination,
    PublicationReceipt,
    StorageConfigError,
    StorageConflictError,
    StorageNotFoundError,
    StorageProfile,
    StorageTransientError,
    collect_from_receipt,
    publish_outputs,
    read_publication_receipt,
    resolve_published_artifact,
    resume_publication,
    write_publication_receipt,
)


class _InterruptingFakeProvider(FakeStorageProvider):
    """FakeStorageProvider that can inject mid-upload failures or corruption."""

    def __init__(self, *, name: str, schemes: tuple[str, ...]) -> None:
        super().__init__(name=name, schemes=schemes)
        self.fail_on_substrings: set[str] = set()
        self.corrupt_on_substrings: set[str] = set()
        self.put_calls: list[str] = []

    def put(self, ref, data, **kwargs: Any):
        self.put_calls.append(ref.location)
        for token in self.fail_on_substrings:
            if token in ref.location:
                raise StorageTransientError(f"Simulated mid-upload drop on {ref.location}")
        for token in self.corrupt_on_substrings:
            if token in ref.location:
                # Corrupt stored bytes so verification detects checksum mismatch
                kwargs_no_exp = {k: v for k, v in kwargs.items() if k != "expected_digest"}
                return super().put(ref, b"CORRUPTED_BYTES", **kwargs_no_exp)
        return super().put(ref, data, **kwargs)


def test_two_destinations_interrupt_remove_worker_and_resume_without_duplication(tmp_path):
    """Acceptance #1 + #3: publish full archive + review bundle, interrupt review mid-upload,
    destroy ephemeral worker dir, resume review from archive with zero duplicate transfers
    and zero rerun of user code, then consume by reference in job 2."""
    archive_prov = _InterruptingFakeProvider(name="pub-archive", schemes=("puba",))
    review_prov = _InterruptingFakeProvider(name="pub-review", schemes=("pubr",))
    review_prov.fail_on_substrings.add("summary.json")  # fails on 2nd file in review!
    storage.register_provider(archive_prov, replace=True)
    storage.register_provider(review_prov, replace=True)
    storage.register_profile(
        StorageProfile(name="arch-prof", provider="pub-archive", scheme="puba"), replace=True
    )
    storage.register_profile(
        StorageProfile(name="rev-prof", provider="pub-review", scheme="pubr"), replace=True
    )
    try:
        worker_out = tmp_path / "ephemeral_worker_out"
        worker_out.mkdir()
        (worker_out / "big_weights.bin").write_bytes(b"W" * 50_000)
        (worker_out / "metrics.csv").write_bytes(b"step,loss\n1,0.1\n")
        (worker_out / "summary.json").write_bytes(b'{"auc": 0.99}\n')
        (worker_out / ".runplz").mkdir()
        (worker_out / ".runplz" / "internal.log").write_text("ignored")

        dest_archive = OutputDestination(
            name="archive",
            target=storage.ref("puba://archive-bkt/exp1/", profile="arch-prof", kind="prefix"),
            required=True,
            retention="retain",
        )
        dest_review = OutputDestination(
            name="review",
            target=storage.ref("pubr://review-bkt/exp1/", profile="rev-prof", kind="prefix"),
            include=("*.csv", "*.json"),
            required=True,
            retention="retain",
        )

        # 1. Worker publishes both; archive succeeds, review fails mid-upload after metrics.csv!
        receipt = publish_outputs(
            worker_out,
            [dest_archive, dest_review],
            run_id="run-abc123",
            attempt_id="att-1",
            compute_status="succeeded",
            compute_exit_code=0,
            backend="cloudflare",
            ephemeral_worker=True,
        )
        assert receipt.compute_status == "succeeded"
        assert receipt.delivery_ok is False  # required review destination failed!
        assert receipt.overall_status == "delivery_failed"
        assert receipt.destination("archive").status == "published"
        assert receipt.destination("archive").manifest_uri is not None
        assert receipt.destination("review").status == "partial"
        # Manifest was NOT written for partial review destination!
        assert receipt.destination("review").manifest_uri is None
        # Because retained archive holds all bytes, retry does NOT need original worker!
        assert receipt.destination("review").retry_requires_original_worker is False
        # Overlaps explicitly recorded
        overlap_map = dict(receipt.overlaps)
        assert set(overlap_map["metrics.csv"]) == {"archive", "review"}
        assert "big_weights.bin" not in overlap_map

        # Small receipt crosses back to submitter (much smaller than 50 KB weights!)
        receipt_path = tmp_path / "submitter" / ".runplz" / "publication.json"
        write_publication_receipt(receipt_path, receipt)
        assert receipt_path.stat().st_size < 4096

        # 2. Destroy ephemeral worker completely — user code CANNOT be rerun!
        shutil.rmtree(worker_out)
        assert not worker_out.exists()

        # Clear injected failure and resume from durable archive
        review_prov.fail_on_substrings.clear()
        review_puts_before = list(review_prov.put_calls)
        loaded_receipt = read_publication_receipt(receipt_path)
        resumed = resume_publication(loaded_receipt, [dest_archive, dest_review])
        assert resumed.delivery_ok is True
        assert resumed.overall_status == "succeeded"
        rev_status = resumed.destination("review")
        assert rev_status.status == "published"
        assert rev_status.manifest_uri is not None
        # Already-verified metrics.csv was SKIPPED; only summary.json uploaded!
        assert rev_status.bytes_skipped == len(b"step,loss\n1,0.1\n")
        assert rev_status.bytes_uploaded == len(b'{"auc": 0.99}\n')
        new_puts = review_prov.put_calls[len(review_puts_before) :]
        assert not any("metrics.csv" in p for p in new_puts)
        assert any("summary.json" in p for p in new_puts)
        assert new_puts[-1].endswith(MANIFEST_FILENAME)  # manifest published LAST!

        # 3. Second job consumes published artifact directly by reference (pinned digest!)
        weights_ref = resolve_published_artifact(resumed, "archive", "big_weights.bin")
        assert weights_ref.digest is not None
        with weights_ref.open("rb") as r:
            assert r.read() == b"W" * 50_000
        prefix_ref = resolve_published_artifact(resumed, "review")
        assert prefix_ref.kind == "prefix"

        # 4. Selective local collection from receipt (#177 integration)
        local_review = tmp_path / "laptop_review"
        after_partial = collect_from_receipt(
            resumed, "archive", local_review, include=("*.csv",), max_bytes=1024
        )
        assert after_partial.local_collection_status == "partial"
        assert (local_review / "metrics.csv").exists()
        assert not (local_review / "big_weights.bin").exists()

        # Dry run does not modify local_collection_status
        dry = collect_from_receipt(resumed, "review", tmp_path / "dry", dry_run=True)
        assert dry.local_collection_status == "not_requested"
        assert not (tmp_path / "dry").exists()

        # Full collection marks complete
        after_full = collect_from_receipt(resumed, "review", tmp_path / "laptop_full")
        assert after_full.local_collection_status == "complete"
        assert (tmp_path / "laptop_full" / "summary.json").exists()
    finally:
        storage.unregister_profile("arch-prof")
        storage.unregister_profile("rev-prof")
        storage.unregister_provider("pub-archive")
        storage.unregister_provider("pub-review")


def test_checksum_failure_conflicts_recreated_volume_concurrent_runs_and_salvage(tmp_path):
    """Acceptance #2: checksum mismatch, conflicts, recreated volume, concurrency, and salvage."""
    prov = _InterruptingFakeProvider(name="pub-edge", schemes=("pube",))
    storage.register_provider(prov, replace=True)
    storage.register_profile(
        StorageProfile(name="edge-prof", provider="pub-edge", scheme="pube"), replace=True
    )
    try:
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "checkpoint.bin").write_bytes(b"GOOD_CHECKPOINT")

        # 1. Checksum mismatch fails delivery and never writes manifest
        prov.corrupt_on_substrings.add("checkpoint.bin")
        dest_req = OutputDestination(
            name="main",
            target=storage.ref("pube://bkt/exp/", profile="edge-prof", kind="prefix"),
            required=True,
        )
        r_corrupt = publish_outputs(out_dir, [dest_req], run_id="r1", attempt_id="a1")
        assert r_corrupt.delivery_ok is False
        assert r_corrupt.overall_status == "delivery_failed"
        assert "StorageIntegrityError" in (r_corrupt.destination("main").error or "")
        assert r_corrupt.destination("main").manifest_uri is None
        prov.corrupt_on_substrings.clear()

        # 2. Conflicting existing writes when isolate_runs=False and conflict_policy='fail'
        dest_shared = OutputDestination(
            name="shared",
            target=storage.ref("pube://bkt/fixed/", profile="edge-prof", kind="prefix"),
            isolate_runs=False,
            conflict_policy="fail",
        )
        r_first = publish_outputs(out_dir, [dest_shared], run_id="r2", attempt_id="a1")
        assert r_first.delivery_ok is True
        r_conflict = publish_outputs(out_dir, [dest_shared], run_id="r2", attempt_id="a2")
        assert r_conflict.delivery_ok is False
        assert "StorageConflictError" in (r_conflict.destination("shared").error or "")

        # 3. Retry after lost response with conflict_policy='skip_verified' skips completed bytes
        dest_skip = OutputDestination(
            name="shared",
            target=storage.ref("pube://bkt/fixed/", profile="edge-prof", kind="prefix"),
            isolate_runs=False,
            conflict_policy="skip_verified",
        )
        r_retry = publish_outputs(out_dir, [dest_skip], run_id="r2", attempt_id="a2")
        assert r_retry.delivery_ok is True
        assert r_retry.destination("shared").bytes_skipped == len(b"GOOD_CHECKPOINT")
        assert r_retry.destination("shared").bytes_uploaded == 0

        # 4. Concurrent runs with isolate_runs=True never collide
        r_conc1 = publish_outputs(out_dir, [dest_req], run_id="concurrent-1", attempt_id="a1")
        r_conc2 = publish_outputs(out_dir, [dest_req], run_id="concurrent-2", attempt_id="a1")
        assert r_conc1.delivery_ok and r_conc2.delivery_ok
        assert r_conc1.destination("main").target_uri != r_conc2.destination("main").target_uri

        # 5. Recreated volume detected on publish and on resume!
        dest_vol = OutputDestination(
            name="vol-out",
            target=storage.ref("pube://bkt/vol/", profile="edge-prof", kind="prefix"),
            volume_id="vo-original",
        )
        r_vol_bad = publish_outputs(
            out_dir, [dest_vol], volume_id_resolver=lambda _ref: "vo-recreated"
        )
        assert not r_vol_bad.delivery_ok
        assert "recreated volume" in (r_vol_bad.destination("vol-out").error or "")

        r_vol_good = publish_outputs(
            out_dir, [dest_vol], volume_id_resolver=lambda _ref: "vo-original"
        )
        assert r_vol_good.delivery_ok
        with pytest.raises(StorageConflictError, match="Volume identity changed"):
            resume_publication(
                r_vol_good, [dest_vol], volume_id_resolver=lambda _ref: "vo-recreated"
            )

        # 6. Failed job with salvageable files + optional destination failure
        prov.fail_on_substrings.add("opt-bkt")
        dest_opt = OutputDestination(
            name="optional_mirror",
            target=storage.ref("pube://opt-bkt/exp/", profile="edge-prof", kind="prefix"),
            required=False,
        )
        r_salvage = publish_outputs(
            out_dir,
            [dest_req, dest_opt],
            run_id="r-failed",
            attempt_id="a1",
            compute_status="failed",
            compute_exit_code=137,
        )
        assert r_salvage.compute_status == "failed"
        assert r_salvage.compute_exit_code == 137
        assert r_salvage.delivery_ok is True  # required dest succeeded; optional failed!
        assert r_salvage.overall_status == "failed"
        assert r_salvage.destination("main").status == "published"
        assert r_salvage.destination("optional_mirror").status == "failed"
        prov.fail_on_substrings.clear()

        # 7. Ephemeral worker loss with NO durable source reports retry_requires_original_worker
        prov.fail_on_substrings.add("bkt")
        r_ephemeral = publish_outputs(
            out_dir, [dest_req], run_id="r-eph", attempt_id="a1", ephemeral_worker=True
        )
        assert r_ephemeral.destination("main").retry_requires_original_worker is True
        prov.fail_on_substrings.clear()
        with pytest.raises(StorageNotFoundError, match="original worker"):
            resume_publication(r_ephemeral, [dest_req], out_dir=None)
        # Resuming while worker out_dir is still present succeeds!
        r_local_res = resume_publication(r_ephemeral, [dest_req], out_dir=out_dir)
        assert r_local_res.delivery_ok is True

        # 8. Legacy v1 Modal / Cloudflare receipts remain readable!
        legacy_path = tmp_path / "legacy_run.json"
        legacy_path.write_text(
            json.dumps(
                {
                    "backend": "modal",
                    "mode": "detached",
                    "schema_version": 1,
                    "run_id": "a" * 32,
                    "volume_name": "old-vol",
                    "launch_state": "submitted",
                }
            ),
            encoding="utf-8",
        )
        legacy = read_publication_receipt(legacy_path)
        assert legacy.schema_version == 1
        assert legacy.backend == "modal"
        assert legacy.run_id == "a" * 32
        assert legacy.legacy_receipt is not None

        # Validation errors
        with pytest.raises(StorageConfigError, match="non-empty"):
            OutputDestination(name="", target=dest_req.target)
        with pytest.raises(StorageConfigError, match="retention"):
            OutputDestination(name="x", target=dest_req.target, retention="invalid")
        with pytest.raises(StorageConfigError, match="conflict_policy"):
            OutputDestination(name="x", target=dest_req.target, conflict_policy="invalid")
        with pytest.raises(StorageConfigError, match="unique"):
            publish_outputs(out_dir, [dest_req, dest_req])
        with pytest.raises(StorageConfigError, match="schema_version"):
            PublicationReceipt.from_dict({"schema_version": 99})
        with pytest.raises(StorageNotFoundError, match="not found"):
            resolve_published_artifact(r_conc1, "main", "missing.bin")
        with pytest.raises(StorageNotFoundError, match="not 'published'"):
            resolve_published_artifact(r_ephemeral, "main")
        with pytest.raises(StorageNotFoundError, match="not found in receipt"):
            r_conc1.destination("ghost")
        with pytest.raises(StorageNotFoundError, match="cannot collect"):
            collect_from_receipt(r_ephemeral, "main", tmp_path / "nope")
        with pytest.raises(ValueError, match="exceeding max transfer cap"):
            collect_from_receipt(r_conc1, "main", tmp_path / "cap", max_bytes=1)
        with pytest.raises(StorageConfigError, match="expects a dict"):
            PublicationReceipt.from_dict("not-a-dict")  # type: ignore[arg-type]

        # Same-provider remote_copy rebuild + explicit durable_source_destination
        dest_arch2 = OutputDestination(
            name="arch2",
            target=storage.ref("pube://bkt-a/exp/", profile="edge-prof", kind="prefix"),
        )
        dest_copy2 = OutputDestination(
            name="copy2",
            target=storage.ref("pube://bkt-b/exp/", profile="edge-prof", kind="prefix"),
        )
        assert dest_arch2.to_dict()["name"] == "arch2"
        prov.fail_on_substrings.add("bkt-b")
        r_same = publish_outputs(out_dir, [dest_arch2, dest_copy2], run_id="r-cp", attempt_id="a1")
        assert not r_same.delivery_ok
        prov.fail_on_substrings.clear()
        resumed_cp = resume_publication(
            r_same, [dest_arch2, dest_copy2], durable_source_destination="arch2"
        )
        assert resumed_cp.delivery_ok is True
        with pytest.raises(StorageNotFoundError, match="not published"):
            resume_publication(r_same, [dest_arch2, dest_copy2], durable_source_destination="copy2")

        # Empty/missing out_dir publishes empty manifest cleanly
        r_empty = publish_outputs(tmp_path / "does_not_exist", [dest_req], run_id="r-empty")
        assert r_empty.delivery_ok is True and r_empty.destination("main").files == ()
    finally:
        storage.unregister_profile("edge-prof")
        storage.unregister_provider("pub-edge")
