"""Tests for offline transfer planning, preflight checks, and policy enforcement (#214)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from runplz import cli, storage
from runplz.storage import (
    FakeStorageProvider,
    StorageConfigError,
    StoragePermissionError,
    TransferPolicy,
    plan_transfers,
    preflight_plan,
    r2_profile,
    s3_profile,
    shared_filesystem_profile,
    ssh_storage_profile,
)


def test_offline_plan_mixed_providers_cluster_mount_bounded_https_and_copy_pair(tmp_path):
    """Acceptance: plan a mixed-provider job (#211 + #212 + #213) offline with zero credentials
    or network calls, including ephemeral worker, unsupported native mount, and non-copy pair."""
    s3_prof = s3_profile("aws-west", region="us-west-2")
    r2_prof = r2_profile("cf-r2", account_id="acct1")
    gpfs_prof = shared_filesystem_profile("gpfs", roots={"node-1": "/mnt/gpfs"})
    for p in (s3_prof, r2_prof, gpfs_prof):
        storage.register_profile(p, replace=True)
    try:
        # 1. Mixed job on ephemeral Modal worker: S3 input, HTTPS bounded read,
        # unsupported native mount on brev, and cross-provider S3->R2 copy pair (no remote_copy!)
        plan = plan_transfers(
            "modal",
            {
                "/s3_in": storage.volume("s3://bucket/data.tar", profile="aws-west", mode="stage"),
                "/https_in": storage.volume("https://cdn.example.com/ref.bin", mode="stage"),
                "/out": storage.volume(
                    "r2://out-bucket/run1", profile="cf-r2", access="rw", mode="publish"
                ),
            },
            fn_name="mixed_job",
            size_estimates={"/s3_in": 10_000, "/https_in": 4_096, "/out": 20_000},
            bounded_read_targets={"/https_in"},
            copy_pairs=[
                (
                    storage.ref("s3://bucket/data.tar", profile="aws-west"),
                    storage.ref("r2://out-bucket/backup.tar", profile="cf-r2"),
                )
            ],
        )
        assert plan.ok is True
        assert plan.ephemeral_worker is True
        by_target = {t.target_path: t for t in plan.transfers}
        assert by_target["/s3_in"].strategy == "stage"
        assert by_target["/s3_in"].persistence_boundary == "ephemeral_worker"
        assert by_target["/https_in"].strategy == "range_read"
        assert by_target["/https_in"].bytes_mover == "worker"
        assert by_target["/out"].strategy == "publish"
        # Cross-provider S3 -> R2 pair has no direct remote_copy capability
        copy_entry = next(t for t in plan.transfers if t.target_path.startswith("copy:"))
        assert copy_entry.strategy != "remote_copy"
        assert copy_entry.fallback_requires_consent is True

        # Machine-readable versioned JSON & human-readable summary have zero credentials
        parsed = json.loads(plan.to_json())
        assert parsed["schema_version"] == 1
        assert parsed["ok"] is True
        summary = plan.format_summary()
        assert "Transfer Plan (v1)" in summary
        assert "ephemeral worker" in summary

        # 2. Shared cluster mount on SSH worker -> zero upload mount!
        cluster_plan = plan_transfers(
            "ssh",
            {"/data": storage.volume("shared://gpfs/ds", profile="gpfs", mode="mount")},
            fn_name="cluster_job",
            compute_host="node-1",
        )
        assert cluster_plan.ok is True
        assert cluster_plan.ephemeral_worker is False
        assert cluster_plan.transfers[0].strategy == "mount"
        assert cluster_plan.transfers[0].bytes_mover == "none"
        assert cluster_plan.transfers[0].estimated_bytes == 0

        # 3. Unsupported native mount on brev without allow_fallback -> blocked with consent notice!
        bad_mount = plan_transfers(
            "brev",
            {"/data": storage.volume("s3://bucket/ds", profile="aws-west", mode="mount")},
            fn_name="brev_job",
        )
        assert bad_mount.ok is False
        assert bad_mount.transfers[0].fallback_requires_consent is True
        assert bad_mount.transfers[0].remedy is not None
        with pytest.raises(StoragePermissionError, match="Transfer plan blocked"):
            bad_mount.enforce()
    finally:
        for name in ("aws-west", "cf-r2", "gpfs"):
            storage.unregister_profile(name)


def test_policy_blocks_duplicates_missing_identity_unknowns_regions_and_relay():
    s3_eu = s3_profile("eu-store", region="eu-central-1")
    s3_unknown = storage.StorageProfile(name="no-region-store", provider="s3", scheme="s3")
    ssh_box = ssh_storage_profile("nas", host="nas.internal")
    for p in (s3_eu, s3_unknown, ssh_box):
        storage.register_profile(p, replace=True)
    try:
        # Duplicate staged basenames blocked
        dup = plan_transfers(
            "modal",
            {
                "/a": storage.volume("s3://b1/dir1/data.csv", profile="eu-store", mode="stage"),
                "/b": storage.volume("s3://b2/dir2/data.csv", profile="eu-store", mode="stage"),
            },
            size_estimates={"/a": 100, "/b": 100},
        )
        assert not dup.ok
        assert any("Duplicate staged basename" in r for r in dup.blocked_reasons)

        # Missing profile identity blocked cleanly without crashing
        missing_ref = storage.StorageRef(
            scheme="s3", location="b/k", provider="s3", profile="ghost-profile"
        )
        miss = plan_transfers("modal", {"/a": storage.VolumeSpec(source=missing_ref, mode="stage")})
        assert not miss.ok
        assert any("Missing storage profile identity" in r for r in miss.blocked_reasons)

        # Unknown byte estimates fail closed when hard transfer/scratch budget requires proof!
        unk = plan_transfers(
            "modal",
            {"/a": storage.volume("s3://b/k", profile="eu-store", mode="stage")},
            policy=TransferPolicy(max_transfer_bytes=10_000, max_scratch_bytes=10_000),
        )
        assert not unk.ok
        assert any("requires known sizes" in r for r in unk.blocked_reasons)
        assert any("byte size unknown" in u for u in unk.unknowns)

        # Disallowed region & unknown region when allowed_regions is set
        bad_reg = plan_transfers(
            "modal",
            {"/a": storage.volume("s3://b/k", profile="eu-store", mode="stage")},
            policy=TransferPolicy(allowed_regions=("us-east-1",)),
        )
        assert not bad_reg.ok
        assert any("disallowed by policy" in r for r in bad_reg.blocked_reasons)

        unk_reg = plan_transfers(
            "modal",
            {"/a": storage.volume("s3://b/k", profile="no-region-store", mode="stage")},
            policy=TransferPolicy(allowed_regions=("us-east-1",)),
        )
        assert not unk_reg.ok
        assert any("unknown while allowed_regions" in r for r in unk_reg.blocked_reasons)

        # Forbidden submitter relay for SSH from Modal, and local cross-provider copy
        no_relay = plan_transfers(
            "modal",
            {"/a": storage.volume("ssh://nas.internal/data/in.bin", profile="nas", mode="stage")},
            policy=TransferPolicy(allow_submitter_relay=False),
        )
        assert not no_relay.ok
        assert any("allow_submitter_relay=True" in r for r in no_relay.blocked_reasons)

        yes_relay = plan_transfers(
            "modal",
            {"/a": storage.volume("ssh://nas.internal/data/in.bin", profile="nas", mode="stage")},
            policy=TransferPolicy(allow_submitter_relay=True),
            size_estimates={"/a": 50},
        )
        assert yes_relay.ok
        assert yes_relay.transfers[0].strategy == "relay"
        assert yes_relay.transfers[0].bytes_mover == "submitter"

        # Same-provider copy uses remote_copy; cross-provider on local blocks without relay
        s3_ref1 = storage.ref("s3://b1/a", profile="eu-store")
        s3_ref2 = storage.ref("s3://b2/b", profile="eu-store")
        mem_ref = storage.ref("memory://b/c")
        cp_same = plan_transfers("local", {}, copy_pairs=[(s3_ref1, s3_ref2)])
        assert cp_same.transfers[0].strategy == "remote_copy"
        assert cp_same.transfers[0].bytes_mover == "provider"

        cp_cross = plan_transfers(
            "local",
            {},
            copy_pairs=[(s3_ref1, mem_ref)],
            policy=TransferPolicy(allow_submitter_relay=False),
        )
        assert not cp_cross.ok
        assert any("no direct remote_copy" in r for r in cp_cross.blocked_reasons)

        # Policy validation & roundtrip
        pol = TransferPolicy(
            max_transfer_bytes=100,
            allowed_schemes=("s3",),
            allowed_regions=("US-EAST-1",),
            allowed_profiles=("eu-store",),
        )
        assert TransferPolicy.from_dict(pol.to_dict()) == pol
        assert TransferPolicy.from_dict(None) == TransferPolicy()
        with pytest.raises(StorageConfigError, match="non-negative int"):
            TransferPolicy(max_transfer_bytes=-1)
        with pytest.raises(StorageConfigError, match="Unknown backend"):
            plan_transfers("mars", {})
    finally:
        for name in ("eu-store", "no-region-store", "nas"):
            storage.unregister_profile(name)


def test_preflight_plan_worker_pending_changed_version_low_disk_and_write_probe(
    tmp_path, monkeypatch
):
    fake_mem = FakeStorageProvider(name="memory", schemes=("memory",))
    orig_mem, _ = storage.resolve_provider(storage.ref("memory://b/k"))
    gpfs_root = tmp_path / "gpfs"
    gpfs_root.mkdir()
    gpfs_prof = shared_filesystem_profile("pf-gpfs", roots={"node-1": str(gpfs_root)})
    storage.register_profile(gpfs_prof, replace=True)
    try:
        storage.register_provider(fake_mem, replace=True)
        src_ref = storage.ref("memory://bucket/input.bin")
        src_info = fake_mem.put(src_ref, b"A" * 500)
        dst_prefix = storage.ref("memory://bucket/out/", kind="prefix")

        plan = plan_transfers(
            "modal",
            {
                "/in": storage.volume(src_ref, mode="stage"),
                "/shared": storage.volume(
                    "shared://gpfs/ds", profile="pf-gpfs", mode="mount", allow_fallback=True
                ),
                "/out": storage.volume(dst_prefix, access="rw", mode="publish"),
            },
            compute_host="node-1",
            policy=TransferPolicy(
                max_transfer_bytes=10_000,
                min_free_bytes=1_000,
                require_known_sizes_for_budget=False,
            ),
        )
        # Planning itself wrote ZERO objects into dst_prefix!
        assert fake_mem.list(dst_prefix).entries == ()

        # 1. Submitter preflight: worker-only shared mount stays pending_worker;
        # no write probe by default; changed version detected!
        pf_bad_ver = preflight_plan(
            plan,
            context="submitter",
            local_dir=tmp_path,
            check_tools=False,
            expected_versions={"/in": "stale-version-xyz"},
        )
        assert not pf_bad_ver.ok
        statuses = {c.name: c.status for c in pf_bad_ver.checks}
        assert statuses["access:/shared"] == "pending_worker"
        assert statuses["version:/in"] == "failed"
        assert fake_mem.list(dst_prefix).entries == ()  # still zero side effects!

        # 2. Matching version + opt-in write_probe=True writes unique disposable probe
        pf_ok = preflight_plan(
            plan,
            context="submitter",
            local_dir=tmp_path,
            check_tools=False,
            write_probe=True,
            expected_versions={"/in": src_info.version or src_info.etag or src_info.digest or ""},
        )
        assert pf_ok.ok is True
        assert any(c.name == "write_probe:/out" and c.status == "passed" for c in pf_ok.checks)
        assert any(
            ".runplz-preflight-probe-" in e.ref.location for e in fake_mem.list(dst_prefix).entries
        )
        assert "preflight checks:" in pf_ok.format_summary()

        # 3. Low disk headroom blocks preflight (reusing #177 disk reserve rules)
        monkeypatch.setattr(
            "runplz.storage.collection.shutil.disk_usage",
            lambda _p: SimpleNamespace(total=1000, used=900, free=100),
        )
        pf_low_disk = preflight_plan(
            plan, context="submitter", local_dir=tmp_path, check_tools=False
        )
        assert not pf_low_disk.ok
        assert any(c.name == "disk_headroom" and c.status == "failed" for c in pf_low_disk.checks)

        # 4. Tool check failure when CLI missing
        monkeypatch.setattr("runplz.storage.planning.shutil.which", lambda _name: None)
        ssh_plan = plan_transfers("ssh", {})
        pf_tools = preflight_plan(ssh_plan, check_tools=True, check_metadata=False)
        assert not pf_tools.ok
        assert any(c.name == "tool:ssh" and c.status == "failed" for c in pf_tools.checks)
    finally:
        storage.register_provider(orig_mem, replace=True)
        storage.unregister_profile("pf-gpfs")


def test_cli_plan_emits_same_machine_readable_json_and_summary(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text(
        "from runplz import App, Image, storage\n"
        "app = App('plan-demo')\n"
        "@app.function(\n"
        "    image=Image.from_registry('python:3.12-slim'),\n"
        "    volumes={'/in': storage.volume('memory://b/in.bin', mode='stage')},\n"
        ")\n"
        "def train():\n"
        "    pass\n",
        encoding="utf-8",
    )

    rc = cli.main(["plan", "modal", str(script), "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema_version"] == 1
    assert doc["backend"] == "modal"
    assert doc["function_name"] == "train"
    assert doc["ok"] is True

    # Hard transfer budget with unknown size blocks with exit code 2
    rc_blocked = cli.main(["plan", "modal", str(script), "--max-transfer-mb", "1"])
    assert rc_blocked == 2
    out = capsys.readouterr().out
    assert "BLOCKED" in out

    assert cli.main(["plan", "modal", str(tmp_path / "missing.py")]) == 2
    assert cli.main(["plan", "modal", str(script), "--function", "nope"]) == 2

    # CLI with --preflight & explicit --function
    rc_pf = cli.main(["plan", "modal", str(script), "--function", "train", "--preflight"])
    assert rc_pf in (0, 2)


def test_planning_additional_branches_shorthand_budgets_and_worker_preflight(tmp_path, monkeypatch):
    # 1. Bare-string Modal volume (allowed) vs Brev (blocked)
    p_modal = plan_transfers("modal", {"/out": "my-modal-vol"})
    assert p_modal.ok and p_modal.transfers[0].strategy == "mount"
    p_brev = plan_transfers("brev", {"/out": "my-modal-vol"})
    assert not p_brev.ok and "bare-string native volumes" in p_brev.blocked_reasons[0]

    # 2. Disallowed scheme, disallowed profile, worker_local & file persistence boundaries,
    #    known transfer & scratch budgets exceeded, missing profile in copy_pairs
    s3_prof = s3_profile("p-allowed", region="us-east-1")
    storage.register_profile(s3_prof, replace=True)
    try:
        p_scheme = plan_transfers(
            "modal",
            {"/in": storage.volume("memory://b/a", mode="stage")},
            policy=TransferPolicy(allowed_schemes=("s3",)),
        )
        assert not p_scheme.ok and "Scheme 'memory' is disallowed" in p_scheme.blocked_reasons[0]

        p_prof = plan_transfers(
            "modal",
            {"/in": storage.volume("s3://b/a", profile="p-allowed", mode="stage")},
            policy=TransferPolicy(allowed_profiles=("other-prof",)),
        )
        assert not p_prof.ok and "Profile 'p-allowed' is disallowed" in p_prof.blocked_reasons[0]

        # Local file mount + worker_local + remote submitter-local upload
        p_local = plan_transfers(
            "local",
            {
                "/in": storage.volume(tmp_path / "a.txt", mode="auto"),
                "/w": storage.volume("worker:///tmp/w", mode="auto"),
            },
        )
        assert p_local.ok and all(t.strategy == "mount" for t in p_local.transfers)

        p_remote_local = plan_transfers(
            "modal",
            {"/in": storage.volume(tmp_path / "a.txt", mode="stage")},
            size_estimates={"/in": 5_000},
            policy=TransferPolicy(max_transfer_bytes=1_000, max_scratch_bytes=1_000),
        )
        assert not p_remote_local.ok
        assert any("Estimated transfer bytes" in r for r in p_remote_local.blocked_reasons)
        assert any("Estimated scratch bytes" in r for r in p_remote_local.blocked_reasons)

        # Unmapped shared filesystem in plan
        p_unmapped = plan_transfers(
            "ssh",
            {"/s": storage.volume("shared://ghost/a", mode="mount")},
        )
        assert not p_unmapped.ok

        # Missing profile on copy_pairs
        ghost = storage.StorageRef(scheme="s3", location="b/k", provider="s3", profile="no-such")
        p_cp = plan_transfers("modal", {}, copy_pairs=[(ghost, storage.ref("memory://b/out"))])
        assert not p_cp.ok

        # Preflight worker context + tool passed + missing input stat error
        monkeypatch.setattr("runplz.storage.planning.shutil.which", lambda _n: "/usr/bin/fake")
        pf_local = preflight_plan(
            plan_transfers(
                "local",
                {"/missing": storage.volume("memory://b/does-not-exist", mode="stage")},
            ),
            context="worker",
            check_tools=True,
        )
        assert not pf_local.ok
        assert any(c.name == "tool:docker" and c.status == "passed" for c in pf_local.checks)
        assert any(c.name == "stat:/missing" and c.status == "failed" for c in pf_local.checks)
        assert "blocked summary:" in pf_local.format_summary()

        with pytest.raises(StorageConfigError, match="preflight context"):
            preflight_plan(p_modal, context="invalid")
    finally:
        storage.unregister_profile("p-allowed")


def test_copy_policy_and_locality():
    gib = 2**30
    storage.profile("west", "s3", region="us-west-2", zone="a", register=True)
    storage.profile("east", "s3", region="us-east-1", register=True)
    storage.profile("bucket", "gs", region="us-central1", register=True)
    storage.profile("unspecified", "s3", register=True)
    try:
        src = storage.ref("s3://example-west/a", profile="west")
        dst = storage.ref("s3://example-east/b", profile="east")

        def copy(target=dst, size=gib, **kwargs):
            return plan_transfers(
                "local",
                {},
                copy_pairs=[(src, target)],
                size_estimates={src.uri: size},
                policy=TransferPolicy(**kwargs),
            )

        assert not copy(allowed_regions=("us-west-2",)).ok
        assert not copy(allowed_profiles=("west",)).ok
        assert not copy(allowed_profiles=("east",)).ok
        assert not copy(storage.ref("gs://other/b", profile="bucket"), allowed_schemes=("s3",)).ok
        assert not copy(storage.ref("s3://other/c"), allowed_regions=("us-west-2",)).ok
        unlocated = storage.ref("s3://other/c", profile="unspecified")
        assert not copy(unlocated, allowed_regions=("us-west-2", "us-east-1")).ok
        assert copy(unlocated).transfers[0].cost_class == "unknown"
        assert not copy(max_transfer_bytes=gib - 1).ok
        assert not copy(size=None, max_transfer_bytes=gib).ok
        plan = copy(allowed_regions=("us-west-2", "us-east-1"))
        assert plan.ok and plan.total_known_transfer_bytes == gib
        assert plan.bytes_by_mover == dict(provider=gib, worker=0, submitter=0)
        assert plan.transfers[0].cost_class == "cross_region"
        assert plan.transfers[0].strategy == "remote_copy"
        assert copy(storage.ref("s3://other/b", profile="east")).transfers[0].region == "us-east-1"
        same = plan_transfers("aws", {}, copy_pairs=[(dst, dst.join("b"))])
        assert same.transfers[0].cost_class == "same_region"

        def stage(backend, region=None, zone=None):
            return (
                plan_transfers(
                    backend,
                    {"/x": storage.volume(src, mode="stage")},
                    worker_region=region,
                    worker_zone=zone,
                )
                .transfers[0]
                .cost_class
            )

        assert stage("gcp") == "unknown"
        assert stage("slurm", "us-west-2") == "unknown"
        assert stage("gcp", "us-central1") == "cross_provider_egress"
        assert stage("aws", "us-west-2", "a") == "same_zone"
        assert stage("aws", "us-west-2", "b") == "cross_zone"
        with pytest.raises(StorageConfigError):
            copy(size=-1)
    finally:
        for name in ("west", "east", "bucket", "unspecified"):
            storage.unregister_profile(name)
