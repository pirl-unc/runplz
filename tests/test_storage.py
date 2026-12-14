"""Conformance and unit tests for the unified ``runplz.storage`` API (#209)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from runplz import storage
from runplz.storage import (
    FakeStorageProvider,
    LocalStorageProvider,
    ProviderCapabilities,
    StorageConfigError,
    StorageConflictError,
    StorageError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageProfile,
    StorageRef,
    StorageTransientError,
    StorageUnsupportedError,
    VolumeSpec,
    compute_sha256_bytes,
    redact_uri,
)


@pytest.fixture
def provider_root(request, tmp_path):
    """Parametrized fixture yielding a root StorageRef on local or fake memory providers."""
    kind = request.param
    if kind == "local":
        root = tmp_path / "store"
        root.mkdir()
        yield storage.ref(f"file://{root}/", kind="prefix")
        return
    if kind == "memory":
        prov = FakeStorageProvider(name="testmem", schemes=("testmem",))
        storage.register_provider(prov, replace=True)
        try:
            yield storage.ref("testmem://bucket/", kind="prefix")
        finally:
            storage.unregister_provider("testmem")
        return
    raise AssertionError(kind)


# ---------------------------------------------------------------------------
# Shared provider conformance suite (Local + Fake)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider_root", ["local", "memory"], indirect=True)
def test_conformance_put_stat_open_bounded_and_materialize(provider_root, tmp_path):
    payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
    expected_digest = compute_sha256_bytes(payload)
    obj = provider_root.join("dir/sample.bin")

    info = obj.put(payload, expected_digest=expected_digest)
    assert info.size == len(payload)
    assert info.digest == expected_digest
    assert info.version is not None
    assert info.to_dict()["size"] == len(payload)

    st = obj.stat()
    assert st.size == len(payload)
    assert st.digest == expected_digest
    assert st.version == info.version

    # Full streaming read
    with obj.open("rb") as f:
        assert f.read() == payload

    # Bounded range read (offset + length)
    with obj.open("rb", offset=10, length=6) as f:
        assert f.read() == b"abcdef"
        assert f.read() == b""

    # Bounded read past EOF returns remaining bytes cleanly
    with obj.open("rb", offset=30, length=100) as f:
        assert f.read() == b"uvwxyz"

    # Zero-length bounded read
    with obj.open("rb", offset=5, length=0) as f:
        assert f.read() == b""

    # Offset-only read to EOF
    with obj.open("rb", offset=32) as f:
        assert f.read() == b"wxyz"

    # Materialize with digest verification + skip on matching existing file
    pinned = storage.ref(obj, digest=expected_digest, version=info.version)
    dest = tmp_path / "mat" / "sample.bin"
    m1 = pinned.materialize(dest)
    assert m1.local_path == dest.resolve()
    assert m1.bytes_written == len(payload)
    assert m1.digest == expected_digest
    assert m1.skipped is False
    assert dest.read_bytes() == payload

    m2 = pinned.materialize(dest, overwrite=False)
    assert m2.skipped is True

    # Overwrite=False without matching digest raises conflict
    dest.write_bytes(b"stale")
    with pytest.raises(StorageConflictError):
        pinned.materialize(dest, overwrite=False)

    m3 = pinned.materialize(dest, overwrite=True)
    assert m3.skipped is False
    assert dest.read_bytes() == payload


@pytest.mark.parametrize("provider_root", ["local", "memory"], indirect=True)
def test_conformance_paginated_listing_and_prefix_filtering(provider_root):
    for name in ("a.txt", "b.txt", "sub/c.txt", "sub/d.txt", "z.txt"):
        provider_root.join(name).put(name.encode())

    page1 = provider_root.list(page_size=2)
    assert len(page1.entries) == 2
    assert page1.truncated is True
    assert page1.next_token is not None

    page2 = provider_root.list(page_size=2, token=page1.next_token)
    assert len(page2.entries) == 2
    assert page2.truncated is True

    page3 = provider_root.list(page_size=2, token=page2.next_token)
    assert len(page3.entries) == 1
    assert page3.truncated is False
    assert page3.next_token is None

    all_entries = list(provider_root.iter_list(page_size=2))
    assert len(all_entries) == 5

    sub_entries = list(provider_root.iter_list(prefix="sub/"))
    assert len(sub_entries) == 2

    with pytest.raises(StorageConfigError):
        provider_root.list(token="not-a-number")
    with pytest.raises(StorageConfigError):
        provider_root.list(token="-1")


@pytest.mark.parametrize("provider_root", ["local", "memory"], indirect=True)
def test_conformance_conditional_writes_and_version_conflicts(provider_root):
    obj = provider_root.join("guarded.txt")

    # if_match on missing object fails
    with pytest.raises(StorageConflictError):
        obj.put(b"v1", if_match="nonexistent")

    info1 = obj.put(b"v1", if_none_match=True)
    assert info1.version is not None

    # if_none_match on existing fails
    with pytest.raises(StorageConflictError):
        obj.put(b"v2", if_none_match=True)

    # overwrite=False on existing fails
    with pytest.raises(StorageConflictError):
        obj.put(b"v2", overwrite=False)

    # wrong if_match fails
    with pytest.raises(StorageConflictError):
        obj.put(b"v2", if_match="wrong-version")

    # matching if_match succeeds
    info2 = obj.put(b"v2", if_match=info1.version)
    assert info2.size == 2

    # Stale pinned version fails stat and open
    stale = storage.ref(obj, version="stale-ver")
    with pytest.raises(StorageConflictError):
        stale.stat()
    with pytest.raises(StorageConflictError):
        stale.open("rb")


@pytest.mark.parametrize("provider_root", ["local", "memory"], indirect=True)
def test_conformance_copy_and_non_destructive_sync(provider_root):
    src_prefix = provider_root.join("src/")
    dst_prefix = provider_root.join("dst/")

    src_prefix.join("a.txt").put(b"new-a")
    src_prefix.join("nested/b.txt").put(b"new-b")

    # Pre-existing file + unrelated file in destination
    dst_prefix.join("a.txt").put(b"old-a")
    dst_prefix.join("unrelated.txt").put(b"keep-me")

    # Direct copy respects overwrite=False
    with pytest.raises(StorageConflictError):
        src_prefix.join("a.txt").copy_to(dst_prefix.join("a.txt"), overwrite=False)

    # Sync with conflict="error" fails on collision without deleting unrelated data
    with pytest.raises(StorageConflictError):
        src_prefix.sync_to(dst_prefix, conflict="error")
    assert dst_prefix.join("unrelated.txt").open("rb").read() == b"keep-me"

    # Sync with conflict="skip" skips existing and copies new
    res_skip = src_prefix.sync_to(dst_prefix, conflict="skip")
    assert res_skip.skipped == ("a.txt",)
    assert len(res_skip.copied) == 1
    assert dst_prefix.join("a.txt").open("rb").read() == b"old-a"
    assert dst_prefix.join("nested/b.txt").open("rb").read() == b"new-b"
    assert dst_prefix.join("unrelated.txt").open("rb").read() == b"keep-me"

    # Sync with conflict="overwrite" updates existing and preserves unrelated files
    res_ow = src_prefix.sync_to(dst_prefix, conflict="overwrite")
    assert len(res_ow.copied) == 2
    assert dst_prefix.join("a.txt").open("rb").read() == b"new-a"
    assert dst_prefix.join("unrelated.txt").open("rb").read() == b"keep-me"


@pytest.mark.parametrize("provider_root", ["local", "memory"], indirect=True)
def test_conformance_missing_and_integrity_failures(provider_root):
    missing = provider_root.join("nope.bin")
    with pytest.raises(StorageNotFoundError):
        missing.stat()
    with pytest.raises(StorageNotFoundError):
        missing.open("rb")

    obj = provider_root.join("data.bin")
    bad_digest = "sha256:" + ("0" * 64)
    with pytest.raises(StorageIntegrityError):
        obj.put(b"actual", expected_digest=bad_digest)

    obj.put(b"actual")
    pinned_bad = storage.ref(obj, digest=bad_digest)
    with pytest.raises(StorageIntegrityError):
        pinned_bad.stat()


# ---------------------------------------------------------------------------
# Reduced-capability fake provider + native volume provider
# ---------------------------------------------------------------------------


def test_reduced_capability_provider_enforces_explicit_capability_checks():
    reduced = FakeStorageProvider(
        name="readonly_no_range",
        schemes=("rofake",),
        capabilities=ProviderCapabilities(
            read=True,
            write=False,
            stat=True,
            list=True,
            range_read=False,
            mount=False,
            remote_copy=False,
            conditional_write=False,
            resume=False,
            versioning=False,
            checksums=(),
        ),
    )
    storage.register_provider(reduced, replace=True)
    try:
        # Seed directly into backing store via underlying put
        r = storage.ref("rofake://pub/item.bin")
        reduced.put(r, b"hello world")

        assert r.capabilities().range_read is False
        assert r.capabilities().write is False
        assert r.open("rb").read() == b"hello world"

        with pytest.raises(StorageUnsupportedError, match="range_read"):
            r.open("rb", offset=2, length=3)
        with pytest.raises(StorageUnsupportedError, match="write"):
            r.put(b"nope")

        # Cross-provider copy falls back to streaming read -> write
        mem_dst = storage.ref("memory://dst/copied.bin")
        copied = r.copy_to(mem_dst, overwrite=True)
        assert copied.size == 11
        assert mem_dst.open("rb").read() == b"hello world"
    finally:
        storage.unregister_provider("readonly_no_range")


def test_native_volume_provider_supports_mount_only():
    vol_ref = storage.ref("modal://training-outputs")
    assert vol_ref.kind == "volume"
    assert vol_ref.capabilities().mount is True
    assert vol_ref.capabilities().read is False
    assert vol_ref.capabilities().write is False

    vol_spec = storage.volume(vol_ref, access="rw", mode="mount")
    assert vol_spec.source == vol_ref

    with pytest.raises(StorageUnsupportedError):
        vol_ref.stat()
    with pytest.raises(StorageUnsupportedError):
        vol_ref.open("rb")
    with pytest.raises(StorageUnsupportedError):
        vol_ref.put(b"data")


# ---------------------------------------------------------------------------
# Serialization, secrets rejection, profiles, and errors
# ---------------------------------------------------------------------------


def test_ref_volume_and_profile_json_roundtrip():
    prof = StorageProfile(
        name="archive-test",
        provider="memory",
        scheme="memory",
        endpoint="https://storage.example.invalid",
        account_id="acct-1",
        region="auto",
        anonymous=False,
        credentials_env_prefix="ARCHIVE_",
        options=(("tier", "cold"),),
    )
    assert StorageProfile.from_dict(json.loads(json.dumps(prof.to_dict()))) == prof

    storage.register_profile(prof, replace=True)
    try:
        r = storage.ref(
            "memory://bucket/path/to/file.bin",
            profile="archive-test",
            version="v42",
            digest=compute_sha256_bytes(b"abc"),
        )
        r_round = StorageRef.from_dict(json.loads(json.dumps(r.to_dict())))
        assert r_round == r
        assert r.uri == "memory://bucket/path/to/file.bin"

        v = storage.volume(
            r,
            access="rw",
            mode="publish",
            lifetime="cache",
            create_if_missing=True,
            allow_fallback=True,
            target_path="/out",
        )
        v_round = VolumeSpec.from_dict(json.loads(json.dumps(v.to_dict())))
        assert v_round == v
    finally:
        storage.unregister_profile("archive-test")


@pytest.mark.parametrize(
    "bad_uri,match",
    [
        ("unknown://bucket/key", "Unknown storage scheme"),
        ("memory://user:pass@bucket/key", "credentials in URI"),
        ("memory://bucket/key?X-Amz-Signature=abc123", "signed query parameter"),
        ("memory://bucket/key?foo=bar", "query strings"),
        ("memory://bucket/key#frag", "fragments"),
        ("memory://bucket/../escape", "must not contain"),
        ("file://remote-host/path/file", "remote host"),
        ("memory:///no-bucket", "must include a bucket"),
        ("/local/path?token=abc", "query strings"),
    ],
)
def test_ref_rejects_unknown_schemes_secrets_and_invalid_uris(bad_uri, match):
    with pytest.raises(StorageConfigError, match=match):
        storage.ref(bad_uri)


def test_profile_mismatch_and_unknown_profile_rejected_before_io():
    prof = StorageProfile(name="mem-only", provider="memory", scheme="memory")
    storage.register_profile(prof, replace=True)
    try:
        assert "mem-only" in storage.list_profiles()
        assert "local" in storage.list_providers()
        with pytest.raises(StorageConfigError, match="expects scheme 'memory'"):
            storage.ref("file:///tmp/x", profile="mem-only")
        with pytest.raises(StorageConfigError, match="Unknown storage profile"):
            storage.ref("memory://bucket/x", profile="does-not-exist")
    finally:
        storage.unregister_profile("mem-only")


def test_volume_spec_validation_rules():
    r = storage.ref("memory://bucket/data")
    with pytest.raises(StorageConfigError, match="create_if_missing"):
        storage.volume(r, access="ro", create_if_missing=True)
    with pytest.raises(StorageConfigError, match="mode='publish' requires access='rw'"):
        storage.volume(r, access="ro", mode="publish")
    with pytest.raises(StorageConfigError, match="access"):
        storage.volume(r, access="append")
    with pytest.raises(StorageConfigError, match="mode"):
        storage.volume(r, mode="magic")
    with pytest.raises(StorageConfigError, match="lifetime"):
        storage.volume(r, lifetime="forever")
    with pytest.raises(StorageConfigError, match="absolute path"):
        storage.volume(r, target_path="relative/path")


def test_error_hierarchy_and_retryability_semantics():
    assert StorageTransientError("503").retryable is True
    for cls in (
        StorageError,
        StorageConfigError,
        StorageNotFoundError,
        StoragePermissionError,
        StorageUnsupportedError,
        StorageConflictError,
        StorageIntegrityError,
    ):
        assert cls("msg").retryable is False
    assert redact_uri("https://user:pw@example.com/a/b?X-Amz-Signature=secret") == (
        "https://example.com/a/b"
    )


def test_fault_injection_and_stream_put_on_fake_and_local(tmp_path):
    prov = FakeStorageProvider(name="faulty", schemes=("faulty",))
    storage.register_provider(prov, replace=True)
    try:
        r = storage.ref("faulty://b/k")
        prov.inject_fault("stat", StoragePermissionError("denied"))
        with pytest.raises(StoragePermissionError):
            r.stat()

        prov.inject_fault("put", StorageTransientError("throttled"))
        with pytest.raises(StorageTransientError) as exc_info:
            r.put(io.BytesIO(b"streamed"))
        assert exc_info.value.retryable is True

        # Retry succeeds cleanly
        info = r.put(io.BytesIO(b"streamed"))
        assert info.size == 8
    finally:
        storage.unregister_provider("faulty")

    # Local provider Path put + symlink escape protection during list
    outside = tmp_path / "outside.txt"
    outside.write_text("do-not-list")
    root = tmp_path / "dir"
    root.mkdir()
    (root / "ok.txt").write_text("ok")
    (root / "escape.txt").symlink_to(outside)

    local_prefix = storage.ref(root, kind="prefix")
    listed = [Path(e.ref.location).name for e in local_prefix.iter_list()]
    assert listed == ["ok.txt"]

    src_file = tmp_path / "upload.bin"
    src_file.write_bytes(b"from-path")
    dest_ref = storage.ref(root / "uploaded.bin")
    assert dest_ref.put(src_file).size == 9
    assert isinstance(LocalStorageProvider(), LocalStorageProvider)


def test_registry_duplicate_and_profile_resolution_edge_cases():
    p1 = FakeStorageProvider(name="dup_prov", schemes=("dupscheme",))
    p2 = FakeStorageProvider(name="dup_prov2", schemes=("dupscheme",))
    storage.register_provider(p1, replace=True)
    try:
        with pytest.raises(StorageConfigError, match="already registered"):
            storage.register_provider(p1, replace=False)
        with pytest.raises(StorageConfigError, match="already registered"):
            storage.register_provider(p2, replace=False)
        with pytest.raises(StorageConfigError, match="StorageProvider"):
            storage.register_provider("bad")  # type: ignore[arg-type]

        prof = StorageProfile(name="dup_prof", provider="dup_prov", scheme="dupscheme")
        storage.register_profile(prof, replace=True)
        try:
            with pytest.raises(StorageConfigError, match="already registered"):
                storage.register_profile(prof, replace=False)
            with pytest.raises(StorageConfigError, match="StorageProfile"):
                storage.register_profile("bad")  # type: ignore[arg-type]
            # Multi-profile isolation in FakeStorageProvider
            prof_b = StorageProfile(name="dup_prof_b", provider="dup_prov", scheme="dupscheme")
            storage.register_profile(prof_b, replace=True)
            try:
                ref_a = storage.ref("dupscheme://bucket/same.txt", profile="dup_prof")
                ref_b = storage.ref("dupscheme://bucket/same.txt", profile="dup_prof_b")
                ref_a.put(b"from-a")
                ref_b.put(b"from-b")
                assert ref_a.open("rb").read() == b"from-a"
                assert ref_b.open("rb").read() == b"from-b"
                p1.clear()
                with pytest.raises(StorageNotFoundError):
                    ref_a.stat()
            finally:
                storage.unregister_profile("dup_prof_b")
        finally:
            storage.unregister_profile("dup_prof")

        # Profile referencing unregistered provider fails cleanly
        ghost = StorageProfile(name="ghost_prof", provider="ghost_prov", scheme="ghost")
        storage.register_profile(ghost, replace=True)
        try:
            gref = storage.ref("ghost://bucket/key", profile="ghost_prof")
            with pytest.raises(StorageConfigError, match="unregistered provider"):
                gref.stat()
        finally:
            storage.unregister_profile("ghost_prof")
    finally:
        storage.unregister_provider("dup_prov")
        storage.unregister_provider("does_not_exist")


def test_native_volume_provider_rejects_all_direct_operations(tmp_path):
    vol = storage.ref("volume://shared-data")
    with pytest.raises(StorageUnsupportedError):
        vol.list()
    with pytest.raises(StorageUnsupportedError):
        vol.materialize(tmp_path / "x")
    # Also exercise NativeVolumeProvider direct methods
    prov, _ = storage.resolve_provider(vol)
    with pytest.raises(StorageUnsupportedError):
        prov.stat(vol)
    with pytest.raises(StorageUnsupportedError):
        prov.list(vol)
    with pytest.raises(StorageUnsupportedError):
        prov.open_read(vol)
    with pytest.raises(StorageUnsupportedError):
        prov.materialize(vol, tmp_path / "x")
    with pytest.raises(StorageUnsupportedError):
        prov.put(vol, b"x")


def test_local_directory_error_paths_and_single_file_list(tmp_path):
    d = tmp_path / "mydir"
    d.mkdir()
    f = d / "one.bin"
    f.write_bytes(b"hello")

    dir_ref = storage.ref(f"file://{d}/", kind="prefix")
    with pytest.raises(StorageConfigError, match="directory"):
        dir_ref.open("rb")
    with pytest.raises(StorageConfigError, match="directory"):
        dir_ref.materialize(tmp_path / "out.bin")
    with pytest.raises(StorageConfigError, match="directory"):
        dir_ref.copy_to(storage.ref(f"file://{tmp_path / 'copy.bin'}"))

    # Listing a single file returns a 1-entry page; listing missing path raises NotFound
    file_ref = storage.ref(f"file://{f}")
    page = file_ref.list()
    assert len(page.entries) == 1
    with pytest.raises(StorageNotFoundError):
        storage.ref(f"file://{tmp_path / 'missing_dir'}/", kind="prefix").list()


def test_validation_and_deserialization_edge_cases():
    with pytest.raises(StorageConfigError):
        storage.parse_digest(123)  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        storage.parse_digest("sha1:deadbeef")
    assert redact_uri("/plain/local/path") == "/plain/local/path"
    assert redact_uri("https://host:8443/p?sig=1") == "https://host:8443/p"

    # StorageProfile validation & from_dict errors
    with pytest.raises(StorageConfigError):
        StorageProfile(name="", provider="local", scheme="file")
    with pytest.raises(StorageConfigError):
        StorageProfile(name="p", provider="", scheme="file")
    with pytest.raises(StorageConfigError):
        StorageProfile(name="p", provider="local", scheme="BAD_SCHEME")
    with pytest.raises(StorageConfigError):
        StorageProfile(name="p", provider="local", scheme="file", anonymous="yes")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageProfile.from_dict("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageProfile.from_dict(
            {"name": "p", "provider": "local", "scheme": "file", "options": []}
        )

    # StorageRef validation & from_dict errors
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="123bad", location="x")
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="memory", location="b/k", kind="weird")
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="memory", location="")
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="memory", location="a\x00b")
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="memory", location="b/k", profile="   ")
    with pytest.raises(StorageConfigError):
        StorageRef(scheme="memory", location="b/k", version="   ")
    with pytest.raises(StorageConfigError):
        StorageRef.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageRef.from_dict({"schema_version": 99, "scheme": "memory", "location": "b/k"})
    with pytest.raises(StorageConfigError):
        StorageRef.from_dict({"scheme": "memory"})

    # VolumeSpec validation & from_dict errors
    with pytest.raises(StorageConfigError):
        VolumeSpec(source="not-a-ref")  # type: ignore[arg-type]
    r = storage.ref("memory://b/k")
    with pytest.raises(StorageConfigError):
        VolumeSpec(source=r, create_if_missing="yes")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        VolumeSpec(source=r, allow_fallback="yes")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        VolumeSpec.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        VolumeSpec.from_dict({"schema_version": 2, "source": r.to_dict()})

    # Method argument validation on StorageRef
    with pytest.raises(StorageConfigError):
        r.join("   ")
    with pytest.raises(StorageConfigError):
        r.join("../escape")
    with pytest.raises(StorageConfigError):
        r.list(page_size=0)
    with pytest.raises(StorageUnsupportedError):
        r.open("wb")
    with pytest.raises(StorageConfigError):
        r.open("rb", offset=-1)
    with pytest.raises(StorageConfigError):
        r.open("rb", length=-1)
    with pytest.raises(StorageConfigError):
        r.sync_to(r, conflict="delete")
    with pytest.raises(StorageConfigError):
        storage.ref("")
    with pytest.raises(StorageConfigError):
        r.put(12345)  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        r.put(io.StringIO("not-bytes"))  # type: ignore[arg-type]
