"""Recovery must honor the original selection, content and destination."""

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from runplz import storage
from runplz.storage.publication import MANIFEST_FILENAME, publish_outputs, resume_publication


def destination(name, path, **kwargs):
    return storage.OutputDestination(
        name, storage.ref(path, kind="prefix"), isolate_runs=False, **kwargs
    )


@pytest.fixture
def pair(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "payload").write_bytes(b"body")
    (out / "payload.idx").write_bytes(b"index")
    return out


def reload_receipt(receipt):
    return storage.PublicationReceipt.from_dict(json.loads(receipt.to_json()))


@pytest.mark.parametrize("missing", ["payload", "payload.idx"])
@pytest.mark.parametrize("source", ["filtered", "deleted", "changed", "extra"])
def test_incomplete_sources_never_shrink_or_change_inventory(pair, tmp_path, missing, source):
    archive = destination("filtered", tmp_path / "archive", exclude=(missing,))
    target = destination("target", tmp_path / "target")
    conflict = target.target.join("payload")
    conflict.put(b"someone else")
    receipt = reload_receipt(publish_outputs(pair, [archive, target], max_workers=1))
    assert not receipt.delivery_ok
    assert not receipt.destination("target").files
    if source == "filtered":
        worker = None
    else:
        worker = pair
        Path(conflict.location).unlink()
        if source == "deleted":
            (pair / missing).unlink()
        elif source == "changed":
            (pair / missing).write_bytes(b"!" * (pair / missing).stat().st_size)
        else:
            (pair / "extra").write_bytes(b"unexpected")
    retry = resume_publication(receipt, [archive, target], out_dir=worker)
    assert not retry.delivery_ok
    assert retry.destination("target").error
    assert not (tmp_path / "target" / MANIFEST_FILENAME).exists()
    if worker is None:
        assert Path(conflict.location).read_bytes() == b"someone else"


def test_complete_later_archive_and_explicit_filtered_archive(pair, tmp_path):
    small = destination("small", tmp_path / "small", include=("*.idx",))
    full = destination("full", tmp_path / "full")
    target = destination("target", tmp_path / "target")
    specs = [small, full, target]
    target.target.join("payload").put(b"stale")
    receipt = reload_receipt(publish_outputs(pair, specs, max_workers=1))
    (tmp_path / "target" / "payload").unlink()
    retry = resume_publication(receipt, specs, durable_source_destination="small")
    assert not retry.delivery_ok
    assert not (tmp_path / "target" / MANIFEST_FILENAME).exists()
    recovered = resume_publication(reload_receipt(retry), specs)
    assert recovered.delivery_ok
    assert [f.path for f in recovered.destination("target").files] == ["payload", "payload.idx"]
    manifest = json.loads((tmp_path / "target" / MANIFEST_FILENAME).read_text())
    assert manifest["rebuilt_from"] == "full"
    assert manifest["total_bytes"] == 9


def test_verified_existing_file_can_complete_filtered_source(pair, tmp_path):
    small = destination("small", tmp_path / "small", include=("*.idx",))
    target = destination("target", tmp_path / "target")
    target.target.join("payload").put(b"body")
    receipt = publish_outputs(pair, [small, target], max_workers=1)
    assert not receipt.delivery_ok
    retry = resume_publication(receipt, [target])
    assert retry.delivery_ok
    assert retry.destination("target").bytes_skipped == 4
    assert len(retry.destination("target").files) == 2


@pytest.mark.parametrize("policy", ["fail", "skip_verified", "overwrite"])
@pytest.mark.parametrize("route", ["local", "same", "cross", "worker"])
@pytest.mark.parametrize("collision", ["payload", MANIFEST_FILENAME])
def test_conflict_policy_across_recovery_routes(pair, tmp_path, policy, route, collision):
    bucket = f"memory://{tmp_path.name}"
    archive = destination("archive", bucket + "/archive" if route == "same" else tmp_path / "a")
    target = destination(
        "target", bucket + "/target" if route in ("same", "cross") else tmp_path / "b"
    )
    target.target.join("payload").put(b"unrelated")
    receipt = publish_outputs(pair, [archive, target], max_workers=1)
    assert not receipt.delivery_ok
    if collision == MANIFEST_FILENAME:
        target.target.join("payload").put(b"body")
        target.target.join(collision).put(b"unrelated")
    spec = replace(target, conflict_policy=policy)
    retry = resume_publication(
        receipt, [spec], out_dir=pair if route == "worker" else None, max_workers=1
    )
    assert retry.delivery_ok == (policy == "overwrite")
    with target.target.join(collision).open() as f:
        data = f.read()
    if policy != "overwrite":
        assert data == b"unrelated"
        assert "StorageConflictError" in retry.destination("target").error
    elif collision == MANIFEST_FILENAME:
        assert json.loads(data)["complete"]
    else:
        assert data == b"body"


@pytest.mark.parametrize("failed", [True, False])
def test_retry_checks_identity_before_writing(pair, tmp_path, failed):
    target = destination("dest", tmp_path / "target", volume_id="same-volume")
    if failed:
        target.target.join("payload").put(b"collision")
    receipt = reload_receipt(publish_outputs(pair, [target], max_workers=1))
    assert receipt.delivery_ok != failed
    for change in (
        dict(target=storage.ref(tmp_path / "other", kind="prefix")),
        dict(target=replace(target.target, profile="another")),
        dict(isolate_runs=True),
        dict(include=("*",)),
        dict(exclude=("*.idx",)),
        dict(collection_profile="metadata"),
        dict(volume_id=None),
    ):
        with pytest.raises(storage.StorageConflictError):
            resume_publication(receipt, [replace(target, **change)], out_dir=pair)
    assert not (tmp_path / "other").exists()
    with pytest.raises(storage.StorageConfigError, match="unique"):
        resume_publication(receipt, [target, target])
    with pytest.raises(storage.StorageConfigError):
        resume_publication(receipt, [replace(target, name="new")])
    if not failed:
        assert resume_publication(receipt, [target]) == receipt


def test_streamed_rebuild_and_verification_use_bounded_reads(pair, tmp_path, monkeypatch):
    class ShortReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1024**2
            return super().read(min(size, 2))

    class StreamingProvider(storage.FakeStorageProvider):
        def open_read(self, ref, **kwargs):
            return ShortReader(super().open_read(ref, **kwargs).getvalue())

        def stat(self, ref, **kwargs):
            return replace(super().stat(ref, **kwargs), digest=None)

        def put(self, ref, data, **kwargs):
            return replace(super().put(ref, data, **kwargs), digest=None)

    provider = StreamingProvider(name="bounded", schemes=("bounded",))
    storage.register_provider(provider)
    try:
        remote = destination("remote", "bounded://bucket/a")
        local = destination("local", tmp_path / "target")
        local.target.join("payload").put(b"old")
        receipt = publish_outputs(pair, [remote, local], max_workers=1)
        assert receipt.destination("remote").status == "published"
        (tmp_path / "target" / "payload").unlink()
        assert resume_publication(receipt, [local]).delivery_ok
        assert (tmp_path / "target" / "payload").read_bytes() == b"body"
        retry = replace(remote, conflict_policy="skip_verified")
        assert publish_outputs(
            pair, [retry], run_id=receipt.run_id, attempt_id=receipt.attempt_id
        ).delivery_ok
    finally:
        storage.unregister_provider(provider.name)


def test_unknown_legacy_inventory_is_not_empty(pair, tmp_path):
    target = destination("target", tmp_path / "target")
    target.target.join("payload").put(b"collision")
    data = publish_outputs(pair, [target], max_workers=1).to_dict()
    for key in ("inventory", "selection", "isolate_runs"):
        del data["destinations"][0][key]
    legacy = storage.PublicationReceipt.from_dict(data)
    assert not legacy.delivery_ok
    with pytest.raises(storage.StorageConfigError, match="original inventory"):
        resume_publication(legacy, [target], out_dir=pair)
    empty = replace(target, include=("nothing",))
    receipt = reload_receipt(publish_outputs(pair, [empty]))
    assert receipt.delivery_ok
    assert resume_publication(receipt, [empty]) == receipt


def test_only_verified_existing_files_and_lost_manifest_response(pair, tmp_path):
    target = destination("dest", tmp_path / "dest")
    for item in pair.iterdir():
        target.target.join(item.name).put(item)
    before = publish_outputs(pair, [target])
    assert not before.delivery_ok
    after = resume_publication(before, [target])
    assert after.delivery_ok and after.destination("dest").bytes_skipped == 9
    manifest = target.target.join(MANIFEST_FILENAME)
    version = manifest.stat().version
    # Retrying the stale receipt after a lost commit response preserves the manifest.
    retried = resume_publication(before, [target])
    assert retried.delivery_ok and retried.destination("dest").manifest_version == version
    assert manifest.stat().version == version
    other_attempt = replace(before, attempt_id="different")
    assert not resume_publication(other_attempt, [target]).delivery_ok
    assert manifest.stat().version == version


def test_worker_mutation_between_destinations_cannot_redefine_inventory(
    pair, tmp_path, monkeypatch
):
    from runplz.storage.local import LocalStorageProvider

    first = destination("first", tmp_path / "first")
    second = destination("second", tmp_path / "second")
    original_put = LocalStorageProvider.put

    def change_after_manifest(self, ref, data, **kwargs):
        info = original_put(self, ref, data, **kwargs)
        if ref == first.target.join(MANIFEST_FILENAME):
            (pair / "payload").write_bytes(b"oops")
        return info

    monkeypatch.setattr(LocalStorageProvider, "put", change_after_manifest)
    receipt = reload_receipt(publish_outputs(pair, [first, second], max_workers=1))
    assert receipt.destination("first").status == "published"
    assert not receipt.delivery_ok
    assert not (tmp_path / "second" / "payload").exists()
    assert resume_publication(receipt, [second]).delivery_ok
    assert (tmp_path / "second" / "payload").read_bytes() == b"body"


def test_rebuild_racing_create_preserves_winner(pair, tmp_path, monkeypatch):
    from runplz.storage.local import LocalStorageProvider

    archive = destination("archive", tmp_path / "archive")
    target = destination("dest", tmp_path / "target")
    path = tmp_path / "target" / "payload"
    target.target.join("payload").put(b"blocked")
    receipt = publish_outputs(pair, [archive, target], max_workers=1)
    path.unlink()
    original_copy = LocalStorageProvider.copy

    def racing_copy(self, src, dest, **kwargs):
        if dest == target.target.join("payload"):
            path.write_bytes(b"winner")
        return original_copy(self, src, dest, **kwargs)

    monkeypatch.setattr(LocalStorageProvider, "copy", racing_copy)
    assert not resume_publication(receipt, [target]).delivery_ok
    assert path.read_bytes() == b"winner"
    assert not (path.parent / MANIFEST_FILENAME).exists()


def test_interrupted_cross_provider_copy_preserves_destination_and_cleans_stage(
    tmp_path, monkeypatch
):
    import tempfile

    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("transfer interrupted")
            return super().read(1)

    source = storage.ref("memory://recovery/interrupted")
    source.put(b"body")
    provider, _ = storage.resolve_provider(source)
    monkeypatch.setattr(provider, "open_read", lambda *a, **kw: Interrupted(b"body"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    dest = tmp_path / "dest"
    dest.write_bytes(b"old")
    with pytest.raises(OSError, match="transfer interrupted"):
        source.copy_to(storage.ref(dest), overwrite=True)
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("policy", ["fail", "overwrite"])
def test_republish_reserves_root_marker(pair, tmp_path, policy):
    prior = tmp_path / "prior"
    publish_outputs(pair, [destination("prior", prior)], run_id="prior")
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "payload").write_bytes(b"other")
    spec = destination("next", dest, conflict_policy=policy)
    result = publish_outputs(prior, [spec], run_id="next", max_workers=1)
    assert result.delivery_ok == (policy == "overwrite")
    marker = dest / MANIFEST_FILENAME
    assert marker.exists() == result.delivery_ok
    if result.delivery_ok:
        assert json.loads(marker.read_bytes())["run_id"] == "next"
        assert {f.path for f in result.destination("next").files} == {"payload", "payload.idx"}


@pytest.mark.parametrize("path", ["payload", MANIFEST_FILENAME])
@pytest.mark.parametrize("change", ["remove", "replace"])
def test_retry_checks_published_files_before_repairing_other_destinations(
    pair, tmp_path, path, change
):
    primary = destination("primary", tmp_path / "primary")
    mirror = destination("mirror", tmp_path / "mirror")
    conflict = tmp_path / "mirror" / "payload"
    conflict.parent.mkdir()
    conflict.write_bytes(b"other")
    receipt = reload_receipt(publish_outputs(pair, [primary, mirror], max_workers=1))
    assert not receipt.delivery_ok
    conflict.unlink()
    stale = tmp_path / "primary" / path
    if change == "remove":
        stale.unlink()
    else:
        stale.write_bytes(b"edit")
    with pytest.raises(storage.StorageConflictError, match="primary"):
        resume_publication(receipt, [mirror, primary], out_dir=pair)
    assert not conflict.exists()
    assert (
        resume_publication(receipt, [mirror], out_dir=pair).destination("mirror").status
        == "published"
    )


@pytest.mark.parametrize("failed", [False, True])
def test_rebound_profile_is_rejected_even_for_failed_delivery(pair, tmp_path, failed):
    def register(root):
        root.mkdir()
        profile = storage.shared_filesystem_profile("rebind", roots={}, default_root=str(root))
        storage.register_profile(profile, replace=True)

    first, second = tmp_path / "first", tmp_path / "second"
    register(first)
    try:
        target = storage.ref("shared://files/results/", profile="rebind", kind="prefix")
        spec = destination("mirror", target)
        if failed:
            (first / "results").mkdir()
            (first / "results/payload").write_bytes(b"conflict")
        receipt = reload_receipt(publish_outputs(pair, [spec], max_workers=1))
        assert receipt.delivery_ok != failed
        if not failed:
            assert str(first) not in receipt.to_json()
        register(second)
        with pytest.raises(storage.StorageConflictError):
            resume_publication(receipt, [spec], out_dir=pair)
        assert not list(second.iterdir())
    finally:
        storage.unregister_profile("rebind")


def test_special_names_round_trip_through_receipt(pair, tmp_path):
    from runplz.storage.publication import collect_from_receipt

    names = ("sample#1", "sample?1", "sample%231", "nested/a b")
    for name in names:
        (pair / name).parent.mkdir(exist_ok=True)
        (pair / name).write_text(name)
    spec = destination("archive", tmp_path / "results#2")
    receipt = reload_receipt(publish_outputs(pair, [spec]))
    assert receipt.delivery_ok
    assert resume_publication(receipt, [spec]) == receipt
    collect_from_receipt(receipt, "archive", tmp_path / "copy")
    for name in names:
        assert (tmp_path / "copy" / name).read_text() == name


def test_profile_binding_survives_worker_and_credential_changes(pair, tmp_path, monkeypatch):
    root = tmp_path / "mounted"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    profile = storage.shared_filesystem_profile(
        "mapped", roots={"publisher": str(root), "reader": str(alias)}
    )
    storage.register_profile(profile)
    try:
        target = storage.ref("shared://files/results/", profile=profile.name, kind="prefix")
        spec = destination("mirror", target)
        monkeypatch.setenv("RUNPLZ_WORKER_ID", "publisher")
        receipt = reload_receipt(publish_outputs(pair, [spec]))
        assert receipt.delivery_ok
        monkeypatch.setenv("RUNPLZ_WORKER_ID", "reader")
        storage.register_profile(replace(profile, credentials_env_prefix="ROTATED"), replace=True)
        assert resume_publication(receipt, [spec]) == receipt
        legacy = receipt.to_dict()
        legacy["destinations"][0].pop("profile_identity")
        with pytest.raises(storage.StorageConflictError):
            resume_publication(storage.PublicationReceipt.from_dict(legacy), [spec])
    finally:
        storage.unregister_profile(profile.name)


@pytest.mark.parametrize("isolate", [True, False])
def test_conflicting_markers_rejected_before_transfer(tmp_path, pair, isolate):
    root = tmp_path / "dest"
    root.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(root, target_is_directory=True)
    specs = [
        storage.OutputDestination(
            name,
            storage.ref(path, kind="prefix"),
            include=(pattern,),
            conflict_policy="overwrite",
            isolate_runs=isolate,
        )
        for name, path, pattern in (("left", root, "payload"), ("right", link, "*.idx"))
    ]
    with pytest.raises(storage.StorageConfigError, match="manifest"):
        publish_outputs(pair, specs)
    assert not list(root.iterdir())


def test_resume_checks_omitted_manifest_and_legacy_exit_code(pair, tmp_path):
    target = destination("one", tmp_path / "one")
    target.target.join("payload").put(pair / "payload")
    receipt = publish_outputs(pair, [target], compute_status="failed", compute_exit_code=7)
    assert not receipt.delivery_ok
    first = receipt.destinations[0]
    ambiguous = replace(receipt, destinations=(first, replace(first, name="another")))
    with pytest.raises(storage.StorageConfigError, match="manifest"):
        resume_publication(ambiguous, [target], out_dir=pair)
    marker = tmp_path / "one" / MANIFEST_FILENAME
    assert not marker.exists()
    assert resume_publication(receipt, [target], out_dir=pair).delivery_ok
    data = json.loads(marker.read_text())
    assert data.pop("compute_exit_code") == 7
    assert not resume_publication(
        replace(receipt, compute_exit_code=8), [target], out_dir=pair
    ).delivery_ok
    marker.write_text(json.dumps(data))
    assert resume_publication(receipt, [target], out_dir=pair).delivery_ok
    assert "compute_exit_code" not in json.loads(marker.read_text())


@pytest.mark.parametrize("collide", [True, False])
def test_nested_publication_layout(tmp_path, pair, collide):
    (pair / "nested").mkdir()
    (pair / "nested/payload").write_bytes(b"outer")
    store = tmp_path / "store"
    first = destination("outer", store, include=("nested/payload",), conflict_policy="overwrite")
    inside = store / ("nested" if collide else "other")
    second = destination(
        "inner", inside, include=("payload",), exclude=("nested/*",), conflict_policy="overwrite"
    )
    if collide:
        with pytest.raises(storage.StorageConfigError, match="outer.*inner"):
            publish_outputs(pair, [first, second])
        assert not store.exists()
    else:
        receipt = publish_outputs(pair, [first, second])
        assert receipt.delivery_ok
        assert resume_publication(receipt, [first, second]) == receipt
        # A subset retry must account for the omitted destination's payload.
        old = replace(
            receipt.destinations[1],
            target_uri=storage.ref(store / "nested", kind="prefix").uri,
            status="failed",
        )
        ambiguous = replace(receipt, destinations=(receipt.destinations[0], old))
        with pytest.raises(storage.StorageConfigError, match="outer.*inner"):
            resume_publication(
                ambiguous,
                [replace(second, target=storage.ref(store / "nested", kind="prefix"))],
                out_dir=pair,
            )
        assert (store / "nested/payload").read_bytes() == b"outer"


def test_shared_aliases_rejected_before_writing(pair, tmp_path):
    root = tmp_path / "mapped"
    root.mkdir()
    profile = storage.shared_filesystem_profile("aliases", roots={}, default_root=str(root))
    storage.register_profile(profile)
    try:
        specs = [
            destination(
                name,
                storage.ref(f"shared://{name}/results/", profile=profile.name),
                include=(pattern,),
                conflict_policy="overwrite",
            )
            for name, pattern in (("one", "payload"), ("two", "*.idx"))
        ]
        with pytest.raises(storage.StorageConfigError, match="manifest"):
            publish_outputs(pair, specs)
        assert not list(root.iterdir())
    finally:
        storage.unregister_profile(profile.name)
