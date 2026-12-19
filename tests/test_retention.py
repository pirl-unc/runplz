"""Exact-version expiry and conservative exclusion of unowned objects."""

import json
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runplz import storage
from runplz.storage import retention
from runplz.storage.object_store import GCSProvider, HttpResponse, S3CompatibleProvider
from runplz.storage.registry import resolve_provider


@pytest.fixture
def batch(tmp_path, monkeypatch):
    profile = storage.RetentionProfile(
        "run",
        {
            "handoff": ("memory://batch/tmp", 30),
            "diagnostics": ("memory://batch/log", 90),
            "report": ("memory://batch/save", None),
        },
    )
    (tmp_path / "file").write_bytes(b"abc")
    specs = [profile.output(label) for label in ("handoff", "diagnostics", "report")]
    specs = [storage.OutputDestination.from_dict(s.to_dict()) for s in specs]
    receipt = storage.publish_outputs(tmp_path, specs)
    assert all(d.status == "published" for d in receipt.destinations)
    rc = storage.PublicationReceipt.from_dict(json.loads(receipt.to_json()))
    assert receipt == rc
    ref = storage.resolve_published_artifact(rc, "handoff", "file")
    released = datetime.fromisoformat(rc.created_at).timestamp() + 40
    monkeypatch.setattr(retention, "time", SimpleNamespace(time=lambda: released + 50))
    return profile, rc, ref, released


def test_two_consumers_and_grace(batch, monkeypatch):
    rules, rc, ref, t = batch
    assert ref.version and ref.digest
    with ref.open() as stream:
        assert stream.read() == b"abc"
    provider, _ = resolve_provider(ref)
    with monkeypatch.context() as m:
        m.setattr(provider, "stat", Mock(side_effect=AssertionError("offline preview")))
        assert rules.preview(rc)["eligible_bytes"] == 0
        for active in ([ref, ref], [ref]):
            assert rules.preview(rc, terminal_at=t, live_refs=active)["eligible_bytes"] == 0
        assert rules.preview(rc, released_at=t, now=t + 29)["eligible_bytes"] == 0
        assert (
            rules.preview(rc, terminal_at=t - 40, released_at=t, now=t + 29)["eligible_bytes"] == 0
        )
        preview = rules.preview(rc, released_at=t, now=t + 30)
        assert preview["eligible_bytes"] == 3
        assert [r["reason"] for r in preview["destinations"]] == [None, "grace period", "retained"]
        assert preview["destinations"][0]["objects"][0]["version"] == ref.version
    with pytest.raises(ValueError):
        rules.cleanup(rc, released_at=t)
    for hold in (ref, rc.run_id, "handoff", "memory://batch/tmp/"):
        assert rules.cleanup(rc, confirm=True, released_at=t, holds=hold)["deleted_bytes"] == 0
    result = rules.cleanup(rc, confirm=True, released_at=t)
    assert result["deleted_bytes"] == 3
    with pytest.raises(storage.StorageNotFoundError):
        ref.stat()
    assert rules.cleanup(rc, confirm=True, released_at=t)["destinations"][0]["status"] == "absent"
    for name in ("diagnostics", "report"):
        assert storage.resolve_published_artifact(rc, name, "file").stat().size == 3


def test_change_between_preview_and_delete(batch, monkeypatch):
    rules, rc, ref, t = batch
    assert rules.preview(rc, released_at=t)["eligible_bytes"] == 3
    current = storage.ref(ref.uri)
    provider, _ = resolve_provider(ref)
    delete = provider.delete_version

    def race(pinned, **kwargs):
        current.put(b"abc")  # identical bytes, different owner/version
        delete(pinned, **kwargs)

    monkeypatch.setattr(provider, "delete_version", race)

    def remove():
        return rules.cleanup(rc, confirm=True, released_at=t)["destinations"][0]

    assert remove()["status"] == "incomplete"
    assert current.stat().version != ref.version
    assert remove()["reason"] == "object changed"
    assert current.stat().size == 3
    storage.ref(rc.destination("handoff").manifest_uri).put(b"replacement")
    assert remove()["reason"] == "manifest changed"


def test_ambiguous_or_failed_never_authorizes_deletion(batch, monkeypatch):
    rules, rc, ref, t = batch
    dest, other, report = rc.destinations

    def check(status, **kwargs):
        value = replace(rc, destinations=(status, other, report), **kwargs)
        return rules.cleanup(value, confirm=True, released_at=t)["destinations"][0]["reason"]

    assert check(dest, compute_status="failed").startswith("unsuccessful")
    assert check(dest, created_at="bad") == "unknown publication time"
    assert check(dest, created_at="2026-01-01") == "unknown publication time"
    assert check(dest, attempt_id="../x") == "invalid run or attempt"
    for fields, reason in [
        (dict(status="partial"), "incomplete delivery"),
        (dict(retention_profile="other"), "no matching expiry policy"),
        (dict(target_uri="memory://unowned"), "ambiguous ownership"),
        (dict(exclusive=False), "ambiguous ownership"),
        (dict(manifest_version="null"), "unverified manifest"),
        (dict(manifest_sha256="wrong"), "manifest does not match receipt"),
        (dict(files=(replace(dest.files[0], version=None),)), "unverified object identity"),
        (dict(files=(replace(dest.files[0], path="../input"),)), "ambiguous object"),
        (dict(files=(replace(dest.files[0], size=9),)), "manifest does not match receipt"),
    ]:
        assert check(replace(dest, **fields)) == reason
    failed = replace(rc, destinations=(dest, other, replace(report, status="failed")))
    assert rules.preview(failed, released_at=t)["eligible_bytes"] == 0
    provider, _ = resolve_provider(ref)
    monkeypatch.setattr(provider, "supports_version_delete", lambda p: False)
    assert check(dest) == "no conditional deletion"
    assert ref.stat().size == 3
    with pytest.raises(ValueError):
        rules.preview(rc, now=float("inf"))
    with pytest.raises(ValueError):
        rules.preview(rc, holds=[""])


def test_unversioned_and_unsupported(tmp_path):
    rules = storage.RetentionProfile("dev", {"tmp": (tmp_path / "stage", 0)})
    source = tmp_path / "out"
    source.mkdir()
    (source / "input").write_text("remain")
    rc = storage.publish_outputs(source, [rules.output("tmp")])
    assert rules.cleanup(rc, terminal_at=0, confirm=True)["deleted_bytes"] == 0
    assert (source / "input").is_file()
    ref = storage.resolve_published_artifact(rc, "tmp", "input")
    provider, _ = resolve_provider(ref)
    with pytest.raises(storage.StorageUnsupportedError):
        provider.delete_version(ref)
    for classes in (
        {},
        {"x": ("memory://a/", -1)},
        {"a": ("memory://b", 2), "b": ("memory://b", None)},
    ):
        with pytest.raises(ValueError):
            storage.RetentionProfile("bad", classes)


def test_resumable_cleanup(batch, monkeypatch):
    rules, rc, ref, t = batch
    provider, _ = resolve_provider(ref)
    orig = provider.delete_version

    def interrupt(f, **kw):
        if f.uri.endswith("json"):
            raise OSError()
        orig(f, **kw)

    monkeypatch.setattr(provider, "delete_version", interrupt)
    result = rules.cleanup(rc, terminal_at=t, confirm=True)
    assert result["deleted_bytes"] == 3 and result["destinations"][0]["status"] == "incomplete"
    monkeypatch.setattr(provider, "delete_version", orig)
    assert rules.cleanup(rc, terminal_at=t, confirm=True)["destinations"][0]["status"] == "deleted"


def test_provider_deletion_guards():
    transport = Mock(return_value=HttpResponse(status=204, headers={}, body=b""))
    for provider, scheme, query in (
        (GCSProvider(transport=transport), "gs", "?ifGenerationMatch=789"),
        (S3CompatibleProvider(transport=transport), "s3", "?versionId=789"),
    ):
        profile = storage.profile("test", scheme, anonymous=True)
        ref = storage.ref(f"{scheme}://bucket/key", version="789")
        for version in (None, "null"):
            with pytest.raises(storage.StorageUnsupportedError):
                provider.delete_version(replace(ref, version=version), profile=profile)
        with pytest.raises(storage.StorageUnsupportedError):
            provider.delete_version(ref, profile=replace(profile, endpoint="https://other.example"))
        provider.delete_version(ref, profile=profile)
        args = transport.call_args.args
        assert args[0] == "DELETE" and args[1].endswith(query)
    assert transport.call_count == 2
    transport.return_value = HttpResponse(status=412, headers={}, body=b"")
    with pytest.raises(storage.StorageConflictError):
        provider.delete_version(ref, profile=profile)


def test_committed_handoff_through_worker_bootstrap(batch, tmp_path, monkeypatch):
    from runplz import bootstrap
    from runplz.storage.volumes import ResolvedVolume

    _, _, ref, _ = batch
    provider, _ = resolve_provider(ref)
    transfer = Mock(wraps=provider.materialize)
    monkeypatch.setattr(provider, "materialize", transfer)
    script = tmp_path / "handoff.py"
    target = tmp_path / "input"
    cache = tmp_path / "cache"
    script.write_text(f"""from runplz import App, Image
from pathlib import Path
app=App("read")
@app.function(image=Image.from_registry("python"))
def consume():
    path=Path({str(target)!r})
    assert path.read_bytes()==b"abc"
    path.write_bytes(b"container-only change")
""")
    vol = ResolvedVolume(str(target), ref, "ro", "stage", "readonly", lifetime="cache")
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(script))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "consume")
    monkeypatch.setenv("RUNPLZ_INPUT_CACHE", str(cache))
    monkeypatch.setenv("RUNPLZ_VOLUMES", json.dumps([vol.to_dict()]))
    for i in range(3):
        if i == 2:
            (cache / ref.digest.split(":")[1]).write_bytes(b"corrupted")
        output = tmp_path / f"call-{i}"
        monkeypatch.setenv("RUNPLZ_OUT", str(output))
        bootstrap.main()
        counts = json.loads((output / ".runplz/cache.json").read_text())
        assert counts["hits"] == int(i == 1)
        assert transfer.call_count == (2 if i == 2 else 1)


def test_selective_collection_requires_recorded_version(batch, tmp_path):
    _, receipt, ref, _ = batch
    # A replacement with identical bytes still has a different generation.
    new = storage.ref(ref.uri).put(b"abc", overwrite=True)
    assert new.version != ref.version and new.digest == ref.digest
    with pytest.raises(storage.StorageConflictError, match="Version mismatch"):
        storage.collect_from_receipt(receipt, "handoff", tmp_path / "collected", include=("file",))
    assert not (tmp_path / "collected/file").exists()
