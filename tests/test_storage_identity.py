"""Bind cache hits, publication, and expiry to the effective destination."""

import time
from urllib.parse import urlsplit

import pytest

from runplz import storage
from runplz.storage.https import InputCache
from runplz.storage.object_store import HttpResponse, S3CompatibleProvider


@pytest.fixture
def service(monkeypatch):
    calls = []

    def transport(method, url, headers, body, timeout):
        host = urlsplit(url).hostname
        calls.append((method, host))
        if url.endswith("/input"):
            data = b"A" if host == "a.invalid" else b"B"
            return HttpResponse(200, {"Content-Length": "1"}, data if method == "GET" else b"")
        if host == "a.invalid":
            return HttpResponse(503, {}, b"")
        if method == "HEAD":
            return HttpResponse(404, {}, b"")
        assert method == "PUT"
        return HttpResponse(200, {"x-amz-version-id": "version", "ETag": "ok"}, b"")

    ref = storage.ref("s3://bucket/out")
    original, _ = storage.resolve_provider(ref)
    provider = S3CompatibleProvider(transport=transport)
    monkeypatch.setattr(
        "runplz.storage.object_store._resolve_s3_credentials", lambda *a, **kw: None
    )
    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_ENDPOINT_URL",
        "R2_ENDPOINT_URL",
        "CLOUDFLARE_ACCOUNT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    storage.register_provider(provider, replace=True)
    try:
        yield calls
    finally:
        storage.register_provider(original, replace=True)


@pytest.mark.parametrize("variable", ["AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
def test_endpoint_binds_cache_hits_and_retries(tmp_path, service, monkeypatch, variable):
    monkeypatch.setenv(variable, "https://a.invalid")
    cache = InputCache(tmp_path / "cache")
    ref = storage.ref("s3://bucket/input")
    hit = cache.fetch(ref)
    assert hit.path.read_bytes() == b"A"
    assert hit.cache_key == cache.cache_key_for(ref)
    out = tmp_path / "out"
    out.mkdir()
    (out / "value").write_text("data")
    dest = storage.OutputDestination("publish", storage.ref("s3://bucket/outputs/"))
    receipt = storage.publish_outputs(out, [dest])
    assert not receipt.delivery_ok
    service.clear()
    monkeypatch.setenv(variable, "https://b.invalid")
    with pytest.raises(storage.StorageConflictError):
        storage.resume_publication(receipt, [dest], out_dir=out)
    with pytest.raises(storage.StorageNotFoundError):
        cache.fetch(ref, offline=True)
    assert not service
    assert cache.fetch(ref).path.read_bytes() == b"B"
    monkeypatch.setenv(variable, "https://A.invalid:443/")
    assert cache.fetch(ref, offline=True).path.read_bytes() == b"A"
    assert "a.invalid" not in receipt.to_dict()["destinations"][0]["profile_identity"]


@pytest.mark.parametrize(
    "scheme,var",
    [("r2", "R2_ACCOUNT_ID"), ("r2", "R2_ENDPOINT_URL"), ("b2", "B2_REGION"), ("s3", "AWS_REGION")],
)
def test_service_change_partitions_cache(tmp_path, service, monkeypatch, scheme, var):
    cache = InputCache(tmp_path)
    ref = storage.ref(scheme + "://bucket/input")
    monkeypatch.setenv(var, "https://a.invalid" if var.endswith("URL") else "a")
    first = cache.cache_key_for(ref)
    monkeypatch.setenv(var, "https://b.invalid" if var.endswith("URL") else "b")
    assert cache.cache_key_for(ref) != first


@pytest.mark.parametrize("variable", ["AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
def test_custom_endpoint_never_authorizes_expiry(tmp_path, service, monkeypatch, variable):
    monkeypatch.setenv(variable, "https://custom.invalid")
    rules = storage.RetentionProfile("job", {"tmp": ("s3://bucket/tmp", 0)})
    (tmp_path / "payload").write_text("data")
    rc = storage.publish_outputs(tmp_path, [rules.output("tmp")])
    assert rc.delivery_ok
    service.clear()
    assert not rules.preview(rc, released_at=time.time())["destinations"][0]["eligible"]
    provider, _ = storage.resolve_provider(storage.ref("s3://bucket/input"))
    with pytest.raises(storage.StorageUnsupportedError):
        provider.delete_version(storage.ref("s3://bucket/input", version="v1"))
    monkeypatch.delenv(variable)
    assert provider.supports_version_delete()
    assert not rules.preview(rc, released_at=time.time())["destinations"][0]["eligible"]
    assert not service


def test_case_aliases_use_destination_filesystem(tmp_path):
    out = tmp_path / "source"
    out.mkdir()
    (out / "value").write_text("one")
    specs = [
        storage.OutputDestination(
            folder, storage.ref(tmp_path / folder), isolate_runs=False, conflict_policy="overwrite"
        )
        for folder in ("Results", "results")
    ]
    if (tmp_path / "SOURCE").exists():
        with pytest.raises(storage.StorageConfigError, match="manifest"):
            storage.publish_outputs(out, specs)
        assert not (tmp_path / "results").exists()
    else:
        receipt = storage.publish_outputs(out, specs)
        assert receipt.delivery_ok
        assert storage.resume_publication(receipt, specs) == receipt
