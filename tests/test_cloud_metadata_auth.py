"""Tests for cloud IAM metadata-server authentication (EC2 IMDSv2/v1, ECS, GCE) (#232)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from runplz import storage
from runplz.storage import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    StoragePermissionError,
    clear_metadata_credential_cache,
)
from runplz.storage import object_store as obj_mod


def _iso_in(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clear_aws_env(monkeypatch) -> None:
    for var in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)


def _clear_gcs_env(monkeypatch) -> None:
    for var in ("GCS_ACCESS_TOKEN", "GOOGLE_OAUTH_ACCESS_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def test_s3_ec2_imdsv2_signs_requests_caches_and_refreshes(monkeypatch):
    _clear_aws_env(monkeypatch)
    meta_calls: list[tuple[str, str, dict[str, str]]] = []
    s3_calls: list[dict[str, str]] = []
    cred_version = {"n": 0}

    def fake_meta(method, url, headers, body, timeout):
        meta_calls.append((method, url, dict(headers)))
        if url.endswith("/latest/api/token"):
            assert method == "PUT"
            assert headers.get("X-aws-ec2-metadata-token-ttl-seconds") == "21600"
            return HttpResponse(200, {}, b"imds-v2-tok")
        if url.endswith("/iam/security-credentials/"):
            assert headers.get("X-aws-ec2-metadata-token") == "imds-v2-tok"
            return HttpResponse(200, {}, b"worker-role\n")
        if url.endswith("/iam/security-credentials/worker-role"):
            assert headers.get("X-aws-ec2-metadata-token") == "imds-v2-tok"
            cred_version["n"] += 1
            n = cred_version["n"]
            payload = {
                "AccessKeyId": f"AKIAIMDS{n}",
                "SecretAccessKey": f"secret-{n}",
                "Token": f"session-tok-{n}",
                "Expiration": _iso_in(3600),
            }
            return HttpResponse(200, {}, json.dumps(payload).encode("utf-8"))
        return HttpResponse(404, {}, b"not found")

    def fake_s3(method, url, headers, body, timeout):
        s3_calls.append(dict(headers))
        return HttpResponse(200, {"content-length": "4", "etag": '"abc"'}, b"")

    prov = S3CompatibleProvider(transport=fake_s3, metadata_transport=fake_meta)
    ref = storage.ref("s3://my-bucket/data.bin")

    # 1st call fetches via IMDSv2 (PUT token + GET role + GET creds = 3 metadata calls)
    prov.stat(ref)
    assert len(meta_calls) == 3
    assert "AKIAIMDS1" in s3_calls[-1]["Authorization"]
    assert s3_calls[-1]["x-amz-security-token"] == "session-tok-1"

    # 2nd call hits TTL cache (no new metadata calls)
    prov.stat(ref)
    assert len(meta_calls) == 3

    # Clearing cache forces fresh fetch
    clear_metadata_credential_cache()
    prov.stat(ref)
    assert len(meta_calls) == 6
    assert "AKIAIMDS2" in s3_calls[-1]["Authorization"]


def test_s3_ec2_imdsv1_fallback_when_token_endpoint_returns_403(monkeypatch):
    _clear_aws_env(monkeypatch)
    seen_headers: list[dict[str, str]] = []

    def fake_meta(method, url, headers, body, timeout):
        if url.endswith("/latest/api/token"):
            return HttpResponse(403, {}, b"disabled")
        seen_headers.append(dict(headers))
        if url.endswith("/iam/security-credentials/"):
            return HttpResponse(200, {}, b"legacy-role\n")
        return HttpResponse(
            200,
            {},
            json.dumps(
                {
                    "AccessKeyId": "AKIAV1",
                    "SecretAccessKey": "secret-v1",
                    "Token": "tok-v1",
                    "Expiration": _iso_in(1800),
                }
            ).encode("utf-8"),
        )

    s3_headers: list[dict[str, str]] = []

    def fake_s3(method, url, headers, body, timeout):
        s3_headers.append(dict(headers))
        return HttpResponse(200, {"content-length": "1"}, b"")

    prov = S3CompatibleProvider(transport=fake_s3, metadata_transport=fake_meta)
    prov.stat(storage.ref("s3://bucket/obj"))
    assert all("X-aws-ec2-metadata-token" not in h for h in seen_headers)
    assert "AKIAV1" in s3_headers[0]["Authorization"]


def test_s3_ecs_container_credentials_relative_and_full_uri(monkeypatch):
    _clear_aws_env(monkeypatch)
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/abc")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "Bearer ecs-auth")

    meta_urls: list[tuple[str, dict[str, str]]] = []

    def fake_meta(method, url, headers, body, timeout):
        meta_urls.append((url, dict(headers)))
        return HttpResponse(
            200,
            {},
            json.dumps(
                {
                    "AccessKeyId": "AKIAECS",
                    "SecretAccessKey": "secret-ecs",
                    "Token": "tok-ecs",
                    "Expiration": _iso_in(1800),
                }
            ).encode("utf-8"),
        )

    s3_headers: list[dict[str, str]] = []

    def fake_s3(method, url, headers, body, timeout):
        s3_headers.append(dict(headers))
        return HttpResponse(200, {"content-length": "2"}, b"")

    prov = S3CompatibleProvider(transport=fake_s3, metadata_transport=fake_meta)
    prov.stat(storage.ref("s3://bucket/obj"))
    assert meta_urls[0][0] == "http://169.254.170.2/v2/credentials/abc"
    assert meta_urls[0][1]["Authorization"] == "Bearer ecs-auth"
    assert "AKIAECS" in s3_headers[0]["Authorization"]

    # Unsafe non-loopback HTTP full URI is rejected cleanly -> StoragePermissionError
    clear_metadata_credential_cache()
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://evil.example.com/creds")
    with pytest.raises(StoragePermissionError, match="AWS IAM metadata"):
        prov.stat(storage.ref("s3://bucket/obj"))

    # Loopback full URI is allowed
    clear_metadata_credential_cache()
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://127.0.0.1:8080/creds")
    prov.stat(storage.ref("s3://bucket/obj"))
    assert meta_urls[-1][0] == "http://127.0.0.1:8080/creds"


def test_s3_metadata_precedence_and_strict_failure_semantics(monkeypatch):
    _clear_aws_env(monkeypatch)
    # 1. Static env vars win over metadata without touching metadata transport
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIASTATIC")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-static")
    meta_called = {"n": 0}

    def fail_if_called(method, url, headers, body, timeout):
        meta_called["n"] += 1
        raise AssertionError("metadata should not be called when static env vars exist")

    s3_headers: list[dict[str, str]] = []

    def fake_s3(method, url, headers, body, timeout):
        s3_headers.append(dict(headers))
        return HttpResponse(200, {"content-length": "1"}, b"")

    prov = S3CompatibleProvider(transport=fake_s3, metadata_transport=fail_if_called)
    prov.stat(storage.ref("s3://bucket/obj"))
    assert meta_called["n"] == 0
    assert "AKIASTATIC" in s3_headers[0]["Authorization"]

    # 2. R2 / custom env prefix never probe AWS EC2 metadata
    _clear_aws_env(monkeypatch)
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)
    r2_prov = S3CompatibleProvider(
        name="r2", schemes=("r2",), transport=fake_s3, metadata_transport=fail_if_called
    )
    with pytest.raises(StoragePermissionError, match="R2_ACCESS_KEY_ID"):
        r2_prov.stat(
            storage.ref("r2://bucket/obj"),
            profile=storage.profile("r2-p", "r2", account_id="acct1"),
        )
    assert meta_called["n"] == 0

    # 3. Metadata failures raise StoragePermissionError (never silent anonymous downgrade)
    def broken_meta(method, url, headers, body, timeout):
        raise storage.StorageTransientError("metadata unreachable")

    prov_fail = S3CompatibleProvider(transport=fake_s3, metadata_transport=broken_meta)
    with pytest.raises(StoragePermissionError, match="AWS IAM metadata"):
        prov_fail.stat(storage.ref("s3://bucket/obj"))

    # 4. Empty role list or 500 on IMDS token -> StoragePermissionError
    prov_500 = S3CompatibleProvider(
        transport=fake_s3,
        metadata_transport=lambda m, u, h, b, t: HttpResponse(500, {}, b"err"),
    )
    with pytest.raises(StoragePermissionError):
        prov_500.stat(storage.ref("s3://bucket/obj"))

    def empty_roles(method, url, headers, body, timeout):
        if url.endswith("/latest/api/token"):
            return HttpResponse(200, {}, b"tok")
        return HttpResponse(200, {}, b"\n")

    prov_norole = S3CompatibleProvider(transport=fake_s3, metadata_transport=empty_roles)
    with pytest.raises(StoragePermissionError):
        prov_norole.stat(storage.ref("s3://bucket/obj"))


def test_gcs_gce_metadata_token_caching_refresh_and_failures(monkeypatch):
    _clear_gcs_env(monkeypatch)
    meta_calls: list[tuple[str, dict[str, str]]] = []
    gcs_headers: list[dict[str, str]] = []
    tok_seq = {"n": 0}

    def fake_meta(method, url, headers, body, timeout):
        meta_calls.append((url, dict(headers)))
        assert headers.get("Metadata-Flavor") == "Google"
        tok_seq["n"] += 1
        return HttpResponse(
            200,
            {},
            json.dumps({"access_token": f"gce-token-{tok_seq['n']}", "expires_in": 3600}).encode(
                "utf-8"
            ),
        )

    def fake_gcs(method, url, headers, body, timeout):
        gcs_headers.append(dict(headers))
        return HttpResponse(200, {}, json.dumps({"size": "7", "generation": "1"}).encode("utf-8"))

    prov = GCSProvider(transport=fake_gcs, metadata_transport=fake_meta)
    ref = storage.ref("gs://my-bucket/file.bin")

    # 1st call fetches token from GCE metadata server
    info = prov.stat(ref)
    assert info.size == 7
    assert len(meta_calls) == 1
    assert gcs_headers[-1]["Authorization"] == "Bearer gce-token-1"

    # 2nd call uses cache
    prov.stat(ref)
    assert len(meta_calls) == 1

    # Cache invalidation refreshes token
    clear_metadata_credential_cache()
    prov.stat(ref)
    assert len(meta_calls) == 2
    assert gcs_headers[-1]["Authorization"] == "Bearer gce-token-2"

    # Metadata failure raises StoragePermissionError (never silent anonymous downgrade)
    clear_metadata_credential_cache()
    prov_fail = GCSProvider(
        transport=fake_gcs,
        metadata_transport=lambda m, u, h, b, t: HttpResponse(404, {}, b"no metadata"),
    )
    with pytest.raises(StoragePermissionError, match="GCE metadata"):
        prov_fail.stat(ref)

    # Custom credentials_env_prefix does not fall back to default GCE metadata
    called = {"n": 0}
    prov_custom = GCSProvider(
        transport=fake_gcs,
        metadata_transport=lambda m, u, h, b, t: (
            called.__setitem__("n", called["n"] + 1),
            HttpResponse(200, {}, b"{}"),
        )[1],
    )
    with pytest.raises(StoragePermissionError):
        prov_custom.stat(
            ref,
            profile=storage.profile("custom-gcs", "gs", credentials_env_prefix="CUSTOM_GCS_"),
        )
    assert called["n"] == 0


def test_expiry_and_uri_helpers():
    assert obj_mod._is_safe_ecs_full_uri("https://creds.internal/tok") is True
    assert obj_mod._is_safe_ecs_full_uri("ftp://127.0.0.1/tok") is False
    assert obj_mod._parse_iso_expiry(None) > 0
    assert obj_mod._parse_iso_expiry("not-a-timestamp") > 0
    assert obj_mod._parse_iso_expiry("2000-01-01T00:00:00Z") > 0
