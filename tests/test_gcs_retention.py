"""Preflight reads policy metadata only for eligible destinations."""

import json
from unittest.mock import patch

import pytest

from runplz import App, GcpConfig, Image, inventory, storage
from runplz.storage.object_store import GCSProvider, HttpResponse, gcs_soft_delete_seconds
from runplz.storage.planning import plan_transfers, preflight_plan

PARTS = "RUNPLZ_GCS_COMPOSITE_PARTS"
POLICY = {"softDeletePolicy": {"retentionDurationSeconds": "604800"}}
OUTPUTS = (
    storage.output("gs://scratch/private/", name="one"),
    storage.output("gs://scratch/other/", name="two"),
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (POLICY, 604800),
        ({"soft_delete_policy": {"retention_duration_seconds": 0}}, 0),
        ({"softDeletePolicy": {"retentionDurationSeconds": "0"}}, 0),
        ({"softDeletePolicy": {"retentionDurationSeconds": False}}, None),
        ({"softDeletePolicy": {"retentionDurationSeconds": -1}}, None),
        ({"softDeletePolicy": {"retentionDurationSeconds": "bad"}}, None),
        ({"softDeletePolicy": None}, None),
        ({}, None),
    ],
)
def test_inventory(raw, expected):
    scope = inventory.Scope("gcp", "p", "us-east1", ("us-east1-b",))
    row = dict(name="scratch", locationType="region", location="US-EAST1", projectNumber="5", **raw)
    with patch.object(inventory, "_read", side_effect=['{"projectNumber":"5"}', json.dumps(row)]):
        info = inventory.bucket_location(scope, "scratch")
    assert info["soft_delete_retention_seconds"] == expected and info["region"] == "us-east1"
    with patch.object(inventory, "_read", side_effect=OSError):
        assert inventory.bucket_location(scope, "scratch")["soft_delete_retention_seconds"] is None
    assert gcs_soft_delete_seconds([]) is None


@pytest.mark.parametrize(
    "code,payload,hint",
    [
        (200, json.dumps(POLICY), "604800 seconds"),
        (200, "{}", "unknown"),
        (403, "hidden", "unknown"),
        (200, "invalid", "unknown"),
        (200, '{"softDeletePolicy":{"retentionDurationSeconds":"0"}}', None),
    ],
)
def test_advisory(code, payload, hint, monkeypatch):
    monkeypatch.setenv(PARTS, "0")
    app = App("example", gcp_config=GcpConfig(project="p", zone="us-east1-b"))

    @app.function(image=Image.from_registry("python"), outputs=OUTPUTS, env={PARTS: "4"})
    def upload():
        pass

    with patch.object(
        GCSProvider, "_request", return_value=HttpResponse(code, {}, payload.encode())
    ) as get:
        assert not upload.plan("gcp")["checks"]
        assert not get.called
        with patch("shutil.which", return_value="/bin/gcloud"):
            report = upload.plan("gcp", preflight=True)
        assert report["ok"]
        get.assert_called_once()
        method, url = get.call_args.args
        assert method == "GET" and url.endswith("/storage/v1/b/scratch?fields=softDeletePolicy")
        warnings = [c for c in report["checks"] if c["status"] == "warning"]
        if hint:
            (warning,) = warnings
            assert hint in warning["detail"] and "charges" in warning["detail"]
            assert PARTS in warning["remedy"]
            assert "private" not in str(warning) and "hidden" not in str(warning)
        else:
            assert not warnings
        monkeypatch.setenv(PARTS, "8")
        with patch("shutil.which", return_value="/bin/gcloud"):
            upload.with_options(env={PARTS: "0"}).plan("gcp", preflight=True)
        get.assert_called_once()


def test_destination_only(monkeypatch):
    monkeypatch.setenv(PARTS, "2")
    refs = storage.ref
    pairs = [
        (refs("gs://source/file"), refs("s3://ignore/key")),
        (refs("gs://source/file"), refs("gs://server/key")),
        (refs("s3://other/key"), refs("gs://target/actual")),
    ]
    plan = plan_transfers("gcp", {}, copy_pairs=pairs)
    with patch.object(GCSProvider, "soft_delete_seconds", return_value=12) as read:
        preflight_plan(plan, check_tools=False, check_metadata=False)
        assert not read.called
        pf = preflight_plan(plan, check_tools=False)
        read.assert_called_once()
        assert read.call_args.args[0].location == "target/actual"
        assert "gcs_soft_delete:target" in str(pf.checks)
        with pytest.raises(ValueError, match="component count"):
            preflight_plan(plan, check_tools=False, composite_parts="bad")
