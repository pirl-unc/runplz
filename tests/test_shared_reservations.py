"""Local-only tests with independent processes, public rate snapshots and no credentials."""

import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from runplz import App, GcpConfig, Image, quota
from runplz.prices import list_prices


def _job():
    app = App(
        "demo",
        gcp_config=GcpConfig(
            project="example", zone="us-east1-b", boot_disk_gb=100, boot_disk_type="pd-balanced"
        ),
    )

    @app.function(image=Image.from_registry("python"), min_gpus=4, gpu="A100")
    def task():
        pass

    return task


def test_snapshot_and_explicit_prices():
    job = _job()
    item = job.plan("gcp", duration_seconds=3600)["candidates"][0]
    assert item["machine"] == "a2-highgpu-4g"
    estimate = item["estimate"]
    assert estimate["rate_source"] == "bundled"
    assert estimate["rate_urls"] and estimate["as_of"]
    assert estimate["hourly_usd"]["accelerators"] == 0
    assert estimate["total_usd"][0] == pytest.approx(14.69354 + 0.000136986 * 100)
    assert job.plan("gcp")["candidates"][0]["estimate"]["total_usd"] is None
    rates = list_prices()
    rates["rates"].clear()
    explicit = job.plan("gcp", prices=rates, duration_seconds=3600)["candidates"][0]["estimate"]
    assert explicit["total_usd"] is None and explicit["rate_source"] == "supplied"
    assert list_prices()["rates"]
    job.app.gcp_config = replace(job.app.gcp_config, zone="us-west1-a")
    assert job.plan("gcp", duration_seconds=60)["candidates"][0]["estimate"]["total_usd"] is None


def test_shared_ledger(tmp_path):
    item = _job().plan("gcp")["candidates"][0]
    data = dict(
        schema_version=1,
        provider="gcp",
        project="example",
        region="us-east1",
        observed_at=time.time(),
        global_quotas={"GPUS_ALL_REGIONS": {"limit": 4, "usage": 0}},
        regional_quotas={
            metric: {"limit": limit, "usage": 0}
            for metric, limit in (("NVIDIA_A100_GPUS", 12), ("INSTANCES", 3), ("SSD_TOTAL_GB", 300))
        },
    )
    path = tmp_path / "ledger.sqlite"
    inputs = tmp_path / "request.json"
    inputs.write_text(json.dumps([dict(item, annotation="sensitive"), data]))
    script = (
        "import json,sys; from runplz.quota import Reservations; "
        "ledger=Reservations(sys.argv[1]); "
        "print(json.dumps(ledger.reserve(*json.load(open(sys.argv[2])))))"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(path), str(inputs)],
            stdout=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        for _ in range(4)
    ]
    results = [json.loads(p.communicate(timeout=30)[0]) for p in processes]
    assert all(p.returncode == 0 for p in processes)
    assert sorted(r["status"] for r in results) == ["exhausted"] * 3 + ["fits"]
    ledger = quota.Reservations(path)
    assert len(ledger.pending()) == 1
    assert "sensitive" not in json.dumps(ledger.pending())
    token = next(iter(ledger.pending()))
    other = dict(item, region="us-east4")
    assert ledger.reserve(other, dict(data, region="us-east4"))["status"] == "exhausted"
    ledger.release(token)
    ledger.release(token)
    assert not ledger.pending()
    assert ledger.reserve(item, dict(data, observed_at=0))["status"] == "unknown"
    assert not ledger.pending()
    assert ledger.reserve(item, data)["status"] == "fits"
