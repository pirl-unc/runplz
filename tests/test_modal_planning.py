"""Offline Modal request pricing and multi-function call summaries."""

import json
from unittest import mock

import pytest

from runplz import Accelerator, App, GcpConfig, Image, cli, storage
from runplz.planning import plan_call, summarize_plans
from runplz.prices import list_prices

KEY = "modal/default/on_demand"


@pytest.fixture
def job():
    app = App("example", gcp_config=GcpConfig(project="p", zone="us-east1-b", boot_disk_gb=20))

    @app.function(image=Image.from_registry("python"))
    def process():
        pass

    return process


@pytest.mark.parametrize(
    "gpu,price",
    [
        (None, 0),
        ("T4", 0.000150),
        ("L4", 0.000206),
        ("A10G", 0.000275),
        ("A10", 0.000275),
        ("L40S", 0.000553),
        ("A100", 0.000608),
        ("A100-40GB", 0.000608),
        ("A100-80GB", 0.000747),
        ("H100", 0.001192),
        ("H100!", 0.001192),
        ("H200", 0.001386),
        ("B200", 0.002081),
    ],
)
def test_modal_request_prices(job, gpu, price):
    fn = job.with_options(min_cpu=1.5, min_memory=2.25, gpu=gpu)
    with mock.patch("subprocess.run", side_effect=AssertionError("unexpected provider call")):
        report = plan_call(fn, "modal", duration_seconds=(60, 120), preflight=True)
    assert report["ok"] and report == json.loads(json.dumps(report, allow_nan=False))
    (candidate,) = report["candidates"]
    assert candidate["region"] is candidate["zone"] is candidate["machine"] is None
    assert candidate["vcpus"] == 3 and candidate["memory_gb"] == 2.25
    assert candidate["gpu_count"] == (0 if gpu is None else 1)
    estimate = candidate["estimate"]
    assert estimate["rate_key"] == KEY and estimate["rate_available"]
    assert estimate["as_of"] == "2026-12-29"
    assert estimate["rate_urls"] == ["https://modal.com/pricing"]
    assert estimate["rate_source"] == "bundled" and not estimate["unknowns"]
    per_second = 1.5 * 0.0000131 + 2.25 * 0.00000222 + price
    assert estimate["allocation_usd"] == pytest.approx([per_second * t for t in (60, 120)])
    assert report["summary"]["total_usd"] == estimate["total_usd"] == estimate["allocation_usd"]


def test_modal_defaults_and_worker_resolution(job):
    plan = job.plan("modal", duration_seconds=1.2)
    candidate = plan["candidates"][0]
    assert candidate["vcpus"] == 0.25 and candidate["memory_gb"] == 0.125
    assert candidate["estimate"]["billable_seconds"] == [2, 2]
    assert plan["summary"]["total_usd"] == pytest.approx([2 * 0.125 * (0.0000131 + 0.00000222)] * 2)
    sized = job.with_options(min_gpu_memory=60, min_gpus=2, min_memory=1.0009).plan("modal")
    (item,) = sized["candidates"]
    assert (item["gpu"], item["gpu_count"], item["memory_gb"]) == ("A100-80GB", 2, 1025 / 1024)
    assert item["estimate"]["rate_available"] and sized["summary"]["wall_seconds"] is None
    assert sized["summary"]["total_usd"] is None
    typed = job.with_options(accelerator=Accelerator(count=2)).plan("modal", duration_seconds=1)
    assert [f"{c['gpu']}:{c['gpu_count']}" for c in typed["candidates"]] == typed["worker"][
        "placement"
    ]
    assert typed["summary"]["total_usd"] is not None
    invalid = job.with_options(gpu="L4", min_gpu_memory=80).plan("modal", duration_seconds=1)
    assert not invalid["ok"] and invalid["summary"]["allocation_usd"] is None
    with pytest.raises(ValueError, match="GPU count"):
        job.with_options(gpu="H100:0").worker_plan("modal")
    assert not job.with_options(gpu="H100:0").plan("modal")["ok"]


def test_custom_modal_rates_and_fallback_bounds(job):
    card = list_prices()
    rates = card["rates"][KEY]
    copied = job.plan("modal", prices=card)["candidates"][0]["estimate"]
    assert copied["as_of"] == rates["as_of"] == "2026-12-29"
    rates.update(
        as_of="2026-12-27",
        vcpu_second=1,
        memory_gib_second=2,
        startup_seconds=2,
        minimum_seconds=10,
        rounding_seconds=5,
    )
    rates["gpu_second"].update(L4=3, H100=8)
    assert list_prices()["rates"][KEY]["gpu_second"]["L4"] == 0.000206
    fn = job.with_options(gpu=["H100!", "L4:2"], min_cpu=0.5, min_memory=1)
    plan = fn.plan("modal", prices=card, duration_seconds=(1, 9), n_shards=5, max_concurrency=2)
    first, second = plan["candidates"]
    assert (first["gpu"], second["gpu"], second["gpu_count"]) == ("H100", "L4", 2)
    estimate = first["estimate"]
    assert estimate["as_of"] == "2026-12-27" and estimate["rate_source"] == "supplied"
    assert estimate["rate_urls"] == [] and estimate["billable_seconds"] == [10, 15]
    assert estimate["total_usd"] == [110, 165]
    assert second["estimate"]["total_usd"] == [90, 135]
    assert plan["summary"]["allocation_usd"] == plan["summary"]["total_usd"] == [450, 825]
    assert plan["summary"]["batches"] == 3
    assert plan["summary"]["wall_seconds"] == [3, 27]

    del rates["gpu_second"]["L4"]
    partial = fn.plan("modal", prices=card, duration_seconds=5)
    assert partial["candidates"][0]["estimate"]["allocation_usd"] == [110, 110]
    assert not partial["candidates"][1]["estimate"]["rate_available"]
    assert partial["summary"]["total_usd"] is None
    rates["vcpu_second"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        fn.plan("modal", prices=card, duration_seconds=1)
    rates.update(vcpu_second=1, as_of="not-a-date")
    with pytest.raises(ValueError, match="isoformat"):
        fn.plan("modal", prices=card)


def test_sequential_and_parallel_waves(job):
    gpu = job.with_options(gpu="L4")
    cpu = job.plan("modal", n_shards=33, duration_seconds=(2, 5))
    assert cpu["summary"]["max_concurrency"] == 32
    assert cpu["summary"]["wall_seconds"] == [4, 10]
    first = gpu.plan("modal", n_shards=5, max_concurrency=3, duration_seconds=(5, 9))
    last = gpu.plan("gcp", n_shards=2, max_concurrency=8, duration_seconds=(6, 8))
    assert last["summary"]["batches"] == 1
    combined = summarize_plans([first, (cpu, last)])
    assert combined["ok"] and combined["n_waves"] == 2 and combined["n_shards"] == 40
    assert combined["wall_seconds"] == [16, 28]
    assert summarize_plans([first, cpu, last])["wall_seconds"] == [20, 36]
    expected = [
        sum(
            n * p["candidates"][0]["estimate"]["total_usd"][i]
            for n, p in [(5, first), (33, cpu), (2, last)]
        )
        for i in (0, 1)
    ]
    assert combined["total_usd"] == combined["allocation_usd"] == pytest.approx(expected)
    assert combined["transfer_usd"] == [0, 0]


def test_partial_costs_and_durations_remain_unknown(job):
    stage = job.with_options(volumes={"/data": storage.volume("s3://in/data", mode="stage")})
    part = stage.plan("modal", duration_seconds=5, n_shards=3, size_estimates={"/data": 1024})
    assert part["transfers"][0]["cost_class"] == "unknown"
    full = job.plan("modal", duration_seconds=1)
    summary = summarize_plans([part, full])
    assert summary["wall_seconds"] == [6, 6] and summary["allocation_usd"] is not None
    assert summary["transfer_usd"] is summary["total_usd"] is None
    unknown = job.with_options(gpu="UNKNOWN").plan("modal", duration_seconds=3)
    assert not unknown["candidates"][0]["estimate"]["rate_available"]
    assert summarize_plans([[full, unknown]])["allocation_usd"] is None
    assert summarize_plans([full, job.plan("modal")])["wall_seconds"] is None
    assert not summarize_plans([full, job.plan("modal", worker_lifetime_seconds=1)])["ok"]


@pytest.mark.parametrize("key", ["n_shards", "max_concurrency"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_sharding(job, key, bad):
    with pytest.raises(ValueError, match=key):
        job.plan("modal", **{key: bad})


@pytest.mark.parametrize("waves", [[], [[]]])
def test_empty_waves(waves):
    with pytest.raises(ValueError, match="wave"):
        summarize_plans(waves)


def test_plan_cli_shards(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text("""from runplz import App, Image
app = App("test")
@app.function(image=Image.from_registry("python"), gpu="L4")
def job(): pass
""")
    args = [
        "plan",
        "modal",
        str(script),
        "--n-shards",
        "7",
        "--max-concurrency",
        "3",
        "--duration-seconds",
        "2",
        "4",
    ]
    assert cli.main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["wall_seconds"] == [6, 12]
    assert cli.main(args) == 0
    assert "wall seconds [6.0, 12.0]" in capsys.readouterr().out
