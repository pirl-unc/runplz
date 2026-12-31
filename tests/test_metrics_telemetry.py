"""Unit tests for unified resource telemetry across backends (#259)."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import App, Image, SlurmConfig, bootstrap, runs
from runplz.backends import cloudflare_runs, colab, modal_runs, registry, slurm
from runplz.metrics import (
    clear_run_metrics,
    format_metrics_summary,
    merge_metrics,
    normalize_metrics,
    parse_slurm_duration_seconds,
    parse_slurm_size_mb,
    probe_gpu_peak_vram_mb,
    read_receipt_metrics,
    read_run_metrics,
    rusage_maxrss_to_mb,
    update_receipt_metrics,
    write_run_metrics,
)


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_rusage_and_slurm_size_and_duration_parsers():
    # Linux KiB vs macOS bytes
    assert rusage_maxrss_to_mb(1024 * 512, platform="linux") == 512.0
    assert rusage_maxrss_to_mb(1024 * 1024 * 256, platform="darwin") == 256.0
    assert rusage_maxrss_to_mb(-10, platform="linux") == 0.0

    # Slurm size units (K, M, G, T, Ki/Mi/Gi/Ti, ReqMem c/n suffixes, bare bytes, blanks)
    assert parse_slurm_size_mb("4096K") == 4.0
    assert parse_slurm_size_mb("512M") == 512.0
    assert parse_slurm_size_mb("2.5G") == 2560.0
    assert parse_slurm_size_mb("1T") == 1048576.0
    assert parse_slurm_size_mb("1024Ki") == 1.0
    assert parse_slurm_size_mb("512Mc") == 512.0
    assert parse_slurm_size_mb("16Gn") == 16384.0
    assert parse_slurm_size_mb("1048576") == 1.0
    assert parse_slurm_size_mb("0") == 0.0
    assert parse_slurm_size_mb("") is None
    assert parse_slurm_size_mb("  ") is None
    assert parse_slurm_size_mb("N/A") is None
    assert parse_slurm_size_mb("bogus") is None

    # Slurm durations
    assert parse_slurm_duration_seconds("42") == 42.0
    assert parse_slurm_duration_seconds("01:02.500") == 62.5
    assert parse_slurm_duration_seconds("01:02:03") == 3723.0
    assert parse_slurm_duration_seconds("2-01:00:00") == 176400.0
    assert parse_slurm_duration_seconds("") is None
    assert parse_slurm_duration_seconds("INVALID") is None
    assert parse_slurm_duration_seconds("1:2:3:4") is None


def test_parse_sacct_output_multistep_oom_and_units():
    # Multi-step COMPLETED job: MaxRSS lives on .batch and .0 steps; max wins.
    stdout = (
        "12345|COMPLETED|0:0|45||00:02:30|4|16Gn|node-07\n"
        "12345.batch|COMPLETED|0:0|45|204800K|00:00:10|4||node-07\n"
        "12345.0|COMPLETED|0:0|44|3.5G|00:02:20|4||node-07\n"
        "12345.extern|COMPLETED|0:0|45|1024K|00:00:00|4||node-07\n"
    )
    acct = slurm.parse_sacct_output(stdout, job_id="12345")
    assert acct.state == "COMPLETED"
    assert acct.exit_code == 0
    assert acct.elapsed_seconds == 45.0
    assert acct.max_rss_mb == 3584.0
    assert acct.cpu_total_seconds == 150.0
    assert acct.alloc_cpus == 4
    assert acct.req_mem == "16Gn"
    assert acct.node == "node-07"
    m = acct.to_metrics()
    assert m["max_rss_mb"] == 3584.0
    assert m["max_rss_gb"] == 3.5
    assert m["slurm_state"] == "COMPLETED"

    # Step-level OUT_OF_MEMORY promotes parent FAILED state and preserves MaxRSS.
    oom_out = (
        "99901|FAILED|0:9|12||00:00:11|2|512M|node-02\n"
        "99901.batch|OUT_OF_MEMORY|0:9|12|518M|00:00:11|2||node-02\n"
    )
    oom_acct = slurm.parse_sacct_output(oom_out, job_id="99901")
    assert oom_acct.state == "OUT_OF_MEMORY"
    assert oom_acct.max_rss_mb == 518.0
    assert oom_acct.req_mem == "512M"

    # Terabyte unit and missing optional fields.
    tb_out = "777|COMPLETED|0:0|10|||badcpu||\n777.batch|COMPLETED|0:0|10|1.5T|00:00:05|||\n"
    tb_acct = slurm.parse_sacct_output(tb_out, job_id="777")
    assert tb_acct.max_rss_mb == 1572864.0
    assert tb_acct.alloc_cpus is None
    assert tb_acct.cpu_total_seconds == 5.0

    # Empty / legacy 2-column rows still parse cleanly.
    assert slurm.parse_sacct_output("").state == "UNKNOWN"
    legacy = slurm.parse_sacct_output("TIMEOUT|0:15\n")
    assert legacy.state == "TIMEOUT" and legacy.exit_code == 143


def test_metrics_merge_probe_vram_and_summary(tmp_path):
    # normalize_metrics derives max_rss_mb <-> max_rss_gb symmetrically.
    assert normalize_metrics({"max_rss_gb": 2.0})["max_rss_mb"] == 2048.0
    assert normalize_metrics({"max_rss_mb": 1024.0})["max_rss_gb"] == 1.0

    # merge_metrics retains the higher max_rss_mb & peak_vram_mb across layers.
    merged = merge_metrics(
        {"elapsed_seconds": 10.0, "max_rss_mb": 600.0, "backend_state": "succeeded"},
        {"elapsed_seconds": 9.5, "max_rss_mb": 400.0, "peak_vram_mb": 2048.0},
        {"slurm_state": "COMPLETED", "req_mem": "4G", "alloc_cpus": 4, "node": "n1", "attempts": 2},
    )
    assert merged["max_rss_mb"] == 600.0
    assert merged["elapsed_seconds"] == 9.5
    assert merged["peak_vram_mb"] == 2048.0
    assert merged["attempts"] == 2

    summary = format_metrics_summary(merged)
    assert summary is not None
    assert "elapsed=9.5s" in summary
    assert "max_rss=600.0MB" in summary
    assert "peak_vram=2048.0MB" in summary
    assert "req_mem=4G" in summary
    assert "cpus=4" in summary
    assert "node=n1" in summary
    assert "state=COMPLETED" in summary
    assert "attempts=2" in summary
    assert format_metrics_summary({}) is None

    # >= 1 GB formatting includes (X.XXGB)
    big_summary = format_metrics_summary({"max_rss_mb": 2048.0, "cpu_total_seconds": 12.3})
    assert big_summary is not None and "2.00GB" in big_summary and "cpu=12.3s" in big_summary

    # Write / read / clear / update receipt round-trip
    write_run_metrics(tmp_path, {"elapsed_seconds": 3.2, "max_rss_mb": 128.0})
    assert read_run_metrics(tmp_path) == {
        "elapsed_seconds": 3.2,
        "max_rss_mb": 128.0,
        "max_rss_gb": 0.125,
    }
    update_receipt_metrics(
        tmp_path, {"attempts": 1, "max_rss_mb": 256.0}, backend="local", function="train"
    )
    assert read_receipt_metrics(tmp_path)["max_rss_mb"] == 256.0  # type: ignore[index]
    clear_run_metrics(tmp_path)
    assert read_run_metrics(tmp_path) is None

    # GPU VRAM probe via torch in sys.modules
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            max_memory_allocated=lambda i: (i + 1) * 512 * 1024 * 1024,
        )
    )
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        assert probe_gpu_peak_vram_mb() == 1024.0

    # GPU VRAM probe fallback via nvidia-smi
    with (
        mock.patch.dict("sys.modules", {"torch": None}),
        mock.patch("runplz.metrics.shutil.which", return_value="/usr/bin/nvidia-smi"),
        mock.patch(
            "runplz.metrics.subprocess.run",
            return_value=_completed(stdout="1200\n4096\n"),
        ),
    ):
        assert probe_gpu_peak_vram_mb() == 4096.0


def test_bootstrap_writes_metrics_on_success_and_failure(tmp_path, monkeypatch):
    script = tmp_path / "job.py"
    script.write_text(
        "from runplz import App, Image\n"
        "app = App('m')\n"
        "@app.function(image=Image.from_registry('python:3.11-slim'))\n"
        "def ok_fn(x):\n"
        "    return x + 1\n"
        "@app.function(image=Image.from_registry('python:3.11-slim'))\n"
        "def fail_fn():\n"
        "    raise ValueError('kaboom')\n",
        encoding="utf-8",
    )

    out_ok = tmp_path / "out_ok"
    out_ok.mkdir()
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(script))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "ok_fn")
    monkeypatch.setenv("RUNPLZ_ARGS", "[41]")
    monkeypatch.setenv("RUNPLZ_KWARGS", "{}")
    monkeypatch.setenv("RUNPLZ_OUT", str(out_ok))
    bootstrap.main()

    m_ok = read_run_metrics(out_ok)
    assert m_ok is not None
    assert m_ok["backend_state"] == "succeeded"
    assert m_ok["exit_code"] == 0
    assert m_ok["elapsed_seconds"] >= 0.0
    assert m_ok["max_rss_mb"] > 0.0
    assert m_ok["max_rss_gb"] > 0.0
    assert "cpu_total_seconds" in m_ok

    out_fail = tmp_path / "out_fail"
    out_fail.mkdir()
    monkeypatch.setenv("RUNPLZ_FUNCTION", "fail_fn")
    monkeypatch.setenv("RUNPLZ_ARGS", "[]")
    monkeypatch.setenv("RUNPLZ_OUT", str(out_fail))
    with pytest.raises(ValueError, match="kaboom"):
        bootstrap.main()

    m_fail = read_run_metrics(out_fail)
    assert m_fail is not None
    assert m_fail["backend_state"] == "failed"
    assert m_fail["exit_code"] == 1
    assert m_fail["max_rss_mb"] > 0.0


def test_slurm_receipt_records_metrics_on_completed_and_oom_and_status(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    app = App(
        "slurm-metrics",
        slurm_config=SlurmConfig(
            partition="general",
            work_dir=str(work_dir),
            poll_interval_s=0.01,
        ),
    )

    @app.function(image=Image.from_registry("python:3.11-slim"), min_cpu=2, min_memory=4)
    def stage():
        return "ok"

    stage.module_file = str(script)

    def make_fake(sacct_out: str, job_id: str):
        def fake_run(cmd, **kwargs):
            if cmd[0] == "bash" and "apptainer pull" in cmd[2]:
                return _completed()
            if cmd[0] == "sbatch":
                return _completed(stdout=f"{job_id}\n")
            if cmd[0] == "squeue":
                return _completed(stdout="")
            if cmd[0] == "sacct":
                return _completed(stdout=sacct_out)
            raise AssertionError(f"Unexpected cmd: {cmd}")

        return fake_run

    # Completed job persists MaxRSS, elapsed_seconds, req_mem, slurm_state in run.json
    out_ok = tmp_path / "out_ok"
    app.bind("slurm", outputs_dir=str(out_ok), repo_root=repo)
    ok_sacct = (
        "5001|COMPLETED|0:0|18||00:00:30|2|4096M|node-a\n"
        "5001.batch|COMPLETED|0:0|18|1536M|00:00:30|2||node-a\n"
    )
    with mock.patch.object(slurm.subprocess, "run", side_effect=make_fake(ok_sacct, "5001")):
        stage.remote()

    rec_ok = json.loads((out_ok / ".runplz" / "run.json").read_text(encoding="utf-8"))
    assert rec_ok["metrics"]["max_rss_mb"] == 1536.0
    assert rec_ok["metrics"]["max_rss_gb"] == 1.5
    assert rec_ok["metrics"]["elapsed_seconds"] == 18.0
    assert rec_ok["metrics"]["req_mem"] == "4096M"
    assert rec_ok["metrics"]["slurm_state"] == "COMPLETED"
    assert rec_ok["metrics"]["attempts"] == 1

    # slurm.status prints metrics summary line
    with mock.patch.object(slurm.subprocess, "run", side_effect=make_fake(ok_sacct, "5001")):
        assert slurm.status(out_ok) == 0
    status_out = capsys.readouterr().out
    assert "metrics:" in status_out
    assert "max_rss=1536.0MB (1.50GB)" in status_out

    # OOM job STILL persists metrics into run.json before raising!
    out_oom = tmp_path / "out_oom"
    app.bind("slurm", outputs_dir=str(out_oom), repo_root=repo)
    oom_sacct = (
        "5002|OUT_OF_MEMORY|0:9|7||00:00:07|2|4096M|node-b\n"
        "5002.batch|OUT_OF_MEMORY|0:9|7|4100M|00:00:07|2||node-b\n"
    )
    with (
        mock.patch.object(slurm.subprocess, "run", side_effect=make_fake(oom_sacct, "5002")),
        pytest.raises(RuntimeError, match="OUT_OF_MEMORY"),
    ):
        stage.remote()

    rec_oom = json.loads((out_oom / ".runplz" / "run.json").read_text(encoding="utf-8"))
    assert rec_oom["metrics"]["slurm_state"] == "OUT_OF_MEMORY"
    assert rec_oom["metrics"]["max_rss_mb"] == 4100.0
    assert rec_oom["metrics"]["req_mem"] == "4096M"
    assert rec_oom["metrics"]["elapsed_seconds"] == 7.0


def test_map_shards_and_cross_backend_status_surface_metrics(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    app = App("non-slurm-metrics")

    @app.function(image=Image.from_registry("python:3.11-slim"))
    def compute(x: int):
        return x * 2

    compute.module_file = str(script)

    def fake_run(app_obj, fn, args, kwargs, *, outputs_dir="out", **_kw):
        out_p = (app_obj.repo_root / outputs_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        write_run_metrics(
            out_p,
            {
                "elapsed_seconds": 1.25,
                "max_rss_mb": 200.0 + args[0],
                "backend_state": "succeeded",
            },
        )
        return args[0] * 2

    app.bind("local", outputs_dir="out", repo_root=repo)
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        shards = compute.map([1, 2], max_concurrency=2)

    assert len(shards) == 2
    assert shards[0].metrics is not None
    assert shards[0].metrics["max_rss_mb"] == 201.0
    assert shards[1].metrics is not None
    assert shards[1].metrics["max_rss_mb"] == 202.0
    assert "max_rss=201.0MB" in (shards[0].metrics_summary() or "")

    # runplz status works on local receipt and prints metrics summary
    rc = runs.status(
        outputs_dir=shards[0].outputs_dir,
        host_override=None,
        run_id_override=None,
    )
    assert rc == 0
    local_status = capsys.readouterr().out
    assert "backend: local" in local_status
    assert "metrics:" in local_status and "max_rss=201.0MB" in local_status

    # SSH/Brev/GCP/AWS _format_status prints metrics line from manifest
    rendered = runs._format_status(
        target="box",
        manifest={
            "run_id": "r1",
            "backend": "gcp",
            "function": "compute",
            "metrics": {"elapsed_seconds": 5.0, "max_rss_mb": 512.0, "attempts": 1},
        },
        sections={},
    )
    assert "metrics: elapsed=5.0s max_rss=512.0MB attempts=1" in rendered

    # Modal, Cloudflare, Colab status print metrics line when receipt has metrics
    m_dir = tmp_path / "modal_out"
    (m_dir / ".runplz").mkdir(parents=True)
    (m_dir / ".runplz" / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mode": "detached",
                "backend": "modal",
                "run_id": "a" * 32,
                "app_id": "ap-1",
                "call_id": "fc-1",
                "volume_name": "vol-1",
                "remote_path": "/runplz/" + "a" * 32,
                "metrics": {"elapsed_seconds": 4.0, "max_rss_mb": 300.0},
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.object(
        modal_runs, "_bounded_worker", return_value={"state": "succeeded", "exit_code": 0}
    ):
        assert modal_runs.status(m_dir) == 0
    assert "metrics: elapsed=4.0s max_rss=300.0MB" in capsys.readouterr().out

    cf_dir = tmp_path / "cf_out"
    (cf_dir / ".runplz").mkdir(parents=True)
    (cf_dir / ".runplz" / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mode": "detached",
                "backend": "cloudflare",
                "run_id": "b" * 32,
                "worker_name": "w",
                "worker_url": "https://w.example.workers.dev",
                "token_path": str(cf_dir / "tok.json"),
                "bucket_name": "b",
                "remote_path": "/runplz/" + "b" * 32,
                "metrics": {"elapsed_seconds": 2.0, "max_rss_mb": 128.0},
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.object(
        cloudflare_runs, "_worker_json_request", return_value={"status": "exited", "exitCode": 0}
    ):
        assert cloudflare_runs.status(cf_dir) == 0
    assert "metrics: elapsed=2.0s max_rss=128.0MB" in capsys.readouterr().out

    col_dir = tmp_path / "col_out"
    (col_dir / ".runplz").mkdir(parents=True)
    (col_dir / ".runplz" / "run.json").write_text(
        json.dumps(
            {
                "backend": "colab",
                "run_id": "co1",
                "session": "s1",
                "auth": "oauth2",
                "metrics": {"elapsed_seconds": 8.0, "max_rss_mb": 768.0},
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.object(
        colab,
        "_probe_remote_state",
        return_value={"done": True, "alive": False, "receipt": {"exit_code": 0}},
    ):
        assert colab.status(col_dir) == 0
    assert "metrics: elapsed=8.0s max_rss=768.0MB" in capsys.readouterr().out


def test_metrics_and_sacct_defensive_edge_cases(tmp_path):
    """Cover malformed JSON, None/unknown units, GPU probe errors, and sacct settle retry."""
    assert parse_slurm_size_mb(None) is None
    assert parse_slurm_size_mb("10Z") is None
    assert parse_slurm_duration_seconds(None) is None
    assert parse_slurm_duration_seconds("aa:bb") is None
    assert normalize_metrics({"elapsed_seconds": None, "max_rss_mb": 10.0}) == {
        "max_rss_mb": 10.0,
        "max_rss_gb": 0.0098,
    }
    assert (
        merge_metrics(None, {"max_rss_mb": 10.0, "peak_vram_mb": 100.0}, {"peak_vram_mb": 200.0})[
            "peak_vram_mb"
        ]
        == 200.0
    )

    # GPU probe error resilience (torch error, nvidia-smi errors & garbage lines)
    bad_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=mock.Mock(side_effect=RuntimeError("cuda err")))
    )
    with (
        mock.patch.dict("sys.modules", {"torch": bad_torch}),
        mock.patch("runplz.metrics.shutil.which", return_value="/usr/bin/nvidia-smi"),
        mock.patch(
            "runplz.metrics.subprocess.run",
            return_value=_completed(stdout="\nnot-a-num\n512\n"),
        ),
    ):
        assert probe_gpu_peak_vram_mb() == 512.0

    with (
        mock.patch.dict("sys.modules", {"torch": None}),
        mock.patch("runplz.metrics.shutil.which", return_value="/usr/bin/nvidia-smi"),
        mock.patch("runplz.metrics.subprocess.run", side_effect=OSError("boom")),
    ):
        assert probe_gpu_peak_vram_mb() is None

    # Corrupt metrics.json & non-dict JSON return None safely
    bad_dir = tmp_path / "corrupt"
    (bad_dir / ".runplz").mkdir(parents=True)
    (bad_dir / ".runplz" / "metrics.json").write_text("{bad json", encoding="utf-8")
    assert read_run_metrics(bad_dir) is None
    (bad_dir / ".runplz" / "metrics.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert read_run_metrics(bad_dir) is None

    # Corrupt run.json falls back cleanly in read_receipt_metrics and update_receipt_metrics
    (bad_dir / ".runplz" / "run.json").write_text("{corrupt", encoding="utf-8")
    write_run_metrics(bad_dir, {"elapsed_seconds": 1.0})
    assert read_receipt_metrics(bad_dir) == {"elapsed_seconds": 1.0}
    merged = update_receipt_metrics(
        bad_dir, {"elapsed_seconds": 2.0}, backend="local", function="f"
    )
    assert merged["elapsed_seconds"] == 2.0

    # Existing run.json missing backend/function gets populated by update_receipt_metrics
    partial_dir = tmp_path / "partial"
    (partial_dir / ".runplz").mkdir(parents=True)
    (partial_dir / ".runplz" / "run.json").write_text('{"schema_version": 1}\n', encoding="utf-8")
    update_receipt_metrics(partial_dir, {"attempts": 1}, backend="local", function="fn1")
    rec = json.loads((partial_dir / ".runplz" / "run.json").read_text(encoding="utf-8"))
    assert rec["backend"] == "local" and rec["function"] == "fn1"

    # Atomic write error cleans up temp file
    with (
        mock.patch("runplz._metadata.os.replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        write_run_metrics(partial_dir, {"elapsed_seconds": 1.0})
    assert list((partial_dir / ".runplz").glob(".metrics.json.*")) == []

    # sacct edge cases: job_id=None, step-only rows, settle retry when slurmdbd lags
    step_only = "888.batch|COMPLETED|0:0|5|128M|00:00:04|1|1G|n1\n"
    assert slurm.parse_sacct_output(step_only).max_rss_mb == 128.0
    assert (
        slurm.parse_sacct_output("888|COMPLETED|0:0|5||00:00:04|1|1G|n1\nshort\n").alloc_cpus == 1
    )
    assert slurm.parse_sacct_output("888|COMPLETED|0:0\n", job_id="999").state == "UNKNOWN"

    responses = [
        _completed(stdout="900|COMPLETING|0:0|4||00:00:04|1|1G|n1\n"),
        _completed(
            stdout="900|COMPLETED|0:0|5||00:00:05|1|1G|n1\n900.batch|COMPLETED|0:0|5|256M|00:00:05|1||n1\n"
        ),
    ]
    with (
        mock.patch.object(slurm.subprocess, "run", side_effect=responses),
        mock.patch.object(slurm.time, "sleep"),
    ):
        acct = slurm._query_sacct_accounting(
            "900", host=None, ssh_opts=slurm.SshOptions(), settle_delay_s=0.01
        )
    assert acct.state == "COMPLETED" and acct.max_rss_mb == 256.0


@pytest.fixture
def local_job(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("# test")
    app = App("attempts")

    @app.function(image=Image.from_registry("python:3.11-slim"))
    def task():
        return 1

    task.module_file = str(script)
    app.bind("local", outputs_dir="out", repo_root=tmp_path)
    return task, tmp_path / "out"


def test_reattach_failed_build(local_job, monkeypatch):
    from runplz.backends import local

    task, out = local_job

    def fail(*args):
        raise subprocess.CalledProcessError(7, ["docker", "build"])

    monkeypatch.setattr(local, "_build_image", fail)
    with pytest.raises(subprocess.CalledProcessError):
        task.remote()
    handle = runs.reattach(out)
    assert handle.poll()["state"] == "failed"
    with pytest.raises(RuntimeError):
        handle.wait(timeout_s=0)


@pytest.mark.parametrize("first", [0, 137])
def test_reused_output_takes_current_metrics(local_job, monkeypatch, first):
    from runplz.backends import local

    task, out = local_job
    codes = iter([first, 137 - first])

    def run(*args, **kwargs):
        code = next(codes)
        write_run_metrics(
            out,
            {
                "exit_code": code,
                "max_rss_mb": 200 if code == first else 10,
                "backend_state": "failed" if code else "succeeded",
            },
        )
        if code:
            raise subprocess.CalledProcessError(code, ["docker", "run"])
        return 1

    monkeypatch.setattr(local, "run", run)
    for code in (first, 137 - first):
        if code:
            with pytest.raises(subprocess.CalledProcessError):
                task.remote()
        else:
            assert task.remote() == 1
        result = runs.reattach(out).poll()
        assert result["exit_code"] == code
        assert result["state"] == ("failed" if code else "succeeded")
        assert result["metrics"]["max_rss_mb"] == (200 if code == first else 10)
