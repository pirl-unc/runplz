"""Group identity, resilience and redaction without an external service."""

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import App, GcpConfig, Image, Retries, cli, dashboard, monitor, storage
from runplz.backends import registry
from runplz.metrics import record_execution, write_run_metrics


@pytest.fixture
def state(tmp_path, monkeypatch):
    root = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(root))
    return root / "runplz/groups"


def test_concurrent_group_and_restart(state, tmp_path, capsys):
    app = App("concurrent")
    image = Image.from_registry("python")

    @app.function(image=image, stage="ingest", env={"SAMPLE_KEY": "private-env"})
    def one(path):
        pass

    @app.function(image=image, outputs=storage.output("gs://example/out"))
    def two(path):
        pass

    for fn in [one, two]:
        fn.module_file = str(tmp_path / "run.py")
    app.bind("local", group_id="trial", stage="aggregate", repo_root=tmp_path)
    barrier = threading.Barrier(2)

    def run(app, fn, args, kw, outputs_dir, **extra):
        env = fn.env
        assert env["RUNPLZ_GROUP_ID"] == "trial"
        assert env["RUNPLZ_INVOCATION_ID"]
        out = tmp_path / outputs_dir
        write_run_metrics(out, dict(max_rss_mb=64, raw="private-log"))
        monitor.event(
            "running",
            allocated=True,
            machine="g2-standard-4",
            gpu="L4",
            gpu_count=1,
            zone="us-east1-c",
            command="private-command",
        )
        if "RUNPLZ_SHARD_ID" not in env:
            barrier.wait(timeout=5)
        elif env["RUNPLZ_SHARD_ID"] == "1" and env["RUNPLZ_ATTEMPT"] == "1":
            monitor.event(teardown="released")
            raise RuntimeError("private-error")
        monitor.event("publishing")
        if fn.name == "two":
            (out / ".runplz/publication.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "compute_status": "succeeded",
                        "delivery_ok": False,
                        "destinations": [
                            dict(status="failed", required=True),
                            dict(
                                status="published",
                                files=[
                                    dict(
                                        size=2048,
                                        uri="https://example.invalid/?signature=private-url",
                                    )
                                ],
                            ),
                        ],
                    }
                )
            )
            raise RuntimeError("private-publication")
        monitor.event(teardown="released")
        return True

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=run)):
        a = one.spawn("/private/path")
        b = two.spawn("private-argument")
        assert a.get()
        with pytest.raises(RuntimeError, match="private-publication"):
            b.get()
        shards = one.with_options(stage="analysis").map([0, 1], retries=Retries(1, delay=0))
    assert shards[1].attempts == 2
    report = monitor.group_status("trial")
    assert report["counts"] == {"failed": 1, "succeeded": 3}
    assert report["known_published_bytes"] == 2048
    jobs = report["jobs"]
    assert len(set(j["invocation_id"] for j in jobs)) == 4
    fail = next(j for j in jobs if j["function"] == "two")
    assert fail["compute"] == "succeeded" and fail["delivery"] == "failed"
    assert fail["stage"] == "aggregate" and fail["max_rss_mb"] == 64
    retried = next(j for j in jobs if j.get("shard") == 1)
    assert retried["stage"] == "analysis" and retried["attempt"] == 2
    assert [v["state"] for v in retried["history"]] == ["failed", "succeeded"]
    receipt = json.loads((shards[1].outputs_dir / ".runplz/run.json").read_text())
    assert receipt["execution"]["invocation_id"] == retried["invocation_id"]
    assert receipt["execution"]["released_at"] >= receipt["execution"]["allocated_at"]
    journal = state / "trial.jsonl"
    original = journal.read_text()
    assert all(json.loads(line)["group_id"] == "trial" for line in original.splitlines())
    assert "retrying" in original and "publishing" in original
    assert "private" not in original and "signature" not in original
    # Simulate a damaged tail. A new Python process must reconstruct the same state.
    journal.write_text(original + "{partial")
    assert monitor.group_status("trial") == report
    page = tmp_path / "timeline.html"
    capsys.readouterr()
    assert cli.main(["group", "trial", "--html", str(page), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    html = page.read_text()
    assert "Delivery failed" in html and "Peak " in html and "2.0 KiB" in html
    assert "private" not in html and "https://" not in html
    assert cli.main(["group"]) == 0
    assert capsys.readouterr().out.strip() == "trial"
    assert cli.main(["group", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == ["trial"]
    with mock.patch("time.sleep", side_effect=KeyboardInterrupt):
        assert cli.main(["group", "trial", "--html", str(page), "--watch", "1"]) == 0
    assert 'http-equiv="refresh"' in page.read_text()
    # New events after a truncated previous record stay recoverable.
    with pytest.raises(ValueError, match="min_gpu_memory"):
        one.with_options(gpu="T4", min_gpu_memory=40).remote(1)
    assert monitor.group_status("trial")["counts"]["failed"] == 2
    from concurrent.futures import Future

    with mock.patch.object(app, "_get_spawn_executor") as pool:
        pool.return_value.submit.return_value = Future()
        assert one.spawn(3).cancel()
    assert monitor.group_status("trial")["counts"]["cancelled"] == 1


def test_out_of_order_stale_and_bad_input(state, tmp_path):
    row = dict(
        group_id="x",
        schema_version=1,
        invocation_id="one",
        attempt=1,
        state="running",
        timestamp=100,
        allocated_at=98,
        started_at=97,
        gpu_count=2,
        function="bad/path",
        machine="<script>",
        env="leak",
    )
    events = [
        {**row, "timestamp": 110, "state": "succeeded", "compute": "succeeded"},
        row,
        {**row, "timestamp": 115, "state": "unknown", "teardown": "released"},
        {**row, "invocation_id": "two", "state": "missing"},
        {**row, "invocation_id": "three", "timestamp": 129},
        {**row, "group_id": "other"},
        {},
        None,
        {"schema_version": 1},
    ]
    out = monitor.replay(events, group_id="x", stale_after=10, now=130)
    assert out["counts"] == dict(succeeded=1, stale=1, running=1)
    assert out["known_allocated_gpus"] == 2
    assert "leak" not in json.dumps(out) and "<script>" not in dashboard.render(out)
    assert "No observations" in dashboard.render(monitor.group_status("empty"))
    assert cli.main(["group", "../bad"]) == 2
    with pytest.raises(ValueError):
        monitor.group_status("x", stale_after=0)
    for args in (["group", "--watch", "1"], ["group", "x", "--watch", "0"]):
        with pytest.raises(SystemExit):
            cli.main(args)
    assert monitor.groups() == []


def test_detached_receipt_and_refresh(state, tmp_path):
    app = App(
        "test",
        gcp_config=GcpConfig(project="p", zone="us-east1-b", detach=True, discard_outputs=True),
    )

    @app.function(image=Image.from_registry("python"))
    def task():
        pass

    (tmp_path / "task.py").touch()
    task.module_file = str(tmp_path / "task.py")
    app.bind("gcp", repo_root=tmp_path, group_id="batch")
    out = tmp_path / "out"
    meta = out / ".runplz"
    meta.mkdir(parents=True)
    path = meta / "run.json"
    path.write_text('{"backend":"gcp","run_id":"id"}')

    def run(*a, **kw):
        monitor.event("provisioning", machine="m", zone="us-east1-c")
        monitor.event("running", allocated=True)

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=run)):
        task.remote()
    receipt = json.loads(path.read_text())
    assert receipt["run_id"] == "id" and receipt["execution"]["state"] == "running"
    assert receipt["execution"]["history"][0]["placements"][0]["machine"] == "m"
    monitor.observe(out, "unknown", teardown="released")
    assert monitor.group_status("batch")["jobs"][0]["teardown"] == "released"
    pub = meta / "publication.json"
    for data, expected in [
        ("bad", "unknown"),
        ("{}", "unknown"),
        (
            json.dumps(
                dict(
                    schema_version=2,
                    run_id="id",
                    attempt_id="detached",
                    compute_status="succeeded",
                    delivery_ok=True,
                    destinations=[],
                )
            ),
            "succeeded",
        ),
    ]:
        pub.write_text(data)
        monitor.observe(out, publication=True)
        assert monitor.group_status("batch")["jobs"][0]["state"] == expected
    pub.write_text(
        json.dumps(
            dict(
                schema_version=2,
                run_id="id",
                attempt_id="detached",
                compute_status="failed",
                delivery_ok=False,
                destinations=[],
            )
        )
    )
    monitor.observe(out, publication=True)
    assert monitor.group_status("batch")["jobs"][0]["state"] == "failed"
    record_execution(out, {"state": "unknown"})
    monitor.observe(out)
    path.write_text("malformed")
    record_execution(out, {})
    monitor.observe(out)
    with mock.patch.object(os, "open", side_effect=OSError("full")):
        monitor.Invocation(task)
    with pytest.raises(ValueError):
        task.with_options(stage="../path")
    with mock.patch.object(time, "time", return_value=500):
        assert monitor.groups() == ["batch"]


def test_new_process_reads_group_without_launcher(state, real_child_processes):
    # Only the read-only group subcommand in a fresh interpreter, over one
    # local synthetic journal. No job script, provider or SDK is loaded.
    state.mkdir(parents=True)
    (state / "trial.jsonl").write_text(
        json.dumps(
            dict(
                group_id="trial",
                schema_version=1,
                invocation_id="job",
                timestamp=54,
                attempt=1,
                state="succeeded",
            )
        )
    )
    replay = subprocess.check_output(
        [sys.executable, "-m", "runplz.cli", "group", "trial", "--json"], text=True
    )
    assert json.loads(replay) == monitor.group_status("trial")


def test_generated_launch_and_live_updates(state, tmp_path, monkeypatch):
    from runplz import runs
    from runplz.backends import local

    script = tmp_path / "work.py"
    script.write_text("""from runplz import App,Image
app=App("worker")
@app.function(image=Image.from_registry("python"))
def work():
    pass
@app.local_entrypoint()
def main():
    work.remote()
""")
    monkeypatch.setenv("RUNPLZ_GROUP_ID", "campaign")
    monkeypatch.setenv("RUNPLZ_STAGE", "decode")
    out = tmp_path / "results"

    def dispatch(*a, **kwargs):
        write_run_metrics(out, {"elapsed_seconds": 1})
        monitor.event("running")

    with mock.patch.object(local, "run", side_effect=dispatch):
        assert cli.main(["--outputs-dir", str(out), "--no-log-file", "local", str(script)]) is None
    row = monitor.group_status("campaign")["jobs"][0]
    assert row["stage"] == "decode"
    row.update(state="running", group_id="follow")
    manifest = {"backend": "ssh", "run_id": "abc", "target": "node", "execution": row}
    (out / ".runplz/run.json").write_text(json.dumps(manifest))
    with (
        mock.patch.object(
            runs, "resolve_target_and_meta", return_value=("node", "/tmp/meta", manifest)
        ),
        mock.patch.object(runs, "_format_status", return_value="ok"),
        mock.patch.object(
            runs.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="", stdout="")
        ),
        mock.patch.object(runs, "parse_probe_sections") as sections,
    ):
        for raw, expected in [
            ("broken", None),
            (json.dumps({"run_id": "wrong"}), None),
            (json.dumps({"run_id": "abc", "event": "bootstrap_start"}), "running"),
            (
                json.dumps({"run_id": "abc", "event": "remote_command_exit", "exit_code": 0}),
                "succeeded",
            ),
            (json.dumps({"run_id": "abc", "event": "publication_unconfirmed"}), "failed"),
        ]:
            sections.return_value = {"LAST_EVENT": raw}
            assert runs.status(outputs_dir=out, host_override="node", run_id_override=None) == 0
            rows = monitor.group_status("follow")["jobs"]
            assert (rows[0]["state"] if rows else None) == expected
        assert rows[0]["delivery"] == "failed"


def test_concurrent_short_writes_keep_complete_json_lines(state, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    app = App("writers")

    @app.function(image=Image.from_registry("python"))
    def work():
        pass

    app.bind("local", group_id="writers", repo_root=tmp_path)
    write = os.write

    def short_write(fd, data):
        # Force an incomplete tail to be visible during each append.
        written = write(fd, data[:73])
        time.sleep(0.0001)
        return written

    monkeypatch.setattr(os, "write", short_write)
    with ThreadPoolExecutor(6) as pool:
        invocations = list(pool.map(lambda _: monitor.Invocation(work), range(24)))
    records = [json.loads(s) for s in (state / "writers.jsonl").read_text().splitlines()]
    assert len(records) == len(invocations)
    assert {row["invocation_id"] for row in records} == {
        call.identity["invocation_id"] for call in invocations
    }
