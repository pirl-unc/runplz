"""Offline tests for Cloudflare R2 mounts, FUSE S3Mount/S3Gateway, and detached runs (#208)."""

from __future__ import annotations

import base64
import json
import urllib.error
from pathlib import Path
from unittest import mock

import pytest
from test_cloudflare_backend import _FakeCloudflareServer, _FakeResponse, _make_fake_wrangler
from test_storage_object_stores import _FakeS3Transport

from runplz import App, CloudflareConfig, Image, cli, runs, storage
from runplz.backends import cloudflare, cloudflare_runs
from runplz.storage import S3CompatibleProvider, r2_profile


@pytest.fixture(autouse=True)
def _reset_cf_cache():
    cloudflare.clear_deploy_cache()
    yield
    cloudflare.clear_deploy_cache()


def _make_app_fn(tmp_path: Path, *, volumes=None, cf_config=None, env=None):
    script = tmp_path / "job.py"
    script.write_text("from runplz import App, Image\n")
    app = App("cf-r2", cloudflare_config=cf_config or CloudflareConfig())

    @app.function(image=Image.from_registry("python:3.12-slim"), volumes=volumes, env=env)
    def work():
        pass

    work.module_file = str(script)
    app.repo_root = tmp_path
    return app, work


# ---------------------------------------------------------------------------
# Config & rendering (R2 bindings + FUSE S3Mount / S3Gateway)
# ---------------------------------------------------------------------------


def test_cloudflare_config_detach_and_r2_mount_mode_validation():
    cfg = CloudflareConfig(detach=True, r2_mount_mode="fuse")
    assert cfg.detach is True and cfg.r2_mount_mode == "fuse"

    with pytest.raises(ValueError, match="detach must be a bool"):
        CloudflareConfig(detach="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="r2_mount_mode"):
        CloudflareConfig(r2_mount_mode="nfs")


def test_render_r2_wrangler_worker_and_fuse_dockerfile(tmp_path):
    wcfg = json.loads(
        cloudflare.render_wrangler_config("runplz-r2-12345678", r2_buckets=("my-out", "my-data"))
    )
    assert wcfg["r2_buckets"] == [
        {"binding": "OUT_BUCKET", "bucket_name": "my-out"},
        {"binding": "R2_BUCKET_1", "bucket_name": "my-data"},
    ]

    worker_r2 = cloudflare.render_worker_source(enable_r2_binding=True, enable_fuse_mounts=False)
    assert "OUT_BUCKET?: R2Bucket;" in worker_r2
    assert "handleFlushR2" in worker_r2
    assert "S3Gateway" not in worker_r2

    worker_fuse = cloudflare.render_worker_source(enable_r2_binding=True, enable_fuse_mounts=True)
    assert 'export { S3Gateway } from "@cloudflare/sandbox";' in worker_fuse
    assert "new S3Mount(container)" in worker_fuse

    df = cloudflare.render_dockerfile(
        Image.from_registry("python:3.12-slim"), tmp_path, fuse_mounts=True
    )
    assert "fuse3 s3fs" in df
    assert "/usr/local/bin/sandbox-shim" in df


def test_prepare_volumes_selects_worker_r2_vs_fuse_and_stages_other_stores():
    prof = r2_profile("cf-r2-prof", account_id="acct88")
    storage.register_profile(prof, replace=True)
    try:
        # Only /out on R2 with auto -> Worker R2 binding, no FUSE needed
        r2_b, fuse_m, staged, out_b, out_p = cloudflare._prepare_cloudflare_volumes(
            {"/out": "outputs-bkt"},
            fn_name="work",
            config=CloudflareConfig(r2_mount_mode="auto"),
            account_id="acct88",
        )
        assert r2_b == ("outputs-bkt",)
        assert fuse_m == []
        assert staged == []
        assert out_b == "outputs-bkt" and out_p is None

        # Non-/out R2 dataset + staged memory input -> FUSE mount + RUNPLZ_VOLUMES
        r2_b2, fuse_m2, staged2, out_b2, out_p2 = cloudflare._prepare_cloudflare_volumes(
            {
                "/data": storage.volume(
                    "r2://datasets/v1", profile="cf-r2-prof", access="ro", mode="mount"
                ),
                "/out": storage.volume(
                    "r2://outputs-bkt", profile="cf-r2-prof", access="rw", mode="mount"
                ),
                "/extra": storage.volume("memory://b/in.bin", access="ro", mode="stage"),
            },
            fn_name="work",
            config=CloudflareConfig(r2_mount_mode="auto"),
            account_id="acct88",
        )
        assert out_b2 == "outputs-bkt" and out_p2 == "cf-r2-prof"
        assert "outputs-bkt" in r2_b2
        assert len(fuse_m2) == 2
        data_mount = next(m for m in fuse_m2 if m["target"] == "/data")
        assert data_mount["readOnly"] is True
        assert data_mount["endpoint"] == "https://acct88.r2.cloudflarestorage.com"
        assert len(staged2) == 1 and staged2[0].target == "/extra"
    finally:
        storage.unregister_profile("cf-r2-prof")


# ---------------------------------------------------------------------------
# Attached R2 flush & Detached launch + status / tail / kill / collect
# ---------------------------------------------------------------------------


def test_attached_cloudflare_run_with_r2_out_flushes_to_r2(tmp_path):
    server = _FakeCloudflareServer()
    flushed: list[dict] = []
    orig_urlopen = server.urlopen

    def urlopen_with_r2(req, timeout=None):
        if req.selector.split("?")[0].endswith("/flush-r2"):
            flushed.append(json.loads((req.data or b"{}").decode("utf-8")))
            return _FakeResponse(200, json.dumps({"flushed": 2}).encode("utf-8"))
        return orig_urlopen(req, timeout=timeout)

    _, fake_run = _make_fake_wrangler(server)
    app, fn = _make_app_fn(
        tmp_path,
        volumes={"/out": "my-r2-bucket"},
        cf_config=CloudflareConfig(account_id="acct1"),
    )
    app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)

    with (
        mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
        mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=urlopen_with_r2),
        mock.patch.object(cloudflare.time, "sleep", return_value=None),
    ):
        fn.remote()

    assert len(flushed) == 1
    assert flushed[0]["exitCode"] == 0
    assert flushed[0]["prefix"].startswith("runplz/")


def test_detached_cloudflare_validation_guards(tmp_path):
    app_no_vol, fn_no_vol = _make_app_fn(tmp_path)
    app_no_vol.bind("cloudflare", detach=True, repo_root=tmp_path)
    with pytest.raises(ValueError, match="require an R2 bucket mounted at '/out'"):
        fn_no_vol.remote()

    app_env, fn_env = _make_app_fn(
        tmp_path, volumes={"/out": "my-r2"}, env={"RUNPLZ_OUT": "/custom"}
    )
    app_env.bind("cloudflare", detach=True, repo_root=tmp_path)
    with pytest.raises(ValueError, match="set RUNPLZ_OUT to their own run-specific path"):
        fn_env.remote()


def test_detached_cloudflare_full_lifecycle_status_tail_kill_and_collect(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "R2KEY")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "R2SEC")

    cf_server = _FakeCloudflareServer()
    _, fake_run = _make_fake_wrangler(cf_server)

    # Register R2 provider backed by in-memory S3 transport
    r2_transport = _FakeS3Transport(require_auth_hosts={"acct55.r2.cloudflarestorage.com"})
    r2_prov = S3CompatibleProvider(name="r2", schemes=("r2",), transport=r2_transport)
    storage.register_provider(r2_prov, replace=True)
    prof = r2_profile("r2-detach", account_id="acct55")
    storage.register_profile(prof, replace=True)
    try:
        app, fn = _make_app_fn(
            tmp_path,
            volumes={
                "/data": storage.volume(
                    "r2://datasets/in", profile="r2-detach", access="ro", mode="mount"
                ),
                "/out": storage.volume(
                    "r2://outputs-bucket", profile="r2-detach", access="rw", mode="mount"
                ),
            },
            cf_config=CloudflareConfig(account_id="acct55", detach=True),
        )
        out_dir = tmp_path / "run-001"
        app.bind("cloudflare", outputs_dir=str(out_dir), repo_root=tmp_path)

        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=cf_server.urlopen),
        ):
            receipt = fn.remote()

        assert receipt["backend"] == "cloudflare"
        assert receipt["launch_state"] == "submitted"
        assert receipt["bucket_name"] == "outputs-bucket"
        # Bearer token must NEVER appear inside run.json
        receipt_text = (out_dir / ".runplz" / "run.json").read_text()
        assert cf_server.expected_token not in receipt_text
        # Container was NOT destroyed on detached submission
        assert cf_server.destroyed_runs == []
        run_id = receipt["run_id"]
        assert cf_server.started_runs[run_id]["detached"] is True
        assert cf_server.started_runs[run_id]["env"]["RUNPLZ_OUT"] == f"/out/runplz/{run_id}"

        # Launching a second detached run into the same outputs_dir refuses to overwrite receipt
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=cf_server.urlopen),
        ):
            with pytest.raises(ValueError, match="receipt already exists"):
                fn.remote()

        # 1. `runplz status` via CLI routes to cloudflare_runs.status
        with mock.patch.object(
            cloudflare_runs.urllib.request, "urlopen", side_effect=cf_server.urlopen
        ):
            rc_status = cli.main(["status", "--outputs-dir", str(out_dir)])
        assert rc_status == 0
        status_out = capsys.readouterr().out
        assert "backend: cloudflare (detached)" in status_out
        assert f"run_id: {run_id}" in status_out

        # 2. `runplz tail` via CLI routes to cloudflare_runs.tail
        with mock.patch.object(
            cloudflare_runs.urllib.request, "urlopen", side_effect=cf_server.urlopen
        ):
            rc_tail = cli.main(["tail", "--outputs-dir", str(out_dir)])
        assert rc_tail == 0
        assert "done" in capsys.readouterr().out

        # 3. `runplz kill` via CLI routes to cloudflare_runs.kill
        with mock.patch.object(
            cloudflare_runs.urllib.request, "urlopen", side_effect=cf_server.urlopen
        ):
            rc_kill = cli.main(["kill", "--outputs-dir", str(out_dir)])
        assert rc_kill == 0
        assert run_id in cf_server.killed_runs

        # 4. Seed R2 outputs for this run and test `runplz collect` via CLI
        prefix = storage.ref(
            f"r2://outputs-bucket/runplz/{run_id}/", profile="r2-detach", kind="prefix"
        )
        prefix.join("metrics.json").put(b'{"loss": 0.12}\n')
        prefix.join("sub/weights.bin").put(b"W123")
        prefix.join(".runplz/cloudflare-result.json").put(
            json.dumps({"run_id": run_id, "exit_code": 0}).encode("utf-8")
        )

        rc_collect = cli.main(["collect", "--outputs-dir", str(out_dir)])
        assert rc_collect == 0
        assert (out_dir / "metrics.json").read_text() == '{"loss": 0.12}\n'
        assert (out_dir / "sub" / "weights.bin").read_bytes() == b"W123"
    finally:
        storage.unregister_profile("r2-detach")
        storage.register_provider(S3CompatibleProvider(name="r2", schemes=("r2",)), replace=True)


def test_cloudflare_runs_error_and_edge_cases(tmp_path, monkeypatch, capsys):
    # Unreachable worker -> status returns 2 (unconfirmed)
    token_file = tmp_path / "tok.json"
    token_file.write_text(json.dumps({"auth_token": "tok-123"}))
    out_dir = tmp_path / "out_err"
    rpath, receipt = cloudflare_runs.prepare_run(
        out_dir,
        app_name="app",
        function_name="fn",
        bucket_name="bkt",
        worker_name="runplz-app-12345678",
        worker_url="https://w.workers.dev",
        token_path=token_file,
        account_id="acct1",
    )
    cloudflare_runs.record_launch(rpath, worker_url="https://w.workers.dev/")

    with mock.patch.object(
        cloudflare_runs.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")
    ):
        assert runs.status(outputs_dir=out_dir, host_override=None, run_id_override=None) == 2
    assert "state: unconfirmed" in capsys.readouterr().out

    # Failed exit code reported by status returns 1
    fail_resp = _FakeResponse(
        200,
        json.dumps({"status": "exited", "offset": 0, "chunk_b64": "", "exitCode": 7}).encode(),
    )
    with mock.patch.object(cloudflare_runs.urllib.request, "urlopen", return_value=fail_resp):
        assert cloudflare_runs.status(out_dir) == 1

    # Tail with follow=True stops once exited
    logs = iter(
        [
            _FakeResponse(
                200,
                json.dumps(
                    {
                        "status": "running",
                        "offset": 4,
                        "chunk_b64": base64.b64encode(b"hey\n").decode(),
                        "exitCode": None,
                    }
                ).encode(),
            ),
            _FakeResponse(
                200,
                json.dumps({"status": "exited", "offset": 4, "chunk": "", "exitCode": 0}).encode(),
            ),
        ]
    )
    with (
        mock.patch.object(
            cloudflare_runs.urllib.request, "urlopen", side_effect=lambda *a, **k: next(logs)
        ),
        mock.patch.object(cloudflare_runs.time, "sleep", return_value=None),
    ):
        assert cloudflare_runs.tail(out_dir, follow=True) == 0
    assert "hey" in capsys.readouterr().out

    # Collect with nonzero remote exit code still salvages files and returns 1
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "K")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "S")
    r2_t = _FakeS3Transport()
    storage.register_provider(
        S3CompatibleProvider(name="r2", schemes=("r2",), transport=r2_t), replace=True
    )
    try:
        rid = receipt["run_id"]
        tmp_p = r2_profile("seed-p", account_id="acct1")
        storage.register_profile(tmp_p, replace=True)
        try:
            pref = storage.ref(f"r2://bkt/runplz/{rid}/", profile="seed-p", kind="prefix")
            pref.join("salvage.txt").put(b"partial")
            pref.join(".runplz/cloudflare-result.json").put(
                json.dumps({"run_id": rid, "exit_code": 2}).encode()
            )
        finally:
            storage.unregister_profile("seed-p")

        rc = cloudflare_runs.collect(out_dir)
        assert rc == 1
        assert (out_dir / "salvage.txt").read_text() == "partial"
    finally:
        storage.register_provider(S3CompatibleProvider(name="r2", schemes=("r2",)), replace=True)

    # Corrupted / invalid receipt checks
    bad_dir = tmp_path / "bad_receipt"
    (bad_dir / ".runplz").mkdir(parents=True)
    (bad_dir / ".runplz" / "run.json").write_text(json.dumps({"backend": "modal"}))
    with pytest.raises(ValueError, match="detached Cloudflare"):
        cloudflare_runs.read_receipt(bad_dir)

    with pytest.raises(RuntimeError, match="unsafe relative path"):
        cloudflare_runs._safe_rel_target(tmp_path, "../escape.txt")

    # Additional receipt / token / HTTP error coverage
    with pytest.raises(ValueError, match="Invalid Cloudflare run_id"):
        cloudflare_runs.prepare_run(
            tmp_path / "bad_id",
            app_name="a",
            function_name="f",
            bucket_name="b",
            worker_name="w",
            worker_url="https://w.workers.dev",
            token_path=token_file,
            run_id="NOT-HEX!",
        )
    missing_dir = tmp_path / "no_receipt"
    with pytest.raises(RuntimeError, match="Cannot read Cloudflare launch receipt"):
        cloudflare_runs.read_receipt(missing_dir)

    for bad_obj, match in (
        ({"backend": "cloudflare", "mode": "attached", "schema_version": 1}, "Unsupported"),
        (
            {"backend": "cloudflare", "mode": "detached", "schema_version": 1, "run_id": "bad"},
            "Invalid Cloudflare run ID",
        ),
        (
            {
                "backend": "cloudflare",
                "mode": "detached",
                "schema_version": 1,
                "run_id": "a" * 32,
                "remote_path": "/wrong",
            },
            "Invalid Cloudflare remote_path",
        ),
        (
            {
                "backend": "cloudflare",
                "mode": "detached",
                "schema_version": 1,
                "run_id": "a" * 32,
                "remote_path": f"/runplz/{'a' * 32}",
                "bucket_name": "",
            },
            "Missing bucket_name",
        ),
    ):
        d = tmp_path / f"bad_{abs(hash(match))}"
        (d / ".runplz").mkdir(parents=True)
        (d / ".runplz" / "run.json").write_text(json.dumps(bad_obj))
        with pytest.raises(ValueError, match=match):
            cloudflare_runs.read_receipt(d)

    # Missing / empty auth token file
    with pytest.raises(RuntimeError, match="Cannot load Cloudflare worker auth token"):
        cloudflare_runs._load_auth_token({"token_path": str(tmp_path / "nope.json")})
    empty_tok = tmp_path / "empty_tok.json"
    empty_tok.write_text(json.dumps({"auth_token": ""}))
    with pytest.raises(RuntimeError, match="Invalid Cloudflare worker auth token"):
        cloudflare_runs._load_auth_token({"token_path": str(empty_tok)})

    # HTTP error from worker + status exited with exitCode=None + running
    import io

    def err_500(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, "Err", {}, io.BytesIO(b"boom"))

    with mock.patch.object(cloudflare_runs.urllib.request, "urlopen", side_effect=err_500):
        with pytest.raises(RuntimeError, match="HTTP 500"):
            cloudflare_runs._worker_json_request(receipt, "GET", "/runs/r/logs")

    for payload_obj, exp_rc in (
        ({"status": "exited", "exitCode": None}, 0),
        ({"status": "running", "exitCode": None}, 0),
    ):
        resp = _FakeResponse(200, json.dumps(payload_obj).encode())
        with mock.patch.object(cloudflare_runs.urllib.request, "urlopen", return_value=resp):
            assert cloudflare_runs.status(out_dir) == exp_rc

    # Collect with missing R2 credentials raises clear RuntimeError
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Cannot collect Cloudflare run"):
        cloudflare_runs.collect(out_dir)
