"""Offline unit and local-HTTP integration tests for the Cloudflare Containers backend."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import subprocess
import tarfile
import threading
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, CloudflareConfig, Image
from runplz.backends import cloudflare, registry


@pytest.fixture(autouse=True)
def _reset_deploy_cache():
    cloudflare.clear_deploy_cache()
    yield
    cloudflare.clear_deploy_cache()


# ---------------------------------------------------------------------------
# CloudflareConfig validation
# ---------------------------------------------------------------------------


def test_cloudflare_config_defaults():
    cfg = CloudflareConfig()
    assert cfg.account_id is None
    assert cfg.worker_name is None
    assert cfg.instance_type is None
    assert cfg.enable_internet is True
    assert cfg.on_finish == "destroy"
    assert cfg.keep_worker is True
    assert cfg.max_runtime_seconds is None
    assert cfg.exclude == ()
    assert cfg.dry_run is False


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"account_id": "   "}, "account_id"),
        ({"worker_name": ""}, "worker_name"),
        ({"worker_name": "Bad_Name"}, "worker_name"),
        ({"worker_name": "-leading"}, "worker_name"),
        ({"worker_name": "trailing-"}, "worker_name"),
        ({"worker_name": "a" * 64}, "worker_name"),
        ({"instance_type": "gpu-large"}, "instance_type"),
        ({"enable_internet": "yes"}, "enable_internet"),
        ({"on_finish": "delete"}, "on_finish"),
        ({"keep_worker": 1}, "keep_worker"),
        ({"max_runtime_seconds": 0}, "max_runtime_seconds"),
        ({"max_runtime_seconds": -5}, "max_runtime_seconds"),
        ({"max_runtime_seconds": True}, "max_runtime_seconds"),
        ({"exclude": ["*.bin"]}, "exclude must be a tuple"),
        ({"exclude": ("",)}, "exclude entries"),
        ({"dry_run": "no"}, "dry_run"),
    ],
)
def test_cloudflare_config_validation_rejects_bad_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CloudflareConfig(**kwargs)


def test_cloudflare_config_accepts_valid_overrides():
    cfg = CloudflareConfig(
        account_id="acct-123",
        worker_name="runplz-demo-1",
        instance_type="standard-4",
        enable_internet=False,
        on_finish="sleep",
        keep_worker=False,
        max_runtime_seconds=600,
        exclude=("data/**", "*.parquet"),
        dry_run=True,
    )
    assert cfg.worker_name == "runplz-demo-1"
    assert cfg.instance_type == "standard-4"


# ---------------------------------------------------------------------------
# Resource validation & instance selection
# ---------------------------------------------------------------------------


def _make_app_and_fn(tmp_path: Path, **fn_kwargs):
    script = tmp_path / "job.py"
    script.write_text("from runplz import App, Image\n")
    app = App("demo")
    img = fn_kwargs.pop("image", Image.from_registry("python:3.12-slim"))

    @app.function(image=img, **fn_kwargs)
    def work(x: int = 1):
        return x

    work.module_file = str(script)
    app.repo_root = tmp_path
    return app, work


def test_select_instance_type_rejects_gpus(tmp_path):
    _, fn_gpu = _make_app_and_fn(tmp_path, gpu="T4")
    with pytest.raises(ValueError, match="CPU-only"):
        cloudflare.select_instance_type(fn_gpu, CloudflareConfig())

    _, fn_vram = _make_app_and_fn(tmp_path, min_gpu_memory=16)
    with pytest.raises(ValueError, match="CPU-only"):
        cloudflare.select_instance_type(fn_vram, CloudflareConfig())


@pytest.mark.parametrize(
    "fn_kwargs,match",
    [
        ({"min_cpu": 8}, "max.*4 vCPU|maximum of 4 vCPU"),
        ({"min_memory": 16}, "maximum of 12 GiB"),
        ({"min_disk": 50}, "maximum of 20 GB"),
    ],
)
def test_select_instance_type_rejects_over_cap(tmp_path, fn_kwargs, match):
    _, fn = _make_app_and_fn(tmp_path, **fn_kwargs)
    with pytest.raises(ValueError, match=match):
        cloudflare.select_instance_type(fn, CloudflareConfig())


@pytest.mark.parametrize(
    "fn_kwargs,expected",
    [
        ({}, "standard-1"),
        ({"min_cpu": 0.05, "min_memory": 0.2, "min_disk": 1}, "lite"),
        ({"min_cpu": 0.25}, "basic"),
        ({"min_memory": 3}, "standard-1"),
        ({"min_cpu": 1}, "standard-2"),
        ({"min_memory": 7}, "standard-3"),
        ({"min_cpu": 4, "min_memory": 12, "min_disk": 20}, "standard-4"),
    ],
)
def test_select_instance_type_picks_smallest_fit(tmp_path, fn_kwargs, expected):
    _, fn = _make_app_and_fn(tmp_path, **fn_kwargs)
    assert cloudflare.select_instance_type(fn, CloudflareConfig()) == expected


def test_select_instance_type_honors_explicit_pin(tmp_path):
    _, fn = _make_app_and_fn(tmp_path, min_cpu=0.1)
    cfg = CloudflareConfig(instance_type="standard-4")
    assert cloudflare.select_instance_type(fn, cfg) == "standard-4"


# ---------------------------------------------------------------------------
# Rendering: Dockerfile, Worker TS, Wrangler config
# ---------------------------------------------------------------------------


def test_render_dockerfile_from_registry_adds_copy_and_sleep(tmp_path):
    img = Image.from_registry("python:3.12-slim").pip_install("runplz")
    df = cloudflare.render_dockerfile(img, tmp_path)
    assert "FROM python:3.12-slim" in df
    assert "COPY . /workspace" in df
    assert "WORKDIR /workspace" in df
    assert "ENV RUNPLZ_OUT=/out" in df
    assert 'CMD ["sleep", "infinity"]' in df


def test_render_dockerfile_does_not_duplicate_copy_for_pip_install_local_dir(tmp_path):
    img = Image.from_registry("python:3.12-slim").pip_install_local_dir(".")
    df = cloudflare.render_dockerfile(img, tmp_path)
    assert df.count("COPY . /workspace") == 1


def test_render_dockerfile_from_existing_dockerfile(tmp_path):
    custom = tmp_path / "Dockerfile"
    custom.write_text("FROM python:3.12-slim\nRUN echo ok\n")
    img = Image.from_dockerfile("Dockerfile")
    df = cloudflare.render_dockerfile(img, tmp_path)
    assert "RUN echo ok" in df
    assert "ENV RUNPLZ_OUT=/out" in df
    assert 'CMD ["sleep", "infinity"]' in df


def test_render_wrangler_config_uses_durable_object_policy():
    raw = cloudflare.render_wrangler_config("runplz-demo-12345678")
    data = json.loads(raw)
    assert data["name"] == "runplz-demo-12345678"
    assert data["containers"][0]["scheduling_policy"] == "durable_object"
    assert data["containers"][0]["class_name"] == "RunplzRunner"
    assert data["containers"][0]["images"]["job"]["dockerfile"] == "./Dockerfile"
    assert data["durable_objects"]["bindings"][0]["name"] == "RUNNER"


def test_render_worker_source_checks_bearer_auth_and_legacy_bootstrap():
    src = cloudflare.render_worker_source()
    assert "constantTimeEqual" in src
    assert "RUNPLZ_AUTH_TOKEN" in src
    assert "python -m runplz._bootstrap" in src
    assert 'entrypoint: ["sleep", "infinity"]' in src


# ---------------------------------------------------------------------------
# Registry & billed-command guard
# ---------------------------------------------------------------------------


def test_cloudflare_registered_in_registry():
    assert "cloudflare" in registry.names()
    spec = registry.get("cloudflare")
    assert spec.module == "runplz.backends.cloudflare"
    assert spec.listing is not None
    assert spec.listing.default_fan_out is False
    assert "cloudflare" not in registry.ps_names()
    assert "cloudflare" in registry.listable_names()


def test_conftest_guard_blocks_real_wrangler():
    with pytest.raises(RuntimeError, match="tried to run `wrangler`"):
        subprocess.run(["wrangler", "deploy"], check=True)


# ---------------------------------------------------------------------------
# Local fake Cloudflare Worker HTTP server for end-to-end offline tests
# ---------------------------------------------------------------------------


def _make_tar_bytes(files: dict[str, bytes], *, symlink: tuple[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink is not None:
            sym_name, sym_target = symlink
            info = tarfile.TarInfo(name=sym_name)
            info.type = tarfile.SYMTYPE
            info.linkname = sym_target
            tar.addfile(info)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._buf = io.BytesIO(body)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeCloudflareServer:
    """In-memory Cloudflare Worker HTTP transport (no sockets required)."""

    def __init__(self, *, exit_code: int = 0, tar_bytes: bytes | None = None, stall: bool = False):
        self.expected_token: str | None = None
        self.exit_code = exit_code
        self.tar_bytes = (
            tar_bytes if tar_bytes is not None else _make_tar_bytes({"result.txt": b"hello cf\n"})
        )
        self.stall = stall
        self.lock = threading.Lock()
        self.started_runs: dict[str, dict] = {}
        self.killed_runs: list[str] = []
        self.destroyed_runs: list[str] = []
        self.log_polls: dict[str, int] = {}
        self.url = "https://runplz-demo.example.workers.dev"

    def urlopen(self, req, timeout=None):
        auth = req.get_header("Authorization") or ""
        if not self.expected_token or auth != f"Bearer {self.expected_token}":
            raise urllib.error.HTTPError(
                req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"Unauthorized")
            )
        method = req.get_method()
        path = req.selector.split("?")[0]
        parts = [p for p in path.split("/") if p]
        run_id = parts[1]
        action = parts[2]
        if method == "POST" and action == "start":
            payload = json.loads((req.data or b"{}").decode("utf-8"))
            with self.lock:
                self.started_runs[run_id] = payload
                self.log_polls[run_id] = 0
            return _FakeResponse(202, json.dumps({"status": "started"}).encode("utf-8"))
        if method == "POST" and action == "kill":
            with self.lock:
                self.killed_runs.append(run_id)
            return _FakeResponse(200, json.dumps({"killed": True}).encode("utf-8"))
        if method == "POST" and action == "destroy":
            with self.lock:
                self.destroyed_runs.append(run_id)
            return _FakeResponse(200, json.dumps({"destroyed": True}).encode("utf-8"))
        if method == "GET" and action == "logs":
            with self.lock:
                count = self.log_polls.get(run_id, 0) + 1
                self.log_polls[run_id] = count
            if self.stall:
                body = {"status": "running", "offset": 0, "chunk_b64": "", "exitCode": None}
            elif count == 1:
                msg = f"line1 from {run_id}\n".encode()
                body = {
                    "status": "running",
                    "offset": len(msg),
                    "chunk_b64": base64.b64encode(msg).decode("ascii"),
                    "exitCode": None,
                }
            else:
                msg = b"done\n"
                body = {
                    "status": "exited",
                    "offset": 100,
                    "chunk_b64": base64.b64encode(msg).decode("ascii"),
                    "exitCode": self.exit_code,
                }
            return _FakeResponse(200, json.dumps(body).encode("utf-8"))
        if method == "GET" and action == "outputs":
            return _FakeResponse(200, self.tar_bytes)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"Not Found"))

    def close(self):
        return None


def _make_fake_wrangler(server: _FakeCloudflareServer):
    calls: list[list[str]] = []
    lock = threading.Lock()

    def fake_run(cmd, **kwargs):
        with lock:
            calls.append(list(cmd))
        if cmd[:2] == ["wrangler", "deploy"]:
            # Emit a realistic workers.dev URL (we patch _parse_deployed_worker_url to server.url).
            assert kwargs["env"].get("DOCKER_DEFAULT_PLATFORM") == "linux/amd64"
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Published runplz-demo\n  https://runplz-demo.example.workers.dev\n"
            )
        if cmd[:3] == ["wrangler", "secret", "put"]:
            server.expected_token = kwargs["input"]
            return subprocess.CompletedProcess(cmd, 0, stdout="Success!")
        if cmd[:2] == ["wrangler", "delete"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Deleted.")
        raise AssertionError(f"Unexpected command: {cmd}")

    return calls, fake_run


# ---------------------------------------------------------------------------
# End-to-end offline dispatch tests
# ---------------------------------------------------------------------------


def test_cloudflare_dry_run_skips_wrangler(tmp_path, capsys):
    app, fn = _make_app_and_fn(tmp_path, min_cpu=2)
    app.cloudflare_config = CloudflareConfig(dry_run=True)
    app.bind("cloudflare", repo_root=tmp_path)
    fn.remote(x=42)
    out = capsys.readouterr().out
    assert "[dry-run] cloudflare:" in out
    assert "instance=standard-3" in out


def test_cloudflare_run_success_streams_logs_extracts_outputs_and_destroys(tmp_path, capsys):
    # Ensure secret files in the repo are NOT staged into the build context.
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "helper.py").write_text("X = 1\n")

    server = _FakeCloudflareServer()
    calls, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path, min_cpu=1, env={"FOO": "bar"})
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)

        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            fn.remote(x=7)

        out_text = capsys.readouterr().out
        assert "line1 from" in out_text
        assert "done" in out_text
        assert (tmp_path / "out" / "result.txt").read_text() == "hello cf\n"

        assert len(server.started_runs) == 1
        run_id, payload = next(iter(server.started_runs.items()))
        assert payload["instance"] == "standard-2"
        assert payload["env"]["RUNPLZ_FUNCTION"] == "work"
        assert payload["env"]["RUNPLZ_KWARGS"] == '{"x": 7}'
        assert payload["env"]["FOO"] == "bar"
        assert server.destroyed_runs == [run_id]
        # Token file saved with 0600 permissions.
        token_files = list((tmp_path / ".runplz" / "cloudflare").glob("*.json"))
        assert len(token_files) == 1
        assert (token_files[0].stat().st_mode & 0o777) == 0o600
        assert sum(1 for c in calls if c[:2] == ["wrangler", "deploy"]) == 1
    finally:
        server.close()


def test_cloudflare_concurrent_fanout_deploys_once_and_runs_n_containers(tmp_path):
    server = _FakeCloudflareServer()
    calls, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path, min_cpu=0.5)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)

        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = [
                    pool.submit(
                        cloudflare.run,
                        app,
                        fn,
                        [],
                        {"x": i},
                        outputs_dir=f"out/shard-{i}",
                    )
                    for i in range(6)
                ]
                for f in futs:
                    f.result()

        # Critical scale-out invariant: 1 deploy, 6 independent Durable Object containers.
        assert sum(1 for c in calls if c[:2] == ["wrangler", "deploy"]) == 1
        assert len(server.started_runs) == 6
        assert len(server.destroyed_runs) == 6
        for i in range(6):
            assert (tmp_path / "out" / f"shard-{i}" / "result.txt").read_text() == "hello cf\n"
    finally:
        server.close()


def test_cloudflare_nonzero_exit_salvages_outputs_and_raises(tmp_path):
    server = _FakeCloudflareServer(
        exit_code=2,
        tar_bytes=_make_tar_bytes({"partial.txt": b"checkpoint\n"}),
    )
    _, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="exited with code 2"):
                fn.remote()
        assert (tmp_path / "out" / "partial.txt").read_text() == "checkpoint\n"
        assert len(server.destroyed_runs) == 1
    finally:
        server.close()


def test_cloudflare_timeout_kills_run_and_raises(tmp_path):
    server = _FakeCloudflareServer(stall=True)
    _, fake_run = _make_fake_wrangler(server)
    ticks = iter([0.0, 0.0, 999.0])
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.cloudflare_config = CloudflareConfig(max_runtime_seconds=10)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "monotonic", side_effect=lambda: next(ticks, 999.0)),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="exceeded timeout of 10s"):
                fn.remote()
        assert len(server.killed_runs) == 1
    finally:
        server.close()


def test_cloudflare_on_finish_sleep_and_keep_worker_false(tmp_path):
    server = _FakeCloudflareServer()
    calls, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.cloudflare_config = CloudflareConfig(on_finish="sleep", keep_worker=False)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            fn.remote()
        assert server.destroyed_runs == []
        assert any(c[:2] == ["wrangler", "delete"] for c in calls)
    finally:
        server.close()


def test_cloudflare_rejects_unsafe_tar_members(tmp_path):
    # Path traversal member
    bad_tar = _make_tar_bytes({"../escape.txt": b"nope"})
    server = _FakeCloudflareServer(tar_bytes=bad_tar)
    _, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="unsafe tar member"):
                fn.remote()
    finally:
        server.close()

    # Symlink member
    cloudflare.clear_deploy_cache()
    sym_tar = _make_tar_bytes({}, symlink=("badlink", "/etc/passwd"))
    server2 = _FakeCloudflareServer(tar_bytes=sym_tar)
    _, fake_run2 = _make_fake_wrangler(server2)
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run2),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server2.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="tar link member"):
                fn.remote()
    finally:
        server2.close()


def test_cloudflare_rejects_oversized_outputs(tmp_path):
    tar_bytes = _make_tar_bytes({"big.bin": b"x" * 2048})
    server = _FakeCloudflareServer(tar_bytes=tar_bytes)
    _, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_app_and_fn(tmp_path)
        app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
            mock.patch.object(cloudflare, "MAX_OUTPUT_BYTES", 10),
        ):
            with pytest.raises(RuntimeError, match="HTTP transfer limit"):
                fn.remote()
    finally:
        server.close()


def test_cloudflare_deploy_and_secret_failures_raise_clear_errors(tmp_path):
    app, fn = _make_app_and_fn(tmp_path)
    app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)

    with mock.patch.object(
        cloudflare.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["wrangler", "deploy"], 1, stderr="auth failed"),
    ):
        with pytest.raises(RuntimeError, match="`wrangler deploy` failed"):
            fn.remote()

    def fail_secret(cmd, **kwargs):
        if cmd[:2] == ["wrangler", "deploy"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="https://runplz-demo.example.workers.dev"
            )
        return subprocess.CompletedProcess(cmd, 1, stderr="secret denied")

    with mock.patch.object(cloudflare.subprocess, "run", side_effect=fail_secret):
        with pytest.raises(RuntimeError, match="`wrangler secret put RUNPLZ_AUTH_TOKEN` failed"):
            fn.remote()


# ---------------------------------------------------------------------------
# list_jobs (`runplz ps cloudflare`)
# ---------------------------------------------------------------------------


def test_list_jobs_parses_json_apps_and_active_instances():
    apps_json = json.dumps(
        [
            {"id": "app-1", "name": "runplz-demo-deadbeef", "created_at": "2026-12-14T00:00:00Z"},
            {"id": "app-2", "name": "other-worker"},
        ]
    )
    inst_json = json.dumps(
        [
            {
                "id": "inst-1",
                "state": "running",
                "location": "iad",
                "created_at": "2026-12-14T01:00:00Z",
            },
            {"id": "inst-2", "state": "stopped"},
        ]
    )

    def fake_run(cmd, **kwargs):
        assert kwargs["env"].get("CLOUDFLARE_ACCOUNT_ID") == "acct-99"
        if cmd == ["wrangler", "containers", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=apps_json)
        if cmd == ["wrangler", "containers", "instances", "app-1"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=inst_json)
        raise AssertionError(cmd)

    with mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run):
        jobs = registry.list_jobs("cloudflare", account_id="acct-99")

    assert len(jobs) == 1
    assert jobs[0].backend == "cloudflare"
    assert jobs[0].name == "runplz-demo-deadbeef/inst-1"
    assert jobs[0].app == "demo"
    assert jobs[0].status == "running (iad)"


def test_list_jobs_falls_back_to_table_parsing():
    table = (
        "ID      NAME                   STATUS\n"
        "app-9   runplz-etl-0123abcd    deployed\n"
        "app-10  unrelated-app          deployed\n"
    )

    def fake_run(cmd, **kwargs):
        if cmd == ["wrangler", "containers", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=table)
        return subprocess.CompletedProcess(cmd, 0, stdout="[]")

    with mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run):
        jobs = cloudflare.list_jobs()

    assert len(jobs) == 1
    assert jobs[0].name == "runplz-etl-0123abcd"
    assert jobs[0].app == "etl"
    assert jobs[0].status == "deployed"


def test_list_jobs_raises_on_wrangler_failure():
    with mock.patch.object(
        cloudflare.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["wrangler", "containers", "list"], 1, stderr="no auth"
        ),
    ):
        with pytest.raises(RuntimeError, match="`wrangler containers list` failed"):
            cloudflare.list_jobs()


def test_stage_build_context_honors_gitignore_and_secrets_and_keeps_entrypoint(tmp_path):
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.log\njob.py\n")
    (tmp_path / ".env").write_text("API_KEY=secret\n")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "big.bin").write_bytes(b"123")
    (tmp_path / "debug.log").write_text("noise\n")
    (tmp_path / "extra_drop.parquet").write_bytes(b"parquet")
    (tmp_path / "job.py").write_text("print('hi')\n")
    (tmp_path / "lib.py").write_text("VAL = 1\n")

    dest = tmp_path / "_staged"
    dest.mkdir()
    digest = cloudflare._stage_build_context(
        tmp_path,
        dest,
        exclude=("*.parquet",),
        keep_rel=Path("job.py"),
    )
    assert len(digest) == 64
    assert (dest / "job.py").is_file()
    assert (dest / "lib.py").is_file()
    assert not (dest / ".env").exists()
    assert not (dest / "ignored_dir").exists()
    assert not (dest / "debug.log").exists()
    assert not (dest / "extra_drop.parquet").exists()


def test_stage_build_context_handles_symlinks_safely(tmp_path):
    outside = tmp_path.parent / f"outside-{tmp_path.name}.txt"
    outside.write_text("secret outside")
    try:
        (tmp_path / "real.txt").write_text("inside")
        (tmp_path / "good_link.txt").symlink_to(tmp_path / "real.txt")
        (tmp_path / "bad_link.txt").symlink_to(outside)
        (tmp_path / "sub").mkdir()
        (tmp_path / "dir_link").symlink_to(tmp_path / "sub")

        dest = tmp_path / "_staged"
        dest.mkdir()
        cloudflare._stage_build_context(tmp_path, dest, exclude=())
        assert (dest / "good_link.txt").read_text() == "inside"
        assert not (dest / "bad_link.txt").exists()
        assert not (dest / "dir_link").exists()
    finally:
        outside.unlink(missing_ok=True)


def test_http_request_retries_transient_errors_and_surfaces_fatal_errors():
    attempts = {"n": 0}

    def flaky_http(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy")
            )
        return _FakeResponse(200, b'{"ok":true}')

    with (
        mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=flaky_http),
        mock.patch.object(cloudflare.time, "sleep", return_value=None),
    ):
        status, body = cloudflare._http_request(
            "GET", "https://w.workers.dev/runs/r1/logs", auth_token="tok", retries=3
        )
    assert status == 200
    assert body == b'{"ok":true}'
    assert attempts["n"] == 3

    def bad_401(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad auth"))

    with mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=bad_401):
        with pytest.raises(RuntimeError, match="HTTP 401"):
            cloudflare._http_request(
                "POST", "https://w.workers.dev/runs/r1/start", auth_token="bad", retries=2
            )

    def net_err(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    with (
        mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=net_err),
        mock.patch.object(cloudflare.time, "sleep", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="transport error"):
            cloudflare._http_request(
                "GET", "https://w.workers.dev/runs/r1/logs", auth_token="tok", retries=2
            )


def test_parse_deployed_worker_url_and_token_reuse(tmp_path):
    assert (
        cloudflare._parse_deployed_worker_url("Deployed https://abc.sub.workers.dev/\n")
        == "https://abc.sub.workers.dev"
    )
    with pytest.raises(RuntimeError, match="workers.dev"):
        cloudflare._parse_deployed_worker_url("no url here")

    t1 = cloudflare._load_or_create_token(tmp_path, "runplz-demo-11112222")
    t2 = cloudflare._load_or_create_token(tmp_path, "runplz-demo-11112222")
    assert t1 == t2

    # Corrupted token file regenerates a fresh token.
    cloudflare._token_store_path(tmp_path, "runplz-demo-11112222").write_text("{corrupt")
    t3 = cloudflare._load_or_create_token(tmp_path, "runplz-demo-11112222")
    assert t3 != t1 and len(t3) >= 16


def test_download_outputs_warns_near_cap_and_handles_http_and_transport_errors(tmp_path, capsys):
    worker = cloudflare._DeployedWorker("runplz-demo", "https://w.workers.dev", "tok", "hash")
    tar_bytes = _make_tar_bytes({"a.txt": b"0123456789abcdef"})

    with (
        mock.patch.object(
            cloudflare.urllib.request, "urlopen", return_value=_FakeResponse(200, tar_bytes)
        ),
        mock.patch.object(cloudflare, "WARN_OUTPUT_BYTES", 1),
    ):
        cloudflare._download_outputs(worker, "r1", tmp_path / "out")
    assert "warning: Cloudflare output archive" in capsys.readouterr().err
    assert (tmp_path / "out" / "a.txt").read_bytes() == b"0123456789abcdef"

    def fail_http(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 409, "Conflict", {}, io.BytesIO(b"stopped"))

    with mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=fail_http):
        with pytest.raises(RuntimeError, match="HTTP 409"):
            cloudflare._download_outputs(worker, "r1", tmp_path / "out2")

    def fail_net(req, timeout=None):
        raise urllib.error.URLError("reset")

    with mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=fail_net):
        with pytest.raises(RuntimeError, match="transport error"):
            cloudflare._download_outputs(worker, "r1", tmp_path / "out3")


def test_json_parsing_and_worker_name_helpers():
    assert cloudflare._parse_json_rows("not json") is None
    assert cloudflare._parse_json_rows("{bad json") is None
    assert cloudflare._parse_json_rows('{"applications": [{"name": "runplz-x"}]}') == [
        {"name": "runplz-x"}
    ]
    assert cloudflare._parse_json_rows('{"unknown": 1}') is None
    assert cloudflare._split_worker_name("other") == ("", "")
    assert cloudflare._split_worker_name("runplz-custom") == ("custom", "")
    assert cloudflare._split_worker_name("runplz-app-deadbeef") == ("app", "")
    assert (
        cloudflare._derive_worker_name("my_app", "abcdef012345", None) == "runplz-my-app-abcdef01"
    )
    assert cloudflare._derive_worker_name("my_app", "abcdef012345", "custom-name") == "custom-name"


def test_cloudflare_cleanup_and_salvage_warnings_do_not_mask_run_error(tmp_path, capsys):
    server = _FakeCloudflareServer(exit_code=3)
    _, fake_run = _make_fake_wrangler(server)

    def flaky_urlopen(req, timeout=None):
        path = req.selector.split("?")[0]
        if path.endswith("/outputs") or path.endswith("/destroy"):
            raise urllib.error.URLError("down")
        return server.urlopen(req, timeout=timeout)

    app, fn = _make_app_and_fn(tmp_path)
    app.cloudflare_config = CloudflareConfig(keep_worker=False)
    app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)

    def fake_run_with_bad_delete(cmd, **kwargs):
        if cmd[:2] == ["wrangler", "delete"]:
            raise OSError("delete boom")
        return fake_run(cmd, **kwargs)

    with (
        mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run_with_bad_delete),
        mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=flaky_urlopen),
        mock.patch.object(cloudflare.time, "sleep", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="exited with code 3"):
            fn.remote()
    err = capsys.readouterr().err
    assert "failed to salvage outputs" in err
    assert "cleanup request" in err
    assert "failed to delete worker" in err


def test_cloudflare_plain_chunk_logs_and_dockerfile_image_run(tmp_path, capsys):
    df = tmp_path / "Dockerfile"
    df.write_text("FROM python:3.12-slim\n")
    server = _FakeCloudflareServer()
    _, fake_run = _make_fake_wrangler(server)

    orig_urlopen = server.urlopen

    def plain_chunk_urlopen(req, timeout=None):
        if req.selector.split("?")[0].endswith("/logs"):
            return _FakeResponse(
                200,
                json.dumps(
                    {"status": "exited", "offset": 5, "chunk": "hi!\n", "exitCode": 0}
                ).encode(),
            )
        return orig_urlopen(req, timeout=timeout)

    app, fn = _make_app_and_fn(tmp_path, image=Image.from_dockerfile("Dockerfile"))
    app.bind("cloudflare", outputs_dir="out", repo_root=tmp_path)
    with (
        mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
        mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=plain_chunk_urlopen),
        mock.patch.object(cloudflare.time, "sleep", return_value=None),
    ):
        fn.remote()
    assert "hi!" in capsys.readouterr().out
