"""Tests for streamlined storage API, declarative outputs=, and 8-backend runtime wiring (#230)."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, BrevConfig, CloudflareConfig, ColabConfig, Image, bootstrap, storage
from runplz.backends import cloudflare as cf_backend
from runplz.backends import colab as colab_backend
from runplz.backends import local as local_backend
from runplz.backends import modal as modal_backend
from runplz.backends import ssh_common
from runplz.storage import (
    FakeStorageProvider,
    OutputDestination,
    StorageConfigError,
    build_bootstrap_env,
    normalize_outputs,
    plan_transfers,
    read_publication_receipt,
    register_provider,
    rehydrate_runtime_profiles,
    unregister_profile,
    unregister_provider,
    validate_outputs,
)
from runplz.storage.runtime import resolve_host_bind_mount
from runplz.storage.volumes import ResolvedVolume


@pytest.fixture
def clean_profiles():
    created: list[str] = []

    def _track(prof):
        created.append(prof.name)
        return prof

    yield _track
    for name in created:
        unregister_profile(name)


def test_unified_storage_profile_factory_covers_all_schemes(clean_profiles):
    p_s3 = clean_profiles(storage.profile("p-s3", "s3", region="us-west-2", register=True))
    assert p_s3.scheme == "s3" and p_s3.region == "us-west-2"

    p_r2 = clean_profiles(storage.profile("p-r2", "r2", account_id="acct42", register=True))
    assert p_r2.scheme == "r2" and p_r2.account_id == "acct42"

    p_b2 = clean_profiles(storage.profile("p-b2", "b2", region="us-west-004", register=True))
    assert p_b2.scheme == "b2" and p_b2.region == "us-west-004"

    p_gs = clean_profiles(storage.profile("p-gs", "gcs", project="proj-1", register=True))
    assert p_gs.scheme == "gs" and p_gs.project == "proj-1"

    p_shared = clean_profiles(
        storage.profile("p-shared", "shared", roots={"gpu-1": "/gpfs/work"}, register=True)
    )
    assert p_shared.scheme == "shared"

    p_ssh = clean_profiles(storage.profile("p-ssh", "sftp", host="box.example.com", register=True))
    assert p_ssh.scheme == "sftp"

    p_http = clean_profiles(storage.profile("p-http", "http", register=True))
    assert p_http.scheme == "http"

    # replace=True updates cleanly
    updated = clean_profiles(
        storage.profile("p-s3", "s3", region="eu-west-1", register=True, replace=True)
    )
    assert storage.get_profile("p-s3").region == "eu-west-1"
    assert updated.region == "eu-west-1"

    with pytest.raises(StorageConfigError, match="non-empty scheme"):
        storage.profile("bad", "")
    with pytest.raises(StorageConfigError, match="Unsupported profile scheme"):
        storage.profile("bad", "ftp")


def test_storage_output_factory_and_normalize_and_bind_validation(tmp_path, clean_profiles):
    clean_profiles(storage.profile("out-r2", "r2", account_id="acct9", register=True))
    out = storage.output(
        "r2://bucket/runs",
        name="archive",
        profile="out-r2",
        include=("*.csv",),
        exclude=("*.tmp",),
        required=True,
    )
    roundtripped = OutputDestination.from_dict(out.to_dict())
    assert roundtripped == out

    # Ergonomic shapes
    assert normalize_outputs("fn", None) == ()
    single = normalize_outputs("fn", "memory://b/out")
    assert len(single) == 1 and single[0].name == "default"
    as_dict = normalize_outputs(
        "fn",
        {
            "full": "memory://b/full",
            "meta": storage.output("memory://b/meta", collection_profile="metadata"),
        },
    )
    assert [d.name for d in as_dict] == ["full", "meta"]
    as_list = normalize_outputs("fn", ["memory://b/a", out])
    assert [d.name for d in as_list] == ["output-0", "archive"]

    # Errors on conflicting or duplicate names / bad shapes
    with pytest.raises(ValueError, match="conflicts with outputs key"):
        normalize_outputs("fn", {"other": out})
    with pytest.raises(ValueError, match="duplicate output destination name"):
        normalize_outputs("fn", [out, out])
    with pytest.raises(ValueError, match="non-empty strings"):
        normalize_outputs("fn", {"": "memory://b/a"})
    with pytest.raises(ValueError, match="must be a URI/StorageRef"):
        normalize_outputs("fn", 123)
    with pytest.raises(ValueError, match="must be a URI/Path/StorageRef"):
        normalize_outputs("fn", [123])

    # Bind-time validation rejects read-only https:// outputs before provisioning
    app = App("out-val")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, outputs="https://example.com/readonly")
    def bad_out():
        pass

    with pytest.raises(ValueError, match="does not support writes"):
        app.bind("local", repo_root=tmp_path)

    # Valid writable output passes bind on every backend
    app2 = App("out-ok")

    @app2.function(image=img, outputs={"archive": out})
    def good_out():
        pass

    app2.bind("ssh", host="gpu.example.com", repo_root=tmp_path)
    app2.bind("colab", repo_root=tmp_path)
    app2.bind("local", repo_root=tmp_path)


def test_rehydrate_runtime_profiles_errors():
    with pytest.raises(StorageConfigError, match="Invalid RUNPLZ_STORAGE_PROFILES JSON"):
        rehydrate_runtime_profiles("{not json")
    with pytest.raises(StorageConfigError, match="must decode to a JSON list"):
        rehydrate_runtime_profiles('{"a": 1}')


def test_bootstrap_rehydrates_profiles_and_publishes_outputs(tmp_path, monkeypatch, clean_profiles):
    fake_mem = FakeStorageProvider(name="testmem", schemes=("testmem",))
    register_provider(fake_mem, replace=True)
    try:
        prof = storage.StorageProfile(
            name="remote-prof",
            provider="testmem",
            scheme="testmem",
            endpoint="https://example.invalid",
        )
        # Simulate a job script that relies on a submitter-registered named profile
        script = tmp_path / "job.py"
        script.write_text(
            "import os\n"
            "from pathlib import Path\n"
            "from runplz import App, Image, storage\n"
            "app = App('demo')\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def run_job():\n"
            "    p = storage.get_profile('remote-prof')\n"
            "    assert p.endpoint == 'https://example.invalid'\n"
            "    out = Path(os.environ['RUNPLZ_OUT'])\n"
            "    (out / 'metrics.json').write_text('{\"acc\": 0.99}')\n"
            "    (out / 'big.bin').write_bytes(b'hello-world')\n"
            "    return 'done'\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        dest = storage.output(
            "testmem://bucket/published",
            name="summary",
            include=("*.json",),
        )
        env = build_bootstrap_env(
            script_path=str(script),
            function_name="run_job",
            args=[],
            kwargs={},
            out_path=str(out_dir),
            run_id="run123",
            outputs=(dest,),
        )
        # Inject profile payload (simulating fresh worker process where profile wasn't registered)
        env["RUNPLZ_STORAGE_PROFILES"] = json.dumps([prof.to_dict()])
        unregister_profile("remote-prof")
        clean_profiles(prof)
        for k, v in env.items():
            monkeypatch.setenv(k, v)

        bootstrap.main()

        receipt = read_publication_receipt(out_dir / ".runplz" / "publication.json")
        assert receipt.run_id == "run123"
        assert receipt.compute_status == "succeeded"
        assert receipt.delivery_ok is True
        assert len(receipt.destinations) == 1
        assert [f.path for f in receipt.destinations[0].files] == ["metrics.json"]
    finally:
        unregister_provider("testmem")


def test_bootstrap_surfaces_required_output_publication_failure(tmp_path, monkeypatch):
    failing = FakeStorageProvider(name="failmem", schemes=("failmem",))
    for _ in range(4):
        failing.inject_fault("put", storage.StorageTransientError("simulated upload error"))
    register_provider(failing, replace=True)
    try:
        script = tmp_path / "job.py"
        script.write_text(
            "import os\n"
            "from pathlib import Path\n"
            "from runplz import App, Image\n"
            "app = App('demo')\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def ok_job():\n"
            "    (Path(os.environ['RUNPLZ_OUT']) / 'a.txt').write_text('x')\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def boom_job():\n"
            "    (Path(os.environ['RUNPLZ_OUT']) / 'a.txt').write_text('x')\n"
            "    raise ValueError('user boom')\n",
            encoding="utf-8",
        )
        dest = storage.output("failmem://bucket/out", name="req", required=True)
        out_dir = tmp_path / "out1"
        out_dir.mkdir()
        env = build_bootstrap_env(
            script_path=str(script),
            function_name="ok_job",
            args=[],
            kwargs={},
            out_path=str(out_dir),
            run_id="r-fail",
            outputs=(dest,),
        )
        for k, v in env.items():
            monkeypatch.setenv(k, v)

        with pytest.raises(RuntimeError, match="Direct output publication failed"):
            bootstrap.main()
        receipt = read_publication_receipt(out_dir / ".runplz" / "publication.json")
        assert receipt.compute_status == "succeeded"
        assert receipt.delivery_ok is False

        # When user code fails, the user exception wins and receipt records compute_status='failed'
        out_dir2 = tmp_path / "out2"
        out_dir2.mkdir()
        env2 = build_bootstrap_env(
            script_path=str(script),
            function_name="boom_job",
            args=[],
            kwargs={},
            out_path=str(out_dir2),
            run_id="r-boom",
            outputs=(dest,),
        )
        for k, v in env2.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(ValueError, match="user boom"):
            bootstrap.main()
        receipt2 = read_publication_receipt(out_dir2 / ".runplz" / "publication.json")
        assert receipt2.compute_status == "failed"
    finally:
        unregister_provider("failmem")


def test_local_backend_passes_profiles_and_outputs(tmp_path, clean_profiles):
    clean_profiles(storage.profile("loc-r2", "r2", account_id="acct1", register=True))
    script = tmp_path / "job.py"
    script.write_text("# dummy\n")
    app = App("loc")
    app.repo_root = tmp_path

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        outputs=storage.output("r2://b/out", profile="loc-r2"),
    )
    def fn():
        pass

    fn.module_file = str(script)
    captured: list[list[str]] = []

    def fake_run(cmd, **kw):
        captured.append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="sha256:" + "a" * 64)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(local_backend.subprocess, "run", side_effect=fake_run),
        mock.patch.object(local_backend, "_nvidia_available", return_value=False),
    ):
        local_backend.run(app, fn, [], {}, build=False, outputs_dir="out")

    docker_cmd = [c for c in captured if c[:2] == ["docker", "run"]][0]
    env_vals = [docker_cmd[i + 1] for i, tok in enumerate(docker_cmd) if tok == "-e"]
    assert any(v.startswith("RUNPLZ_STORAGE_PROFILES=") for v in env_vals)
    assert any(v.startswith("RUNPLZ_OUTPUTS=") for v in env_vals)
    assert any(v.startswith("RUNPLZ_RUN_ID=") for v in env_vals)


def test_ssh_common_wires_volumes_profiles_outputs_and_bind_mounts(tmp_path, clean_profiles):
    clean_profiles(
        storage.profile("gpfs", "shared", roots={"gpu-box": "/gpfs/datasets"}, register=True)
    )
    clean_profiles(storage.profile("out-r2", "r2", account_id="acct7", register=True))

    script = tmp_path / "job.py"
    script.write_text("# dummy\n")
    app = App("ssh-test", brev_config=BrevConfig())
    app.repo_root = tmp_path

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={
            "/data": storage.volume("shared://gpfs/ref", profile="gpfs", access="ro"),
            "/scratch-in": storage.volume("memory://b/in", mode="stage", access="ro"),
        },
        outputs={"pub": storage.output("r2://b/out", profile="out-r2")},
    )
    def fn():
        pass

    fn.module_file = str(script)

    # Verify host bind mount resolution directly
    rv = ResolvedVolume(
        target="/data",
        source=storage.ref("shared://gpfs/ref", profile="gpfs"),
        access="ro",
        delivery="mount",
        write_visibility="readonly",
    )
    assert resolve_host_bind_mount(rv, worker_id="gpu-box") == "/gpfs/datasets/ref:/data:ro"

    rv_worker = ResolvedVolume(
        target="/local-cache",
        source=storage.ref("worker:///var/cache/data"),
        access="rw",
        delivery="mount",
        write_visibility="live",
    )
    assert resolve_host_bind_mount(rv_worker) == "/var/cache/data:/local-cache:rw"

    # default_root fallback, missing root error, and traversal rejection
    clean_profiles(
        storage.profile(
            "gpfs-default", "shared", roots={}, default_root="/mnt/shared", register=True
        )
    )
    rv_def = ResolvedVolume(
        target="/shared-def",
        source=storage.ref("shared://gpfs/sub", profile="gpfs-default"),
        access="ro",
        delivery="mount",
        write_visibility="readonly",
    )
    assert (
        resolve_host_bind_mount(rv_def, worker_id="unknown-node")
        == "/mnt/shared/sub:/shared-def:ro"
    )

    rv_missing_root = ResolvedVolume(
        target="/shared-none",
        source=storage.ref("shared://gpfs/sub"),
        access="ro",
        delivery="mount",
        write_visibility="readonly",
    )
    with pytest.raises(StorageConfigError, match="No shared filesystem root"):
        resolve_host_bind_mount(rv_missing_root, worker_id="unknown-node")

    captured_docker: dict[str, object] = {}
    captured_rsync: dict[str, object] = {}

    def fake_run_container_detached(**kw):
        captured_docker.update(kw)

    def fake_rsync_down(target, host_out, **kw):
        captured_rsync.update(kw)

    with (
        mock.patch.object(ssh_common, "prepare_remote_run"),
        mock.patch.object(ssh_common, "ensure_remote_rsync"),
        mock.patch.object(ssh_common, "rsync_up"),
        mock.patch.object(ssh_common, "check_preconditions"),
        mock.patch.object(ssh_common, "ensure_docker"),
        mock.patch.object(ssh_common, "remote_has_nvidia", return_value=False),
        mock.patch.object(ssh_common, "build_image"),
        mock.patch.object(
            ssh_common, "run_container_detached", side_effect=fake_run_container_detached
        ),
        mock.patch.object(ssh_common, "stream_and_wait", return_value=0),
        mock.patch.object(ssh_common, "rsync_down", side_effect=fake_rsync_down),
        mock.patch.object(ssh_common, "ssh_capture", return_value=""),
    ):
        ssh_common.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="gpu-box",
            backend="ssh",
            outputs_dir="out",
            mode="docker",
        )

    assert captured_docker["bind_mounts"] == ["/gpfs/datasets/ref:/data:ro"]
    assert len(captured_docker["staged_volumes"]) == 1  # type: ignore[arg-type]
    assert captured_rsync["metadata_only"] is True

    # Native/container mode rejects host bind mount cleanly instead of silently ignoring it
    with (
        mock.patch.object(ssh_common, "prepare_remote_run"),
        mock.patch.object(ssh_common, "ensure_remote_rsync"),
        mock.patch.object(ssh_common, "rsync_up"),
        mock.patch.object(ssh_common, "check_preconditions"),
        mock.patch.object(ssh_common, "fetch_failure_tail", return_value=""),
        mock.patch.object(ssh_common, "rsync_down"),
        pytest.raises(ValueError, match="require Docker mode"),
    ):
        ssh_common.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="gpu-box",
            backend="ssh",
            outputs_dir="out",
            mode="native",
        )

    # Verify container/native shell exports carry profiles, volumes, and outputs
    exports = ssh_common._shell_bootstrap_exports(
        function=fn,
        args=[1],
        kwargs={"k": "v"},
        remote_run=None,
        staged_volumes=captured_docker["staged_volumes"],
    )
    assert "RUNPLZ_STORAGE_PROFILES=" in exports
    assert "RUNPLZ_VOLUMES=" in exports
    assert "RUNPLZ_OUTPUTS=" in exports


def test_ssh_common_rsync_down_metadata_only_adds_filters(tmp_path):
    cmds: list[list[str]] = []
    with (
        mock.patch.object(ssh_common, "_record_remote_event"),
        mock.patch.object(ssh_common, "_record_local_event"),
        mock.patch.object(ssh_common, "run_local", side_effect=lambda cmd, **kw: cmds.append(cmd)),
    ):
        ssh_common.rsync_down("gpu-box", tmp_path, metadata_only=True)
    assert "--include=.runplz/" in cmds[0]
    assert "--include=.runplz/***" in cmds[0]
    assert "--exclude=*" in cmds[0]


def test_modal_cloudflare_and_colab_wire_profiles_volumes_and_outputs(tmp_path, clean_profiles):
    clean_profiles(storage.profile("p-r2", "r2", account_id="acct9", register=True))
    script = tmp_path / "job.py"
    script.write_text("# dummy\n")

    # 1. Modal
    app_m = App("m-out")
    app_m.repo_root = tmp_path

    @app_m.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={"/in": storage.volume("memory://b/in", mode="stage", access="ro")},
        outputs=storage.output("r2://b/out", profile="p-r2"),
    )
    def m_fn():
        pass

    m_fn.module_file = str(script)
    captured_modal: dict[str, str] = {}

    def fake_modal_run(cmd, **kw):
        ep = Path(cmd[-1].split("::", 1)[0])
        captured_modal["src"] = ep.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    fake_modal = mock.MagicMock()
    with (
        mock.patch.dict("sys.modules", {"modal": fake_modal}),
        mock.patch.object(modal_backend.subprocess, "run", side_effect=fake_modal_run),
        mock.patch.object(modal_backend, "_extract_tar"),
    ):
        modal_backend.run(app_m, m_fn, [], {}, outputs_dir="out")

    assert "RUNPLZ_STORAGE_PROFILES" in captured_modal["src"]
    assert "RUNPLZ_VOLUMES" in captured_modal["src"]
    assert "RUNPLZ_OUTPUTS" in captured_modal["src"]
    assert 'if _CONTAINER_ENV.get("RUNPLZ_OUTPUTS"):' in captured_modal["src"]

    # 2. Cloudflare
    app_cf = App("cf-out", cloudflare_config=CloudflareConfig(account_id="acct9"))
    app_cf.repo_root = tmp_path

    @app_cf.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={"/in": storage.volume("memory://b/in", mode="stage", access="ro")},
        outputs=storage.output("r2://b/out", profile="p-r2"),
    )
    def cf_fn():
        pass

    cf_fn.module_file = str(script)
    start_envs: list[dict] = []
    dl_calls: list[dict] = []
    fake_worker = cf_backend._DeployedWorker(
        worker_name="runplz-cf-out",
        url="https://worker.example",
        auth_token="tok",
        content_hash="abc",
    )

    def fake_http(method, url, *, auth_token, json_body=None, **kw):
        if url.endswith("/start"):
            start_envs.append(json_body["env"])
            return (200, b"{}")
        if "/logs" in url:
            return (200, json.dumps({"offset": 0, "status": "exited", "exitCode": 0}).encode())
        return (200, b"{}")

    with (
        mock.patch.object(cf_backend, "_ensure_deployed", return_value=fake_worker),
        mock.patch.object(cf_backend, "_http_request", side_effect=fake_http),
        mock.patch.object(
            cf_backend,
            "_download_outputs",
            side_effect=lambda w, rid, out, **kw: dl_calls.append(kw),
        ),
        mock.patch.object(cf_backend, "_best_effort_post"),
    ):
        cf_backend.run(app_cf, cf_fn, [], {}, outputs_dir="out")

    assert "RUNPLZ_STORAGE_PROFILES" in start_envs[0]
    assert "RUNPLZ_VOLUMES" in start_envs[0]
    assert "RUNPLZ_OUTPUTS" in start_envs[0]
    assert dl_calls == [{"metadata_only": True}]
    assert "metadata_only" in cf_backend.render_worker_source()

    # 3. Colab (dry_run exercises full worker template assembly + volume resolution)
    app_cb = App("cb-out", colab_config=ColabConfig(dry_run=True))
    app_cb.repo_root = tmp_path

    @app_cb.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={"/in": storage.volume("memory://b/in", mode="stage", access="ro")},
        outputs=storage.output("r2://b/out", profile="p-r2"),
    )
    def cb_fn():
        pass

    cb_fn.module_file = str(script)
    captured_worker: dict[str, str] = {}
    orig_write = Path.write_text

    def spy_write(self, data, *a, **kw):
        if self.name == "runner.py":
            captured_worker["runner"] = data
        return orig_write(self, data, *a, **kw)

    with mock.patch.object(Path, "write_text", spy_write):
        colab_backend.run(app_cb, cb_fn, [], {}, outputs_dir="out")

    assert "RUNPLZ_STORAGE_PROFILES" in captured_worker["runner"]
    assert "RUNPLZ_VOLUMES" in captured_worker["runner"]
    assert "RUNPLZ_OUTPUTS" in captured_worker["runner"]


def test_colab_worker_packs_metadata_only_when_outputs_declared(tmp_path):
    """Execute the generated Colab _pack_out_dir logic with RUNPLZ_OUTPUTS set."""
    out_dir = tmp_path / "out"
    (out_dir / ".runplz").mkdir(parents=True)
    (out_dir / ".runplz" / "publication.json").write_text('{"ok": true}')
    (out_dir / "runplz-job.log").write_text("log line\n")
    (out_dir / "huge.bin").write_bytes(b"0" * 4096)

    tar_path = tmp_path / "out.tar.gz"
    worker_src = colab_backend._WORKER_TEMPLATE.format(
        workspace=str(tmp_path / "ws"),
        out_dir=str(out_dir),
        repo_tar=str(tmp_path / "repo.tar.gz"),
        out_tar=str(tar_path),
        result_json=str(tmp_path / "result.json"),
        done_flag=str(tmp_path / "done"),
        image_ops=[],
        container_env={"RUNPLZ_OUTPUTS": "[]"},
        preconditions={},
        timeout=30,
    )
    # Extract and execute just _pack_out_dir from the generated worker script
    ns: dict[str, object] = {}
    exec(worker_src.split("def _main()")[0], ns)
    ns["_pack_out_dir"](str(out_dir), str(tar_path))  # type: ignore[operator]

    with tarfile.open(tar_path, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers())
    assert ".runplz/publication.json" in names
    assert "runplz-job.log" in names
    assert "huge.bin" not in names


def test_plan_transfers_includes_declarative_outputs(clean_profiles):
    clean_profiles(storage.profile("plan-r2", "r2", account_id="acct1", register=True))
    dest = storage.output("r2://b/published", name="pub", profile="plan-r2")
    plan = plan_transfers("modal", {}, fn_name="train", outputs=(dest,))
    assert plan.ok is True
    assert len(plan.transfers) == 1
    assert plan.transfers[0].target_path == "/out#pub"
    assert plan.transfers[0].strategy == "publish"
    assert plan.transfers[0].source_uri == "r2://b/published/"
    assert validate_outputs((dest,)) is None
    _ = io.BytesIO()


def test_typed_rpc_args_roundtrip_and_bootstrap_rehydration(tmp_path, monkeypatch, clean_profiles):
    clean_profiles(storage.profile("rpc-r2", "r2", account_id="acct77", register=True))
    ref = storage.ref("r2://bucket/in.parquet", profile="rpc-r2")
    vol = storage.volume(ref, access="ro", mode="stage")
    dest = storage.output("r2://bucket/out", name="res", profile="rpc-r2")
    receipt = storage.PublicationReceipt(
        run_id="r1",
        attempt_id="a1",
        compute_status="succeeded",
        compute_exit_code=0,
        destinations=(
            storage.DestinationStatus(
                name="res",
                status="published",
                required=True,
                retention="retain",
                target_uri="r2://bucket/out/",
                target_profile="rpc-r2",
                files=(
                    storage.PublishedFile(
                        path="m.json",
                        size=2,
                        sha256="sha256:" + "0" * 64,
                        uri="r2://bucket/out/m.json",
                        profile="rpc-r2",
                    ),
                ),
            ),
        ),
    )

    # Plain JSON values are unchanged byte-for-byte
    plain = [1, "a", {"k": [True, None, 3.5]}]
    assert storage.encode_rpc_value(plain) == plain
    assert storage.decode_rpc_value(plain) == plain

    # Nested storage descriptors round-trip faithfully
    nested = {"ref": ref, "vol": vol, "dest": dest, "receipt": receipt, "pair": (ref, [dest])}
    encoded = json.dumps(storage.encode_rpc_value(nested))
    decoded = storage.decode_rpc_value(json.loads(encoded))
    assert decoded["ref"] == ref
    assert decoded["vol"] == vol
    assert decoded["dest"] == dest
    assert decoded["receipt"] == receipt
    assert decoded["pair"] == [ref, [dest]]

    # Security / error guards
    with pytest.raises(ValueError, match="Reserved key"):
        storage.encode_rpc_value({"__runplz_type__": "StorageRef", "data": {}})
    with pytest.raises(StorageConfigError, match="Unknown tagged RPC type"):
        storage.decode_rpc_value({"__runplz_type__": "Bogus", "data": {}})

    # App._dispatch / _ensure_json_safe accepts typed refs and still rejects closures
    app = App("rpc-app")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img)
    def stage2(inp, prev=None):
        return (inp, prev)

    app.bind("local", repo_root=tmp_path)
    with pytest.raises(TypeError, match="JSON-serializable"):
        stage2.remote(lambda x: x)

    # build_remote_run_manifest stays JSON-serializable with StorageRef args
    rctx = ssh_common.make_remote_run_context(backend="ssh", target="box", function_name="stage2")
    manifest = ssh_common.build_remote_run_manifest(
        remote_run=rctx,
        repo=tmp_path,
        outputs_dir="out",
        args=[ref],
        kwargs={"prev": receipt},
        env={},
    )
    assert json.loads(json.dumps(manifest))["args"][0]["__runplz_type__"] == "StorageRef"

    # End-to-end bootstrap.main() delivers real StorageRef + PublicationReceipt instances
    script = tmp_path / "rpc_job.py"
    script.write_text(
        "from runplz import App, Image, storage\n"
        "app = App('rpc')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
        "def consume(inp, *, prev):\n"
        "    assert isinstance(inp, storage.StorageRef)\n"
        "    assert inp.uri == 'r2://bucket/in.parquet'\n"
        "    assert isinstance(prev, storage.PublicationReceipt)\n"
        "    assert prev.run_id == 'r1'\n"
        "    assert storage.get_profile('rpc-r2').account_id == 'acct77'\n"
        "    return inp.uri\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rpc"
    out_dir.mkdir()
    env = build_bootstrap_env(
        script_path=str(script),
        function_name="consume",
        args=[ref],
        kwargs={"prev": receipt},
        out_path=str(out_dir),
    )
    assert "RUNPLZ_STORAGE_PROFILES" in env
    unregister_profile("rpc-r2")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    bootstrap.main()
