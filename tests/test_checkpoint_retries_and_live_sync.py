"""Tests for checkpoint-aware Retries (#274) and Colab live sync / receipts (#273)."""

from __future__ import annotations

import io
import json
import signal
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import (
    App,
    ColabConfig,
    Image,
    JobTimeoutError,
    OutOfMemoryError,
    PreemptedError,
    Retries,
    bootstrap,
    cli,
    storage,
)
from runplz.backends import colab, registry
from runplz.storage.runtime import (
    PeriodicDirSyncer,
    build_bootstrap_env,
    coerce_sync_ref,
    resolve_dispatch_secrets,
    sync_dir_from_uri,
    sync_dir_to_uri,
)


def _write_tar(dest: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(dest, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_retries_checkpoint_validation_and_attempt_metadata_env(tmp_path: Path):
    with pytest.raises(ValueError, match="checkpoint_uri"):
        Retries(checkpoint_uri="   ")
    with pytest.raises(ValueError, match="checkpoint_uri"):
        Retries(checkpoint_uri=123)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        Retries(checkpoint_interval=-1)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        Retries(checkpoint_interval=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="checkpoint_dir"):
        Retries(checkpoint_dir="  ")

    script = tmp_path / "train.py"
    script.write_text("# train\n", encoding="utf-8")
    ckpt_remote = tmp_path / "remote_ckpts"
    app = App("ckpt-retry")

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        min_memory=8,
        retries=Retries(
            3,
            delay=0.0,
            checkpoint_uri=str(ckpt_remote),
            checkpoint_interval=60,
            checkpoint_dir="/tmp/my-ckpts",
        ),
    )
    def train():
        return "ok"

    train.module_file = str(script)
    seen_envs: list[dict[str, str]] = []

    def fake_run(_app, fn, args, kwargs, **kw):
        seen_envs.append(dict(fn.env))
        n = len(seen_envs)
        if n == 1:
            raise PreemptedError("spot reclaimed")
        if n == 2:
            raise OutOfMemoryError("cgroup oom")
        if n == 3:
            raise JobTimeoutError("wall timeout")
        return "done"

    app.bind("local", repo_root=tmp_path)
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        assert train.remote() == "done"

    assert [e["RUNPLZ_ATTEMPT"] for e in seen_envs] == ["1", "2", "3", "4"]
    assert all(e["RUNPLZ_MAX_ATTEMPTS"] == "4" for e in seen_envs)
    assert "RUNPLZ_PREV_FAILURE" not in seen_envs[0]
    assert seen_envs[1]["RUNPLZ_PREV_FAILURE"] == "preempted"
    assert seen_envs[2]["RUNPLZ_PREV_FAILURE"] == "oom"
    assert seen_envs[3]["RUNPLZ_PREV_FAILURE"] == "timeout"
    assert seen_envs[0]["RUNPLZ_CHECKPOINT_DIR"] == "/tmp/my-ckpts"
    assert seen_envs[0]["RUNPLZ_CHECKPOINT_URI"].startswith("file://")
    # Original Function.env was never mutated
    assert "RUNPLZ_ATTEMPT" not in train.env

    # Single-attempt (max_retries=0) with checkpoint_uri still injects checkpoint env
    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        retries=Retries(0, checkpoint_uri=str(ckpt_remote)),
    )
    def resume_once():
        return "resumed"

    resume_once.module_file = str(script)
    seen_once: list[dict[str, str]] = []

    def fake_once(_app, fn, args, kwargs, **kw):
        seen_once.append(dict(fn.env))
        return "resumed"

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_once)):
        assert resume_once.remote() == "resumed"
    assert seen_once[0]["RUNPLZ_ATTEMPT"] == "1"
    assert seen_once[0]["RUNPLZ_MAX_ATTEMPTS"] == "1"
    assert "RUNPLZ_CHECKPOINT_REF" in seen_once[0]


def test_checkpoint_uri_auto_forwards_r2_credentials_and_profiles(tmp_path: Path):
    storage.profile("ckpt-r2", "r2", account_id="acct99", register=True, replace=True)
    try:
        app = App("ckpt-sec")
        ref = storage.ref("r2://models/exp1/ckpts", profile="ckpt-r2")

        @app.function(
            image=Image.from_registry("python:3.12-slim"),
            retries=Retries(2, checkpoint_uri=ref),
        )
        def train():
            return "ok"

        names, sec = resolve_dispatch_secrets(
            train,
            environ={"R2_ACCESS_KEY_ID": "ak-ckpt", "R2_SECRET_ACCESS_KEY": "sk-ckpt"},
        )
        assert set(names) == {"R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"}
        assert sec["R2_ACCESS_KEY_ID"] == "ak-ckpt"

        cloned = train._with_attempt_env(train, attempt=1, policy=train.retries)
        b_env = build_bootstrap_env(
            script_path="/app/train.py",
            function_name="train",
            args=[],
            kwargs={},
            out_path="/out",
            user_env=cloned.env,
        )
        assert "RUNPLZ_STORAGE_PROFILES" in b_env
        assert "ckpt-r2" in b_env["RUNPLZ_STORAGE_PROFILES"]
    finally:
        storage.unregister_profile("ckpt-r2")


def test_sync_dir_roundtrip_incremental_and_bootstrap_resume_across_attempts(
    tmp_path: Path, monkeypatch
):
    # 1. coerce_sync_ref handles drive://, POSIX path, and invalid inputs
    drive_ref = coerce_sync_ref("drive://MyDrive/exp1/ckpt", drive_mount_point="/content/drive")
    assert drive_ref.scheme == "file"
    assert drive_ref.location.rstrip("/") == "/content/drive/MyDrive/exp1/ckpt"
    with pytest.raises(Exception, match="non-empty"):
        coerce_sync_ref("   ")
    with pytest.raises(Exception, match="Unsupported"):
        coerce_sync_ref(123)

    # 2. Incremental sync_dir_to_uri / sync_dir_from_uri with pattern filtering
    local_dir = tmp_path / "src_ckpt"
    remote_dir = tmp_path / "remote_ckpt"
    local_dir.mkdir()
    (local_dir / "latest.pt").write_bytes(b"weights-v1")
    (local_dir / "metrics.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
    (local_dir / "ignore.bin").write_bytes(b"skip")
    (local_dir / ".runplz-tmp-abc").write_bytes(b"partial")

    state: dict[str, tuple[int, ...]] = {}
    assert (
        sync_dir_to_uri(local_dir, str(remote_dir), include=("*.pt", "*.jsonl"), state=state) == 2
    )
    # Second call uploads 0 unchanged files
    assert (
        sync_dir_to_uri(local_dir, str(remote_dir), include=("*.pt", "*.jsonl"), state=state) == 0
    )
    assert not (remote_dir / "ignore.bin").exists()
    assert not (remote_dir / ".runplz-tmp-abc").exists()

    restored_dir = tmp_path / "restored"
    assert sync_dir_from_uri(str(remote_dir), restored_dir) == 2
    assert (restored_dir / "latest.pt").read_bytes() == b"weights-v1"
    # Missing remote prefix restores 0 cleanly
    assert sync_dir_from_uri(str(tmp_path / "nonexistent"), tmp_path / "empty_dest") == 0

    # 3. End-to-end bootstrap.main(): attempt 1 writes checkpoint & fails; attempt 2 restores it!
    job_script = tmp_path / "train_job.py"
    job_script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('ckpt-e2e')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
        "def train():\n"
        "    ckpt_dir = Path(os.environ['RUNPLZ_CHECKPOINT_DIR'])\n"
        "    out_dir = Path(os.environ['RUNPLZ_OUT'])\n"
        "    attempt = int(os.environ['RUNPLZ_ATTEMPT'])\n"
        "    latest = ckpt_dir / 'latest.pt'\n"
        "    if attempt == 1:\n"
        "        latest.write_text('epoch=5', encoding='utf-8')\n"
        "        (out_dir / 'train.jsonl').write_text('step=5\\n', encoding='utf-8')\n"
        "        raise RuntimeError('simulated preemption')\n"
        "    resumed = latest.read_text(encoding='utf-8')\n"
        "    (out_dir / 'train.jsonl').write_text('step=10\\n', encoding='utf-8')\n"
        "    return {'resumed_from': resumed, 'prev': os.environ.get('RUNPLZ_PREV_FAILURE')}\n",
        encoding="utf-8",
    )
    ckpt_store = tmp_path / "store_ckpt"
    out_sync_store = tmp_path / "store_out"

    # Attempt 1 (fresh ephemeral worker dirs)
    out1 = tmp_path / "worker1_out"
    out1.mkdir()
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(job_script))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "train")
    monkeypatch.setenv("RUNPLZ_OUT", str(out1))
    monkeypatch.setenv("RUNPLZ_ATTEMPT", "1")
    monkeypatch.setenv("RUNPLZ_MAX_ATTEMPTS", "2")
    monkeypatch.delenv("RUNPLZ_PREV_FAILURE", raising=False)
    monkeypatch.delenv("RUNPLZ_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("RUNPLZ_CHECKPOINT_URI", str(ckpt_store))
    monkeypatch.setenv("RUNPLZ_CHECKPOINT_INTERVAL", "0")
    monkeypatch.setenv("RUNPLZ_SYNC_OUTPUTS_URI", str(out_sync_store))
    monkeypatch.setenv("RUNPLZ_SYNC_OUTPUTS_INTERVAL", "0")
    monkeypatch.setenv("RUNPLZ_SYNC_OUTPUTS_PATTERNS", '["*.jsonl"]')
    with pytest.raises(RuntimeError, match="simulated preemption"):
        bootstrap.main()
    # Checkpoint & live outputs were flushed in finally even though attempt 1 failed!
    assert (ckpt_store / "latest.pt").read_text(encoding="utf-8") == "epoch=5"
    assert (out_sync_store / "train.jsonl").read_text(encoding="utf-8") == "step=5\n"

    # Attempt 2 on a brand-new empty worker dir restores latest.pt automatically!
    out2 = tmp_path / "worker2_out"
    out2.mkdir()
    monkeypatch.setenv("RUNPLZ_OUT", str(out2))
    monkeypatch.setenv("RUNPLZ_ATTEMPT", "2")
    monkeypatch.setenv("RUNPLZ_PREV_FAILURE", "preempted")
    monkeypatch.delenv("RUNPLZ_CHECKPOINT_DIR", raising=False)
    bootstrap.main()
    res_data = json.loads((out2 / ".runplz" / "result.json").read_text(encoding="utf-8"))
    assert res_data["value"] == {"resumed_from": "epoch=5", "prev": "preempted"}
    assert (out_sync_store / "train.jsonl").read_text(encoding="utf-8") == "step=10\n"

    # PeriodicDirSyncer background loop & error tolerance + SIGTERM flush test
    bg_src = tmp_path / "bg_src"
    bg_dst = tmp_path / "bg_dst"
    bg_src.mkdir()
    (bg_src / "step.txt").write_text("1", encoding="utf-8")
    syncer = PeriodicDirSyncer(bg_src, str(bg_dst), interval_s=0.05, label="test-bg")
    syncer.start()
    time.sleep(0.12)
    syncer.stop()
    assert (bg_dst / "step.txt").read_text(encoding="utf-8") == "1"

    bad_syncer = PeriodicDirSyncer(bg_src, 123, interval_s=0.0, label="bad")
    assert bad_syncer.flush() == 0

    # Verify SIGTERM handler inside bootstrap flushes checkpoints before exiting
    sig_script = tmp_path / "sig_job.py"
    sig_script.write_text(
        "import os, signal\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('sig-e2e')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
        "def work():\n"
        "    Path(os.environ['RUNPLZ_CHECKPOINT_DIR'], 'on_term.pt').write_text('flushed')\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n",
        encoding="utf-8",
    )
    sig_store = tmp_path / "sig_store"
    sig_out = tmp_path / "sig_out"
    sig_out.mkdir()
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(sig_script))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "work")
    monkeypatch.setenv("RUNPLZ_OUT", str(sig_out))
    monkeypatch.setenv("RUNPLZ_CHECKPOINT_URI", str(sig_store))
    monkeypatch.delenv("RUNPLZ_SYNC_OUTPUTS_URI", raising=False)
    monkeypatch.delenv("RUNPLZ_CHECKPOINT_DIR", raising=False)
    with pytest.raises(SystemExit) as se:
        bootstrap.main()
    assert se.value.code == 128 + signal.SIGTERM
    assert (sig_store / "on_term.pt").read_text(encoding="utf-8") == "flushed"


def test_colab_foreground_receipt_periodic_sync_snapshot_collect_and_logs_cli(tmp_path: Path):
    # 1. ColabConfig validation for sync_outputs_* fields
    cfg_ok = ColabConfig(
        sync_outputs_interval=60,
        sync_outputs_uri="drive://MyDrive/runs/exp1",
        sync_outputs_patterns=("*.jsonl", "latest.pt"),
    )
    assert cfg_ok.sync_outputs_interval == 60
    with pytest.raises(ValueError, match="sync_outputs_interval"):
        ColabConfig(sync_outputs_interval=0)
    with pytest.raises(ValueError, match="sync_outputs_interval"):
        ColabConfig(sync_outputs_interval=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sync_outputs_uri"):
        ColabConfig(sync_outputs_uri="   ")
    with pytest.raises(ValueError, match="sync_outputs_patterns"):
        ColabConfig(sync_outputs_patterns=["*.pt"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sync_outputs_patterns"):
        ColabConfig(sync_outputs_patterns=("",))

    # 2. Foreground Colab run writes .runplz/run.json IMMEDIATELY on provision (even if exec dies!)
    script = tmp_path / "job.py"
    script.write_text("# job\n", encoding="utf-8")
    app = App(
        "fg-receipt",
        colab_config=ColabConfig(
            sync_outputs_interval=1,
            sync_outputs_patterns=("*.jsonl",),
            on_finish="leave",
        ),
    )

    @app.function(image=Image.from_registry("python:3.12-slim"), gpu="T4")
    def train():
        return "ok"

    train.module_file = str(script)
    app.repo_root = tmp_path

    receipt_seen_during_exec: dict = {}
    runner_src_seen = ""

    def fake_run(cmd, **kwargs):
        if "download" in cmd and cmd[-2] == colab._REMOTE_OUT_SNAPSHOT_TAR:
            _write_tar(Path(cmd[-1]), {"live.jsonl": b'{"step": 1}\n'})
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd and cmd[-2] == colab._REMOTE_OUT_TAR:
            _write_tar(Path(cmd[-1]), {"final.jsonl": b'{"step": 2}\n'})
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd and cmd[-2] == colab._REMOTE_RESULT_JSON:
            Path(cmd[-1]).write_text(json.dumps({"exit_code": 0, "error": ""}))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_exec(cmd, **kwargs):
        nonlocal runner_src_seen
        # Receipt MUST already exist on disk before exec completes!
        rec_path = tmp_path / "out" / ".runplz" / "run.json"
        assert rec_path.is_file()
        receipt_seen_during_exec.update(json.loads(rec_path.read_text(encoding="utf-8")))
        runner_src_seen = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8")
        # Wait slightly past 1s so background snapshot download fires once
        time.sleep(1.15)
        return (0, True)

    with (
        mock.patch("runplz.backends.colab.shutil.which", return_value="/usr/bin/colab"),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_run),
        mock.patch("runplz.backends.colab._exec_colab_once", side_effect=fake_exec),
    ):
        colab.run(app, train, [], {}, outputs_dir="out")

    assert receipt_seen_during_exec["backend"] == "colab"
    assert receipt_seen_during_exec["session"].startswith("runplz-fg-receipt-train-")
    assert receipt_seen_during_exec["detached"] is False
    # Live periodic snapshot was extracted to local host_out during the run!
    assert (tmp_path / "out" / "live.jsonl").read_text(encoding="utf-8") == '{"step": 1}\n'
    assert (tmp_path / "out" / "final.jsonl").read_text(encoding="utf-8") == '{"step": 2}\n'
    assert "_SYNC_SNAPSHOT_INTERVAL = 1" in runner_src_seen

    # 3. Colab collect() falls back to _REMOTE_OUT_SNAPSHOT_TAR if _REMOTE_OUT_TAR is missing
    def fake_collect_run(cmd, **kwargs):
        if "download" in cmd and cmd[-2] == colab._REMOTE_OUT_TAR:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404")
        if "download" in cmd and cmd[-2] == colab._REMOTE_OUT_SNAPSHOT_TAR:
            _write_tar(Path(cmd[-1]), {"salvaged.jsonl": b'{"step": 99}\n'})
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "download" in cmd and cmd[-2] == colab._REMOTE_RESULT_JSON:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(
            colab, "_probe_remote_state", return_value={"done": False, "alive": False}
        ),
        mock.patch("runplz.backends.colab.subprocess.run", side_effect=fake_collect_run),
        mock.patch("runplz.backends.colab.time.sleep"),
    ):
        assert colab.collect(tmp_path / "out", timeout=5) == 0
    assert (tmp_path / "out" / "salvaged.jsonl").read_text(encoding="utf-8") == '{"step": 99}\n'

    # 4. Colab sync_outputs_uri="drive://..." auto-enables Drive mount + sets worker sync env
    app_drive = App(
        "drive-sync",
        colab_config=ColabConfig(
            sync_outputs_interval=120,
            sync_outputs_uri="drive://MyDrive/runs/exp1",
            sync_outputs_patterns=("*.jsonl",),
            dry_run=True,
        ),
    )

    @app_drive.function(
        image=Image.from_registry("python:3.12-slim"),
        retries=Retries(2, checkpoint_uri="drive://MyDrive/runs/exp1/ckpt"),
    )
    def drive_fn():
        return "ok"

    drive_fn.module_file = str(script)
    app_drive.repo_root = tmp_path
    colab.run(app_drive, drive_fn, [], {}, outputs_dir="out_drive")

    # 5. CLI `runplz logs` routes cleanly to `_tail_main`
    with mock.patch.object(cli, "_tail_main", return_value=0) as mock_tail:
        assert cli.main(["logs", "--outputs-dir", "out", "-f"]) == 0
    mock_tail.assert_called_once_with(["--outputs-dir", "out", "-f"])

    # 6. Colab worker _pack_out_dir pattern filtering & _child_sync_ref / _relative_entry_path S3
    worker_src = colab._WORKER_TEMPLATE.format(
        workspace=str(tmp_path / "w"),
        out_dir=str(tmp_path / "pack_out"),
        repo_tar=str(tmp_path / "repo.tar.gz"),
        out_tar=str(tmp_path / "out.tar.gz"),
        result_json=str(tmp_path / "res.json"),
        done_flag=str(tmp_path / "done"),
        image_ops=[],
        container_env={},
        preconditions={},
        timeout=60,
    ).rsplit("_main()", 1)[0]
    ns: dict = {}
    exec(compile(worker_src, "<colab-pack>", "exec"), ns)
    pack_dir = tmp_path / "pack_out"
    (pack_dir / "nested").mkdir(parents=True)
    (pack_dir / "metrics.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (pack_dir / "nested" / "latest.pt").write_bytes(b"ckpt")
    (pack_dir / "ignore.bin").write_bytes(b"skip")
    snap_tar = tmp_path / "snap.tar.gz"
    ns["_pack_out_dir"](str(pack_dir), str(snap_tar), patterns=("*.jsonl", "latest.pt"))
    with tarfile.open(snap_tar, "r:gz") as tar:
        names = {m.name.lstrip("./") for m in tar.getmembers() if m.isfile()}
    assert names == {"metrics.jsonl", "nested/latest.pt"}

    # Object-store child/relative ref helpers
    from runplz.storage.runtime import _child_sync_ref, _relative_entry_path

    s3_base = coerce_sync_ref("s3://my-bkt/runs/exp1")
    child = _child_sync_ref(s3_base, "nested/latest.pt")
    assert child.uri == "s3://my-bkt/runs/exp1/nested/latest.pt"
    assert _relative_entry_path(s3_base, child) == "nested/latest.pt"
    assert _relative_entry_path(s3_base, coerce_sync_ref("s3://other/file.pt")) is None
    assert sync_dir_to_uri(tmp_path / "does_not_exist", str(tmp_path / "dst")) == 0


@pytest.mark.parametrize("method", ["remote", "spawn", "map", "starmap"])
@pytest.mark.parametrize("retries", [0, 1])
def test_effective_checkpoint_policy_reaches_every_dispatch(tmp_path, method, retries):
    script = tmp_path / "job.py"
    script.touch()
    app = App("checkpoint")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def task(x):
        return x

    task.module_file = str(script)
    app.bind("local", repo_root=tmp_path)
    seen = {0: [], 1: []}

    def run(_app, fn, args, kwargs, **options):
        records = seen[args[0]]
        records.append(
            build_bootstrap_env(
                script_path="/app/job.py",
                function_name="task",
                args=args,
                kwargs=kwargs,
                out_path="/out",
                user_env=fn.env,
            )
        )
        if len(records) <= retries:
            raise PreemptedError("interrupted")
        return args[0]

    root = storage.ref("s3://bucket/state", profile=None, kind="prefix")
    policy = Retries(
        retries, delay=0, checkpoint_uri=root.uri if retries else root, checkpoint_interval=17
    )
    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=run)):
        if method == "remote":
            assert task.remote(0, retries=policy) == 0
        elif method == "spawn":
            assert task.spawn(0, retries=policy).get() == 0
        else:
            inputs = [0, 1] if method == "map" else [(0,), (1,)]
            results = getattr(task, method)(inputs, retries=policy)
            assert [r.value for r in results] == [0, 1]
            assert all(r.attempts == retries + 1 for r in results)
    for idx in range(2 if method in ("map", "starmap") else 1):
        expected = (
            root.join(f"shard-{idx:04d}", kind="prefix") if method in ("map", "starmap") else root
        )
        assert len(seen[idx]) == retries + 1
        for attempt, env in enumerate(seen[idx], 1):
            assert env["RUNPLZ_CHECKPOINT_URI"] == expected.uri
            assert json.loads(env["RUNPLZ_CHECKPOINT_REF"])["location"] == expected.location
            assert env["RUNPLZ_CHECKPOINT_INTERVAL"] == "17"
            assert env["RUNPLZ_ATTEMPT"] == str(attempt)
            assert env["RUNPLZ_MAX_ATTEMPTS"] == str(retries + 1)
            assert env.get("RUNPLZ_PREV_FAILURE") == ("preempted" if attempt == 2 else None)
    assert not task.env and task.retries.checkpoint_uri is None


@pytest.mark.parametrize("slash", ["", "/"])
@pytest.mark.parametrize("scheme", ["gs", "s3"])
def test_checkpoint_directory_boundary_across_pages(tmp_path, slash, scheme):
    from runplz.storage.types import ListPage, ObjectInfo

    root = storage.ref(f"{scheme}://bucket/ckpt{slash}")
    provider, _ = storage.resolve_provider(root)
    reads = []
    prefixes = []

    def listing(ref, *, token, profile):
        prefixes.append(ref.location)
        keys = (
            ["ckpt/latest", "ckpt/sub/step"]
            if token is None
            else ["ckpt2/latest", "ckpt-other/step"]
        )
        return ListPage(
            entries=tuple(
                ObjectInfo(ref=storage.ref(f"{scheme}://bucket/{key}"), size=1, is_dir=False)
                for key in keys
            ),
            truncated=token is None,
            next_token="p2" if token is None else None,
        )

    def download(ref, dest, **kwargs):
        reads.append(ref.location)
        dest.write_text(ref.location)

    with (
        mock.patch.object(provider, "list", side_effect=listing),
        mock.patch.object(provider, "materialize", side_effect=download),
    ):
        assert sync_dir_from_uri(root, tmp_path) == 2
    assert prefixes == ["bucket/ckpt/"] * 2
    assert reads == ["bucket/ckpt/latest", "bucket/ckpt/sub/step"]
    assert (tmp_path / "latest").read_text() == "bucket/ckpt/latest"
    assert (tmp_path / "sub/step").read_text() == "bucket/ckpt/sub/step"


def test_final_sync_detects_replacement_with_preserved_timestamp(tmp_path):
    import os

    source = tmp_path / "work"
    source.mkdir()
    item = source / "latest"
    item.write_bytes(b"old")
    remote = tmp_path / "remote"
    sync = PeriodicDirSyncer(source, str(remote), interval_s=0)
    assert sync.flush() == 1
    assert sync.flush() == 0
    stamp = item.stat().st_mtime_ns
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new")
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(item)
    assert sync.stop() == 1
    assert (remote / "latest").read_bytes() == b"new"
    assert sync.flush() == 0


@pytest.mark.parametrize("method", ["spawn", "map", "starmap"])
@pytest.mark.parametrize("subdir", [".", "././", "alias", "alias/child"])
def test_shard_requires_own_output_directory(tmp_path, method, subdir):
    app = App("isolated")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def job(i):
        return i

    script = tmp_path / "job.py"
    script.touch()
    job.module_file = str(script)
    app.bind("local", repo_root=tmp_path)
    root = tmp_path / "out"
    root.mkdir()
    (root / "alias").symlink_to(root, target_is_directory=True)
    backend = mock.Mock()
    with mock.patch.object(registry, "load", return_value=backend):
        with pytest.raises(ValueError, match="safe relative path"):
            if method == "spawn":
                job.spawn(1, outputs_subdir=subdir)
            else:
                getattr(job, method)(
                    [1] if method == "map" else [(1,)], outputs_subdir_template=subdir
                )
    backend.prepare_fanout.assert_not_called()
    backend.run.assert_not_called()
    app.shutdown_spawn_pool()


@pytest.mark.parametrize("as_ref", [True, False])
def test_colab_binds_checkpoint_to_effective_drive_mount(tmp_path, as_ref):
    config = ColabConfig(dry_run=True, drive_mount_point="/content/custom")
    app = App("drive", colab_config=config)

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def job(i):
        return i

    script = tmp_path / "job.py"
    script.touch()
    job.module_file = str(script)
    app.bind("colab", repo_root=tmp_path)
    target = "drive://MyDrive/ckpt"
    policy = Retries(0, checkpoint_uri=storage.ref(target) if as_ref else target)
    with mock.patch(
        "runplz.storage.runtime.build_bootstrap_env", wraps=build_bootstrap_env
    ) as build:
        job.map([1], retries=policy)
    env = build.call_args.kwargs["user_env"]
    assert env["RUNPLZ_DRIVE_MOUNT_POINT"] == "/content/custom"
    assert (
        json.loads(env["RUNPLZ_CHECKPOINT_REF"])["location"]
        == "/content/custom/MyDrive/ckpt/shard-0000/"
    )
    assert env["RUNPLZ_CHECKPOINT_URI"] == "file:///content/custom/MyDrive/ckpt/shard-0000/"


@pytest.mark.parametrize("alias", ["report ", "sub\\file"])
def test_sync_refuses_lossy_names_before_first_upload(tmp_path, alias):
    src = tmp_path / "src"
    src.mkdir()
    (src / "report").write_text("good")
    (src / alias).write_text("other")
    dst = tmp_path / "dst"
    state = {}
    with pytest.raises(storage.StorageConfigError, match="represent"):
        sync_dir_to_uri(src, str(dst), state=state)
    assert not dst.exists() and not state
    assert sync_dir_to_uri(src, str(dst), include=("report",), state=state) == 1
    assert (dst / "report").read_text() == "good"


def test_checkpoint_staging_is_fresh_even_on_reused_worker(tmp_path, monkeypatch):
    script = tmp_path / "job.py"
    script.write_text("""
import os
from pathlib import Path
from runplz import App,Image
app=App("read")
@app.function(image=Image.from_registry("python:3.12-slim"))
def job():
    file=Path(os.environ["RUNPLZ_CHECKPOINT_DIR"])/"latest"
    return file.read_text() if file.exists() else "clean"
""")
    out = tmp_path / "out"
    out.mkdir()
    a, b = tmp_path / "first", tmp_path / "second"
    a.mkdir()
    (a / "latest").write_text("first")
    for k, v in dict(SCRIPT=script, FUNCTION="job", OUT=out, CHECKPOINT_INTERVAL=0).items():
        monkeypatch.setenv("RUNPLZ_" + k, str(v))
    monkeypatch.delenv("RUNPLZ_CHECKPOINT_DIR", raising=False)
    for root, expected in ((a, "first"), (b, "clean"), (a, "first")):
        monkeypatch.setenv("RUNPLZ_CHECKPOINT_URI", str(root))
        bootstrap.main()
        assert json.loads((out / ".runplz/result.json").read_text())["value"] == expected
    assert not (b / "latest").exists()
    assert (out / "checkpoints/latest").read_text() == "first"
    with mock.patch("runplz.storage.runtime.sync_dir_from_uri", side_effect=OSError("offline")):
        with pytest.raises(OSError, match="offline"):
            bootstrap.main()
