"""Tests for generalized ``volumes=`` resolution, capability table, and stage/publish (#210)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, Image, bootstrap, storage
from runplz.backends import local as local_backend
from runplz.backends import modal as modal_backend
from runplz.backends import registry
from runplz.storage import (
    BACKEND_VOLUME_CAPABILITIES,
    FakeStorageProvider,
    ProviderCapabilities,
    ResolvedVolume,
    StorageNotFoundError,
    StorageTransientError,
    publish_volumes_after_run,
    r2_profile,
    resolve_volumes,
    stage_volumes_for_run,
)


def test_capability_table_covers_every_registered_backend():
    assert set(registry.names()) <= set(BACKEND_VOLUME_CAPABILITIES)
    assert (
        BACKEND_VOLUME_CAPABILITIES["local"].enforces_readonly_mount is True
        if hasattr(BACKEND_VOLUME_CAPABILITIES["local"], "enforces_readonly_mount")
        else "file" in BACKEND_VOLUME_CAPABILITIES["local"].readonly_enforced_schemes
    )
    assert "modal" not in BACKEND_VOLUME_CAPABILITIES["modal"].readonly_enforced_schemes
    assert "s3" in BACKEND_VOLUME_CAPABILITIES["modal"].readonly_enforced_schemes
    for backend in ("brev", "gcp", "aws"):
        caps = BACKEND_VOLUME_CAPABILITIES[backend]
        assert caps.native_shorthand is False
        assert caps.native_schemes == ()
        assert caps.supports_stage is True
        assert caps.supports_publish is True
    colab_caps = BACKEND_VOLUME_CAPABILITIES["colab"]
    assert "drive" in colab_caps.native_schemes
    assert "s3" in colab_caps.native_schemes
    assert "s3" in colab_caps.readonly_enforced_schemes
    ssh_caps = BACKEND_VOLUME_CAPABILITIES["ssh"]
    assert ssh_caps.native_shorthand is False
    assert ssh_caps.native_schemes == ("shared", "cluster", "worker")
    assert ssh_caps.supports_stage is True
    assert ssh_caps.supports_publish is True


def test_volume_target_validation_rejects_reserved_overlapping_and_mismatched():
    app = App("vol-val")
    img = Image.from_registry("python:3.12-slim")
    src = storage.ref("memory://b/data")

    for bad_path in ("/", "/workspace", "/proc", "/dev", "/data/../etc", "relative"):
        with pytest.raises(ValueError):

            @app.function(image=img, volumes={bad_path: storage.volume(src, mode="stage")})
            def bad():
                pass

    # Overlapping mounts
    with pytest.raises(ValueError, match="overlapping volume mounts"):

        @app.function(
            image=img,
            volumes={
                "/data": storage.volume(src, mode="stage"),
                "/data/sub": storage.volume(src, mode="stage"),
            },
        )
        def overlap():
            pass

    # Mismatched VolumeSpec.target_path
    with pytest.raises(ValueError, match="conflicts with volumes key"):

        @app.function(
            image=img,
            volumes={"/data": storage.volume(src, mode="stage", target_path="/other")},
        )
        def mismatch():
            pass


def test_resolve_volumes_enforces_capabilities_ro_and_explicit_fallback(tmp_path):
    host_dir = tmp_path / "in"
    host_dir.mkdir()
    local_ro = storage.volume(host_dir, access="ro", mode="mount")
    modal_ro = storage.volume("modal://my-vol", access="ro", mode="mount")
    modal_rw = storage.volume("modal://my-vol", access="rw", mode="mount")
    mem_ro_mount = storage.volume("memory://b/in", access="ro", mode="mount")
    mem_ro_fallback = storage.volume(
        "memory://b/in", access="ro", mode="mount", allow_fallback=True
    )
    mem_ro_stage = storage.volume("memory://b/in", access="ro", mode="stage")
    mem_rw_publish = storage.volume("memory://b/out/", access="rw", mode="publish")

    # Local native bind mount succeeds with readonly visibility
    res_local = resolve_volumes("local", {"/data": local_ro})
    assert res_local[0].delivery == "mount"
    assert res_local[0].write_visibility == "readonly"
    assert ResolvedVolume.from_dict(res_local[0].to_dict()) == res_local[0]

    # Modal native volume cannot enforce read-only -> rejected eagerly!
    with pytest.raises(ValueError, match="cannot enforce read-only mount"):
        resolve_volumes("modal", {"/data": modal_ro})

    # Modal native volume rw succeeds with on_commit visibility
    res_modal = resolve_volumes("modal", {"/out": modal_rw})
    assert res_modal[0].delivery == "mount"
    assert res_modal[0].write_visibility == "on_commit"

    # Non-native mount fails unless allow_fallback=True or mode='stage'
    with pytest.raises(ValueError, match="allow_fallback=True"):
        resolve_volumes("ssh", {"/data": mem_ro_mount})

    res_fb = resolve_volumes("ssh", {"/data": mem_ro_fallback})
    assert res_fb[0].delivery == "stage" and res_fb[0].write_visibility == "readonly"

    # Backend with NO native volume mount still supports explicit stage & publish
    res_ssh = resolve_volumes("ssh", {"/data": mem_ro_stage, "/out": mem_rw_publish})
    assert [(r.target, r.delivery, r.write_visibility) for r in res_ssh] == [
        ("/data", "stage", "readonly"),
        ("/out", "publish", "on_publish"),
    ]

    # mode="auto" refuses implicit copy without allow_fallback=True
    auto_no_fb = storage.volume("memory://b/in", access="ro", mode="auto", allow_fallback=False)
    with pytest.raises(ValueError, match="allow_fallback=True"):
        resolve_volumes("ssh", {"/data": auto_no_fb})
    auto_yes_fb = storage.volume("memory://b/in", access="ro", mode="auto", allow_fallback=True)
    assert resolve_volumes("ssh", {"/data": auto_yes_fb})[0].delivery == "stage"

    # Reduced-capability read-only provider rejects publish
    ro_prov = FakeStorageProvider(
        name="ro_vol_test",
        schemes=("rovol",),
        capabilities=ProviderCapabilities(read=True, write=False, mount=False),
    )
    storage.register_provider(ro_prov, replace=True)
    try:
        with pytest.raises(ValueError, match="does not support mode='publish'"):
            resolve_volumes(
                "local",
                {"/out": storage.volume("rovol://b/out/", access="rw", mode="publish")},
            )
    finally:
        storage.unregister_provider("ro_vol_test")


def test_local_docker_runs_typed_ro_bind_mount_and_publishes_outputs(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("from runplz import App, Image\n")
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    (input_dir / "train.csv").write_text("x,y\n1,2\n")

    pub_dest = tmp_path / "published_store"
    pub_dest.mkdir()
    pub_ref = storage.ref(f"file://{pub_dest}/", kind="prefix")

    app = App("local-vols")

    @app.function(
        image=Image.from_registry("python:3.12-slim"),
        volumes={
            "/data": storage.volume(input_dir, access="ro", mode="mount"),
            "/out": storage.volume(pub_ref, access="rw", mode="publish"),
        },
    )
    def run_job():
        pass

    run_job.module_file = str(script)
    app.bind("local", build=False, outputs_dir="out", repo_root=tmp_path)

    captured_cmds: list[list[str]] = []
    publish_scratch_seen: list[Path] = []

    def fake_docker(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        if cmd[:2] == ["docker", "run"]:
            # Simulate container writing an output file to the publish scratch mount
            for i, tok in enumerate(cmd):
                if tok == "-v" and cmd[i + 1].endswith(":/out:rw"):
                    host_scratch = Path(cmd[i + 1].split(":", 1)[0])
                    publish_scratch_seen.append(host_scratch)
                    (host_scratch / "metrics.json").write_text('{"acc": 0.99}\n')
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="sha256:" + "a" * 64)
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    with mock.patch.object(local_backend.subprocess, "run", side_effect=fake_docker):
        run_job.remote()

    docker_run = next(c for c in captured_cmds if c[:2] == ["docker", "run"])
    assert f"{input_dir.resolve()}:/data:ro" in docker_run
    assert (pub_dest / "metrics.json").read_text() == '{"acc": 0.99}\n'
    # Owned scratch dir was cleaned up; user's input_dir was NOT deleted
    assert publish_scratch_seen and not publish_scratch_seen[0].exists()
    assert (input_dir / "train.csv").is_file()


def test_local_mount_rejects_missing_input_without_creating_dir(tmp_path):
    missing = tmp_path / "does_not_exist"
    resolved = resolve_volumes(
        "local", {"/data": storage.volume(missing, access="ro", mode="mount")}
    )
    with pytest.raises(StorageNotFoundError, match="never created implicitly"):
        stage_volumes_for_run(resolved)
    assert not missing.exists()


def test_failed_publish_flush_surfaces_visibly_and_cleans_scratch(tmp_path):
    prov = FakeStorageProvider(name="flaky_pub", schemes=("flakypub",))
    storage.register_provider(prov, replace=True)
    try:
        resolved = resolve_volumes(
            "local",
            {"/out": storage.volume("flakypub://b/runs/", access="rw", mode="publish")},
        )
        ctx = stage_volumes_for_run(resolved, run_id="run-1")
        scratch = ctx.publish_targets[0][1]
        (scratch / "artifact.bin").write_bytes(b"important")

        prov.inject_fault("put", StorageTransientError("network dropped during flush"))
        try:
            with pytest.raises(StorageTransientError, match="network dropped"):
                publish_volumes_after_run(ctx, isolate_run_prefix=True)
        finally:
            ctx.cleanup()
        assert not scratch.exists()
    finally:
        storage.unregister_provider("flaky_pub")


def test_concurrent_writers_isolated_by_run_prefix(tmp_path):
    prov = FakeStorageProvider(name="fan_pub", schemes=("fanpub",))
    storage.register_provider(prov, replace=True)
    try:
        dest = storage.ref("fanpub://b/results/", kind="prefix")
        resolved = resolve_volumes(
            "local", {"/out": storage.volume(dest, access="rw", mode="publish")}
        )
        for rid, content in (("shard-a", b"A"), ("shard-b", b"B")):
            ctx = stage_volumes_for_run(resolved, run_id=rid)
            try:
                (ctx.publish_targets[0][1] / "out.txt").write_bytes(content)
                publish_volumes_after_run(ctx, isolate_run_prefix=True)
            finally:
                ctx.cleanup()

        assert dest.join("runplz/shard-a/out.txt").open("rb").read() == b"A"
        assert dest.join("runplz/shard-b/out.txt").open("rb").read() == b"B"
    finally:
        storage.unregister_provider("fan_pub")


def test_modal_generated_code_handles_typed_modal_volume_cloud_bucket_and_stage(tmp_path):
    prof = r2_profile("r2-modal-test", account_id="acct77")
    storage.register_profile(prof, replace=True)
    try:
        app = App("modal-typed")
        img = Image.from_registry("python:3.12-slim")

        @app.function(
            image=img,
            volumes={
                "/data": storage.volume(
                    "r2://my-bucket/datasets", profile="r2-modal-test", access="ro", mode="mount"
                ),
                "/cache": storage.volume(
                    "modal://shared-cache", access="rw", mode="mount", create_if_missing=False
                ),
                "/staged": storage.volume("memory://b/in.bin", access="ro", mode="stage"),
            },
        )
        def train():
            pass

        fn = app.functions["train"]
        modal_mounts, staged, out_vol_name, out_on_vol = modal_backend._prepare_modal_volumes(
            fn.volumes, fn_name=fn.name
        )
        assert out_on_vol is False
        assert out_vol_name is None
        assert modal_mounts["/data"] == {
            "kind": "cloud_bucket",
            "bucket": "my-bucket",
            "prefix": "datasets",
            "endpoint": "https://acct77.r2.cloudflarestorage.com",
            "read_only": True,
        }
        assert modal_mounts["/cache"] == {
            "kind": "modal_volume",
            "name": "shared-cache",
            "create_if_missing": False,
        }
        assert len(staged) == 1 and staged[0].target == "/staged"

        src = modal_backend._ENTRYPOINT_TEMPLATE.format(
            app_name="runplz-modal-typed-train",
            gpu=None,
            cpu=None,
            memory=None,
            timeout=60,
            out_blob=str(tmp_path / "blob"),
            container_env={"RUNPLZ_VOLUMES": json.dumps([s.to_dict() for s in staged])},
            image_construction="image = modal.Image.debian_slim()",
            volumes=modal_mounts,
            out_on_volume=out_on_vol,
            detached_receipt=None,
            run_id=None,
        )
        compile(src, "<modal-typed>", "exec")
        assert "modal.CloudBucketMount" in src
        assert "modal.Volume.from_name" in src
    finally:
        storage.unregister_profile("r2-modal-test")


def test_bootstrap_stages_inputs_and_publishes_outputs_via_runplz_volumes(tmp_path, monkeypatch):
    prov = FakeStorageProvider(name="boot_mem", schemes=("bootmem",))
    storage.register_provider(prov, replace=True)
    try:
        in_ref = storage.ref("bootmem://b/in/hello.txt")
        in_ref.put(b"staged-input")
        out_ref = storage.ref("bootmem://b/out/", kind="prefix")

        in_target = tmp_path / "container_in"
        out_target = tmp_path / "container_out"
        script = tmp_path / "worker_job.py"
        script.write_text(
            "from pathlib import Path\n"
            "from runplz import App, Image\n"
            "app = App('boot')\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def work():\n"
            f"    txt = Path({str(in_target / 'hello.txt')!r}).read_text()\n"
            f"    Path({str(out_target / 'echo.txt')!r}).write_text(txt.upper())\n"
        )

        resolved = [
            ResolvedVolume(
                target=str(in_target),
                source=storage.ref("bootmem://b/in/", kind="prefix"),
                access="ro",
                delivery="stage",
                write_visibility="readonly",
            ),
            ResolvedVolume(
                target=str(out_target),
                source=out_ref,
                access="rw",
                delivery="publish",
                write_visibility="on_publish",
            ),
        ]
        monkeypatch.setenv("RUNPLZ_SCRIPT", str(script))
        monkeypatch.setenv("RUNPLZ_FUNCTION", "work")
        monkeypatch.setenv("RUNPLZ_VOLUMES", json.dumps([r.to_dict() for r in resolved]))
        monkeypatch.delenv("RUNPLZ_ARGS", raising=False)
        monkeypatch.delenv("RUNPLZ_KWARGS", raising=False)

        bootstrap.main()
        assert out_ref.join("echo.txt").open("rb").read() == b"STAGED-INPUT"
    finally:
        storage.unregister_provider("boot_mem")


def test_stage_single_file_rw_and_empty_prefix_and_create_if_missing(tmp_path):
    prov = FakeStorageProvider(name="st_mem", schemes=("stmem",))
    storage.register_provider(prov, replace=True)
    try:
        # 1. Single-file rw stage -> modify -> publish back
        file_ref = storage.ref("stmem://b/weights.bin")
        file_ref.put(b"v1")
        resolved = resolve_volumes(
            "local", {"/weights.bin": storage.volume(file_ref, access="rw", mode="stage")}
        )
        ctx = stage_volumes_for_run(resolved, run_id="r1")
        try:
            staged_file = ctx.publish_targets[0][1]
            assert staged_file.read_bytes() == b"v1"
            staged_file.write_bytes(b"v2-updated")
            publish_volumes_after_run(ctx)
        finally:
            ctx.cleanup()
        assert file_ref.open("rb").read() == b"v2-updated"

        # 2. Prefix rw stage
        dir_ref = storage.ref("stmem://b/cache/", kind="prefix")
        dir_ref.join("a.txt").put(b"cached")
        res_dir = resolve_volumes(
            "local", {"/cache": storage.volume(dir_ref, access="rw", mode="stage")}
        )
        ctx2 = stage_volumes_for_run(res_dir, run_id="r2")
        try:
            scratch = ctx2.publish_targets[0][1]
            assert (scratch / "a.txt").read_bytes() == b"cached"
            (scratch / "b.txt").write_bytes(b"new-entry")
            publish_volumes_after_run(ctx2)
        finally:
            ctx2.cleanup()
        assert dir_ref.join("b.txt").open("rb").read() == b"new-entry"

        # 3. Missing empty prefix fails clearly
        empty_ref = storage.ref("stmem://b/empty/", kind="prefix")
        res_empty = resolve_volumes(
            "local", {"/in": storage.volume(empty_ref, access="ro", mode="stage")}
        )
        with pytest.raises(StorageNotFoundError, match="matched no objects"):
            stage_volumes_for_run(res_empty)

        # 4. create_if_missing=True on rw local host mount creates the directory
        new_dir = tmp_path / "created_out"
        res_new = resolve_volumes(
            "local",
            {"/out": storage.volume(new_dir, access="rw", mode="mount", create_if_missing=True)},
        )
        ctx3 = stage_volumes_for_run(res_new)
        try:
            assert new_dir.is_dir()
        finally:
            ctx3.cleanup()
        assert new_dir.is_dir()  # user-owned mount is NOT deleted by cleanup
    finally:
        storage.unregister_provider("st_mem")


def test_resolve_volumes_validation_and_fallback_edge_cases(tmp_path):
    host_dir = tmp_path / "dir"
    host_dir.mkdir()
    # mode="auto" native mount (ro & rw) on local and modal
    res_auto_ro = resolve_volumes(
        "local", {"/data": storage.volume(host_dir, access="ro", mode="auto")}
    )
    assert res_auto_ro[0].delivery == "mount" and res_auto_ro[0].write_visibility == "readonly"
    res_auto_rw = resolve_volumes(
        "local", {"/out": storage.volume(host_dir, access="rw", mode="auto")}
    )
    assert res_auto_rw[0].delivery == "mount" and res_auto_rw[0].write_visibility == "live"
    res_modal_auto = resolve_volumes(
        "modal", {"/out": storage.volume("modal://vol-a", access="rw", mode="auto")}
    )
    assert (
        res_modal_auto[0].delivery == "mount" and res_modal_auto[0].write_visibility == "on_commit"
    )

    # Unknown backend & rw allow_fallback
    with pytest.raises(ValueError, match="Unknown backend"):
        resolve_volumes("nope", {"/data": storage.volume("memory://b/k", mode="stage")})
    res_rw_fb = resolve_volumes(
        "ssh",
        {"/out": storage.volume("memory://b/out/", access="rw", mode="mount", allow_fallback=True)},
    )
    assert res_rw_fb[0].delivery == "publish"

    # Unreadable mount-only volume cannot stage or fallback
    with pytest.raises(ValueError, match="does not support read"):
        resolve_volumes("local", {"/data": storage.volume("modal://v", access="ro", mode="stage")})
    with pytest.raises(ValueError, match="cannot stage read-only"):
        resolve_volumes(
            "local",
            {"/data": storage.volume("modal://v", access="ro", mode="mount", allow_fallback=True)},
        )
    with pytest.raises(ValueError, match="cannot publish writable"):
        resolve_volumes(
            "local",
            {"/out": storage.volume("modal://v", access="rw", mode="mount", allow_fallback=True)},
        )
    ro_prov = FakeStorageProvider(
        name="ro_stage_rw",
        schemes=("rostage",),
        capabilities=ProviderCapabilities(read=True, write=False, mount=False),
    )
    storage.register_provider(ro_prov, replace=True)
    try:
        with pytest.raises(ValueError, match="does not support write"):
            resolve_volumes(
                "local", {"/cache": storage.volume("rostage://b/c", access="rw", mode="stage")}
            )
    finally:
        storage.unregister_provider("ro_stage_rw")

    # Duplicate normalized mount paths rejected
    with pytest.raises(ValueError, match="duplicate volume mount path"):
        storage.validate_volume_map("fn", {"/data": "a", "/data/": "b"})
    with pytest.raises(ValueError, match="duplicate volume mount path"):
        storage.validate_volume_map(
            "fn",
            {
                "/data": storage.volume("memory://b/a", mode="stage"),
                "/data/": storage.volume("memory://b/b", mode="stage"),
            },
        )


def test_bootstrap_single_file_stage_and_publish_failure_handling(tmp_path, monkeypatch, capsys):
    prov = FakeStorageProvider(name="boot_err", schemes=("booterr",))
    storage.register_provider(prov, replace=True)
    try:
        in_ref = storage.ref("booterr://b/in.txt")
        in_ref.put(b"hello")
        out_ref = storage.ref("booterr://b/out/", kind="prefix")

        in_file = tmp_path / "single_in.txt"
        out_dir = tmp_path / "out_dir"
        script = tmp_path / "fail_job.py"
        script.write_text(
            "from pathlib import Path\n"
            "from runplz import App, Image\n"
            "app = App('boot')\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def ok_fn():\n"
            f"    txt = Path({str(in_file)!r}).read_text()\n"
            f"    Path({str(out_dir / 'res.txt')!r}).write_text(txt)\n"
            "@app.function(image=Image.from_registry('python:3.12-slim'))\n"
            "def boom_fn():\n"
            f"    Path({str(out_dir / 'res.txt')!r}).write_text('partial')\n"
            "    raise ValueError('user boom')\n"
        )
        resolved = [
            ResolvedVolume(
                target=str(in_file),
                source=in_ref,
                access="ro",
                delivery="stage",
                write_visibility="readonly",
            ),
            ResolvedVolume(
                target=str(out_dir),
                source=out_ref,
                access="rw",
                delivery="publish",
                write_visibility="on_publish",
            ),
        ]
        monkeypatch.setenv("RUNPLZ_SCRIPT", str(script))
        monkeypatch.setenv("RUNPLZ_VOLUMES", json.dumps([r.to_dict() for r in resolved]))
        monkeypatch.delenv("RUNPLZ_ARGS", raising=False)
        monkeypatch.delenv("RUNPLZ_KWARGS", raising=False)

        # Publish failure on a succeeding user job MUST raise!
        monkeypatch.setenv("RUNPLZ_FUNCTION", "ok_fn")
        prov.inject_fault("put", StorageTransientError("flush boom"))
        with pytest.raises(StorageTransientError, match="flush boom"):
            bootstrap.main()

        # Publish failure on a failing user job preserves the user's exception and logs warning
        monkeypatch.setenv("RUNPLZ_FUNCTION", "boom_fn")
        prov.inject_fault("put", StorageTransientError("secondary flush boom"))
        with pytest.raises(ValueError, match="user boom"):
            bootstrap.main()
        assert "volume publish also failed" in capsys.readouterr().err
    finally:
        storage.unregister_provider("boot_err")
