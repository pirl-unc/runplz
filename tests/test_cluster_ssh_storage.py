"""Tests for cluster shared filesystems, worker paths, and SSH/SFTP/rsync storage (#212)."""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from runplz import storage
from runplz.storage import (
    SharedFilesystemProvider,
    SshStorageProvider,
    StorageConfigError,
    StorageConflictError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    WorkerPathProvider,
    build_container_bind,
    classify_location_scope,
    compute_sha256_bytes,
    resolve_transfer_route,
    resolve_volumes,
    shared_filesystem_profile,
    ssh_storage_profile,
)


def test_location_scope_classification_and_container_bind():
    assert classify_location_scope(storage.ref("/tmp/a.txt")) == "submitter_local"
    assert classify_location_scope(storage.ref("worker:///mnt/local/a.txt")) == "worker_local"
    assert classify_location_scope(storage.ref("shared://gpfs/data/a.txt")) == "shared_filesystem"
    assert classify_location_scope(storage.ref("cluster://lustre/a.txt")) == "shared_filesystem"
    assert classify_location_scope(storage.ref("ssh://box/data/a.txt")) == "ssh_remote"
    assert classify_location_scope(storage.ref("sftp://box/data/a.txt")) == "ssh_remote"
    assert classify_location_scope(storage.ref("s3://bucket/a.txt")) == "remote_store"

    assert build_container_bind("/mnt/gpfs/in", "/data", access="ro") == "/mnt/gpfs/in:/data:ro"
    assert build_container_bind("/mnt/gpfs/out", "/out", access="rw") == "/mnt/gpfs/out:/out:rw"
    with pytest.raises(StorageConfigError, match="ro' or 'rw"):
        build_container_bind("/mnt/gpfs", "/data", access="invalid")
    with pytest.raises(StorageConfigError, match="Host bind path"):
        build_container_bind("relative/path", "/data")
    with pytest.raises(StorageConfigError, match="Container mount path"):
        build_container_bind("/mnt/gpfs", "relative")


def test_worker_path_provider_roundtrip_and_traversal_rejection(tmp_path):
    provider = WorkerPathProvider()
    caps = provider.capabilities()
    assert caps.mount and caps.read and caps.write and caps.range_read

    target_dir = tmp_path / "worker data"
    target_dir.mkdir()
    file_ref = storage.ref(f"worker://{target_dir}/sample.bin")
    assert file_ref.uri.startswith("worker:///")

    info = provider.put(file_ref, b"0123456789")
    assert info.size == 10
    assert provider.stat(file_ref).size == 10

    with provider.open_read(file_ref, offset=2, length=4) as f:
        assert f.read() == b"2345"

    page = provider.list(storage.ref(f"worker://{target_dir}/", kind="prefix"))
    assert len(page.entries) == 1
    assert page.entries[0].ref.scheme == "worker"

    out_file = tmp_path / "materialized.bin"
    mat = provider.materialize(file_ref, out_file)
    assert mat.local_path == out_file
    assert out_file.read_bytes() == b"0123456789"

    with pytest.raises(StorageConfigError, match=r"\.\."):
        storage.ref("worker:///mnt/../etc/passwd")
    with pytest.raises(StorageConfigError, match="must not specify remote host"):
        storage.ref("worker://some-host/mnt/file")


def test_shared_filesystem_multi_worker_roots_validation_and_symlink_escape(tmp_path, monkeypatch):
    root_a = tmp_path / "node_a_gpfs"
    root_b = tmp_path / "node_b_gpfs"
    outside = tmp_path / "secret_outside"
    root_a.mkdir()
    root_b.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("do-not-read")

    # Populate paths with spaces on worker A and worker B (different mount roots!)
    (root_a / "my dataset").mkdir()
    (root_a / "my dataset" / "items.csv").write_bytes(b"id,val\n1,42\n")
    (root_b / "my dataset").mkdir()
    (root_b / "my dataset" / "items.csv").write_bytes(b"id,val\n2,99\n")

    # Create a symlink inside root_a pointing outside root_a
    escape_link = root_a / "escape"
    escape_link.symlink_to(outside)

    prof = shared_filesystem_profile(
        "cluster-fs",
        roots={"worker-a": str(root_a), "worker-b": str(root_b)},
    )
    ro_prof = shared_filesystem_profile(
        "cluster-ro",
        roots={"worker-a": str(root_a)},
        read_only=True,
    )
    missing_prof = shared_filesystem_profile(
        "cluster-missing",
        roots={"worker-a": str(tmp_path / "does_not_exist")},
    )

    provider = SharedFilesystemProvider()
    assert provider.capabilities(prof).write is True
    assert provider.capabilities(ro_prof).write is False

    for p in (prof, ro_prof, missing_prof):
        storage.register_profile(p, replace=True)
    try:
        ref = storage.ref("shared://gpfs/my dataset/items.csv", profile="cluster-fs")
        _, path_a = provider.resolve_worker_path(ref, worker_id="worker-a", profile=prof)
        _, path_b = provider.resolve_worker_path(ref, worker_id="worker-b", profile=prof)
        assert path_a == (root_a / "my dataset" / "items.csv").resolve()
        assert path_b == (root_b / "my dataset" / "items.csv").resolve()

        # Validate existing mount on worker-a and build container bind mount
        validated = provider.validate_mount(ref, worker_id="worker-a", access="ro", profile=prof)
        assert validated == path_a
        assert build_container_bind(validated, "/data/items.csv", access="ro").endswith(
            ":/data/items.csv:ro"
        )

        # Missing mount root fails clearly without creating an empty folder!
        with pytest.raises(StorageNotFoundError, match="refusing to create"):
            provider.validate_mount(ref, worker_id="worker-a", access="ro", profile=missing_prof)
        assert not (tmp_path / "does_not_exist").exists()

        # Read-only profile refuses rw mount and put()
        with pytest.raises(StoragePermissionError, match="read-only"):
            provider.validate_mount(ref, worker_id="worker-a", access="rw", profile=ro_prof)

        monkeypatch.setenv("RUNPLZ_WORKER_ID", "worker-a")
        with pytest.raises(StoragePermissionError, match="read-only"):
            provider.put(ref, b"nope", profile=ro_prof)

        # Read-only OS directory refuses rw mount
        ro_dir = root_a / "ro_subdir"
        ro_dir.mkdir()
        ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            ro_ref = storage.ref("shared://gpfs/ro_subdir", profile="cluster-fs")
            if os.geteuid() != 0:  # root ignores chmod 0500
                with pytest.raises(StoragePermissionError, match="read-only"):
                    provider.validate_mount(ro_ref, worker_id="worker-a", access="rw", profile=prof)
        finally:
            ro_dir.chmod(stat.S_IRWXU)

        # Symlink escape outside declared root is blocked
        esc_ref = storage.ref("shared://gpfs/escape/secret.txt", profile="cluster-fs")
        with pytest.raises(StoragePermissionError, match="escapes declared filesystem root"):
            provider.resolve_worker_path(esc_ref, worker_id="worker-a", profile=prof)

        # Full provider I/O on worker-a
        assert provider.stat(ref, profile=prof).size == len(b"id,val\n1,42\n")
        with provider.open_read(ref, offset=0, length=6, profile=prof) as r:
            assert r.read() == b"id,val"
        out_copy = tmp_path / "copied.csv"
        mat = provider.materialize(ref, out_copy, profile=prof)
        assert mat.local_path.read_bytes() == b"id,val\n1,42\n"

        new_ref = storage.ref("shared://gpfs/results/out.txt", profile="cluster-fs")
        provider.put(new_ref, b"written!", profile=prof)
        assert (root_a / "results" / "out.txt").read_bytes() == b"written!"

        page = provider.list(
            storage.ref("shared://gpfs/results/", profile="cluster-fs", kind="prefix"), profile=prof
        )
        assert len(page.entries) == 1
        assert page.entries[0].ref.uri == "shared://gpfs/results/out.txt"

        # Unmapped worker raises config error
        with pytest.raises(StorageConfigError, match="No shared filesystem root"):
            provider.resolve_worker_path(ref, worker_id="worker-unknown", profile=prof)
    finally:
        for name in ("cluster-fs", "cluster-ro", "cluster-missing"):
            storage.unregister_profile(name)

    # Validation checks on profile builder
    with pytest.raises(StorageConfigError, match="scheme"):
        shared_filesystem_profile("bad", roots={"w": "/tmp"}, scheme="s3")
    with pytest.raises(StorageConfigError, match="at least one entry"):
        shared_filesystem_profile("bad", roots={})
    with pytest.raises(StorageConfigError, match="absolute path"):
        shared_filesystem_profile("bad", roots={"w": "rel/path"})
    with pytest.raises(StorageConfigError, match="default_root"):
        shared_filesystem_profile("bad", roots={}, default_root="rel/path")


class _FakeSshHost:
    """In-process simulator for `ssh`, `rsync`, and `sftp` commands backed by a directory."""

    def __init__(self, root: Path, *, fail_times: int = 0, deny_paths: set[str] | None = None):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.fail_times = fail_times
        self.deny_paths = deny_paths or set()
        self.commands: list[list[str]] = []

    def _map_remote(self, remote_path: str) -> Path:
        clean = remote_path.lstrip("/")
        return (self.root / clean).resolve()

    def run(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        self.commands.append(list(cmd))
        text = kwargs.get("text", True)
        # Enforce security invariant on every command: never allow agent forwarding!
        joined = " ".join(cmd)
        assert "ForwardAgent=no" in joined
        assert "BatchMode=yes" in joined
        assert " -A " not in f" {joined} "

        if self.fail_times > 0:
            self.fail_times -= 1
            err_msg = "ssh: connection reset by peer"
            return subprocess.CompletedProcess(
                cmd, 255, "" if text else b"", err_msg if text else err_msg.encode()
            )

        prog = cmd[0]
        if prog == "ssh":
            remote_cmd = cmd[-1]
            # Check denied paths
            for denied in self.deny_paths:
                if denied in remote_cmd:
                    err = f"Permission denied: {denied}"
                    return subprocess.CompletedProcess(
                        cmd, 1, "" if text else b"", err if text else err.encode()
                    )
            if remote_cmd.startswith("mkdir -p "):
                target = shlex.split(remote_cmd)[2]
                self._map_remote(target).mkdir(parents=True, exist_ok=True)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if remote_cmd.startswith("rm -f "):
                self._map_remote(shlex.split(remote_cmd)[-1]).unlink(missing_ok=True)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if remote_cmd.startswith("python3 -c "):
                # Execute the real remote program. Only translate its absolute
                # path arguments into the temporary host filesystem.
                _, _, code, *args = shlex.split(remote_cmd)
                mapped = [str(self._map_remote(a)) if a.startswith("/") else a for a in args]
                return subprocess.run([sys.executable, "-c", code, *mapped], **kwargs)
            raise AssertionError(f"Unhandled fake ssh cmd: {remote_cmd}")

        if prog == "rsync":
            # Verify --delete is NEVER passed
            assert "--delete" not in cmd
            src_arg, dst_arg = cmd[-2], cmd[-1]
            if ":" in src_arg:
                _, rpath = src_arg.split(":", 1)
                for denied in self.deny_paths:
                    if denied in rpath:
                        return subprocess.CompletedProcess(cmd, 23, "", "Permission denied")
                src_p = self._map_remote(rpath)
                dst_p = Path(dst_arg)
                if not src_p.exists():
                    return subprocess.CompletedProcess(cmd, 23, "", "No such file or directory")
                if src_p.is_dir():
                    dst_p.mkdir(parents=True, exist_ok=True)
                    for item in src_p.rglob("*"):
                        if item.is_file():
                            rel = item.relative_to(src_p)
                            out = dst_p / rel
                            out.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(item, out)
                else:
                    shutil.copy2(src_p, dst_p)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            _, rpath = dst_arg.split(":", 1)
            src_p = Path(src_arg)
            dst_p = self._map_remote(rpath)
            if src_p.is_dir():
                dst_p.mkdir(parents=True, exist_ok=True)
                for item in src_p.rglob("*"):
                    if item.is_file():
                        rel = item.relative_to(src_p)
                        out = dst_p / rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, out)
            else:
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if prog == "sftp":
            batch = kwargs.get("input", "")
            parts = shlex.split(batch.strip())
            verb, a, b = parts[0], parts[1], parts[2]
            if verb == "get":
                src_p = self._map_remote(a)
                if not src_p.exists():
                    return subprocess.CompletedProcess(cmd, 1, "", "No such file or directory")
                shutil.copy2(src_p, Path(b))
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if verb == "put":
                dst_p = self._map_remote(b)
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(a), dst_p)
                return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"Unexpected command: {cmd}")


def test_ssh_storage_rsync_and_sftp_spaces_retries_and_unrelated_files(tmp_path):
    host_sim = _FakeSshHost(tmp_path / "remote_host", fail_times=1)
    provider = SshStorageProvider(runner=host_sim.run, retry_sleep_s=0.0)
    assert provider.capabilities().read and provider.capabilities().write
    assert not provider.capabilities().mount

    prof = ssh_storage_profile(
        "archive-rsync",
        host="storage.internal",
        user="alice",
        port=2222,
        identity_file="/tmp/fake_key",
        known_hosts_file="/tmp/known_hosts",
        transport="rsync",
        max_retries=3,
    )
    sftp_prof = ssh_storage_profile(
        "archive-sftp",
        host="storage.internal",
        port=2222,
        transport="sftp",
        scheme="sftp",
    )
    storage.register_profile(prof, replace=True)
    storage.register_profile(sftp_prof, replace=True)
    try:
        # Put single file with spaces in path (retries transparently past 1 transient drop!)
        ref = storage.ref("ssh://storage.internal/data dir/my file.bin", profile="archive-rsync")
        payload = b"hello ssh storage with spaces!"
        info = provider.put(ref, payload, profile=prof)
        assert info.size == len(payload)
        assert info.digest == compute_sha256_bytes(payload)

        # Conditional write overwrite=False refuses existing file
        with pytest.raises(StorageConflictError, match="already exists"):
            provider.put(ref, b"other", overwrite=False, profile=prof)

        # Stat + ranged read
        assert provider.stat(ref, profile=prof).size == len(payload)
        with provider.open_read(ref, offset=6, length=3, profile=prof) as reader:
            assert reader.read() == b"ssh"

        # Materialize into a directory containing an unrelated file -> unrelated file untouched!
        local_dir = tmp_path / "local_dl"
        local_dir.mkdir()
        unrelated = local_dir / "keep-me.txt"
        unrelated.write_text("precious unrelated data")
        dest_file = local_dir / "my file.bin"
        mat = provider.materialize(ref, dest_file, profile=prof)
        assert dest_file.read_bytes() == payload
        assert mat.digest == compute_sha256_bytes(payload)
        assert unrelated.read_text() == "precious unrelated data"
        with pytest.raises(StorageConflictError, match="already exists"):
            provider.materialize(ref, dest_file, overwrite=False, profile=prof)

        # Directory sync_from_local & sync_to_local preserve unrelated files at both ends
        src_tree = tmp_path / "src_tree"
        (src_tree / "sub").mkdir(parents=True)
        (src_tree / "sub" / "a.txt").write_text("alpha")
        remote_unrelated = host_sim._map_remote("/tree dir/unrelated.txt")
        remote_unrelated.parent.mkdir(parents=True, exist_ok=True)
        remote_unrelated.write_text("remote-keep")

        tree_ref = storage.ref(
            "ssh://storage.internal/tree dir/", profile="archive-rsync", kind="prefix"
        )
        sync_up = provider.sync_from_local(src_tree, tree_ref, profile=prof)
        assert len(sync_up.copied) == 1
        assert remote_unrelated.read_text() == "remote-keep"

        dl_tree = tmp_path / "dl_tree"
        dl_tree.mkdir()
        (dl_tree / "local-unrelated.txt").write_text("local-keep")
        sync_down = provider.sync_to_local(tree_ref, dl_tree, profile=prof)
        assert len(sync_down.copied) >= 2
        assert (dl_tree / "sub" / "a.txt").read_text() == "alpha"
        assert (dl_tree / "local-unrelated.txt").read_text() == "local-keep"

        # SFTP transport path works identically (single file + directory tree)
        sftp_ref = storage.ref("sftp://storage.internal/sftp dir/item.bin", profile="archive-sftp")
        provider.put(sftp_ref, b"sftp-bytes", profile=sftp_prof)
        sftp_out = tmp_path / "sftp_item.bin"
        provider.materialize(sftp_ref, sftp_out, profile=sftp_prof)
        assert sftp_out.read_bytes() == b"sftp-bytes"

        sftp_dir_ref = storage.ref(
            "sftp://storage.internal/sftp_tree/", profile="archive-sftp", kind="prefix"
        )
        assert len(provider.sync_from_local(src_tree, sftp_dir_ref, profile=sftp_prof).copied) == 1
        sftp_dl_dir = tmp_path / "sftp_dl_tree"
        assert len(provider.sync_to_local(sftp_dir_ref, sftp_dl_dir, profile=sftp_prof).copied) == 1
        assert (sftp_dl_dir / "sub" / "a.txt").read_text() == "alpha"

        # List pagination
        page1 = provider.list(tree_ref, page_size=1, profile=prof)
        assert len(page1.entries) == 1 and page1.next_token == "1"
    finally:
        storage.unregister_profile("archive-rsync")
        storage.unregister_profile("archive-sftp")


def test_ssh_storage_errors_permission_denied_missing_and_exhausted_retries(tmp_path):
    host_sim = _FakeSshHost(tmp_path / "remote_err", deny_paths={"/secret"})
    provider = SshStorageProvider(runner=host_sim.run, retry_sleep_s=0.0)
    prof = ssh_storage_profile("err-box", host="storage.internal", max_retries=2)
    storage.register_profile(prof, replace=True)
    try:
        with pytest.raises(StoragePermissionError, match="permission denied"):
            provider.stat(
                storage.ref("ssh://storage.internal/secret/a", profile="err-box"), profile=prof
            )

        with pytest.raises(StorageNotFoundError, match="not found"):
            provider.stat(
                storage.ref("ssh://storage.internal/missing.bin", profile="err-box"), profile=prof
            )

        # Exhausted transient retries raise StorageTransientError
        flaky = _FakeSshHost(tmp_path / "flaky", fail_times=5)
        flaky_prov = SshStorageProvider(runner=flaky.run, retry_sleep_s=0.0)
        with pytest.raises(StorageTransientError, match="transient failure"):
            flaky_prov.stat(
                storage.ref("ssh://storage.internal/a", profile="err-box"), profile=prof
            )
        assert len(flaky.commands) == 2  # bounded by max_retries=2
    finally:
        storage.unregister_profile("err-box")

    # Profile validation errors
    with pytest.raises(StorageConfigError, match="scheme"):
        ssh_storage_profile("bad", host="h", scheme="s3")
    with pytest.raises(StorageConfigError, match="non-empty host"):
        ssh_storage_profile("bad", host="  ")
    with pytest.raises(StorageConfigError, match="user="):
        ssh_storage_profile("bad", host="alice@box")
    with pytest.raises(StorageConfigError, match="port"):
        ssh_storage_profile("bad", host="box", port=70000)
    with pytest.raises(StorageConfigError, match="transport"):
        ssh_storage_profile("bad", host="box", transport="scp")
    with pytest.raises(StorageConfigError, match="max_retries"):
        ssh_storage_profile("bad", host="box", max_retries=0)
    with pytest.raises(StorageConfigError, match="remote_root"):
        ssh_storage_profile("bad", host="box", remote_root="relative")


def test_transfer_route_resolution_mount_direct_and_relay_opt_in(tmp_path):
    gpfs_root = tmp_path / "gpfs"
    gpfs_root.mkdir()
    gpfs_prof = shared_filesystem_profile(
        "gpfs-route", roots={"node-1": str(gpfs_root)}, default_root="/mnt/gpfs"
    )
    ssh_prof = ssh_storage_profile("box-route", host="storage.internal", user="alice")
    storage.register_profile(gpfs_prof, replace=True)
    storage.register_profile(ssh_prof, replace=True)
    try:
        # 1. Shared filesystem -> mount, zero upload
        r_shared = resolve_transfer_route(
            storage.ref("shared://gpfs/data/in.csv", profile="gpfs-route"),
            compute_backend="ssh",
            compute_host="node-1",
            profile=gpfs_prof,
        )
        assert r_shared.strategy == "mount"
        assert r_shared.requires_upload is False
        assert r_shared.via_submitter is False
        assert r_shared.resolved_path == f"{gpfs_root}/data/in.csv"
        assert r_shared.to_dict()["strategy"] == "mount"

        # 2. Worker-local path -> mount, zero upload
        r_worker = resolve_transfer_route(
            storage.ref("worker:///scratch/local.bin"),
            compute_backend="ssh",
            compute_host="node-1",
        )
        assert r_worker.strategy == "mount" and not r_worker.requires_upload

        # 3. SSH storage on SAME host as compute -> mount, zero upload
        r_same = resolve_transfer_route(
            storage.ref("ssh://storage.internal/data/in.bin", profile="box-route"),
            compute_backend="ssh",
            compute_host="alice@storage.internal",
            profile=ssh_prof,
        )
        assert r_same.strategy == "mount" and not r_same.requires_upload

        # 4. SSH storage on DISTINCT host from SSH compute -> direct transfer
        r_direct = resolve_transfer_route(
            storage.ref("ssh://storage.internal/data/in.bin", profile="box-route"),
            compute_backend="ssh",
            compute_host="compute-gpu-1",
            profile=ssh_prof,
        )
        assert (
            r_direct.strategy == "direct"
            and r_direct.requires_upload
            and not r_direct.via_submitter
        )
        assert r_direct.resolved_host == "storage.internal"

        # 5. SSH storage from a different backend (Modal/Cloudflare) -> relay requires opt-in!
        ssh_dest = storage.ref("ssh://storage.internal/out/run1", profile="box-route")
        with pytest.raises(StoragePermissionError, match="allow_submitter_relay=True"):
            resolve_transfer_route(ssh_dest, compute_backend="modal", profile=ssh_prof)

        r_relay = resolve_transfer_route(
            ssh_dest,
            compute_backend="modal",
            profile=ssh_prof,
            allow_submitter_relay=True,
        )
        assert r_relay.strategy == "relay" and r_relay.via_submitter is True

        # 6. Submitter-local and object-store routes
        r_local = resolve_transfer_route(storage.ref("/tmp/a.bin"), compute_backend="local")
        assert r_local.strategy == "mount" and not r_local.requires_upload
        r_stage = resolve_transfer_route(storage.ref("/tmp/a.bin"), compute_backend="modal")
        assert r_stage.strategy == "direct" and r_stage.via_submitter is True
        r_s3 = resolve_transfer_route(storage.ref("s3://b/k"), compute_backend="modal")
        assert r_s3.strategy == "direct" and r_s3.via_submitter is False

        # 7. Native mount resolution in resolve_volumes for ssh backend
        resolved = resolve_volumes(
            "ssh",
            {"/data": storage.volume("shared://gpfs/data", profile="gpfs-route", mode="mount")},
            fn_name="train",
        )
        assert resolved[0].delivery == "mount"
        assert resolved[0].write_visibility == "readonly"
    finally:
        storage.unregister_profile("gpfs-route")
        storage.unregister_profile("box-route")


def test_cluster_and_ssh_edge_cases(tmp_path):
    # Shared filesystem default_root + default_roots + create_if_missing + invalid access
    root = tmp_path / "default_gpfs"
    root.mkdir()
    prof_def = shared_filesystem_profile("def-fs", roots={}, default_root=str(root))
    storage.register_profile(prof_def, replace=True)
    try:
        prov = SharedFilesystemProvider(default_roots={"fallback_fs": str(root)})
        missing_ref = storage.ref("shared://gpfs/new_dir/output", profile="def-fs")
        with pytest.raises(StorageConfigError, match="access"):
            prov.validate_mount(missing_ref, access="bad", profile=prof_def)
        with pytest.raises(StorageNotFoundError, match="does not exist"):
            prov.validate_mount(missing_ref, access="rw", profile=prof_def, create_if_missing=False)
        target = prov.validate_mount(
            missing_ref, access="rw", profile=prof_def, create_if_missing=True
        )
        assert target == (root / "new_dir" / "output").resolve()

        # Provider-level default_roots fallback when profile is None
        fb_ref = storage.ref("shared://fallback_fs/sub.txt")
        (root / "sub.txt").write_text("ok")
        assert prov.stat(fb_ref).size == 2

        # Route resolution using default_root + error when unmapped
        r_def = resolve_transfer_route(
            missing_ref, compute_backend="ssh", worker_id="other-node", profile=prof_def
        )
        assert r_def.strategy == "mount"
        with pytest.raises(StorageConfigError, match="no mapped root"):
            resolve_transfer_route(storage.ref("shared://unmapped/file.txt"), compute_backend="ssh")
    finally:
        storage.unregister_profile("def-fs")

    # WorkerPathProvider rejects non-absolute ref if constructed directly
    wprov = WorkerPathProvider()
    with pytest.raises(StorageConfigError, match="must be absolute"):
        wprov.stat(storage.StorageRef(scheme="worker", location="relative/path", provider="worker"))

    # SSH edge cases: remote_root, host mismatch, sftp opts, digest check
    host_sim = _FakeSshHost(tmp_path / "ssh_edges")
    ssh_prov = SshStorageProvider(runner=host_sim.run, retry_sleep_s=0.0)
    prof_root = ssh_storage_profile(
        "sftp-rooted",
        host="box.internal",
        identity_file="/tmp/id_ed25519",
        known_hosts_file="/tmp/kh",
        transport="sftp",
        scheme="sftp",
        remote_root="/srv/data",
    )
    storage.register_profile(prof_root, replace=True)
    try:
        with pytest.raises(StorageConfigError, match="does not match"):
            ssh_prov.stat(
                storage.ref("sftp://wrong.internal/a.bin", profile="sftp-rooted"),
                profile=prof_root,
            )
        ref = storage.ref("sftp://box.internal/sub/a.bin", profile="sftp-rooted")
        src_file = tmp_path / "src.bin"
        src_file.write_bytes(b"payload-123")
        digest = compute_sha256_bytes(b"payload-123")
        info = ssh_prov.put(ref, src_file, expected_digest=digest, profile=prof_root)
        assert info.size == 11
        pinned = storage.ref("sftp://box.internal/sub/a.bin", profile="sftp-rooted", digest=digest)
        mat = ssh_prov.materialize(pinned, tmp_path / "mat.bin", profile=prof_root)
        assert mat.digest == digest

        with pytest.raises(StorageConfigError, match="offset"):
            ssh_prov.open_read(ref, offset=-1, profile=prof_root)
        with pytest.raises(StorageConfigError, match="length"):
            ssh_prov.open_read(ref, length=-1, profile=prof_root)
        with pytest.raises(StorageNotFoundError, match="does not exist"):
            ssh_prov.sync_from_local(tmp_path / "no-such-dir", ref, profile=prof_root)
    finally:
        storage.unregister_profile("sftp-rooted")

    with pytest.raises(StorageConfigError, match="non-empty strings"):
        shared_filesystem_profile("bad-k", roots={"  ": "/tmp"})


@pytest.fixture(params=["rsync", "sftp"])
def remote_store(request, tmp_path):
    host = _FakeSshHost(tmp_path / "server")
    profile = ssh_storage_profile("test", host="box", transport=request.param, max_retries=2)
    return host, profile, storage.ref("ssh://box/root dir/output file")


def _upload(cmd, kwargs):
    return cmd[0] == "rsync" or (cmd[0] == "sftp" and kwargs["input"].startswith("put "))


@pytest.mark.parametrize("mode", ["create", "update"])
def test_ssh_conditional_competition(remote_store, mode):
    host, profile, ref = remote_store
    barrier = threading.Barrier(4)
    stages = []

    def runner(cmd, **kwargs):
        result = host.run(cmd, **kwargs)
        if _upload(cmd, kwargs):
            stages.append(cmd[-1] if cmd[0] == "rsync" else shlex.split(kwargs["input"])[-1])
            barrier.wait(timeout=30)
        return result

    provider = SshStorageProvider(runner=runner, retry_sleep_s=0)
    path = host._map_remote("/root dir/output file")
    conditions = dict(if_none_match=True)
    if mode == "update":
        path.parent.mkdir()
        path.write_bytes(b"initial")
        original = provider.stat(ref, profile=profile)
        assert original.version
        conditions = dict(if_match=original.version)

    def write(i):
        payload = bytes([i]) * 100
        try:
            result = provider.put(ref, payload, profile=profile, **conditions)
        except StorageConflictError:
            return None
        assert result.digest == compute_sha256_bytes(payload)
        return result, payload

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(write, range(4)))
    assert len(set(stages)) == 4
    ((winner, payload),) = [r for r in results if r is not None]
    assert path.read_bytes() == payload
    assert winner.version and winner.version == provider.stat(ref, profile=profile).version
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("mode", ["create", "update", "overwrite_false"])
def test_ssh_competitor_during_upload(remote_store, mode):
    host, profile, ref = remote_store
    path = host._map_remote("/root dir/output file")

    def runner(cmd, **kwargs):
        result = host.run(cmd, **kwargs)
        if _upload(cmd, kwargs):
            path.write_bytes(b"concurrent winner")
        return result

    provider = SshStorageProvider(runner=runner, retry_sleep_s=0)
    conditions = {"if_none_match": True} if mode == "create" else {"overwrite": False}
    if mode == "update":
        path.parent.mkdir()
        path.write_bytes(b"initial")
        conditions = {"if_match": provider.stat(ref, profile=profile).version}
    with pytest.raises(StorageConflictError):
        provider.put(ref, b"loser", profile=profile, **conditions)
    assert path.read_bytes() == b"concurrent winner"
    assert list(path.parent.iterdir()) == [path]


def test_ssh_version_pins_and_stale_updates(remote_store, tmp_path):
    host, profile, ref = remote_store
    provider = SshStorageProvider(runner=host.run, retry_sleep_s=0)
    with pytest.raises(StorageConflictError):
        provider.put(ref, b"missing", if_match="old", profile=profile)
    old = provider.put(ref, b"first", profile=profile)
    assert old.ref.version == old.version and old.version
    assert provider.stat(old.ref, profile=profile).version == old.version
    with provider.open_read(old.ref, profile=profile) as stream:
        assert stream.read() == b"first"
    new = provider.put(ref, b"newer", if_match=old.version, profile=profile)
    assert new.version and old.version != new.version
    with pytest.raises(StorageConflictError):
        provider.put(ref, b"stale", if_match=old.version, profile=profile)
    with pytest.raises(StorageConflictError):
        provider.stat(old.ref, profile=profile)
    with pytest.raises(StorageConflictError):
        provider.open_read(old.ref, profile=profile)
    with pytest.raises(StorageConflictError):
        provider.materialize(old.ref, tmp_path / "old", profile=profile)
    assert not (tmp_path / "old").exists()
    assert provider.stat(ref, profile=profile).version == new.version
    assert host._map_remote("/root dir/output file").read_bytes() == b"newer"


@pytest.mark.parametrize("failure", ["upload", "commit", "corrupt"])
def test_ssh_stage_cleanup(remote_store, failure):
    host, profile, ref = remote_store
    path = host._map_remote("/root dir/output file")
    path.parent.mkdir()
    path.write_bytes(b"unchanged")
    unrelated = path.with_name("other.runplz.tmp")
    unrelated.write_bytes(b"keep")
    uploads = 0

    def runner(cmd, **kwargs):
        nonlocal uploads
        if failure == "commit" and uploads and cmd[0] == "ssh" and not cmd[-1].startswith("rm "):
            return subprocess.CompletedProcess(cmd, 255, "", "connection reset")
        result = host.run(cmd, **kwargs)
        if _upload(cmd, kwargs):
            uploads += 1
            if failure == "upload":
                return subprocess.CompletedProcess(cmd, 255, "", "connection reset")
            if failure == "corrupt":
                (stage,) = set(path.parent.iterdir()) - {path, unrelated}
                stage.write_bytes(b"bad")
        return result

    provider = SshStorageProvider(runner=runner, retry_sleep_s=0)
    error = storage.StorageIntegrityError if failure == "corrupt" else StorageTransientError
    with pytest.raises(error):
        provider.put(ref, b"replacement", profile=profile)
    assert uploads == (2 if failure == "upload" else 1)
    assert path.read_bytes() == b"unchanged" and unrelated.read_bytes() == b"keep"
    assert set(path.parent.iterdir()) == {path, unrelated}


def test_ssh_lost_commit_reply_does_not_replay_or_delete_target(remote_store):
    host, profile, ref = remote_store
    commits = []

    def lost_reply(cmd, **kwargs):
        result = host.run(cmd, **kwargs)
        if cmd[0] == "ssh" and cmd[-1].startswith("python3 -c "):
            commits.append(result.returncode)
            return subprocess.CompletedProcess(cmd, 255, "", "connection reset")
        return result

    provider = SshStorageProvider(runner=lost_reply, retry_sleep_s=0)
    with pytest.raises(StorageTransientError):
        provider.put(ref, b"committed", if_none_match=True, profile=profile)
    path = host._map_remote("/root dir/output file")
    assert commits == [0]
    assert path.read_bytes() == b"committed"
    assert list(path.parent.iterdir()) == [path]


def test_ssh_legacy_rsync_quotes_only_remote_path(tmp_path):
    host = _FakeSshHost(tmp_path / "remote")
    fallback = []

    def legacy(cmd, **kwargs):
        if cmd[0] == "rsync":
            if "-s" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "rsync: invalid option -- s\n")
            cmd = list(cmd)
            remote_arg = -1 if cmd[-1].startswith("box:") else -2
            target, path = cmd[remote_arg].split(":", 1)
            # Simulate the remote shell parsing the old client's argument.
            (decoded,) = shlex.split(path)
            assert path == shlex.quote(decoded)
            fallback.append(remote_arg)
            cmd[remote_arg] = f"{target}:{decoded}"
        return host.run(cmd, **kwargs)

    provider = SshStorageProvider(runner=legacy, retry_sleep_s=0)
    ref = storage.ref("ssh://box/parent's folder/a file")
    provider.put(ref, b"content")
    dest = tmp_path / "local dir:" / "file"
    provider.materialize(ref, dest)
    assert dest.read_bytes() == b"content"
    assert fallback == [-1, -2]
