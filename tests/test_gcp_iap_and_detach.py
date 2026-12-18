"""Tests for GCP private-subnet IAP SSH tunneling and detached VM self-teardown (#279)."""

import json
from pathlib import Path
from unittest import mock

import fake_cloud
import pytest

from runplz import App, GcpConfig, Image, cli, runs
from runplz.backends import gcp, provisioning
from runplz.backends import ssh_common as sc


def _app(tmp_path: Path, **cfg_kwargs) -> tuple[App, object]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    job = repo / "job.py"
    if not job.exists():
        job.write_text("# job\n")
    cfg_kwargs.setdefault("project", "my-proj")
    cfg_kwargs.setdefault("zone", "us-east1-b")
    app = App("ingest", gcp_config=GcpConfig(**cfg_kwargs))
    app.repo_root = repo

    @app.function(image=Image.from_registry("ubuntu:22.04"), min_cpu=4)
    def run_task():
        return {"ok": True}

    run_task.module_file = str(job)
    return app, run_task


# ---------------------------------------------------------------------------
# GcpConfig validation


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"no_address": "yes"}, "no_address"),
        ({"iap_tunnel": "auto"}, "iap_tunnel"),
        ({"detach": "true"}, "detach"),
        ({"ssh_user": "   "}, "ssh_user"),
        ({"ssh_key_path": "/nonexistent/gce-key"}, "ssh_key_path"),
    ],
)
def test_gcp_config_validates_private_and_detach_fields(kw, match):
    with pytest.raises(ValueError, match=match):
        GcpConfig(project="p", zone="us-east1-b", **kw)


def test_uses_iap_defaults_to_no_address_and_respects_explicit_override():
    assert gcp.uses_iap(GcpConfig(project="p", zone="z")) is False
    assert gcp.uses_iap(GcpConfig(project="p", zone="z", no_address=True)) is True
    assert (
        gcp.uses_iap(GcpConfig(project="p", zone="z", no_address=True, iap_tunnel=False)) is False
    )
    assert gcp.uses_iap(GcpConfig(project="p", zone="z", no_address=False, iap_tunnel=True)) is True


# ---------------------------------------------------------------------------
# Create command flags


def test_create_command_emits_no_address_and_detached_safety_flags(tmp_path):
    cfg = GcpConfig(
        project="my-proj",
        zone="us-east1-b",
        subnet="private-subnet",
        no_address=True,
        detach=True,
        on_finish="delete",
        max_runtime_seconds=7200,
    )
    app = App("ingest", gcp_config=cfg)
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("ubuntu:22.04"), min_cpu=4)
    def work():
        pass

    cmd = gcp.build_create_command(
        cfg,
        work,
        name="runplz-ingest-work-abc",
        machine_type="n2-standard-4",
        accelerator=None,
        detached=True,
    )
    assert "--subnet=private-subnet" in cmd
    assert "--no-address" in cmd
    assert "--scopes=cloud-platform" in cmd
    assert "--max-run-duration=7200s" in cmd
    assert "--instance-termination-action=DELETE" in cmd


def test_create_command_preserves_explicit_scopes_and_stop_termination_action(tmp_path):
    cfg = GcpConfig(
        project="my-proj",
        zone="us-east1-b",
        scopes="compute-rw,storage-rw",
        detach=True,
        on_finish="stop",
        max_runtime_seconds=3600,
    )
    app = App("ingest", gcp_config=cfg)
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("ubuntu:22.04"))
    def work():
        pass

    cmd = gcp.build_create_command(
        cfg,
        work,
        name="box-1",
        machine_type="n2-standard-4",
        accelerator=None,
        detached=True,
    )
    assert "--scopes=compute-rw,storage-rw" in cmd
    assert "--scopes=cloud-platform" not in cmd
    assert "--max-run-duration=3600s" in cmd
    assert "--instance-termination-action=STOP" in cmd


def test_create_command_omits_auto_scope_for_detached_leave(tmp_path):
    cfg = GcpConfig(project="my-proj", zone="us-east1-b", detach=True, on_finish="leave")
    app = App("ingest", gcp_config=cfg)
    app.repo_root = tmp_path

    @app.function(image=Image.from_registry("ubuntu:22.04"))
    def work():
        pass

    cmd = gcp.build_create_command(
        cfg,
        work,
        name="box-1",
        machine_type="n2-standard-4",
        accelerator=None,
        detached=True,
    )
    assert not any(flag.startswith("--scopes=") for flag in cmd)
    assert not any(flag.startswith("--max-run-duration=") for flag in cmd)


# ---------------------------------------------------------------------------
# IAP proxy command + gcloud ssh --dry-run parser


def test_parse_gcloud_ssh_dry_run_extracts_oslogin_user_and_identity():
    sample = (
        "/usr/bin/ssh -t -i /Users/alice/.ssh/google_compute_engine "
        "-o CheckHostIP=no -o IdentitiesOnly=yes "
        '-o "ProxyCommand /usr/bin/python3 gcloud.py compute start-iap-tunnel box-1 %p '
        '--listen-on-stdin --project=p --zone=us-east1-b --verbosity=warning" '
        "-o ProxyUseFdpass=no alice_example_edu@compute.7853786400331218395\n"
    )
    user, key = gcp.parse_gcloud_ssh_dry_run(sample)
    assert user == "alice_example_edu"
    assert key == "/Users/alice/.ssh/google_compute_engine"


def test_parse_gcloud_ssh_dry_run_handles_empty_or_malformed_output():
    assert gcp.parse_gcloud_ssh_dry_run("") == (None, None)
    assert gcp.parse_gcloud_ssh_dry_run('ssh -o "unclosed') == (None, None)
    assert gcp.parse_gcloud_ssh_dry_run("/usr/bin/ssh -l bob -i /k -- box") == ("bob", "/k")


def test_iap_proxy_command_targets_instance_project_and_zone():
    cfg = GcpConfig(project="proj-1", zone="us-east1-b", no_address=True)
    proxy = gcp.iap_proxy_command(cfg, "runplz-job-1")
    assert "gcloud compute start-iap-tunnel runplz-job-1 %p" in proxy
    assert "--listen-on-stdin" in proxy
    assert "--project=proj-1" in proxy
    assert "--zone=us-east1-b" in proxy


# ---------------------------------------------------------------------------
# VM-side post-exit self-teardown hook


def test_vm_self_finish_hook_delete_has_gcloud_and_metadata_rest_fallback():
    cfg = GcpConfig(project="my-proj", zone="us-east1-b", on_finish="delete")
    hook = gcp.build_vm_self_finish_hook(cfg, "box-1")
    assert hook is not None
    assert "gcloud compute instances delete box-1" in hook
    assert "--project=my-proj" in hook
    assert "--zone=us-east1-b" in hook
    assert "--delete-disks=all" in hook
    assert (
        "metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
        in hook
    )
    assert "-X DELETE" in hook
    assert "/projects/my-proj/zones/us-east1-b/instances/box-1" in hook


def test_vm_self_finish_hook_stop_and_leave():
    stop_hook = gcp.build_vm_self_finish_hook(
        GcpConfig(project="p", zone="z", on_finish="stop"), "box-1"
    )
    assert stop_hook is not None
    assert "gcloud compute instances stop box-1" in stop_hook
    assert "/instances/box-1/stop" in stop_hook
    assert "shutdown -h now" in stop_hook

    assert (
        gcp.build_vm_self_finish_hook(GcpConfig(project="p", zone="z", on_finish="leave"), "box-1")
        is None
    )


# ---------------------------------------------------------------------------
# Detached launch + dry-run + fake_cloud e2e


def test_gcp_dry_run_with_no_address_and_detach_executes_nothing(tmp_path, capsys):
    app, fn = _app(
        tmp_path,
        no_address=True,
        detach=True,
        max_runtime_seconds=1800,
        dry_run=True,
    )
    app.bind("gcp")
    with mock.patch.object(provisioning.subprocess, "run") as run_mock:
        fn.remote()
    run_mock.assert_not_called()
    out = capsys.readouterr().out
    assert "--no-address" in out
    assert "--scopes=cloud-platform" in out
    assert "--max-run-duration=1800s" in out
    assert "--tunnel-through-iap" in out
    assert "detached mode" in out
    assert "nothing was created" in out


def test_gcp_iap_and_detach_via_fake_cloud_cli_tears_down_on_ssh_failure(
    tmp_path, sandbox_bin, fast_clock
):
    """If SSH never becomes reachable before detached launch lands, teardown MUST still run."""
    log = fake_cloud.install(sandbox_bin, name="gcloud")
    fake_cloud.install_unreachable_ssh(sandbox_bin)
    app, fn = _app(
        tmp_path,
        no_address=True,
        detach=True,
        max_runtime_seconds=3600,
        ssh_ready_wait_seconds=1,
    )
    with pytest.raises(Exception):
        gcp.run(app, fn, [], {})

    creates = fake_cloud.calls_matching(log, "create")
    assert len(creates) == 1
    assert "--no-address" in creates[0]
    assert "--scopes=cloud-platform" in creates[0]
    assert "--max-run-duration=3600s" in creates[0]
    assert "--instance-termination-action=DELETE" in creates[0]

    ssh_dry_runs = fake_cloud.calls_matching(log, "ssh", "--tunnel-through-iap", "--dry-run")
    assert len(ssh_dry_runs) == 1
    assert not fake_cloud.calls_matching(log, "config-ssh")

    # Failed before detached launch landed -> client-side delete must still fire.
    deletes = fake_cloud.calls_matching(log, "delete")
    assert len(deletes) == 1
    assert "--delete-disks=all" in deletes[0]


def test_gcp_detached_launch_skips_client_teardown_and_threads_hook_and_iap(tmp_path):
    """When detached dispatch succeeds, client-side teardown is skipped and VM owns on_finish."""
    app, fn = _app(tmp_path, no_address=True, detach=True, on_finish="delete")
    captured = {}
    teardown_called = {"n": 0}

    def fake_dispatch(**kw):
        captured.update(kw)
        return sc.DispatchResult(
            exit_code=None,
            container_name="runplz-c",
            remote_run=sc.make_remote_run_context(
                backend="gcp", target=kw["target"], function_name=fn.name
            ),
        )

    def fake_run_cli(cmd, **kw):
        if "ssh" in cmd and "--dry-run" in cmd:
            return mock.Mock(
                returncode=0,
                stdout="/usr/bin/ssh -i /keys/gce alice_org@compute.999\n",
                stderr="",
            )
        if "delete" in cmd:
            teardown_called["n"] += 1
        return mock.Mock(returncode=0, stdout="[]", stderr="")

    with (
        mock.patch.object(gcp, "run_cli", side_effect=fake_run_cli),
        mock.patch.object(sc, "wait_until_ssh_reachable"),
        mock.patch.object(sc, "dispatch_to_target", side_effect=fake_dispatch),
    ):
        gcp.run(app, fn, [], {}, outputs_dir="out")

    assert teardown_called["n"] == 0, "detached run must hand teardown to the VM, not delete now"
    assert captured["detach"] is True
    assert captured["target"].startswith("alice_org@runplz-ingest-run-task-")
    assert captured["ssh_opts"].identity_file == "/keys/gce"
    assert "gcloud compute start-iap-tunnel" in captured["ssh_opts"].proxy_command
    assert "gcloud compute instances delete" in captured["post_exit_hook"]
    assert captured["manifest_extra"]["detached"] is True
    assert captured["manifest_extra"]["gcp"]["on_finish"] == "delete"
    assert captured["manifest_extra"]["gcp"]["iap_tunnel"] is True


def test_dispatch_to_target_detach_docker_skips_wait_and_container_rm(tmp_path):
    """Docker detached mode starts the container with post_exit_hook and returns."""
    app, fn = _app(tmp_path, detach=True)
    seen = {"container_cmd": None, "synced_meta_only": None, "streamed": False, "rm_called": False}

    def fake_run_container_detached(**kw):
        seen["container_cmd"] = kw.get("post_exit_hook")

    def fake_rsync_down(*args, **kw):
        seen["synced_meta_only"] = kw.get("metadata_only")

    def fake_stream(*args, **kw):
        seen["streamed"] = True
        return 0

    def fake_ssh_capture(target, cmd, **kw):
        if "docker rm" in cmd:
            seen["rm_called"] = True
        return mock.Mock(returncode=0, stdout="", stderr="")

    with (
        mock.patch.object(sc, "prepare_remote_run"),
        mock.patch.object(sc, "ensure_remote_rsync"),
        mock.patch.object(sc, "rsync_up"),
        mock.patch.object(sc, "check_preconditions"),
        mock.patch.object(sc, "ensure_docker"),
        mock.patch.object(sc, "remote_has_nvidia", return_value=False),
        mock.patch.object(sc, "build_image"),
        mock.patch.object(sc, "run_container_detached", side_effect=fake_run_container_detached),
        mock.patch.object(sc, "stream_and_wait", side_effect=fake_stream),
        mock.patch.object(sc, "rsync_down", side_effect=fake_rsync_down),
        mock.patch.object(sc, "ssh_capture", side_effect=fake_ssh_capture),
    ):
        res = sc.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="alice@box-1",
            backend="gcp",
            outputs_dir="out",
            mode="docker",
            detach=True,
            post_exit_hook="echo self-delete",
        )

    assert res.exit_code is None
    assert seen["container_cmd"] == "echo self-delete"
    assert seen["streamed"] is False
    assert seen["synced_meta_only"] is True
    assert seen["rm_called"] is False


def test_run_container_detached_embeds_post_exit_hook_and_hup_guard(tmp_path):
    app, fn = _app(tmp_path, detach=True)
    remote_run = sc.make_remote_run_context(backend="gcp", target="alice@box", function_name="t")
    executed = []
    with mock.patch.object(
        sc, "ssh_exec", side_effect=lambda target, cmd, **kw: executed.append(cmd)
    ):
        sc.run_container_detached(
            target="alice@box",
            container_name="runplz-c1",
            function=fn,
            rel_script="job.py",
            args=[],
            kwargs={},
            gpu_flag="",
            app_name=app.name,
            remote_run=remote_run,
            post_exit_hook="gcloud compute instances delete box-1 --quiet",
        )
    assert len(executed) == 1
    cmd = executed[0]
    assert "trap '' HUP;" in cmd
    assert "sudo docker rm -f runplz-c1" in cmd
    assert "gcloud compute instances delete box-1 --quiet" in cmd


# ---------------------------------------------------------------------------
# Detached GCP lifecycle: status, kill, CLI --detach


def _write_detached_gcp_manifest(out_dir: Path, *, on_finish: str = "delete") -> None:
    meta = out_dir / ".runplz"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "run.json").write_text(
        json.dumps(
            {
                "run_id": "20261218-run-1",
                "backend": "gcp",
                "target": "alice@runplz-box-1",
                "function": "run_task",
                "detached": True,
                "gcp": {
                    "instance": "runplz-box-1",
                    "project": "my-proj",
                    "zone": "us-east1-b",
                    "on_finish": on_finish,
                    "iap_tunnel": True,
                },
                "remote_paths": {"meta": "~/runplz-runs/20261218-run-1/out/.runplz"},
            }
        )
    )


def test_detached_gcp_status_reports_deleted_vm_cleanly(tmp_path, capsys):
    _write_detached_gcp_manifest(tmp_path)
    fake_desc = mock.Mock(
        returncode=1,
        stdout="",
        stderr="ERROR: The resource 'runplz-box-1' was not found",
    )
    with mock.patch.object(gcp.subprocess, "run", return_value=fake_desc):
        rc = runs.status(outputs_dir=tmp_path, host_override=None, run_id_override=None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "runplz-box-1 (DELETED)" in out
    assert "backend: gcp" in out


def test_detached_gcp_status_delegates_to_ssh_when_vm_running_and_handles_errors(tmp_path, capsys):
    with pytest.raises(RuntimeError, match="No run manifest"):
        gcp.status(tmp_path)

    _write_detached_gcp_manifest(tmp_path)
    running = mock.Mock(returncode=0, stdout=json.dumps({"status": "RUNNING"}), stderr="")
    with (
        mock.patch.object(gcp.subprocess, "run", return_value=running),
        mock.patch.object(runs, "status", return_value=0) as ssh_status,
    ):
        rc = gcp.status(tmp_path)
    assert rc == 0
    ssh_status.assert_called_once()
    assert "runplz-box-1 (RUNNING" in capsys.readouterr().out

    # Malformed or generic error describe output falls back cleanly to UNKNOWN.
    for bad in (
        mock.Mock(returncode=1, stdout="", stderr="transient error"),
        mock.Mock(returncode=0, stdout="not-json", stderr=""),
        mock.Mock(returncode=0, stdout="{}", stderr=""),
    ):
        with mock.patch.object(gcp.subprocess, "run", return_value=bad):
            assert gcp.status(tmp_path) == 0
            assert "(UNKNOWN)" in capsys.readouterr().out


def test_detached_gcp_kill_handles_leave_stop_missing_meta_and_cli_error(tmp_path, capsys):
    # on_finish="leave" delegates to SSH process-tree kill instead of deleting the VM.
    _write_detached_gcp_manifest(tmp_path, on_finish="leave")
    with mock.patch.object(runs, "kill", return_value=0) as ssh_kill:
        assert gcp.kill(tmp_path) == 0
    ssh_kill.assert_called_once()

    # on_finish="stop" issues `gcloud compute instances stop`.
    _write_detached_gcp_manifest(tmp_path, on_finish="stop")
    with mock.patch.object(
        gcp.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")
    ) as run_mock:
        assert gcp.kill(tmp_path) == 0
    argv = run_mock.call_args.args[0]
    assert argv[:5] == ["gcloud", "compute", "instances", "stop", "runplz-box-1"]
    assert "--delete-disks=all" not in argv
    assert "stopped" in capsys.readouterr().out

    # Non-not-found gcloud error propagates exit code.
    with mock.patch.object(
        gcp.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="denied")
    ):
        assert gcp.kill(tmp_path) == 1
    assert "denied" in capsys.readouterr().err

    # Missing instance metadata fails cleanly with exit code 2.
    (tmp_path / ".runplz" / "run.json").write_text(
        json.dumps({"backend": "gcp", "detached": True, "gcp": {}})
    )
    assert gcp.kill(tmp_path) == 2


def test_dispatch_to_target_detach_native_and_container_mode(tmp_path):
    """Native and container-mode detach verify startup, skip wait, and embed post_exit_hook."""
    app, fn = _app(tmp_path, detach=True, use_docker=False)
    for mode in ("native", "container"):
        launched_cmds = []

        def fake_launch(*, wrapped_command, detach=False, **kw):
            launched_cmds.append((wrapped_command, detach))
            return None

        with (
            mock.patch.object(sc, "prepare_remote_run"),
            mock.patch.object(sc, "ensure_remote_rsync"),
            mock.patch.object(sc, "rsync_up"),
            mock.patch.object(sc, "check_preconditions"),
            mock.patch.object(sc, "remote_has_nvidia", return_value=False),
            mock.patch.object(sc, "ssh_exec"),
            mock.patch.object(sc, "launch_detached_and_wait", side_effect=fake_launch),
            mock.patch.object(sc, "rsync_down"),
        ):
            res = sc.dispatch_to_target(
                app=app,
                function=fn,
                args=[],
                kwargs={},
                target="alice@box-1",
                backend="gcp",
                outputs_dir=f"out-{mode}",
                mode=mode,
                detach=True,
                post_exit_hook="echo self-stop",
            )
        assert res.exit_code is None
        assert len(launched_cmds) == 1
        assert launched_cmds[0][1] is True
        assert "echo self-stop" in launched_cmds[0][0]


def test_launch_detached_and_wait_returns_none_early_when_detach_true():
    remote_run = sc.make_remote_run_context(backend="gcp", target="alice@box", function_name="t")
    startup = sc.DetachedRunStatus(
        started=True,
        process_state=sc.DetachedProcessState.RUNNING,
        pid="123",
    )
    with (
        mock.patch.object(sc, "ssh_exec"),
        mock.patch.object(sc, "wait_for_detached_start", return_value=startup),
        mock.patch.object(sc, "tail_and_wait_for_detached") as tail_mock,
    ):
        rc = sc.launch_detached_and_wait(
            target="alice@box",
            wrapped_command="echo hi",
            remote_run=remote_run,
            detach=True,
        )
    assert rc is None
    tail_mock.assert_not_called()


def test_detached_gcp_kill_deletes_instance_and_is_idempotent(tmp_path, capsys):
    _write_detached_gcp_manifest(tmp_path, on_finish="delete")
    with mock.patch.object(
        gcp.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")
    ) as run_mock:
        rc = runs.kill(outputs_dir=tmp_path, host_override=None, run_id_override=None)
    assert rc == 0
    argv = run_mock.call_args.args[0]
    assert argv[:5] == ["gcloud", "compute", "instances", "delete", "runplz-box-1"]
    assert "--delete-disks=all" in argv
    assert "deleted" in capsys.readouterr().out

    # Already-deleted instance still returns 0 (idempotent kill).
    with mock.patch.object(
        gcp.subprocess,
        "run",
        return_value=mock.Mock(returncode=1, stdout="", stderr="was not found"),
    ):
        rc2 = runs.kill(outputs_dir=tmp_path, host_override=None, run_id_override=None)
    assert rc2 == 0
    assert "already deleted" in capsys.readouterr().out


def test_app_bind_and_cli_accept_detach_for_gcp(tmp_path):
    app, fn = _app(tmp_path)
    app.bind("gcp", detach=True)
    assert app._is_detached_dispatch(app._backend_kwargs, fn) is True

    app2, fn2 = _app(tmp_path, detach=True)
    app2.bind("gcp")
    assert app2._is_detached_dispatch(app2._backend_kwargs, fn2) is True

    # CLI `--detach` parses and binds for `gcp`.
    script = tmp_path / "repo" / "cli_job.py"
    script.write_text(
        "from runplz import App, GcpConfig, Image\n"
        "app = App('c', gcp_config=GcpConfig(project='p', zone='us-east1-b', dry_run=True))\n"
        "@app.function(image=Image.from_registry('ubuntu:22.04'))\n"
        "def f():\n"
        "    pass\n"
    )
    with mock.patch.object(provisioning.subprocess, "run") as run_mock:
        cli.main(["gcp", "--detach", str(script)])
    run_mock.assert_not_called()
