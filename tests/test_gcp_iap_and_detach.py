"""Tests for GCP private-subnet IAP SSH tunneling and detached VM self-teardown (#279)."""

import dataclasses
import json
import subprocess
import time
from pathlib import Path
from unittest import mock

import fake_cloud
import pytest

from runplz import App, GcpConfig, Image, cli, runs
from runplz.backends import gcp, provisioning
from runplz.backends import ssh_common as sc


@pytest.fixture(autouse=True)
def isolate_launch_state(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))


def _app(tmp_path: Path, **cfg_kwargs) -> tuple[App, object]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    job = repo / "job.py"
    if not job.exists():
        job.write_text("# job\n")
    cfg_kwargs.setdefault("discard_outputs", True)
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
        ({"discard_outputs": "yes"}, "discard_outputs"),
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
    assert "--instance-termination-action=STOP" in cmd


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
        if "create" in cmd:
            captured["launch_id"] = next(c for c in cmd if c.startswith("--labels")).split("=")[-1]
        if "describe" in cmd:
            return {
                "id": "42",
                "labels": {"runplz-launch": captured["launch_id"], "runplz": "1"},
                "name": cmd[4],
            }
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
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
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
    assert seen["synced_meta_only"] is None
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
    assert "trap '' HUP" in cmd
    assert "sudo docker rm runplz-c1" in cmd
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
                    "launch_id": "unique",
                    "instance_id": "12345",
                    "project": "my-proj",
                    "zone": "us-east1-b",
                    "on_finish": on_finish,
                    "iap_tunnel": True,
                },
                "remote_paths": {"meta": "~/runplz-runs/20261218-run-1/out/.runplz"},
            }
        )
    )

    gcp._save_launch(out_dir, json.loads((meta / "run.json").read_text()), None, ())


def _vm(status="RUNNING"):
    return mock.Mock(
        returncode=0,
        stdout=json.dumps(
            {
                "name": "runplz-box-1",
                "id": "12345",
                "labels": {"runplz": "1", "runplz-launch": "unique"},
                "status": status,
            }
        ),
        stderr="",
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
    running = _vm()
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
    with (
        mock.patch.object(gcp.subprocess, "run", return_value=_vm()),
        mock.patch.object(runs, "kill", return_value=0) as ssh_kill,
    ):
        assert gcp.kill(tmp_path) == 0
    ssh_kill.assert_called_once()

    # on_finish="stop" issues `gcloud compute instances stop`.
    _write_detached_gcp_manifest(tmp_path, on_finish="stop")
    with mock.patch.object(
        gcp.subprocess, "run", side_effect=[_vm(), mock.Mock(returncode=0, stdout="", stderr="")]
    ) as run_mock:
        assert gcp.kill(tmp_path) == 0
    argv = run_mock.call_args.args[0]
    assert argv[:5] == ["gcloud", "compute", "instances", "stop", "runplz-box-1"]
    assert "--delete-disks=all" not in argv
    assert "stopped" in capsys.readouterr().out

    # Non-not-found gcloud error propagates exit code.
    with mock.patch.object(
        gcp.subprocess,
        "run",
        side_effect=[_vm(), mock.Mock(returncode=1, stdout="", stderr="denied")],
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
        gcp.subprocess, "run", side_effect=[_vm(), mock.Mock(returncode=0, stdout="", stderr="")]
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
        return_value=mock.Mock(returncode=1, stdout="", stderr="runplz-box-1 was not found"),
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
        "app = App('c', gcp_config=GcpConfig(project='p', zone='us-east1-b', "
        "discard_outputs=True, dry_run=True))\n"
        "@app.function(image=Image.from_registry('ubuntu:22.04'))\n"
        "def f():\n"
        "    pass\n"
    )
    with mock.patch.object(provisioning.subprocess, "run") as run_mock:
        cli.main(["gcp", "--detach", str(script)])
    run_mock.assert_not_called()


@pytest.mark.parametrize("iap", [True, False])
def test_private_first_connection_uses_selected_key_and_route(tmp_path, iap):
    key = tmp_path / "identity"
    key.touch()
    cfg = GcpConfig(
        project="proj",
        zone="z",
        no_address=True,
        iap_tunnel=iap,
        ssh_user="alice",
        ssh_key_path=str(key),
    )
    enrolled = set()

    def enroll(cmd, **kwargs):
        assert "alice@box" in cmd and f"--ssh-key-file={key}" in cmd
        assert ("--tunnel-through-iap" if iap else "--internal-ip") in cmd
        if "--command=true" in cmd:
            enrolled.add(key)
            return
        assert "--dry-run" in cmd and enrolled == {key}
        return mock.Mock(stdout=f"ssh -i {key} alice@10.2.3.4\n")

    with mock.patch.object(gcp, "run_cli", side_effect=enroll):
        target, opts = gcp.resolve_private_ssh(cfg, "box")
    assert target == ("alice@box" if iap else "alice@10.2.3.4")
    assert opts.identity_file == str(key)
    assert bool(opts.proxy_command) == iap


def test_private_resolution_fails_closed(tmp_path):
    cfg = GcpConfig(project="proj", zone="z", no_address=True)
    with mock.patch.object(gcp, "run_cli", side_effect=provisioning.CloudCliError("denied")):
        with pytest.raises(provisioning.CloudCliError, match="denied"):
            gcp.resolve_private_ssh(cfg, "box")
    with mock.patch.object(gcp, "run_cli", return_value=mock.Mock(stdout="bad")):
        with pytest.raises(provisioning.CloudCliError, match="resolve SSH"):
            gcp.resolve_private_ssh(cfg, "box")
    for bad in (dict(project="!"), dict(ssh_user="-o")):
        with pytest.raises(ValueError, match="Invalid"):
            gcp.validate_ssh_fields(GcpConfig(**{"zone": "z", "project": "p", **bad}))
    with pytest.raises(ValueError, match="instance name"):
        gcp.iap_proxy_command(cfg, "bad name")


@pytest.mark.parametrize(
    "policy",
    [
        {"max_inactivity_seconds": 30},
        {"max_runtime_seconds": 100, "on_finish": "leave"},
        {"max_runtime_seconds": 12},
        {"max_runtime_seconds": 121 * 86400},
    ],
)
def test_unsupported_limits_fail_before_provision(tmp_path, policy):
    app, fn = _app(tmp_path, detach=True, **policy)
    with mock.patch.object(gcp, "run_cli") as cmd, pytest.raises(ValueError, match="seconds"):
        gcp.run(app, fn, [], {})
    cmd.assert_not_called()


def test_detached_ownership_required_before_dispatch(tmp_path):
    app, fn = _app(tmp_path, detach=True)
    with mock.patch.object(gcp, "run_cli", side_effect=[None, {"id": 1}, {"id": 1}]) as cmd:
        with pytest.raises(provisioning.CloudCliError, match="ownership"):
            gcp.run(app, fn, [], {})
    assert [c.args[0][3] for c in cmd.call_args_list] == ["create", "describe", "describe"]
    assert "--max-run-duration=604800s" in cmd.call_args_list[0].args[0]


@pytest.mark.parametrize("metadata_only", [True, False])
@pytest.mark.live_ssh
def test_local_settings_survive_real_local_rsync(tmp_path, metadata_only):
    local, remote = tmp_path / "local", tmp_path / "remote"
    sc.write_local_ssh_options(local, sc.SshOptions(port=1111))
    sc.write_local_ssh_options(remote, sc.SshOptions(port=22222))
    (remote / ".runplz/test.json").write_text("metadata")
    with mock.patch.object(sc, "_remote_out_rsync", return_value=str(remote) + "/"):
        sc.rsync_down("unused", local, metadata_only=metadata_only)
    assert sc.read_local_ssh_options(local).port == 1111
    assert (local / ".runplz/test.json").read_text() == "metadata"


def test_gcp_control_record_is_independent_of_downloads(tmp_path):
    _write_detached_gcp_manifest(tmp_path)
    (tmp_path / ".runplz/ssh.json").write_text(
        json.dumps({"proxy_command": "invalid", "identity_file": "/ignored"})
    )
    assert sc.read_local_ssh_options(tmp_path).proxy_command is None
    opts = runs._recorded_ssh_opts(tmp_path)
    assert opts.proxy_command.startswith("gcloud compute start-iap-tunnel runplz-box-1 ")
    assert opts.identity_file is None
    manifest = runs.read_manifest(tmp_path)
    manifest["gcp"]["instance"] = "changed"
    (tmp_path / ".runplz/run.json").write_text(json.dumps(manifest))
    with mock.patch.object(gcp.subprocess, "run") as cmd:
        assert gcp.kill(tmp_path) == 2
        gcp._state_path(tmp_path).unlink()
        assert gcp.kill(tmp_path) == 2
        cmd.assert_not_called()


@pytest.mark.parametrize("field", ["id", "name", "labels"])
def test_replaced_instance_refuses_destructive_calls(tmp_path, field):
    _write_detached_gcp_manifest(tmp_path)
    vm = _vm()
    vm.stdout = json.dumps({**json.loads(vm.stdout), field: None})
    with mock.patch.object(gcp.subprocess, "run", return_value=vm) as cmd:
        assert gcp.kill(tmp_path) == 2
        assert cmd.call_count == 1 and "describe" in cmd.call_args.args[0]


def test_kill_handles_missing_unreachable_and_already_stopped(tmp_path):
    _write_detached_gcp_manifest(tmp_path, on_finish="stop")
    for desc, rc in [
        (_vm("TERMINATED"), 0),
        (subprocess.TimeoutExpired("describe", 30), 2),
        (mock.Mock(returncode=1, stderr="permission denied"), 2),
    ]:
        with mock.patch.object(gcp.subprocess, "run", side_effect=[desc]) as cmd:
            assert gcp.kill(tmp_path) == rc
            assert cmd.call_count == 1
    with mock.patch.object(
        gcp.subprocess, "run", side_effect=[_vm(), mock.Mock(returncode=1, stderr="was not found")]
    ):
        assert gcp.kill(tmp_path) == 0


def test_launch_receipt_precedes_job_and_does_not_read_old_result(tmp_path, sandbox_bin):
    from runplz.storage.runtime import write_rpc_result

    app, fn = _app(tmp_path, detach=True, no_address=True)
    app.bind("gcp")
    out = app.repo_root / "out"
    write_rpc_result(out, "old")
    log = fake_cloud.install(sandbox_bin, name="gcloud")
    fake_cloud.install_unreachable_ssh(sandbox_bin)
    started = []

    def quick_job(**kw):
        launch = gcp.load_launch(out)
        started.append(launch["run_id"])
        assert kw["remote_run"].run_id == launch["run_id"]
        assert kw["remote_run"].detached
        assert gcp.launch_ssh_options(out) == kw["ssh_opts"]

    with (
        mock.patch.multiple(
            sc,
            **{
                name: mock.DEFAULT
                for name in (
                    "wait_until_ssh_reachable",
                    "prepare_remote_run",
                    "ensure_remote_rsync",
                    "rsync_up",
                    "check_preconditions",
                    "ensure_docker",
                    "remote_has_nvidia",
                    "build_image",
                    "rsync_down",
                )
            },
        ) as fakes,
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(sc, "run_container_detached", side_effect=quick_job),
    ):
        receipt = fn.remote()
    assert started == [receipt["run_id"]]
    assert receipt["launch_state"] == "submitted"
    fakes["rsync_down"].assert_not_called()
    assert not fake_cloud.calls_matching(log, "delete")
    assert fake_cloud.calls_matching(log, "--command=true")
    with mock.patch.object(gcp, "run", return_value=None):
        assert fn.remote() is None


@pytest.mark.parametrize("started", [True, False])
@pytest.mark.parametrize("code", [1, 75, 255])
def test_transport_failure_requires_confirmed_monitor(started, code):
    rr = sc.make_remote_run_context(backend="gcp", target="box", function_name="f")
    result = sc.DetachedRunStatus(sc.DetachedProcessState.UNKNOWN, started)
    with (
        mock.patch.object(
            sc,
            "retry_on_transport_failure",
            side_effect=subprocess.CalledProcessError(code, ["ssh"]),
        ),
        mock.patch.object(sc, "wait_for_detached_start", return_value=result),
    ):

        def launch():
            return sc.launch_detached_and_wait(
                target="box", wrapped_command="true", remote_run=rr, detach=True
            )

        if started:
            assert launch() is None
        else:
            with pytest.raises(RuntimeError, match="unconfirmed"):
                launch()


def test_real_detached_monitor_retries_wait_before_teardown_and_mirrors_logs(tmp_path):
    app, fn = _app(tmp_path, detach=True)
    rr = sc.make_remote_run_context(backend="gcp", target="box", function_name="t")
    rr = dataclasses.replace(rr, detached=True)
    with mock.patch.object(sc, "ssh_exec") as ssh:
        sc.run_container_detached(
            target="box",
            container_name="test-box",
            function=fn,
            rel_script="job.py",
            args=[],
            kwargs={},
            gpu_flag="",
            app_name=app.name,
            remote_run=rr,
            post_exit_hook='echo finish >> "$HOME/actions"',
        )
    launcher = ssh.call_args.args[1]
    assert "RUNPLZ_DETACHED=1" in launcher
    # The child is a separate bash. Its only sudo is this fixture.
    tools = tmp_path / "bin"
    tools.mkdir()
    commands = {
        "sudo": """if [[ $1 == cat ]]; then exec cat "$2"; fi
case "$2" in
run) echo run >> "$HOME/actions";;
logs) echo from-docker;;
wait)
    if ! grep -q retry "$HOME/actions"; then
        echo retry >> "$HOME/actions"
        exit 1
    fi
    echo exited >> "$HOME/actions"
    echo 17;;
rm) echo rm >> "$HOME/actions";;
esac
""",
        "sleep": "exec /bin/sleep 0.05",
    }
    for name, body in commands.items():
        path = tools / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o700)
    (tmp_path / rr.run_root_rel).mkdir(parents=True, exist_ok=True)
    (tmp_path / rr.run_root_rel / "image.id").write_text("sha256:" + "a" * 64)
    env = {"HOME": str(tmp_path), "PATH": f"{tools}:/bin:/usr/bin"}
    subprocess.run(
        ["bash", "-s"], input=launcher + "wait\n", env=env, text=True, check=True, timeout=5
    )
    for _ in range(100):
        if "finish" in (tmp_path / "actions").read_text():
            break
        time.sleep(0.02)
    assert (tmp_path / "actions").read_text().splitlines() == [
        "run",
        "retry",
        "exited",
        "rm",
        "finish",
    ]
    assert (tmp_path / rr.last_log_rel).read_text().strip() == "from-docker"
    events = [json.loads(line) for line in (tmp_path / rr.events_rel).read_text().splitlines()]
    assert events[-1]["exit_code"] == 17
    assert [e["event"] for e in events].count("remote_command_exit") == 1


@pytest.mark.parametrize("action,rest", [("stop", True), ("delete", True), ("delete", False)])
def test_self_teardown_after_failed_installed_cli(tmp_path, action, rest):
    hook = gcp.build_vm_self_finish_hook(
        GcpConfig(project="p", zone="z", on_finish=action, discard_outputs=True), "box"
    )
    # All control-plane and power operations are shell functions.
    script = r"""
set -euo pipefail
gcloud() { echo cli; return 1; }
timeout() { shift; "$@"; }
sleep() { :; }
sudo() { echo "fallback $*"; }
runplz_event() { echo "$1"; }
curl() {
    if [[ "$*" == *metadata.google* ]]; then
        echo '{"access_token": "stub"}'
    else
        read -r header
        [[ "$header" == "Authorization: Bearer stub" ]] || exit 10
        echo rest
        [[ "$SUCCESS" == yes ]]
    fi
}
"""
    r = subprocess.run(
        ["bash", "-s"],
        input=script + hook,
        text=True,
        capture_output=True,
        env={"PATH": "/bin:/usr/bin", "SUCCESS": "yes" if rest else "no"},
        check=True,
        timeout=5,
    )
    if rest:
        assert r.stdout.splitlines() == ["cli", "rest"]
    else:
        assert r.stdout.count("cli") == 3 and r.stdout.count("rest") == 3
        assert "self_teardown_failed" in r.stdout and "shutdown -h now" in r.stdout


def test_detached_publish_and_collect_after_vm_deletion(tmp_path, monkeypatch, capsys):
    from runplz import _bootstrap, storage

    out = tmp_path / "out"
    remote = tmp_path / "vm"
    remote.mkdir()
    _write_detached_gcp_manifest(out)
    manifest = runs.read_manifest(out)
    dest = storage.output(tmp_path / "durable", name="archive")
    gcp._save_launch(out, manifest, None, [dest])
    script = tmp_path / "job.py"
    script.write_text(
        "import os\nfrom pathlib import Path\nfrom runplz import App, Image\n"
        "app=App('job')\n@app.function(image=Image.from_registry('ubuntu'))\n"
        "def work():\n    (Path(os.environ['RUNPLZ_OUT'])/'data.txt').write_text('current')\n"
    )
    for k, v in {
        "RUNPLZ_SCRIPT": str(script),
        "RUNPLZ_FUNCTION": "work",
        "RUNPLZ_OUT": str(remote),
        "RUNPLZ_RUN_ID": manifest["run_id"],
        "RUNPLZ_DETACHED": "1",
        "RUNPLZ_OUTPUTS": json.dumps([dest.to_dict()]),
    }.items():
        monkeypatch.setenv(k, v)
    _bootstrap.main()
    pub = out / ".runplz/publication.json"
    pub.write_text('{"run_id":"stale"}')
    with mock.patch.object(runs, "_collect_ssh", side_effect=AssertionError("VM is gone")):
        assert runs.collect(out, dry_run=True) == 0
        assert json.loads(pub.read_text())["run_id"] == "stale"
        with mock.patch.object(gcp, "instance_state", return_value="DELETED"):
            assert gcp.status(out) == 0
            assert "compute succeeded" in capsys.readouterr().out
        assert runs.collect(out) == 0
        assert (out / "data.txt").read_text() == "current"
        assert json.loads(pub.read_text())["run_id"] == manifest["run_id"]
        with pytest.raises(ValueError, match="destination"):
            runs.collect(out, destination="unknown")
    marker = next((tmp_path / "durable").rglob(".runplz-manifest.json"))
    data = json.loads(marker.read_text())
    marker.write_text(json.dumps({**data, "run_id": "stale"}))
    with mock.patch.object(gcp, "instance_state", return_value="DELETED"):
        assert gcp.status(out) == 0
        assert "unavailable" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="current GCP run"):
        runs.collect(out)
    data["files"][0]["uri"] = "file:///wrong"
    marker.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="destination"):
        runs.collect(out)


def test_gcp_no_publication_does_not_use_stale_receipt(tmp_path):
    _write_detached_gcp_manifest(tmp_path)
    (tmp_path / ".runplz/publication.json").write_text('{"run_id":"stale"}')
    with mock.patch.object(gcp, "instance_state", return_value="DELETED"):
        with pytest.raises(RuntimeError, match="DELETED"):
            runs.collect(tmp_path)
        with pytest.raises(ValueError, match="no declared"):
            runs.collect(tmp_path, destination="archive")
        with pytest.raises(RuntimeError, match="DELETED"):
            runs.tail(
                outputs_dir=tmp_path,
                host_override=None,
                run_id_override=None,
                lines=10,
                follow=False,
            )
    with (
        mock.patch.object(gcp, "instance_state", return_value="RUNNING"),
        mock.patch.object(runs, "_collect_ssh", return_value=0) as collect,
    ):
        assert runs.collect(tmp_path) == 0
        collect.assert_called_once()


@pytest.mark.parametrize("dry_run", [False, True])
def test_detached_delete_requires_durable_output_or_explicit_discard(tmp_path, dry_run):
    from runplz import storage

    app, fn = _app(tmp_path, detach=True, discard_outputs=False, dry_run=dry_run)
    bucket = "gs://my-bucket/results"
    with mock.patch.object(gcp, "run_cli") as cmd:
        for output in (
            None,
            tmp_path / "vm-local",
            storage.output(bucket, required=False),
            storage.output(bucket, retention="ephemeral"),
        ):
            with pytest.raises(ValueError, match="discard_outputs=True"):
                gcp.run(app, fn.with_options(outputs=output), [], {})
        cmd.assert_not_called()
    with (
        mock.patch.object(gcp, "run_on_provisioned_vm") as dispatch,
        mock.patch.object(gcp, "run_cli") as cmd,
    ):
        gcp.run(app, fn.with_options(outputs=bucket), [], {})
        if dry_run:
            assert cmd.called
            dispatch.assert_not_called()
        else:
            dispatch.assert_called_once()


def test_local_ssd_stop_at_runtime_limit_and_on_exit(tmp_path):
    app, fn = _app(tmp_path, detach=True, on_finish="stop")
    cfg = app.gcp_config
    cmd = gcp.build_create_command(
        cfg,
        fn.with_options(local_nvme_gb=375),
        name="box",
        machine_type="n2-standard-4",
        accelerator=None,
        detached=True,
    )
    assert "--discard-local-ssds-at-termination-timestamp=true" in cmd
    hook = gcp.build_vm_self_finish_hook(cfg, "box", local_ssd=True)
    assert "--discard-local-ssd=true" in hook and "/stop?discardLocalSsd=true" in hook
    with mock.patch.object(gcp, "run_cli") as call:
        gcp.apply_on_finish(cfg, "box", local_ssd=True)
    assert "--discard-local-ssd=true" in call.call_args.args[0]
    _write_detached_gcp_manifest(tmp_path, on_finish="stop")
    manifest = runs.read_manifest(tmp_path)
    manifest["gcp"]["local_ssd"] = True
    gcp._save_launch(tmp_path, manifest, None, [])
    with mock.patch.object(
        gcp.subprocess, "run", side_effect=[_vm(), mock.Mock(returncode=0)]
    ) as call:
        assert gcp.kill(tmp_path) == 0
    assert "--discard-local-ssd=true" in call.call_args.args[0]


@pytest.mark.parametrize("state", ["DELETED", "UNKNOWN", RuntimeError("replaced")])
def test_cleanup_does_not_target_an_unverified_vm(tmp_path, state):
    app, fn = _app(tmp_path, detach=True)

    def lifecycle(**kwargs):
        kwargs["provision"]()
        kwargs["teardown"]()

    def fake(cmd, **kw):
        if "describe" in cmd:
            return {
                "id": "123",
                "name": cmd[4],
                "labels": {"runplz": "1", "runplz-launch": "token"},
            }

    with (
        mock.patch.object(gcp.uuid, "uuid4", return_value=mock.Mock(hex="token")),
        mock.patch.object(gcp, "run_on_provisioned_vm", side_effect=lifecycle),
        mock.patch.object(gcp, "run_cli", side_effect=fake),
        mock.patch.object(gcp, "instance_state", side_effect=[state, state]),
        mock.patch.object(gcp, "apply_on_finish") as cleanup,
    ):
        gcp.run(app, fn, [], {})
        cleanup.assert_not_called()


def test_ambiguous_startup_does_not_destroy_live_container_or_vm(tmp_path):
    app, fn = _app(tmp_path, detach=True)
    with (
        mock.patch.multiple(
            sc,
            **{
                name: mock.DEFAULT
                for name in (
                    "wait_until_ssh_reachable",
                    "prepare_remote_run",
                    "ensure_remote_rsync",
                    "rsync_up",
                    "check_preconditions",
                    "ensure_docker",
                    "remote_has_nvidia",
                    "build_image",
                    "rsync_down",
                    "ssh_capture",
                )
            },
        ) as fakes,
        mock.patch.object(
            sc, "run_container_detached", side_effect=sc._UnconfirmedLaunch("ambiguous")
        ),
    ):
        teardown = mock.Mock()
        with pytest.raises(RuntimeError, match="ambiguous"):
            sc.run_on_provisioned_vm(
                app=app,
                function=fn,
                args=[],
                kwargs={},
                backend="gcp",
                label="box",
                provision=lambda: ("box", None),
                teardown=teardown,
                detach=True,
            )
        teardown.assert_not_called()
        fakes["ssh_capture"].assert_not_called()
        fakes["rsync_down"].assert_not_called()


def test_verified_vm_local_collection_when_delivery_fails(tmp_path, capsys):
    _write_detached_gcp_manifest(tmp_path)
    launch = gcp.load_launch(tmp_path)
    launch["gcp"].update(protected_outputs=True, worker_lifetime_seconds=300)
    launch["outputs"] = [{"name": "store"}]
    with (
        mock.patch.object(gcp, "load_launch", return_value=launch),
        mock.patch.object(gcp, "instance_state", return_value="RUNNING") as state,
        mock.patch.object(
            gcp, "recover_publication", side_effect=RuntimeError("unavailable")
        ) as recover,
        mock.patch.object(runs, "_collect_ssh", return_value=0) as collect,
        mock.patch.object(runs, "status", return_value=0),
    ):
        assert gcp.status(tmp_path) == 0
        assert "collect --vm-local" in capsys.readouterr().out
        assert cli.main(["collect", "--vm-local", "--outputs-dir", str(tmp_path)]) == 0
        collect.assert_called_once()
        recover.assert_not_called()
        with pytest.raises(ValueError, match="vm-local"):
            runs.collect(tmp_path, vm_local=True, host_override="other")
        state.return_value = "TERMINATED"
        assert gcp.status(tmp_path) == 0
        assert "Persistent disk retained" in capsys.readouterr().out
        with pytest.raises(RuntimeError, match="TERMINATED"):
            runs.collect(tmp_path, vm_local=True)
        collect.assert_called_once()
