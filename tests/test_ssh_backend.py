"""SSH backend coverage — SshConfig validation, ssh.run dispatch, and
the spec-mismatch probe.

Subprocess/ssh/rsync are mocked; we never touch a real remote.
"""

import shlex
import subprocess
import types
from dataclasses import replace
from unittest import mock

import pytest

from runplz import App, Image, SshConfig
from runplz.backends import ssh, ssh_common  # noqa: I001
from runplz.backends.ssh_common import SshOptions

# --- helpers -------------------------------------------------------------


def _app(tmp_path, cfg=None):
    app = App("demo", ssh_config=cfg or SshConfig(on_finish="leave"))
    app.repo_root = tmp_path
    return app


def _function(app, image, *, module_file=None, **extra):
    @app.function(image=image, **extra)
    def train():  # pragma: no cover
        return "ok"

    fn = app.functions["train"]
    if module_file is not None:
        fn.module_file = str(module_file)
    return fn


def _job_inside(tmp_path):
    j = tmp_path / "jobs"
    j.mkdir(parents=True, exist_ok=True)
    f = j / "job.py"
    f.write_text("# fake\n")
    return f


# --- SshConfig validation ------------------------------------------------


def test_ssh_config_defaults():
    cfg = SshConfig()
    assert cfg.user is None
    assert cfg.port is None
    assert cfg.use_docker is True
    assert cfg.on_finish == "leave"
    assert cfg.max_runtime_seconds is None


def test_ssh_config_rejects_invalid_port():
    with pytest.raises(ValueError, match="valid TCP port"):
        SshConfig(port=0)
    with pytest.raises(ValueError, match="valid TCP port"):
        SshConfig(port=70000)


def test_ssh_config_accepts_valid_ports():
    SshConfig(port=22)
    SshConfig(port=65535)


def test_ssh_config_rejects_empty_user():
    with pytest.raises(ValueError, match="non-empty"):
        SshConfig(user="   ")


def test_ssh_config_only_allows_on_finish_leave():
    # User owns the VM lifecycle; stop/delete semantics don't apply.
    with pytest.raises(ValueError, match="on_finish must be one of"):
        SshConfig(on_finish="stop")
    with pytest.raises(ValueError, match="on_finish must be one of"):
        SshConfig(on_finish="delete")


def test_ssh_config_rejects_non_positive_max_runtime_seconds():
    with pytest.raises(ValueError, match="positive int"):
        SshConfig(max_runtime_seconds=0)
    with pytest.raises(ValueError, match="positive int"):
        SshConfig(max_runtime_seconds=-1)


def test_ssh_config_default_ssh_ready_wait_is_30_minutes():
    assert SshConfig().ssh_ready_wait_seconds == 1800


def test_ssh_config_rejects_non_positive_ssh_ready_wait_seconds():
    with pytest.raises(ValueError, match="ssh_ready_wait_seconds must be a positive int"):
        SshConfig(ssh_ready_wait_seconds=0)


# --- target string construction -----------------------------------------


def test_build_ssh_target_bare_host():
    assert ssh._build_ssh_target("my-box", user=None, port=None) == ("my-box", None)


def test_build_ssh_target_user_from_config_wins():
    # Host has no user — user comes from cfg.
    assert ssh._build_ssh_target("my-box", user="alex", port=None) == ("alex@my-box", None)


def test_build_ssh_target_user_preserved_when_in_host():
    # Host carries a user; cfg.user=None → keep what the user gave us.
    assert ssh._build_ssh_target("root@my-box", user=None, port=None) == ("root@my-box", None)


def test_build_ssh_target_cfg_user_overrides_url_user():
    # Conflict: URL says root, cfg says alex. cfg wins — explicit over implicit.
    assert ssh._build_ssh_target("root@my-box", user="alex", port=None) == ("alex@my-box", None)


def test_build_ssh_target_config_port_threads_through():
    """3.7.1: SshConfig.port is actually wired into ssh/rsync now."""
    assert ssh._build_ssh_target("my-box", user=None, port=2222) == (
        "my-box",
        2222,
    )


def test_build_ssh_target_port_parsed_from_url():
    assert ssh._build_ssh_target("my-box:2222", user=None, port=None) == ("my-box", 2222)


def test_build_ssh_target_config_port_overrides_url_port():
    # Explicit SshConfig.port beats whatever the URL happened to inline.
    assert ssh._build_ssh_target("my-box:9999", user=None, port=2222) == (
        "my-box",
        2222,
    )


def test_build_ssh_target_non_numeric_colon_suffix_kept_as_host():
    # Not a port — ssh should see "hostname:alias" verbatim.
    assert ssh._build_ssh_target("my-box:alias", user=None, port=None) == (
        "my-box:alias",
        None,
    )


# --- port plumbing into ssh/rsync invocations (3.7.1) ----------------


def test_ssh_cmd_opts_includes_dash_p_when_port_set():
    from runplz.backends import ssh_common

    opts = ssh_common.ssh_cmd_opts(ssh_opts=SshOptions(port=2222))
    assert opts[-2:] == ["-p", "2222"]
    # Base opts are preserved.
    assert "ControlMaster=no" in opts


def test_ssh_cmd_opts_omits_dash_p_when_port_none():
    from runplz.backends import ssh_common

    assert "-p" not in ssh_common.ssh_cmd_opts(ssh_opts=None)


def test_rsync_ssh_transport_includes_port():
    from runplz.backends import ssh_common

    transport = ssh_common.rsync_ssh_transport(ssh_opts=SshOptions(port=2222))
    # -e string must survive shell parsing as ["ssh", ..., "-p", "2222"].
    import shlex as _shlex

    parts = _shlex.split(transport)
    assert parts[0] == "ssh"
    assert "-p" in parts
    assert "2222" in parts


def test_rsync_up_threads_port_into_transport(tmp_path):
    from runplz.backends import ssh_common

    recorded = {}
    with mock.patch("runplz.backends.ssh_common.run_local", lambda c: recorded.setdefault("c", c)):
        ssh_common.rsync_up(tmp_path, "my-box", ssh_opts=SshOptions(port=2222))

    cmd = recorded["c"]
    assert cmd[:2] == ["rsync", "-az"]
    # rsync -e "ssh -p 2222 ..." must appear.
    e_idx = cmd.index("-e")
    assert "ssh" in cmd[e_idx + 1]
    assert "-p" in cmd[e_idx + 1]
    assert "2222" in cmd[e_idx + 1]


def test_rsync_up_omits_transport_flag_when_no_port(tmp_path):
    from runplz.backends import ssh_common

    recorded = {}
    with mock.patch("runplz.backends.ssh_common.run_local", lambda c: recorded.setdefault("c", c)):
        ssh_common.rsync_up(tmp_path, "my-box", ssh_opts=None)

    # Without a port we don't set -e — rsync uses the system's default ssh.
    assert "-e" not in recorded["c"]


def test_ssh_helper_threads_port(tmp_path):
    from runplz.backends import ssh_common

    recorded = {}
    with mock.patch("runplz.backends.ssh_common.run_local", lambda c: recorded.setdefault("c", c)):
        ssh_common.ssh_exec("my-box", "echo hi", ssh_opts=SshOptions(port=2222))

    cmd = recorded["c"]
    assert cmd[0] == "ssh"
    assert "-p" in cmd
    assert "2222" in cmd
    # target and the bash -lc payload are still present.
    assert "my-box" in cmd
    assert any(arg.startswith("bash -lc ") for arg in cmd)


def test_ssh_run_end_to_end_passes_port_through_to_helpers(tmp_path):
    """When a port is set on SshConfig, every downstream helper call must
    receive it."""
    cfg = SshConfig(port=2222, use_docker=True)
    app = _app(tmp_path, cfg)
    fn = _function(
        app,
        Image.from_registry("ubuntu:22.04"),
        module_file=_job_inside(tmp_path),
    )

    seen_ports = {"reachable": None, "rsync_up": None, "build": None, "stream": None}

    def _port_of(ssh_opts):
        return ssh_opts.port if ssh_opts is not None else None

    def fake_wait(target, *, ssh_opts=None, **kw):
        seen_ports["reachable"] = _port_of(ssh_opts)

    def fake_rsync_up(repo, target, *, remote_run=None, ssh_opts=None, **_):
        seen_ports["rsync_up"] = _port_of(ssh_opts)

    def fake_build(target, image, *, remote_run=None, ssh_opts=None):
        seen_ports["build"] = _port_of(ssh_opts)

    def fake_stream(target, container_name, *, ssh_opts=None, **kw):
        seen_ports["stream"] = _port_of(ssh_opts)
        return 0

    with (
        mock.patch.multiple(
            "runplz.backends.ssh",
            wait_until_ssh_reachable=fake_wait,
            _warn_on_spec_mismatch=mock.DEFAULT,
        ),
        mock.patch.multiple(
            "runplz.backends.ssh_common",
            prepare_remote_run=mock.DEFAULT,
            ensure_remote_rsync=mock.DEFAULT,
            rsync_up=fake_rsync_up,
            ensure_docker=mock.DEFAULT,
            remote_has_nvidia=mock.Mock(return_value=False),
            build_image=fake_build,
            run_container_detached=mock.DEFAULT,
            stream_and_wait=fake_stream,
            ssh_capture=mock.DEFAULT,
            rsync_down=mock.DEFAULT,
            fetch_failure_tail=mock.DEFAULT,
        ),
    ):
        ssh.run(app, fn, [], {}, host="gpu.example.com")

    assert all(v == 2222 for v in seen_ports.values()), seen_ports


def test_ssh_run_translates_signals_without_taking_ownership_of_the_host(tmp_path):
    app = _app(tmp_path)
    fn = _function(app, Image.from_registry("ubuntu:22.04"))
    cleanup = mock.MagicMock()

    with (
        mock.patch.object(ssh, "wait_until_ssh_reachable"),
        mock.patch.object(ssh, "_warn_on_spec_mismatch"),
        mock.patch.object(ssh, "dispatch_to_target") as dispatch,
        mock.patch.object(
            ssh, "orchestrator_signal_cleanup", return_value=cleanup
        ) as signal_cleanup,
    ):
        ssh.run(app, fn, [], {}, host="gpu.example.com")

    signal_cleanup.assert_called_once_with("gpu.example.com")
    cleanup.__enter__.assert_called_once_with()
    cleanup.__exit__.assert_called_once()
    dispatch.assert_called_once()


def test_ssh_signal_during_repo_inspection_cancels_before_remote_launch(tmp_path):
    app = _app(tmp_path)
    fn = _function(
        app,
        Image.from_registry("ubuntu:22.04"),
        module_file=_job_inside(tmp_path),
    )
    interruption = ssh_common.OrchestratorKilled("terminated", signal_name="SIGTERM")
    with (
        mock.patch.object(ssh, "wait_until_ssh_reachable"),
        mock.patch.object(ssh, "_warn_on_spec_mismatch"),
        mock.patch.object(ssh_common.subprocess, "run", side_effect=interruption),
        mock.patch.object(ssh_common, "prepare_remote_run") as prepare,
        mock.patch.object(ssh_common, "run_container_detached") as launch,
        pytest.raises(ssh_common.OrchestratorKilled) as raised,
    ):
        ssh.run(app, fn, [], {}, host="gpu.example.com")

    assert raised.value is interruption
    prepare.assert_not_called()
    launch.assert_not_called()


# --- App.bind wiring -----------------------------------------------------


def test_app_bind_ssh_requires_host(tmp_path):
    app = _app(tmp_path)
    _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))
    with pytest.raises(ValueError, match="needs a host"):
        app.bind("ssh")


def test_app_bind_ssh_rejects_instance_kwarg(tmp_path):
    app = _app(tmp_path)
    _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))
    with pytest.raises(ValueError, match="instance="):
        app.bind("ssh", host="foo", instance="bar")


def test_app_bind_ssh_rejects_host_on_non_ssh(tmp_path):
    app = _app(tmp_path)
    _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))
    with pytest.raises(ValueError, match="host="):
        app.bind("local", host="foo")


def test_app_bind_ssh_threads_host_into_backend_kwargs(tmp_path):
    app = _app(tmp_path)
    _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))
    app.bind("ssh", host="gpu.example.com")
    assert app._backend == "ssh"
    assert app._backend_kwargs["host"] == "gpu.example.com"


# --- spec-mismatch probe -------------------------------------------------


def _probe_output(nproc=None, mem_kb=None, gpus=None):
    """Build a fake ssh_capture return mimicking the real probe payload."""
    lines = ["---NPROC---"]
    if nproc is not None:
        lines.append(str(nproc))
    lines.append("---MEMINFO---")
    if mem_kb is not None:
        lines.append(f"MemTotal:       {mem_kb} kB")
    lines.append("---NVIDIA---")
    for name, mib in gpus or []:
        lines.append(f"{name}, {mib} MiB")
    lines.append("---END---")
    return "\n".join(lines)


def _fn(min_cpu=None, min_memory=None, gpu=None, min_gpu_memory=None, min_gpus=1):
    return types.SimpleNamespace(
        min_cpu=min_cpu,
        min_memory=min_memory,
        gpu=gpu,
        min_gpu_memory=min_gpu_memory,
        min_gpus=min_gpus,
    )


def test_spec_probe_warns_on_low_cpu(capsys):
    probe = _probe_output(nproc=2, mem_kb=64 * 1024 * 1024, gpus=[])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(min_cpu=8))
    out = capsys.readouterr().out
    assert "spec-mismatch warning" in out
    assert "min_cpu=8" in out
    assert "2 vCPUs" in out


def test_spec_probe_warns_on_low_memory(capsys):
    probe = _probe_output(nproc=16, mem_kb=8 * 1024 * 1024, gpus=[])  # 8GB
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(min_memory=32))
    out = capsys.readouterr().out
    assert "min_memory=32" in out
    assert "8.0 GB" in out


def test_spec_probe_warns_when_function_wants_gpu_but_none_found(capsys):
    probe = _probe_output(nproc=16, mem_kb=64 * 1024 * 1024, gpus=[])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(gpu="A100"))
    out = capsys.readouterr().out
    assert "A100" in out
    assert "no GPUs" in out


def test_spec_probe_warns_on_wrong_gpu_model(capsys):
    probe = _probe_output(nproc=16, mem_kb=64 * 1024 * 1024, gpus=[("Tesla T4", 16384)])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(gpu="A100"))
    out = capsys.readouterr().out
    assert "A100" in out
    assert "Tesla T4" in out


def test_spec_probe_warns_on_insufficient_vram(capsys):
    # Remote has a T4 (16GB); function wants 40GB of VRAM.
    probe = _probe_output(nproc=16, mem_kb=64 * 1024 * 1024, gpus=[("Tesla T4", 16384)])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(gpu="T4", min_gpu_memory=40))
    out = capsys.readouterr().out
    assert "min_gpu_memory=40" in out
    assert "16.0 GB" in out


def test_spec_probe_warns_when_min_gpus_exceeds_available(capsys):
    """min_gpus=4 on a box with 1 GPU → warn."""
    probe = _probe_output(nproc=16, mem_kb=128 * 1024 * 1024, gpus=[("NVIDIA A100 80GB", 81920)])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch("box", _fn(gpu="A100", min_gpus=4))
    out = capsys.readouterr().out
    assert "min_gpus=4" in out
    assert "1 GPU" in out


def test_spec_probe_silent_when_everything_matches(capsys):
    probe = _probe_output(nproc=16, mem_kb=128 * 1024 * 1024, gpus=[("NVIDIA A100 80GB", 81920)])
    with mock.patch("runplz.backends.ssh.ssh_capture", return_value=probe):
        ssh._warn_on_spec_mismatch(
            "box", _fn(min_cpu=8, min_memory=64, gpu="A100", min_gpu_memory=40)
        )
    assert "spec-mismatch" not in capsys.readouterr().out


def test_spec_probe_never_raises_on_ssh_failure(capsys):
    def boom(*a, **kw):
        raise RuntimeError("ssh went away")

    with mock.patch("runplz.backends.ssh.ssh_capture", boom):
        ssh._warn_on_spec_mismatch("box", _fn(min_cpu=8))
    out = capsys.readouterr().out
    # Helper prints a soft warning and moves on — no exception escapes.
    assert "could not probe remote specs" in out


# --- ssh.run dispatch end-to-end -----------------------------------------


def test_detached_registry_job_can_find_its_staged_script(tmp_path):
    """Use the actual remote shell to expand $HOME and split Docker's arguments."""
    image = Image.from_registry("python:3.12-slim").pip_install("runplz")
    fn = _function(_app(tmp_path), image, module_file=_job_inside(tmp_path))
    run = replace(
        ssh_common.make_remote_run_context(backend="gcp", target="vm", function_name=fn.name),
        detached=True,
    )
    home = tmp_path / "remote home"
    repo = home / run.repo_rel
    job = _job_inside(repo)
    (home / run.run_root_rel / "image.id").write_text("sha256:" + "a" * 64)
    with mock.patch.object(ssh_common, "launch_detached_and_wait") as launch:
        ssh_common.run_container_detached(
            target="vm",
            container_name="runplz-test",
            function=fn,
            rel_script="jobs/job.py",
            args=[],
            kwargs={},
            gpu_flag="",
            remote_run=run,
            bind_mounts=("/mnt/cache:/workspace/cache:ro",),
        )
    # Stop at docker run, before the detached monitor starts.
    shell = r"""
sudo() {
    if [[ $1 == cat ]]; then cat "$2"; return; fi
    printf '%s\0' "$@" > "$HOME/args"
    exit 0
}
"""
    subprocess.run(
        ["bash", "-s"],
        input=shell + launch.call_args.kwargs["wrapped_command"],
        text=True,
        env={"HOME": str(home), "PATH": "/bin:/usr/bin"},
        check=True,
        timeout=5,
    )
    argv = (home / "args").read_text().split("\0")
    assert argv[:2] == ["docker", "run"]
    assert argv[argv.index("-w") + 1] == "/workspace"
    mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]
    assert mounts == [
        f"{home / run.out_rel}:/out",
        f"{repo}:/workspace",
        "/mnt/cache:/workspace/cache:ro",
    ]
    assert f"RUNPLZ_SCRIPT=/workspace/{job.relative_to(repo)}" in argv


@pytest.mark.parametrize(
    ("image", "binds"),
    [
        (Image.from_registry("python:3.12").pip_install_local_dir(), ()),
        (Image.from_registry("python:3.12").pip_install_local_dir(editable=False), ()),
        (Image.from_registry("python:3.12"), ("/my repo:/workspace:ro",)),
        (Image.from_registry("python:3.12"), ("/other:/workspace",)),
        (Image.from_dockerfile("Dockerfile"), ()),
    ],
)
def test_ssh_docker_preserves_existing_workspace(tmp_path, image, binds):
    fn = _function(_app(tmp_path), image, module_file=_job_inside(tmp_path))
    with mock.patch.object(ssh_common, "ssh_exec") as execute:
        ssh_common.run_container_detached(
            target="vm",
            container_name="runplz-test",
            function=fn,
            rel_script="jobs/job.py",
            args=[],
            kwargs={},
            gpu_flag="",
            bind_mounts=binds,
        )
    argv = shlex.split(execute.call_args.args[1])
    mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]
    assert mounts == [f"$HOME/{ssh_common.REMOTE_OUT_DIR}:/out", *binds]
    if image.dockerfile is None:
        assert argv[argv.index("-w") + 1] == "/workspace"
    else:
        assert "-w" not in argv


def test_interleaved_ssh_builds_and_fanout_launch_their_own_image(tmp_path, monkeypatch):
    """Run the generated shell with a local Docker double. Delay every launch
    until the next build has overwritten the shared tag.
    """
    app = _app(tmp_path)
    job = _job_inside(tmp_path)
    first = _function(app, Image.from_registry("python:3.11"), module_file=job)
    second = first.with_options(image=Image.from_dockerfile("Dockerfile"))
    launches = []
    builds = []

    def shell(command, image_id=""):
        script = """
sudo() {
    if [[ $1 == cat ]]; then cat "$2"; return; fi
    case "$2" in
        build)
            if [[ $4 == - ]]; then cat >/dev/null; fi
            while (( $# )); do
                if [[ $1 == --iidfile ]]; then echo "$IMAGE" > "$2"; fi
                shift
            done
            echo "$IMAGE" > "$HOME/tag"
            ;;
        run) echo "${@: -4:1}" >> "$HOME/launched" ;;
        wait) echo 0 ;;
    esac
}
"""
        subprocess.run(
            ["bash", "-s"],
            input=script + command + "\nwait\n",
            text=True,
            capture_output=True,
            env={"HOME": str(tmp_path), "PATH": "/bin:/usr/bin", "IMAGE": image_id},
            check=True,
            timeout=5,
        )

    def execute(target, command, **kwargs):
        if "docker run -d" in command:
            launches.append(command)
        elif "docker build" in command:
            builds.append(f"sha256:{len(builds) + 1:064x}")
            shell(command, builds[-1])
        else:
            shell(command)

    for module in (ssh, ssh_common):
        for name in (
            "wait_until_ssh_reachable",
            "ensure_remote_rsync",
            "rsync_up",
            "ensure_docker",
        ):
            monkeypatch.setattr(module, name, mock.Mock())
    monkeypatch.setattr(ssh, "_warn_on_spec_mismatch", mock.Mock())
    monkeypatch.setattr(ssh_common, "ssh_exec", execute)
    monkeypatch.setattr(ssh_common, "ssh_capture", mock.Mock())
    monkeypatch.setattr(ssh_common, "remote_has_nvidia", lambda *a, **kw: False)
    monkeypatch.setattr(ssh_common, "stream_and_wait", lambda *a, **kw: 0)
    monkeypatch.setattr(ssh_common, "rsync_down", mock.Mock())

    ssh.run(app, first, [], {}, host="vm")
    prepared = ssh.prepare_fanout(app, second, host="vm")
    ssh.run(app, first, [], {}, host="vm")
    for _ in range(2):
        ssh.run(app, second, [], {}, host="vm", **prepared)
    assert len(builds) == 3
    assert (tmp_path / "tag").read_text().strip() == builds[-1]
    for launch in launches:
        shell(launch)
    expected = [builds[0], builds[2], builds[1], builds[1]]
    assert (tmp_path / "launched").read_text().splitlines() == expected

    # Reject corrupt or missing build results even when the shared tag exists.
    iid = tmp_path / ssh_common.REMOTE_RUNS_DIR / prepared["image_build_run_id"] / "image.id"
    iid.write_text(ssh_common.REMOTE_IMAGE_TAG)
    with pytest.raises(subprocess.CalledProcessError):
        shell(launches[-1])
    iid.unlink()
    with pytest.raises(subprocess.CalledProcessError):
        shell(launches[-1])
    assert (tmp_path / "launched").read_text().splitlines() == expected


def test_skip_image_build_requires_a_prepared_run(tmp_path):
    app = _app(tmp_path)
    fn = _function(app, Image.from_registry("python:3.11"), module_file=_job_inside(tmp_path))
    with pytest.raises(ValueError, match="image_build_run_id"):
        ssh_common.dispatch_to_target(
            app=app,
            function=fn,
            args=[],
            kwargs={},
            target="vm",
            backend="ssh",
            skip_image_build=True,
        )


def test_ssh_run_vm_docker_happy_path(tmp_path):
    cfg = SshConfig()  # defaults: use_docker=True, on_finish="leave"
    app = _app(tmp_path, cfg)
    fn = _function(
        app,
        Image.from_registry("ubuntu:22.04"),
        module_file=_job_inside(tmp_path),
    )

    with (
        mock.patch.multiple(
            "runplz.backends.ssh",
            wait_until_ssh_reachable=mock.DEFAULT,
            _warn_on_spec_mismatch=mock.DEFAULT,
        ),
        mock.patch.multiple(
            "runplz.backends.ssh_common",
            prepare_remote_run=mock.DEFAULT,
            ensure_remote_rsync=mock.DEFAULT,
            rsync_up=mock.DEFAULT,
            ensure_docker=mock.DEFAULT,
            remote_has_nvidia=mock.Mock(return_value=True),
            build_image=mock.DEFAULT,
            run_container_detached=mock.DEFAULT,
            stream_and_wait=mock.Mock(return_value=0),
            ssh_capture=mock.DEFAULT,
            rsync_down=mock.DEFAULT,
        ),
    ):
        ssh.run(app, fn, [], {}, host="gpu.example.com")


def test_ssh_run_native_happy_path(tmp_path):
    cfg = SshConfig(use_docker=False)
    app = _app(tmp_path, cfg)
    fn = _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))

    with (
        mock.patch.multiple(
            "runplz.backends.ssh",
            wait_until_ssh_reachable=mock.DEFAULT,
            _warn_on_spec_mismatch=mock.DEFAULT,
        ),
        mock.patch.multiple(
            "runplz.backends.ssh_common",
            prepare_remote_run=mock.DEFAULT,
            ensure_remote_rsync=mock.DEFAULT,
            rsync_up=mock.DEFAULT,
            remote_has_nvidia=mock.Mock(return_value=False),
            run_native=mock.Mock(return_value=0),
            rsync_down=mock.DEFAULT,
        ),
    ):
        ssh.run(app, fn, [], {}, host="user@gpu.example.com")


def test_ssh_run_nonzero_exit_raises_with_tail(tmp_path):
    """When the remote run fails, the RuntimeError must include the log
    tail just like the Brev backend."""
    cfg = SshConfig()
    app = _app(tmp_path, cfg)
    fn = _function(app, Image.from_registry("ubuntu:22.04"), module_file=_job_inside(tmp_path))

    with (
        mock.patch.multiple(
            "runplz.backends.ssh",
            wait_until_ssh_reachable=mock.DEFAULT,
            _warn_on_spec_mismatch=mock.DEFAULT,
        ),
        mock.patch.multiple(
            "runplz.backends.ssh_common",
            prepare_remote_run=mock.DEFAULT,
            ensure_remote_rsync=mock.DEFAULT,
            rsync_up=mock.DEFAULT,
            ensure_docker=mock.DEFAULT,
            remote_has_nvidia=mock.Mock(return_value=False),
            build_image=mock.DEFAULT,
            run_container_detached=mock.DEFAULT,
            stream_and_wait=mock.Mock(return_value=42),
            ssh_capture=mock.DEFAULT,
            rsync_down=mock.DEFAULT,
            fetch_failure_tail=mock.Mock(return_value="KeyError: missing-key"),
        ),
    ):
        with pytest.raises(RuntimeError) as ei:
            ssh.run(app, fn, [], {}, host="gpu.example.com")

    msg = str(ei.value)
    assert "exited with status 42" in msg
    assert "KeyError: missing-key" in msg
