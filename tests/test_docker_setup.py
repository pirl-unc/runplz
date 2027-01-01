"""Exercise the actual SSH installer in Bash with a private tool directory."""

import shlex
import shutil
import subprocess
from unittest.mock import patch

import pytest

from runplz import Image
from runplz.backends import ssh_common as ssh


def login_shell(home, script, **env):
    # Like Ubuntu's non-TTY clear_console, the final logout command fails.
    # Skip the machine's profiles while exercising Bash's actual logout hook.
    (home / ".bash_logout").write_text("true && false\n")
    return subprocess.run(
        ["/bin/bash", "--noprofile", "-lc", script],
        cwd=home,
        env={"HOME": str(home), "SHLVL": "0", "PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        timeout=10,
    )


def install(
    tmp_path, *, gpu=True, toolkit=False, failure="", mirror="", rsync=False, installed=False
):
    with (
        patch.object(ssh.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)),
        patch.object(ssh, "run_local") as remote,
    ):
        if rsync:
            ssh.ensure_remote_rsync("host")
        else:
            ssh.ensure_docker("host")
    cmd = shlex.split(remote.call_args.args[0][-1])
    assert cmd[:2] == ["bash", "-lc"]
    script = cmd[2].replace("/proc/driver/nvidia", "./driver").replace("/etc/apt/", "./apt/")
    if gpu:
        (tmp_path / "driver").mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    for exe in ("seq", "grep", "sed", "cat", "true"):
        (tools / exe).symlink_to(shutil.which(exe))
    if installed:
        (tools / "rsync").symlink_to(tools / "true")
    for exe in ["apt-get", *(["nvidia-ctk", "nvidia-container-runtime"] if toolkit else [])]:
        (tools / exe).symlink_to(tools / "true")
    if mirror:
        (tmp_path / "apt/sources.list.d").mkdir(parents=True)
        uri = "http://us-east1.gce.archive.ubuntu.com/ubuntu"
        (tmp_path / "apt/sources.list").write_text(f"deb {uri} jammy main\n")
        (tmp_path / "apt/sources.list.d/ubuntu.sources").write_text(
            f"URIs: {uri}\nSigned-By: /ubuntu.gpg\n"
        )
    stubs = r"""
curl() {
    echo "curl $*" >> calls
    case "$2" in
        *toolkit.list)
            echo 'deb https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /' ;;
        *gpgkey) echo key;;
        *docker.com) echo installer;;
        *) exit 1;;
    esac
}
sudo() {
    echo "$*" >> calls
    if [ -n "$failure" ] && [ "$*" = "$failure" ]; then return 1; fi
    case "$1 $2" in
        "docker info") test -f installed;;
        "sh ") grep -q installer && : >installed;;
        "gpg --batch") grep -q key;;
        "tee "*) cat >repo;;
        "systemctl restart")
            if [ "$3" = nvidia-cdi-refresh.service ]; then test "$failure" != legacy; fi;;
        "nvidia-ctk cdi")
            if [ "$3" = list ] && [ "$failure" != empty ]; then echo nvidia.com/gpu=all; fi;;
        "apt-get update")
            if [ -n "$mirror" ] && [ ! -e attempted ]; then
                : >attempted
                echo "E: Failed to fetch $mirror/dists/noble/InRelease  530  <none>" >&2
                return 100
            fi;;
        "sed -i") sed "$3" "$4" >changed && cat changed >"$4";;
    esac
}
"""
    # Only the shell builtins, the stubs and the utilities above are available.
    (tmp_path / "install.sh").write_text(stubs + script)
    return login_shell(tmp_path, ". ./install.sh", PATH=str(tools), failure=failure, mirror=mirror)


def test_preinstalled_rsync_skips_setup_even_with_failing_logout(tmp_path):
    result = install(tmp_path, gpu=False, rsync=True, installed=True)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("confirmed", [True, False])
def test_detached_confirmation_preserves_status_in_login_shell(tmp_path, confirmed):
    run = ssh.make_remote_run_context(backend="gcp", target="host", function_name="job")
    command = f'echo remote_command_start >> "{run.events_shell}"' if confirmed else "true"
    with (
        patch.object(ssh, "run_local") as remote,
        patch.object(ssh, "DETACHED_START_TIMEOUT_S", 5 if confirmed else 0),
    ):
        ssh.launch_detached_and_wait(
            target="host", remote_run=run, wrapped_command=command, detach=True
        )
    shell, flags, script = shlex.split(remote.call_args.args[0][-1])
    assert (shell, flags) == ("bash", "-lc")
    result = login_shell(tmp_path, script)
    assert result.returncode == (0 if confirmed else 75), result.stderr
    assert ("Detached startup unconfirmed" in result.stderr) == (not confirmed)


@pytest.mark.parametrize("toolkit", [True, False])
@pytest.mark.parametrize("failure", ["", "legacy"])
def test_docker_install_configures_gpu_before_launch(tmp_path, toolkit, failure):
    result = install(tmp_path, toolkit=toolkit, failure=failure)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    setup = calls.index("nvidia-ctk runtime configure --runtime=docker")
    restart = calls.index("systemctl restart docker")
    assert calls.index("sh") < setup < restart < calls.index("nvidia-ctk cdi list")
    assert calls[-1] == "docker info"
    generate = "nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
    assert (generate in calls) == (failure == "legacy")
    if toolkit:
        assert not any("apt-get" in c for c in calls)
    else:
        assert calls.index("apt-get install -y nvidia-container-toolkit") < setup
        assert "deb [signed-by=/usr/share/keyrings/" in (tmp_path / "repo").read_text()


def test_docker_install_cpu(tmp_path):
    result = install(tmp_path, gpu=False)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert "https://get.docker.com" in calls and "nvidia" not in calls


@pytest.mark.parametrize("failure", ["empty", "nvidia-ctk runtime configure --runtime=docker"])
def test_gpu_setup_failure_is_fatal(tmp_path, failure):
    result = install(tmp_path, failure=failure)
    assert result.returncode != 0
    if failure == "empty":
        assert "Check nvidia-smi" in result.stderr


@pytest.mark.parametrize("rsync", [False, True])
@pytest.mark.parametrize("regional", [False, True])
def test_only_failed_gce_mirrors_are_replaced(tmp_path, rsync, regional):
    region = "us-east1.gce.archive.ubuntu.com"
    mirror = region if regional else "other.example.com"
    result = install(tmp_path, gpu=False, mirror=f"http://{mirror}/ubuntu", rsync=rsync)
    assert result.returncode == (0 if regional else 100), result.stderr
    for path in ("apt/sources.list", "apt/sources.list.d/ubuntu.sources"):
        text = (tmp_path / path).read_text()
        assert (region in text) != regional
        assert ("http://archive.ubuntu.com/ubuntu" in text) == regional
    assert "Signed-By: /ubuntu.gpg" in text
    calls = (tmp_path / "calls").read_text()
    assert calls.count("apt-get update") == (2 if regional else 1)


def _run_persistenced_guard(
    tmp_path,
    *,
    socket_present=False,
    systemctl_creates_socket=False,
    binary_creates_socket=False,
    stale_cdi=False,
    refresh_cdi=True,
    systemctl_refresh_fails=False,
):
    import os
    import socket

    (tmp_path / "driver").mkdir(exist_ok=True)
    run_dir = tmp_path / "run_npd"
    run_dir.mkdir(exist_ok=True)
    rel_sock = "./run_npd/socket"
    sock_server = None
    if socket_present:
        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)
            sock_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock_server.bind(rel_sock)
            sock_server.listen(1)
        finally:
            os.chdir(prev_cwd)

    cdi_var = tmp_path / "var_cdi.yaml"
    cdi_etc = tmp_path / "etc_cdi.yaml"

    tools = tmp_path / "guard_bin"
    tools.mkdir(exist_ok=True)
    for exe in ("grep", "true"):
        (tools / exe).symlink_to(shutil.which(exe))
    for fake in ("systemctl", "nvidia-persistenced", "nvidia-ctk", "sleep"):
        (tools / fake).symlink_to(tools / "true")

    script = (
        ssh.nvidia_persistenced_ready_script(refresh_cdi=refresh_cdi)
        .replace("/proc/driver/nvidia", "./driver")
        .replace("/run/nvidia-persistenced/socket", rel_sock)
        .replace("/var/run/cdi/nvidia.yaml", "./var_cdi.yaml")
        .replace("/etc/cdi/nvidia.yaml", "./etc_cdi.yaml")
    )
    if stale_cdi:
        cdi_etc.write_text(f"hostPath: {rel_sock}\n")
    _ = cdi_var

    # Use Python to create a real unix domain socket on demand when the stub
    # simulates nvidia-persistenced starting up.
    mk_sock = tmp_path / "mk_sock.py"
    mk_sock.write_text(f"import socket\ns = socket.socket(socket.AF_UNIX)\ns.bind({rel_sock!r})\n")
    py_path = shutil.which("python3")
    stubs = f"""
set -euo pipefail
sudo() {{
    echo "$*" >> calls
    case "${{1:-}} ${{2:-}} ${{3:-}}" in
        "systemctl start nvidia-persistenced")
            if [ "${{SYS_CREATES:-0}}" = 1 ]; then
                "{py_path}" ./mk_sock.py
                return 0
            fi
            return 1 ;;
        "nvidia-persistenced "*)
            if [ "${{BIN_CREATES:-0}}" = 1 ]; then
                "{py_path}" ./mk_sock.py
                return 0
            fi
            return 1 ;;
        "systemctl restart nvidia-cdi-refresh.service")
            if [ "${{REFRESH_FAILS:-0}}" = 1 ]; then return 1; fi
            return 0 ;;
        "nvidia-ctk cdi generate")
            return 0 ;;
    esac
}}
"""
    (tmp_path / "guard.sh").write_text(stubs + script)
    try:
        result = login_shell(
            tmp_path,
            ". ./guard.sh",
            PATH=str(tools),
            SYS_CREATES="1" if systemctl_creates_socket else "0",
            BIN_CREATES="1" if binary_creates_socket else "0",
            REFRESH_FAILS="1" if systemctl_refresh_fails else "0",
        )
    finally:
        if sock_server is not None:
            sock_server.close()
    calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
    return result, calls


def test_nvidia_persistenced_guard_is_noop_when_socket_exists(tmp_path):
    result, calls = _run_persistenced_guard(tmp_path, socket_present=True)
    assert result.returncode == 0, result.stderr
    assert calls == []


def test_nvidia_persistenced_guard_starts_via_systemctl_and_binary_fallback(tmp_path):
    res1, calls1 = _run_persistenced_guard(tmp_path, systemctl_creates_socket=True)
    assert res1.returncode == 0, res1.stderr
    assert calls1 == ["systemctl start nvidia-persistenced"]

    sub = tmp_path / "fallback"
    sub.mkdir()
    res2, calls2 = _run_persistenced_guard(sub, binary_creates_socket=True)
    assert res2.returncode == 0, res2.stderr
    assert calls2 == ["systemctl start nvidia-persistenced", "nvidia-persistenced"]


def test_nvidia_persistenced_guard_refreshes_stale_cdi_when_socket_stays_missing(tmp_path):
    res, calls = _run_persistenced_guard(tmp_path, stale_cdi=True, systemctl_refresh_fails=True)
    assert res.returncode == 0, res.stderr
    assert "systemctl start nvidia-persistenced" in calls
    assert "nvidia-persistenced" in calls
    assert "systemctl restart nvidia-cdi-refresh.service" in calls
    assert any(c.startswith("nvidia-ctk cdi generate --output=") for c in calls)


def test_run_container_detached_guards_nvidia_persistenced_only_for_gpu_runs():
    from types import SimpleNamespace

    remote_run = ssh.make_remote_run_context(backend="gcp", target="box", function_name="train")
    fn = SimpleNamespace(name="train", env={}, image=Image.from_registry("python:3.12"))
    commands = []
    with (
        patch.object(ssh, "ssh_exec", side_effect=lambda target, cmd, **kw: commands.append(cmd)),
        patch.object(ssh, "_record_remote_event"),
    ):
        ssh.run_container_detached(
            target="box",
            container_name="runplz-gpu-1",
            function=fn,
            rel_script="job.py",
            args=[],
            kwargs={},
            gpu_flag="--gpus all",
            remote_run=remote_run,
        )
        ssh.run_container_detached(
            target="box",
            container_name="runplz-cpu-1",
            function=fn,
            rel_script="job.py",
            args=[],
            kwargs={},
            gpu_flag="",
            remote_run=remote_run,
        )
    assert "/run/nvidia-persistenced/socket" in commands[0]
    assert commands[0].index("nvidia-persistenced") < commands[0].index("sudo docker run -d")
    assert "/run/nvidia-persistenced/socket" not in commands[1]


def test_docker_install_starts_nvidia_persistenced_before_cdi_refresh(tmp_path):
    """_INSTALL_DOCKER starts nvidia-persistenced before refreshing CDI when systemctl exists."""
    with (
        patch.object(ssh.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)),
        patch.object(ssh, "run_local") as remote,
    ):
        ssh.ensure_docker("host")
    cmd = shlex.split(remote.call_args.args[0][-1])
    script = (
        cmd[2]
        .replace("/proc/driver/nvidia", "./driver")
        .replace("/run/nvidia-persistenced/socket", "./missing-socket")
        .replace("/etc/apt/", "./apt/")
    )
    (tmp_path / "driver").mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    for exe in ("seq", "grep", "sed", "cat", "true"):
        (tools / exe).symlink_to(shutil.which(exe))
    for fake in ("apt-get", "nvidia-ctk", "nvidia-container-runtime", "systemctl"):
        (tools / fake).symlink_to(tools / "true")
    stubs = r"""
curl() { echo installer; }
sudo() {
    echo "$*" >> calls
    case "${1:-} ${2:-}" in
        "docker info") test -f installed ;;
        "sh ") : >installed ;;
        "nvidia-ctk cdi") if [ "${3:-}" = list ]; then echo nvidia.com/gpu=all; fi ;;
    esac
}
"""
    (tmp_path / "install.sh").write_text(stubs + script)
    result = login_shell(tmp_path, ". ./install.sh", PATH=str(tools))
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    start_npd = calls.index("systemctl start nvidia-persistenced")
    refresh_cdi = calls.index("systemctl restart nvidia-cdi-refresh.service")
    assert start_npd < refresh_cdi


@pytest.mark.parametrize("use_sudo", [False, True])
def test_disable_unattended_upgrades_script_zero_commas_and_real_shell(tmp_path, use_sudo):
    """Verify boot/SSH unattended-upgrade freeze script under real bash -euo pipefail (#526)."""
    script = ssh.disable_unattended_upgrades_script(use_sudo=use_sudo)
    assert "," not in script, "GCE --metadata splits on commas"
    if not use_sudo:
        assert script.startswith("#!/bin/sh\n")

    (tmp_path / "driver").mkdir()
    conf_dir = tmp_path / "apt" / "apt.conf.d"
    conf_dir.mkdir(parents=True)
    tools = tmp_path / "bin"
    tools.mkdir()
    for exe in ("awk", "sh", "true"):
        (tools / exe).symlink_to(shutil.which(exe))

    # Fake systemctl, dpkg-query (returning rc=1 when one glob misses, like real dpkg-query),
    # apt-mark, and sudo.
    (tools / "systemctl").write_text('#!/bin/sh\necho "systemctl $*" >> calls\n')
    (tools / "systemctl").chmod(0o755)
    (tools / "dpkg-query").write_text(
        "#!/bin/sh\n"
        "printf 'install ok installed libnvidia-compute-580-server\\n'\n"
        "printf 'install ok installed nvidia-utils-580-server\\n'\n"
        "printf 'install ok installed nvidia-container-toolkit\\n'\n"
        "printf 'install ok installed libnvidia-container1\\n'\n"
        "printf 'deinstall ok config-files nvidia-driver-550\\n'\n"
        "printf 'install ok installed cuda-runtime-12-9\\n'\n"
        "exit 1\n"
    )
    (tools / "dpkg-query").chmod(0o755)
    (tools / "apt-mark").write_text('#!/bin/sh\necho "apt-mark $*" >> calls\n')
    (tools / "apt-mark").chmod(0o755)
    (tools / "sudo").write_text('#!/bin/sh\nif [ "$1" = "-n" ]; then shift; fi\nexec "$@"\n')
    (tools / "sudo").chmod(0o755)

    patched = script.replace("/proc/driver/nvidia", "./driver").replace(
        "/etc/apt/apt.conf.d", "./apt/apt.conf.d"
    )
    (tmp_path / "freeze.sh").write_text("set -euo pipefail\n" + patched)
    result = login_shell(tmp_path, ". ./freeze.sh", PATH=str(tools))
    assert result.returncode == 0, result.stderr

    calls = (tmp_path / "calls").read_text().splitlines()
    assert any(c.startswith("systemctl stop --no-block apt-daily.timer") for c in calls)
    assert any(c.startswith("systemctl mask apt-daily.timer") for c in calls)
    hold_calls = [c for c in calls if c.startswith("apt-mark hold ")]
    assert len(hold_calls) == 1
    held = hold_calls[0]
    assert "libnvidia-compute-580-server" in held
    assert "nvidia-utils-580-server" in held
    assert "cuda-runtime-12-9" in held
    # Uninstalled packages and container-toolkit packages must NOT be held.
    assert "nvidia-driver-550" not in held
    assert "nvidia-container-toolkit" not in held
    assert "libnvidia-container1" not in held

    apt_conf = (conf_dir / "99-runplz-no-unattended").read_text()
    assert 'APT::Periodic::Enable "0";' in apt_conf
    assert 'APT::Periodic::Unattended-Upgrade "0";' in apt_conf


def test_ephemeral_vm_create_commands_and_prepare_remote_run_freeze_updates(tmp_path):
    from runplz import App, AwsConfig, GcpConfig
    from runplz.backends import aws, gcp

    app = App(
        "freeze-test",
        gcp_config=GcpConfig(project="demo", zone="us-east1-b"),
        aws_config=AwsConfig(region="us-east-1", key_name="k"),
    )

    @app.function(image=Image.from_registry("python:3.12"))
    def work():
        pass

    # GCE: ephemeral delete/stop pass startup-script; leave omits it.
    for finish in ("delete", "stop"):
        cmd = gcp.build_create_command(
            GcpConfig(project="demo", zone="us-east1-b", on_finish=finish),
            work,
            name="vm-1",
            machine_type="n2-standard-2",
            accelerator=None,
        )
        meta_flags = [a for a in cmd if a.startswith("--metadata=startup-script=")]
        assert len(meta_flags) == 1 and "apt-daily-upgrade.timer" in meta_flags[0]
    leave_gcp = gcp.build_create_command(
        GcpConfig(project="demo", zone="us-east1-b", on_finish="leave"),
        work,
        name="vm-2",
        machine_type="n2-standard-2",
        accelerator=None,
    )
    assert not any(a.startswith("--metadata=") for a in leave_gcp)

    # AWS: ephemeral delete/stop pass --user-data; leave omits it.
    aws_cmd = aws.build_run_instances_command(
        AwsConfig(region="us-east-1", key_name="k", on_finish="delete"),
        work,
        name="vm-1",
        instance_type="m6i.large",
        ami="ami-12345",
    )
    assert "--user-data" in aws_cmd
    assert "apt-daily-upgrade.timer" in aws_cmd[aws_cmd.index("--user-data") + 1]
    aws_leave = aws.build_run_instances_command(
        AwsConfig(region="us-east-1", key_name="k", on_finish="leave"),
        work,
        name="vm-2",
        instance_type="m6i.large",
        ami="ami-12345",
    )
    assert "--user-data" not in aws_leave

    # prepare_remote_run freezes ephemeral cloud VMs only, never user-owned ssh or on_finish=leave.
    captured: list[str] = []
    with patch.object(ssh, "ssh_exec", side_effect=lambda _t, cmd, **kw: captured.append(cmd)):
        for backend, manifest in (
            ("gcp", {"gcp": {"on_finish": "delete"}}),
            ("aws", {"aws": {"on_finish": "stop"}}),
            ("gcp", {"gcp": {"on_finish": "leave"}}),
            ("ssh", {}),
        ):
            rr = ssh.make_remote_run_context(backend=backend, target="box", function_name="work")
            ssh.prepare_remote_run("box", rr, manifest=manifest)
    assert "apt-daily-upgrade.timer" in captured[0]
    assert "apt-daily-upgrade.timer" in captured[1]
    assert "apt-daily-upgrade.timer" not in captured[2]
    assert "apt-daily-upgrade.timer" not in captured[3]


def test_nvidia_preflight_surfaces_nvml_mismatch_and_stderr_loudly(tmp_path):
    """NVML driver/library mismatch and CDI failure emit diagnostics and exit non-zero (#526)."""
    (tmp_path / "driver").mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    for exe in ("grep", "true"):
        (tools / exe).symlink_to(shutil.which(exe))

    # 1. NVML mismatch fails loudly before touching nvidia-persistenced.
    (tools / "nvidia-smi").write_text(
        "#!/bin/sh\n"
        "echo 'Failed to initialize NVML: Driver/library version mismatch "
        "(NVML library version: 580.196)' >&2\n"
        "exit 18\n"
    )
    (tools / "nvidia-smi").chmod(0o755)

    script = (
        ssh.nvidia_persistenced_ready_script()
        .replace("/proc/driver/nvidia", "./driver")
        .replace("/run/nvidia-persistenced/socket", "./missing-sock")
    )
    (tmp_path / "nvml.sh").write_text("set -euo pipefail\n" + script)
    res = login_shell(tmp_path, ". ./nvml.sh", PATH=str(tools))
    assert res.returncode == 1
    assert "Driver/library version mismatch" in res.stderr
    assert "unattended-upgrades" in res.stderr

    # 2. Healthy nvidia-smi, but nvidia-persistenced & nvidia-ctk cdi generate fail:
    # stderr is preserved and non-zero exit is surfaced (never swallowed).
    sub = tmp_path / "cdi_fail"
    sub.mkdir()
    (sub / "driver").mkdir()
    (sub / "etc_cdi.yaml").write_text("hostPath: ./missing-sock\n")
    sub_bin = sub / "bin"
    sub_bin.mkdir()
    for exe in ("grep", "true"):
        (sub_bin / exe).symlink_to(shutil.which(exe))
    (sub_bin / "nvidia-smi").write_text("#!/bin/sh\necho 'GPU 0: Tesla T4'\n")
    (sub_bin / "nvidia-smi").chmod(0o755)
    for fake in ("systemctl", "nvidia-persistenced", "nvidia-ctk"):
        (sub_bin / fake).symlink_to(sub_bin / "true")

    sub_script = (
        ssh.nvidia_persistenced_ready_script()
        .replace("/proc/driver/nvidia", "./driver")
        .replace("/run/nvidia-persistenced/socket", "./missing-sock")
        .replace("/var/run/cdi/nvidia.yaml", "./var_cdi.yaml")
        .replace("/etc/cdi/nvidia.yaml", "./etc_cdi.yaml")
    )
    stubs = """
set -euo pipefail
sudo() {
    case "${1:-} ${2:-}" in
        "systemctl start") echo "npd start denied" >&2; return 1 ;;
        "nvidia-persistenced "*) echo "npd binary failed" >&2; return 1 ;;
        "systemctl restart") echo "cdi-refresh failed" >&2; return 1 ;;
        "nvidia-ctk cdi") echo "NVML init failed during cdi generate" >&2; return 1 ;;
    esac
}
"""
    (sub / "cdi.sh").write_text(stubs + sub_script)
    res2 = login_shell(sub, ". ./cdi.sh", PATH=str(sub_bin))
    assert res2.returncode == 1
    assert "npd start denied" in res2.stderr
    assert "NVML init failed during cdi generate" in res2.stderr


def test_remote_has_nvidia_fails_fast_on_nvml_mismatch():
    from runplz.errors import ContainerLaunchError

    with patch.object(
        ssh.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            [],
            19,
            stdout="",
            stderr=(
                "runplz: NVIDIA GPU preflight failed (nvidia-smi -L): "
                "Driver/library version mismatch\n"
            ),
        ),
    ):
        with pytest.raises(ContainerLaunchError, match="Driver/library version mismatch") as exc:
            ssh.remote_has_nvidia("gpu-box")
    assert exc.value.exit_code == 19
    assert exc.value.backend_state == "NVML_MISMATCH"


def test_docker_wait_script_fast_exits_when_cloud_init_done(tmp_path):
    """When cloud-init reports status: done and docker is absent, exit 1 immediately (#526)."""
    import time

    case_bin = tmp_path / "bin"
    case_bin.mkdir()
    for tool in ("date", "sleep"):
        (case_bin / tool).symlink_to(shutil.which(tool))
    (case_bin / "sudo").write_text("#!/bin/sh\nexit 1\n")
    (case_bin / "sudo").chmod(0o755)
    (case_bin / "cloud-init").write_text("#!/bin/sh\necho 'status: done'\n")
    (case_bin / "cloud-init").chmod(0o755)

    script = ssh.docker_wait_script(wait_s=30, poll_s=5, missing_checks=3)
    t0 = time.monotonic()
    res = subprocess.run(
        ["/bin/sh", "-c", script],
        env={"PATH": str(case_bin)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 1
    assert "docker not preinstalled" in res.stdout
    assert elapsed < 3.0
