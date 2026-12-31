"""Exercise the actual SSH installer in Bash with a private tool directory."""

import shlex
import shutil
import subprocess
from unittest.mock import patch

import pytest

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
