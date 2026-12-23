"""Control-plane and SSH lifecycle tests for opt-in GCE image builds."""

import json
import subprocess
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from runplz import GcpConfig, readiness
from runplz.backends import gcp, gcp_bake
from runplz.backends.provisioning import CloudCliError, ProvisioningError

BASE = GcpConfig(
    project="demo",
    zone="us-east1-b",
    no_address=True,
    subnet="private",
    boot_disk_gb=100,
    machine_type="c3-standard-4",
    image_project="ubuntu-os-cloud",
    image_family="ubuntu-2204-lts",
)
OPTIONS = dict(
    image="golden-v3",
    python="/opt/worker/bin/python",
    imports=("json", "pathlib"),
    setup="echo private-setup",
    lifetime_seconds=1200,
)


class Builder:
    def __init__(self):
        self.calls = []
        self.scripts = []
        self.vm = None
        self.disk = None
        self.image = None
        self.fail = None
        self.token = ""
        self.prefix = "https://www.googleapis.com/compute/v1/projects/demo/zones/us-east1-b/"

    def cli(self, cmd, **kw):
        assert "--project=demo" in cmd
        self.calls.append(cmd)
        if cmd[2] == "ssh":
            assert "--tunnel-through-iap" in cmd
            return SimpleNamespace(stdout="ssh -i /tmp/test-key test@" + self.vm["name"])
        kind, verb, name = cmd[2:5]
        if kind != "images":
            assert "--zone=us-east1-b" in cmd
        if verb == "describe":
            result = {"instances": self.vm, "disks": self.disk, "images": self.image}[kind]
            if not result:
                raise CloudCliError(f"The resource /{kind}/{name} was not found")
            assert result["name"] == name
            return result
        if kind == "instances" and verb == "create":
            self.token = name.removeprefix("runplz-bake-")
            assert gcp_bake._journal(self.token).exists()
            assert "--labels=runplz=1,runplz-launch=" + self.token in cmd
            self.vm = dict(
                id="101",
                name=name,
                status="RUNNING",
                labels={"runplz": "1", "runplz-launch": self.token},
                disks=[dict(boot=True, autoDelete=True, source=self.prefix + "disks/" + name)],
            )
            self.disk = dict(
                name=name, id="201", users=[self.prefix + "instances/" + name], sourceImageId="9"
            )
            if self.fail == "create":
                raise CloudCliError("Lost create response")
            if self.fail == "foreign":
                self.vm["labels"]["runplz-launch"] = "foreign"
            if self.fail == "attachment":
                self.vm["disks"][0]["source"] += "other"
        elif kind == "instances" and verb == "stop":
            assert self.vm["status"] == "RUNNING"
            if self.fail == "stop":
                raise CloudCliError("stop failed")
            if self.fail != "still_running":
                self.vm["status"] = "TERMINATED"
        elif kind == "images" and verb == "create":
            assert self.vm["status"] == "TERMINATED"
            assert "--source-disk=" + self.disk["name"] in cmd
            assert "--source-disk-zone=us-east1-b" in cmd
            assert "--labels=runplz-bake=" + self.token in cmd
            if self.fail == "capture":
                raise CloudCliError("capture failed")
            self.image = dict(
                name=name,
                status="READY",
                id="301",
                sourceDiskId="201",
                labels={"runplz-bake": self.token},
            )
            if self.fail == "source":
                self.image["sourceDiskId"] = "999"
            if self.fail == "image":
                self.image["id"] = "wrong"
        elif verb == "delete" and kind == "instances":
            assert name == self.vm["name"] and self.vm["id"] == "101"
            if self.fail == "delete":
                raise CloudCliError("cleanup failed")
            self.vm = None
            if self.fail == "orphan":
                self.disk["users"] = []
            else:
                self.disk = None
        elif verb == "delete" and kind == "disks":
            assert not self.vm and not self.disk["users"] and self.disk["id"] == "201"
            self.disk = None
        else:
            pytest.fail(str(cmd))

    def ssh(self, cmd, **kw):
        assert "start-iap-tunnel" in str(cmd)
        assert "private-setup" not in str(cmd)
        assert 0 < kw["timeout"] <= 1200 and kw["check"]
        self.scripts.append(kw["input"].decode())
        if self.fail == "setup":
            raise subprocess.TimeoutExpired(cmd, 5)
        if self.fail == "imports" and len(self.scripts) == 2:
            raise subprocess.CalledProcessError(1, cmd)
        if self.fail == "interrupt":
            raise KeyboardInterrupt()
        if self.fail == "replace":
            self.vm["id"] = "222"
        if self.fail == "disk":
            self.disk["id"] = "333"


@pytest.fixture
def builder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    b = Builder()
    monkeypatch.setattr(gcp, "run_cli", b.cli)
    monkeypatch.setattr(subprocess, "run", b.ssh)
    return b


def bake(cfg=BASE, **opts):
    return readiness.bake_native_environment(cfg, **{**OPTIONS, **opts})


def test_verified_bake(builder, capsys):
    profile = readiness.Profile(
        "golden-v3", endpoints=(readiness.Endpoint("https://example.com"),), metadata=True
    )
    result = bake(profile=profile, metadata_check="test-metadata", return_path_check="test-return")
    assert builder.vm is builder.disk is None and builder.image
    assert not gcp_bake._journal(builder.token).exists()
    argv = builder.calls[1]
    for flag in (
        "--boot-disk-auto-delete",
        "--max-run-duration=1200s",
        "--instance-termination-action=DELETE",
        "--image-project=ubuntu-os-cloud",
        "--network-interface=nic-type=GVNIC,subnet=private,no-address",
        "--boot-disk-type=hyperdisk-balanced",
    ):
        assert flag in argv
    assert builder.scripts[0] == OPTIONS["setup"]
    assert "rsync" in builder.scripts[1]
    assert "/opt/worker/bin/python -I -c 'import runplz, json, pathlib'" in builder.scripts[1]
    assert "https://example.com" in builder.scripts[2]
    assert builder.scripts[-2:] == ["test-metadata", "test-return"]
    row = json.loads(result.to_json())
    assert row["image_project"] == "demo"
    native = readiness.NativeEnvironment(**row["native_environment"])
    assert native.image_id == "301" and native == result.native_environment
    cfg = replace(
        BASE,
        image_project=row["image_project"],
        use_docker=False,
        native_environment=native,
        readiness=profile,
        readiness_receipt=readiness.Receipt(**row["readiness_receipt"]),
    )
    assert readiness.assess(cfg)["status"] == "ready"
    assert readiness.assess(replace(cfg, subnet="different"))["status"] == "mismatch"
    assert "private-setup" not in result.to_json() + str(capsys.readouterr())


@pytest.mark.parametrize(
    "failure",
    [
        "create",
        "setup",
        "imports",
        "stop",
        "still_running",
        "capture",
        "source",
        "image",
        "interrupt",
    ],
)
def test_failures_cleanup(builder, failure):
    builder.fail = failure
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else CloudCliError) as caught:
        bake()
    assert "private-setup" not in str(caught.value)
    assert not builder.vm and not builder.disk
    assert bool(builder.image) == (failure in ("source", "image"))
    assert not gcp_bake._journal(builder.token).exists()
    if failure in ("setup", "imports"):
        assert not any("stop" in c for c in builder.calls)


@pytest.mark.parametrize("failure", ["foreign", "disk", "replace", "attachment", "delete"])
def test_recovery(builder, failure):
    builder.fail = failure
    with pytest.raises(ProvisioningError, match="cleanup_native_builder"):
        bake()
    path = gcp_bake._journal(builder.token)
    assert "private-setup" not in path.read_text()
    assert builder.vm and builder.disk
    if failure != "delete":
        assert not any("delete" in c or "stop" in c for c in builder.calls)
        with pytest.raises(ProvisioningError):
            readiness.cleanup_native_builder(builder.token)
    else:
        builder.fail = None
        readiness.cleanup_native_builder(builder.token)
        readiness.cleanup_native_builder(builder.token)
        assert not path.exists() and not builder.vm and not builder.disk


def test_orphan(builder):
    builder.fail = "orphan"
    result = bake()
    assert not builder.vm and not builder.disk and result.readiness_receipt is None
    assert any(c[2:4] == ["disks", "delete"] for c in builder.calls)


def test_validation_before_create(builder):
    for opts in (
        dict(image="bad-"),
        dict(python="relative"),
        dict(imports="numpy"),
        dict(imports=("bad-name",)),
        dict(lifetime_seconds=3),
        dict(setup=""),
        dict(profile=readiness.Profile("test")),
        dict(metadata_check="true"),
        dict(profile="not-profile"),
    ):
        with pytest.raises(ValueError):
            bake(**opts)
    for cfg in [replace(BASE, dry_run=True), replace(BASE, accelerator="nvidia-tesla-t4")]:
        with pytest.raises(ValueError):
            bake(cfg)
    with pytest.raises(ProvisioningError, match="readiness"):
        bake(replace(BASE, readiness=readiness.Profile("test")))
    with pytest.raises(ValueError):
        readiness.cleanup_native_builder("../outside")
    assert not builder.calls


def test_native_base(builder):
    cfg = replace(
        BASE,
        use_docker=False,
        native_environment=readiness.NativeEnvironment("base", "10", "/opt/python"),
    )
    with pytest.raises(ProvisioningError, match="base image"):
        bake(cfg)
    assert not builder.scripts and not builder.vm and not builder.disk


def test_existing_image_and_unconfirmed_lookup(builder, monkeypatch):
    builder.image = {"name": OPTIONS["image"]}
    with pytest.raises(ValueError, match="already exists"):
        bake()
    assert not builder.vm and len(builder.calls) == 1
    monkeypatch.setattr(gcp, "run_cli", lambda *args, **kw: None)
    with pytest.raises(ProvisioningError, match="Cannot verify images"):
        bake()

    def missing(*args, **kw):
        raise CloudCliError("Project was not found")

    monkeypatch.setattr(gcp, "run_cli", missing)
    with pytest.raises(CloudCliError, match="Project"):
        bake()


def test_budget_and_invalid_journal(builder, monkeypatch):
    now = iter([0, 0, 1201])
    monkeypatch.setattr(gcp_bake, "time", SimpleNamespace(monotonic=lambda: next(now)))
    with pytest.raises(ProvisioningError, match="lifetime"):
        bake()
    assert not builder.vm and not builder.disk and not builder.scripts
    path = gcp_bake._journal(builder.token)
    path.write_text("{}")
    with pytest.raises(ValueError, match="recovery"):
        readiness.cleanup_native_builder(builder.token)


def test_unverified_disk_is_never_deleted(builder):
    builder.fail = "delete"
    with pytest.raises(ProvisioningError):
        bake()
    builder.vm = None
    with pytest.raises(ProvisioningError):
        readiness.cleanup_native_builder(builder.token)
    builder.disk.update(users=[], id="555")
    with pytest.raises(ProvisioningError):
        readiness.cleanup_native_builder(builder.token)
    assert not any(cmd[2:4] == ["disks", "delete"] for cmd in builder.calls)


@pytest.fixture
def local_ssh(sandbox_bin, monkeypatch, tmp_path):
    """Run a local child under the normal billing guard, with fake GCE resources."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    b = Builder()
    monkeypatch.setattr(gcp, "run_cli", b.cli)
    proxy = sandbox_bin / "gcloud"
    proxy.write_text("#!/bin/sh\nexit 1\n")
    proxy.chmod(0o700)
    ssh = sandbox_bin / "ssh"
    ssh.write_text("#!/bin/sh\nexec /bin/bash -euo pipefail -s\n")
    ssh.chmod(0o700)
    return b


def test_setup_failure_tail(local_ssh, capsys):
    setup = (
        "# private-setup\n"
        "echo first\n"
        "for i in {1..100}; do echo line-$i; done\n"
        "echo last-stdout\n"
        "printf 'bad-byte-\\377\\nlast-stderr\\n' >&2\nexit 23"
    )
    with pytest.raises(ProvisioningError) as err:
        bake(setup=setup)
    message = str(err.value)
    assert "setup" in message and "exit code 23" in message
    assert "first" not in message and "line-40\n" not in message
    assert "line-100\nlast-stdout\nbad-byte-\ufffd\nlast-stderr" in message
    assert len(message.splitlines()) <= 62
    assert "private-setup" not in message
    assert not local_ssh.vm and not local_ssh.disk and not local_ssh.image
    assert "last-stdout" not in str(capsys.readouterr())


def test_log_path_and_giant_line(local_ssh, tmp_path):
    log = tmp_path / "builder.log"
    setup = "# private-setup\nprintf 'start\\n%01048576d' 0\nprintf 'failure' >&2\nexit 7"
    with pytest.raises(ProvisioningError) as err:
        bake(setup=setup, log_path=log)
    message = str(err.value)
    assert "start" not in message and "failure" in message and len(message) < 17000
    assert log.read_bytes() == b"start\n" + b"0" * 1048576 + b"failure"
    assert log.stat().st_mode & 0o077 == 0
    assert not local_ssh.vm


def test_all_stages_logged_locally(local_ssh, tmp_path, capsys):
    log = tmp_path / "build.log"
    # Stand in for an installed rsync and worker interpreter on the builder.
    fake = tmp_path / "sandbox-bin" / "rsync"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o700)
    result = bake(setup="echo stage-one", python="/bin/echo", log_path=log)
    text = log.read_text()
    assert text.startswith("stage-one\n") and "import runplz" in text
    assert "stage-one" not in str(capsys.readouterr()) + result.to_json()
    assert str(log) not in result.to_json()


def test_bad_log_path_precedes_allocation(builder, tmp_path):
    path = tmp_path / "keep"
    path.write_text("untouched")
    with pytest.raises(FileExistsError):
        bake(log_path=path)
    assert path.read_text() == "untouched" and not builder.vm
    assert not any("create" in cmd for cmd in builder.calls)


def test_timeout_includes_partial_output(local_ssh, monkeypatch):
    # An overloaded host can spend the entire deadline starting the fake
    # SSH process. Send the script first, then let subprocess.run enforce its
    # real timeout once the capture thread has flushed the first line.
    flushed = threading.Event()
    log = SimpleNamespace(write=lambda data: None, flush=flushed.set)
    communicate = subprocess.Popen.communicate

    def after_startup(proc, input=None, timeout=None):
        if input is not None:
            proc.stdin.write(input)
            proc.stdin.flush()
            assert flushed.wait(timeout=20), "fake SSH did not produce output"
        return communicate(proc, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", after_startup)
    with pytest.raises(ProvisioningError) as err:
        gcp_bake._script(
            ("test", None), "echo before-timeout >&2\nexec sleep 30\n", 1, "metadata", log
        )
    assert "metadata timed out after 1s" in str(err.value) and "before-timeout" in str(err.value)


def test_log_failure_is_reported(local_ssh):
    def full(data):
        raise OSError("disk full")

    with pytest.raises(ProvisioningError, match="disk full"):
        gcp_bake._script(("test", None), "echo ready", 5, "setup", SimpleNamespace(write=full))


def test_check_failure_reports_only_its_stage(local_ssh, tmp_path):
    log = tmp_path / "stages.log"
    with pytest.raises(ProvisioningError) as err:
        bake(setup="echo setup-success", python="/bin/false", log_path=log)
    assert "interpreter and imports failed with exit code" in str(err.value)
    assert "setup-success" not in str(err.value)
    assert b"setup-success" in log.read_bytes()
    assert not local_ssh.vm and not local_ssh.disk
