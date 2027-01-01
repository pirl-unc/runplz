"""Tests for generalized BakedEnvironment, readiness across providers, and EC2 AMI baking."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from runplz import (
    App,
    AwsConfig,
    BakedEnvironment,
    GcpConfig,
    Image,
    ModalConfig,
    SlurmConfig,
    bake_environment,
    cleanup_builder,
    readiness,
)
from runplz.backends import aws, aws_bake, modal, slurm
from runplz.backends.provisioning import ProvisioningError

AWS_BASE = AwsConfig(
    region="us-east-1",
    key_name="my-key",
    subnet_id="subnet-abc123",
    instance_type="m6i.large",
    ami="ami-base0001",
)
GCP_BASE = GcpConfig(
    project="demo",
    zone="us-east1-b",
    no_address=True,
    subnet="private",
)
SLURM_BASE = SlurmConfig(partition="gpu", runtime="apptainer")
MODAL_BASE = ModalConfig()


def test_baked_environment_constructors_json_and_legacy_compat():
    native = readiness.NativeEnvironment("golden-img", "12345", "/opt/py/bin/python", ("json",))
    # Legacy 3-arg positional construction still works verbatim.
    legacy = BakedEnvironment("demo", native, None)
    assert legacy.backend == "gcp"
    assert legacy.artifact_ref == "golden-img"
    assert legacy.artifact_id == "12345"
    assert legacy.location == "demo"
    assert legacy.python == "/opt/py/bin/python"
    assert legacy.imports == ("json",)
    assert legacy.check_command() == native.check_command()
    assert BakedEnvironment.from_json(legacy.to_json()) == legacy

    aws_baked = BakedEnvironment.for_aws(
        "ami-0123456789abcdef0",
        "us-east-1",
        name="ml-env-v1",
        python="/opt/venv/bin/python",
        imports=("math",),
        software="stack-1.0",
        metadata={"owner": "team"},
    )
    assert aws_baked.backend == "aws"
    assert aws_baked.artifact_id == "ami-0123456789abcdef0"
    assert "import runplz, math" in (aws_baked.check_command() or "")
    assert BakedEnvironment.from_json(aws_baked.to_json()) == aws_baked

    sha = "a" * 64
    slurm_baked = BakedEnvironment.for_slurm(
        "/scratch/images/env.sif",
        sha256=sha,
        location="login.cluster.edu",
        software="stack-1.0",
    )
    assert slurm_baked.backend == "slurm"
    assert slurm_baked.artifact_id == sha
    assert slurm_baked.check_command() is None
    assert BakedEnvironment.from_json(slurm_baked.to_json()) == slurm_baked

    modal_baked = BakedEnvironment.for_modal(
        "ghcr.io/org/image@sha256:" + sha,
        digest="sha256:" + sha,
        software="stack-1.0",
    )
    assert modal_baked.backend == "modal"
    assert BakedEnvironment.from_json(modal_baked.to_json()) == modal_baked


def test_baked_environment_validation_errors():
    with pytest.raises(ValueError, match="backend"):
        BakedEnvironment(backend="unknown", artifact_ref="x")
    with pytest.raises(ValueError, match="artifact_ref"):
        BakedEnvironment(backend="modal")
    with pytest.raises(ValueError, match="AMI ID"):
        BakedEnvironment.for_aws("not-an-ami", "us-east-1")
    with pytest.raises(ValueError, match="region"):
        BakedEnvironment.for_aws("ami-123456", "")
    with pytest.raises(ValueError, match="SHA-256"):
        BakedEnvironment.for_slurm("/a/b.sif", sha256="short")
    with pytest.raises(ValueError, match="non-empty sif_path"):
        BakedEnvironment.for_slurm("")
    with pytest.raises(ValueError, match="non-empty image_ref"):
        BakedEnvironment.for_modal("   ")
    with pytest.raises(ValueError, match="image_project"):
        BakedEnvironment.for_gcp("", readiness.NativeEnvironment("img", "1", "/usr/bin/python3"))
    with pytest.raises(ValueError, match="absolute path"):
        BakedEnvironment.for_modal("python:3.11", python="relative/python")
    with pytest.raises(ValueError, match="imports"):
        BakedEnvironment.for_modal("python:3.11", imports="json")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="valid Python module"):
        BakedEnvironment.for_modal("python:3.11", imports=("bad-name",))
    with pytest.raises(ValueError, match="metadata"):
        BakedEnvironment.for_modal("python:3.11", metadata=(("", "v"),))
    with pytest.raises(ValueError, match="JSON object"):
        BakedEnvironment.from_json("[]")


def test_apply_to_config_and_cross_provider_readiness_scope():
    profile = readiness.Profile("stack-v2", return_path=True, ttl_seconds=600)

    # AWS
    aws_baked = BakedEnvironment.for_aws("ami-abcdef12", "us-east-1", name="env-v2")
    aws_cfg = aws_baked.apply_to_config(AWS_BASE, profile=profile)
    assert aws_cfg.ami == "ami-abcdef12"
    assert aws_cfg.baked_environment == aws_baked
    assert readiness.assess(aws_cfg)["status"] == "missing"

    aws_receipt = readiness.Receipt(readiness.scope_key(aws_cfg), 1000.0, (("return_path", True),))
    aws_baked_ready = replace(aws_baked, readiness_receipt=aws_receipt)
    aws_cfg_ready = aws_baked_ready.apply_to_config(AWS_BASE, profile=profile)
    assert readiness.assess(aws_cfg_ready, now=1050.0)["status"] == "ready"
    assert readiness.assess(aws_cfg_ready, now=2000.0)["status"] == "stale"
    assert (
        readiness.assess(replace(aws_cfg_ready, subnet_id="subnet-other"), now=1050.0)["status"]
        == "mismatch"
    )
    with pytest.raises(ValueError, match="region"):
        aws_baked.apply_to_config(replace(AWS_BASE, region="us-west-2"))
    with pytest.raises(ValueError, match="Cannot apply"):
        aws_baked.apply_to_config(GCP_BASE)

    # Slurm
    slurm_baked = BakedEnvironment.for_slurm("/cache/env.sif", sha256="b" * 64)
    slurm_cfg = slurm_baked.apply_to_config(SLURM_BASE, profile=profile)
    assert slurm_cfg.image_uri == "/cache/env.sif"
    s_receipt = readiness.Receipt(readiness.scope_key(slurm_cfg), 1000.0, (("return_path", True),))
    slurm_ready = replace(slurm_baked, readiness_receipt=s_receipt).apply_to_config(
        SLURM_BASE, profile=profile
    )
    assert readiness.assess(slurm_ready, now=1010.0)["status"] == "ready"
    assert (
        readiness.assess(replace(slurm_ready, partition="other"), now=1010.0)["status"]
        == "mismatch"
    )

    # Modal
    modal_baked = BakedEnvironment.for_modal("python:3.12-slim", digest="sha256:" + "c" * 64)
    modal_cfg = modal_baked.apply_to_config(MODAL_BASE, profile=profile)
    m_receipt = readiness.Receipt(readiness.scope_key(modal_cfg), 1000.0, (("return_path", True),))
    modal_ready = replace(modal_baked, readiness_receipt=m_receipt).apply_to_config(
        MODAL_BASE, profile=profile
    )
    assert readiness.assess(modal_ready, now=1010.0)["status"] == "ready"

    # GCP
    native = readiness.NativeEnvironment("golden-v4", "999", "/opt/py/bin/python")
    gcp_baked = BakedEnvironment.for_gcp("demo", native)
    gcp_cfg = gcp_baked.apply_to_config(GCP_BASE, profile=profile)
    assert gcp_cfg.native_environment == native
    assert gcp_cfg.use_docker is False
    assert gcp_cfg.image_project == "demo"

    # Config-level validation rejects mismatched backend & missing profile
    with pytest.raises(ValueError, match="backend"):
        AwsConfig(region="us-east-1", key_name="k", baked_environment=slurm_baked)
    with pytest.raises(ValueError, match="region"):
        AwsConfig(region="eu-west-1", key_name="k", baked_environment=aws_baked)
    with pytest.raises(ValueError, match="readiness.Profile"):
        ModalConfig(readiness="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="execution profile"):
        SlurmConfig(readiness_receipt=s_receipt)
    with pytest.raises(TypeError, match="Unsupported config type"):
        readiness.scope_key(object())


class _FakeAwsBuilder:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.scripts: list[str] = []
        self.instance: dict | None = None
        self.ami: dict | None = None
        self.fail: str | None = None
        self.token: str = ""

    def cli(self, cmd, **kw):
        self.calls.append(list(cmd))
        verb = cmd[2]
        if verb == "describe-images":
            if "--image-ids" in cmd:
                if self.fail == "ami_missing":
                    return {"Images": []}
                return {"Images": [self.ami] if self.ami else []}
            return {"Images": [self.ami] if self.ami else []}
        if verb == "run-instances":
            tok_idx = cmd.index("--client-token") + 1
            inst_name = cmd[tok_idx]
            self.token = inst_name.removeprefix("runplz-bake-")
            assert aws_bake.journal_path(self.token).exists()
            if self.fail == "create":
                raise ProvisioningError("Lost RunInstances response")
            self.instance = {
                "InstanceId": "i-0bake12345",
                "State": {"Name": "running"},
                "PublicIpAddress": "" if self.fail == "no_ip" else "203.0.113.10",
                "Tags": [
                    {"Key": "Name", "Value": inst_name},
                    {"Key": "runplz", "Value": "1"},
                    {"Key": "runplz-bake", "Value": self.token},
                ],
            }
            return {"Instances": [{"InstanceId": "i-0bake12345"}]}
        if verb == "wait":
            target = cmd[3]
            if target == "instance-stopped" and self.instance is not None:
                if self.fail != "not_stopped":
                    self.instance["State"] = {"Name": "stopped"}
            elif target == "instance-terminated":
                if self.fail == "terminate":
                    raise ProvisioningError("terminate wait failed")
                self.instance = None
            elif target == "image-available" and self.ami is not None:
                if self.fail != "ami_pending":
                    self.ami["State"] = "available"
            return SimpleNamespace(stdout="", stderr="")
        if verb == "describe-instances":
            if self.instance is None:
                return {"Reservations": []}
            inst = dict(self.instance)
            if self.fail == "foreign":
                inst["Tags"] = [{"Key": "Name", "Value": "someone-else"}]
            return {"Reservations": [{"Instances": [inst]}]}
        if verb == "stop-instances":
            if self.fail == "stop":
                raise ProvisioningError("stop failed")
            return {}
        if verb == "create-image":
            if self.fail == "capture":
                raise ProvisioningError("create-image failed")
            name = cmd[cmd.index("--name") + 1]
            self.ami = {
                "ImageId": "ami-0baked999",
                "Name": name,
                "State": "pending",
                "Tags": [
                    {"Key": "runplz", "Value": "1"},
                    {"Key": "runplz-bake", "Value": self.token},
                ],
            }
            return {"ImageId": "ami-0baked999"}
        if verb == "terminate-instances":
            if self.fail == "terminate":
                raise ProvisioningError("terminate failed")
            if self.instance is not None:
                self.instance["State"] = {"Name": "shutting-down"}
            return {}
        raise AssertionError(f"Unexpected aws CLI command: {cmd}")

    def ssh(self, cmd, **kw):
        self.scripts.append(kw["input"].decode())
        if self.fail == "setup":
            raise subprocess.CalledProcessError(1, cmd)


def test_aws_bake_verified_and_readiness_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    fake = _FakeAwsBuilder()
    monkeypatch.setattr(aws_bake, "run_cli", fake.cli)
    monkeypatch.setattr(subprocess, "run", fake.ssh)
    profile = readiness.Profile(
        "aws-stack-v1",
        endpoints=(readiness.Endpoint("https://example.com"),),
        metadata=True,
    )
    log = tmp_path / "aws-bake.log"
    result = bake_environment(
        AWS_BASE,
        name="my-worker-ami-v1",
        setup="echo aws-setup-ok",
        python="/opt/venv/bin/python",
        imports=("json",),
        lifetime_seconds=1200,
        profile=profile,
        metadata_check="test -n ok",
        return_path_check="true",
        log_path=log,
    )
    assert result.backend == "aws"
    assert result.artifact_id == "ami-0baked999"
    assert result.artifact_ref == "my-worker-ami-v1"
    assert result.location == "us-east-1"
    assert fake.instance is None
    assert not aws_bake.journal_path(fake.token).exists()
    assert fake.scripts[0] == "echo aws-setup-ok"
    assert "/opt/venv/bin/python -I -c 'import runplz, json'" in fake.scripts[1]
    assert "https://example.com" in fake.scripts[2]
    assert fake.scripts[-2:] == ["test -n ok", "true"]
    assert result.readiness_receipt is not None

    applied = result.apply_to_config(replace(AWS_BASE, use_docker=False), profile=profile)
    assert readiness.assess(applied)["status"] == "ready"
    assert log.exists() and (log.stat().st_mode & 0o077 == 0)


@pytest.mark.parametrize(
    "failure", ["create", "no_ip", "setup", "stop", "not_stopped", "capture", "ami_pending"]
)
def test_aws_bake_failures_cleanup_builder(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    fake = _FakeAwsBuilder()
    fake.fail = failure
    monkeypatch.setattr(aws_bake, "run_cli", fake.cli)
    monkeypatch.setattr(subprocess, "run", fake.ssh)
    with pytest.raises(ProvisioningError):
        bake_environment(AWS_BASE, name="broken-ami", setup="echo hi", lifetime_seconds=600)
    assert fake.instance is None
    assert not aws_bake.journal_path(fake.token).exists()


def test_aws_bake_recovery_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    fake = _FakeAwsBuilder()
    fake.fail = "terminate"
    monkeypatch.setattr(aws_bake, "run_cli", fake.cli)
    monkeypatch.setattr(subprocess, "run", fake.ssh)
    with pytest.raises(ProvisioningError, match="cleanup_builder"):
        bake_environment(AWS_BASE, name="recover-ami", setup="echo hi", lifetime_seconds=600)
    jpath = aws_bake.journal_path(fake.token)
    assert jpath.exists() and fake.instance is not None

    # Recovery succeeds once transient termination failure clears.
    fake.fail = None
    cleanup_builder(fake.token, backend="aws")
    assert not jpath.exists() and fake.instance is None
    # Idempotent second call
    cleanup_builder(fake.token, backend="aws")

    # Corrupt journal raises ValueError
    jpath.write_text("{}")
    with pytest.raises(ValueError, match="Invalid AWS builder recovery record"):
        cleanup_builder(fake.token, backend="aws")
    jpath.unlink()

    # Validation errors before launch
    with pytest.raises(ValueError, match="live, attached"):
        bake_environment(replace(AWS_BASE, dry_run=True), name="bad-ami", setup="echo hi")
    with pytest.raises(ValueError, match="key_name"):
        bake_environment(replace(AWS_BASE, key_name=None), name="bad-ami", setup="echo hi")
    with pytest.raises(ValueError, match="EC2 AMI name"):
        bake_environment(AWS_BASE, name="x", setup="echo hi")
    with pytest.raises(ValueError, match="absolute Python path"):
        bake_environment(AWS_BASE, name="valid-ami", setup="echo hi", python="python3")
    with pytest.raises(ValueError, match="endpoint checks require"):
        bake_environment(
            AWS_BASE,
            name="valid-ami",
            setup="echo hi",
            profile=readiness.Profile(
                "s", endpoints=(readiness.Endpoint("https://example.com"),), return_path=False
            ),
        )
    with pytest.raises(ValueError, match="cleanup_builder supports"):
        cleanup_builder("a" * 32, backend="slurm")
    with pytest.raises(ValueError, match="GCE baking requires"):
        bake_environment(GCP_BASE, name="img", setup="echo hi")

    # Existing AMI blocks bake before launching any builder
    fake.ami = {"ImageId": "ami-existing", "Name": "taken-ami", "State": "available"}
    with pytest.raises(ValueError, match="already exists"):
        bake_environment(AWS_BASE, name="taken-ami", setup="echo hi")
    fake.ami = None

    # Base readiness unconfirmed blocks bake
    with pytest.raises(ProvisioningError, match="Base AMI readiness"):
        bake_environment(
            replace(AWS_BASE, readiness=readiness.Profile("base")),
            name="unready-base-ami",
            setup="echo hi",
        )

    # Foreign builder ownership mismatch fails recovery cleanly
    fake.fail = "foreign"
    with pytest.raises(ProvisioningError, match="cleanup_builder"):
        bake_environment(AWS_BASE, name="foreign-ami", setup="echo hi", lifetime_seconds=600)
    fake.fail = None
    fake.instance = None
    cleanup_builder(fake.token, backend="aws")

    # Builder lifetime expiry triggers cleanup cleanly
    times = iter([0.0, 0.0, 700.0])
    monkeypatch.setattr(
        aws_bake, "time", SimpleNamespace(monotonic=lambda: next(times), time=lambda: 1.0)
    )
    with pytest.raises(ProvisioningError, match="Builder lifetime expired"):
        bake_environment(AWS_BASE, name="expired-ami", setup="echo hi", lifetime_seconds=600)
    assert fake.instance is None

    # Defensive AWS CLI payload validation in aws_bake helpers
    monkeypatch.setattr(aws_bake, "run_cli", lambda *a, **k: "not-a-dict")
    meta = {
        "region": "us-east-1",
        "profile": "dev",
        "instance_name": "runplz-bake-" + "a" * 32,
        "instance_id": "i-1234",
        "launch_id": "a" * 32,
        "ami_name": "demo",
    }
    assert aws_bake._profile_args(meta) == ["--profile", "dev"]
    with pytest.raises(ProvisioningError, match="Cannot verify EC2 image builder"):
        aws_bake._describe_builder(meta)
    with pytest.raises(ProvisioningError, match="Cannot verify AMI"):
        aws_bake._describe_ami_by_name(meta)
    with pytest.raises(ProvisioningError, match="Cannot verify AMI"):
        aws_bake._describe_ami_by_id(meta, "ami-1234")
    monkeypatch.setattr(
        aws_bake,
        "run_cli",
        lambda *a, **k: {
            "Reservations": [{"Instances": [{"InstanceId": "i-1"}, {"InstanceId": "i-2"}]}]
        },
    )
    with pytest.raises(ProvisioningError, match="Ambiguous EC2 image builder"):
        aws_bake._describe_builder(meta)

    # Already-terminated builder requires no terminate call
    terminated_inst = {
        "InstanceId": "i-1234",
        "State": {"Name": "terminated"},
        "Tags": [
            {"Key": "Name", "Value": meta["instance_name"]},
            {"Key": "runplz-bake", "Value": meta["launch_id"]},
            {"Key": "runplz", "Value": "1"},
        ],
    }
    monkeypatch.setattr(
        aws_bake, "run_cli", lambda *a, **k: {"Reservations": [{"Instances": [terminated_inst]}]}
    )
    aws_bake._release_builder(meta)


def test_slurm_and_modal_bake_environment_and_launch_guards(tmp_path, monkeypatch):
    # 1. Local Slurm .sif bake + SHA-256 verification
    sif = tmp_path / "worker.sif"
    sif.write_bytes(b"fake-sif-payload-v1")
    expected_sha = hashlib.sha256(b"fake-sif-payload-v1").hexdigest()
    profile = readiness.Profile("slurm-stack", return_path=True)
    checked_cmds = []

    def fake_exec(argv, **kw):
        checked_cmds.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(slurm, "_exec_cluster", fake_exec)
    baked_slurm = bake_environment(
        SlurmConfig(work_dir=str(tmp_path), runtime="apptainer"),
        name="worker",
        source_image=str(sif),
        python="/usr/bin/python3",
        imports=("json",),
        profile=profile,
    )
    assert baked_slurm.backend == "slurm"
    assert baked_slurm.artifact_ref == str(sif)
    assert baked_slurm.artifact_id == expected_sha
    assert baked_slurm.readiness_receipt is not None
    assert checked_cmds and checked_cmds[0][:3] == ["apptainer", "exec", str(sif)]

    # Mutating the .sif triggers checksum mismatch guard at slurm.run() time.
    app = App(
        "baked-test",
        slurm_config=baked_slurm.apply_to_config(
            SlurmConfig(work_dir=str(tmp_path), runtime="apptainer"), profile=profile
        ),
        aws_config=AWS_BASE,
        modal_config=MODAL_BASE,
    )
    script = tmp_path / "job.py"
    script.write_text("def work(): pass\n")

    @app.function(image=Image.from_registry("python:3.11-slim"))
    def work():
        pass

    work.module_file = str(script)
    app.repo_root = tmp_path

    sif.write_bytes(b"tampered-sif-payload")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        slurm.run(app, work, [], {}, outputs_dir="out")

    # Missing readiness receipt blocks slurm.run(), aws.run(), and modal.run().
    unready_slurm = App("u", slurm_config=SlurmConfig(readiness=profile))
    unready_slurm.repo_root = tmp_path
    with pytest.raises(RuntimeError, match="Slurm readiness check failed"):
        slurm.run(unready_slurm, work, [], {})

    unready_aws = App("u", aws_config=replace(AWS_BASE, readiness=profile))
    unready_aws.repo_root = tmp_path
    with pytest.raises(ProvisioningError, match="EC2 readiness check failed"):
        aws.run(unready_aws, work, [], {})

    # 2. Modal bake_environment + readiness guard + base_override rendering
    digest_hex = "d" * 64
    modal_baked = bake_environment(
        MODAL_BASE,
        name="my-modal-env",
        source_image=f"ghcr.io/org/env@sha256:{digest_hex}",
        profile=profile,
    )
    assert modal_baked.backend == "modal"
    assert modal_baked.artifact_id == f"sha256:{digest_hex}"
    assert modal_baked.readiness_receipt is not None

    rendered = modal._render_modal_image(
        replace(Image.from_registry("python:3.11-slim"), base=modal_baked.artifact_ref),
        repo=tmp_path,
    )
    assert f"ghcr.io/org/env@sha256:{digest_hex}" in rendered

    with pytest.raises(ValueError, match="Invalid SHA-256"):
        bake_environment(MODAL_BASE, name="bad", source_image="ghcr.io/org/env@sha256:nothex")

    # Fake modal module to verify readiness check blocks modal.run() before launch.
    monkeypatch.setitem(__import__("sys").modules, "modal", SimpleNamespace())
    unready_modal = App("u", modal_config=ModalConfig(readiness=profile))
    unready_modal.repo_root = tmp_path
    with pytest.raises(RuntimeError, match="Modal readiness check failed"):
        modal.run(unready_modal, work, [], {})


def test_aws_baked_environment_runs_native_import_verification(tmp_path, monkeypatch):
    baked = BakedEnvironment.for_aws(
        "ami-0native123",
        "us-east-1",
        python="/opt/py/bin/python",
        imports=("math",),
    )
    app = App(
        "aws-baked",
        aws_config=baked.apply_to_config(replace(AWS_BASE, use_docker=False)),
    )
    script = tmp_path / "job.py"
    script.write_text("def work(): pass\n")

    @app.function(image=Image.from_registry("python:3.11-slim"))
    def work():
        pass

    work.module_file = str(script)
    app.repo_root = tmp_path

    captured: dict = {}

    def fake_run_on_vm(**kw):
        captured.update(kw)
        assert kw["verify_worker"] is not None
        kw["verify_worker"]("ubuntu@1.2.3.4", None, 30)

    exec_calls = []
    monkeypatch.setattr(aws, "run_on_provisioned_vm", fake_run_on_vm)
    monkeypatch.setattr(aws, "ssh_exec", lambda *a, **k: exec_calls.append((a, k)))
    aws.run(app, work, [], {}, outputs_dir="out")
    assert captured["mode"] == "native"
    assert len(exec_calls) == 1
    assert "/opt/py/bin/python -I -c 'import runplz, math'" in exec_calls[0][0][1]
