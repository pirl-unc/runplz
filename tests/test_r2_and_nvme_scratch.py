"""Tests for R2/custom S3 endpoints, credential forwarding, and local_nvme_gb (#266)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import (
    App,
    AwsConfig,
    CloudflareConfig,
    ColabConfig,
    GcpConfig,
    Image,
    SlurmConfig,
    storage,
)
from runplz.backends import aws as aws_backend
from runplz.backends import cloudflare as cf_backend
from runplz.backends import colab as colab_backend
from runplz.backends import gcp as gcp_backend
from runplz.backends import local as local_backend
from runplz.backends import modal as modal_backend
from runplz.backends import slurm as slurm_backend
from runplz.backends import ssh_common
from runplz.storage.errors import StorageConfigError, StoragePermissionError
from runplz.storage.object_store import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    b2_profile,
    clear_metadata_credential_cache,
    gcs_profile,
    r2_profile,
    s3_profile,
)
from runplz.storage.runtime import (
    build_bootstrap_env,
    function_local_nvme_gb,
    resolve_dispatch_secrets,
    resolve_object_store_endpoint,
)


def _make_script(tmp_path: Path) -> Path:
    script = tmp_path / "job.py"
    script.write_text("# dummy\n", encoding="utf-8")
    return script


# ---------------------------------------------------------------------------
# Pillar B1: R2 / custom S3 endpoint_url & env fallbacks
# ---------------------------------------------------------------------------


def test_profile_builders_support_endpoint_url_alias_and_r2_without_account_id():
    p_r2 = r2_profile("r2-ep", endpoint_url="https://acct99.r2.cloudflarestorage.com/")
    assert p_r2.endpoint == "https://acct99.r2.cloudflarestorage.com"
    assert p_r2.account_id == "acct99"
    assert p_r2.addressing_style == "path"
    assert p_r2.region == "auto"

    p_r2_custom = r2_profile("r2-custom", endpoint_url="https://r2-proxy.internal:8443")
    assert p_r2_custom.endpoint == "https://r2-proxy.internal:8443"
    assert p_r2_custom.account_id is None

    p_s3_custom = s3_profile("minio", endpoint_url="http://127.0.0.1:9000/")
    assert p_s3_custom.endpoint == "http://127.0.0.1:9000"
    assert p_s3_custom.addressing_style == "path"

    p_s3_default = s3_profile("aws-std")
    assert p_s3_default.endpoint is None
    assert p_s3_default.addressing_style == "virtual"

    p_b2 = b2_profile("b2-ep", region="us-west-004", endpoint_url="https://b2.example.com/")
    assert p_b2.endpoint == "https://b2.example.com"

    p_gs = gcs_profile("gs-ep", endpoint_url="https://fake-gcs.example.com/")
    assert p_gs.endpoint == "https://fake-gcs.example.com"

    with pytest.raises(StorageConfigError, match="account_id.*endpoint_url"):
        r2_profile("bad-r2")
    with pytest.raises(StorageConfigError, match="conflicting"):
        s3_profile("conflict", endpoint="https://a.example", endpoint_url="https://b.example")
    with pytest.raises(StorageConfigError, match="http\\(s\\)://"):
        s3_profile("bad-url", endpoint_url="ftp://not-http.example")
    with pytest.raises(StorageConfigError, match="non-empty URL"):
        s3_profile("empty-ep", endpoint="   ")
    with pytest.raises(StorageConfigError, match="non-empty URL"):
        s3_profile("empty-ep-url", endpoint_url="")


def test_s3_and_r2_env_endpoint_fallbacks(monkeypatch):
    seen_urls: list[str] = []

    def fake_transport(method, url, headers, body, timeout):
        seen_urls.append(url)
        assert "AWS4-HMAC-SHA256" in headers.get("Authorization", "")
        return HttpResponse(status=200, headers={"content-length": "5"}, body=b"hello")

    # 1) r2:// via R2_ENDPOINT_URL
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://custom-r2.example.com/")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("R2_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-ak")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-sk")
    r2_prov = S3CompatibleProvider(name="r2", schemes=("r2",), transport=fake_transport)
    with r2_prov.open_read(storage.ref("r2://cohort/file.bin")) as fh:
        data = fh.read()
    assert data == b"hello"
    assert seen_urls[-1] == "https://custom-r2.example.com/cohort/file.bin"

    # 2) r2:// via R2_ACCOUNT_ID fallback
    monkeypatch.delenv("R2_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("R2_ACCOUNT_ID", "acct-from-r2-env")
    with r2_prov.open_read(storage.ref("r2://cohort/file2.bin")) as fh:
        assert fh.read() == b"hello"
    assert seen_urls[-1] == "https://acct-from-r2-env.r2.cloudflarestorage.com/cohort/file2.bin"

    # 3) r2:// with no endpoint or account ID fails clearly
    monkeypatch.delenv("R2_ACCOUNT_ID", raising=False)
    with pytest.raises(StorageConfigError, match="R2_ENDPOINT_URL"):
        r2_prov.open_read(storage.ref("r2://cohort/missing.bin"))

    # 4) s3:// via AWS_ENDPOINT_URL_S3 and AWS_ENDPOINT_URL (path-style)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-sk")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://s3-compat.example.com/")
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    s3_prov = S3CompatibleProvider(name="s3", schemes=("s3",), transport=fake_transport)
    with s3_prov.open_read(storage.ref("s3://my-bucket/path/obj.txt")) as fh:
        assert fh.read() == b"hello"
    assert seen_urls[-1] == "https://s3-compat.example.com/my-bucket/path/obj.txt"

    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://s3-specific.example.com")
    with s3_prov.open_read(storage.ref("s3://my-bucket/path/obj2.txt")) as fh:
        assert fh.read() == b"hello"
    assert seen_urls[-1] == "https://s3-specific.example.com/my-bucket/path/obj2.txt"


def test_storage_ref_volume_output_inline_endpoint_url(monkeypatch):
    r_ref = storage.ref("r2://my-bkt/in.dat", endpoint_url="https://abc.r2.cloudflarestorage.com")
    assert r_ref.profile is not None and r_ref.profile.startswith("auto-r2-")
    prof = storage.get_profile(r_ref.profile)
    assert prof.endpoint == "https://abc.r2.cloudflarestorage.com"
    assert prof.account_id == "abc"

    vol = storage.volume("s3://my-bkt/data", endpoint_url="https://s3.custom.example")
    assert vol.source.profile is not None
    assert storage.get_profile(vol.source.profile).endpoint == "https://s3.custom.example"

    out_b2 = storage.output("b2://my-bkt/out", endpoint_url="https://b2.custom.example")
    assert out_b2.target.profile is not None
    assert storage.get_profile(out_b2.target.profile).endpoint == "https://b2.custom.example"

    out_gs = storage.output("gs://my-bkt/out", endpoint_url="https://gcs.custom.example")
    assert out_gs.target.profile is not None
    assert storage.get_profile(out_gs.target.profile).endpoint == "https://gcs.custom.example"

    # Propagates via RUNPLZ_STORAGE_PROFILES into worker bootstrap env.
    env = build_bootstrap_env(
        script_path="/workspace/job.py",
        function_name="fn",
        args=[r_ref],
        kwargs={},
        out_path="/out",
        outputs=(out_b2,),
    )
    profiles_payload = json.loads(env["RUNPLZ_STORAGE_PROFILES"])
    assert any(p["endpoint"] == "https://abc.r2.cloudflarestorage.com" for p in profiles_payload)

    with pytest.raises(StorageConfigError, match="not both"):
        storage.ref("r2://b/k", profile="p", endpoint_url="https://x.example")
    with pytest.raises(StorageConfigError, match="Cannot override"):
        storage.ref(r_ref, endpoint_url="https://other.example")
    with pytest.raises(StorageConfigError, match="only supported for object-store"):
        storage.ref("/tmp/local-file", endpoint_url="https://x.example")
    with pytest.raises(StorageConfigError, match="non-empty"):
        storage.ref("r2://b/k", endpoint_url="  ")


def test_resolve_object_store_endpoint_shared_helper():
    prof = r2_profile("p1", endpoint_url="https://explicit.example.com/")
    assert resolve_object_store_endpoint("r2", prof, environ={}) == "https://explicit.example.com"
    assert (
        resolve_object_store_endpoint(
            "r2", None, environ={"R2_ENDPOINT_URL": "https://env-r2.example/"}
        )
        == "https://env-r2.example"
    )
    assert (
        resolve_object_store_endpoint("r2", None, account_id="acctA", environ={})
        == "https://acctA.r2.cloudflarestorage.com"
    )
    assert (
        resolve_object_store_endpoint("r2", None, environ={"R2_ACCOUNT_ID": "acctB"})
        == "https://acctB.r2.cloudflarestorage.com"
    )
    assert resolve_object_store_endpoint("r2", None, environ={}) is None
    assert (
        resolve_object_store_endpoint(
            "s3", None, environ={"AWS_ENDPOINT_URL": "https://minio.local"}
        )
        == "https://minio.local"
    )
    assert (
        resolve_object_store_endpoint("b2", None, environ={"B2_REGION": "us-west-004"})
        == "https://s3.us-west-004.backblazeb2.com"
    )
    assert resolve_object_store_endpoint("b2", None, environ={}) is None
    assert resolve_object_store_endpoint("gs", None, environ={}) is None


# ---------------------------------------------------------------------------
# Pillar B2: GCS ADC pure-stdlib refresh & safe automatic credential forwarding
# ---------------------------------------------------------------------------


def test_gcs_adc_authorized_user_refresh_inline_and_file(tmp_path: Path, monkeypatch):
    clear_metadata_credential_cache()
    monkeypatch.delenv("GCS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    adc_payload = {
        "type": "authorized_user",
        "client_id": "cid-1",
        "client_secret": "csec-1",
        "refresh_token": "rtok-1",
    }
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", json.dumps(adc_payload))

    token_calls = 0

    def fake_meta(method, url, headers, body, timeout):
        nonlocal token_calls
        if "oauth2.googleapis.com/token" in url:
            token_calls += 1
            return HttpResponse(
                status=200,
                headers={},
                body=json.dumps({"access_token": "adc-bearer-123", "expires_in": 3600}).encode(),
            )
        return HttpResponse(status=404, headers={}, body=b"")

    def fake_gcs(method, url, headers, body, timeout):
        assert headers.get("Authorization") == "Bearer adc-bearer-123"
        return HttpResponse(status=200, headers={}, body=b"gcs-data")

    prov = GCSProvider(transport=fake_gcs, metadata_transport=fake_meta)
    with prov.open_read(storage.ref("gs://my-bucket/obj.bin")) as fh:
        assert fh.read() == b"gcs-data"
    # Second call hits cache, does not re-exchange refresh token.
    with prov.open_read(storage.ref("gs://my-bucket/obj.bin")) as fh:
        assert fh.read() == b"gcs-data"
    assert token_calls == 1

    # Also works via GOOGLE_APPLICATION_CREDENTIALS file path.
    clear_metadata_credential_cache()
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", raising=False)
    adc_file = tmp_path / "adc.json"
    adc_file.write_text(json.dumps(adc_payload), encoding="utf-8")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc_file))
    with prov.open_read(storage.ref("gs://my-bucket/obj2.bin")) as fh:
        assert fh.read() == b"gcs-data"
    assert token_calls == 2

    # Non-200 OAuth response fails cleanly with StoragePermissionError.
    clear_metadata_credential_cache()
    bad_prov = GCSProvider(
        transport=fake_gcs,
        metadata_transport=lambda *a: HttpResponse(status=400, headers={}, body=b"bad"),
    )
    with pytest.raises(StoragePermissionError, match="Google ADC"):
        bad_prov.open_read(storage.ref("gs://my-bucket/obj3.bin"))

    # Malformed ADC JSON does not crash — falls through to StoragePermissionError.
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", "{not-json")
    with pytest.raises(StoragePermissionError):
        bad_prov.open_read(storage.ref("gs://my-bucket/obj4.bin"))


def test_resolve_dispatch_secrets_auto_forwards_without_leaking_or_failing_missing(tmp_path: Path):
    app = App("auto-sec")
    img = Image.from_registry("python:3.12-slim")

    anon_prof = storage.profile("pub-s3", "s3", anonymous=True, register=True, replace=True)
    https_prof = storage.profile(
        "authed-https", "https", auth_header_env="MIRROR_TOKEN", register=True, replace=True
    )

    adc_file = tmp_path / "adc.json"
    adc_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
            }
        ),
        encoding="utf-8",
    )

    @app.function(
        image=img,
        secrets=("EXPLICIT_TOK",),
        volumes={
            "/r2": storage.volume("r2://bkt/in"),
            "/pub": storage.volume(storage.ref("s3://pub-bkt/in", profile=anon_prof.name)),
            "/web": storage.volume(
                storage.ref("https://example.org/file.bin", profile=https_prof.name)
            ),
        },
        outputs=[
            storage.output("gs://my-gcs/out", name="gcs"),
            storage.output("b2://my-b2/out", name="b2"),
        ],
    )
    def fn(extra_ref):
        return extra_ref

    env = {
        "EXPLICIT_TOK": "exp-val",
        "R2_ACCESS_KEY_ID": "r2-ak",
        "R2_SECRET_ACCESS_KEY": "r2-sk",
        "R2_SESSION_TOKEN": "r2-tok",
        "B2_ACCESS_KEY_ID": "b2-ak",
        "B2_SECRET_ACCESS_KEY": "b2-sk",
        "GOOGLE_APPLICATION_CREDENTIALS": str(adc_file),
        "MIRROR_TOKEN": "m-tok",
        # Even though AWS_* is set, /pub is anonymous so s3:// shouldn't pull AWS_*
        # unless referenced by non-anonymous RPC ref below.
        "AWS_ACCESS_KEY_ID": "aws-ak",
        "AWS_SECRET_ACCESS_KEY": "aws-sk",
    }
    names, resolved = resolve_dispatch_secrets(fn, environ=env)
    assert set(names) == {
        "EXPLICIT_TOK",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_SESSION_TOKEN",
        "B2_ACCESS_KEY_ID",
        "B2_SECRET_ACCESS_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS_JSON",
        "MIRROR_TOKEN",
    }
    # Compact single-line JSON (safe for Docker --env-file!).
    assert "\n" not in resolved["GOOGLE_APPLICATION_CREDENTIALS_JSON"]
    assert "AWS_ACCESS_KEY_ID" not in resolved

    # Non-anonymous s3:// StorageRef passed via RPC arg triggers AWS_* forwarding!
    names2, resolved2 = resolve_dispatch_secrets(
        fn, args=[storage.ref("s3://priv-bkt/x")], environ=env
    )
    assert "AWS_ACCESS_KEY_ID" in names2 and resolved2["AWS_SECRET_ACCESS_KEY"] == "aws-sk"

    # Missing ambient storage creds do NOT fail (allows EC2/GCE IAM metadata),
    # while missing explicit secrets DO fail fast.
    names3, resolved3 = resolve_dispatch_secrets(fn, environ={"EXPLICIT_TOK": "exp-val"})
    assert names3 == ("EXPLICIT_TOK",) and resolved3 == {"EXPLICIT_TOK": "exp-val"}

    with pytest.raises(ValueError, match="missing required secret.*EXPLICIT_TOK"):
        resolve_dispatch_secrets(fn, environ={})


def test_build_bootstrap_env_forwards_non_secret_endpoints_only(monkeypatch):
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://acct.r2.cloudflarestorage.com")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://minio.local:9000")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "NEVER-IN-BOOTSTRAP-ENV")

    env = build_bootstrap_env(
        script_path="/workspace/job.py",
        function_name="fn",
        args=[storage.ref("r2://b/in")],
        kwargs={"dest": storage.ref("s3://b/out")},
        out_path="/out",
        scratch_path="/scratch",
    )
    assert env["RUNPLZ_SCRATCH"] == "/scratch"
    assert env["R2_ENDPOINT_URL"] == "https://acct.r2.cloudflarestorage.com"
    assert env["AWS_ENDPOINT_URL"] == "https://minio.local:9000"
    assert env["AWS_REGION"] == "us-west-2"
    assert "R2_SECRET_ACCESS_KEY" not in env


# ---------------------------------------------------------------------------
# Pillar A: local_nvme_gb / RUNPLZ_SCRATCH across all 9 backends + bootstrap
# ---------------------------------------------------------------------------


def test_function_local_nvme_gb_validation_and_with_options(tmp_path: Path):
    app = App("nvme-val")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, local_nvme_gb=375)
    def stage():
        return None

    assert stage.local_nvme_gb == 375.0
    assert function_local_nvme_gb(stage) == 375.0
    assert function_local_nvme_gb(mock.Mock()) is None

    cloned = stage.with_options(local_nvme_gb=750)
    assert cloned.local_nvme_gb == 750.0
    assert stage.local_nvme_gb == 375.0

    for bad in (0, -5, True, "100"):
        with pytest.raises(ValueError, match="local_nvme_gb must be > 0"):

            @app.function(image=img, local_nvme_gb=bad)  # type: ignore[arg-type]
            def bad_fn():
                return None


def test_bootstrap_creates_runplz_scratch_directory(tmp_path: Path, monkeypatch):
    from runplz import bootstrap

    script = tmp_path / "scratch_job.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('scratch-test')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim'), local_nvme_gb=10)\n"
        "def run_fn():\n"
        "    p = Path(os.environ['RUNPLZ_SCRATCH'])\n"
        "    assert p.is_dir()\n"
        "    (p / 'tmp.dat').write_text('fast-io')\n"
        "    return str(p)\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    scratch_dir = tmp_path / "nested" / "scratch-dir"
    assert not scratch_dir.exists()

    monkeypatch.setenv("RUNPLZ_SCRIPT", str(script))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "run_fn")
    monkeypatch.setenv("RUNPLZ_OUT", str(out_dir))
    monkeypatch.setenv("RUNPLZ_SCRATCH", str(scratch_dir))
    monkeypatch.setenv("RUNPLZ_ARGS", "[]")
    monkeypatch.setenv("RUNPLZ_KWARGS", "{}")
    bootstrap.main()
    assert (scratch_dir / "tmp.dat").read_text(encoding="utf-8") == "fast-io"


def test_gcp_and_aws_nvme_provisioning():
    app = App("cloud-nvme")
    img = Image.from_registry("python:3.12-slim")

    @app.function(image=img, gpu="L4", local_nvme_gb=500, min_disk=100)
    def gpu_nvme():
        pass

    assert gcp_backend.local_ssd_count_for(100) == 1
    assert gcp_backend.local_ssd_count_for(375) == 1
    assert gcp_backend.local_ssd_count_for(376) == 2
    assert gcp_backend.local_ssd_count_for(3001) == 16
    assert gcp_backend.local_ssd_count_for(6001) == 24
    with pytest.raises(ValueError, match="exceeds GCE"):
        gcp_backend.local_ssd_count_for(9001)

    gcp_cfg = GcpConfig(project="my-proj", zone="us-east1-c")
    gcp_cmd = gcp_backend.build_create_command(
        gcp_cfg, gpu_nvme, name="inst-1", machine_type="g2-standard-4", accelerator=None
    )
    assert gcp_cmd.count("--local-ssd=interface=NVME") == 2

    aws_cfg = AwsConfig(region="us-east-1", key_name="my-key")
    aws_cmd = aws_backend.build_run_instances_command(
        aws_cfg,
        gpu_nvme,
        name="ec2-1",
        instance_type="g5.xlarge",
        ami="ami-12345678",
        root_device="/dev/sda1",
    )
    bdm = aws_cmd[aws_cmd.index("--block-device-mappings") + 1]
    assert '"VolumeSize":600' in bdm


def test_ssh_common_nvme_scratch_script_syntax_and_dispatch(tmp_path: Path, monkeypatch):
    # Verify real bash syntax on the NVMe setup script.
    nvme_script = ssh_common._render_nvme_scratch_setup_script()
    chk = subprocess.run(["bash", "-n"], input=nvme_script, text=True, capture_output=True)
    assert chk.returncode == 0, chk.stderr

    # Verify prepare_local_nvme_scratch consumes ssh_capture's real str return value.
    monkeypatch.setattr(ssh_common, "_record_remote_event", lambda *a, **kw: None)
    monkeypatch.setattr(
        ssh_common.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0, stdout="setup ok\n/mnt/runplz-scratch\n", stderr=""
        ),
    )
    assert ssh_common.prepare_local_nvme_scratch("box-1") == "/mnt/runplz-scratch"

    # Also verify direct ssh_capture patching with a str return.
    monkeypatch.setattr(
        ssh_common,
        "ssh_capture",
        lambda target, cmd, ssh_opts=None: "/mnt/runplz-scratch\n",
    )
    assert ssh_common.prepare_local_nvme_scratch("box-1") == "/mnt/runplz-scratch"

    # Verify _shell_bootstrap_exports includes RUNPLZ_SCRATCH when passed.
    app = App("ssh-nvme")

    @app.function(image=Image.from_registry("python:3.12-slim"), local_nvme_gb=200)
    def fn():
        pass

    exports = ssh_common._shell_bootstrap_exports(
        function=fn,
        args=[],
        kwargs={},
        remote_run=None,
        scratch_path="/mnt/runplz-scratch",
    )
    assert "export RUNPLZ_SCRATCH=/mnt/runplz-scratch;" in exports


def test_slurm_nvme_scratch_directives_runtimes_and_secret_redaction(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("slurm-nvme")
    img = Image.from_registry("python:3.12-slim")

    @app.function(
        image=img,
        gpu="L40S",
        min_cpu=8,
        min_memory=64,
        local_nvme_gb=200,
        outputs=storage.output(
            "r2://my-bucket/out", endpoint_url="https://acct.r2.cloudflarestorage.com"
        ),
    )
    def align():
        pass

    align.module_file = str(script)

    # SlurmConfig.scratch_directive validation
    with pytest.raises(ValueError, match="SlurmConfig.scratch_directive"):
        SlurmConfig(scratch_directive="invalid")

    # 1) default scratch_directive="tmp" + apptainer
    s_tmp = slurm_backend.render_sbatch_script(
        job_name="runplz-align",
        run_dir="/scratch/run1",
        repo_dir="/scratch/run1/repo",
        out_dir="/scratch/run1/out",
        log_path="/scratch/run1/slurm.log",
        script_rel="job.py",
        function=align,
        config=SlurmConfig(runtime="apptainer", scratch_directive="tmp"),
        env={},
    )
    assert s_tmp.index("#SBATCH --tmp=204800M") < s_tmp.index("set -euo pipefail")
    assert "#SBATCH --gres=gpu:l40s:1" in s_tmp
    assert "export RUNPLZ_SCRATCH=/scratch" in s_tmp
    assert '--bind "$_RUNPLZ_SCRATCH_HOST:/scratch"' in s_tmp
    assert (
        subprocess.run(["bash", "-n"], input=s_tmp, text=True, capture_output=True).returncode == 0
    )

    # 2) scratch_directive="gres" combines GPU + tmp into ONE --gres line!
    s_gres = slurm_backend.render_sbatch_script(
        job_name="runplz-align",
        run_dir="/scratch/run1",
        repo_dir="/scratch/run1/repo",
        out_dir="/scratch/run1/out",
        log_path="/scratch/run1/slurm.log",
        script_rel="job.py",
        function=align,
        config=SlurmConfig(runtime="docker", scratch_directive="gres"),
        env={},
    )
    assert s_gres.count("#SBATCH --gres=") == 1
    assert "#SBATCH --gres=gpu:l40s:1,tmp:200G" in s_gres
    assert '-v "$_RUNPLZ_SCRATCH_HOST:/scratch"' in s_gres
    assert (
        subprocess.run(["bash", "-n"], input=s_gres, text=True, capture_output=True).returncode == 0
    )

    # 3) scratch_directive="none" + host runtime
    s_host = slurm_backend.render_sbatch_script(
        job_name="runplz-align",
        run_dir="/scratch/run1",
        repo_dir="/scratch/run1/repo",
        out_dir="/scratch/run1/out",
        log_path="/scratch/run1/slurm.log",
        script_rel="job.py",
        function=align,
        config=SlurmConfig(runtime="host", scratch_directive="none"),
        env={},
    )
    assert "--tmp=" not in s_host
    assert 'export RUNPLZ_SCRATCH="$_RUNPLZ_SCRATCH_HOST"' in s_host
    assert (
        subprocess.run(["bash", "-n"], input=s_host, text=True, capture_output=True).returncode == 0
    )

    # 4) Auto-forwarded R2 secrets never leak into sbatch script or run.json!
    secret_val = "r2-super-secret-slurm-999"
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-ak-slurm")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", secret_val)
    app_dry = App("slurm-r2-dry", slurm_config=SlurmConfig(dry_run=True, runtime="host"))
    app_dry.repo_root = tmp_path
    captured_out = []
    monkeypatch.setattr(
        "builtins.print", lambda *a, **kw: captured_out.append(" ".join(map(str, a)))
    )
    slurm_backend.run(app_dry, align, [], {})
    rendered_dry = "\n".join(captured_out)
    assert secret_val not in rendered_dry
    assert "_RUNPLZ_SECRETS_FILE=" in rendered_dry


def test_local_modal_colab_cloudflare_nvme_and_r2_auto_forwarding(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    img = Image.from_registry("python:3.12-slim")
    r2_secret = "r2-auto-secret-xyz"
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://acct42.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-ak-42")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", r2_secret)

    # --- Local Docker ---
    app_loc = App("loc-nvme")
    app_loc.repo_root = tmp_path

    @app_loc.function(
        image=img,
        local_nvme_gb=50,
        outputs=storage.output("r2://bkt/out"),
    )
    def loc_fn():
        pass

    loc_fn.module_file = str(script)
    seen_loc: list[tuple[list[str], dict | None]] = []

    def fake_loc_run(cmd, **kw):
        seen_loc.append((list(cmd), kw.get("env")))
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="sha256:" + "a" * 64)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.object(local_backend.subprocess, "run", side_effect=fake_loc_run),
        mock.patch.object(local_backend, "_nvidia_available", return_value=False),
    ):
        local_backend.run(app_loc, loc_fn, [], {}, build=False, outputs_dir="out")

    docker_cmd, child_env = [x for x in seen_loc if x[0][:2] == ["docker", "run"]][0]
    assert any(a.endswith(":/scratch:rw") for a in docker_cmd)
    assert "RUNPLZ_SCRATCH=/scratch" in docker_cmd
    assert "R2_ENDPOINT_URL=https://acct42.r2.cloudflarestorage.com" in docker_cmd
    assert r2_secret not in " ".join(docker_cmd)
    assert child_env is not None and child_env["R2_SECRET_ACCESS_KEY"] == r2_secret
    # Temp host scratch dir was cleaned up in finally!
    scratch_mount = [a for a in docker_cmd if a.endswith(":/scratch:rw")][0]
    assert not Path(scratch_mount.split(":", 1)[0]).exists()

    # --- Modal ---
    modal_vols, _, _, _ = modal_backend._prepare_modal_volumes(
        {"/data": storage.volume("r2://bkt/prefix", mode="mount")}, fn_name="mfn"
    )
    assert modal_vols["/data"]["endpoint"] == "https://acct42.r2.cloudflarestorage.com"

    # --- Colab ---
    colab_mounts, _ = colab_backend.build_colab_mount_specs(
        storage.resolve_volumes("colab", {"/data": storage.volume("r2://bkt/p", mode="mount")}),
        ColabConfig(),
    )
    assert colab_mounts[0]["endpoint"] == "https://acct42.r2.cloudflarestorage.com"

    # --- Cloudflare ---
    cf_app = App("cf-nvme", cloudflare_config=CloudflareConfig(dry_run=True))
    cf_app.repo_root = tmp_path

    @cf_app.function(image=img, local_nvme_gb=12)
    def cf_ok():
        pass

    @cf_app.function(image=img, local_nvme_gb=25)
    def cf_too_big():
        pass

    assert cf_backend.select_instance_type(cf_ok, CloudflareConfig()) == "standard-2"
    with pytest.raises(ValueError, match="local_nvme_gb=25.*exceeds"):
        cf_backend.select_instance_type(cf_too_big, CloudflareConfig())

    _, cf_fuse, _, _, _ = cf_backend._prepare_cloudflare_volumes(
        {"/data": storage.volume("r2://bkt/p", mode="mount")},
        fn_name="cf_ok",
        config=CloudflareConfig(),
        account_id=None,
    )
    assert cf_fuse[0]["endpoint"] == "https://acct42.r2.cloudflarestorage.com"


def test_ssh_dispatch_and_modal_run_wire_nvme_and_adc_secrets(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    img = Image.from_registry("python:3.12-slim")

    # --- ssh_common.dispatch_to_target wires prepare_local_nvme_scratch + /scratch mount ---
    app_ssh = App("ssh-nvme-dispatch")
    app_ssh.repo_root = tmp_path

    @app_ssh.function(image=img, local_nvme_gb=375)
    def ssh_fn():
        pass

    ssh_fn.module_file = str(script)
    captured_docker: dict = {}

    monkeypatch.setattr(ssh_common, "prepare_remote_run", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "ensure_remote_rsync", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "rsync_up", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "check_preconditions", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "ensure_docker", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "remote_has_nvidia", lambda *a, **kw: False)
    monkeypatch.setattr(ssh_common, "build_image", lambda *a, **kw: None)
    monkeypatch.setattr(
        ssh_common,
        "prepare_local_nvme_scratch",
        lambda *a, **kw: "/mnt/runplz-scratch",
    )

    def fake_run_container(**kw):
        captured_docker.update(kw)

    monkeypatch.setattr(ssh_common, "run_container_detached", fake_run_container)
    monkeypatch.setattr(ssh_common, "stream_and_wait", lambda *a, **kw: 0)
    monkeypatch.setattr(ssh_common, "rsync_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        ssh_common.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    monkeypatch.setattr(ssh_common, "_record_remote_event", lambda *a, **kw: None)
    monkeypatch.setattr(ssh_common, "write_local_ssh_options", lambda *a, **kw: None)

    ssh_common.dispatch_to_target(
        app=app_ssh, function=ssh_fn, args=[], kwargs={}, target="gpu-box", backend="gcp"
    )
    assert "/mnt/runplz-scratch:/scratch:rw" in captured_docker["bind_mounts"]
    assert captured_docker["scratch_path"] == "/scratch"

    # --- modal.run forwards GOOGLE_APPLICATION_CREDENTIALS_JSON without writing literals ---
    adc_file = tmp_path / "modal-adc.json"
    adc_secret = "refresh-secret-modal-777"
    adc_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "cid-m",
                "client_secret": "csec-m",
                "refresh_token": adc_secret,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("GCS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc_file))

    app_modal = App("modal-nvme-adc")
    app_modal.repo_root = tmp_path

    @app_modal.function(
        image=img,
        local_nvme_gb=100,
        outputs=storage.output("gs://my-gcs-bkt/out"),
    )
    def modal_fn():
        pass

    modal_fn.module_file = str(script)
    seen_modal: list[tuple[list[str], dict | None, str]] = []

    def fake_modal_run(cmd, **kw):
        entry_path = Path(cmd[-1].split("::", 1)[0])
        entry_text = entry_path.read_text(encoding="utf-8")
        seen_modal.append((list(cmd), kw.get("env"), entry_text))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch.dict("sys.modules", {"modal": SimpleNamespace()}),
        mock.patch.object(modal_backend.subprocess, "run", side_effect=fake_modal_run),
        mock.patch.object(modal_backend, "_extract_tar", lambda *a, **kw: None),
    ):
        modal_backend.run(app_modal, modal_fn, [], {}, outputs_dir="out")

    _, modal_env, entry_text = seen_modal[0]
    assert "RUNPLZ_SCRATCH" in entry_text and "/tmp/runplz-scratch" in entry_text
    assert "GOOGLE_APPLICATION_CREDENTIALS_JSON" in entry_text
    assert adc_secret not in entry_text
    assert modal_env is not None and adc_secret in modal_env["GOOGLE_APPLICATION_CREDENTIALS_JSON"]
