"""Opt-in live cloud smoke matrix across compute × storage pairs (#239).

All tests in this module are skipped by default unless ``RUNPLZ_LIVE_SMOKE=1``
and the required target-specific environment variables are set. Never runs
during default ``./test.sh`` or CI without explicit opt-in.

Examples::

    # Validate R2 object-store round-trip + streaming I/O
    RUNPLZ_LIVE_SMOKE=1 RUNPLZ_LIVE_R2_BUCKET=my-bucket CLOUDFLARE_ACCOUNT_ID=... \\
        pytest tests/test_live_cloud_smoke.py -k r2

    # Validate Cloudflare Containers + R2 detached run + selective collect
    RUNPLZ_LIVE_SMOKE=1 RUNPLZ_LIVE_R2_BUCKET=my-bucket CLOUDFLARE_ACCOUNT_ID=... \\
        pytest tests/test_live_cloud_smoke.py -m live_cloudflare
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from runplz import App, CloudflareConfig, Image, runs, storage


def _require_live_env(*vars_needed: str) -> dict[str, str]:
    if os.environ.get("RUNPLZ_LIVE_SMOKE") != "1":
        pytest.skip("Set RUNPLZ_LIVE_SMOKE=1 to run live cloud smoke tests.")
    missing = [v for v in vars_needed if not os.environ.get(v, "").strip()]
    if missing:
        pytest.skip(f"Missing live smoke env var(s): {', '.join(missing)}")
    return {v: os.environ[v].strip() for v in vars_needed}


def test_live_object_store_r2_roundtrip(tmp_path):
    env = _require_live_env(
        "RUNPLZ_LIVE_R2_BUCKET",
        "CLOUDFLARE_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
    )
    prof = storage.profile(
        f"smoke-r2-{uuid.uuid4().hex[:8]}",
        "r2",
        account_id=env["CLOUDFLARE_ACCOUNT_ID"],
        register=True,
    )
    try:
        key = f"runplz-smoke/{uuid.uuid4().hex}/hello.txt"
        ref = storage.ref(f"r2://{env['RUNPLZ_LIVE_R2_BUCKET']}/{key}", profile=prof.name)
        ref.put(b"hello-runplz-r2\n", overwrite=True)
        dest = tmp_path / "hello.txt"
        res = ref.materialize(dest, overwrite=True)
        assert dest.read_bytes() == b"hello-runplz-r2\n"
        assert res.bytes_written == len(b"hello-runplz-r2\n")
    finally:
        storage.unregister_profile(prof.name)


def test_live_object_store_s3_roundtrip(tmp_path):
    env = _require_live_env("RUNPLZ_LIVE_S3_BUCKET")
    key = f"runplz-smoke/{uuid.uuid4().hex}/hello.txt"
    ref = storage.ref(f"s3://{env['RUNPLZ_LIVE_S3_BUCKET']}/{key}")
    ref.put(b"hello-runplz-s3\n", overwrite=True)
    dest = tmp_path / "hello.txt"
    ref.materialize(dest, overwrite=True)
    assert dest.read_bytes() == b"hello-runplz-s3\n"


def test_live_object_store_gcs_roundtrip(tmp_path):
    env = _require_live_env("RUNPLZ_LIVE_GCS_BUCKET")
    key = f"runplz-smoke/{uuid.uuid4().hex}/hello.txt"
    ref = storage.ref(f"gs://{env['RUNPLZ_LIVE_GCS_BUCKET']}/{key}")
    ref.put(b"hello-runplz-gcs\n", overwrite=True)
    dest = tmp_path / "hello.txt"
    ref.materialize(dest, overwrite=True)
    assert dest.read_bytes() == b"hello-runplz-gcs\n"


@pytest.mark.live_cloudflare
def test_live_cloudflare_with_r2_outputs(tmp_path):
    env = _require_live_env("RUNPLZ_LIVE_R2_BUCKET", "CLOUDFLARE_ACCOUNT_ID")
    script = tmp_path / "smoke_cf.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from runplz import App, CloudflareConfig, Image\n"
        "app = App('smoke-cf', cloudflare_config=CloudflareConfig())\n"
        "@app.function(image=Image.from_registry('python:3.12-slim').pip_install('runplz'))\n"
        "def ping():\n"
        "    (Path(os.environ['RUNPLZ_OUT']) / 'ok.txt').write_text('cf-ok\\n')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    app = App(
        "smoke-cf",
        cloudflare_config=CloudflareConfig(account_id=env["CLOUDFLARE_ACCOUNT_ID"]),
    )

    @app.function(
        image=Image.from_registry("python:3.12-slim").pip_install("runplz"),
        volumes={"/out": env["RUNPLZ_LIVE_R2_BUCKET"]},
    )
    def ping():
        pass

    ping.module_file = str(script)
    app.bind("cloudflare", repo_root=tmp_path, outputs_dir="out")
    ping.remote()


@pytest.mark.live_modal
def test_live_modal_with_direct_outputs(tmp_path):
    env = _require_live_env("RUNPLZ_LIVE_MODAL_OUTPUT_URI")
    script = tmp_path / "smoke_modal.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('smoke-modal')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim').pip_install('runplz'))\n"
        "def ping():\n"
        "    (Path(os.environ['RUNPLZ_OUT']) / 'ok.txt').write_text('modal-ok\\n')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    app = App("smoke-modal")

    @app.function(
        image=Image.from_registry("python:3.12-slim").pip_install("runplz"),
        outputs=storage.output(env["RUNPLZ_LIVE_MODAL_OUTPUT_URI"], name="smoke"),
    )
    def ping():
        pass

    ping.module_file = str(script)
    app.bind("modal", repo_root=tmp_path, outputs_dir="out")
    ping.remote()
    assert runs.collect(tmp_path / "out", destination="smoke") == 0
    assert (tmp_path / "out" / "ok.txt").read_text(encoding="utf-8") == "modal-ok\n"


@pytest.mark.live_ssh
def test_live_ssh_selective_collect(tmp_path):
    env = _require_live_env("RUNPLZ_LIVE_SSH_HOST")
    script = tmp_path / "smoke_ssh.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from runplz import App, Image\n"
        "app = App('smoke-ssh')\n"
        "@app.function(image=Image.from_registry('python:3.12-slim').pip_install('runplz'))\n"
        "def ping():\n"
        "    (Path(os.environ['RUNPLZ_OUT']) / 'ok.json').write_text('{\"ok\": true}')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    app = App("smoke-ssh")

    @app.function(image=Image.from_registry("python:3.12-slim").pip_install("runplz"))
    def ping():
        pass

    ping.module_file = str(script)
    app.bind("ssh", host=env["RUNPLZ_LIVE_SSH_HOST"], repo_root=tmp_path, outputs_dir="out")
    ping.remote()
    out_dir = Path(tmp_path / "out")
    assert runs.collect(out_dir, include=("*.json",), dry_run=True) == 0
