"""No worker, network, or provider credentials required."""

import json
import socket
import ssl
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from runplz import App, GcpConfig, Image
from runplz import readiness as r
from runplz.backends import gcp
from runplz.backends import ssh_common as ssh
from runplz.backends.provisioning import ProvisioningError

END = r.Endpoint("https://private.invalid/index", (401,))
PROFILE = r.Profile("stack-v2", (END,), metadata=True)
ENV = r.NativeEnvironment("golden", "100", "/env/bin/python", ("numpy",))
CFG = GcpConfig(
    project="demo",
    zone="us-east1-c",
    subnet="private",
    no_address=True,
    readiness=PROFILE,
    use_docker=False,
    native_environment=ENV,
    boot_disk_gb=100,
)


@pytest.mark.parametrize(
    "failure", [None, "dns", "route", "tls", "http", "metadata", "return_path"]
)
def test_probe(failure):
    with (
        patch("socket.getaddrinfo") as dns,
        patch("socket.create_connection") as route,
        patch("ssl.create_default_context") as tls,
        patch("http.client.HTTPSConnection") as https,
    ):
        if failure == "dns":
            dns.side_effect = socket.gaierror()
        if failure == "route":
            route.side_effect = TimeoutError()
        if failure == "tls":
            tls.return_value.wrap_socket.side_effect = ssl.SSLError()
        conn = https.return_value
        conn.getresponse.return_value.__enter__.return_value.status = (
            500 if failure == "http" else 401
        )

        def meta():
            if failure == "metadata":
                raise PermissionError("private token")
            return True

        receipt = r.probe(CFG, metadata=meta, return_path=lambda: failure != "return_path")
        if failure not in ("dns", "route", "tls"):
            conn.request.assert_called_once_with("HEAD", "/index")
        assert "private" not in json.dumps(asdict(receipt))
        cfg = replace(CFG, readiness_receipt=r.Receipt(**json.loads(json.dumps(asdict(receipt)))))
        report = r.assess(cfg)
        if failure:
            assert report["failed"][0].endswith(failure)
        else:
            assert report["status"] == "ready"
            assert r.assess(cfg, now=receipt.observed_at + 600)["status"] == "stale"
            for key, value in dict(
                zone="us-west1-a",
                subnet="other",
                service_account="other",
                native_environment=replace(ENV, image_id="101"),
                readiness=replace(PROFILE, software="v3"),
            ).items():
                assert r.assess(replace(cfg, **{key: value}))["status"] == "mismatch"


def test_invalid():
    for build in (
        lambda: r.Endpoint("https://user:password@bad"),
        lambda: r.Profile("", ()),
        lambda: replace(ENV, python="sh;ls"),
        lambda: replace(CFG, use_docker=True),
        lambda: replace(CFG, readiness="invalid"),
        lambda: replace(CFG, readiness_receipt=True),
        lambda: r.Receipt("s", 1, (("check", "yes"),)),
        lambda: r.probe(CFG, timeout=0),
    ):
        with pytest.raises(ValueError):
            build()
    with patch.object(r, "probe_endpoint", return_value={}):
        assert r.assess(replace(CFG, readiness_receipt=r.probe(CFG)))["status"] == "missing"


def work(tmp_path, cfg):
    app = App("ready", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"))
    def fn():
        pass

    script = tmp_path / "example.py"
    script.touch()
    fn.module_file = str(script)
    app.bind("gcp", repo_root=tmp_path)
    return fn


@pytest.mark.parametrize("mode", ["missing", "wrong", "imports", "ok"])
def test_dispatch(tmp_path, mode, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg = replace(CFG, readiness=r.Profile("v1"))
    if mode != "missing":
        cfg = replace(cfg, readiness_receipt=r.probe(cfg, return_path=lambda: True))
    fn = work(tmp_path, cfg)
    assert fn.plan("gcp")["ok"] == (mode != "missing")
    assert not fn.plan("gcp", detach=True)["ok"]
    creates = []

    def cli(cmd, **kw):
        if "create" in cmd:
            creates.append(cmd)
            assert "--image=golden" in cmd and "--boot-disk-auto-delete" in cmd
            assert not any(x.startswith("--image-family") for x in cmd)
        elif "disks" in cmd:
            return dict(sourceImageId="101" if mode == "wrong" else "100")
        else:
            token = next(x for x in creates[-1] if x.startswith("--labels=")).split("=")[-1]
            return dict(id="42", name=cmd[4], labels={"runplz": "1", "runplz-launch": token})

    def run(target, cmd, **kw):
        if mode == "imports" and "import runplz" in cmd:
            raise RuntimeError("missing dependency")

    with (
        patch.object(gcp, "run_cli", side_effect=cli),
        patch.object(gcp, "resolve_private_ssh", return_value=("host", None)),
        patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        patch.object(ssh, "wait_until_ssh_reachable"),
        patch.object(ssh, "prepare_remote_run"),
        patch.object(ssh, "rsync_up"),
        patch.object(ssh, "rsync_down"),
        patch.object(ssh, "_record_remote_event"),
        patch.object(ssh, "remote_has_nvidia", return_value=False),
        patch.object(ssh, "ssh_exec", side_effect=run) as cmds,
        patch.object(ssh, "launch_detached_and_wait", return_value=0) as launch,
        patch.object(gcp, "apply_on_finish", return_value=True) as cleanup,
        patch.object(gcp, "instance_state", side_effect=["RUNNING", "DELETED"]),
    ):
        future = fn.spawn(retries=2)
        exc = future.exception(timeout=4)
    if mode == "ok":
        if exc:
            raise exc
        assert "/env/bin/python -m runplz._bootstrap" in launch.call_args.kwargs["wrapped_command"]
    elif mode in ("missing", "wrong"):
        assert isinstance(exc, ProvisioningError)
    else:
        assert exc and not launch.called
    assert cleanup.call_count == len(creates) == int(mode != "missing")
    assert future.attempts == 1
    events = future.events()
    assert events[-1]["readiness"] == ("missing" if mode == "missing" else "ready")
    if mode in ("ok", "imports"):
        assert "setup_seconds" in events[-1]
        assert "import runplz, numpy" in str(cmds.call_args_list)
    assert all(
        s not in str(cmds.call_args_list)
        for s in ("apt-get", "pip install", "torch", "docker pull")
    )
