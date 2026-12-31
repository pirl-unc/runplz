"""GCE placement, image selection and regional Local SSD admission."""

import time
from dataclasses import replace

import pytest

from runplz import App, FlexStart, GcpConfig, Image, quota, readiness
from runplz.backends import gcp

BASE = GcpConfig(project="demo", zone="us-east1-b", boot_disk_gb=100)
FLEX = FlexStart(90, 1200)
SSD = "PREEMPTIBLE_LOCAL_SSD_GB"
FAMILY = "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/G4"
PROJECT = "ubuntu-os-accelerator-images"
IMAGE = "ubuntu-accelerator-2404-amd64-with-nvidia-595"


def job(cfg, gpu="G4", **kw):
    app = App("test", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"), gpu=gpu, **kw)
    def work():
        pass

    return work


def snapshot():
    return dict(
        provider="gcp",
        project=BASE.project,
        region="us-east1",
        schema_version=1,
        observed_at=time.time(),
        global_quotas={},
        regional_quotas={
            name: dict(limit=10000, usage=0)
            for name in [
                "INSTANCES",
                "HDB_TOTAL_GB",
                "SSD_TOTAL_GB",
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS",
                "GPU_FAMILY:NVIDIA_RTX_PRO_6000",
                "PREEMPTIBLE_NVIDIA_L4_GPUS",
                "PREEMPTIBLE_NVIDIA_H100_GPUS",
                "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/G2",
                SSD,
                FAMILY,
            ]
        },
    )


def checks(result):
    return {row["metric"]: row for row in result["checks"]}


@pytest.mark.parametrize("options", [dict(spot=True), dict(flex_start=FLEX)])
@pytest.mark.parametrize("count", [1, 2])
def test_attached_scratch_quota(options, count):
    fn = job(replace(BASE, **options), min_gpus=count, local_nvme_gb=1)
    data = snapshot()
    regional = data["regional_quotas"]
    regional[SSD]["limit"] = 0
    c = fn.plan("gcp", quota_snapshot=data)["candidates"][0]
    assert c["quota"]["status"] == "exhausted"
    assert checks(c["quota"])[SSD]["requested"] == count * 1500
    assert checks(c["quota"])[FAMILY]["requested"] == count * 1500
    regional[SSD].update(limit=count * 1500 + 1, usage=1)
    assert quota.assess(c, data)["status"] == "fits"
    regional[FAMILY]["limit"] = 0
    assert quota.assess(c, data)["status"] == "exhausted"
    regional[FAMILY]["limit"] = 10000
    del regional[SSD]
    assert quota.assess(c, data)["status"] == "unknown"


def test_shared_ssd_pool_and_bundled_exemption(tmp_path):
    data = snapshot()
    data["regional_quotas"][SSD]["limit"] = 1500
    first = job(replace(BASE, spot=True), local_nvme_gb=1).plan("gcp")["candidates"][0]
    small = job(replace(BASE, flex_start=FLEX), "L4", local_nvme_gb=1).plan("gcp")["candidates"][0]
    ledger = quota.Reservations(tmp_path / "claims")
    token = ledger.reserve(first, data)["reservation"]
    result = ledger.reserve(small, data)
    assert result["status"] == "exhausted" and checks(result)[SSD]["pending"] == 1500
    assert quota.assess(small, data, pending=[dict(first, region="us-west1")])["status"] == "fits"
    for fn in [
        job(BASE, local_nvme_gb=1),
        job(replace(BASE, spot=True)),
        job(replace(BASE, spot=True), "H100"),
    ]:
        choice = fn.plan("gcp")["candidates"][0]
        assert SSD not in checks(ledger.reserve(choice, data))
    ledger.release(token)
    assert ledger.reserve(small, data)["status"] == "fits"


@pytest.mark.parametrize("spot", [True, False])
def test_unobserved_cloud_quotas(spot):
    choice = job(replace(BASE, spot=spot), local_nvme_gb=1).plan("gcp")["candidates"][0]
    data = snapshot()
    data["regional_quotas"] = {}
    result = quota.assess(choice, data)
    assert result["status"] == "unknown"
    gpu = "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS" if spot else "GPU_FAMILY:NVIDIA_RTX_PRO_6000"
    for name in [gpu, "HDB_TOTAL_GB", FAMILY]:
        assert checks(result)[name]["source"] == "cloud_quotas_unobserved"
    assert "source" not in checks(result)["INSTANCES"]
    data["regional_quotas"] = None
    assert "source" not in checks(quota.assess(choice, data))[gpu]
    data = snapshot()
    data["regional_quotas"]["HDB-TOTAL-GB"] = data["regional_quotas"].pop("HDB_TOTAL_GB")
    assert quota.assess(choice, data)["status"] == "fits"
    assert "source" not in checks(quota.assess(choice, data))[gpu]


def test_driver_floor_in_all_fallbacks():
    cfg = replace(BASE, minimum_driver_major=595, flex_start=FLEX)
    fn = job(cfg, ["G4", "H100", "L4"])
    choices = fn.plan("gcp")["candidates"]
    assert [c["gpu"] for c in choices] == ["G4", "H100", "L4"]
    for c in choices:
        assert c["minimum_driver_major"] == 595
        assert c["image_family"] == IMAGE and c["image_project"] == PROJECT
        args = gcp.build_create_command(
            cfg, fn, name="test", machine_type=c["machine"], accelerator=c["accelerator"]
        )
        assert "--image-project=" + PROJECT in args and "--image-family=" + IMAGE in args
        assert "--project=demo" in args
    cpu = job(replace(cfg, flex_start=None), None).plan("gcp")["candidates"][0]
    assert cpu["minimum_driver_major"] is None
    assert (cpu["image_project"], cpu["image_family"]) == gcp.DEFAULT_CPU_IMAGE
    # Default non-floor GPU placement also uses a live DLVM family (not retired common-cu123-py310)
    l4 = job(BASE, "L4").plan("gcp")["candidates"][0]
    assert l4["minimum_driver_major"] is None
    assert (l4["image_project"], l4["image_family"]) == gcp.DEFAULT_GPU_IMAGE_580


def test_readiness_bound_to_effective_image():
    cfg = replace(
        BASE, minimum_driver_major=595, readiness=readiness.Profile("stack", return_path=True)
    )
    probe = readiness.probe(
        cfg, image_project=PROJECT, image_family=IMAGE, return_path=lambda: True
    )
    checked = replace(cfg, readiness_receipt=probe)
    assert job(checked).plan("gcp")["candidates"][0]["readiness"]["status"] == "ready"
    wrong = replace(checked, image_project="custom", image_family=IMAGE)
    assert job(wrong).plan("gcp")["candidates"][0]["readiness"]["status"] == "mismatch"


def test_driver_floor_validation_and_pins():
    for value in [True, 0, -1, "595", 595.0]:
        with pytest.raises(ValueError, match="minimum_driver_major"):
            replace(BASE, minimum_driver_major=value)
    for bad_img in [
        dict(image_family=""),
        dict(image_project="   "),
        dict(image_family="ubuntu-2404-lts-amd64"),
        dict(image_project="ubuntu-os-cloud"),
    ]:
        with pytest.raises(ValueError, match="image_"):
            replace(BASE, **bad_img)
    cfg = replace(BASE, minimum_driver_major=595)
    older = replace(
        cfg,
        image_project="deeplearning-platform-release",
        image_family="common-cu129-ubuntu-2204-nvidia-580",
    )
    for bad in [older, replace(cfg, minimum_driver_major=610)]:
        assert not job(bad).plan("gcp")["ok"]
        with pytest.raises(ValueError, match="driver"):
            gcp.build_create_command(
                bad, job(bad), name="test", machine_type="g4-standard-48", accelerator=None
            )
    custom = replace(cfg, image_family="my-family", image_project="custom")
    c = job(custom).plan("gcp")["candidates"][0]
    assert c["image_project"] == "custom" and c["image_family"] == "my-family"
    # Pinned DLVM/accelerator image meeting floor or without -nvidia-N suffix is allowed
    ok_pin = replace(
        BASE,
        minimum_driver_major=580,
        image_project="deeplearning-platform-release",
        image_family="common-cu129-ubuntu-2204-nvidia-580",
    )
    assert job(ok_pin, "L4").plan("gcp")["candidates"][0]["image_family"] == ok_pin.image_family
    native = replace(
        cfg,
        use_docker=False,
        native_environment=readiness.NativeEnvironment("baked", "12", "/env/bin/python"),
    )
    args = gcp.build_create_command(
        native, job(native), name="t", machine_type="g4-standard-48", accelerator=None
    )
    assert "--image=baked" in args and "--image-project=" + BASE.project in args
    assert not any(x.startswith("--image-family") for x in args)
    native_shared = replace(native, image_project="shared-images")
    shared_args = gcp.build_create_command(
        native_shared, job(native_shared), name="t", machine_type="g4-standard-48", accelerator=None
    )
    assert "--image=baked" in shared_args and "--image-project=shared-images" in shared_args


@pytest.mark.parametrize(
    "output, exit_code, error",
    [
        ("595.45.04\n610.00\n", 0, None),
        ("595.1\n580.92.2\n", 0, "below required"),
        ("", 0, "No valid"),
        ("driver unavailable", 0, "No valid"),
        ("610.1", 1, "Cannot verify"),
    ],
)
def test_remote_driver_probe(sandbox_bin, output, exit_code, error):
    import shlex

    ssh = sandbox_bin / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        'case "$*" in *"worker nvidia-smi --query-gpu=driver_version"*) ;; *) exit 2;; esac\n'
        f"printf '%s' {shlex.quote(output)}\nexit {exit_code}\n"
    )
    ssh.chmod(0o700)
    if error:
        with pytest.raises(gcp.ProvisioningError, match=error):
            gcp._verify_driver("worker", None, 595, timeout_s=5)
    else:
        gcp._verify_driver("worker", None, 595, timeout_s=5)


def test_quota_shortage_visible_with_incomplete_regional_data(monkeypatch):
    # The real regional CLI response may have a measured zero but no G4
    # or per-family dimensions. Missing dimensions must not mask a shortage.
    import json
    from types import SimpleNamespace

    def read(cmd, **kwargs):
        rows = [{"metric": SSD, "limit": 0, "usage": 0}] if "regions" in cmd else []
        return SimpleNamespace(stdout=json.dumps({"quotas": rows}))

    monkeypatch.setattr(quota.subprocess, "run", read)
    fn = job(replace(BASE, flex_start=FLEX), ["G4", "L4", "A100-40GB"], local_nvme_gb=400)
    choices = fn.plan("gcp", live_quota=True)["candidates"]
    assert [c["local_ssd_gb"] for c in choices] == [1500, 750, 750]
    for c in choices:
        result = c["quota"]
        assert result["status"] == "exhausted"
        assert checks(result)[SSD]["headroom"] == 0
    assert checks(choices[0]["quota"])[FAMILY]["source"] == "cloud_quotas_unobserved"


@pytest.mark.parametrize("minimum, branch", [(550, 580), (580, 580), (581, 595), (595, 595)])
def test_g4_automatic_image_boundaries(minimum, branch):
    cfg = replace(BASE, minimum_driver_major=minimum)
    c = job(cfg).plan("gcp")["candidates"][0]
    assert c["minimum_driver_major"] == max(580, minimum)
    assert c["image_family"].endswith(f"-nvidia-{branch}")
    assert c["image_project"] == (PROJECT if branch == 595 else gcp.DEFAULT_GPU_IMAGE_580[0])


def test_dns_fallback_config_validation_and_registry_host():
    assert replace(BASE, dns_fallback_nameservers=()).dns_fallback_nameservers == ()
    assert replace(
        BASE, dns_fallback_nameservers=["8.8.8.8", "2001:4860:4860::8888"]
    ).dns_fallback_nameservers == ("8.8.8.8", "2001:4860:4860::8888")
    for bad in ("8.8.8.8", (123,), ("not-an-ip",)):
        with pytest.raises(ValueError, match="dns_fallback_nameservers|Invalid DNS"):
            replace(BASE, dns_fallback_nameservers=bad)

    assert gcp._image_registry_host(Image.from_registry("nvcr.io/nvidia/pytorch:24.08")) == (
        "nvcr.io"
    )
    assert (
        gcp._image_registry_host(Image.from_registry("us-east1-docker.pkg.dev/proj/repo/img:v1"))
        == "us-east1-docker.pkg.dev"
    )
    assert gcp._image_registry_host(Image.from_registry("python:3.11")) is None
    assert gcp._image_registry_host(Image.from_registry("pytorch/pytorch:2.4")) is None
    assert gcp._image_registry_host(Image.from_registry("localhost/img:latest")) is None
    assert gcp._image_registry_host(Image.from_registry("bad host.io/img")) is None


def test_dns_fallback_script_real_shell_and_udp_roundtrip(tmp_path):
    """Execute dns_fallback_script against a local UDP fake DNS responder (#355)."""
    import os
    import socket
    import subprocess as sp
    import threading

    # 1. Healthy host (localhost) emits DNS_OK and leaves resolv.conf untouched.
    healthy_conf = tmp_path / "healthy.resolv.conf"
    healthy_conf.write_text("nameserver 169.254.169.254\n")
    r_ok = sp.run(
        [
            "/bin/sh",
            "-c",
            gcp.dns_fallback_script(
                hosts=("localhost",),
                fallback_nameservers=("127.0.0.1",),
                resolv_conf=str(healthy_conf),
            ),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert r_ok.stdout.strip() == "DNS_OK"
    assert healthy_conf.read_text() == "nameserver 169.254.169.254\n"

    # 2. Failing default lookup + working fallback resolver applies resolv.conf atomically.
    # Use a symlink (mimicking systemd-resolved stub-resolv.conf) to prove symlink replacement.
    stub_target = tmp_path / "stub-resolv.conf"
    stub_target.write_text(
        "# systemd stub\n"
        "search c.demo.internal google.internal\n"
        "nameserver 127.0.0.53\n"
        "nameserver 169.254.169.254\n"
    )
    resolv_link = tmp_path / "resolv.conf"
    resolv_link.symlink_to(stub_target)

    # Probe whether OS sandbox permits local UDP loopback; fall back to an in-process
    # UDP socket shim via sitecustomize when running inside a network-sealed sandbox.
    udp_allowed = False
    try:
        probe_s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe_s.bind(("127.0.0.1", 0))
        probe_c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe_c.sendto(b"p", ("127.0.0.1", probe_s.getsockname()[1]))
        probe_s.close()
        probe_c.close()
        udp_allowed = True
    except OSError:
        udp_allowed = False

    env_fb = dict(os.environ)
    port = 5353
    server_thread = None
    if udp_allowed:
        server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        server.bind(("127.0.0.1", 0))
        server.settimeout(5.0)
        port = server.getsockname()[1]

        def respond():
            try:
                data, addr = server.recvfrom(512)
                # Echo txid with QR=1, RD=1, RA=1, qdcount=1, ancount=1.
                reply = data[:2] + b"\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00" + data[12:]
                server.sendto(reply, addr)
            except OSError:
                pass
            finally:
                server.close()

        server_thread = threading.Thread(target=respond, daemon=True)
        server_thread.start()
    else:
        shim_dir = tmp_path / "dns_shim"
        shim_dir.mkdir()
        (shim_dir / "sitecustomize.py").write_text(
            "import socket\n"
            "_orig = socket.socket\n"
            "class _UdpShim(_orig):\n"
            "    def sendto(self, data, addr):\n"
            "        self._last = (data, addr)\n"
            "        return len(data)\n"
            "    def recvfrom(self, n):\n"
            "        data, addr = self._last\n"
            "        hdr = b'\\x81\\x80\\x00\\x01\\x00\\x01\\x00\\x00\\x00\\x00'\n"
            "        return data[:2] + hdr + data[12:], addr\n"
            "socket.socket = _UdpShim\n"
        )
        env_fb["PYTHONPATH"] = str(shim_dir)

    r_fb = sp.run(
        [
            "/bin/sh",
            "-c",
            gcp.dns_fallback_script(
                hosts=("unreachable.invalid",),
                fallback_nameservers=("127.0.0.1",),
                resolv_conf=str(resolv_link),
                probe_port=port,
            ),
        ],
        env=env_fb,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if server_thread is not None:
        server_thread.join(timeout=5)
    assert r_fb.returncode == 0, r_fb.stderr
    assert "DNS_FALLBACK_APPLIED=127.0.0.1" in r_fb.stdout
    assert not resolv_link.is_symlink()
    new_lines = resolv_link.read_text().splitlines()
    assert new_lines == [
        "search c.demo.internal google.internal",
        "nameserver 127.0.0.1",
        "nameserver 169.254.169.254",
    ]
    assert "127.0.0.53" in stub_target.read_text()  # original stub untouched

    # 3. Failing default lookup + unreachable fallback port exits 2 with DNS_UNREACHABLE.
    dead_port = 9
    if udp_allowed:
        closed = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        closed.bind(("127.0.0.1", 0))
        dead_port = closed.getsockname()[1]
        closed.close()

    dead_conf = tmp_path / "dead.resolv.conf"
    dead_conf.write_text("nameserver 169.254.169.254\n")
    r_dead = sp.run(
        [
            "/bin/sh",
            "-c",
            gcp.dns_fallback_script(
                hosts=("unreachable.invalid",),
                fallback_nameservers=("127.0.0.1",),
                resolv_conf=str(dead_conf),
                probe_port=dead_port,
            ),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert r_dead.returncode == 2
    assert "DNS_UNREACHABLE=unreachable.invalid" in r_dead.stdout
    assert dead_conf.read_text() == "nameserver 169.254.169.254\n"

    # 4. Minimal Linux image without python3 still passes via POSIX getent fast-path.
    min_bin = tmp_path / "min_bin"
    min_bin.mkdir()
    getent_stub = min_bin / "getent"
    getent_stub.write_text("#!/bin/sh\nexit 0\n")
    getent_stub.chmod(0o755)
    r_min = sp.run(
        [
            "/bin/sh",
            "-c",
            gcp.dns_fallback_script(
                hosts=("storage.googleapis.com",),
                fallback_nameservers=("8.8.8.8",),
                resolv_conf=str(healthy_conf),
            ),
        ],
        env={"PATH": str(min_bin)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert r_min.returncode == 0 and r_min.stdout.strip() == "DNS_OK"


@pytest.mark.parametrize(
    "stdout, exit_code, expected, error",
    [
        ("DNS_OK\n", 0, "ok", None),
        ("DNS_FALLBACK_APPLIED=8.8.8.8,8.8.4.4\n", 0, "fallback", None),
        ("DNS_UNREACHABLE=storage.googleapis.com\n", 2, None, "Cloud DNS peering"),
        ("unexpected\n", 0, None, "Unexpected DNS probe output"),
        ("", 255, None, "Worker DNS check failed"),
    ],
)
def test_ensure_worker_dns_outcomes(sandbox_bin, capsys, stdout, exit_code, expected, error):
    import shlex

    ssh_bin = sandbox_bin / "ssh"
    ssh_bin.write_text(f"#!/bin/sh\nprintf '%s' {shlex.quote(stdout)}\nexit {exit_code}\n")
    ssh_bin.chmod(0o700)
    if error:
        with pytest.raises(gcp.ProvisioningError, match=error):
            gcp.ensure_worker_dns("worker", None, timeout_s=5)
    else:
        status = gcp.ensure_worker_dns("worker", None, timeout_s=5)
        assert status == expected
        if expected == "fallback":
            assert "configured fallback nameservers (8.8.8.8,8.8.4.4)" in capsys.readouterr().out


def test_ensure_worker_dns_subprocess_error(monkeypatch):
    import subprocess as sp

    monkeypatch.setattr(
        gcp.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(sp.TimeoutExpired("ssh", 5)),
    )
    with pytest.raises(gcp.ProvisioningError, match="Cannot verify DNS"):
        gcp.ensure_worker_dns("worker", None, timeout_s=5)


def test_stalled_dns_falls_back_and_failed_install_keeps_original(tmp_path):
    """A broken default resolver cannot block the fallback or hide a write error."""
    import os
    import subprocess

    config = tmp_path / "worker resolver.conf"
    config.write_text("nameserver 192.0.2.1\n")
    (tmp_path / "sitecustomize.py").write_text(
        """import os, socket, time

def stalled(*args, **kwargs):
    time.sleep(30)

class Reply(socket.socket):
    def sendto(self, data, addr):
        self.query = data
        return len(data)
    def recvfrom(self, n):
        reply = self.query[:2] + bytes.fromhex('81800001000100000000') + self.query[12:]
        return reply, ('127.0.0.1', 53)

def fail_install(src, dest):
    raise PermissionError('read-only resolver')

socket.getaddrinfo = stalled
socket.socket = Reply
os.replace = fail_install
"""
    )
    getent = tmp_path / "getent"
    getent.write_text("#!/bin/sh\necho DNS_OK\nexit 0\n")
    getent.chmod(0o755)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}")
    result = subprocess.run(
        [
            "/bin/sh",
            "-c",
            gcp.dns_fallback_script(
                hosts=("unreachable.invalid",),
                fallback_nameservers=("127.0.0.1",),
                resolv_conf=str(config),
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert result.returncode != 0
    assert "read-only resolver" in result.stderr
    assert "DNS_FALLBACK_APPLIED" not in result.stdout
    assert config.read_text() == "nameserver 192.0.2.1\n"
