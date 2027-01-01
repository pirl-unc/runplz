"""Exercise real allocation, dispatch and staging paths with an offline VM."""

import json
import shlex
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runplz import (
    App,
    ContainerLaunchError,
    GcpConfig,
    Image,
    Retries,
    dashboard,
    monitor,
    storage,
    workers,
)
from runplz.backends import gcp, prestage
from runplz.backends import ssh_common as ssh
from runplz.backends.provisioning import CloudCliError
from runplz.storage.types import compute_sha256_bytes
from runplz.storage.volumes import stage_into_container_paths
from runplz.workers import WorkerLost, WorkerReuse


@pytest.fixture
def vm(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    app = App("reuse", gcp_config=GcpConfig(project="fake", zone="us-east1-b", boot_disk_gb=40))
    data = b"payload"
    src = storage.ref("memory://reuse/data")
    src.put(data)
    src = storage.ref(src, digest=compute_sha256_bytes(data))

    @app.function(
        image=Image.from_registry("python"),
        gpu="L4",
        volumes={"/input": storage.volume(src, mode="stage", lifetime="cache")},
    )
    def producer(value=None):
        pass

    (tmp_path / "job.py").touch()
    producer.module_file = str(tmp_path / "job.py")
    app.bind("gcp", group_id="tests", repo_root=tmp_path)
    state = SimpleNamespace(
        app=app,
        fn=producer,
        creates=[],
        calls=[],
        deletes=[],
        stops=[],
        status="RUNNING",
        fail=None,
        now=100,
    )
    monkeypatch.setattr(workers, "time", SimpleNamespace(monotonic=lambda: state.now))

    def cloud(cmd, **kwargs):
        verb = cmd[3]
        if verb == "create":
            state.creates.append(cmd)
            state.status = "RUNNING"
        elif verb == "describe":
            created = next(c for c in state.creates if c[4] == cmd[4])
            launch = next(x for x in created if x.startswith("--labels=")).split("runplz-launch=")[
                1
            ]
            return dict(
                name=cmd[4],
                id=str(len(state.creates)),
                labels={"runplz": "1", "runplz-launch": launch},
            )
        elif verb == "stop":
            state.stops.append(cmd)
        elif verb == "delete":
            state.deletes.append(cmd)
        else:
            pytest.fail(cmd)

    def check(meta):
        if state.status == "foreign":
            raise RuntimeError("identity changed")
        return state.status

    def start(**kw):
        state.calls.append(kw)
        if state.fail:
            raise state.fail
        out = tmp_path / "remote" / kw["remote_run"].run_id
        out.mkdir(parents=True)
        counts = dict(hits=0, misses=0)
        for v in kw["staged_volumes"]:
            stage_into_container_paths(
                [replace(v, target=str(out / "input"))],
                cache_dir=getattr(state, "cache", tmp_path / kw["target"]),
                counts=counts,
            )
            assert (out / "input").read_bytes() == data
            (out / "input").write_bytes(b"isolated")
        (out / "counts").write_text(json.dumps(counts))

    def collect(target, local_out, *, remote_run, **kw):
        meta = local_out / ".runplz"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "run.json").write_text(json.dumps(dict(run_id=remote_run.run_id)))
        if not state.fail:
            (meta / "cache.json").write_text(
                (tmp_path / "remote" / remote_run.run_id / "counts").read_text()
            )
        if kw["metadata_only"]:
            (meta / "publication.json").write_text(
                json.dumps(
                    dict(
                        schema_version=2,
                        run_id=remote_run.run_id,
                        attempt_id="1",
                        compute_status="succeeded",
                        delivery_ok=False,
                        destinations=[
                            dict(
                                name="default",
                                required=True,
                                status="failed",
                                retention="retain",
                                target_uri="gs://out/x",
                            )
                        ],
                    )
                )
            )

    monkeypatch.setattr(gcp, "run_cli", cloud)
    monkeypatch.setattr(gcp, "instance_state", check)
    monkeypatch.setattr(gcp, "_config_ssh", Mock())
    monkeypatch.setattr(gcp, "ensure_worker_dns", Mock(return_value="ok"))
    for name in (
        "wait_until_ssh_reachable",
        "prepare_remote_run",
        "ensure_remote_rsync",
        "rsync_up",
        "ensure_docker",
        "build_image",
        "ssh_capture",
        "fetch_failure_tail",
    ):
        monkeypatch.setattr(ssh, name, Mock(return_value=None))
    monkeypatch.setattr(ssh, "remote_has_nvidia", Mock(return_value=True))
    monkeypatch.setattr(ssh, "stream_and_wait", Mock(return_value=0))
    monkeypatch.setattr(ssh, "run_container_detached", start)
    monkeypatch.setattr(ssh, "rsync_down", collect)
    return state


LIMITS = dict(lifetime_seconds=300, idle_seconds=30)


def test_scoped_calls_and_cache(vm):
    with vm.app.reuse_workers(**LIMITS, affinity="require", share_scratch=True) as pool:
        assert vm.fn.plan()["worker"]["lifetime"]["termination_action"] == "STOP"
        vm.fn.remote()
        vm.fn.remote()
        assert len(vm.creates) == 1 and not vm.deletes
        assert "--max-run-duration=300s" in vm.creates[0]
        assert "--instance-termination-action=STOP" in vm.creates[0]
        first, second = vm.calls
        assert first["bind_mounts"] == second["bind_mounts"]
        assert first["scratch_path"] == "/scratch"
        assert first["container_name"] != second["container_name"]
        assert len(set(pool.outputs)) == 2
        receipts = [json.loads((d / ".runplz/run.json").read_text()) for d in pool.outputs]
        assert receipts[0]["run_id"] != receipts[1]["run_id"]
        a, b = [r["execution"] for r in receipts]
        assert a["worker_id"] == b["worker_id"]
        report = monitor.group_status("tests")
        assert report["known_allocated_gpus"] == 1
        page = dashboard.render(report)
        assert "Peak 1" in page and "Cache hits 1 / 1" in page
        with pytest.raises(ValueError, match="rebind"):
            vm.app.bind("local")
        assert a["cache_misses"] == b["cache_hits"] == 1
        assert b["worker_reused"] == 1 and a["worker_reused"] == 0
        with pytest.raises(ValueError, match="Incompatible"):
            vm.fn.with_options(gpu="T4").remote()
        with pytest.raises(ValueError, match="nested"):
            with vm.app.reuse_workers(**LIMITS):
                pass
    assert len(vm.deletes) == 1
    assert monitor.group_status("tests")["known_allocated_gpus"] == 0
    assert monitor.group_status("tests")["jobs"][0]["teardown"] == "released"
    with vm.app.reuse_workers(**LIMITS):
        vm.fn.remote()
    assert len(vm.creates) == 2
    assert vm.calls[-1]["bind_mounts"] != first["bind_mounts"]
    assert vm.calls[-1]["scratch_path"] is None


def test_replacement_and_idle(vm):
    with vm.app.reuse_workers(**LIMITS) as pool:
        vm.fn.remote()
        vm.status = "DELETED"
        vm.fn.remote()
        assert len(vm.creates) == 2 and not vm.deletes
        assert json.loads((pool.outputs[-1] / ".runplz/cache.json").read_text())["misses"] == 1
        vm.fn.with_options(gpu="T4").remote()
        assert len(vm.deletes) == 1 and len(vm.creates) == 3
        vm.now += 31
        vm.fn.with_options(gpu="T4").remote()
        assert len(vm.creates) == 4
        vm.now += 310
        pool.expire_idle()
        assert len(vm.deletes) == 3  # first VM disappeared independently
    with pytest.raises(WorkerLost):
        with pool.lease("key", "x", lambda meta: True):
            pass


def test_require_and_ownership(vm):
    with vm.app.reuse_workers(**LIMITS, affinity="require"):
        vm.fn.remote()
        vm.status = "DELETED"
        with pytest.raises(WorkerLost, match="producer"):
            vm.fn.remote(retries=2)
    assert len(vm.creates) == 1 and not vm.deletes
    with vm.app.reuse_workers(**LIMITS):
        vm.fn.remote()
        vm.status = "foreign"
        with pytest.raises(RuntimeError, match="identity"):
            vm.fn.remote()
    assert not vm.deletes and not vm.stops


def test_failed_output_and_interrupt_stop(vm):
    with vm.app.reuse_workers(**LIMITS):
        with pytest.raises(RuntimeError, match="unconfirmed"):
            vm.fn.with_options(outputs=storage.output("gs://out/x")).remote()
        vm.fail = KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            vm.fn.remote()
    assert len(vm.stops) == 2 and not vm.deletes


def test_limits_and_plans(vm):
    for kw in [
        dict(max_concurrency=0),
        dict(idle_seconds=400),
        dict(share_scratch=True),
        dict(affinity="other"),
        dict(affinity="require", max_concurrency=2),
    ]:
        with pytest.raises(ValueError):
            WorkerReuse(**{**LIMITS, **kw})
    policy = WorkerReuse(**LIMITS)
    assert not vm.fn.plan("aws", reuse=policy)["ok"]
    assert not vm.fn.plan("gcp", reuse=policy, detach=True)["ok"]
    assert not vm.fn.with_options(min_disk=90).plan(reuse=policy)["ok"]
    assert not vm.fn.with_options(backend_config={"gcp": {"machine_type": "n2-standard-2"}}).plan(
        reuse=policy
    )["ok"]
    assert not vm.fn.with_options(backend_config={"gcp": {"use_docker": False}}).plan(reuse=policy)[
        "ok"
    ]
    assert not vm.creates


def test_concurrency(vm):
    barrier = threading.Barrier(2)
    with vm.app.reuse_workers(**LIMITS, max_concurrency=2) as pool:

        def work():
            with pool.lease(1, "job", lambda meta: True) as w:
                w.connection = ("test", None)
                barrier.wait(timeout=5)
                return w.id

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=4) as executor:
            assert len(set(f.result() for f in [executor.submit(work) for _ in range(4)])) == 2


def test_queued_retries_preserve_failed_receipts(vm, monkeypatch):
    real = ssh.run_container_detached

    def start(**kw):
        if len(vm.calls) % 2 == 0:
            vm.fail = RuntimeError("worker failure")
        else:
            vm.fail = None
        real(**kw)

    monkeypatch.setattr(ssh, "run_container_detached", start)
    with vm.app.reuse_workers(**LIMITS) as pool:
        retry = Retries(1, delay=0)
        vm.fn.spawn(retries=retry).get()
        vm.fn.map([1], retries=retry)
        assert len(set(pool.outputs)) == 4
        assert all((path / ".runplz/run.json").is_file() for path in pool.outputs)
        assert len(vm.stops) == 2


def test_health_unknown_and_deadline(vm):
    with vm.app.reuse_workers(**LIMITS) as pool:
        vm.fn.remote()
        pool.expire_idle()
        vm.status = "UNKNOWN"
        with pytest.raises(WorkerLost, match="uncertain"):
            vm.fn.remote(retries=2)
    assert len(vm.creates) == 1 and not vm.deletes


def test_warm_registry_before_inputs(vm, monkeypatch):
    from runplz import Accelerator

    execute = Mock()
    monkeypatch.setattr(ssh, "ssh_exec", execute)
    job = vm.fn.with_options(
        gpu=None, accelerator=Accelerator(min_memory_gb=24, features=("bf16",))
    )
    with vm.app.reuse_workers(**LIMITS) as pool:
        worker = pool.warm(job).result(timeout=5)
        assert not vm.calls and not pool.outputs and not ssh.rsync_up.called
        assert "--machine-type=g2-standard-4" in vm.creates[0]
        assert "docker pull -- python" in execute.call_args.args[1]
        assert execute.call_args.kwargs["timeout_s"] <= 300
        job.remote()
        assert len(vm.creates) == len(vm.calls) == 1
        receipt = json.loads((pool.outputs[0] / ".runplz/run.json").read_text())
        assert receipt["execution"]["worker_id"] == worker
        assert receipt["execution"]["worker_reused"] == 1
    assert len(vm.deletes) == 1
    with pytest.raises(ValueError, match="active"):
        pool.warm(job)


@pytest.fixture
def guest(vm, monkeypatch, tmp_path):
    """Execute the actual SSH payload locally against a loopback GCS endpoint."""
    vm.cache = tmp_path / "worker cache"
    vm.requests = []
    vm.block = threading.Event()
    vm.resume = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            vm.requests.append(self.path)
            if "/o/slow?" in self.path:
                vm.block.set()
                vm.resume.wait(15)
                return
            self.send_response(200)
            self.send_header("Content-Length", "7")
            self.end_headers()
            self.wfile.write(b"payload")

    def local_ssh(cmd, **kwargs):
        assert cmd[0] == "ssh" and "gs://" not in cmd[-1]
        remote = shlex.split(cmd[-1])
        assert remote[0] == "python3"
        return subprocess.Popen([sys.executable, *remote[1:]], **kwargs)

    monkeypatch.setattr(ssh, "ssh_exec", Mock())
    monkeypatch.setattr(ssh, "worker_cache_dir", lambda *_: str(vm.cache))
    monkeypatch.setattr(
        prestage,
        "subprocess",
        SimpleNamespace(
            Popen=local_ssh, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired
        ),
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        profile = storage.profile(
            "prestage-test",
            "gs",
            endpoint=f"http://127.0.0.1:{server.server_port}",
            anonymous=True,
            max_concurrency=1,
            engine="stdlib",
            register=True,
        )
        vm.ref = storage.ref(
            "gs://test-bucket/item",
            digest=compute_sha256_bytes(b"payload"),
            version="123",
            profile=profile.name,
        )
        try:
            yield vm
        finally:
            vm.resume.set()
            storage.unregister_profile(profile.name)
            server.shutdown()
            thread.join()


def test_prestage_fetch_and_reuse(guest, monkeypatch, tmp_path):
    ref = guest.ref
    binding = dict(uri=ref.uri, sha256=ref.digest, version=ref.version, profile=ref.profile)
    cached = guest.cache / ref.digest.split(":")[1]
    with guest.app.reuse_workers(**LIMITS) as pool:
        worker = pool.warm(guest.fn).result(timeout=5)
        batch = pool.prestage(worker, {"first": binding, "same": ref})
        binding.clear()
        batch.result(timeout=10)
        pool.prestage(worker, {"again": ref}).result(timeout=10)
        assert not guest.calls and not pool.outputs
        assert len(guest.requests) == 1 and "generation=123" in guest.requests[0]
        assert cached.read_bytes() == b"payload"
        guest.fn.remote()
        call = guest.calls[0]
        assert f"{guest.cache}:/runplz-cache:rw" in call["bind_mounts"]
        assert call["function"].env["RUNPLZ_PRESTAGE_CACHE"] == "/runplz-cache"
        assert json.loads((pool.outputs[0] / ".runplz/cache.json").read_text())["hits"] == 1
        assert cached.read_bytes() == b"payload"

    # Imperative handoff consumers receive a verified, isolated copy as well.
    monkeypatch.setenv("RUNPLZ_PRESTAGE_CACHE", str(guest.cache))
    dest = tmp_path / "consumer"
    result = ref.materialize(dest)
    assert result.verified_digest == ref.digest and result.bytes_transferred == 0
    assert len(guest.requests) == 1
    dest.write_bytes(b"changed")
    assert cached.read_bytes() == b"payload"
    cached.write_bytes(b"corrupt")
    ref.materialize(dest, overwrite=True)
    assert dest.read_bytes() == b"payload" and len(guest.requests) == 2


def test_prestage_failed_download_does_not_publish(guest):
    with guest.app.reuse_workers(**LIMITS) as pool:
        worker = pool.warm(guest.fn).result(timeout=5)
        bad = replace(guest.ref, digest=compute_sha256_bytes(b"other"))
        with pytest.raises(RuntimeError, match="pre-staging failed"):
            pool.prestage(worker, {"bad": bad}).result(timeout=10)
        assert not list(guest.cache.iterdir())
        guest.fn.remote()
        assert len(guest.creates) == 1


@pytest.mark.parametrize("end", ["lease", "expire", "close"])
def test_prestage_cancel_during_read(guest, end):
    with guest.app.reuse_workers(**LIMITS) as pool:
        worker = pool.warm(guest.fn).result(timeout=5)
        slow = replace(guest.ref, location="test-bucket/slow", digest=compute_sha256_bytes(b"slow"))
        running = pool.prestage(worker, {"ready": guest.ref, "slow": slow})
        queued = pool.prestage(worker, {"later": slow})
        assert guest.block.wait(10)
        if end == "lease":
            guest.fn.remote()
            assert len(guest.creates) == 1
        if end == "expire":
            guest.now += LIMITS["idle_seconds"]
            pool.expire_idle()
            assert len(guest.deletes) == 1
    for future in (running, queued):
        with pytest.raises(CancelledError):
            future.result(timeout=5)
    assert len(guest.requests) == 2
    assert [f.name for f in guest.cache.iterdir()] == [guest.ref.digest.split(":")[1]]


def test_prestage_rejects_invalid_inputs_and_inactive_workers(vm, monkeypatch):
    monkeypatch.setattr(ssh, "ssh_exec", Mock())
    ref = storage.ref("gs://bucket/data", digest=compute_sha256_bytes(b"ok"))
    with vm.app.reuse_workers(**LIMITS) as pool:
        worker = pool.warm(vm.fn).result(timeout=5)
        with pytest.raises(ValueError, match="nonempty"):
            pool.prestage(worker, {})
        with pytest.raises(ValueError, match="unverified"):
            pool.prestage(worker, {"x": dict(uri=ref.uri, sha256=ref.digest, verified=False)})
        for item in [
            ref.uri,
            replace(ref, digest=None),
            replace(ref, kind="prefix"),
            replace(ref, digest="sha256:" + "0" * 32),
        ]:
            with pytest.raises(ValueError, match="SHA-256"):
                pool.prestage(worker, {"invalid": item})
        with pytest.raises(WorkerLost):
            pool.prestage("foreign", {"input": ref})
        vm.now += LIMITS["idle_seconds"]
        with pytest.raises(WorkerLost):
            pool.prestage(worker, {"input": ref})
    with pytest.raises(ValueError, match="active"):
        pool.prestage(worker, {"input": ref})


def test_prestage_never_holds_lease_or_resumes_after_reuse(vm, monkeypatch):
    started = threading.Event()
    finished = threading.Event()
    ref = storage.ref("gs://bucket/data", digest=compute_sha256_bytes(b"ok"))
    monkeypatch.setattr(ssh, "ssh_exec", Mock())
    monkeypatch.setattr(ssh, "prepare_local_nvme_scratch", Mock(return_value="/local-ssd"))
    job = vm.fn.with_options(local_nvme_gb=100, volumes={})

    def blocked(connection, python, cache_dir, request, cancel):
        started.set()
        assert cancel.wait(5)
        assert finished.wait(5)

    transfer = Mock(side_effect=blocked)
    monkeypatch.setattr(prestage, "transfer", transfer)
    with vm.app.reuse_workers(**LIMITS) as pool:
        worker_id = pool.warm(job).result(timeout=5)
        first = pool.prestage(worker_id, {"x": ref})
        assert started.wait(5)
        queued = pool.prestage(worker_id, {"y": ref})
        original = ssh.run_container_detached

        def run(**kwargs):
            with pytest.raises(WorkerLost):
                pool.prestage(worker_id, {"busy": ref})
            original(**kwargs)

        monkeypatch.setattr(ssh, "run_container_detached", run)
        try:
            job.remote()
            assert not first.done()
            cache = f"/local-ssd/runplz-{worker_id}/cache"
            assert transfer.call_args.args[2] == cache
            assert f"{cache}:/runplz-cache:rw" in vm.calls[0]["bind_mounts"]
        finally:
            finished.set()
        for task in (first, queued):
            with pytest.raises(CancelledError):
                task.result(timeout=5)
        transfer.assert_called_once()
        transfer.side_effect = None
        pool.prestage(worker_id, {"next": ref}).result(timeout=5)
        assert transfer.call_count == 2


def test_capability_candidate_rejected(vm):
    from runplz import Accelerator

    req = Accelerator(min_memory_gb=24, count=2, features=("bf16",))
    job = vm.fn.with_options(gpu=None, accelerator=req)
    policy = WorkerReuse(**LIMITS)
    report = job.plan(reuse=policy)
    assert report["ok"]
    c = report["candidates"][0]
    for change in (dict(gpu="T4"), dict(gpu_count=1), dict(gpu_count=4)):
        with pytest.raises(ValueError, match="accelerator"):
            policy.validate_candidates(job, [dict(c, **change)])
    invalid = job.with_options(backend_config={"gcp": {"machine_type": "n2-standard-2"}})
    with vm.app.reuse_workers(**LIMITS) as pool:
        with pytest.raises(ValueError, match="No matching"):
            pool.warm(invalid)
    assert not vm.creates


@pytest.mark.parametrize("failure", [None, "image", "job"])
def test_native_warm(vm, monkeypatch, failure):
    from runplz.readiness import NativeEnvironment

    env = NativeEnvironment("golden", "101", "/env/bin/python", ("numpy",))
    vm.app.gcp_config = replace(vm.app.gcp_config, use_docker=False, native_environment=env)
    cloud = gcp.run_cli

    def run(cmd, **opts):
        if cmd[2] == "disks":
            return dict(sourceImageId="102" if failure == "image" else "101")
        result = cloud(cmd, **opts)
        if cmd[3] in ("stop", "delete"):
            vm.status = "DELETED" if cmd[3] == "delete" else "TERMINATED"
        return result

    def native(**kw):
        assert kw["native_environment"] == env
        ssh.run_container_detached(**kw)
        return 0

    monkeypatch.setattr(gcp, "run_cli", run)
    monkeypatch.setattr(ssh, "run_native", native)
    execute = Mock()
    monkeypatch.setattr(ssh, "ssh_exec", execute)
    with vm.app.reuse_workers(**LIMITS) as pool:
        future = pool.warm(vm.fn)
        if failure == "image":
            with pytest.raises(gcp.ProvisioningError, match="Unverified"):
                future.result(timeout=5)
            assert not execute.called and not vm.calls
        else:
            worker_id = future.result(timeout=5)
            assert "/env/bin/python -I -c 'import runplz, numpy'" in execute.call_args.args[1]
            assert not vm.calls
            if failure == "job":
                vm.fail = RuntimeError("failed call")
                with pytest.raises(RuntimeError, match="failed call"):
                    vm.fn.remote()
            else:
                transfer = Mock()
                monkeypatch.setattr(prestage, "transfer", transfer)
                ref = storage.ref("gs://bucket/data", digest=compute_sha256_bytes(b"ok"))
                pool.prestage(worker_id, {"data": ref}).result(timeout=5)
                cache = f"/var/tmp/runplz-{worker_id}/cache"
                assert transfer.call_args.args[1:3] == (env.python, cache)
                vm.fn.remote()
                vm.fn.remote()
                assert len(vm.calls) == 2
                assert vm.calls[0]["function"].env["RUNPLZ_PRESTAGE_CACHE"] == cache
    assert len(vm.creates) == 1
    assert "--image=golden" in vm.creates[0]
    assert "--instance-termination-action=STOP" in vm.creates[0]
    assert not ssh.ensure_docker.called
    assert len(vm.stops if failure == "job" else vm.deletes) == 1


def test_bounded_warm_and_idle(vm, monkeypatch):
    entered = threading.Event()
    finish = threading.Event()

    def pull(*args, **kwargs):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(ssh, "ssh_exec", pull)
    with vm.app.reuse_workers(**LIMITS, affinity="require") as pool:
        future = pool.warm(vm.fn)
        assert entered.wait(5) and not future.done()
        with pytest.raises(ValueError, match="limit"):
            pool.warm(vm.fn)
        finish.set()
        future.result(timeout=5)
        vm.now += 31
        pool.expire_idle()
        assert len(vm.deletes) == 1
        vm.fn.remote()
        assert len(vm.creates) == 2
    assert len(vm.deletes) == 2


def test_warm_failure(vm, monkeypatch):
    monkeypatch.setattr(ssh, "ssh_exec", Mock(side_effect=RuntimeError("pull failed")))
    with vm.app.reuse_workers(**LIMITS) as pool:
        with pytest.raises(RuntimeError, match="pull failed"):
            pool.warm(vm.fn).result(timeout=5)
        assert len(vm.deletes) == 1 and not pool.outputs
        vm.fn.remote()
    assert len(vm.creates) == len(vm.deletes) == 2


def test_warm_close(vm, monkeypatch):
    from concurrent.futures import CancelledError

    entered = threading.Event()
    with vm.app.reuse_workers(**LIMITS) as pool:

        def pull(*args, **kwargs):
            entered.set()
            assert pool._closing.wait(5)

        monkeypatch.setattr(ssh, "ssh_exec", pull)
        future = pool.warm(vm.fn)
        assert entered.wait(5)
    with pytest.raises(CancelledError):
        future.result(timeout=1)
    assert len(vm.deletes) == 1 and not vm.calls


@pytest.mark.parametrize("warm", [False, True])
def test_gcp_driver_check_before_staging(vm, monkeypatch, warm):
    vm.app.gcp_config = replace(vm.app.gcp_config, minimum_driver_major=595)
    verify = Mock(side_effect=gcp.ProvisioningError("driver too old"))
    monkeypatch.setattr(gcp, "_verify_driver", verify)
    with pytest.raises(gcp.ProvisioningError, match="driver too old"):
        if warm:
            with vm.app.reuse_workers(**LIMITS) as pool:
                pool.warm(vm.fn).result(timeout=5)
        else:
            vm.fn.remote()
    assert len(vm.creates) == len(vm.deletes) == 1
    assert not vm.calls and not ssh.rsync_up.called and not ssh.ensure_docker.called
    assert verify.call_args.args[2] == 595 and 0 < verify.call_args.kwargs["timeout_s"] <= 60
    assert "--image-project=ubuntu-os-accelerator-images" in vm.creates[0]


def test_archive_attempt_preserves_pool_contract(tmp_path):
    pool = workers.WorkerPool(App("archive"), WorkerReuse(120, 30))
    path = tmp_path / "shard"
    path.mkdir()
    (path / "partial").write_bytes(b"saved")
    pool.outputs.append(path)
    pool.archive_attempt(path=path, attempt=1)
    (archived,) = pool.outputs
    assert archived.name.startswith("shard.attempt-1-")
    assert not path.exists()
    assert (archived / "partial").read_bytes() == b"saved"


def test_worker_expiry_during_call_reports_release(vm, monkeypatch):
    start = ssh.run_container_detached

    def finish_at_deadline(**kw):
        start(**kw)
        vm.now += LIMITS["lifetime_seconds"]

    monkeypatch.setattr(ssh, "run_container_detached", finish_at_deadline)
    with vm.app.reuse_workers(**LIMITS) as pool:
        vm.fn.remote()
        assert len(vm.deletes) == 1
        assert monitor.group_status("tests")["known_allocated_gpus"] == 0
        execution = json.loads((pool.outputs[0] / ".runplz/run.json").read_text())["execution"]
        assert execution["teardown"] == "released"


@pytest.mark.parametrize(
    "invalid",
    [
        {"single_use": 1},
        {"preserve_on_error": "false"},
        {"single_use": True, "affinity": "require"},
    ],
)
def test_cleanup_policy_validation(vm, invalid):
    with pytest.raises(ValueError):
        vm.app.reuse_workers(**LIMITS, **invalid)


@pytest.mark.parametrize(
    "failure", [None, RuntimeError("failed"), TimeoutError("timeout"), KeyboardInterrupt()]
)
def test_single_use_after_warmup(vm, monkeypatch, failure):
    monkeypatch.setattr(ssh, "ssh_exec", Mock())
    with vm.app.reuse_workers(**LIMITS, single_use=True, preserve_on_error=False) as pool:
        plan = vm.fn.plan()["worker"]
        assert plan["lifetime"]["termination_action"] == "DELETE"
        assert "removed" in plan["lifetime"]["storage"]
        assert plan["reuse"]["deadline_action"] == "DELETE"
        assert plan["reuse"]["single_use"] and not plan["reuse"]["preserve_on_error"]
        worker_id = pool.warm(vm.fn).result(timeout=5)
        assert not vm.deletes and not vm.calls
        assert "--instance-termination-action=DELETE" in vm.creates[0]
        vm.fail = failure
        if failure:
            with pytest.raises(type(failure)):
                vm.fn.remote()
        else:
            vm.fn.remote()
        assert len(vm.creates) == len(vm.deletes) == 1 and not vm.stops
        assert "--delete-disks=all" in vm.deletes[0]
        meta = ssh.prepare_remote_run.call_args.kwargs["manifest"]["gcp"]
        assert meta["termination_action"] == "DELETE" and not meta["protected_outputs"]
        execution = json.loads((pool.outputs[0] / ".runplz/run.json").read_text())["execution"]
        assert execution["worker_id"] == worker_id
        assert execution["teardown"] == "released"
        assert monitor.group_status("tests")["known_allocated_gpus"] == 0
        vm.fail = None
        vm.fn.remote()
        assert len(vm.creates) == len(vm.deletes) == 2
    assert len(vm.deletes) == 2


@pytest.mark.parametrize("on_finish", ["stop", "delete"])
def test_cleanup_without_single_use_honors_function_policy(vm, on_finish):
    job = vm.fn.with_options(backend_config={"gcp": {"on_finish": on_finish}})
    with vm.app.reuse_workers(**LIMITS, preserve_on_error=False):
        plan = job.plan()["worker"]
        assert plan["lifetime"]["termination_action"] == on_finish.upper()
        assert plan["reuse"]["deadline_action"] == on_finish.upper()
        job.remote()
        assert not vm.deletes and not vm.stops
        assert f"--instance-termination-action={on_finish.upper()}" in vm.creates[0]
        with pytest.raises(RuntimeError, match="unconfirmed"):
            job.with_options(outputs=storage.output("gs://out/x")).remote()
        assert len(vm.creates) == 1
        assert len(vm.stops) == int(on_finish == "stop")
        assert len(vm.deletes) == int(on_finish == "delete")


def test_cleanup_on_error_still_checks_identity(vm):
    with vm.app.reuse_workers(**LIMITS, preserve_on_error=False):
        vm.fn.remote()
        vm.status = "foreign"
        with pytest.raises(RuntimeError, match="identity"):
            vm.fn.remote()
        assert not vm.deletes and not vm.stops


def test_single_use_alone_keeps_recovery_policy(vm):
    vm.fail = RuntimeError("failed")
    with vm.app.reuse_workers(**LIMITS, single_use=True):
        with pytest.raises(RuntimeError, match="failed"):
            vm.fn.remote()
        assert "--instance-termination-action=STOP" in vm.creates[0]
        assert len(vm.stops) == 1 and not vm.deletes


def test_eviction_does_not_credit_new_worker_with_old_teardown(vm):
    with vm.app.reuse_workers(**LIMITS) as pool:
        vm.fn.remote()
        vm.fn.with_options(gpu="T4").remote()
        assert len(vm.creates) == 2 and len(vm.deletes) == 1
        second = json.loads((pool.outputs[-1] / ".runplz/run.json").read_text())["execution"]
        assert second["teardown"] == "retained" and not second.get("released_at")
        assert monitor.group_status("tests")["known_allocated_gpus"] == 1


def test_packing_defaults_and_limits(vm):
    with vm.app.reuse_workers() as pool:
        assert pool.policy == WorkerReuse(7200, 300)
        assert vm.fn.plan()["worker"]["reuse"]["calls_per_worker"] == 1
        vm.fn.remote()
        assert "--max-run-duration=7200s" in vm.creates[0]
    for value in [False, True, 0, -2, 1.5, "auto"]:
        with pytest.raises(ValueError, match="calls_per_worker"):
            WorkerReuse(calls_per_worker=value)
    for options in [dict(single_use=True), dict(share_scratch=True, affinity="require")]:
        with pytest.raises(ValueError, match="calls_per_worker"):
            WorkerReuse(calls_per_worker=2, **options)


def test_packing_plan_sizes_the_vm_and_counts_waves(vm):
    job = vm.fn.with_options(
        gpu=None,
        min_cpu=1,
        min_memory=2,
        volumes={},
        backend_config={"gcp": {"machine_type": "n2d-standard-224"}},
    )
    policy = WorkerReuse(calls_per_worker=200, max_concurrency=2)
    plan = job.plan(reuse=policy, n_shards=805, max_concurrency=600, duration_seconds=90)
    assert plan["ok"]
    assert plan["worker"]["reuse"]["calls_per_worker"] == 200
    assert plan["candidates"][0]["vcpus"] == 224
    summary = plan["summary"]
    assert summary["max_concurrency"] == 400 and summary["batches"] == 3
    assert summary["wall_seconds"] == [270, 270]
    assert not job.with_options(min_cpu=2).plan(reuse=policy)["ok"]
    assert not job.with_options(min_memory=5).plan(reuse=policy)["ok"]
    assert not job.with_options(min_disk=1).plan(reuse=policy)["ok"]
    smaller = job.with_options(
        backend_config={"gcp": {"machine_type": "n2-standard-4", "boot_disk_type": "pd-balanced"}}
    )
    plan = smaller.plan(reuse=WorkerReuse(calls_per_worker=2), n_shards=3, duration_seconds=90)
    cost = plan["candidates"][0]["estimate"]["allocation_usd"]
    assert plan["summary"]["allocation_usd"] == [v * 2 for v in cost]
    assert not vm.creates


@pytest.fixture(params=["gcp", "aws", "brev"])
def provider(vm, request, monkeypatch, tmp_path):
    """Exercise each driver's real plan, allocation and cleanup against offline CLIs."""
    from runplz import AwsConfig, BrevConfig
    from runplz.backends import aws, brev

    vm.backend = request.param
    if vm.backend == "aws":
        vm.app.aws_config = AwsConfig(region="us-east-1", key_name="test")

        def ec2(cmd, **kw):
            verb = cmd[2]
            if verb == "run-instances":
                vm.creates.append(cmd)
                return {"Instances": [{"InstanceId": f"i-{len(vm.creates)}"}]}
            if verb == "describe-instances":
                return SimpleNamespace(stdout="192.0.2.1")
            if verb == "terminate-instances":
                vm.deletes.append(cmd)
            elif verb == "stop-instances":
                vm.stops.append(cmd)
            else:
                assert verb == "wait"

        monkeypatch.setattr(aws, "run_cli", ec2)
        monkeypatch.setattr(aws, "resolve_ami", lambda *_: "ami-example")
    if vm.backend == "brev":
        vm.app.brev_config = BrevConfig(mode="vm")
        vm.brev_id = "original"

        def create(name, **kw):
            vm.creates.append(kw["function"])
            return {"id": vm.brev_id}

        def finish(cmd, **kw):
            if cmd[1] == "delete":
                vm.deletes.append(cmd)
            else:
                assert cmd[1] == "stop"
                vm.stops.append(cmd)
            return SimpleNamespace(returncode=0)

        for name in (
            "_require_brev_cli",
            "_skip_onboarding",
            "_refresh_ssh",
            "_verify_post_action_state",
        ):
            monkeypatch.setattr(brev, name, Mock())
        monkeypatch.setattr(brev, "_instance_exists", lambda _: False)
        monkeypatch.setattr(
            brev, "_instance_snapshot", lambda _: {"id": vm.brev_id, "status": "RUNNING"}
        )
        monkeypatch.setattr(brev, "_create_instance", create)
        monkeypatch.setattr(brev, "_brev_capture", finish)
    vm.app.bind(vm.backend, group_id="tests", repo_root=tmp_path)
    vm.fn = vm.fn.with_options(gpu=None, min_cpu=2, volumes={})
    return vm


def test_packed_map_reuses_one_vm_with_isolated_results(provider, monkeypatch):
    from runplz.storage.runtime import write_rpc_result

    vm = provider
    pair = threading.Barrier(2, timeout=10)
    collect = ssh.rsync_down

    def finish(target, local_out, *, remote_run, **kw):
        collect(target, local_out, remote_run=remote_run, **kw)
        call = next(c for c in vm.calls if c["remote_run"] == remote_run)
        write_rpc_result(local_out, call["args"][0] * 10)

    monkeypatch.setattr(ssh, "rsync_down", finish)
    monkeypatch.setattr(ssh, "stream_and_wait", lambda *a, **kw: (pair.wait(), 0)[1])
    with vm.app.reuse_workers(calls_per_worker=2) as pool:
        worker = vm.fn.plan()["worker"]
        assert worker["reuse_supported"] and worker["reuse"]["calls_per_worker"] == 2
        if vm.backend != "gcp":
            assert not worker["lifetime"]["survives_launcher_loss"]
            assert worker["reuse"]["deadline_action"] is None
            with pytest.raises(ValueError, match="only on GCP"):
                pool.warm(vm.fn)
        results = vm.fn.map(range(4), max_concurrency=10)
        assert [r.index for r in results] == list(range(4))
        assert [r.value for r in results] == [0, 10, 20, 30]
        assert len({r.outputs_dir for r in results}) == 4
        assert len({c["remote_run"].out_rel for c in vm.calls}) == 4
        assert len({c["container_name"] for c in vm.calls}) == 4
        assert all(c["gpu_flag"] == "" for c in vm.calls)
        assert len({c["target"] for c in vm.calls}) == len(vm.creates) == 1
        assert not vm.deletes and not vm.stops
        assert ssh.build_image.call_count == ssh.ensure_docker.call_count == 1
        tag = ssh.build_image.call_args.kwargs["remote_run"].image_tag
        assert {c["remote_run"].image_tag for c in vm.calls} == {tag}
        assert tag != ssh.REMOTE_IMAGE_TAG
        manifests = [c.kwargs["manifest"]["worker"] for c in ssh.prepare_remote_run.call_args_list]
        assert {m["slot"] for m in manifests} == {0, 1}
        assert sum(m["reused"] for m in manifests) == 3
        executions = [
            json.loads((r.outputs_dir / ".runplz/run.json").read_text())["execution"]
            for r in results
        ]
        assert len({e["worker_id"] for e in executions}) == 1
        assert sorted(e["shard"] for e in executions) == list(range(4))
        vm.fn.starmap([(4,), (5,)])
        assert ssh.build_image.call_count == 2
        assert tag != vm.calls[-1]["remote_run"].image_tag
        if vm.backend == "brev":
            assert vm.creates[0].min_cpu == 4
        elif vm.backend == "aws":
            assert "m6i.xlarge" in vm.creates[0]
        else:
            assert "--machine-type=n2-standard-4" in vm.creates[0]
    assert len(vm.deletes) == 1 and not vm.stops
    assert all(job["teardown"] == "released" for job in monitor.group_status("tests")["jobs"])


def test_packed_retry_drains_worker_before_replacement(provider, monkeypatch):
    vm = provider
    started = threading.Barrier(2, timeout=10)
    archived = threading.Event()
    real_start = ssh.run_container_detached

    def start(**kw):
        real_start(**kw)
        if len(vm.creates) == 1:
            started.wait()
            if kw["args"][0] == 1:
                raise RuntimeError("failed shard")
            assert archived.wait(timeout=10)
            assert not vm.stops and not vm.deletes
            assert len(vm.creates) == 1

    monkeypatch.setattr(ssh, "run_container_detached", start)
    with vm.app.reuse_workers(calls_per_worker=2) as pool:
        archive = pool.archive_attempt

        def save(path, attempt):
            archive(path, attempt)
            archived.set()

        monkeypatch.setattr(pool, "archive_attempt", save)
        results = vm.fn.map([0, 1], retries=Retries(1, delay=0))
        assert [r.attempts for r in results] == [1, 2]
        assert len(vm.creates) == 2 and len(vm.stops) == 1
        assert len(set(pool.outputs)) == 3
        assert all((path / ".runplz/run.json").is_file() for path in pool.outputs)
        assert vm.calls[0]["target"] == vm.calls[1]["target"]
        assert not vm.deletes
    assert len(vm.deletes) == 1


def test_packed_gpu_slots_warm_and_isolate_scratch(vm, monkeypatch):
    from runplz import Accelerator

    vm.app.gcp_config = replace(vm.app.gcp_config, machine_type="g2-standard-48")
    job = vm.fn.with_options(
        gpu=None, accelerator=Accelerator(count=2, min_memory_gb=24), local_nvme_gb=50, volumes={}
    )
    pair = threading.Barrier(2, timeout=10)
    monkeypatch.setattr(ssh, "stream_and_wait", lambda *a, **kw: (pair.wait(), 0)[1])
    monkeypatch.setattr(ssh, "prepare_local_nvme_scratch", Mock(return_value="/local"))
    monkeypatch.setattr(ssh, "ssh_exec", Mock())
    with vm.app.reuse_workers(calls_per_worker=2) as pool:
        worker_id = pool.warm(job).result(timeout=10)
        job.map([0, 1])
        assert len(vm.creates) == 1
        assert {shlex.split(c["gpu_flag"])[1] for c in vm.calls} == {'"device=0,1"', '"device=2,3"'}
        assert all(c["function"].env["RUNPLZ_ACCELERATOR_COUNT"] == "2" for c in vm.calls)
        for call in vm.calls:
            run = call["remote_run"]
            assert f"/local/runplz-{worker_id}/{run.run_id}:/scratch:rw" in call["bind_mounts"]
        assert monitor.group_status("tests")["known_allocated_gpus"] == 4
    assert monitor.group_status("tests")["known_allocated_gpus"] == 0


def test_packed_rejects_unsafe_vm_modes(vm, tmp_path):
    from runplz import AwsConfig, BrevConfig

    vm.app.brev_config = BrevConfig()
    vm.app.bind("brev", repo_root=tmp_path)
    with pytest.raises(ValueError, match="mode='vm'"):
        with vm.app.reuse_workers():
            pass
    vm.app.brev_config = BrevConfig(mode="vm")
    vm.app.bind("brev", instance="existing", repo_root=tmp_path)
    with pytest.raises(ValueError, match="instance"):
        with vm.app.reuse_workers(calls_per_worker=2):
            pass
    vm.app.aws_config = AwsConfig(region="us-east-1", key_name="test", use_docker=False)
    vm.app.bind("aws", repo_root=tmp_path)
    with pytest.raises(ValueError, match="Docker"):
        with vm.app.reuse_workers(calls_per_worker=2):
            pass
    assert not vm.creates


def test_packed_map_fills_two_workers_and_expires_only_when_idle(vm, monkeypatch):
    from collections import Counter

    ready = threading.Barrier(2, timeout=10)
    running = threading.Barrier(4, timeout=10)
    monkeypatch.setattr(ssh, "ensure_docker", lambda *a, **kw: ready.wait())
    with vm.app.reuse_workers(**LIMITS, max_concurrency=2, calls_per_worker=2) as pool:

        def check(*args, **kw):
            if running.wait() == 0:
                vm.now += 31
                pool.expire_idle()
                assert not vm.deletes
            running.wait()
            return 0

        monkeypatch.setattr(ssh, "stream_and_wait", check)
        vm.fn.map(range(4), max_concurrency=4)
        assert sorted(Counter(c["target"] for c in vm.calls).values()) == [2, 2]
        assert len(vm.creates) == ssh.build_image.call_count == 2
        assert not vm.deletes
        vm.now += 31
        pool.expire_idle()
        assert len(vm.deletes) == 2
    assert len(vm.deletes) == 2


def test_packed_spawns_use_distinct_images_and_survive_scope_close(vm, monkeypatch):
    reached = threading.Barrier(3, timeout=10)
    finish = threading.Event()

    def wait(*a, **kw):
        reached.wait()
        assert finish.wait(timeout=10)
        return 0

    monkeypatch.setattr(ssh, "stream_and_wait", wait)
    try:
        with vm.app.reuse_workers(calls_per_worker=2):
            one = vm.fn.spawn(0)
            two = vm.fn.with_options(image=Image.from_registry("python:3.12")).spawn(1)
            reached.wait()
            assert len(vm.creates) == 1
            builds = {
                c.args[1].base: c.kwargs["remote_run"].image_tag
                for c in ssh.build_image.call_args_list
            }
            assert len(set(builds.values())) == 2
            for call in vm.calls:
                assert call["remote_run"].image_tag == builds[call["function"].image.base]
        assert not vm.deletes
    finally:
        finish.set()
        vm.app.shutdown_spawn_pool()
    one.get()
    two.get()
    assert len(vm.deletes) == 1


def test_packed_host_setup_failure_never_hands_out_a_half_ready_vm(vm, monkeypatch):
    monkeypatch.setattr(ssh, "ensure_docker", Mock(side_effect=[RuntimeError("setup"), None]))
    with vm.app.reuse_workers(calls_per_worker=2):
        results = vm.fn.map([0, 1], return_exceptions=True)
        assert sorted(r.ok for r in results) == [False, True]
        assert len(vm.creates) == 2 and len(vm.calls) == len(vm.deletes) == 1
        assert not vm.stops and vm.deletes[0][4] == vm.creates[0][4]
        assert vm.creates[1][4] in vm.calls[0]["target"]
    assert len(vm.deletes) == 2


@pytest.mark.parametrize("step", ["wait_until_ssh_reachable", "rsync_up", "ensure_docker"])
@pytest.mark.parametrize("scenario", ["new", "reused", "explicit_stop"])
def test_docker_setup_failure_retains_only_requested_or_used_disks(vm, step, scenario):
    if scenario == "explicit_stop":
        vm.app.gcp_config = replace(vm.app.gcp_config, on_finish="stop")
    with vm.app.reuse_workers(**LIMITS):
        if scenario == "reused":
            vm.fn.remote()
        getattr(ssh, step).side_effect = RuntimeError("host setup")
        with pytest.raises(RuntimeError, match="host setup"):
            vm.fn.remote()
    assert len(vm.creates) == 1
    assert len(vm.calls) == int(scenario == "reused")
    assert len(vm.deletes) == int(scenario == "new")
    assert len(vm.stops) == int(scenario != "new")


def test_brev_pool_refuses_changed_identity(vm, tmp_path, monkeypatch):
    from runplz import BrevConfig
    from runplz.backends import brev

    vm.app.brev_config = BrevConfig(mode="vm")
    vm.app.bind("brev", repo_root=tmp_path)
    for name in ("_skip_onboarding", "_require_brev_cli", "_refresh_ssh"):
        monkeypatch.setattr(brev, name, Mock())
    monkeypatch.setattr(brev, "_instance_exists", lambda _: False)
    monkeypatch.setattr(brev, "_create_instance", Mock(return_value={"id": "ours"}))
    snapshot = Mock(return_value={"id": "ours"})
    monkeypatch.setattr(brev, "_instance_snapshot", snapshot)
    action = Mock()
    monkeypatch.setattr(brev, "_brev_capture", action)
    with vm.app.reuse_workers():
        vm.fn.remote()
        snapshot.return_value = {"id": "other"}
        with pytest.raises(RuntimeError, match="identity changed"):
            vm.fn.remote()
    assert len(vm.calls) == 1
    action.assert_not_called()


@pytest.mark.parametrize("outcome", ["conflict", "no_id", "verified"])
def test_brev_pool_needs_a_confirmed_create(vm, tmp_path, monkeypatch, outcome, capsys):
    from runplz import BrevConfig
    from runplz.backends import brev

    vm.app.brev_config = BrevConfig(mode="vm", instance_type="cpu-example")
    vm.app.bind("brev", repo_root=tmp_path)
    for name in ("_skip_onboarding", "_require_brev_cli", "_refresh_ssh"):
        monkeypatch.setattr(brev, name, Mock())
    commands = []

    def capture(cmd, **kw):
        commands.append(cmd[1])
        if cmd[1] == "create" and outcome == "conflict":
            return SimpleNamespace(returncode=1, stderr="already exists", stdout="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(brev, "_instance_exists", lambda _: False)
    monkeypatch.setattr(brev, "_brev_capture", capture)
    snapshot = {"status": "RUNNING"}
    if outcome == "verified":
        snapshot["id"] = "unique"
    monkeypatch.setattr(
        brev, "_instance_snapshot", Mock(side_effect=[snapshot, snapshot, snapshot, None])
    )
    with vm.app.reuse_workers():
        if outcome == "verified":
            vm.fn.remote()
        else:
            with pytest.raises(RuntimeError, match="ownership|identity"):
                vm.fn.remote()
    if outcome == "verified":
        assert len(vm.calls) == 1 and commands == ["create", "delete"]
    else:
        assert not vm.calls and commands == ["create"]
        assert "Check `brev ls` and billing" in capsys.readouterr().out


def test_packed_docker_launch_uses_its_own_build_tag(monkeypatch):
    commands = []
    monkeypatch.setattr(ssh, "ssh_exec", lambda _, cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(ssh, "_record_remote_event", Mock())
    app = App("tags")

    @app.function(image=Image.from_registry("python"))
    def task():
        pass

    runs = [
        replace(
            ssh.make_remote_run_context(backend="aws", target="vm", function_name="task"),
            image_id=letter * 32,
        )
        for letter in "ab"
    ]
    ssh.build_image("vm", task.image, remote_run=runs[0])
    ssh.build_image("vm", Image.from_dockerfile("Dockerfile"), remote_run=runs[1])
    for run in runs:
        ssh.run_container_detached(
            target="vm",
            container_name="job",
            function=task,
            rel_script="task.py",
            args=[],
            kwargs={},
            gpu_flag="",
            remote_run=run,
        )
    for i, run in enumerate(runs):
        assert f"-t {run.image_tag} " in commands[i]
        assert f"{run.image_tag} python -m runplz._bootstrap" in commands[i + 2]
    assert runs[0].image_tag != runs[1].image_tag


@pytest.mark.parametrize("retirement", ["evict", "idle"])
def test_unconfirmed_retirement_blocks_new_allocations(vm, retirement):
    with vm.app.reuse_workers(**LIMITS, max_workers=1, calls_per_worker=2) as pool:
        vm.fn.remote()
        vm.status = "UNKNOWN"
        if retirement == "idle":
            vm.now += 31
            pool.expire_idle()
        with pytest.raises(WorkerLost, match="confirm cleanup"):
            vm.fn.with_options(gpu="T4").remote(retries=2)
        assert len(vm.creates) == 1
        assert not vm.deletes and not vm.stops


def test_single_use_cleanup_failure_does_not_repeat_completed_shard(vm, monkeypatch):
    monkeypatch.setattr(gcp, "apply_on_finish", Mock(return_value=False))
    with vm.app.reuse_workers(**LIMITS, single_use=True):
        results = vm.fn.map(range(3), return_exceptions=True, retries=1)
    assert results[0].error is None
    assert all(isinstance(r.error, WorkerLost) for r in results[1:])
    assert len(vm.creates) == len(vm.calls) == 1


def test_unconfirmed_retirement_wakes_waiter(vm, monkeypatch):
    waiting = threading.Event()
    with vm.app.reuse_workers(**LIMITS, single_use=True) as pool:
        original = pool._select

        def select(*args):
            worker = original(*args)
            if worker is None:
                waiting.set()
            return worker

        monkeypatch.setattr(pool, "_select", select)
        with pool.lease("key", "first", lambda meta: True) as worker:
            worker.release = lambda preserve: False
            waiter = vm.fn.spawn()
            assert waiting.wait(5)
        with pytest.raises(WorkerLost, match="confirm cleanup"):
            waiter.get(timeout=5)
        assert not vm.creates


def test_worker_plan_includes_active_sizing_and_bound_deadline(vm, tmp_path):
    vm.app.bind("gcp", repo_root=tmp_path, worker_lifetime_seconds=180)
    with vm.app.reuse_workers(**LIMITS, max_workers=2, calls_per_worker=2):
        worker = vm.fn.worker_plan()
        assert worker == vm.fn.plan()["worker"]
        assert worker["placement"][0]["machine"] == "g2-standard-24"
        assert worker["lifetime"]["worker_lifetime_seconds"] == 180
        assert worker["lifetime"]["termination_action"] == "STOP"
        assert worker["reuse"]["max_concurrency"] == 2
    with vm.app.reuse_workers(**LIMITS, calls_per_worker=3):
        with pytest.raises(CloudCliError) as error:
            vm.fn.worker_plan()
        assert vm.fn.plan()["worker"]["error"] == str(error.value)
    assert vm.fn.worker_plan()["placement"][0]["machine"] == "g2-standard-4"


def test_max_workers_alias_preserves_existing_configurations():
    policy = WorkerReuse(max_workers=2)
    assert policy == WorkerReuse(7200, 300, 2) == WorkerReuse(max_concurrency=2)
    assert replace(policy, max_concurrency=3).max_workers == 3
    with pytest.raises(ValueError, match="only one"):
        WorkerReuse(max_workers=2, max_concurrency=1)
    with pytest.raises(ValueError, match="positive"):
        WorkerReuse(max_workers=False)


def test_container_launch_error_deletes_fresh_vm_and_retries_on_new_worker(vm, monkeypatch):
    """Issue #523: confirmed ContainerLaunchError on a fresh VM deletes it rather than stopping."""
    first_error = ContainerLaunchError(
        "open /run/nvidia-persistenced/socket: no such file or directory",
        exit_code=127,
        backend="gcp",
        backend_state="CONTAINER_LAUNCH_FAILED",
    )
    attempts = {"n": 0}
    real_start = ssh.run_container_detached

    def fail_first_launch(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            vm.calls.append(kw)
            raise first_error
        return real_start(**kw)

    monkeypatch.setattr(ssh, "run_container_detached", fail_first_launch)
    with vm.app.reuse_workers(**LIMITS):
        vm.fn.remote(retries=Retries(1, delay=0.0))

    assert attempts["n"] == 2
    assert len(vm.creates) == 2
    assert len(vm.deletes) == 2
    assert not vm.stops


def test_container_launch_error_on_reused_vm_still_preserves_prior_work(vm):
    """A reused VM that already ran a job keeps its boot disk if a later launch fails."""
    with vm.app.reuse_workers(**LIMITS):
        vm.fn.remote()
        vm.fail = ContainerLaunchError("launch failed", exit_code=127, backend="gcp")
        with pytest.raises(ContainerLaunchError):
            vm.fn.remote()

    assert len(vm.creates) == 1
    assert len(vm.stops) == 1
    assert not vm.deletes
