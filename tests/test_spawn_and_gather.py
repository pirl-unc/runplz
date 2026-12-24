"""Tests for non-blocking Function.spawn(), RemoteFuture, GatherError, and gather() (#265)."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import runplz
from runplz import (
    App,
    GatherError,
    Image,
    OutOfMemoryError,
    RemoteFuture,
    Retries,
    SlurmConfig,
    gather,
)
from runplz.backends import local as local_backend
from runplz.backends import registry, slurm, ssh_common
from runplz.storage.runtime import write_rpc_result


def _make_script(tmp_path: Path) -> Path:
    script = tmp_path / "pipeline.py"
    script.write_text("# dummy script\n", encoding="utf-8")
    return script


def _bind_fake_backend(monkeypatch, app: App, repo: Path, run_fn, *, name: str = "local"):
    fake_mod = SimpleNamespace(run=run_fn)
    monkeypatch.setattr(registry, "load", lambda backend_name: fake_mod)
    app.bind(name, repo_root=repo)
    return fake_mod


def test_top_level_exports():
    assert runplz.RemoteFuture is RemoteFuture
    assert runplz.GatherError is GatherError
    assert runplz.gather is gather


def test_spawn_and_gather_concurrent_heterogeneous_wave(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("wave-dag")
    img = Image.from_registry("python:3.11-slim")

    @app.function(
        image=img,
        gpu="L40S",
        min_memory=64,
        backend_config={"slurm": {"partition": "gpu-l40"}},
    )
    def stage_gpu(sample: str):
        return f"gpu:{sample}"

    @app.function(image=img, min_cpu=8, min_memory=32)
    def stage_cpu_a(sample: str):
        return f"cpu_a:{sample}"

    @app.function(image=img, min_cpu=4, min_memory=16)
    def stage_cpu_b(sample: str):
        return f"cpu_b:{sample}"

    for fn in (stage_gpu, stage_cpu_a, stage_cpu_b):
        fn.module_file = str(script)

    # Barrier(3) proves all three stages execute concurrently in the wave.
    barrier = threading.Barrier(3, timeout=5.0)
    seen: list[tuple[str, str, str | None]] = []
    seen_lock = threading.Lock()

    def fake_run(app_arg, fn, args, kwargs, **call_kwargs):
        out_dir = (tmp_path / call_kwargs["outputs_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        barrier.wait()
        with seen_lock:
            seen.append((fn.name, str(out_dir), fn.gpu))
        return fn.fn(*args, **kwargs)

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    f_gpu = stage_gpu.spawn("s1")
    f_a = stage_cpu_a.spawn("s1")
    f_b = stage_cpu_b.spawn("s1")

    assert isinstance(f_gpu, RemoteFuture)
    assert f_gpu.function is stage_gpu
    assert f_gpu.args == ("s1",)
    assert f_gpu.kwargs == {}
    assert len({f_gpu.outputs_dir, f_a.outputs_dir, f_b.outputs_dir}) == 3
    assert all(f.outputs_dir.parent == (tmp_path / "out").resolve() for f in (f_gpu, f_a, f_b))

    results = gather(f_gpu, f_a, f_b)
    assert results == ["gpu:s1", "cpu_a:s1", "cpu_b:s1"]
    assert len(seen) == 3
    assert all(f.done() for f in (f_gpu, f_a, f_b))
    assert all(f.attempts == 1 for f in (f_gpu, f_a, f_b))
    assert all(f.metrics is not None for f in (f_gpu, f_a, f_b))
    assert f_gpu.metrics_summary() is not None
    assert "state='done'" in repr(f_gpu)
    app.shutdown_spawn_pool()


def test_gather_accepts_iterable_generator_and_empty(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("iter-dag")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def double(n: int):
        return n * 2

    double.module_file = str(script)

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        (tmp_path / call_kwargs["outputs_dir"]).mkdir(parents=True, exist_ok=True)
        return fn.fn(*args, **kwargs)

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    assert gather() == []
    assert gather([]) == []

    futures_list = [double.spawn(i) for i in range(4)]
    assert gather(futures_list) == [0, 2, 4, 6]
    assert gather(double.spawn(i) for i in (5, 6)) == [10, 12]
    assert futures_list[0].result() == 0
    assert futures_list[0].exception() is None
    app.shutdown_spawn_pool()


def test_gather_waits_for_all_siblings_before_raising_single_failure(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("wait-all")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def fast_oom():
        return None

    @app.function(image=img)
    def slow_ok():
        return "finished"

    fast_oom.module_file = str(script)
    slow_ok.module_file = str(script)

    slow_done = threading.Event()

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        (tmp_path / call_kwargs["outputs_dir"]).mkdir(parents=True, exist_ok=True)
        if fn.name == "fast_oom":
            raise OutOfMemoryError("cgroup OOM", backend="slurm", exit_code=137)
        time.sleep(0.08)
        slow_done.set()
        return "finished"

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    f_fail = fast_oom.spawn()
    f_ok = slow_ok.spawn()

    with pytest.raises(OutOfMemoryError, match="cgroup OOM"):
        gather(f_fail, f_ok)

    # Critical: sibling job completed cleanly before gather() raised!
    assert slow_done.is_set()
    assert f_ok.done()
    assert f_ok.get() == "finished"
    assert isinstance(f_fail.exception(), OutOfMemoryError)
    assert "state='failed'" in repr(f_fail)
    assert f_fail.metrics is not None
    assert f_fail.metrics["backend_state"] == "failed"
    app.shutdown_spawn_pool()


def test_gather_multiple_failures_raises_gather_error_and_return_exceptions(
    tmp_path: Path, monkeypatch
):
    script = _make_script(tmp_path)
    app = App("multi-fail")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def stage(idx: int):
        return idx

    stage.module_file = str(script)

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        (tmp_path / call_kwargs["outputs_dir"]).mkdir(parents=True, exist_ok=True)
        idx = args[0]
        if idx % 2 == 0:
            raise ValueError(f"bad-{idx}")
        return idx * 10

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    # 7 failing futures tests the (+N more) summary truncation too.
    futures = [stage.spawn(i) for i in range(13)]
    with pytest.raises(GatherError) as exc_info:
        gather(futures)

    err = exc_info.value
    assert len(err.futures) == 13
    assert len(err.failures) == 7
    assert "(+2 more)" in str(err)

    mixed = gather(futures, return_exceptions=True)
    assert mixed[1] == 10
    assert isinstance(mixed[0], ValueError)
    assert str(mixed[0]) == "bad-0"
    app.shutdown_spawn_pool()


def test_spawn_with_retries_and_oom_memory_escalation(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("retry-spawn")
    img = Image.from_registry("python:3.11-slim")

    @app.function(
        image=img,
        min_memory=16,
        retries=Retries(2, delay=0, memory_multiplier=2.0, max_memory=64),
    )
    def heavy(name: str):
        return name

    heavy.module_file = str(script)

    seen_mem: list[float | None] = []

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        out_dir = (tmp_path / call_kwargs["outputs_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        seen_mem.append(fn.min_memory)
        if len(seen_mem) == 1:
            (out_dir / "stale.txt").write_text("partial", encoding="utf-8")
            raise OutOfMemoryError("oom on attempt 1", backend="slurm")
        # Stale output from failed attempt was cleaned before retry.
        assert not (out_dir / "stale.txt").exists()
        return {"ok": args[0], "mem": fn.min_memory}

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    fut = heavy.spawn("sample-1", outputs_subdir="wave1/heavy")
    assert fut.outputs_dir == (tmp_path / "out" / "wave1" / "heavy").resolve()
    val = fut.get()
    assert val == {"ok": "sample-1", "mem": 32.0}
    assert seen_mem == [16, 32.0]
    (archived,) = fut.outputs_dir.parent.glob("heavy.attempt-1-*")
    assert (archived / "stale.txt").read_text() == "partial"
    assert fut.attempts == 2
    assert fut.metrics is not None
    assert fut.metrics["attempts"] == 2
    # Original Function was not mutated.
    assert heavy.min_memory == 16
    app.shutdown_spawn_pool()


def test_spawn_respects_user_parameter_names_and_detached_mode(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("params-spawn", slurm_config=SlurmConfig(detach=True))
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img, retries=Retries(2, delay=0))
    def custom_fn(retries: int, outputs_subdir: str):
        return {"retries": retries, "outputs_subdir": outputs_subdir}

    custom_fn.module_file = str(script)

    captured: list[tuple[list, dict, str]] = []

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        captured.append((list(args), dict(kwargs), call_kwargs["outputs_dir"]))
        return {"job_id": "12345", **kwargs}

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run, name="slurm")

    fut = custom_fn.spawn(retries=7, outputs_subdir="user-val")
    res = fut.get()
    assert res == {"job_id": "12345", "retries": 7, "outputs_subdir": "user-val"}
    assert captured[0][1] == {"retries": 7, "outputs_subdir": "user-val"}
    # Since outputs_subdir belonged to fn_params, runplz still auto-generated a spawn subdir.
    assert "spawn-custom_fn-" in captured[0][2]
    assert fut.attempts == 1
    app.shutdown_spawn_pool()


def test_timeouts_cancel_and_repr_states(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("timeout-spawn")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def blocker():
        return "unblocked"

    blocker.module_file = str(script)
    release = threading.Event()
    started = threading.Event()

    def fake_run(_app, fn, args, kwargs, **call_kwargs):
        started.set()
        release.wait(timeout=5.0)
        return "unblocked"

    _bind_fake_backend(monkeypatch, app, tmp_path, fake_run)

    f = blocker.spawn()
    assert started.wait(timeout=2.0)
    assert f.running()
    assert "state='running'" in repr(f)

    with pytest.raises(TimeoutError):
        f.get(timeout=0.01)
    with pytest.raises(TimeoutError):
        f.exception(timeout=0.01)
    with pytest.raises(TimeoutError, match="timed out"):
        gather(f, timeout=0.01)

    release.set()
    assert f.get(timeout=2.0) == "unblocked"

    # Pending & cancelled RemoteFuture states via an explicit Future.
    pending_fut: concurrent.futures.Future[object] = concurrent.futures.Future()
    rf = RemoteFuture(
        function=blocker,
        args=(),
        kwargs={},
        outputs_dir=tmp_path / "out" / "manual",
        future=pending_fut,
    )
    assert "state='pending'" in repr(rf)
    assert rf.cancel() is True
    assert rf.cancelled() is True
    assert "state='cancelled'" in repr(rf)
    app.shutdown_spawn_pool()


def test_gather_timeout_truncates_many_pending_names(tmp_path: Path):
    script = _make_script(tmp_path)
    app = App("many-pending")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def slow():
        return None

    slow.module_file = str(script)
    raw = [concurrent.futures.Future() for _ in range(7)]
    rfs = [
        RemoteFuture(function=slow, args=(), kwargs={}, outputs_dir=tmp_path, future=f) for f in raw
    ]
    with pytest.raises(TimeoutError, match=r"\(\+2 more\)"):
        gather(rfs, timeout=0.0)


def test_spawn_and_gather_validation_errors(tmp_path: Path, monkeypatch):
    script = _make_script(tmp_path)
    app = App("val-spawn")
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img)
    def fn(x):
        return x

    fn.module_file = str(script)

    # Unbound app fails fast before spawning.
    with pytest.raises(RuntimeError, match="no backend is selected"):
        fn.spawn(1)

    _bind_fake_backend(monkeypatch, app, tmp_path, lambda *a, **kw: None)

    with pytest.raises(TypeError, match="JSON-serializable"):
        fn.spawn(object())

    with pytest.raises(ValueError, match="safe relative path"):
        fn.spawn(1, outputs_subdir="../escape")

    with pytest.raises(ValueError, match="safe relative path string"):
        fn.spawn(1, outputs_subdir=123)

    with pytest.raises(ValueError, match="retries"):
        fn.spawn(1, retries=-1)

    with pytest.raises(ValueError, match="return_exceptions"):
        gather([], return_exceptions="yes")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="timeout"):
        gather([], timeout=-1)

    with pytest.raises(ValueError, match="timeout"):
        gather([], timeout=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="RemoteFuture"):
        gather("not-a-future")

    with pytest.raises(TypeError, match="RemoteFuture"):
        gather(123)

    with pytest.raises(TypeError, match="item 0 must be a RemoteFuture"):
        gather([123])

    f = fn.spawn(1)
    assert f.get() is None
    with pytest.raises(ValueError, match="timeout"):
        f.get(timeout=-0.5)
    with pytest.raises(ValueError, match="timeout"):
        f.exception(timeout=False)  # type: ignore[arg-type]
    app.shutdown_spawn_pool()
    # Pool recreates lazily after shutdown.
    f2 = fn.spawn(2)
    assert f2.get() is None
    app.shutdown_spawn_pool()


def test_local_and_ssh_build_locks_serialize_concurrent_builds(tmp_path: Path, monkeypatch):
    img = Image.from_registry("python:3.11-slim")
    active = 0
    max_active = 0
    guard = threading.Lock()

    def slow_subprocess_run(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        cmd = args[0]
        Path(cmd[cmd.index("--iidfile") + 1]).write_text("sha256:" + "a" * 64)
        time.sleep(0.05)
        with guard:
            active -= 1
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(local_backend.subprocess, "run", slow_subprocess_run)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(local_backend._build_image, img, tmp_path, "runplz-test-tag")
            for _ in range(4)
        ]
        for f in futs:
            f.result()
    assert max_active == 1

    # Same verification for ssh_common.build_image on a shared target.
    active = 0
    max_active = 0

    def slow_ssh_exec(target, cmd, ssh_opts=None):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1

    monkeypatch.setattr(ssh_common, "ssh_exec", slow_ssh_exec)
    monkeypatch.setattr(ssh_common, "_record_remote_event", lambda *a, **kw: None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(ssh_common.build_image, "shared-box", img) for _ in range(4)]
        for f in futs:
            f.result()
    assert max_active == 1


def test_spawn_heterogeneous_slurm_wave_routes_partitions_concurrently(tmp_path: Path, monkeypatch):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    script = _make_script(repo_root)
    slurm_work = tmp_path / "slurm-work"
    app = App(
        "slurm-wave",
        slurm_config=SlurmConfig(
            partition="general",
            gpu_partition="l40-gpu",
            gpu_qos="gpu_access",
            runtime="host",
            work_dir=str(slurm_work),
            poll_interval_s=0.01,
        ),
    )
    img = Image.from_registry("python:3.11-slim")

    @app.function(image=img, gpu="L40S", min_memory=64)
    def gpu_stage(x: int):
        return x

    @app.function(image=img, min_cpu=4, min_memory=16)
    def cpu_stage(x: int):
        return x

    gpu_stage.module_file = str(script)
    cpu_stage.module_file = str(script)
    app.bind("slurm", repo_root=repo_root)

    submit_barrier = threading.Barrier(2, timeout=5.0)
    submitted_scripts: dict[str, str] = {}
    submit_lock = threading.Lock()
    job_counter = 100

    def fake_exec_cluster(cmd, *, host=None, ssh_opts=None, check=True, input_text=None):
        nonlocal job_counter
        if cmd and cmd[0] == "sbatch":
            script_path = Path(cmd[-1])
            text = script_path.read_text(encoding="utf-8")
            submit_barrier.wait()
            with submit_lock:
                job_counter += 1
                jid = str(job_counter)
                submitted_scripts[jid] = text
            run_dir = script_path.parent
            fn_marker = "gpu_stage" if "gpu_stage" in text else "cpu_stage"
            write_rpc_result(run_dir / "out", f"ok:{fn_marker}")
            return SimpleNamespace(returncode=0, stdout=f"{jid}\n", stderr="")
        if cmd and cmd[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd and cmd[0] == "sacct":
            jid = "101"
            for idx, arg in enumerate(cmd):
                if arg == "-j" and idx + 1 < len(cmd):
                    jid = cmd[idx + 1]
                    break
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    f"{jid}|COMPLETED|0:0|5||00:00:08|4|16G|node01\n"
                    f"{jid}.batch|COMPLETED|0:0|5|102400K|00:00:08|4|16G|node01\n"
                ),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(slurm, "_exec_cluster", fake_exec_cluster)

    f_gpu = gpu_stage.spawn(1)
    f_cpu = cpu_stage.spawn(2)
    out = gather(f_gpu, f_cpu)

    assert out == ["ok:gpu_stage", "ok:cpu_stage"]
    assert len(submitted_scripts) == 2
    all_scripts = list(submitted_scripts.values())
    assert any(
        "#SBATCH --partition=l40-gpu" in s and "#SBATCH --qos=gpu_access" in s for s in all_scripts
    )
    assert any("#SBATCH --partition=general" in s and "--qos=" not in s for s in all_scripts)
    assert f_gpu.outputs_dir.is_relative_to(repo_root)
    assert f_cpu.outputs_dir.is_relative_to(repo_root)
    assert f_gpu.metrics is not None and f_gpu.metrics["max_rss_mb"] == 100.0
    assert f_cpu.metrics is not None and f_cpu.metrics["max_rss_mb"] == 100.0
    app.shutdown_spawn_pool()


def test_gather_cancelled_spawn_without_executor_ack(tmp_path, monkeypatch):
    app = App("cancel")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def task():
        pass

    task.module_file = str(_make_script(tmp_path))
    monkeypatch.setattr("runplz.app._DEFAULT_SPAWN_MAX_CONCURRENCY", 1)
    _bind_fake_backend(monkeypatch, app, tmp_path, lambda *a, **kw: pytest.fail("unexpected run"))
    release = threading.Event()
    app._get_spawn_executor().submit(release.wait, 5)
    try:
        pending = task.spawn()
        assert pending.cancel() and pending.cancelled() and pending.done()
        with pytest.raises(concurrent.futures.CancelledError):
            gather(pending, timeout=0)
        results = gather(pending, pending, timeout=0, return_exceptions=True)
        assert len(results) == 2
        assert all(isinstance(exc, concurrent.futures.CancelledError) for exc in results)
    finally:
        release.set()
        app.shutdown_spawn_pool()


def test_gather_cancellation_during_wait_preserves_siblings(tmp_path):
    waiting = threading.Event()

    class WaitingFuture(concurrent.futures.Future):
        def exception(self, timeout=None):
            waiting.set()
            return super().exception(timeout)

    def remote(raw):
        return RemoteFuture(
            function=SimpleNamespace(name="work"),
            args=(),
            kwargs={},
            outputs_dir=tmp_path,
            future=raw,
        )

    cancelled = remote(WaitingFuture())
    sibling = concurrent.futures.Future()
    active = remote(sibling)
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        call = executor.submit(gather, cancelled, active, active, return_exceptions=True, timeout=3)
        try:
            assert waiting.wait(1)
            assert cancelled.cancel()
            assert not call.done()
            with pytest.raises(TimeoutError, match="1/2"):
                gather(cancelled, active, timeout=0)
        finally:
            sibling.set_result("finished")
        values = call.result(timeout=1)
    assert isinstance(values[0], concurrent.futures.CancelledError)
    assert values[1:] == ["finished", "finished"]


def test_gather_preserves_task_timeout_exception(tmp_path):
    raw = concurrent.futures.Future()
    error = TimeoutError("task timed out")
    raw.set_exception(error)
    handle = RemoteFuture(
        function=SimpleNamespace(name="work"), args=(), kwargs={}, outputs_dir=tmp_path, future=raw
    )
    with pytest.raises(TimeoutError) as caught:
        gather(handle, timeout=0)
    assert caught.value is error


def test_gather_shares_deadline(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=1.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr("runplz.app.time", clock)
    observed = []

    class TimedFuture(concurrent.futures.Future):
        def exception(self, timeout=None):
            observed.append(timeout)
            clock.now += 1.0
            self.set_result(len(observed))
            return super().exception(timeout)

    handles = [
        RemoteFuture(
            function=SimpleNamespace(name="work"),
            args=(),
            kwargs={},
            outputs_dir=tmp_path,
            future=TimedFuture(),
        )
        for _ in range(2)
    ]
    assert gather(handles, timeout=2.0) == [1, 2]
    assert observed == [2.0, 1.0]
