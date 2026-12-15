"""Tests for Function.map and Function.starmap horizontal scale-out (#207)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import App, Image, MapError, ShardResult
from runplz.backends import cloudflare, registry


def _make_bound_fn(tmp_path: Path, backend: str = "local"):
    script = tmp_path / "job.py"
    script.write_text("from runplz import App, Image\n")
    app = App("fanout")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def process(shard: int, scale: int = 1):
        return shard * scale

    process.module_file = str(script)
    app.bind(backend, outputs_dir="out", repo_root=tmp_path)
    return app, process


def test_map_preserves_order_and_isolates_shard_output_dirs(tmp_path):
    app, fn = _make_bound_fn(tmp_path)
    seen_out_dirs: list[str] = []
    lock = threading.Lock()

    def fake_run(app_obj, function, args, kwargs, *, outputs_dir="out", **_kw):
        # Delay earlier shards more so completion order is reversed relative to input order.
        time.sleep(0.01 * (5 - args[0]))
        with lock:
            seen_out_dirs.append(outputs_dir)
        out_path = (app_obj.repo_root / outputs_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "val.txt").write_text(f"{args[0]}:{args[1]}\n")
        return args[0] * args[1]

    fake_mod = SimpleNamespace(run=fake_run)
    with mock.patch.object(registry, "load", return_value=fake_mod):
        results = fn.map([0, 1, 2, 3, 4], [10, 20, 30, 40, 50], max_concurrency=4)

    assert [r.index for r in results] == [0, 1, 2, 3, 4]
    assert [r.value for r in results] == [0, 20, 60, 120, 200]
    assert all(r.ok for r in results)
    assert [r.args for r in results] == [(0, 10), (1, 20), (2, 30), (3, 40), (4, 50)]
    for i, r in enumerate(results):
        assert r.outputs_dir == (tmp_path / "out" / f"shard-{i:04d}").resolve()
        assert (r.outputs_dir / "val.txt").read_text() == f"{i}:{(i + 1) * 10}\n"
    # Shared backend kwargs must remain untouched.
    assert app._backend_kwargs["outputs_dir"] == "out"


def test_map_respects_max_concurrency_bound(tmp_path):
    _, fn = _make_bound_fn(tmp_path)
    active = 0
    peak = 0
    lock = threading.Lock()

    def fake_run(app_obj, function, args, kwargs, *, outputs_dir="out", **_kw):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return args[0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        results = fn.map(range(8), max_concurrency=2)

    assert [r.value for r in results] == list(range(8))
    assert peak <= 2


def test_map_sequential_when_max_concurrency_is_one(tmp_path):
    _, fn = _make_bound_fn(tmp_path)
    thread_ids: set[int] = set()

    def fake_run(app_obj, function, args, kwargs, *, outputs_dir="out", **_kw):
        thread_ids.add(threading.get_ident())
        return args[0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        results = fn.map([1, 2, 3], max_concurrency=1)

    assert [r.value for r in results] == [1, 2, 3]
    assert thread_ids == {threading.get_ident()}


def test_starmap_accepts_tuples_lists_and_kwarg_dicts(tmp_path):
    _, fn = _make_bound_fn(tmp_path)
    recorded: list[tuple[list, dict]] = []

    def fake_run(app_obj, function, args, kwargs, *, outputs_dir="out", **_kw):
        recorded.append((args, kwargs))
        return (args, kwargs)

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        results = fn.starmap(
            [(1, 2), [3, 4], {"shard": 5, "scale": 6}],
            max_concurrency=1,
            outputs_subdir_template="fold-{index}",
        )

    assert [r.value for r in results] == [
        ([1, 2], {}),
        ([3, 4], {}),
        ([], {"shard": 5, "scale": 6}),
    ]
    assert results[2].outputs_dir == (tmp_path / "out" / "fold-2").resolve()


def test_map_raises_map_error_by_default_and_returns_exceptions_when_opted_in(tmp_path):
    _, fn = _make_bound_fn(tmp_path)

    def fake_run(app_obj, function, args, kwargs, *, outputs_dir="out", **_kw):
        if args[0] % 2 == 1:
            raise RuntimeError(f"boom {args[0]}")
        return args[0]

    with mock.patch.object(registry, "load", return_value=SimpleNamespace(run=fake_run)):
        with pytest.raises(MapError, match="failed on 6/12 shard") as exc_info:
            fn.map(range(12), max_concurrency=3)
        assert "+1 more" in str(exc_info.value)
        assert len(exc_info.value.failures) == 6
        assert len(exc_info.value.results) == 12
        assert all(isinstance(r, ShardResult) for r in exc_info.value.results)

        results = fn.map(range(4), max_concurrency=2, return_exceptions=True)
        assert [r.ok for r in results] == [True, False, True, False]
        assert isinstance(results[1].error, RuntimeError)
        assert results[2].value == 2


def test_map_empty_iterable_returns_empty_list(tmp_path):
    _, fn = _make_bound_fn(tmp_path)
    with mock.patch.object(registry, "load", side_effect=AssertionError("should not run")):
        # Validation still checks registry.load, so return a dummy module whose run must not fire.
        pass
    dummy = SimpleNamespace(run=mock.Mock())
    with mock.patch.object(registry, "load", return_value=dummy):
        assert fn.map([]) == []
        assert fn.starmap([]) == []
    dummy.run.assert_not_called()


def test_map_validation_fails_fast_before_dispatch(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("from runplz import App, Image\n")
    app = App("unbound")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def work(x):
        return x

    work.module_file = str(script)

    # Unbound app
    with pytest.raises(RuntimeError, match="no backend is selected"):
        work.map([1, 2])

    app.bind("local", outputs_dir="out", repo_root=tmp_path)
    dummy = SimpleNamespace(run=mock.Mock())
    with mock.patch.object(registry, "load", return_value=dummy):
        with pytest.raises(ValueError, match="at least one iterable"):
            work.map()
        with pytest.raises(ValueError, match="max_concurrency"):
            work.map([1], max_concurrency=0)
        with pytest.raises(ValueError, match="max_concurrency"):
            work.map([1], max_concurrency=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="return_exceptions"):
            work.map([1], return_exceptions="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="outputs_subdir_template"):
            work.map([1], outputs_subdir_template="   ")
        with pytest.raises(ValueError, match="invalid outputs_subdir_template"):
            work.map([1], outputs_subdir_template="{missing}")
        with pytest.raises(ValueError, match="safe relative path"):
            work.map([1], outputs_subdir_template="../escape-{index}")
        with pytest.raises(ValueError, match="safe relative path"):
            work.map([1], outputs_subdir_template="/abs-{index}")
        with pytest.raises(ValueError, match="duplicate subdirectory"):
            work.map([1, 2], outputs_subdir_template="same")
        with pytest.raises(TypeError, match="JSON-serializable"):
            work.map([1, object()])
        with pytest.raises(TypeError, match="tuple/list of args or a dict"):
            work.starmap(["not-a-tuple"])
    dummy.run.assert_not_called()


def test_map_integrates_with_cloudflare_deploy_once_fanout(tmp_path):
    """End-to-end offline proof that fn.map() deploys once and fans out N Cloudflare runs."""
    import subprocess

    from test_cloudflare_backend import _FakeCloudflareServer, _make_fake_wrangler

    cloudflare.clear_deploy_cache()
    server = _FakeCloudflareServer()
    calls, fake_run = _make_fake_wrangler(server)
    try:
        app, fn = _make_bound_fn(tmp_path, backend="cloudflare")
        with (
            mock.patch.object(cloudflare.subprocess, "run", side_effect=fake_run),
            mock.patch.object(cloudflare.urllib.request, "urlopen", side_effect=server.urlopen),
            mock.patch.object(cloudflare.time, "sleep", return_value=None),
        ):
            results = fn.starmap(
                [{"shard": i, "scale": 10} for i in range(5)],
                max_concurrency=5,
            )

        assert len(results) == 5
        assert all(r.ok for r in results)
        assert sum(1 for c in calls if c[:2] == ["wrangler", "deploy"]) == 1
        assert len(server.started_runs) == 5
        assert len(server.destroyed_runs) == 5
        for i, r in enumerate(results):
            assert (r.outputs_dir / "result.txt").read_text() == "hello cf\n"
            assert r.outputs_dir == (tmp_path / "out" / f"shard-{i:04d}").resolve()
        # Keep subprocess import used for ruff
        assert subprocess.CompletedProcess is not None
    finally:
        cloudflare.clear_deploy_cache()
        server.close()


def test_map_retries_transient_failures_and_cleans_stale_shard_dir(tmp_path):
    from runplz import app as app_mod

    app, work = _make_bound_fn(tmp_path)
    seen_attempts: dict[int, int] = {}

    def fake_run(_app, _fn, args, kwargs, *, outputs_dir="out"):
        x = args[0]
        seen_attempts[x] = seen_attempts.get(x, 0) + 1
        out_path = (tmp_path / outputs_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        if x == 1 and seen_attempts[x] < 3:
            (out_path / "stale.tmp").write_text("partial", encoding="utf-8")
            raise RuntimeError("transient spot preemption")
        if x == 2:
            raise ValueError("non-retriable user bug")
        assert not (out_path / "stale.tmp").exists()
        (out_path / "ok.txt").write_text(f"val={x}", encoding="utf-8")
        return x * 10

    from types import SimpleNamespace

    dummy = SimpleNamespace(run=fake_run)
    sleeps: list[float] = []
    with (
        mock.patch.object(registry, "load", return_value=dummy),
        mock.patch.object(app_mod.time, "sleep", side_effect=sleeps.append),
    ):
        results = work.map(
            [0, 1, 2],
            max_concurrency=1,
            retries=2,
            retry_delay=0.5,
            retry_backoff=2.0,
            return_exceptions=True,
        )

    assert results[0].ok and results[0].value == 0 and results[0].attempts == 1
    assert results[1].ok and results[1].value == 10 and results[1].attempts == 3
    assert not results[2].ok and isinstance(results[2].error, ValueError)
    # ValueError is NOT retried by default
    assert results[2].attempts == 1
    assert len(sleeps) == 2
    assert sleeps[1] >= sleeps[0] * 1.0  # exponential growth (with jitter)

    # Custom retry_on and validation errors
    with mock.patch.object(registry, "load", return_value=dummy):
        with pytest.raises(ValueError, match="retries"):
            work.map([0], retries=-1)
        with pytest.raises(ValueError, match="retries"):
            work.map([0], retries=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="retry_delay"):
            work.map([0], retry_delay=-0.1)
        with pytest.raises(ValueError, match="retry_backoff"):
            work.map([0], retry_backoff=0.5)
        with pytest.raises(ValueError, match="retry_on"):
            work.map([0], retry_on=())
        with pytest.raises(ValueError, match="retry_on"):
            work.map([0], retry_on=(int,))  # type: ignore[arg-type]
        res_custom = work.starmap(
            [(2,)],
            retries=1,
            retry_delay=0,
            retry_on=(ValueError,),
            return_exceptions=True,
        )
        assert res_custom[0].attempts == 2
