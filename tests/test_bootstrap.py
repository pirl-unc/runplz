"""In-container bootstrap tests — simulate what a backend runs inside
a container: set RUNPLZ_* env vars, then invoke runplz._bootstrap.main().
"""

import json
import os
import runpy
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

from runplz import App, Image, _bootstrap
from runplz.storage.runtime import build_bootstrap_env, read_rpc_result


def _user_job(tmp_path: Path) -> Path:
    script = tmp_path / "job.py"
    script.write_text(
        textwrap.dedent("""
        from runplz import App, Image
        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        CALLS = []

        @app.function(image=image)
        def echo(x, mult=1):
            CALLS.append((x, mult))
            return x * mult

        @app.local_entrypoint()
        def main():
            echo.remote(21)
    """)
    )
    return script


def _env_for(script, function, args=None, kwargs=None):
    return {
        "RUNPLZ_SCRIPT": str(script),
        "RUNPLZ_FUNCTION": function,
        "RUNPLZ_ARGS": json.dumps(args or []),
        "RUNPLZ_KWARGS": json.dumps(kwargs or {}),
    }


def test_bootstrap_loads_and_runs_user_function(tmp_path, capsys):
    script = _user_job(tmp_path)
    env = _env_for(script, "echo", args=[7], kwargs={"mult": 6})
    with mock.patch.dict("os.environ", env, clear=False):
        _bootstrap.main()
    # Function returned 42, bootstrap emits a sentinel.
    assert "[runplz] result: 42" in capsys.readouterr().out


def test_host_can_collect_worker_files_before_and_after_replacement(tmp_path, monkeypatch):
    from runplz import metrics, storage

    out = tmp_path / "out"
    meta = out / ".runplz"
    meta.mkdir(parents=True)
    metrics.atomic_write_json(meta / "run.json", {"run_id": "private"})
    metrics.atomic_write_json(tmp_path / "result.json", {})
    user_file = out / "private"
    user_file.touch(mode=0o600)
    dest = storage.output(str(tmp_path / "published"))
    env = dict(
        _env_for(_user_job(tmp_path), "echo", args=[42]),
        RUNPLZ_OUT=str(out),
        RUNPLZ_VOLUMES="[]",
        RUNPLZ_INPUT_CACHE=str(tmp_path / "cache"),
        RUNPLZ_OUTPUTS=json.dumps([dest.to_dict()]),
    )
    expected = {"metrics.json", "publication.json", "result.json", "cache.json"}
    for name in expected:
        # A same-user run should not share the user's return value.
        assert metrics.atomic_write_json(meta / name, {}).stat().st_mode & 0o777 == 0o600
    replaced = set()
    replace = os.replace

    def observe(src, target):
        if Path(target).parent == meta:
            assert Path(src).stat().st_mode & 0o777 == 0o644
            replaced.add(Path(target).name)
        return replace(src, target)

    monkeypatch.setattr(os, "replace", observe)
    # Simulate a bind mount owned by a different UID from the worker.
    monkeypatch.setattr(os, "geteuid", lambda: out.stat().st_uid + 1)
    with mock.patch.dict(os.environ, env):
        _bootstrap.main()
    assert replaced == expected
    for name in expected:
        assert (meta / name).stat().st_mode & 0o777 == 0o644
    for path in (meta / "run.json", tmp_path / "result.json", user_file):
        assert path.stat().st_mode & 0o777 == 0o600
    assert read_rpc_result(out) == (True, 42)
    assert storage.read_publication_receipt(meta / "publication.json").delivery_ok
    assert metrics.read_run_metrics(out)["exit_code"] == 0


def test_bootstrap_runs_function_registered_only_in_driver(tmp_path):
    """The worker imports a plain module without the driver's App (#485)."""
    script = tmp_path / "workers.py"
    script.write_text("def scale(x, *, factor):\n    return {'value': x * factor}\n")
    worker = runpy.run_path(str(script))["scale"]
    app = App("driver")
    registered = app.function(image=Image.from_registry("python:3.12-slim"))(worker)
    out = tmp_path / "out"
    env = build_bootstrap_env(
        script_path=registered.module_file,
        function_name=registered.name,
        args=[7],
        kwargs={"factor": 6},
        out_path=str(out),
    )
    proc = subprocess.run(
        [sys.executable, "-m", "runplz._bootstrap"],
        cwd=tmp_path,
        env={
            **env,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "PATH": os.defpath,
            "HOME": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert read_rpc_result(out) == (True, {"value": 42})


def test_bootstrap_does_not_retry_when_local_raises(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(
        textwrap.dedent("""
        def worker():
            raise AssertionError("unexpected second invocation")

        def local():
            raise AttributeError("worker failure")

        worker.local = local
        """)
    )
    env = {**_env_for(script, "worker"), "RUNPLZ_OUT": str(tmp_path / "out")}
    with mock.patch.dict(os.environ, env), pytest.raises(AttributeError, match="worker failure"):
        _bootstrap.main()


def test_bootstrap_rejects_non_callable_target(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("worker = 42\n")
    env = {**_env_for(script, "worker"), "RUNPLZ_OUT": str(tmp_path / "out")}
    with mock.patch.dict(os.environ, env), pytest.raises(TypeError, match="worker.*not callable"):
        _bootstrap.main()


def test_bootstrap_missing_script_raises(tmp_path):
    env = _env_for(tmp_path / "nope.py", "echo")
    with mock.patch.dict("os.environ", env, clear=False):
        # spec_from_file_location returns None for a nonexistent path in
        # some configurations; either RuntimeError or FileNotFoundError
        # is acceptable.
        with pytest.raises((RuntimeError, FileNotFoundError)):
            _bootstrap.main()


def test_bootstrap_missing_function_raises(tmp_path):
    script = _user_job(tmp_path)
    env = _env_for(script, "no_such_function")
    with mock.patch.dict("os.environ", env, clear=False):
        with pytest.raises(RuntimeError, match="no_such_function"):
            _bootstrap.main()


def test_bootstrap_default_args_and_kwargs(tmp_path, capsys):
    script = tmp_path / "job.py"
    script.write_text(
        textwrap.dedent("""
        from runplz import App, Image
        app = App("t")

        @app.function(image=Image.from_registry("ubuntu:22.04"))
        def zero_arg():
            return "hello"

        @app.local_entrypoint()
        def main():
            zero_arg.remote()
    """)
    )
    env = {
        "RUNPLZ_SCRIPT": str(script),
        "RUNPLZ_FUNCTION": "zero_arg",
        # Intentionally omit RUNPLZ_ARGS / RUNPLZ_KWARGS — defaults apply.
    }
    with mock.patch.dict("os.environ", env, clear=False):
        _bootstrap.main()
    assert "[runplz] result: 'hello'" in capsys.readouterr().out


@pytest.mark.parametrize(
    "definition",
    [
        "async def work(): return 10",
        "def work(): yield 10",
        "async def work(): yield 10",
        "def work(): return hidden()",
    ],
)
@pytest.mark.parametrize("decorated", [True, False])
def test_lazy_worker_never_reports_success(tmp_path, definition, decorated):
    script = tmp_path / "job.py"
    prefix = """
from runplz import App, Image
app = App("lazy")
async def hidden(): return 10
"""
    if decorated:
        prefix += '@app.function(image=Image.from_registry("python"))\n'
    script.write_text(prefix + definition)
    out = tmp_path / "out"
    out.mkdir()
    env = {**_env_for(script, "work"), "RUNPLZ_OUT": str(out)}
    with mock.patch.dict(os.environ, env), pytest.raises(TypeError, match="synchronous"):
        _bootstrap.main()
    assert not (out / ".runplz/result.json").exists()
    assert json.loads((out / ".runplz/metrics.json").read_text())["backend_state"] == "failed"


@pytest.mark.parametrize(
    "definition",
    ["async def work(x): return x", "def work(x): yield x", "async def work(x): yield x"],
)
def test_reject_lazy_worker_before_preparing_backend(tmp_path, definition):
    script = tmp_path / "job.py"
    script.write_text(definition)
    app = App("lazy")
    work = app.function(image=Image.from_registry("python"))(runpy.run_path(str(script))["work"])
    app.bind("local", repo_root=tmp_path)
    with mock.patch("runplz.backends.local.prepare_fanout") as prepare:
        with pytest.raises(TypeError, match="synchronous"):
            work.map([1])
        prepare.assert_not_called()


@pytest.mark.parametrize("collision", ["", "def work(): return 'wrong'"])
def test_nested_registration_keeps_local_but_refuses_remote(tmp_path, collision):
    script = tmp_path / "job.py"
    script.write_text(
        collision
        + """
def factory():
    def work():
        return "nested"
    return work
"""
    )
    app = App("nested")
    work = app.function(image=Image.from_registry("python"))(
        runpy.run_path(str(script))["factory"]()
    )
    assert work.local() == "nested"
    app.bind("local", repo_root=tmp_path)
    with mock.patch("runplz.backends.local.run") as run:
        with pytest.raises(ValueError, match="module level"):
            work.remote()
        with pytest.raises(ValueError, match="module level"):
            work.spawn()
        run.assert_not_called()
