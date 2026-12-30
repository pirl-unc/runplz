"""CLI entry-point coverage.

Exercises argparse parsing, script discovery, App-loading, backend
selection plumbing, and the entrypoint dispatch — without actually
touching any real backend.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

from runplz import cli


def _write_job(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "job.py"
    script.write_text(textwrap.dedent(body))
    return script


def test_cli_script_not_found_errors(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["local", str(tmp_path / "does-not-exist.py")])
    err = capsys.readouterr().err
    assert "script not found" in err


def test_cli_brev_without_instance_threads_none_for_ephemeral(tmp_path):
    """3.6: `runplz brev script.py` without --instance is valid now; the
    backend interprets instance=None as ephemeral mode."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    captured = {}
    with mock.patch(
        "runplz.backends.brev.run",
        lambda app, function, args, kwargs, **kw: captured.update({"kw": kw}),
    ):
        cli.main(["brev", str(script)])
    assert captured["kw"]["instance"] is None


def test_cli_rejects_script_with_no_app(tmp_path):
    script = _write_job(tmp_path, "x = 1\n")
    with pytest.raises(SystemExit, match="No App found"):
        cli.main(["local", str(script)])


def test_cli_rejects_script_with_multiple_apps(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App
        a = App("one")
        b = App("two")
        """,
    )
    with pytest.raises(SystemExit, match="Multiple Apps found"):
        cli.main(["local", str(script)])


def test_cli_rejects_script_with_multiple_functions_and_no_entrypoint(tmp_path, capsys):
    """A single @app.function auto-runs as the entrypoint (3.14.0+), but
    multiple functions remain ambiguous and must be explicit."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image
        app = App("t")
        image = Image.from_registry("ubuntu:22.04")
        @app.function(image=image)
        def first(): pass
        @app.function(image=image)
        def second(): pass
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", str(script)])
    err = capsys.readouterr().err
    assert "@app.local_entrypoint" in err
    assert "first" in err and "second" in err


def test_cli_rejects_script_with_no_function_and_no_entrypoint(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App
        app = App("t")
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", str(script)])
    assert "declares no @app.function" in capsys.readouterr().err


def test_cli_local_no_build_sets_flag(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn():
            return "ok"

        @app.local_entrypoint()
        def main():
            fn.remote()
        """,
    )
    # Mock out the local backend so we only inspect what kwargs it got.
    captured = {}

    def fake_local_run(app, function, args, kwargs, **backend_kwargs):
        captured["backend_kwargs"] = backend_kwargs
        return None

    with mock.patch("runplz.backends.local.run", fake_local_run):
        cli.main(["local", "--no-build", str(script)])

    assert captured["backend_kwargs"]["build"] is False
    assert captured["backend_kwargs"]["outputs_dir"] == "out"


def test_cli_outputs_dir_flag_is_forwarded(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    captured = {}
    with mock.patch(
        "runplz.backends.local.run",
        lambda app, function, args, kwargs, **kw: captured.update({"kw": kw}),
    ):
        cli.main(["local", "--outputs-dir", "artifacts", str(script)])
    assert captured["kw"]["outputs_dir"] == "artifacts"


def test_cli_ssh_requires_host(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["ssh", str(script)])
    err = capsys.readouterr().err
    # Names the CLI flag, not just the Python kwarg.
    assert "--host" in err and "needs a host" in err


def test_cli_ssh_threads_host_into_backend_kwargs(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    captured = {}
    with mock.patch(
        "runplz.backends.ssh.run",
        lambda app, function, args, kwargs, **kw: captured.update({"kw": kw}),
    ):
        cli.main(["ssh", "--host", "gpu.example.com", str(script)])
    assert captured["kw"]["host"] == "gpu.example.com"


def test_cli_host_rejected_on_non_ssh_backend(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", "--host", "x", str(script)])
    err = capsys.readouterr().err
    assert "--host" in err and "only applies to ssh/slurm backends" in err


def test_cli_modal_dispatches_to_modal_backend(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(): fn.remote()
        """,
    )
    called = []
    with mock.patch("runplz.backends.modal.run", lambda *a, **kw: called.append(True)):
        cli.main(["modal", str(script)])
    assert called == [True]


# -- entrypoint pass-through args (issue #31) ----------------------------


def test_cli_passes_typed_kwargs_to_entrypoint(tmp_path):
    """@local_entrypoint def main(steps: int = 100, dataset: str = 'small'):
    → CLI `--steps=1000 --dataset=big` maps to main(steps=1000, dataset='big')."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        received = {}

        @app.local_entrypoint()
        def main(steps: int = 100, dataset: str = "small", lr: float = 1e-3):
            received["steps"] = steps
            received["dataset"] = dataset
            received["lr"] = lr
        """,
    )
    called = {}
    # Stash `received` into our test scope by mocking local.run (which never
    # runs here since main() doesn't touch fn). Instead read it from the
    # loaded module after the CLI call.
    import sys as _sys

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script), "--steps=1000", "--dataset=big", "--lr=0.01"])
    mod = _sys.modules["_runplz_user_job"]
    called.update(mod.received)
    assert called == {"steps": 1000, "dataset": "big", "lr": 0.01}


def test_cli_entrypoint_uses_defaults_when_args_omitted(tmp_path):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        seen = {}

        @app.local_entrypoint()
        def main(steps: int = 42):
            seen["steps"] = steps
        """,
    )
    import sys as _sys

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script)])
    assert _sys.modules["_runplz_user_job"].seen == {"steps": 42}


def test_cli_entrypoint_missing_required_arg_errors(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(dataset: str):
            pass
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", str(script)])
    err = capsys.readouterr().err
    assert "--dataset" in err


def test_cli_entrypoint_type_mismatch_errors(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main(steps: int = 1):
            pass
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", str(script), "--steps=not-a-number"])
    err = capsys.readouterr().err
    assert "--steps" in err
    assert "int" in err


def test_cli_entrypoint_bool_flag_forms(tmp_path):
    """--flag = True, --no-flag = False, --flag=true/false explicit."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        seen = {}

        @app.local_entrypoint()
        def main(verbose: bool = False):
            seen["verbose"] = verbose
        """,
    )
    import sys as _sys

    for argv, expected in [
        (["local", str(script)], False),
        (["local", str(script), "--verbose"], True),
        (["local", str(script), "--no-verbose"], False),
        (["local", str(script), "--verbose=true"], True),
        (["local", str(script), "--verbose=no"], False),
    ]:
        with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
            cli.main(argv)
        assert _sys.modules["_runplz_user_job"].seen["verbose"] is expected, argv


def test_cli_entrypoint_optional_annotation_unwrapped(tmp_path):
    """Optional[int] should coerce to int, not choke on None default."""
    script = _write_job(
        tmp_path,
        """
        from typing import Optional
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        seen = {}

        @app.local_entrypoint()
        def main(steps: Optional[int] = None):
            seen["steps"] = steps
        """,
    )
    import sys as _sys

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script), "--steps=7"])
    assert _sys.modules["_runplz_user_job"].seen == {"steps": 7}

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script)])
    assert _sys.modules["_runplz_user_job"].seen == {"steps": None}


def test_cli_zero_arg_entrypoint_rejects_extras(tmp_path, capsys):
    """An entrypoint with no params shouldn't silently eat extra flags —
    it's almost always a typo."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("t")
        image = Image.from_registry("ubuntu:22.04")

        @app.function(image=image)
        def fn(): pass

        @app.local_entrypoint()
        def main():
            pass
        """,
    )
    with pytest.raises(SystemExit):
        cli.main(["local", str(script), "--foo=bar"])
    err = capsys.readouterr().err
    assert "takes no arguments" in err


def test_repo_root_walks_up_to_git(tmp_path):
    (tmp_path / ".git").mkdir()
    sub = tmp_path / "nested" / "deeper"
    sub.mkdir(parents=True)
    script = sub / "job.py"
    script.write_text("x = 1\n")
    assert cli.repo_root_for(script.resolve()) == tmp_path.resolve()


def test_repo_root_falls_back_to_script_parent_when_no_git(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("x = 1\n")
    assert cli.repo_root_for(script.resolve()) == tmp_path.resolve()


# ---------------------------------------------------------------------------
# the CLI and App.bind() enforce one set of rules


_PLAIN_JOB = """
    from runplz import App, Image

    app = App("t")

    @app.function(image=Image.from_registry("ubuntu:22.04"))
    def train():
        pass
"""


@pytest.mark.parametrize(
    "backend,config_attr",
    [("gcp", "gcp_config"), ("aws", "aws_config")],
)
def test_cli_says_what_is_missing_when_a_cloud_config_is_absent(
    tmp_path, capsys, backend, config_attr
):
    """Regression: the CLI had its own validation chain that never learned
    gcp/aws need a config, so this died on an AttributeError deep in the
    driver ('NoneType' object has no attribute 'machine_type')."""
    script = _write_job(tmp_path, _PLAIN_JOB)
    with pytest.raises(SystemExit):
        cli.main([backend, str(script), "--no-log-file"])
    err = capsys.readouterr().err
    assert config_attr in err
    assert "AttributeError" not in err
    assert "NoneType" not in err


def test_cli_binds_through_app_bind(tmp_path):
    """One validator, not two. The CLI must not hand-roll _backend again."""
    script = _write_job(tmp_path, _PLAIN_JOB)
    with mock.patch.object(cli, "repo_root_for", side_effect=cli.repo_root_for):
        with mock.patch("runplz.app.App.bind", autospec=True) as bind_mock:
            with pytest.raises((SystemExit, AttributeError, TypeError, RuntimeError)):
                cli.main(["local", str(script), "--no-log-file"])
    assert bind_mock.called, "the CLI should delegate backend selection to bind()"
    kwargs = bind_mock.call_args.kwargs
    assert kwargs["outputs_dir"] == "out"
    assert kwargs["build"] is True


def test_cli_and_bind_reject_the_same_things(tmp_path, capsys):
    """Every selector rule is enforced identically from both entry points."""
    from runplz.app import App

    script = _write_job(tmp_path, _PLAIN_JOB)
    cases = [
        (["local", str(script), "--host", "x"], "only applies to ssh/slurm backends"),
        (["gcp", str(script), "--instance", "x"], "gcp_config"),
        (["brev", str(script), "--no-build"], "only applies to the local backend"),
        (["ssh", str(script)], "needs a host"),
    ]
    for argv, expected in cases:
        with pytest.raises(SystemExit):
            cli.main([*argv, "--no-log-file"])
        assert expected in capsys.readouterr().err, argv

    # And the Python surface raises rather than exiting, with the same rules.
    app = App("t")
    with pytest.raises(ValueError, match="needs App"):
        app.bind("gcp")


def test_cli_function_less_script_error_beats_the_generic_bind_error(tmp_path, capsys):
    """bind() would say 'needs at least one @app.function'; the CLI can name
    the actual script, which is more useful."""
    script = _write_job(tmp_path, "from runplz import App\napp = App('t')\n")
    with pytest.raises(SystemExit):
        cli.main(["local", str(script), "--no-log-file"])
    err = capsys.readouterr().err
    assert "declares no @app.function" in err
    assert str(script) in err


def test_cli_does_not_override_a_script_assigned_repo_root(tmp_path):
    """`app.repo_root = X` is documented as an override; the CLI must honor it.

    The CLI passes repo_root to bind(), and a bind argument outranks a
    standing assignment — so passing it unconditionally silently discarded
    the override on the path almost everyone uses.
    """
    monorepo = tmp_path / "monorepo"
    monorepo.mkdir()
    jobs = tmp_path / "proj" / "jobs"
    jobs.mkdir(parents=True)
    script = jobs / "job.py"
    script.write_text(
        "from runplz import App, Image\n"
        "app = App('t')\n"
        f"app.repo_root = {str(monorepo)!r}\n"
        "@app.function(image=Image.from_registry('ubuntu:22.04'))\n"
        "def go(): pass\n"
        "@app.local_entrypoint()\n"
        "def main(): print('SEEN:', app.repo_root)\n"
    )

    with mock.patch("runplz.backends.local.run"):
        cli.main(["local", str(script), "--no-log-file"])

    import sys

    loaded = sys.modules["_runplz_user_job"]
    assert loaded.app.repo_root == monorepo.resolve()


def test_cli_default_entrypoint_resolves_postponed_annotations(tmp_path):
    """Issue #192: default entrypoint must resolve stringized annotations on the original fn."""
    script = _write_job(
        tmp_path,
        """
        from __future__ import annotations
        from runplz import App, ColabConfig, Image

        app = App("demo", colab_config=ColabConfig(dry_run=True))

        @app.function(image=Image.from_registry("python"))
        def work(steps: int = 1, enabled: bool = False):
            pass
        """,
    )
    dispatched: dict = {}

    def fake_colab_run(app, function, args, kwargs, **backend_kwargs):
        dispatched["args"] = args
        dispatched["kwargs"] = kwargs

    with mock.patch("runplz.backends.colab.run", fake_colab_run):
        cli.main(["colab", str(script), "--no-log-file", "--steps", "3", "--enabled"])

    assert dispatched["kwargs"] == {"steps": 3, "enabled": True}
    assert type(dispatched["kwargs"]["steps"]) is int
    assert dispatched["kwargs"]["enabled"] is True


def test_cli_required_bool_flag_accepts_no_flag_and_rejects_omission(tmp_path, capsys):
    """Issue #193: required boolean entrypoint arg accepts --no-flag and rejects omission."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App

        app = App("demo")

        @app.local_entrypoint()
        def main(enabled: bool):
            print("enabled=", enabled)
        """,
    )
    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script), "--no-log-file", "--no-enabled"])
    assert "enabled= False" in capsys.readouterr().out

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script), "--no-log-file", "--enabled"])
    assert "enabled= True" in capsys.readouterr().out

    with mock.patch("runplz.backends.local.run", lambda *a, **kw: None):
        cli.main(["local", str(script), "--no-log-file", "--enabled=false"])
    assert "enabled= False" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["local", str(script), "--no-log-file"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "--enabled" in err and "--no-enabled" in err


def test_cli_does_not_swallow_entrypoint_output_flag_as_outputs_dir(tmp_path, capsys):
    """Issue #194: outer parser must disable long-option abbreviations."""
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image

        app = App("demo")

        @app.function(image=Image.from_registry("python"))
        def work():
            pass

        @app.local_entrypoint()
        def main(output: str = "default"):
            print("selected", output)
            work.remote()
        """,
    )
    captured: list[str] = []

    def fake_local_run(app, function, args, kwargs, **backend_kwargs):
        captured.append(backend_kwargs["outputs_dir"])

    with mock.patch("runplz.backends.local.run", fake_local_run):
        cli.main(["local", str(script), "--no-log-file", "--output", "wanted"])
    assert "selected wanted" in capsys.readouterr().out
    assert captured[-1] == "out"

    with mock.patch("runplz.backends.local.run", fake_local_run):
        cli.main(
            [
                "local",
                str(script),
                "--no-log-file",
                "--outputs-dir",
                "custom-out",
                "--output",
                "wanted",
            ]
        )
    assert "selected wanted" in capsys.readouterr().out
    assert captured[-1] == "custom-out"


def test_cli_loads_job_with_sibling_import_and_preserves_precedence(tmp_path, monkeypatch, capsys):
    """Issue #195: CLI loader adds script dir to sys.path without overriding earlier entries."""
    import sys

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "my_job_support_195.py").write_text("VALUE = 3\n")
    (jobs_dir / "precedence_mod_195.py").write_text("SOURCE = 'sibling'\n")
    (tmp_path / "precedence_mod_195.py").write_text("SOURCE = 'root'\n")
    job_script = jobs_dir / "job.py"
    job_script.write_text(
        textwrap.dedent(
            """
            from my_job_support_195 import VALUE
            from precedence_mod_195 import SOURCE
            from runplz import App

            app = App("demo")

            @app.local_entrypoint()
            def main():
                print(f"VALUE={VALUE} SOURCE={SOURCE}")
            """
        )
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    for mod_name in ("my_job_support_195", "precedence_mod_195"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    cli.main(["local", "jobs/job.py", "--no-log-file"])

    out = capsys.readouterr().out
    assert "VALUE=3 SOURCE=root" in out


@pytest.mark.parametrize(
    "annotation", [list[str], tuple[str], set, dict[str, str], list[str] | None]
)
def test_collection_parameter_fails_before_dispatch(annotation):
    def entrypoint(files):
        pytest.fail("must not dispatch")

    entrypoint.__annotations__["files"] = annotation
    with pytest.raises(pytest.fail.Exception, match="--files requires a scalar"):
        cli._parse_entrypoint_args(entrypoint, ["--files", "a.csv"], pytest.fail)


def _driver(tmp_path, definition):
    return _write_job(
        tmp_path,
        """
from runplz import App, Image
app = App("cli-test")
@app.function(image=Image.from_registry("python"), gpu="A100", min_gpus=2)
def work(): pass
@app.local_entrypoint()
"""
        + definition,
    )


@pytest.mark.parametrize("option", ["--stage", "--group"])
@pytest.mark.parametrize("default", ["", "='default'"])
def test_cli_separates_run_flags_from_job_arguments(tmp_path, capsys, option, default):
    name = option[2:]
    script = _driver(tmp_path, f"def main({name}: str{default}): print({name})")
    with pytest.raises(SystemExit) as exc:
        cli.main(["local", str(script), option + "=prepare"])
    assert exc.value.code == 2
    assert "both a run option and a job argument" in capsys.readouterr().err
    for args in [["--no-log-file", "local", str(script)], ["local", str(script), "--no-log-file"]]:
        cli.main([*args, option, "outer", "--", option, "prepare"])
        assert capsys.readouterr().out.strip() == "prepare"


def test_cli_auto_entrypoint_separator_and_help(tmp_path, capsys):
    script = _write_job(
        tmp_path,
        """
        from runplz import App, Image
        app = App("single")
        @app.function(image=Image.from_registry("python"))
        def work(stage: str, num_steps: int = 2): pass
    """,
    )
    with mock.patch("runplz.app.Function.remote") as send:
        with pytest.raises(SystemExit) as exc:
            cli.main(["gcp", str(script), "--help"])
        assert exc.value.code == 0
        help_text = capsys.readouterr().out
        assert "Job arguments for work" in help_text and "--num-steps" in help_text
        send.assert_not_called()
        cli.main(
            ["local", str(script), "--no-log-file", "--stage", "launch", "--", "--stage", "train"]
        )
        send.assert_called_once_with(stage="train", num_steps=2)


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for name in (
        "plan",
        "hardware",
        "doctor",
        "group",
        "status",
        "ps",
        "collect",
        "kill",
        "tail",
        "logs",
        "cancel",
    ):
        assert name in help_text


@pytest.mark.parametrize(
    "definition,reason",
    [
        ("def main(count: int, /): pass", "positional-only"),
        ("def main(debug: bool, no_debug: str): pass", "Duplicate job option"),
    ],
)
def test_cli_refuses_unsupported_signature(tmp_path, capsys, definition, reason):
    with pytest.raises(SystemExit) as exc:
        cli.main(["local", str(_driver(tmp_path, definition))])
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--no-log-file"]])
@pytest.mark.parametrize("definition", ["async def main(): pass", "def main(): yield 42"])
def test_cli_rejects_lazy_drivers(tmp_path, flags, definition):
    script = _driver(tmp_path, definition)
    with pytest.raises(TypeError, match="synchronous"):
        cli.main(["local", str(script), *flags])


def test_gpu_none_keeps_retries_valid_and_plan_json_clean(tmp_path, capsys):
    script = _driver(tmp_path, "def main(): work.with_options(timeout=100).remote(retries=1)")
    script.write_text(script.read_text() + '\nprint("imported")\n')
    with mock.patch("runplz.app.App._dispatch") as dispatch:
        cli.main(["local", str(script), "--gpu", "none", "--no-log-file"])
        fn = dispatch.call_args.args[0]
        assert (fn.gpu, fn.min_gpu_memory, fn.min_gpus) == (None, None, 1)
    capsys.readouterr()
    assert cli.main(["plan", "modal", str(script), "--gpu", "none", "--json"]) == 0
    output = capsys.readouterr()
    assert "imported" in output.err
    worker = json.loads(output.out)["worker"]
    assert worker["min_gpus"] == 1 and worker["placement"] is None


@pytest.mark.parametrize("document,backend", [("README.md", "local"), ("docs/planning.md", "gcp")])
def test_standalone_examples_plan_as_json(tmp_path, document, backend):
    source = (Path(__file__).resolve().parents[1] / document).read_text()
    script = _write_job(tmp_path, source.split("```python")[1].split("```")[0])
    if backend == "local":
        image = cli._load_app(script).functions["train"].image
        assert '"runplz"' in image.render_dockerfile()
        assert "COPY" not in image.render_dockerfile()
    result = subprocess.run(
        [sys.executable, "-m", "runplz._cli", "plan", backend, str(script), "--json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )
    assert json.loads(result.stdout)["ok"]
