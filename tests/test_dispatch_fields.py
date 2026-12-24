"""Only the dispatcher can select a worker's callable, payload and paths."""

import json

import pytest

from runplz import App, Image
from runplz.backends import local
from runplz.storage.runtime import build_bootstrap_env


def build(env):
    return build_bootstrap_env(
        script_path="job.py",
        function_name="work",
        args=[3],
        kwargs={},
        out_path="/out",
        user_env=env,
    )


@pytest.mark.parametrize(
    "key",
    [
        "RUNPLZ_" + suffix
        for suffix in (
            "SCRIPT",
            "FUNCTION",
            "ARGS",
            "KWARGS",
            "OUT",
            "RUN_ID",
            "SCRATCH",
            "VOLUMES",
            "OUTPUTS",
            "STORAGE_PROFILES",
        )
    ],
)
def test_reserved_fields(key):
    app = App("calls")
    image = Image.from_registry("python:3.12-slim")

    def work(i):
        return i

    for opts in ({"env": {key: "changed"}}, {"secrets": [key]}):
        with pytest.raises(ValueError, match=key):
            app.function(image=image, **opts)(work)
        fn = app.function(image=image)(work)
        with pytest.raises(ValueError, match=key):
            fn.with_options(**opts)
    with pytest.raises(ValueError, match=key):
        build({key: "changed"})


def test_mutation_checked_before_launch(tmp_path, monkeypatch):
    app = App("calls")

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def work(i):
        return i

    work.module_file = str(tmp_path / "job.py")
    app.bind("local", repo_root=tmp_path)
    monkeypatch.setattr(local, "run", lambda *a, **kw: pytest.fail("launched"))
    work.env["RUNPLZ_ARGS"] = "[]"
    with pytest.raises(ValueError, match="RUNPLZ_ARGS"):
        work.remote(3)


def test_tuning_does_not_change_payload():
    env = build({"RUNPLZ_TELEMETRY": "0", "LABEL": "worker"})
    assert env["RUNPLZ_TELEMETRY"] == "0"
    assert env["LABEL"] == "worker"
    assert json.loads(env["RUNPLZ_ARGS"]) == [3]
