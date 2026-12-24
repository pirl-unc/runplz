"""A saved handle always targets the job selected at attachment."""

import json
from types import SimpleNamespace

import pytest

from runplz import runs
from runplz.backends import slurm


@pytest.fixture
def saved(tmp_path):
    manifest = dict(
        backend="slurm",
        schema_version=1,
        run_id="a",
        slurm_job_id="101",
        remote_out_dir="/first",
        host=None,
    )
    path = slurm._write_receipt(tmp_path, manifest)
    handle = runs.reattach(tmp_path)

    def update(**changes):
        path.write_text(json.dumps({**manifest, **changes}))

    return handle, update


@pytest.mark.parametrize("action", ["poll", "wait", "collect", "kill"])
@pytest.mark.parametrize(
    "change",
    [dict(backend="modal"), dict(run_id="b"), dict(slurm_job_id="202"), dict(host="second")],
)
def test_swapped_receipt_stops_before_provider(saved, monkeypatch, action, change):
    handle, update = saved

    def unexpected(*a, **kw):
        pytest.fail("contacted provider")

    monkeypatch.setattr(slurm, "_exec_cluster", unexpected)
    monkeypatch.setattr(slurm, "_sync_outputs_back", unexpected)
    update(**change)
    assert handle.backend == "slurm" and handle.run_id == "a"
    with pytest.raises(RuntimeError, match="changed"):
        getattr(handle, action)()


@pytest.mark.parametrize("action", ["poll", "wait", "collect", "kill"])
def test_replacement_at_driver_read(saved, monkeypatch, action):
    handle, update = saved
    read = slurm._read_receipt

    def replace(out):
        update(run_id="b", slurm_job_id="202")
        return read(out)

    def unexpected(*a, **kw):
        pytest.fail("contacted replacement")

    monkeypatch.setattr(slurm, "_read_receipt", replace)
    monkeypatch.setattr(slurm, "_exec_cluster", unexpected)
    monkeypatch.setattr(slurm, "_sync_outputs_back", unexpected)
    with pytest.raises(RuntimeError, match="changed"):
        getattr(handle, action)()


def test_metrics_can_change_without_retargeting(saved, monkeypatch):
    handle, update = saved
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="RUNNING", stderr="")

    monkeypatch.setattr(slurm, "_exec_cluster", fake)
    update(metrics={"elapsed_seconds": 30})
    assert handle.poll()["metrics"]["elapsed_seconds"] == 30
    assert handle.kill() == 0
    assert calls[-1] == ["scancel", "101"]
