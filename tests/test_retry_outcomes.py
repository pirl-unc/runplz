"""Only backend failures may trigger another job."""

import pytest

from runplz import App, Image, OutOfMemoryError, Retries, metrics
from runplz.backends import local
from runplz.storage.runtime import write_rpc_result


@pytest.fixture
def task(tmp_path):
    app = App("boundary")

    @app.function(image=Image.from_registry("python:3.12-slim"), min_memory=16)
    def work():
        return "ok"

    work.module_file = str(tmp_path / "job.py")
    app.bind("local", repo_root=tmp_path)
    return work


@pytest.mark.parametrize("failure", ["transient", "persistent", "primary"])
def test_receipt_error_does_not_repeat_job(task, failure, monkeypatch, capsys):
    backend_calls, writes = [], []
    original = metrics.atomic_write_json
    primary = ValueError("invalid job")

    def backend(app, fn, args, kwargs, outputs_dir):
        backend_calls.append(fn)
        if failure == "primary":
            raise primary
        write_rpc_result(app.repo_root / outputs_dir, "ok")

    def persist(path, data):
        writes.append(path)
        if failure != "transient" or len(writes) == 1:
            raise OSError("disk unavailable")
        return original(path, data)

    monkeypatch.setattr(local, "run", backend)
    monkeypatch.setattr(metrics, "atomic_write_json", persist)
    if failure == "transient":
        assert task.remote(retries=Retries(1, delay=0)) == "ok"
        assert len(writes) == 2
    elif failure == "primary":
        with pytest.raises(ValueError) as caught:
            task.remote(retries=Retries(1, delay=0))
        assert caught.value is primary
        assert "disk unavailable" in capsys.readouterr().err
    else:
        with pytest.raises(RuntimeError, match="finaliz") as caught:
            task.remote(retries=Retries(1, delay=0, on=(Exception,)))
        assert isinstance(caught.value.__cause__, OSError)
    assert len(backend_calls) == 1


@pytest.mark.parametrize(("cap", "expected"), [(8, 16), (16, 16), (24, 24), (40, 32)])
def test_oom_never_lowers_request(task, monkeypatch, cap, expected):
    requests = []

    def backend(app, fn, args, kwargs, outputs_dir):
        requests.append(fn.min_memory)
        if len(requests) == 1:
            raise OutOfMemoryError("failed")
        return 1

    monkeypatch.setattr(local, "run", backend)
    assert task.remote(retries=Retries(1, delay=0, max_memory=cap)) == 1
    assert requests == [16, expected]


@pytest.mark.parametrize("failure", ["path", "decode"])
def test_persistent_local_failure_with_broad_retry_policy(task, tmp_path, monkeypatch, failure):
    from runplz.errors import FinalizationError

    called = []

    def backend(app, fn, args, kwargs, outputs_dir):
        called.append(1)
        meta = app.repo_root / outputs_dir / ".runplz"
        meta.mkdir(exist_ok=True)
        if failure == "path":
            (meta / "run.json").unlink()
            (meta / "run.json").mkdir(exist_ok=True)
        else:
            (meta / "result.json").write_text(
                '{"serializable":true,"value":{"__runplz_type__":"Unknown","data":{}}}'
            )

    monkeypatch.setattr(local, "run", backend)
    with pytest.raises(FinalizationError):
        task.remote(retries=Retries(2, delay=0, on=(Exception,)))
    assert len(called) == 1
