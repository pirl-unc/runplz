"""Targeted tests for small production branches absent from the main matrix."""

from runplz import App, Image, Retries
from runplz.storage.errors import StorageTransientError


def test_retries_coerce_and_validation_branches():
    p = Retries(2, delay=0.5, backoff=1.5, memory_multiplier=2.0, max_memory=64)
    assert p.exception_types() == (RuntimeError, OSError, StorageTransientError)

    # int override inherits escalation fields from base Retries policy
    app = App("coverage-retries")

    @app.function(image=Image.from_registry("python:3.12-slim"), retries=p)
    def job():
        return None

    cloned = job.with_options(retries=5)
    assert cloned.retries.max_retries == 5
    assert cloned.retries.delay == 0.5
    assert cloned.retries.memory_multiplier == 2.0
    assert cloned.retries.max_memory == 64


def test_none_environment_normalizes_to_empty_mapping():
    app = App("coverage")

    @app.function(image=Image.from_registry("python:3.12-slim"), env=None)
    def job():
        return None

    assert job.env == {}


def test_invalid_min_gpus_is_rejected_early():
    app = App("coverage")
    try:
        decorator = app.function(
            image=Image.from_registry("python:3.12-slim"), gpu="T4", min_gpus=0
        )
        decorator(lambda: None)
    except ValueError as exc:
        assert "positive int" in str(exc)
    else:
        raise AssertionError("invalid min_gpus must fail")
