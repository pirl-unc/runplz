"""Compare worker observations to declared resource preconditions."""

from collections.abc import Mapping

__all__ = ["PRECONDITION_KEYS", "PreconditionFailed", "evaluate_preconditions"]

_LABELS = {
    "shm_gb": "free_shm_gb",
    "disk_free_gb": "free_home_gb",
    "gpu_count": "gpu_count",
    "gpu_memory_gb": "min_gpu_memory_gb",
}
PRECONDITION_KEYS = tuple(_LABELS)


class PreconditionFailed(RuntimeError):
    """The worker has less than half a requested resource available."""


def evaluate_preconditions(
    target: str,
    preconditions: Mapping[str, float],
    observed: Mapping[str, float | None],
) -> None:
    """Warn on missing or low readings and report severe shortfalls together.

    Parameters
    ----------
    target : str
        Host or worker being checked.
    preconditions, observed : mapping
        Requested and measured values by key, in GiB or device count.
        Missing observations and None denote unavailable readings.

    Raises
    ------
    PreconditionFailed
        At least one measurement falls below half its declared minimum.
    """
    failures = []
    for key, threshold in preconditions.items():
        label = _LABELS[key]
        value = observed.get(key)
        if value is None:
            print(
                f"+ precondition warning: could not probe {key} on {target} "
                f"(no value reported); declared minimum {threshold} not enforced.",
                flush=True,
            )
        elif value < threshold * 0.5:
            failures.append(
                f"{key}: {label}={value:g} is below 50% of the declared "
                f"minimum ({threshold}). Refusing to bootstrap a doomed run."
            )
        elif value < threshold:
            print(
                f"+ precondition warning: {key}: {label}={value:g} is below the "
                f"declared minimum ({threshold}). Job will continue but may fail.",
                flush=True,
            )
    if failures:
        joined = "\n  - ".join(failures)
        raise PreconditionFailed(f"preconditions failed on {target}:\n  - {joined}")
