"""Ownership of launcher receipts across attempts and saved handles."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from runplz.metrics import atomic_write_json

# Status, exit codes and resource measurements can change for the same job.
# Every field used to select a provider, remote job or output must stay fixed.
_ROUTING = (
    "backend",
    "mode",
    "detached",
    "run_id",
    "target",
    "host",
    "port",
    "ssh_key_path",
    "remote_paths",
    "slurm_job_id",
    "remote_run_dir",
    "remote_out_dir",
    "session",
    "session_config_path",
    "auth",
    "client_oauth_config",
    "gcp",
    "app_id",
    "function_id",
    "call_id",
    "volume_id",
    "environment",
    "volume_name",
    "remote_path",
    "worker_name",
    "worker_url",
    "account_id",
    "bucket_name",
    "profile",
    "token_path",
)
_PIN: ContextVar[Optional[str]] = ContextVar("runplz_receipt", default=None)


def identity(data: dict) -> str:
    key = {name: data.get(name) for name in _ROUTING if name in data}
    execution = data.get("execution")
    if isinstance(execution, dict):
        key.update(invocation_id=execution.get("invocation_id"), attempt=execution.get("attempt"))
    return json.dumps(key, sort_keys=True)


@contextmanager
def pinned(expected: Optional[str]):
    """Check every read, including the backend read that selects the actual job."""
    token = _PIN.set(expected)
    try:
        yield
    finally:
        _PIN.reset(token)


def current_pin() -> Optional[str]:
    return _PIN.get()


def read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = current_pin()
    if expected is not None and (not isinstance(data, dict) or identity(data) != expected):
        raise RuntimeError(f"Run receipt changed at {path}. Reattach to the current job.")
    return data


def begin_attempt(out: Path, identity: dict, attempt: int) -> None:
    """Move prior receipts together and expose a current local state before work."""
    meta = out / ".runplz"
    archive = meta / "history" / f"{identity['invocation_id']}-{attempt}" / ".runplz"
    for name in ("publication.json", "run.json"):
        previous = meta / name
        if previous.is_file():
            archive.mkdir(parents=True, exist_ok=True)
            previous.rename(archive / name)
    if identity["backend"] == "local":
        atomic_write_json(
            meta / "run.json",
            {
                "schema_version": 1,
                "backend": "local",
                "function": identity["function"],
                "execution": {
                    **identity,
                    "state": "provisioning",
                    "attempt": attempt,
                    "publication": None,
                },
            },
        )


def owns_publication(manifest: dict, run_id: str, attempt_id: str) -> bool:
    """Attached attempts record the exact publication they observed at completion."""
    execution = manifest.get("execution")
    if isinstance(execution, dict) and "publication" in execution:
        return execution["publication"] == [run_id, attempt_id]
    # Standalone publications have no launcher receipt. Detached launches
    # know their worker run ID before a publication attempt is available.
    return not manifest.get("run_id") or manifest["run_id"] == run_id
