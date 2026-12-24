"""Machine-readable results of detached backend probes."""

from dataclasses import dataclass
from typing import Optional

__all__ = ["BackendStatus"]


@dataclass(frozen=True)
class BackendStatus:
    """Keep the provider state and process result separate from human diagnostics."""

    state: str
    exit_code: Optional[int] = None
    detail: str = ""

    def outcome(self) -> tuple[str, Optional[int]]:
        """Normalize exact provider states for DetachedRun.poll()."""
        state = self.state.lower()
        code = self.exit_code
        if state in {"succeeded", "completed", "done"} or (state == "exited" and code is not None):
            return ("failed", code) if code else ("succeeded", 0)
        if state in {"failed", "error", "boot_fail", "out_of_memory", "oom"}:
            return "failed", code
        if state in {"preempted", "node_fail"}:
            return "preempted", code
        if state in {"timeout", "timed_out", "deadline"}:
            return "timed_out", code if code is not None else 124
        if state in {"cancelled", "canceled", "stopped"}:
            return "stopped", code
        if state in {
            "running",
            "pending",
            "queued",
            "provisioning",
            "configuring",
            "completing",
            "suspended",
        }:
            return "running", None
        return "unknown", None
