"""Atomic JSON file replacement for launcher and worker metadata."""

import os
import tempfile
from pathlib import Path

# The launcher owns .runplz on the Docker host. Its SSH user must be able
# to read these files even if the container replaces them as root.
_WORKER_FILES = {"metrics.json", "publication.json", "result.json", "cache.json"}


def write_metadata(dest: Path, text: str, *, sync: bool = False) -> Path:
    """Publish complete UTF-8 metadata, keeping launcher records private."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=dest.parent, prefix=f".{dest.name}.", delete=False, encoding="utf-8"
    )
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            if (
                dest.parent.name == ".runplz"
                and dest.name in _WORKER_FILES
                and hasattr(os, "fchmod")
                and dest.parent.parent.stat().st_uid != os.geteuid()
            ):
                os.fchmod(tmp.fileno(), 0o644)
            if sync:
                os.fsync(tmp.fileno())
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dest
