"""Ownership of attached output paths on the launcher."""

__all__ = ["fresh_child", "attached_output", "collect_attempt"]

import fcntl
import os
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path


def fresh_child(relative: str, path: Path) -> tuple[str, Path]:
    """Reserve a whole shard subtree, even while a retry moves its contents.

    Mirror shard paths under launcher metadata. A leaf is an exclusive file,
    so it can never also be another reservation's parent. A reservation stays
    with the output across retries, independent of the worker's directory.
    """
    child = Path(relative)
    if not child.parts or child.is_absolute() or ".." in child.parts:
        raise ValueError(f"Expected a relative shard path, got {relative!r}.")
    base = path.parents[len(child.parts) - 1]
    reservations = base / ".runplz" / "shards"
    if reservations.resolve() != reservations:
        raise ValueError(f"Invalid shard reservation root: {reservations}")
    reservations.mkdir(parents=True, exist_ok=True)
    while True:
        marker = reservations / child
        if marker.resolve() != marker:
            raise ValueError(f"Invalid shard reservation path: {marker}")
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch(exist_ok=False)
            path.mkdir(parents=True)
            return str(child), path
        except (FileExistsError, NotADirectoryError, IsADirectoryError):
            # A busy ancestor may be moved before the child finishes. Place
            # the independent call under the common root instead.
            child = Path(f"{path.name[:48]}-{uuid.uuid4().hex[:12]}")
            path = base / child


@contextmanager
def attached_output(root: Path):
    """Keep the conventional output root unless another call is still collecting it."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            root = Path(tempfile.mkdtemp(dir=root, prefix="concurrent-"))
            print(
                f"[runplz] Output directory in use. Collecting this job in {root}", file=sys.stderr
            )
        yield root
    finally:
        os.close(fd)


def collect_attempt(source: Path, target: Path) -> None:
    """Merge a private local mount without scanning or deleting unrelated outputs."""
    for child in source.iterdir():
        dest = target / child.name
        if child.is_dir() and not child.is_symlink() and dest.is_dir() and not dest.is_symlink():
            collect_attempt(child, dest)
        else:
            child.replace(dest)
    source.rmdir()
