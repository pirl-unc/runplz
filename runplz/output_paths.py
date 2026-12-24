"""Ownership of attached output paths on the launcher."""

__all__ = ["fresh_child", "attached_output", "collect_attempt"]

import fcntl
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def fresh_child(relative: str, path: Path) -> tuple[str, Path]:
    """Reserve a shard atomically, preserving any earlier job at the preferred path."""
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        path = Path(tempfile.mkdtemp(dir=path.parent, prefix=f"{path.name}-"))
        relative = str(Path(relative).with_name(path.name))
    return relative, path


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
