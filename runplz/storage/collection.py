"""Selective artifact collection, preflight sizing, and checksum inventory (#177).

Shared across detached-run backends (Modal, Cloudflare) and reusable by
direct remote publication (#215). Provides:

- :class:`CollectionFilter` with repeatable include/exclude globs and built-in
  domain-free profiles (:data:`COLLECTION_PROFILES`).
- :func:`preflight_collection` for offline/listing-only byte estimates,
  transfer caps, and local free-disk headroom verification.
- :class:`HashingWriter` for single-pass SHA-256 + byte counting during
  streaming downloads.
"""

from __future__ import annotations

__all__ = [
    "COLLECTION_PROFILES",
    "CollectionEntry",
    "CollectionFilter",
    "CollectionPreflight",
    "HashingWriter",
    "build_collection_filter",
    "match_collection_glob",
    "preflight_collection",
    "paths_alias",
    "validate_local_files",
]

import fnmatch
import hashlib
import re
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Optional, Sequence

from runplz.storage.errors import StorageConfigError


def paths_alias(left: Path, right: Path) -> bool:
    """Ask the destination filesystem only when two spellings could collide."""
    parent = Path(left.anchor)
    for a, b in zip(left.parts[1:], right.parts[1:]):
        if a != b:
            if (parent / a).exists() or (parent / b).exists():
                try:
                    if not (parent / a).samefile(parent / b):
                        return False
                except FileNotFoundError:
                    return False
            else:
                # Probe absent spellings on the same filesystem without creating either target.
                existing = next(p for p in (parent, *parent.parents) if p.is_dir())
                with tempfile.TemporaryDirectory(dir=existing) as scratch:
                    (Path(scratch) / a).touch()
                    if not (Path(scratch) / b).exists():
                        return False
        parent /= a
    return True


def validate_local_files(root: Path, names: Iterable[str]) -> None:
    """Require one distinct local file per selected entry before any download."""
    root = root.resolve()
    # Compare only plausible aliases. Ask the actual filesystem to disambiguate
    # them so a case-sensitive disk can still store distinct case variants.
    seen: dict[str, dict[Path, bool]] = {}
    inodes: set[tuple[int, int]] = set()
    for name in names:
        path = Path(name)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or "\\" in name
        ):
            raise StorageConfigError(f"Invalid download path {name!r}.")
        target = root / path
        if target.resolve() != target:
            raise StorageConfigError(f"Refusing symlink in download path {name!r}.")
        current = root
        for part in path.parts:
            current /= part
            is_file = current == target
            key = unicodedata.normalize("NFC", str(current)).casefold()
            group = seen.setdefault(key, {})
            if not is_file and group.get(current) is False:
                continue
            for other, file in group.items():
                if (file or is_file) and (current == other or paths_alias(current, other)):
                    raise StorageConfigError(f"Download paths collide: {other} and {current}.")
            group[current] = is_file
            if current.exists():
                if current.is_dir() == is_file:
                    raise StorageConfigError(f"File and directory collide at {current}.")
                if is_file:
                    st = current.stat()
                    inode = st.st_dev, st.st_ino
                    if inode in inodes:
                        raise StorageConfigError(f"Download paths share a file at {current}.")
                    inodes.add(inode)


COLLECTION_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "all": {
        "include": (),
        "exclude": (),
    },
    "metadata": {
        "include": (
            "*.json",
            "*.yaml",
            "*.yml",
            "*.toml",
            "*.txt",
            "*.md",
            "*.log",
            "*manifest*",
        ),
        "exclude": (),
    },
    "tabular": {
        "include": ("*.csv", "*.tsv", "*.json", "*.parquet"),
        "exclude": (),
    },
    "lightweight": {
        "include": (),
        "exclude": (
            "*.pkl",
            "*.pickle",
            "*.pt",
            "*.pth",
            "*.ckpt",
            "*.safetensors",
            "*.h5",
            "*.hdf5",
            "*.bin",
            "*.tar",
            "*.tar.gz",
            "*.tgz",
            "*.zip",
        ),
    },
}


def _compile_path_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern supporting ``**`` path segments."""
    norm = pattern.lstrip("/")
    out: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            end = norm.find("]", i + 1)
            if end == -1:
                out.append(re.escape(ch))
                i += 1
            else:
                body = norm[i + 1 : end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = end + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def match_collection_glob(rel_path: str, pattern: str) -> bool:
    """Return True if POSIX relative path ``rel_path`` matches ``pattern``.

    Patterns without ``/`` match against both the full relative path and the
    basename (so ``*.csv`` matches ``nested/metrics.csv``). Patterns containing
    ``/`` match against the full relative path and support ``**`` segments.
    """
    norm_path = rel_path.lstrip("/")
    if "/" not in pattern:
        basename = PurePosixPath(norm_path).name
        return fnmatch.fnmatchcase(norm_path, pattern) or fnmatch.fnmatchcase(basename, pattern)
    return bool(_compile_path_glob(pattern).match(norm_path))


@dataclass(frozen=True)
class CollectionEntry:
    """Single remote file candidate discovered before download."""

    path: str
    size: Optional[int] = None


@dataclass(frozen=True)
class CollectionFilter:
    """Include/exclude glob + named profile selection for artifact collection."""

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    profile: Optional[str] = None

    def __post_init__(self) -> None:
        if self.profile is not None and self.profile not in COLLECTION_PROFILES:
            valid = ", ".join(sorted(COLLECTION_PROFILES))
            raise ValueError(
                f"Unknown collection profile {self.profile!r}. Valid profiles: {valid}."
            )
        inc = tuple(self.include)
        exc = tuple(self.exclude)
        for label, patterns in (("include", inc), ("exclude", exc)):
            for pat in patterns:
                if not isinstance(pat, str) or not pat.strip():
                    raise ValueError(f"Collection {label} pattern must be a non-empty string.")
        object.__setattr__(self, "include", inc)
        object.__setattr__(self, "exclude", exc)

    @property
    def effective_include(self) -> tuple[str, ...]:
        prof_inc = COLLECTION_PROFILES[self.profile]["include"] if self.profile else ()
        return tuple(dict.fromkeys((*prof_inc, *self.include)))

    @property
    def effective_exclude(self) -> tuple[str, ...]:
        prof_exc = COLLECTION_PROFILES[self.profile]["exclude"] if self.profile else ()
        return tuple(dict.fromkeys((*prof_exc, *self.exclude)))

    @property
    def is_unfiltered(self) -> bool:
        return not self.effective_include and not self.effective_exclude

    def matches(self, rel_path: str) -> bool:
        inc = self.effective_include
        if inc and not any(match_collection_glob(rel_path, pat) for pat in inc):
            return False
        exc = self.effective_exclude
        if exc and any(match_collection_glob(rel_path, pat) for pat in exc):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "include": list(self.include),
            "exclude": list(self.exclude),
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> CollectionFilter:
        if not data:
            return cls()
        return cls(
            include=tuple(data.get("include") or ()),
            exclude=tuple(data.get("exclude") or ()),
            profile=data.get("profile"),
        )


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"  # pragma: no cover


@dataclass(frozen=True)
class CollectionPreflight:
    """Result of sizing and headroom checks prior to artifact download."""

    selected_files: int
    skipped_files: int
    selected_bytes: int
    skipped_bytes: int
    unknown_size_files: int
    free_bytes: Optional[int]
    min_free_bytes: Optional[int]
    max_bytes: Optional[int]
    ok: bool
    reason: Optional[str]
    selected_paths: tuple[str, ...]
    skipped_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_files": self.selected_files,
            "skipped_files": self.skipped_files,
            "selected_bytes": self.selected_bytes,
            "skipped_bytes": self.skipped_bytes,
            "unknown_size_files": self.unknown_size_files,
            "free_bytes": self.free_bytes,
            "min_free_bytes": self.min_free_bytes,
            "max_bytes": self.max_bytes,
            "ok": self.ok,
            "reason": self.reason,
            "selected_paths": list(self.selected_paths),
            "skipped_paths": list(self.skipped_paths),
        }

    def format_summary(self) -> str:
        lines = [
            (
                f"Preflight: {self.selected_files} selected "
                f"({_format_bytes(self.selected_bytes)}), "
                f"{self.skipped_files} skipped ({_format_bytes(self.skipped_bytes)})"
            ),
        ]
        if self.unknown_size_files:
            lines.append(f"  unknown sizes: {self.unknown_size_files} file(s)")
        if self.free_bytes is not None:
            lines.append(f"  local free disk: {_format_bytes(self.free_bytes)}")
        if self.min_free_bytes is not None:
            lines.append(f"  required free headroom: {_format_bytes(self.min_free_bytes)}")
        if self.max_bytes is not None:
            lines.append(f"  max transfer cap: {_format_bytes(self.max_bytes)}")
        if not self.ok and self.reason:
            lines.append(f"  BLOCKED: {self.reason}")
        return "\n".join(lines)


def _disk_free_bytes(dest_dir: Path) -> Optional[int]:
    probe = Path(dest_dir).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def preflight_collection(
    entries: Iterable[CollectionEntry],
    collection_filter: Optional[CollectionFilter],
    dest_dir: Path,
    *,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
) -> CollectionPreflight:
    """Evaluate selection counts, byte totals, transfer caps, and disk headroom."""
    if min_free_bytes is not None and (type(min_free_bytes) is not int or min_free_bytes < 0):
        raise ValueError("min_free_bytes must be a non-negative integer or None.")
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
        raise ValueError("max_bytes must be a non-negative integer or None.")

    filt = collection_filter or CollectionFilter()
    selected_paths: list[str] = []
    skipped_paths: list[str] = []
    selected_bytes = 0
    skipped_bytes = 0
    unknown_size_files = 0

    for entry in entries:
        if filt.matches(entry.path):
            selected_paths.append(entry.path)
            if entry.size is None:
                unknown_size_files += 1
            else:
                selected_bytes += int(entry.size)
        else:
            skipped_paths.append(entry.path)
            if entry.size is not None:
                skipped_bytes += int(entry.size)

    free_bytes = _disk_free_bytes(dest_dir)
    ok = True
    reason: Optional[str] = None

    if max_bytes is not None:
        if unknown_size_files > 0:
            ok = False
            reason = (
                f"Cannot verify max_bytes ({_format_bytes(max_bytes)}) because "
                f"{unknown_size_files} selected file(s) have unknown size."
            )
        elif selected_bytes > max_bytes:
            ok = False
            reason = (
                f"Selected artifacts require {_format_bytes(selected_bytes)}, exceeding "
                f"max transfer cap of {_format_bytes(max_bytes)}. "
                "Narrow the selection with --include/--exclude/--profile."
            )

    if ok and min_free_bytes is not None:
        if free_bytes is None:
            ok = False
            reason = "Cannot determine local free disk space to verify min_free_bytes."
        elif unknown_size_files > 0:
            ok = False
            reason = (
                f"Cannot verify min_free_bytes ({_format_bytes(min_free_bytes)}) because "
                f"{unknown_size_files} selected file(s) have unknown size."
            )
        elif free_bytes - selected_bytes < min_free_bytes:
            ok = False
            reason = (
                f"Insufficient local disk headroom: downloading {_format_bytes(selected_bytes)} "
                f"with {_format_bytes(free_bytes)} free would leave less than the required "
                f"{_format_bytes(min_free_bytes)} reserve. "
                "Use --include/--exclude/--profile to collect a smaller subset."
            )

    return CollectionPreflight(
        selected_files=len(selected_paths),
        skipped_files=len(skipped_paths),
        selected_bytes=selected_bytes,
        skipped_bytes=skipped_bytes,
        unknown_size_files=unknown_size_files,
        free_bytes=free_bytes,
        min_free_bytes=min_free_bytes,
        max_bytes=max_bytes,
        ok=ok,
        reason=reason,
        selected_paths=tuple(selected_paths),
        skipped_paths=tuple(skipped_paths),
    )


class HashingWriter:
    """Wrap a binary file handle to compute SHA-256 and byte count while writing."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        buf = bytes(data)
        self._hasher.update(buf)
        written = self._target.write(buf)
        self.bytes_written += len(buf)
        return written

    def flush(self) -> None:
        self._target.flush()

    def fileno(self) -> int:
        return self._target.fileno()

    @property
    def sha256(self) -> str:
        return self._hasher.hexdigest()


def build_collection_filter(
    *,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    profile: Optional[str] = None,
) -> CollectionFilter:
    """Build a :class:`CollectionFilter` from optional CLI/Python arguments."""
    return CollectionFilter(
        include=tuple(include or ()),
        exclude=tuple(exclude or ()),
        profile=profile,
    )
