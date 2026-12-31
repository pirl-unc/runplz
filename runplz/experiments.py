"""Publish experiment directories to GCS and rebuild a bucket's portable catalog.

All object operations use the caller's gcloud configuration. YAML support is
loaded only for publishing and indexing. Folder helpers need only Python.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "ExperimentArchive",
    "format_experiment_folder",
    "parse_experiment_folder",
    "publish_experiment",
    "reindex_experiments_bucket",
]

_FOLDER = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{2}h[0-9]{2}m[0-9]{2}s)-([a-z0-9][a-z0-9-]*)"
)
_TIMESTAMP = "%Y-%m-%d-%Hh%Mm%Ss"
_HEADER = "EXPERIMENT.yaml"
_INDEX = "INDEX.yaml"
# gcloud parses a leading caret as a custom list delimiter in --exclude.
# Both gcloud and the local inventory use re.match on relative paths.
_EXCLUDE = re.compile(
    r"(?:.*/)?(?:__pycache__|\.pytest_cache|\.runplz|\.git)(?:/|$)"
    r"|^(?:.*/)?(?:\.DS_Store|.*\.pyc)$|^EXPERIMENT\.yaml$"
)


def parse_experiment_folder(folder: str) -> tuple[datetime, str] | None:
    """Parse a UTC archive folder, accepting an optional trailing slash.

    Parameters
    ----------
    folder : str
        A single folder name, without the bucket.

    Returns
    -------
    tuple or None
        An aware UTC datetime and the slug, or None for an invalid folder.
    """
    match = _FOLDER.fullmatch(folder.removesuffix("/"))
    if not match:
        return None
    try:
        stamp = datetime.strptime(match[1], _TIMESTAMP)
    except ValueError:
        return None
    return stamp.replace(tzinfo=timezone.utc), match[2]


def format_experiment_folder(name: str, *, timestamp: datetime | None = None) -> str:
    """Return a YYYY-MM-DD-HHhMMmSSs-slug folder, preserving an existing one.

    Parameters
    ----------
    name : str
        Label to normalize, or a canonical folder when resuming.
    timestamp : datetime, optional
        Defaults to now. Naive times are UTC. An existing folder takes precedence.
    """
    if parse_experiment_folder(name):
        return name.removesuffix("/")
    slug = re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        raise ValueError("Experiment name needs an ASCII letter or digit")
    stamp = timestamp or datetime.now(timezone.utc)
    stamp = (
        stamp.replace(tzinfo=timezone.utc)
        if stamp.tzinfo is None
        else stamp.astimezone(timezone.utc)
    )
    return f"{stamp.year:04d}-{stamp:%m-%d-%Hh%Mm%Ss}-{slug}"


def _bucket_uri(bucket: str) -> str:
    name = bucket.removeprefix("gs://").removesuffix("/")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]+[a-z0-9]", name):
        raise ValueError(f"Expected a bare GCS bucket name or gs://bucket, got {bucket!r}")
    return f"gs://{name}"


@dataclass(frozen=True)
class ExperimentArchive:
    """Opt in to publishing a dedicated directory after App.run_entrypoint succeeds.

    Parameters
    ----------
    bucket : str
        Existing GCS bucket.
    directory : str or Path
        Artifact directory relative to the bound repository root.
    name : str, optional
        Experiment label. Defaults to the App name.
    metadata : mapping, optional
        Additional provenance fields for the experiment header.
    region : str, optional
        Bucket region for a new index. Existing regions are retained by default.
    """

    bucket: str
    directory: str | Path
    name: str | None = None
    metadata: Mapping[str, Any] | None = None
    region: str | None = None

    def __post_init__(self):
        _bucket_uri(self.bucket)
        path = Path(self.directory)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError("Archive directory must be a subdirectory of the repository")


def _yaml():
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install YAML support with pip install 'runplz[experiments]'") from exc
    return yaml


def _dump(data: dict) -> bytes:
    yaml = _yaml()

    # Existing archive readers require indented lists and one line per scalar.
    class ArchiveDumper(yaml.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

    def string(dumper, value):
        style = '"' if "\n" in value or "\r" in value else None
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)

    ArchiveDumper.add_representer(str, string)
    return yaml.dump(
        data, Dumper=ArchiveDumper, sort_keys=False, allow_unicode=True, width=sys.maxsize
    ).encode("utf-8")


def _load(content: bytes, source: str) -> dict:
    data = _yaml().safe_load(content)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {source}")
    return data


def _storage(*args: str, content: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["gcloud", "storage", *args], input=content, stdout=subprocess.PIPE, check=True
    )
    return result.stdout


@dataclass(frozen=True)
class _Object:
    size: int
    generation: int


def _listing(uri: str) -> dict[str, _Object]:
    # objects list includes noncurrent generations in versioned buckets.
    rows = json.loads(
        _storage(
            "objects",
            "list",
            f"{uri}/**",
            "--raw",
            "--format=json(name,size,generation,timeDeleted)",
        )
    )
    return {
        row["name"]: _Object(int(row["size"]), int(row["generation"]))
        for row in rows
        if not row.get("timeDeleted")
    }


def _read(bucket: str, key: str, objects: dict[str, _Object]) -> dict:
    if key not in objects:
        return {}
    if any(c in key for c in "*?[]#"):
        raise ValueError(f"Ambiguous gcloud object name: {key!r}")
    uri = f"{bucket}/{key}#{objects[key].generation}"
    return _load(_storage("cat", uri), uri)


def _put(bucket: str, key: str, content: bytes, objects: dict[str, _Object]) -> None:
    generation = objects[key].generation if key in objects else 0
    _storage("cp", f"--if-generation-match={generation}", "-", f"{bucket}/{key}", content=content)


def _inventory(source: Path) -> dict[str, int]:
    def fail(error):
        raise error

    files = {}
    for root, dirs, names in os.walk(source, onerror=fail):
        parent = Path(root).relative_to(source)
        dirs[:] = [d for d in dirs if not _EXCLUDE.match((parent / d).as_posix())]
        for name in names:
            key = (parent / name).as_posix()
            path = source / key
            if _EXCLUDE.match(key) or path.is_symlink():
                continue
            if not path.is_file():
                raise ValueError(f"Expected a regular file: {path}")
            files[key] = path.stat().st_size
    if not files:
        raise ValueError(f"Refusing to publish empty experiment directory: {source}")
    return files


def _identity(folder: str, bucket: str) -> dict:
    parsed = parse_experiment_folder(folder)
    assert parsed is not None
    return dict(
        folder=folder,
        uri=f"{bucket}/{folder}/",
        timestamp_utc=parsed[0].isoformat().replace("+00:00", "Z"),
    )


def _stats(count: int, size: int) -> dict:
    return dict(objects=count, bytes=size, size_mib=round(size / 1024**2, 2))


def publish_experiment(
    local_dir: str | Path,
    *,
    bucket: str,
    name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    allow_overwrite: bool = False,
    update_index: bool = True,
    timestamp: datetime | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Sync a directory to GCS, verify every object name and size and return its record.

    Parameters
    ----------
    local_dir : str or Path
        Dedicated artifact directory. Local files are never modified.
    bucket : str
        Existing bucket name or gs:// URI.
    name : str, optional
        Label or existing timestamped folder. Defaults to the directory name.
    metadata : mapping, optional
        YAML provenance fields, merged over a local EXPERIMENT.yaml.
    allow_overwrite : bool
        Allow replacing objects in an existing prefix. Never delete remote files.
    update_index : bool
        Rebuild the bucket catalog after successful verification.
    timestamp : datetime, optional
        UTC time for new folders, defaulting to now.
    region : str, optional
        Region to record when updating the catalog.
    """
    bucket = _bucket_uri(bucket)
    source = Path(local_dir).resolve()
    if any(c in str(source) for c in "*?[]"):
        raise ValueError("Archive directory cannot contain gcloud wildcards")
    folder = format_experiment_folder(source.name if name is None else name, timestamp=timestamp)
    identity = _identity(folder, bucket)
    uri = identity["uri"]
    files = _inventory(source)
    local_header = source / _HEADER
    header = {}
    if local_header.is_file() and not local_header.is_symlink():
        header = _load(local_header.read_bytes(), str(local_header))
    header.update(metadata or {})
    header.setdefault("schema", "runplz.gcp_experiment.v1")
    header.update(identity)
    header.update(payload_objects=len(files), payload_bytes=sum(files.values()))
    content = _dump(header)
    files[_HEADER] = len(content)
    existing = _listing(uri.rstrip("/"))
    if existing and not allow_overwrite:
        raise FileExistsError(
            f"Experiment already exists at {uri}. Choose another name or set allow_overwrite=True"
        )
    if any(key.removeprefix(f"{folder}/") not in files for key in existing):
        raise FileExistsError(f"Extra objects at {uri}. Choose a new folder to avoid mixing runs")
    # Claim a new folder conditionally before starting a potentially long sync.
    _put(bucket, f"{folder}/{_HEADER}", content, existing)
    _storage(
        "rsync",
        "--recursive",
        "--ignore-symlinks",
        f"--exclude={_EXCLUDE.pattern}",
        "--checksums-only" if allow_overwrite else "--if-generation-match=0",
        str(source),
        uri,
    )
    actual = {
        key.removeprefix(f"{folder}/"): obj.size for key, obj in _listing(uri.rstrip("/")).items()
    }
    if files != actual:
        raise RuntimeError(
            f"Upload verification failed for {uri}: expected {len(files)} objects / "
            f"{sum(files.values())} bytes, found {len(actual)} objects / "
            f"{sum(actual.values())} bytes. Check paths and sizes before reindexing."
        )
    if update_index:
        reindex_experiments_bucket(bucket, region=region)
    return {**header, **_stats(len(files), sum(files.values())), "verified": True}


def _documents(index: dict) -> dict[str, bytes]:
    manifest = io.StringIO()
    writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
    columns = (
        "folder",
        "timestamp_utc",
        "uri",
        "objects",
        "bytes",
        "size_mib",
        "verified",
        "source_retention",
        "original_uris",
        "shared_dependencies",
        "note",
    )
    writer.writerow(columns)
    for row in index["experiments"]:
        writer.writerow(
            [
                ";".join(map(str, value))
                if isinstance(value, list)
                else str(value).lower()
                if isinstance(value, bool)
                else value
                for value in (row.get(k, "") for k in columns)
            ]
        )
    lines = [
        f"# Experiment archive for {index['bucket']}",
        "",
        f"Region {index['region']} · {index['experiment_count']} experiments · "
        f"{index['total_bytes']} bytes",
        "",
    ]
    for title, rows in (
        ("Experiments", index["experiments"]),
        ("Shared assets", index["shared_assets"]),
    ):
        lines.extend(
            [f"## {title}", "", "| URI | Objects | Bytes | Note |", "| --- | ---: | ---: | --- |"]
        )
        for row in rows:
            note = " ".join(str(row.get("note", "")).splitlines()).replace("|", r"\|")
            lines.append(f"| {row['uri']} | {row['objects']} | {row['bytes']} | {note} |")
        lines.append("")
    return {
        "MANIFEST.tsv": manifest.getvalue().encode(),
        "README.md": "\n".join(lines).encode(),
        _INDEX: _dump(index),
    }


def reindex_experiments_bucket(bucket: str, *, region: str | None = None) -> dict[str, Any]:
    """Refresh INDEX.yaml, MANIFEST.tsv and README.md and return the new index.

    Parameters
    ----------
    bucket : str
        Existing bucket dedicated to experiments. Only live timestamped prefixes
        and shared/<asset>/ prefixes contribute to the catalog.
    region : str, optional
        Region label, defaulting to the prior index region or US-EAST1.
    """
    bucket = _bucket_uri(bucket)
    objects = _listing(bucket)
    prior = _read(bucket, _INDEX, objects)
    runs = {row["folder"].rstrip("/"): row for row in prior.get("experiments") or []}
    assets = {row["prefix"].rstrip("/"): row for row in prior.get("shared_assets") or []}
    groups: dict[str, list[int]] = defaultdict(list)
    for key, obj in objects.items():
        parts = key.split("/", 2)
        if len(parts) == 3 and parts[0] == "shared" and parts[1] and parts[2]:
            groups[f"shared/{parts[1]}"].append(obj.size)
        elif len(parts) > 1 and parse_experiment_folder(parts[0]) and parts[-1]:
            groups[parts[0]].append(obj.size)

    experiments, shared = [], []
    for prefix, sizes in sorted(groups.items()):
        asset = prefix.startswith("shared/")
        key = prefix + ("/ASSET.yaml" if asset else f"/{_HEADER}")
        header = _read(bucket, key, objects)
        previous = (assets if asset else runs).get(prefix, {})
        row = {**previous, **header}
        # An operator may have annotated the catalog after the run was archived.
        for field in ("note", "original_uris", "source_uris"):
            if previous.get(field):
                row[field] = previous[field]
        row.update(_stats(len(sizes), sum(sizes)))
        if asset:
            row.update(prefix=prefix, uri=f"{bucket}/{prefix}/")
            shared.append(row)
        else:
            row.update(_identity(prefix, bucket))
            row["verified"] = (
                key in objects
                and header.get("payload_objects") == len(sizes) - 1
                and header.get("payload_bytes") == sum(sizes) - objects[key].size
            )
            experiments.append(row)

    index = {
        **prior,
        "schema": prior.get("schema", "runplz.gcp_experiment_index.v1"),
        "bucket": bucket,
        "region": region or prior.get("region") or "US-EAST1",
        "experiments": experiments,
        "shared_assets": shared,
        "experiment_count": len(experiments),
        "shared_asset_count": len(shared),
    }
    for label, rows in (("", experiments), ("shared_", shared)):
        totals = _stats(sum(row["objects"] for row in rows), sum(row["bytes"] for row in rows))
        index.update({f"{label}total_{k}": value for k, value in totals.items()})
    if index != prior or "generated_at_utc" not in prior:
        index["generated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Write the machine-readable catalog last. Never overwrite an index or
    # derived document that changed since the listing used to build it.
    for filename, content in _documents(index).items():
        _put(bucket, filename, content, objects)
    return index
