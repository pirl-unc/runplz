"""Generalized ``volumes=`` resolution, capability table, and stage/publish runtime (#210).

Bridges :mod:`runplz.storage` references/volumes and compute backends:
- Declares an explicit :data:`BACKEND_VOLUME_CAPABILITIES` table for every
  compute backend.
- Validates target mount paths (absolute, non-overlapping, non-reserved) and
  resolves each ``volumes=`` entry at :meth:`App.bind` time before anything is
  provisioned.
- Preserves legacy bare-string Modal volume names while enforcing strict rules
  for typed :class:`VolumeSpec` declarations (no implicit input creation, no
  silent fallback without ``allow_fallback=True``, strict read-only checks).
- Provides per-attempt scratch staging (:func:`stage_volumes_for_run`) and
  durable output publishing (:func:`publish_volumes_after_run`) usable from
  local Docker, Modal, and any backend invoking ``runplz.bootstrap``.
"""

__all__ = [
    "BackendVolumeCapabilities",
    "ResolvedVolume",
    "StageContext",
    "BACKEND_VOLUME_CAPABILITIES",
    "RESERVED_MOUNT_PATHS",
    "validate_volume_map",
    "resolve_volumes",
    "stage_volumes_for_run",
    "publish_volumes_after_run",
    "stage_into_container_paths",
    "cache_input",
]

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Union

from runplz.storage.errors import StorageNotFoundError
from runplz.storage.registry import resolve_provider
from runplz.storage.types import ObjectInfo, StorageRef, VolumeSpec

RESERVED_MOUNT_PATHS = frozenset({"/workspace", "/proc", "/sys", "/dev", "/tmp/runplz"})


@dataclass(frozen=True)
class BackendVolumeCapabilities:
    """Volume and mount capabilities declared for one compute backend."""

    backend: str
    native_shorthand: bool = False
    native_schemes: tuple[str, ...] = ()
    readonly_enforced_schemes: tuple[str, ...] = ()
    supports_stage: bool = True
    supports_publish: bool = True
    native_write_visibility: str = "live"


BACKEND_VOLUME_CAPABILITIES: dict[str, BackendVolumeCapabilities] = {
    "local": BackendVolumeCapabilities(
        backend="local",
        native_shorthand=False,
        native_schemes=("file", "local", "shared", "cluster", "worker"),
        readonly_enforced_schemes=("file", "local", "shared", "cluster", "worker"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="live",
    ),
    "modal": BackendVolumeCapabilities(
        backend="modal",
        native_shorthand=True,
        native_schemes=("modal", "s3", "gs", "r2"),
        readonly_enforced_schemes=("s3", "gs", "r2"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="on_commit",
    ),
    "cloudflare": BackendVolumeCapabilities(
        backend="cloudflare",
        native_shorthand=True,
        native_schemes=("r2", "s3"),
        readonly_enforced_schemes=("r2", "s3"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="live",
    ),
    "brev": BackendVolumeCapabilities(
        backend="brev",
        native_shorthand=False,
        native_schemes=(),
        readonly_enforced_schemes=(),
        supports_stage=True,
        supports_publish=True,
    ),
    "ssh": BackendVolumeCapabilities(
        backend="ssh",
        native_shorthand=False,
        native_schemes=("shared", "cluster", "worker"),
        readonly_enforced_schemes=("shared", "cluster", "worker"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="live",
    ),
    "gcp": BackendVolumeCapabilities(
        backend="gcp",
        native_shorthand=False,
        native_schemes=(),
        readonly_enforced_schemes=(),
        supports_stage=True,
        supports_publish=True,
    ),
    "aws": BackendVolumeCapabilities(
        backend="aws",
        native_shorthand=False,
        native_schemes=(),
        readonly_enforced_schemes=(),
        supports_stage=True,
        supports_publish=True,
    ),
    "colab": BackendVolumeCapabilities(
        backend="colab",
        native_shorthand=False,
        native_schemes=("drive", "s3", "r2", "b2", "gs"),
        readonly_enforced_schemes=("s3", "r2", "b2", "gs"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="live",
    ),
    "slurm": BackendVolumeCapabilities(
        backend="slurm",
        native_shorthand=False,
        native_schemes=("shared", "cluster", "worker"),
        readonly_enforced_schemes=("shared", "cluster", "worker"),
        supports_stage=True,
        supports_publish=True,
        native_write_visibility="live",
    ),
}


@dataclass(frozen=True)
class ResolvedVolume:
    """Bind-time resolved volume plan for one container target path."""

    target: str
    source: StorageRef
    access: str
    delivery: str  # "mount" | "stage" | "publish"
    write_visibility: str  # "readonly" | "live" | "on_commit" | "on_publish"
    lifetime: str = "persistent"
    create_if_missing: bool = False
    is_legacy_shorthand: bool = False
    shorthand_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "source": self.source.to_dict(),
            "access": self.access,
            "delivery": self.delivery,
            "write_visibility": self.write_visibility,
            "lifetime": self.lifetime,
            "create_if_missing": self.create_if_missing,
            "is_legacy_shorthand": self.is_legacy_shorthand,
            "shorthand_name": self.shorthand_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResolvedVolume":
        return cls(
            target=str(data["target"]),
            source=StorageRef.from_dict(data["source"]),
            access=str(data["access"]),
            delivery=str(data["delivery"]),
            write_visibility=str(data["write_visibility"]),
            lifetime=str(data.get("lifetime", "persistent")),
            create_if_missing=bool(data.get("create_if_missing", False)),
            is_legacy_shorthand=bool(data.get("is_legacy_shorthand", False)),
            shorthand_name=data.get("shorthand_name"),
        )


def _normalize_mount_path(fn_name: str, mount_path: Any) -> str:
    if not isinstance(mount_path, str) or not mount_path.startswith("/"):
        raise ValueError(
            f"{fn_name}: volume mount path must be an absolute path; got {mount_path!r}."
        )
    parts = [p for p in mount_path.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ValueError(
            f"{fn_name}: volume mount path must not contain '.' or '..'; got {mount_path!r}."
        )
    normalized = "/" + "/".join(parts) if parts else "/"
    if normalized == "/" or normalized in RESERVED_MOUNT_PATHS:
        raise ValueError(
            f"{fn_name}: volume mount path {normalized!r} is reserved and cannot be mounted."
        )
    return normalized


def validate_volume_map(fn_name: str, volumes: Any) -> dict[str, Union[str, VolumeSpec]]:
    """Validate and normalize ``@app.function(volumes={...})`` entries at decoration time."""
    if volumes is None:
        return {}
    if not isinstance(volumes, dict):
        raise ValueError(
            f"{fn_name}: volumes must be a dict of {{mount_path: volume_name_or_VolumeSpec}}; "
            f"got {type(volumes).__name__}."
        )
    checked: dict[str, Union[str, VolumeSpec]] = {}
    for raw_path, spec in volumes.items():
        if isinstance(spec, str):
            if not isinstance(raw_path, str) or not raw_path.startswith("/"):
                raise ValueError(
                    f"{fn_name}: volume mount path must be an absolute path; got {raw_path!r}."
                )
            if not spec.strip():
                raise ValueError(f"{fn_name}: volume name for {raw_path!r} must not be empty.")
            norm = raw_path.rstrip("/") or "/"
            if norm in checked:
                raise ValueError(f"{fn_name}: duplicate volume mount path {norm!r}.")
            checked[norm] = spec.strip()
        elif isinstance(spec, VolumeSpec):
            norm = _normalize_mount_path(fn_name, raw_path)
            if spec.target_path is not None:
                spec_norm = _normalize_mount_path(fn_name, spec.target_path)
                if spec_norm != norm:
                    raise ValueError(
                        f"{fn_name}: VolumeSpec.target_path ({spec_norm!r}) conflicts with "
                        f"volumes key ({norm!r})."
                    )
            if norm in checked:
                raise ValueError(f"{fn_name}: duplicate volume mount path {norm!r}.")
            checked[norm] = spec
        else:
            raise ValueError(
                f"{fn_name}: volume for {raw_path!r} must be a volume name string or a "
                f"storage.VolumeSpec, not a {type(spec).__name__}. runplz generates a "
                f"standalone entrypoint and runs it in a separate process, so a live volume "
                f"object created here cannot reach it — pass volumes={{{raw_path!r}: "
                f'"my-volume"}} or storage.volume(...) instead.'
            )

    # Check overlapping/nested mount targets for typed VolumeSpecs (keep legacy
    # bare-string detached /out checks handled by Modal backend tests as before).
    typed_paths = sorted(p for p, v in checked.items() if isinstance(v, VolumeSpec))
    all_paths = sorted(checked)
    if typed_paths:
        for i, a in enumerate(all_paths):
            for b in all_paths[i + 1 :]:
                if b.startswith(a.rstrip("/") + "/"):
                    raise ValueError(
                        f"{fn_name}: overlapping volume mounts {a!r} and {b!r} are not allowed."
                    )
    return checked


def resolve_volumes(
    backend: str,
    volumes: dict[str, Union[str, VolumeSpec]],
    *,
    fn_name: str = "function",
    detached: bool = False,
) -> list[ResolvedVolume]:
    """Resolve ``volumes`` against backend and provider capabilities at bind time."""
    caps = BACKEND_VOLUME_CAPABILITIES.get(backend)
    if caps is None:
        raise ValueError(f"Unknown backend {backend!r} for volume resolution.")

    resolved: list[ResolvedVolume] = []
    for target, raw in volumes.items():
        if isinstance(raw, str):
            if not caps.native_shorthand:
                raise ValueError(
                    f"backend={backend!r} cannot mount a volume ({fn_name}({target})). "
                    "Dropping the mount would run the job and write its outputs to "
                    "container-local disk that disappears with the box — so this fails "
                    "before anything is provisioned. Run these on modal/cloudflare, use a "
                    "typed storage.volume(..., mode='stage'|'publish'), or remove volumes=."
                )
            scheme = "modal" if backend == "modal" else "r2"
            ref = StorageRef(scheme=scheme, location=raw, provider=scheme, kind="volume")
            vis = "on_commit" if backend == "modal" else "live"
            resolved.append(
                ResolvedVolume(
                    target=target,
                    source=ref,
                    access="rw",
                    delivery="mount",
                    write_visibility=vis,
                    lifetime="persistent",
                    create_if_missing=True,
                    is_legacy_shorthand=True,
                    shorthand_name=raw,
                )
            )
            continue

        assert isinstance(raw, VolumeSpec)
        provider, profile = resolve_provider(raw.source)
        prov_caps = provider.capabilities(profile)
        scheme = raw.source.scheme
        native_ok = scheme in caps.native_schemes and prov_caps.mount
        ro_enforced = scheme in caps.readonly_enforced_schemes

        def _fallback_delivery() -> tuple[str, str]:
            if raw.access == "ro":
                if not caps.supports_stage or not prov_caps.read:
                    raise ValueError(
                        f"{fn_name}({target}): backend={backend!r} cannot stage read-only "
                        f"source {raw.source.uri}."
                    )
                return ("stage", "readonly")
            if not caps.supports_publish or not prov_caps.write:
                raise ValueError(
                    f"{fn_name}({target}): backend={backend!r} cannot publish writable "
                    f"destination {raw.source.uri}."
                )
            return ("publish", "on_publish")

        if raw.mode == "mount":
            if not native_ok:
                if raw.allow_fallback:
                    delivery, vis = _fallback_delivery()
                else:
                    raise ValueError(
                        f"{fn_name}({target}): backend={backend!r} does not support native "
                        f"mount for {raw.source.uri} (scheme={scheme!r}). Pass mode='stage'/"
                        "'publish' or allow_fallback=True to opt in to copying."
                    )
            elif raw.access == "ro" and not ro_enforced:
                if raw.allow_fallback:
                    delivery, vis = _fallback_delivery()
                else:
                    raise ValueError(
                        f"{fn_name}({target}): backend={backend!r} cannot enforce read-only "
                        f"mount for {raw.source.uri} (scheme={scheme!r}). Pass "
                        "allow_fallback=True or mode='stage' to enforce read-only via staging."
                    )
            else:
                delivery = "mount"
                if raw.access == "ro":
                    vis = "readonly"
                elif backend == "modal" and scheme == "modal":
                    vis = "on_commit"
                else:
                    vis = caps.native_write_visibility
        elif raw.mode == "stage":
            if not caps.supports_stage:
                raise ValueError(
                    f"{fn_name}({target}): backend={backend!r} does not support staged volumes."
                )
            if not prov_caps.read:
                raise ValueError(
                    f"{fn_name}({target}): provider for {raw.source.uri} does not support read "
                    "required for mode='stage'."
                )
            if raw.access == "rw" and not prov_caps.write:
                raise ValueError(
                    f"{fn_name}({target}): provider for {raw.source.uri} does not support write "
                    "required for access='rw' mode='stage'."
                )
            delivery = "stage"
            vis = "readonly" if raw.access == "ro" else "on_publish"
        elif raw.mode == "publish":
            if not caps.supports_publish or not prov_caps.write:
                raise ValueError(
                    f"{fn_name}({target}): backend={backend!r} or provider for {raw.source.uri} "
                    "does not support mode='publish'."
                )
            delivery = "publish"
            vis = "on_publish"
        else:  # mode == "auto"
            if native_ok and (raw.access == "rw" or ro_enforced):
                delivery = "mount"
                if raw.access == "ro":
                    vis = "readonly"
                elif backend == "modal" and scheme == "modal":
                    vis = "on_commit"
                else:
                    vis = caps.native_write_visibility
            elif raw.allow_fallback:
                delivery, vis = _fallback_delivery()
            else:
                raise ValueError(
                    f"{fn_name}({target}): backend={backend!r} cannot natively mount "
                    f"{raw.source.uri} with access={raw.access!r}. Pass mode='stage'/'publish' "
                    "or allow_fallback=True to explicitly authorize staging/publishing copies."
                )

        resolved.append(
            ResolvedVolume(
                target=target,
                source=raw.source,
                access=raw.access,
                delivery=delivery,
                write_visibility=vis,
                lifetime=raw.lifetime,
                create_if_missing=raw.create_if_missing,
                is_legacy_shorthand=False,
            )
        )
    if detached and backend in ("modal", "cloudflare"):
        scheme = "modal" if backend == "modal" else "r2"
        writable = any(
            rv.target == "/out"
            and rv.delivery == "mount"
            and rv.source.scheme == scheme
            and rv.access == "rw"
            for rv in resolved
        )
        if not writable or any(rv.target.startswith("/out/") for rv in resolved):
            requirement = (
                "Detached Modal runs require volumes={'/out': 'volume-name'}"
                if backend == "modal"
                else "Detached Cloudflare runs require an R2 bucket mounted at '/out'"
            )
            raise ValueError(f"{requirement} with write access and no nested /out mounts.")
    return resolved


@dataclass
class StageContext:
    """Tracks host mount/scratch paths owned by a single run attempt."""

    run_id: str
    bind_mounts: list[tuple[Path, str, str]] = field(default_factory=list)
    publish_targets: list[tuple[ResolvedVolume, Path]] = field(default_factory=list)
    owned_scratch_dirs: list[Path] = field(default_factory=list)

    def cleanup(self) -> None:
        """Delete ONLY scratch directories created for this attempt."""
        for scratch in self.owned_scratch_dirs:
            shutil.rmtree(scratch, ignore_errors=True)
        self.owned_scratch_dirs.clear()


def stage_volumes_for_run(
    resolved: list[ResolvedVolume],
    *,
    run_id: Optional[str] = None,
) -> StageContext:
    """Prepare host bind mounts and per-attempt staged/publish scratch directories."""
    attempt_id = run_id or uuid.uuid4().hex[:12]
    ctx = StageContext(run_id=attempt_id)
    try:
        for rv in resolved:
            if rv.delivery == "mount":
                host_path = Path(rv.source.location).expanduser().resolve()
                if not host_path.exists():
                    if rv.access == "rw" and rv.create_if_missing:
                        host_path.mkdir(parents=True, exist_ok=True)
                    else:
                        raise StorageNotFoundError(
                            f"Mount source {host_path} for {rv.target!r} does not exist "
                            "(missing inputs are never created implicitly)."
                        )
                ctx.bind_mounts.append((host_path, rv.target, rv.access))
            elif rv.delivery == "stage":
                scratch = Path(tempfile.mkdtemp(prefix=f"runplz-stage-{attempt_id}-"))
                ctx.owned_scratch_dirs.append(scratch)
                is_prefix = rv.source.kind == "prefix"
                if not is_prefix:
                    info = rv.source.stat()
                    is_prefix = info.is_dir
                if is_prefix:
                    entries = [e for e in rv.source.iter_list() if not e.is_dir]
                    if not entries and not rv.create_if_missing:
                        raise StorageNotFoundError(
                            f"Staged prefix {rv.source.uri} matched no objects "
                            "(missing inputs are never created implicitly)."
                        )
                    src_prefix = rv.source.location.rstrip("/") + "/"
                    for entry in entries:
                        rel = entry.ref.location
                        if rel.startswith(src_prefix):
                            rel = rel[len(src_prefix) :]
                        rel = rel.lstrip("/") or PurePosixPath(entry.ref.location).name
                        entry.ref.materialize(scratch / rel, overwrite=True)
                    ctx.bind_mounts.append((scratch, rv.target, rv.access))
                    if rv.access == "rw":
                        ctx.publish_targets.append((rv, scratch))
                else:
                    fname = PurePosixPath(rv.source.location).name
                    dest_file = scratch / fname
                    rv.source.materialize(dest_file, overwrite=True)
                    ctx.bind_mounts.append((dest_file, rv.target, rv.access))
                    if rv.access == "rw":
                        ctx.publish_targets.append((rv, dest_file))
            elif rv.delivery == "publish":
                scratch = Path(tempfile.mkdtemp(prefix=f"runplz-publish-{attempt_id}-"))
                ctx.owned_scratch_dirs.append(scratch)
                ctx.bind_mounts.append((scratch, rv.target, "rw"))
                ctx.publish_targets.append((rv, scratch))
    except Exception:
        ctx.cleanup()
        raise
    return ctx


def publish_volumes_after_run(
    ctx: StageContext,
    *,
    isolate_run_prefix: bool = False,
) -> list[ObjectInfo]:
    """Publish written files from per-attempt staging directories to their durable destinations.

    Any upload/flush error propagates so callers never miss a failed publish.
    """
    published: list[ObjectInfo] = []
    for rv, local_src in ctx.publish_targets:
        base_dest = (
            rv.source.join(f"runplz/{ctx.run_id}", kind="prefix")
            if isolate_run_prefix
            else rv.source
        )
        if local_src.is_file():
            published.append(base_dest.put(local_src, overwrite=True))
            continue
        if not local_src.is_dir():
            continue
        for file_path in sorted(p for p in local_src.rglob("*") if p.is_file()):
            rel = file_path.relative_to(local_src).as_posix()
            target_ref = base_dest.join(rel, kind="file")
            published.append(target_ref.put(file_path, overwrite=True))
    return published


def cache_input(source: StorageRef, cache_dir: Path, *, staging_dir=None) -> tuple[Path, bool]:
    """Verify or atomically fill one worker cache entry. Return path and hit status."""
    from runplz.storage.types import compute_sha256_file, verify_digest_value

    digest = source.digest
    if not source.sha256_pinned:
        raise ValueError("Worker caching requires a SHA-256-pinned file")
    assert digest is not None
    cached = cache_dir / digest.removeprefix("sha256:")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cached.is_file() and not cached.is_symlink() and compute_sha256_file(cached) == digest:
        return cached, True
    with tempfile.TemporaryDirectory(dir=staging_dir or cache_dir) as tmp:
        staged = Path(tmp) / "data"
        result = source.materialize(staged)
        observed = result.verified_digest or compute_sha256_file(staged)
        verify_digest_value(digest, observed, label="worker input")
        staged.replace(cached)
    return cached, False


def stage_into_container_paths(
    resolved: list[ResolvedVolume], *, cache_dir=None, counts=None
) -> list[tuple[ResolvedVolume, Path]]:
    """Stage ``delivery == 'stage'`` / ``'publish'`` volumes directly at their container paths.

    Used inside ``runplz.bootstrap`` when a remote backend passes serialized
    ``RUNPLZ_VOLUMES`` into the container environment.
    """
    publish_targets: list[tuple[ResolvedVolume, Path]] = []
    for rv in resolved:
        target_path = Path(rv.target)
        if rv.delivery == "stage":
            if (
                cache_dir
                and rv.lifetime == "cache"
                and rv.access == "ro"
                and rv.source.sha256_pinned
            ):
                cached, hit = cache_input(rv.source, Path(cache_dir))
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, target_path)
                if counts is not None:
                    counts["hits" if hit else "misses"] += 1
                continue
            is_prefix = rv.source.kind == "prefix"
            if not is_prefix:
                info = rv.source.stat()
                is_prefix = info.is_dir
            if is_prefix:
                entries = [e for e in rv.source.iter_list() if not e.is_dir]
                if not entries and not rv.create_if_missing:
                    raise StorageNotFoundError(
                        f"Staged prefix {rv.source.uri} matched no objects "
                        "(missing inputs are never created implicitly)."
                    )
                target_path.mkdir(parents=True, exist_ok=True)
                src_prefix = rv.source.location.rstrip("/") + "/"
                for entry in entries:
                    rel = entry.ref.location
                    if rel.startswith(src_prefix):
                        rel = rel[len(src_prefix) :]
                    rel = rel.lstrip("/") or PurePosixPath(entry.ref.location).name
                    entry.ref.materialize(target_path / rel, overwrite=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                rv.source.materialize(target_path, overwrite=True)
            if rv.access == "rw":
                publish_targets.append((rv, target_path))
        elif rv.delivery == "publish":
            target_path.mkdir(parents=True, exist_ok=True)
            publish_targets.append((rv, target_path))
    return publish_targets
