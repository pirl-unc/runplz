"""Offline transfer planning, opt-in preflight checks, and policy enforcement (#214).

Explains how a job accesses inputs, scratch space, caches, and outputs on any
compute backend BEFORE provisioning or launching user code:

1. **Plan offline** (:func:`plan_transfers`): resolves declared storage refs,
   volumes, copy pairs, and backend capabilities with zero credentials, zero
   cloud calls, and zero storage side effects. Emits both a human-readable
   summary and versioned redacted JSON.
2. **Preflight on request** (:func:`preflight_plan`): checks local tools, free
   disk headroom (reusing :mod:`runplz.storage.collection` reserve rules),
   object metadata, changed source versions, and opt-in disposable write probes
   while keeping worker-only checks explicitly ``pending_worker`` until executed
   in the worker context.
3. **Enforce** (:meth:`TransferPlan.enforce`): stops before launching user code
   if any transfer violates :class:`TransferPolicy` (budgets, unknown sizes
   under hard budgets, disallowed regions/locations, forbidden submitter relay,
   or unconsented fallback copies).
"""

from __future__ import annotations

__all__ = [
    "TransferPolicy",
    "PlannedTransfer",
    "PreflightCheck",
    "TransferPlan",
    "plan_transfers",
    "profile_location",
    "route_class",
    "preflight_plan",
]

import json
import os
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Sequence, Union

from runplz.storage.cluster import classify_location_scope, resolve_transfer_route
from runplz.storage.collection import CollectionEntry, CollectionFilter, preflight_collection
from runplz.storage.errors import (
    StorageConfigError,
    StorageError,
    StorageNotFoundError,
    StoragePermissionError,
)
from runplz.storage.registry import get_profile, resolve_provider
from runplz.storage.types import StorageProfile, StorageRef, VolumeSpec, redact_uri
from runplz.storage.volumes import BACKEND_VOLUME_CAPABILITIES

_EPHEMERAL_BACKENDS = frozenset({"modal", "cloudflare", "colab", "aws", "gcp", "brev"})
_BACKEND_REQUIRED_TOOLS: dict[str, tuple[str, ...]] = {
    "local": ("docker",),
    "ssh": ("ssh", "rsync"),
    "brev": ("brev",),
    "cloudflare": ("wrangler", "docker"),
    "gcp": ("gcloud",),
    "aws": ("aws",),
    "colab": ("colab",),
    "modal": (),
}


def _fmt_bytes(num: Optional[int]) -> str:
    if num is None:
        return "unknown"
    val = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num} B"  # pragma: no cover


@dataclass(frozen=True)
class TransferPolicy:
    """Explicit constraints enforced over a :class:`TransferPlan`."""

    max_transfer_bytes: Optional[int] = None
    max_scratch_bytes: Optional[int] = None
    min_free_bytes: Optional[int] = None
    allowed_schemes: Optional[tuple[str, ...]] = None
    allowed_regions: Optional[tuple[str, ...]] = None
    allowed_profiles: Optional[tuple[str, ...]] = None
    allow_submitter_relay: bool = False
    allow_fallback_copy: bool = False
    require_known_sizes_for_budget: bool = True

    def __post_init__(self) -> None:
        for name in ("max_transfer_bytes", "max_scratch_bytes", "min_free_bytes"):
            val = getattr(self, name)
            if val is not None and (type(val) is not int or val < 0):
                raise StorageConfigError(f"TransferPolicy.{name} must be a non-negative int.")
        if self.allowed_schemes is not None:
            object.__setattr__(
                self, "allowed_schemes", tuple(s.lower() for s in self.allowed_schemes)
            )
        if self.allowed_regions is not None:
            object.__setattr__(
                self, "allowed_regions", tuple(r.lower() for r in self.allowed_regions)
            )
        if self.allowed_profiles is not None:
            object.__setattr__(self, "allowed_profiles", tuple(self.allowed_profiles))

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_transfer_bytes": self.max_transfer_bytes,
            "max_scratch_bytes": self.max_scratch_bytes,
            "min_free_bytes": self.min_free_bytes,
            "allowed_schemes": list(self.allowed_schemes)
            if self.allowed_schemes is not None
            else None,
            "allowed_regions": list(self.allowed_regions)
            if self.allowed_regions is not None
            else None,
            "allowed_profiles": list(self.allowed_profiles)
            if self.allowed_profiles is not None
            else None,
            "allow_submitter_relay": self.allow_submitter_relay,
            "allow_fallback_copy": self.allow_fallback_copy,
            "require_known_sizes_for_budget": self.require_known_sizes_for_budget,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "TransferPolicy":
        if not data:
            return cls()
        return cls(
            max_transfer_bytes=data.get("max_transfer_bytes"),
            max_scratch_bytes=data.get("max_scratch_bytes"),
            min_free_bytes=data.get("min_free_bytes"),
            allowed_schemes=tuple(data["allowed_schemes"])
            if data.get("allowed_schemes") is not None
            else None,
            allowed_regions=tuple(data["allowed_regions"])
            if data.get("allowed_regions") is not None
            else None,
            allowed_profiles=tuple(data["allowed_profiles"])
            if data.get("allowed_profiles") is not None
            else None,
            allow_submitter_relay=bool(data.get("allow_submitter_relay", False)),
            allow_fallback_copy=bool(data.get("allow_fallback_copy", False)),
            require_known_sizes_for_budget=bool(data.get("require_known_sizes_for_budget", True)),
        )


@dataclass(frozen=True)
class PlannedTransfer:
    """Single resolved input, output, mount, cache, or copy transfer entry."""

    target_path: str
    access: str
    strategy: str  # "mount"|"stage"|"publish"|"range_read"|"remote_copy"|"relay"|"blocked"
    source_uri: str
    source_profile: Optional[str] = None
    destination_uri: Optional[str] = None
    destination_profile: Optional[str] = None
    bytes_mover: str = "none"  # "none" | "worker" | "submitter" | "provider"
    persistence_boundary: str = "durable_store"
    estimated_bytes: Optional[int] = None
    region: Optional[str] = None
    cost_class: str = "unknown"
    fallback_requires_consent: bool = False
    blocked: bool = False
    reason: Optional[str] = None
    remedy: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_path": self.target_path,
            "access": self.access,
            "strategy": self.strategy,
            "source_uri": redact_uri(self.source_uri),
            "source_profile": self.source_profile,
            "destination_uri": redact_uri(self.destination_uri)
            if self.destination_uri is not None
            else None,
            "destination_profile": self.destination_profile,
            "bytes_mover": self.bytes_mover,
            "persistence_boundary": self.persistence_boundary,
            "estimated_bytes": self.estimated_bytes,
            "region": self.region or "unknown",
            "cost_class": self.cost_class,
            "fallback_requires_consent": self.fallback_requires_consent,
            "blocked": self.blocked,
            "reason": self.reason,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class PreflightCheck:
    """Result of one submitter- or worker-context preflight verification."""

    name: str
    context: str  # "submitter" | "worker" | "store"
    status: str  # "passed" | "failed" | "warning" | "pending_worker" | "skipped"
    detail: str
    remedy: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "context": self.context,
            "status": self.status,
            "detail": self.detail,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class TransferPlan:
    """Machine-readable and human-readable data transfer plan for a job."""

    backend: str
    function_name: str
    ephemeral_worker: bool
    compute_host: Optional[str]
    worker_id: Optional[str]
    transfers: tuple[PlannedTransfer, ...]
    checks: tuple[PreflightCheck, ...]
    policy: TransferPolicy
    ok: bool
    blocked_reasons: tuple[str, ...]
    unknowns: tuple[str, ...]
    total_known_transfer_bytes: int
    total_known_scratch_bytes: int
    schema_version: int = 1

    @property
    def bytes_by_mover(self) -> dict[str, int]:
        totals = {"provider": 0, "worker": 0, "submitter": 0}
        for item in self.transfers:
            if not item.blocked and item.bytes_mover in totals:
                totals[item.bytes_mover] += item.estimated_bytes or 0
        return totals

    def to_dict(self) -> dict[str, Any]:
        return {
            "bytes_by_mover": self.bytes_by_mover,
            "schema_version": self.schema_version,
            "backend": self.backend,
            "function_name": self.function_name,
            "ephemeral_worker": self.ephemeral_worker,
            "compute_host": self.compute_host,
            "worker_id": self.worker_id,
            "ok": self.ok,
            "total_known_transfer_bytes": self.total_known_transfer_bytes,
            "total_known_scratch_bytes": self.total_known_scratch_bytes,
            "unknowns": list(self.unknowns),
            "blocked_reasons": list(self.blocked_reasons),
            "policy": self.policy.to_dict(),
            "transfers": [t.to_dict() for t in self.transfers],
            "checks": [c.to_dict() for c in self.checks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def format_summary(self) -> str:
        worker_kind = "ephemeral" if self.ephemeral_worker else "persistent"
        lines = [
            f"Transfer Plan (v{self.schema_version}) — {self.function_name} on "
            f"{self.backend} ({worker_kind} worker)",
            f"  known bytes by mover: {self.bytes_by_mover}",
            f"  status: {'OK' if self.ok else 'BLOCKED'}",
            (
                f"  known transfer bytes: {_fmt_bytes(self.total_known_transfer_bytes)}, "
                f"known scratch bytes: {_fmt_bytes(self.total_known_scratch_bytes)}"
            ),
        ]
        for t in self.transfers:
            flag = "BLOCKED" if t.blocked else t.strategy
            lines.append(
                f"  - {t.target_path} [{t.access}] {flag} "
                f"src={redact_uri(t.source_uri)} mover={t.bytes_mover} "
                f"size={_fmt_bytes(t.estimated_bytes)} region={t.region or 'unknown'} "
                f"boundary={t.persistence_boundary} locality={t.cost_class}"
            )
            if t.blocked and t.reason:
                lines.append(f"      reason: {t.reason}")
                if t.remedy:
                    lines.append(f"      remedy: {t.remedy}")
        if self.unknowns:
            lines.append("  unknowns:")
            for u in self.unknowns:
                lines.append(f"    - {u}")
        if self.checks:
            lines.append("  preflight checks:")
            for c in self.checks:
                lines.append(f"    - [{c.status}] ({c.context}) {c.name}: {c.detail}")
                if c.remedy:
                    lines.append(f"        remedy: {c.remedy}")
        if self.blocked_reasons:
            lines.append("  blocked summary:")
            for r in self.blocked_reasons:
                lines.append(f"    * {r}")
        return "\n".join(lines)

    def enforce(self) -> None:
        """Raise before launching user code if the plan is blocked."""
        if not self.ok:
            joined = "; ".join(self.blocked_reasons) or "Transfer plan blocked by policy."
            raise StoragePermissionError(
                f"Transfer plan blocked for {self.function_name}: {joined}"
            )


def _lookup_profile_offline(name: Optional[str]) -> tuple[Optional[StorageProfile], Optional[str]]:
    if name is None:
        return None, None
    try:
        return get_profile(name), None
    except StorageConfigError as exc:
        return None, str(exc)


def _persistence_boundary_for(ref: StorageRef, *, delivery: str, backend: str) -> str:
    if delivery == "stage" and backend in _EPHEMERAL_BACKENDS:
        return "ephemeral_worker"
    if ref.scheme in ("shared", "cluster"):
        return "shared_filesystem"
    if ref.scheme in ("file", "local"):
        return "local_host"
    if ref.scheme == "worker":
        return "ephemeral_worker" if backend in _EPHEMERAL_BACKENDS else "local_host"
    if ref.scheme in ("modal", "volume"):
        return "persistent_volume"
    return "durable_store"


def _restriction(ref, region, policy):
    for key, value, allowed in (
        ("Scheme", ref.scheme, policy.allowed_schemes),
        ("Profile", ref.profile, policy.allowed_profiles),
        ("Region", region, policy.allowed_regions),
    ):
        if allowed is not None and value not in allowed:
            if key == "Region" and not value:
                return f"Region is unknown while allowed_regions={allowed} requires proof."
            return f"{key} {value!r} is disallowed by policy ({allowed})."
    return None


def profile_location(ref, profile):
    provider = {"s3": "aws", "gs": "gcp", "gcs": "gcp", "r2": "cloudflare", "b2": "b2"}.get(
        ref.scheme
    )
    if not profile:
        return provider, None, None
    # A private S3-compatible endpoint need not be hosted on AWS.
    if (
        profile.endpoint
        and provider in ("aws", "gcp")
        and profile.endpoint != "https://storage.googleapis.com"
    ):
        provider = None
    region = (profile.region or "").lower()
    return provider, None if region in ("", "auto", "unknown") else region, profile.zone


def route_class(source, destination):
    cloud, region, zone = source
    other, dest_region, dest_zone = destination
    if not (cloud and other and region and dest_region):
        return "unknown"
    if cloud != other:
        return "cross_provider_egress"
    if region != dest_region:
        return "cross_region"
    if zone and dest_zone:
        return "same_zone" if zone == dest_zone else "cross_zone"
    return "same_region"


def _plan_single_volume(
    target: str,
    raw: Union[str, VolumeSpec],
    *,
    backend: str,
    compute_host: Optional[str],
    worker_id: Optional[str],
    policy: TransferPolicy,
    size_estimates: dict[str, Optional[int]],
    bounded_read_targets: set[str],
    worker_location: tuple,
) -> PlannedTransfer:
    caps = BACKEND_VOLUME_CAPABILITIES[backend]
    if isinstance(raw, str):
        scheme = "modal" if backend == "modal" else "r2"
        src = StorageRef(scheme=scheme, location=raw, provider=scheme, kind="volume")
        if not caps.native_shorthand:
            return PlannedTransfer(
                target_path=target,
                access="rw",
                strategy="blocked",
                source_uri=src.uri,
                bytes_mover="none",
                persistence_boundary="ephemeral_worker",
                estimated_bytes=size_estimates.get(target),
                blocked=True,
                reason=(
                    f"backend={backend!r} does not support bare-string native volumes ({raw!r})."
                ),
                remedy=(
                    "Use a typed storage.volume(..., mode='stage'|'publish') "
                    "or run on modal/cloudflare."
                ),
            )
        return PlannedTransfer(
            target_path=target,
            access="rw",
            strategy="mount",
            source_uri=src.uri,
            bytes_mover="none",
            persistence_boundary="persistent_volume",
            estimated_bytes=size_estimates.get(target, 0),
            cost_class="none",
        )

    src = raw.source
    safe_uri = redact_uri(src.uri)
    est = size_estimates.get(target, size_estimates.get(safe_uri))
    prof, prof_err = _lookup_profile_offline(src.profile)
    if prof_err is not None:
        return PlannedTransfer(
            target_path=target,
            access=raw.access,
            strategy="blocked",
            source_uri=safe_uri,
            source_profile=src.profile,
            bytes_mover="none",
            persistence_boundary=_persistence_boundary_for(src, delivery="stage", backend=backend),
            estimated_bytes=est,
            blocked=True,
            reason=f"Missing storage profile identity: {prof_err}",
            remedy=f"Register storage profile {src.profile!r} before planning/running.",
        )

    location = profile_location(src, prof)
    region = location[1]
    scope = classify_location_scope(src)
    restriction = _restriction(src, region, policy)
    if restriction:
        return PlannedTransfer(
            target_path=target,
            access=raw.access,
            strategy="blocked",
            source_uri=safe_uri,
            source_profile=src.profile,
            estimated_bytes=est,
            region=region,
            blocked=True,
            reason=restriction,
            remedy="Use an approved storage profile, scheme and region.",
        )
    locality = (
        "local_io"
        if scope in ("worker_local", "shared_filesystem")
        or (scope == "submitter_local" and backend == "local")
        else route_class(location, worker_location)
    )

    try:
        provider, _ = resolve_provider(src)
        prov_caps = provider.capabilities(prof)
    except StorageError as exc:
        return PlannedTransfer(
            target_path=target,
            access=raw.access,
            strategy="blocked",
            source_uri=safe_uri,
            source_profile=src.profile,
            estimated_bytes=est,
            region=region,
            blocked=True,
            reason=str(exc),
            remedy="Register a provider for this scheme before running.",
        )

    # Bounded range-read target (e.g. HTTPS/object store partial read)
    if target in bounded_read_targets and prov_caps.range_read and raw.access == "ro":
        return PlannedTransfer(
            target_path=target,
            access="ro",
            strategy="range_read",
            source_uri=safe_uri,
            source_profile=src.profile,
            bytes_mover="worker",
            persistence_boundary="durable_store",
            estimated_bytes=est,
            region=region,
            cost_class=locality,
        )

    native_ok = src.scheme in caps.native_schemes and prov_caps.mount
    if raw.mode == "mount":
        if not native_ok:
            if not (raw.allow_fallback or policy.allow_fallback_copy):
                return PlannedTransfer(
                    target_path=target,
                    access=raw.access,
                    strategy="blocked",
                    source_uri=safe_uri,
                    source_profile=src.profile,
                    bytes_mover="none",
                    persistence_boundary=_persistence_boundary_for(
                        src, delivery="stage", backend=backend
                    ),
                    estimated_bytes=est,
                    region=region,
                    cost_class="unknown",
                    fallback_requires_consent=True,
                    blocked=True,
                    reason=(
                        f"backend={backend!r} does not support native mount for {safe_uri}; "
                        "copy fallback requires explicit consent."
                    ),
                    remedy=(
                        "Pass mode='stage'/'publish' or allow_fallback=True to consent to copying."
                    ),
                )
            strategy = "stage" if raw.access == "ro" else "publish"
        else:
            strategy = "mount"
    elif raw.mode == "auto":
        strategy = "mount" if native_ok else ("stage" if raw.access == "ro" else "publish")
    else:
        strategy = raw.mode  # "stage" | "publish"

    # Evaluate route (mount vs direct vs relay) via cluster route resolver
    try:
        route = resolve_transfer_route(
            src,
            compute_backend=backend,
            compute_host=compute_host,
            worker_id=worker_id,
            profile=prof,
            allow_submitter_relay=policy.allow_submitter_relay,
        )
    except StoragePermissionError as exc:
        return PlannedTransfer(
            target_path=target,
            access=raw.access,
            strategy="blocked",
            source_uri=safe_uri,
            source_profile=src.profile,
            bytes_mover="submitter",
            persistence_boundary=_persistence_boundary_for(src, delivery=strategy, backend=backend),
            estimated_bytes=est,
            region=region,
            cost_class="cross_provider_egress",
            blocked=True,
            reason=str(exc),
            remedy="Pass allow_submitter_relay=True or stage via a worker-reachable store.",
        )
    except StorageConfigError as exc:
        return PlannedTransfer(
            target_path=target,
            access=raw.access,
            strategy="blocked",
            source_uri=safe_uri,
            source_profile=src.profile,
            bytes_mover="none",
            persistence_boundary=_persistence_boundary_for(src, delivery=strategy, backend=backend),
            estimated_bytes=est,
            region=region,
            blocked=True,
            reason=str(exc),
            remedy="Configure worker root mapping on the shared filesystem profile.",
        )

    if (
        route.via_submitter
        and not policy.allow_submitter_relay
        and scope == "submitter_local"
        and backend != "local"
    ):
        # Submitter-local uploads to remote worker: submitter moves bytes
        mover = "submitter"
    elif route.strategy == "relay":
        strategy = "relay"
        mover = "submitter"
    elif strategy == "mount" or route.strategy == "mount":
        strategy = "mount"
        mover = "none"
    else:
        mover = "submitter" if route.via_submitter else "worker"

    return PlannedTransfer(
        target_path=target,
        access=raw.access,
        strategy=strategy,
        source_uri=safe_uri,
        source_profile=src.profile,
        bytes_mover=mover,
        persistence_boundary=_persistence_boundary_for(src, delivery=strategy, backend=backend),
        estimated_bytes=0 if strategy == "mount" else est,
        region=region,
        cost_class="none" if strategy == "mount" else locality,
    )


def _plan_copy_pair(
    src: StorageRef,
    dst: StorageRef,
    *,
    backend: str,
    policy: TransferPolicy,
    size_estimates: dict[str, Optional[int]],
) -> PlannedTransfer:
    safe_src = redact_uri(src.uri)
    safe_dst = redact_uri(dst.uri)
    est = size_estimates.get(safe_src)
    src_prof, src_err = _lookup_profile_offline(src.profile)
    dst_prof, dst_err = _lookup_profile_offline(dst.profile)
    origin, destination = profile_location(src, src_prof), profile_location(dst, dst_prof)
    for side, ref, loc, error in (
        ("Source", src, origin, src_err),
        ("Destination", dst, destination, dst_err),
    ):
        reason = error or _restriction(ref, loc[1], policy)
        if reason:
            return PlannedTransfer(
                target_path=f"copy:{safe_src}->{safe_dst}",
                access="rw",
                strategy="blocked",
                source_uri=safe_src,
                source_profile=src.profile,
                destination_uri=safe_dst,
                destination_profile=dst.profile,
                estimated_bytes=est,
                blocked=True,
                reason=f"{side}: {reason}",
                remedy="Use registered, permitted storage endpoints.",
            )
    locality = route_class(origin, destination)
    src_prov, _ = resolve_provider(src)
    dst_prov, _ = resolve_provider(dst)
    same_provider = src_prov.name == dst_prov.name and src.scheme == dst.scheme
    can_remote_copy = same_provider and dst_prov.capabilities(dst_prof).remote_copy

    if can_remote_copy:
        return PlannedTransfer(
            target_path=f"copy:{safe_src}->{safe_dst}",
            access="rw",
            strategy="remote_copy",
            source_uri=safe_src,
            source_profile=src.profile,
            destination_uri=safe_dst,
            destination_profile=dst.profile,
            bytes_mover="provider",
            persistence_boundary="durable_store",
            estimated_bytes=est,
            region=destination[1],
            cost_class=locality,
        )

    # Provider pair has no direct remote_copy capability!
    if backend == "local" and not policy.allow_submitter_relay:
        return PlannedTransfer(
            target_path=f"copy:{safe_src}->{safe_dst}",
            access="rw",
            strategy="blocked",
            source_uri=safe_src,
            source_profile=src.profile,
            destination_uri=safe_dst,
            destination_profile=dst.profile,
            bytes_mover="submitter",
            persistence_boundary="durable_store",
            estimated_bytes=est,
            cost_class="cross_provider_egress",
            fallback_requires_consent=True,
            blocked=True,
            reason=(
                f"Provider pair ({src.scheme} -> {dst.scheme}) has no direct remote_copy "
                "capability and would relay bytes through the submitting host."
            ),
            remedy="Opt in via TransferPolicy(allow_submitter_relay=True) or run on a worker.",
        )

    return PlannedTransfer(
        target_path=f"copy:{safe_src}->{safe_dst}",
        access="rw",
        strategy="relay" if backend == "local" else "publish",
        source_uri=safe_src,
        source_profile=src.profile,
        destination_uri=safe_dst,
        destination_profile=dst.profile,
        bytes_mover="submitter" if backend == "local" else "worker",
        persistence_boundary="durable_store",
        estimated_bytes=est,
        region=destination[1],
        cost_class=locality,
        fallback_requires_consent=not (policy.allow_fallback_copy or policy.allow_submitter_relay),
    )


def plan_transfers(
    backend: str,
    volumes: dict[str, Union[str, VolumeSpec]],
    *,
    fn_name: str = "function",
    compute_host: Optional[str] = None,
    worker_id: Optional[str] = None,
    worker_region: Optional[str] = None,
    worker_zone: Optional[str] = None,
    policy: Optional[TransferPolicy] = None,
    size_estimates: Optional[dict[str, Optional[int]]] = None,
    bounded_read_targets: Optional[set[str]] = None,
    copy_pairs: Optional[Sequence[tuple[StorageRef, StorageRef]]] = None,
    outputs: Optional[Sequence[Any]] = None,
) -> TransferPlan:
    """Build an offline :class:`TransferPlan` with zero credentials or cloud calls."""
    if backend not in BACKEND_VOLUME_CAPABILITIES:
        raise StorageConfigError(f"Unknown backend {backend!r} for transfer planning.")
    pol = policy or TransferPolicy()
    sizes = dict(size_estimates or {})
    if any(v is not None and (type(v) is not int or v < 0) for v in sizes.values()):
        raise StorageConfigError("Size estimates must be non-negative integer bytes or None.")
    location = (
        backend if backend in ("gcp", "aws", "cloudflare") else None,
        worker_region.lower() if worker_region else None,
        worker_zone,
    )
    bounded = set(bounded_read_targets or ())

    planned: list[PlannedTransfer] = []
    blocked_reasons: list[str] = []
    unknowns: list[str] = []

    for target, raw in sorted(volumes.items()):
        entry = _plan_single_volume(
            target,
            raw,
            backend=backend,
            compute_host=compute_host,
            worker_id=worker_id,
            policy=pol,
            size_estimates=sizes,
            bounded_read_targets=bounded,
            worker_location=location,
        )
        planned.append(entry)

    for dest in outputs or ():
        dest_target = f"/out#{dest.name}"
        dest_spec = VolumeSpec(source=dest.target, access="rw", mode="publish")
        planned.append(
            _plan_single_volume(
                dest_target,
                dest_spec,
                backend=backend,
                compute_host=compute_host,
                worker_id=worker_id,
                policy=pol,
                size_estimates=sizes,
                bounded_read_targets=bounded,
                worker_location=location,
            )
        )

    for src_ref, dst_ref in copy_pairs or ():
        planned.append(
            _plan_copy_pair(src_ref, dst_ref, backend=backend, policy=pol, size_estimates=sizes)
        )

    # Detect duplicate basenames across staged file inputs (common collision footgun)
    staged_basenames: dict[str, list[str]] = {}
    for t in planned:
        if t.strategy == "stage":
            base = PurePosixPath(t.source_uri.rstrip("/")).name
            if base:
                staged_basenames.setdefault(base, []).append(t.target_path)
    for base, targets in sorted(staged_basenames.items()):
        if len(targets) > 1:
            blocked_reasons.append(
                f"Duplicate staged basename {base!r} across targets {', '.join(targets)} "
                "(remedy: disambiguate filenames or mount into distinct subdirectories)."
            )

    total_transfer = 0
    total_scratch = 0
    unknown_transfer_targets: list[str] = []
    unknown_scratch_targets: list[str] = []

    for t in planned:
        if t.blocked and t.reason:
            msg = f"{t.target_path}: {t.reason}"
            if t.remedy:
                msg += f" (remedy: {t.remedy})"
            blocked_reasons.append(msg)
        if t.region is None and t.strategy != "mount":
            unknowns.append(f"{t.target_path}: region unknown")
        if t.cost_class == "unknown":
            unknowns.append(f"{t.target_path}: transfer cost unknown")
        if t.strategy in ("stage", "publish", "relay", "range_read", "remote_copy"):
            if t.estimated_bytes is None:
                unknowns.append(f"{t.target_path}: byte size unknown")
                unknown_transfer_targets.append(t.target_path)
            else:
                total_transfer += t.estimated_bytes
        if t.strategy == "stage" and backend in _EPHEMERAL_BACKENDS:
            if t.estimated_bytes is None:
                unknown_scratch_targets.append(t.target_path)
            else:
                total_scratch += t.estimated_bytes

    if pol.max_transfer_bytes is not None:
        if pol.require_known_sizes_for_budget and unknown_transfer_targets:
            blocked_reasons.append(
                f"max_transfer_bytes={_fmt_bytes(pol.max_transfer_bytes)} requires known sizes, "
                f"but sizes are unknown for {', '.join(unknown_transfer_targets)} "
                "(remedy: supply size_estimates or run preflight_plan() to probe metadata)."
            )
        elif total_transfer > pol.max_transfer_bytes:
            blocked_reasons.append(
                f"Estimated transfer bytes ({_fmt_bytes(total_transfer)}) exceed "
                f"max_transfer_bytes ({_fmt_bytes(pol.max_transfer_bytes)}) "
                "(remedy: mount data in place, narrow inputs, or raise max_transfer_bytes)."
            )

    if pol.max_scratch_bytes is not None:
        if pol.require_known_sizes_for_budget and unknown_scratch_targets:
            blocked_reasons.append(
                f"max_scratch_bytes={_fmt_bytes(pol.max_scratch_bytes)} requires known sizes, "
                f"but scratch sizes are unknown for {', '.join(unknown_scratch_targets)} "
                "(remedy: supply size_estimates or run preflight_plan())."
            )
        elif total_scratch > pol.max_scratch_bytes:
            blocked_reasons.append(
                f"Estimated scratch bytes ({_fmt_bytes(total_scratch)}) exceed "
                f"max_scratch_bytes ({_fmt_bytes(pol.max_scratch_bytes)}) "
                "(remedy: use bounded reads or a native mount)."
            )

    return TransferPlan(
        backend=backend,
        function_name=fn_name,
        ephemeral_worker=backend in _EPHEMERAL_BACKENDS,
        compute_host=compute_host,
        worker_id=worker_id,
        transfers=tuple(planned),
        checks=(),
        policy=pol,
        ok=len(blocked_reasons) == 0,
        blocked_reasons=tuple(blocked_reasons),
        unknowns=tuple(unknowns),
        total_known_transfer_bytes=total_transfer,
        total_known_scratch_bytes=total_scratch,
    )


def _composite_checks(transfers, context, parts):
    """Check the actual upload destination once per bucket and credential profile."""
    from runplz.storage.object_store import GCSProvider

    if parts is None:
        parts = os.environ.get("RUNPLZ_GCS_COMPOSITE_PARTS", "0")
    seen = set()
    for transfer in transfers:
        if transfer.blocked or transfer.strategy not in ("publish", "relay"):
            continue
        if transfer.destination_uri:
            ref = _parse_planned_ref(transfer.destination_uri, transfer.destination_profile)
        else:
            ref = _parse_planned_ref(transfer.source_uri, transfer.source_profile)
        if ref is None or ref.scheme != "gs":
            continue
        try:
            count = int(parts)
        except ValueError as exc:
            raise StorageConfigError("Invalid GCS component count") from exc
        if count <= 1:
            return
        bucket = ref.location.lstrip("/").partition("/")[0]
        key = (bucket, ref.profile)
        if key in seen:
            continue
        seen.add(key)
        seconds = None
        try:
            provider, profile = resolve_provider(ref)
            if isinstance(provider, GCSProvider):
                seconds = provider.soft_delete_seconds(ref, profile=profile)
        except (StorageError, OSError, ValueError):
            # Object write credentials may not include storage.buckets.get.
            pass
        if seconds != 0:
            retention = "unknown" if seconds is None else f"{seconds} seconds"
            yield PreflightCheck(
                name=f"gcs_soft_delete:{bucket}",
                context=context,
                status="warning",
                detail=f"Soft-delete retention for gs://{bucket} is {retention}. "
                "Deleted composite upload parts may continue to incur storage charges.",
                remedy="Set RUNPLZ_GCS_COMPOSITE_PARTS=0 or choose a bucket without soft delete.",
            )


def preflight_plan(
    plan: TransferPlan,
    *,
    context: str = "submitter",
    local_dir: Optional[Path] = None,
    check_tools: bool = True,
    check_metadata: bool = True,
    composite_parts: Optional[Union[str, int]] = None,
    write_probe: bool = False,
    expected_versions: Optional[dict[str, str]] = None,
) -> TransferPlan:
    """Run opt-in preflight checks against ``plan`` from ``submitter`` or ``worker`` context."""
    if context not in ("submitter", "worker"):
        raise StorageConfigError(
            f"preflight context must be 'submitter' or 'worker'; got {context!r}."
        )

    checks: list[PreflightCheck] = list(plan.checks)
    blocked_reasons: list[str] = list(plan.blocked_reasons)
    updated_transfers: list[PlannedTransfer] = list(plan.transfers)
    exp_versions = dict(expected_versions or {})

    # 1. Tool checks
    if check_tools:
        for tool in _BACKEND_REQUIRED_TOOLS.get(plan.backend, ()):
            found = shutil.which(tool)
            if found:
                checks.append(
                    PreflightCheck(
                        name=f"tool:{tool}",
                        context=context,
                        status="passed",
                        detail=f"Found {tool} at {found}",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name=f"tool:{tool}",
                        context=context,
                        status="failed",
                        detail=f"Required CLI {tool!r} not found on PATH.",
                        remedy=f"Install {tool!r} or choose a backend that does not require it.",
                    )
                )
                blocked_reasons.append(
                    f"Missing required CLI {tool!r} for backend {plan.backend!r}."
                )

    # 2. Metadata / version / worker-only distinction / opt-in disposable write probes
    if check_metadata:
        checks.extend(_composite_checks(updated_transfers, context, composite_parts))
        for idx, t in enumerate(updated_transfers):
            if t.blocked:
                continue
            src_ref = _parse_planned_ref(t.source_uri, t.source_profile)
            if src_ref is None:
                continue
            scope = classify_location_scope(src_ref)
            # Worker-only mounts stay pending_worker when preflight runs on submitter!
            if (
                context == "submitter"
                and scope in ("worker_local", "shared_filesystem")
                and plan.backend != "local"
            ):
                checks.append(
                    PreflightCheck(
                        name=f"access:{t.target_path}",
                        context="worker",
                        status="pending_worker",
                        detail=(
                            f"Worker-only {scope} path {t.source_uri} cannot be verified from "
                            "submitter; will validate on the worker before user code runs."
                        ),
                    )
                )
                continue

            try:
                provider, profile = resolve_provider(src_ref)
                prov_caps = provider.capabilities(profile)
                if prov_caps.stat and t.access == "ro":
                    info = provider.stat(src_ref, profile=profile)
                    if info.size is not None and t.estimated_bytes is None:
                        updated_transfers[idx] = replace(t, estimated_bytes=info.size)
                    actual_ver = info.version or info.etag or info.digest
                    exp_ver = exp_versions.get(t.target_path) or exp_versions.get(t.source_uri)
                    if exp_ver is not None and actual_ver != exp_ver:
                        detail = (
                            f"Source version changed for {t.source_uri}: "
                            f"expected {exp_ver!r}, got {actual_ver!r}."
                        )
                        checks.append(
                            PreflightCheck(
                                name=f"version:{t.target_path}",
                                context=context,
                                status="failed",
                                detail=detail,
                                remedy=(
                                    "Refresh pinned version/digest or check upstream mutation."
                                ),
                            )
                        )
                        blocked_reasons.append(detail)
                    else:
                        if context == "submitter" and plan.backend != "local":
                            ver_label = actual_ver or "none"
                            stat_detail = (
                                f"Verified from {context} context "
                                f"(size={_fmt_bytes(info.size)}, version={ver_label}; "
                                "note: local credentials do not prove worker IAM access)."
                            )
                        else:
                            stat_detail = (
                                f"Verified from {context} context (size={_fmt_bytes(info.size)})."
                            )
                        checks.append(
                            PreflightCheck(
                                name=f"stat:{t.target_path}",
                                context=context,
                                status="passed",
                                detail=stat_detail,
                            )
                        )
                if write_probe and t.access == "rw" and prov_caps.write:
                    probe_name = f".runplz-preflight-probe-{uuid.uuid4().hex[:12]}"
                    probe_ref = src_ref.join(probe_name)
                    provider.put(probe_ref, b"probe", overwrite=True, profile=profile)
                    checks.append(
                        PreflightCheck(
                            name=f"write_probe:{t.target_path}",
                            context=context,
                            status="passed",
                            detail=(
                                "Opt-in disposable write probe succeeded at "
                                f"{redact_uri(probe_ref.uri)}."
                            ),
                        )
                    )
            except (StorageNotFoundError, StoragePermissionError, StorageError) as exc:
                checks.append(
                    PreflightCheck(
                        name=f"stat:{t.target_path}",
                        context=context,
                        status="failed",
                        detail=str(exc),
                        remedy="Check path existence, profile credentials, and permissions.",
                    )
                )
                blocked_reasons.append(f"{t.target_path}: {exc}")

    # 3. Local free disk headroom check reusing #177 preflight_collection rules!
    if plan.policy.min_free_bytes is not None:
        disk_entries = [
            CollectionEntry(path=t.target_path.lstrip("/") or "root", size=t.estimated_bytes)
            for t in updated_transfers
            if t.strategy in ("stage", "relay")
        ]
        disk_check = preflight_collection(
            disk_entries,
            CollectionFilter(),
            local_dir or Path.cwd(),
            min_free_bytes=plan.policy.min_free_bytes,
        )
        if disk_check.ok:
            checks.append(
                PreflightCheck(
                    name="disk_headroom",
                    context=context,
                    status="passed",
                    detail=disk_check.format_summary().splitlines()[0],
                )
            )
        else:
            checks.append(
                PreflightCheck(
                    name="disk_headroom",
                    context=context,
                    status="failed",
                    detail=disk_check.reason or "Insufficient disk headroom.",
                    remedy="Free local disk space, narrow inputs, or lower min_free_bytes.",
                )
            )
            blocked_reasons.append(disk_check.reason or "Insufficient disk headroom.")

    total_transfer = sum(
        t.estimated_bytes
        for t in updated_transfers
        if t.estimated_bytes is not None
        and t.strategy in ("stage", "publish", "relay", "range_read")
    )
    total_scratch = sum(
        t.estimated_bytes
        for t in updated_transfers
        if t.estimated_bytes is not None and t.strategy == "stage" and plan.ephemeral_worker
    )
    # Re-evaluate hard budgets with newly discovered metadata sizes
    if (
        plan.policy.max_transfer_bytes is not None
        and total_transfer > plan.policy.max_transfer_bytes
    ):
        blocked_reasons.append(
            f"Preflight transfer bytes ({_fmt_bytes(total_transfer)}) exceed "
            f"max_transfer_bytes ({_fmt_bytes(plan.policy.max_transfer_bytes)})."
        )
    if plan.policy.max_scratch_bytes is not None and total_scratch > plan.policy.max_scratch_bytes:
        blocked_reasons.append(
            f"Preflight scratch bytes ({_fmt_bytes(total_scratch)}) exceed "
            f"max_scratch_bytes ({_fmt_bytes(plan.policy.max_scratch_bytes)})."
        )

    dedup_blocked = tuple(dict.fromkeys(blocked_reasons))
    return replace(
        plan,
        transfers=tuple(updated_transfers),
        checks=tuple(checks),
        ok=len(dedup_blocked) == 0,
        blocked_reasons=dedup_blocked,
        total_known_transfer_bytes=total_transfer,
        total_known_scratch_bytes=total_scratch,
    )


def _parse_planned_ref(uri: str, profile: Optional[str]) -> Optional[StorageRef]:
    from runplz.storage.registry import parse_ref

    try:
        return parse_ref(uri, profile=profile)
    except StorageError:
        return None
