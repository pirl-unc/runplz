"""Provider-agnostic multi-candidate placement failover and stockout ledger (#522).

Replaces ad-hoc per-backend stockout loops with one shared model usable across
GCE, EC2, Slurm, and other backends:

- :class:`PlacementCandidate` describes one concrete site/shape/purchase-model
  target (for example ``g4-standard-96`` Flex-Start in ``us-central1-a``, an
  EC2 ``p4d.24xlarge`` Spot in a subnet, or a Slurm partition/QoS/GRES triple).
- :class:`StockoutLedger` tracks live per-placement stockout, quota, dead-boot,
  and unsupported cooldowns across concurrent shards and waves.
- :class:`PlacementPolicy` declares ordered candidate lists, zone rotation,
  purchase-model fallback, wait budgets, and cooldown intervals.
- :func:`failover_allocate` runs the shared allocation loop across ranked
  candidates, integrating with :mod:`runplz.teardown` when a quota ceiling is
  reached while same-zone teardowns are still finishing.
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from runplz import monitor
from runplz.backends.provisioning import CapacityExhausted

if TYPE_CHECKING:
    from runplz.config import FlexStart

__all__ = [
    "VALID_PROVISIONING_MODELS",
    "PlacementCandidate",
    "StockoutLedger",
    "PlacementPolicy",
    "AttemptOutcome",
    "failover_allocate",
    "resolve_placement_policy",
]

VALID_PROVISIONING_MODELS = ("on_demand", "spot", "flex_start", "batch")
_VALID_OUTCOME_STATUSES = frozenset({"allocated", "capacity", "quota", "unsupported", "error"})


@dataclass(frozen=True)
class PlacementCandidate:
    """One concrete provider placement across shape, accelerator, site, and purchase model."""

    provider: str
    machine: Optional[str] = None
    accelerator: Optional[str] = None
    zone: Optional[str] = None
    region: Optional[str] = None
    provisioning: str = "on_demand"
    flex_start: Optional["FlexStart"] = None
    subnet_id: Optional[str] = None
    qos: Optional[str] = None
    label: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError(
                f"PlacementCandidate.provider must be a non-empty string; got {self.provider!r}."
            )
        provider = self.provider.strip().lower()
        object.__setattr__(self, "provider", provider)
        for field_name in ("machine", "accelerator", "zone", "region", "subnet_id", "qos", "label"):
            val = getattr(self, field_name)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(
                    f"PlacementCandidate.{field_name} must be a non-empty string or None; "
                    f"got {val!r}."
                )
        if self.flex_start is not None:
            from runplz.config import FlexStart

            if not isinstance(self.flex_start, FlexStart):
                raise ValueError("PlacementCandidate.flex_start must be a FlexStart instance.")
            if self.provisioning == "on_demand":
                object.__setattr__(self, "provisioning", "flex_start")
            elif self.provisioning != "flex_start":
                raise ValueError(
                    "PlacementCandidate with flex_start requires provisioning='flex_start'."
                )
        if self.provisioning not in VALID_PROVISIONING_MODELS:
            raise ValueError(
                f"PlacementCandidate.provisioning must be one of {VALID_PROVISIONING_MODELS}; "
                f"got {self.provisioning!r}."
            )

    @property
    def key(self) -> tuple[str, str, str, str, str, str, str]:
        """Canonical hashable identity for deduplication and cooldown tracking."""
        return (
            self.provider,
            self.zone or self.region or "",
            self.subnet_id or "",
            self.machine or "",
            self.accelerator or "",
            self.provisioning,
            self.qos or "",
        )

    @property
    def site(self) -> Optional[str]:
        """Primary site identifier (zone, subnet, or region)."""
        return self.zone or self.subnet_id or self.region

    def display(self) -> str:
        """Compact human-readable description for allocation logs."""
        if self.label:
            return self.label
        parts = [p for p in (self.machine, self.accelerator) if p]
        head = " ".join(parts) if parts else self.provider
        site = self.site
        extra = [self.provisioning]
        if self.qos:
            extra.append(f"qos={self.qos}")
        suffix = f" ({', '.join(extra)})"
        return f"{head}{suffix} in {site}" if site else f"{head}{suffix}"


class StockoutLedger:
    """Thread-safe live cooldown ledger shared across waves, shards, and retries."""

    def __init__(
        self,
        *,
        default_stockout_cooldown_s: float = 300.0,
        default_quota_cooldown_s: float = 60.0,
        default_dead_boot_cooldown_s: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, val in (
            ("default_stockout_cooldown_s", default_stockout_cooldown_s),
            ("default_quota_cooldown_s", default_quota_cooldown_s),
            ("default_dead_boot_cooldown_s", default_dead_boot_cooldown_s),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or val < 0
                or not math.isfinite(val)
            ):
                raise ValueError(f"StockoutLedger({name}=...) must be >= 0; got {val!r}.")
        self._default_stockout_s = float(default_stockout_cooldown_s)
        self._default_quota_s = float(default_quota_cooldown_s)
        self._default_dead_boot_s = float(default_dead_boot_cooldown_s)
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (expires_at_monotonic, reason)
        self._cooldowns: dict[tuple[str, ...], tuple[float, str]] = {}
        self._unsupported: dict[tuple[str, ...], str] = {}

    @staticmethod
    def _coerce_key(candidate: PlacementCandidate | tuple[str, ...]) -> tuple[str, ...]:
        return candidate.key if isinstance(candidate, PlacementCandidate) else tuple(candidate)

    def record_stockout(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        cooldown_seconds: Optional[float] = None,
        reason: str = "capacity",
    ) -> None:
        """Mark ``candidate`` as temporarily stocked out."""
        ttl = self._default_stockout_s if cooldown_seconds is None else max(0.0, cooldown_seconds)
        if ttl <= 0:
            return
        with self._lock:
            self._cooldowns[self._coerce_key(candidate)] = (self._clock() + ttl, reason)

    def record_quota_exhausted(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        cooldown_seconds: Optional[float] = None,
        reason: str = "quota",
    ) -> None:
        """Mark ``candidate`` as temporarily quota-limited."""
        ttl = self._default_quota_s if cooldown_seconds is None else max(0.0, cooldown_seconds)
        if ttl <= 0:
            return
        with self._lock:
            self._cooldowns[self._coerce_key(candidate)] = (self._clock() + ttl, reason)

    def record_dead_boot(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        cooldown_seconds: Optional[float] = None,
        reason: str = "dead_boot",
    ) -> None:
        """Demote a placement whose allocated VM failed to boot/reach SSH."""
        ttl = self._default_dead_boot_s if cooldown_seconds is None else max(0.0, cooldown_seconds)
        if ttl <= 0:
            return
        with self._lock:
            self._cooldowns[self._coerce_key(candidate)] = (self._clock() + ttl, reason)

    def record_unsupported(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        reason: str = "unsupported",
    ) -> None:
        """Permanently exclude a placement rejected as non-existent in that site."""
        with self._lock:
            key = self._coerce_key(candidate)
            self._unsupported[key] = reason
            self._cooldowns.pop(key, None)

    def record_success(self, candidate: PlacementCandidate | tuple[str, ...]) -> None:
        """Clear any active cooldown after a successful allocation."""
        with self._lock:
            self._cooldowns.pop(self._coerce_key(candidate), None)

    def is_unsupported(self, candidate: PlacementCandidate | tuple[str, ...]) -> bool:
        with self._lock:
            return self._coerce_key(candidate) in self._unsupported

    def remaining_cooldown(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        now: Optional[float] = None,
    ) -> float:
        """Return remaining cooldown seconds for ``candidate`` (0.0 if healthy)."""
        t = self._clock() if now is None else now
        key = self._coerce_key(candidate)
        with self._lock:
            entry = self._cooldowns.get(key)
            if entry is None:
                return 0.0
            remaining = entry[0] - t
            if remaining <= 0:
                self._cooldowns.pop(key, None)
                return 0.0
            return remaining

    def is_cooled_down(
        self,
        candidate: PlacementCandidate | tuple[str, ...],
        *,
        now: Optional[float] = None,
    ) -> bool:
        return self.remaining_cooldown(candidate, now=now) > 0.0

    def rank(
        self,
        candidates: Sequence[PlacementCandidate],
        *,
        now: Optional[float] = None,
        include_cooled_down: bool = True,
    ) -> list[PlacementCandidate]:
        """Order healthy candidates first (in priority order), cooled-down candidates last."""
        t = self._clock() if now is None else now
        healthy: list[PlacementCandidate] = []
        cooled: list[tuple[float, int, PlacementCandidate]] = []
        seen: set[tuple[str, ...]] = set()
        with self._lock:
            for idx, cand in enumerate(candidates):
                key = cand.key
                if key in seen or key in self._unsupported:
                    continue
                seen.add(key)
                entry = self._cooldowns.get(key)
                if entry is not None:
                    remaining = entry[0] - t
                    if remaining > 0:
                        if include_cooled_down:
                            cooled.append((remaining, idx, cand))
                        continue
                    self._cooldowns.pop(key, None)
                healthy.append(cand)
        cooled.sort(key=lambda item: (item[0], item[1]))
        return healthy + [cand for _, _, cand in cooled]

    def clear(self) -> None:
        """Reset all recorded cooldowns and unsupported marks."""
        with self._lock:
            self._cooldowns.clear()
            self._unsupported.clear()

    def snapshot(self, *, now: Optional[float] = None) -> dict[str, Any]:
        """Return an immutable diagnostic view of active cooldowns and unsupported sites."""
        t = self._clock() if now is None else now
        with self._lock:
            active_cooldowns = {
                ":".join(k): {"remaining_seconds": round(exp - t, 2), "reason": reason}
                for k, (exp, reason) in self._cooldowns.items()
                if exp > t
            }
            unsupported = {":".join(k): reason for k, reason in self._unsupported.items()}
        return {"cooldowns": active_cooldowns, "unsupported": unsupported}


@dataclass(frozen=True)
class PlacementPolicy:
    """Declarative multi-candidate placement and stockout failover policy (#522)."""

    candidates: tuple[PlacementCandidate, ...] = ()
    zones: tuple[str, ...] = ()
    rotate_zones: bool = False
    purchase_models: tuple[str, ...] = ()
    flex_start: Optional["FlexStart"] = None
    capacity_wait_seconds: int = 0
    stockout_cooldown_seconds: float = 300.0
    quota_cooldown_seconds: float = 60.0
    dead_boot_cooldown_seconds: float = 600.0
    max_dead_boot_replacements: int = 1
    failover_on_quota: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, (tuple, list)):
            raise ValueError("PlacementPolicy.candidates must be a sequence of PlacementCandidate.")
        candidates = tuple(self.candidates)
        if not all(isinstance(c, PlacementCandidate) for c in candidates):
            raise ValueError("Every PlacementPolicy.candidates entry must be a PlacementCandidate.")
        object.__setattr__(self, "candidates", candidates)

        if not isinstance(self.zones, (tuple, list)) or not all(
            isinstance(z, str) and z.strip() for z in self.zones
        ):
            raise ValueError("PlacementPolicy.zones must be a sequence of non-empty strings.")
        object.__setattr__(self, "zones", tuple(z.strip() for z in self.zones))

        if not isinstance(self.rotate_zones, bool):
            raise ValueError("PlacementPolicy.rotate_zones must be a bool.")

        if not isinstance(self.purchase_models, (tuple, list)):
            raise ValueError("PlacementPolicy.purchase_models must be a sequence of strings.")
        models = tuple(self.purchase_models)
        for m in models:
            if m not in VALID_PROVISIONING_MODELS:
                raise ValueError(
                    f"PlacementPolicy.purchase_models entries must be in "
                    f"{VALID_PROVISIONING_MODELS}; got {m!r}."
                )
        object.__setattr__(self, "purchase_models", models)

        if self.flex_start is not None:
            from runplz.config import FlexStart

            if not isinstance(self.flex_start, FlexStart):
                raise ValueError("PlacementPolicy.flex_start must be a FlexStart or None.")

        if (
            isinstance(self.capacity_wait_seconds, bool)
            or not isinstance(self.capacity_wait_seconds, int)
            or not 0 <= self.capacity_wait_seconds <= 86400
        ):
            raise ValueError(
                "PlacementPolicy.capacity_wait_seconds must be an integer from 0 to 86400."
            )
        for field_name in (
            "stockout_cooldown_seconds",
            "quota_cooldown_seconds",
            "dead_boot_cooldown_seconds",
        ):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or val < 0
                or not math.isfinite(val)
            ):
                raise ValueError(f"PlacementPolicy.{field_name} must be >= 0; got {val!r}.")
        if (
            isinstance(self.max_dead_boot_replacements, bool)
            or not isinstance(self.max_dead_boot_replacements, int)
            or self.max_dead_boot_replacements < 0
        ):
            raise ValueError(
                "PlacementPolicy.max_dead_boot_replacements must be a non-negative integer."
            )
        if not isinstance(self.failover_on_quota, bool):
            raise ValueError("PlacementPolicy.failover_on_quota must be a bool.")

    def _rotated_zones(self, zones: Sequence[str], rotation_index: int) -> list[str]:
        unique = list(dict.fromkeys(zones))
        if not unique or not self.rotate_zones:
            return unique
        shift = rotation_index % len(unique)
        return unique[shift:] + unique[:shift]

    def expand(
        self,
        provider: str,
        default_candidates: Sequence[PlacementCandidate],
        *,
        rotation_index: int = 0,
    ) -> list[PlacementCandidate]:
        """Materialize ordered, deduplicated candidates for ``provider``."""
        norm = provider.strip().lower()
        if self.candidates:
            matching = [c for c in self.candidates if c.provider == norm]
            if not matching:
                providers = sorted({c.provider for c in self.candidates})
                raise ValueError(
                    f"PlacementPolicy has no candidates for backend {norm!r} "
                    f"(declared providers: {providers})."
                )
            base_list = matching
        else:
            base_list = list(default_candidates)

        zones = self._rotated_zones(self.zones, rotation_index) if self.zones else []
        expanded: list[PlacementCandidate] = []
        for cand in base_list:
            if zones and cand.zone is None:
                for z in zones:
                    expanded.append(replace(cand, zone=z))
            else:
                expanded.append(cand)

        if self.rotate_zones and not zones and expanded:
            distinct_sites = list(dict.fromkeys(c.site for c in expanded if c.site))
            if len(distinct_sites) > 1:
                shift = rotation_index % len(distinct_sites)
                rotated = distinct_sites[shift:] + distinct_sites[:shift]
                order = {site: idx for idx, site in enumerate(rotated)}
                # Preserve shape/purchase-model group ordering while rotating zones inside groups.
                grouped: list[list[PlacementCandidate]] = []
                group_keys: dict[tuple, list[PlacementCandidate]] = {}
                for cand in expanded:
                    gkey = (cand.provider, cand.machine, cand.accelerator, cand.provisioning)
                    bucket = group_keys.get(gkey)
                    if bucket is None:
                        bucket = []
                        group_keys[gkey] = bucket
                        grouped.append(bucket)
                    bucket.append(cand)
                rotated_list: list[PlacementCandidate] = []
                for bucket in grouped:
                    rotated_list.extend(sorted(bucket, key=lambda c: order.get(c.site or "", 0)))
                expanded = rotated_list

        if self.purchase_models and not self.candidates:
            phased: list[PlacementCandidate] = []
            for model in self.purchase_models:
                for cand in expanded:
                    fs = self.flex_start if model == "flex_start" else None
                    if model == "flex_start" and fs is None and cand.flex_start is not None:
                        fs = cand.flex_start
                    phased.append(replace(cand, provisioning=model, flex_start=fs))
            expanded = phased

        deduped: list[PlacementCandidate] = []
        seen: set[tuple[str, ...]] = set()
        for cand in expanded:
            if cand.key not in seen:
                seen.add(cand.key)
                deduped.append(cand)
        return deduped


@dataclass(frozen=True)
class AttemptOutcome:
    """Result of one provider placement attempt in :func:`failover_allocate`."""

    status: str
    value: Any = None
    error: Optional[Exception] = None

    def __post_init__(self) -> None:
        if self.status not in _VALID_OUTCOME_STATUSES:
            raise ValueError(
                f"AttemptOutcome.status must be one of {sorted(_VALID_OUTCOME_STATUSES)}; "
                f"got {self.status!r}."
            )


def resolve_placement_policy(
    app: Any, backend: str, function: Any = None
) -> Optional[PlacementPolicy]:
    """Resolve effective PlacementPolicy: Function override > backend config > App default."""
    fn_policy = getattr(function, "placement_policy", None) if function is not None else None
    if fn_policy is not None:
        return fn_policy
    cfg = app.resolve_config(backend, function) if app is not None else None
    cfg_policy = getattr(cfg, "placement_policy", None) if cfg is not None else None
    if cfg_policy is not None:
        return cfg_policy
    return getattr(app, "placement_policy", None) if app is not None else None


def failover_allocate(
    candidates: Sequence[PlacementCandidate],
    *,
    try_candidate: Callable[[PlacementCandidate, int, float], AttemptOutcome],
    ledger: Optional[StockoutLedger] = None,
    capacity_wait_seconds: int = 0,
    stockout_cooldown_seconds: float = 300.0,
    quota_cooldown_seconds: float = 60.0,
    failover_on_quota: bool = False,
    on_quota_wait: Optional[Callable[[PlacementCandidate], bool]] = None,
    wait_fn: Optional[Callable[[float], None]] = None,
    clock: Callable[[], float] = time.monotonic,
    uniform_fn: Optional[Callable[[float, float], float]] = None,
    provider_label: str = "",
    prior_attempts: int = 0,
    prior_waited_seconds: float = 0.0,
) -> tuple[PlacementCandidate, Any, int, float]:
    """Try ranked placement candidates with stockout failover, cooldowns, and wait budget.

    Returns ``(chosen_candidate, value, attempts, waited_seconds)`` on success.
    Raises :class:`CapacityExhausted` when every candidate stocks out across the
    configured wait window, or re-raises terminal unsupported / quota / provider errors.
    """
    if not candidates:
        raise ValueError("failover_allocate requires at least one PlacementCandidate.")

    active_ledger = ledger if ledger is not None else StockoutLedger(clock=clock)
    sleep_fn = wait_fn if wait_fn is not None else monitor.wait_for_capacity
    sample_uniform = uniform_fn if uniform_fn is not None else random.uniform
    deadline = clock() + float(capacity_wait_seconds)
    backoff = min(4.0, float(capacity_wait_seconds) / 2.0) if capacity_wait_seconds > 0 else 0.0
    attempts = int(prior_attempts)
    waited = float(prior_waited_seconds)
    last_capacity_err: Optional[Exception] = None
    last_quota_err: Optional[Exception] = None
    last_unsupported_err: Optional[Exception] = None
    prefix = f"+ {provider_label}: " if provider_label else "+ runplz: "

    first_round = True
    while True:
        if not first_round and clock() >= deadline:
            break
        ranked = active_ledger.rank(candidates, now=clock(), include_cooled_down=True)
        if not ranked:
            if last_unsupported_err is not None:
                raise last_unsupported_err
            raise CapacityExhausted(
                f"No supported placement candidates remain after {attempts} attempt(s).",
                attempts=attempts,
                waited_seconds=waited,
            )

        round_had_capacity = False
        round_had_quota = False
        for cand in ranked:
            if not first_round and clock() >= deadline:
                break
            quota_retried = False
            while True:
                attempts += 1
                outcome = try_candidate(cand, attempts, waited)
                if outcome.status == "allocated":
                    active_ledger.record_success(cand)
                    return cand, outcome.value, attempts, waited
                if outcome.status == "unsupported":
                    active_ledger.record_unsupported(cand)
                    last_unsupported_err = outcome.error
                    if not active_ledger.rank(candidates, now=clock(), include_cooled_down=True):
                        if outcome.error is not None:
                            raise outcome.error
                        raise CapacityExhausted(
                            f"All placement candidates unsupported after {attempts} attempt(s).",
                            attempts=attempts,
                            waited_seconds=waited,
                        )
                    break
                if outcome.status == "quota":
                    if not quota_retried and on_quota_wait is not None and on_quota_wait(cand):
                        quota_retried = True
                        attempts -= 1
                        continue
                    active_ledger.record_quota_exhausted(
                        cand, cooldown_seconds=quota_cooldown_seconds
                    )
                    if not failover_on_quota:
                        if outcome.error is not None:
                            raise outcome.error
                        raise RuntimeError(f"Quota exceeded for {cand.display()}")
                    last_quota_err = outcome.error
                    round_had_quota = True
                    break
                if outcome.status == "capacity":
                    active_ledger.record_stockout(cand, cooldown_seconds=stockout_cooldown_seconds)
                    last_capacity_err = outcome.error
                    round_had_capacity = True
                    break
                if outcome.error is not None:
                    raise outcome.error
                raise RuntimeError(f"Placement attempt failed for {cand.display()}")

        first_round = False
        if not round_had_capacity:
            if round_had_quota and last_quota_err is not None:
                raise last_quota_err
            if last_unsupported_err is not None:
                raise last_unsupported_err
            break
        remaining = deadline - clock()
        if capacity_wait_seconds <= 0 or remaining <= 0:
            break
        delay = min(remaining, sample_uniform(backoff / 2.0, backoff)) if backoff > 0 else remaining
        print(f"{prefix}stockout after {attempts} attempts, waiting {delay:.1f}s", flush=True)
        wait_start = clock()
        try:
            sleep_fn(delay)
        finally:
            waited += max(0.0, clock() - wait_start)
            monitor.event(capacity_wait_seconds=waited)
        backoff = min(30.0, max(backoff, 1.0) * 2.0)

    monitor.event(capacity_exhausted=1)
    detail = f": {last_capacity_err}" if last_capacity_err is not None else ""
    exc = CapacityExhausted(
        f"No worker created after {attempts} placement attempts{detail}",
        attempts=attempts,
        waited_seconds=waited,
    )
    if last_capacity_err is not None:
        raise exc from last_capacity_err
    raise exc
