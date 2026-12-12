"""Rank eligible machines by cost and availability across backends.

Backends filter for resource requirements and provide optional hints such
as wait time or queue depth. Lower hints indicate better availability.
"""

__all__ = [
    "Candidate",
    "MachineChoice",
    "pick_machine",
    "pick_machines",
    "DEFAULT_COST_TOLERANCE",
]


import math
from dataclasses import dataclass
from typing import Iterable, Optional

DEFAULT_COST_TOLERANCE = 0.05


@dataclass(frozen=True)
class Candidate:
    name: str
    hourly_usd: Optional[float]
    availability_hint: Optional[float] = None
    region: Optional[str] = None
    raw: Optional[dict] = None


@dataclass(frozen=True)
class MachineChoice:
    name: str
    hourly_usd: float
    region: Optional[str]
    reason: str


def pick_machine(
    candidates: Iterable[Candidate],
    *,
    cost_tolerance: float = DEFAULT_COST_TOLERANCE,
) -> Optional[MachineChoice]:
    """Return the first ranked machine, or None when no price is usable."""
    ranked = pick_machines(candidates, n=1, cost_tolerance=cost_tolerance)
    return ranked[0] if ranked else None


def pick_machines(
    candidates: Iterable[Candidate],
    *,
    n: int,
    cost_tolerance: float = DEFAULT_COST_TOLERANCE,
) -> list[MachineChoice]:
    """Rank up to n machines with usable hourly prices.

    Within cost_tolerance of the cheapest price, prefer lower availability
    hints, breaking ties by price and placing missing hints last. Remaining
    candidates follow in price order. The tolerance is a finite nonnegative
    fraction (0.05 means 5%).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"pick_machines(n={n!r}): n must be a positive int.")
    if not math.isfinite(cost_tolerance) or cost_tolerance < 0:
        raise ValueError("cost_tolerance must be finite and nonnegative")

    priced = [
        (c.hourly_usd, c)
        for c in candidates
        if c.hourly_usd is not None and 0 < c.hourly_usd < math.inf
    ]
    if not priced:
        return []
    priced.sort(key=lambda item: item[0])
    cheapest, first = priced[0]
    ceiling = cheapest * (1 + cost_tolerance)
    count = sum(price <= ceiling for price, _ in priced)
    # Stable sort preserves price order for equal or missing hints.
    priced[:count] = sorted(
        priced[:count],
        key=lambda item: (
            item[1].availability_hint is None,
            item[1].availability_hint,
        ),
    )

    winner = priced[0][1]
    reason = "cheapest"
    if winner is not first:
        reason = f"within {cost_tolerance:.0%} of cheapest ${cheapest:.3f}/hr "
        hint, baseline = winner.availability_hint, first.availability_hint
        if baseline is None:
            reason += f"with lowest availability hint ({hint})"
        else:
            reason += f"but lower availability hint ({hint} vs {baseline})"
    elif first.availability_hint is not None:
        reason = "cheapest (also lowest availability hint in tolerance band)"
    elif count > 1:
        reason = (
            f"cheapest, {count - 1} other candidate(s) within "
            f"{cost_tolerance:.0%} but none had an availability hint"
        )
    return [
        MachineChoice(c.name, price, c.region, reason if i == 0 else f"fallback #{i}")
        for i, (price, c) in enumerate(priced[:n])
    ]
