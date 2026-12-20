"""Storage placement hints and directional transfer evidence. All prices are USD per GiB."""

from __future__ import annotations

import math
import time

from runplz import inventory
from runplz.storage.planning import profile_location, route_class

__all__ = ["resolve", "site", "route_key", "quote"]


def site(scope: inventory.Scope, *, zone=None, kind="worker", ttl_seconds=3600):
    """Describe declared worker, scratch or shared-mount placement without looking up paths."""
    if (zone is not None and zone not in scope.zones) or kind not in (
        "worker",
        "scratch",
        "shared",
    ):
        raise ValueError("Unknown storage kind or zone outside scope")
    return {
        **scope.observation("declared placement", ttl_seconds),
        "origin": "caller",
        "provider": scope.provider,
        "kind": kind,
        "region": scope.region,
        "zone": zone,
        "status": "declared",
    }


def resolve(ref, *, profile=None, live_scope: inventory.Scope | None = None, ttl_seconds=3600):
    """Resolve a StorageRef from profile hints or an explicit bucket metadata request."""
    provider, region, zone = profile_location(ref, profile)
    if profile and ((ref.profile and ref.profile != profile.name) or ref.scheme != profile.scheme):
        raise ValueError("Storage profile does not match reference")
    if live_scope:
        if ref.profile and not profile:
            raise ValueError("Pass the named profile for live discovery")
        if provider != live_scope.provider or provider not in ("gcp", "aws"):
            raise ValueError("Cannot query storage outside approved provider")
        if profile:
            account = profile.project if provider == "gcp" else profile.account_id
            if (
                (account and account != live_scope.account)
                or (region and region != live_scope.region)
                or (zone and zone not in live_scope.zones)
            ):
                raise ValueError("Storage profile outside approved scope")
        data = inventory.bucket_location(
            live_scope, ref.location.split("/", 1)[0], ttl_seconds=ttl_seconds
        )
    else:
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("Expected positive integer TTL")
        data = dict(
            schema_version=1,
            provider=provider,
            region=region,
            zone=zone,
            kind="bucket" if provider else "unknown",
            origin="caller",
            method="storage profile",
            observed_at=time.time(),
            ttl_seconds=ttl_seconds,
            status="declared" if provider and region else "missing",
        )
    return {**data, "pinned": bool(ref.version or ref.digest)}


def route_key(source, destination):
    """Key by service and exact directed geography. Never reverse or extrapolate a price."""

    def place(d):
        return tuple(
            d.get(k) for k in ("provider", "kind", "region", "zone", "location_type", "location")
        ) + (tuple(d.get("regions", ())),)

    return place(source), place(destination)


def quote(source, destination, bytes_count, *, rates, now=None):
    """Quote one leg from dated route-specific evidence. Missing components stay unknown."""
    if bytes_count is not None and (type(bytes_count) is not int or bytes_count < 0):
        raise ValueError("Expected a nonnegative byte count")

    def location(d):
        return d.get("provider"), d.get("region"), d.get("zone")

    direction = route_key(source, destination)
    route = route_class(location(source), location(destination))
    if route == "unknown" and all(
        d.get("region") or d.get("location") for d in (source, destination)
    ):
        route = (
            "multi_region"
            if source["provider"] == destination["provider"]
            else "cross_provider_egress"
        )
    card = rates.get(direction, {})
    evidence = inventory.status(card, now=now)
    locations = [inventory.status(d, now=now) for d in (source, destination)]
    if any(v not in ("declared", "observed") for v in locations) or route == "unknown":
        evidence = "unknown_location"
    if not card.get("origin") and evidence == "observed":
        evidence = "missing"
    costs = {}
    for component in ("egress", "ingress", "retrieval", "nat"):
        rate = card.get("usd_per_gib", {}).get(component) if evidence == "observed" else None
        if rate is not None and (
            type(rate) not in (float, int) or not math.isfinite(rate) or rate < 0
        ):
            raise ValueError("Invalid transfer rate")
        costs[component] = dict(
            usd_per_gib=rate,
            usd=rate * (bytes_count / 2**30)
            if bytes_count is not None and rate is not None
            else None,
        )
    unknown = [k for k, v in costs.items() if v["usd"] is None]
    return dict(
        schema_version=1,
        direction=direction,
        route=route,
        bytes=bytes_count,
        method="directional rate card",
        origin=card.get("origin"),
        observed_at=card.get("observed_at"),
        ttl_seconds=card.get("ttl_seconds"),
        rate_status=evidence,
        location_status=locations,
        components=costs,
        unknown=unknown,
        total_usd=None
        if unknown
        else sum(v["usd"] for v in costs.values() if v["usd"] is not None),
    )
