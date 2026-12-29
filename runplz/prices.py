"""Offline USD list prices for GCE Linux VMs and Modal Functions."""

from __future__ import annotations

from copy import deepcopy

__all__ = ["AS_OF", "SOURCES", "list_prices"]

# Default date and sources for the GCE snapshot. Modal has its own provenance.
AS_OF = "2026-12-23"
SOURCES = (
    "https://cloud.google.com/products/compute/pricing/accelerator-optimized",
    "https://cloud.google.com/products/compute/pricing/compute-optimized",
    "https://cloud.google.com/products/compute/pricing/general-purpose",
    "https://cloud.google.com/compute/disks-image-pricing",
    "https://cloud.google.com/compute/all-pricing",
    "https://instances.usage.ai/gcp/compute/region/us-east1",
    "https://instances.usage.ai/gcp/compute/region/us-central1",
    "https://cloud.google.com/products/dws/pricing",
)

# Modal quotes a physical core (two vCPUs) at $0.0000131 per second.
# Use whole seconds for planning, with no additional startup or minimum.
_MODAL = {
    "as_of": "2026-12-29",
    "source_url": "https://modal.com/pricing",
    "vcpu_second": 0.0000131 / 2,
    "memory_gib_second": 0.00000222,
    "gpu_second": {
        "T4": 0.000150,
        "L4": 0.000206,
        "A10G": 0.000275,  # Listed as A10 by Modal.
        "L40S": 0.000553,
        "A100-40GB": 0.000608,
        "A100-80GB": 0.000747,
        "H100": 0.001192,
        "H200": 0.001386,
        "B200": 0.002081,
    },
    "startup_seconds": 0,
    "minimum_seconds": 0,
    "rounding_seconds": 1,
}

# Machine totals include fixed accelerators and bundled scratch. Separately attached
# GPUs, spot prices and data movement require a site-supplied rate card.
_ON_DEMAND = {
    "machines": {
        "a2-highgpu-1g": 3.673385,
        "a2-highgpu-2g": 7.34677,
        "a2-highgpu-4g": 14.69354,
        "a2-highgpu-8g": 29.38708,
        # Regional whole-GPU machine totals, rounded as published by Usage AI.
        "g4-standard-48": 4.50,
        "g4-standard-96": 9.00,
        "g4-standard-192": 18.00,
        "g4-standard-384": 35.999,
        "g2-standard-4": 0.706832276,
        "g2-standard-8": 0.853624312,
        "g2-standard-12": 1.000416348,
        "g2-standard-16": 1.147208384,
        "g2-standard-24": 2.000832696,
        "g2-standard-32": 1.734376528,
        "g2-standard-48": 4.001665392,
        "g2-standard-96": 8.003330784,
        "n2-standard-2": 0.097118,
        "n2-standard-4": 0.194236,
        "n2-standard-8": 0.388472,
        "n2-standard-16": 0.776944,
        "n2-standard-32": 1.553888,
        "n2-standard-64": 3.107776,
        "c2d-standard-112": 5.084688,
        "n2-standard-128": 6.215552,
        "n2d-standard-128": 5.407488,
        "n2d-standard-224": 9.463104,
        "c3-standard-176": 8.870752,
        "c3-standard-176-lssd": 10.186,
        "a3-highgpu-8g": 88.490000119,
    },
    "boot_gb": {
        "pd-ssd": 0.000232877,
        "pd-balanced": 0.000136986,
        "pd-standard": 0.000054795,
        "hyperdisk-balanced": 0.000109589,
    },
    "local_ssd_gb": 0.000109589,
    "startup_seconds": 0,
    "minimum_seconds": 60,
    "rounding_seconds": 1,
}


# Google's standalone DWS Flex-start table. Variable snapshot, not a Spot
# quote. The 1/2/4 GPU A3 High shapes cannot run on demand.
_FLEX = {
    **_ON_DEMAND,
    "machines": {
        "a3-highgpu-1g": 5.73,
        "a3-highgpu-2g": 11.46,
        "a3-highgpu-4g": 22.92,
        "a3-highgpu-8g": 45.83,
    },
    "reference_only": True,
}


def list_prices():
    """Get a private copy. A rate entry's own date overrides the snapshot date."""
    rates: dict[str, dict] = {
        f"gcp/{region}/{model}": deepcopy(table)
        for region in ("us-east1", "us-central1")
        for model, table in (("on_demand", _ON_DEMAND), ("flex_start", _FLEX))
    }
    rates["modal/default/on_demand"] = deepcopy(_MODAL)
    return {"as_of": AS_OF, "rates": rates}
