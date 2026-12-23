"""Small offline Linux USD list-price snapshot. Unknown components stay unpriced."""

from __future__ import annotations

from copy import deepcopy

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
    """Get a private copy. Duration must include setup, idle and teardown time."""
    return {
        "as_of": AS_OF,
        "rates": {
            f"gcp/{region}/{model}": deepcopy(table)
            for region in ("us-east1", "us-central1")
            for model, table in (("on_demand", _ON_DEMAND), ("flex_start", _FLEX))
        },
    }
