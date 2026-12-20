"""Small offline Linux USD list-price snapshot. Unknown components stay unpriced."""

from __future__ import annotations

from copy import deepcopy

AS_OF = "2026-12-20"
SOURCES = (
    "https://cloud.google.com/products/compute/pricing/accelerator-optimized",
    "https://cloud.google.com/products/compute/pricing/general-purpose",
    "https://cloud.google.com/compute/disks-image-pricing",
    "https://cloud.google.com/compute/all-pricing",
    "https://instances.usage.ai/gcp/compute/region/us-east1",
)

# The regional tables include accelerators on A2 and G2. Separately attached
# GPUs, spot prices and data movement require a site-supplied rate card.
_US_EAST1 = {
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
        "c3-standard-176": 8.870752,
    },
    "boot_gb": {"pd-ssd": 0.000232877, "pd-balanced": 0.000136986, "pd-standard": 0.000054795},
    "local_ssd_gb": 0.000109589,
    "startup_seconds": 0,
    "minimum_seconds": 60,
    "rounding_seconds": 1,
}


def list_prices():
    """Get a private copy. Duration must include setup, idle and teardown time."""
    return {
        "as_of": AS_OF,
        "rates": {"gcp/us-east1/on_demand": deepcopy(_US_EAST1)},
    }
