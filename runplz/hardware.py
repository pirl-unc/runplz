"""Local, read-only discovery of visible hardware. No provisioning or allocation."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict, replace

from runplz.accelerators import Device, cuda_features

__all__ = ["discover", "devices", "cuda_model"]


_GPU_TIER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bB200\b", re.IGNORECASE), "B200"),
    (re.compile(r"\bH200\b", re.IGNORECASE), "H200"),
    (re.compile(r"\bH100\b", re.IGNORECASE), "H100"),
    (re.compile(r"\bA100\b", re.IGNORECASE), "A100"),
    (re.compile(r"\bL40S\b", re.IGNORECASE), "L40S"),
    (re.compile(r"\bL40\b", re.IGNORECASE), "L40"),
    (re.compile(r"\bL4\b", re.IGNORECASE), "L4"),
    (re.compile(r"\bA10G\b", re.IGNORECASE), "A10G"),
    (re.compile(r"\bA10\b", re.IGNORECASE), "A10"),
    (re.compile(r"\bV100\b", re.IGNORECASE), "V100"),
    (re.compile(r"\bT4\b", re.IGNORECASE), "T4"),
    (re.compile(r"RTX\s+PRO\s+6000", re.IGNORECASE), "G4"),
)


def cuda_model(raw_name: str) -> str:
    cleaned = raw_name.strip()
    for pat, label in _GPU_TIER_PATTERNS:
        if pat.search(cleaned):
            return label
    return cleaned


def _read(*cmd):
    result = subprocess.run(list(cmd), text=True, capture_output=True, check=True, timeout=3)
    if len(result.stdout) > 2**20:
        raise ValueError("Excessive probe output")
    return result.stdout


def _gb(value, unit):
    if isinstance(value, dict):
        unit = value["unit"]
        value = value["value"]
    scale = {"B": 1, "MB": 10**6, "MIB": 2**20, "GB": 10**9, "GIB": 2**30}.get(unit.upper())
    if not scale or not re.fullmatch(r"\d+(?:\.\d+)?", str(value)):
        return None
    gb = float(value) * scale / 1e9
    return round(gb, 6) if math.isfinite(gb) and gb > 0 else None


def _rows(runtime):
    if runtime == "cuda":
        text = _read(
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        )
        return list(csv.reader(text.splitlines(), skipinitialspace=True))
    if runtime == "rocm":
        try:
            data = json.loads(_read("amd-smi", "static", "--asic", "--vram", "--json"))
            return data["gpu_data"] if isinstance(data, dict) else data
        except FileNotFoundError:
            data = json.loads(
                _read("rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json")
            )
            return [v for k, v in data.items() if re.fullmatch(r"card\d+", k)]
    if runtime == "level-zero":
        return json.loads(_read("xpu-smi", "discovery", "-j"))["device_list"]
    return json.loads(_read("system_profiler", "SPDisplaysDataType", "-json"))["SPDisplaysDataType"]


def _device(runtime, row):
    features = ()
    cc = None
    if runtime == "cuda":
        raw, memory, version = row
        gb = _gb(memory, "MiB")
        name = cuda_model(raw)
        if name == "A100" and gb:
            if 38 <= gb < 50:
                name = "A100-40GB"
            elif 76 <= gb < 90:
                name = "A100-80GB"
        if re.fullmatch(r"\d+\.\d+", version):
            major, minor = version.split(".")
            cc = (int(major), int(minor))
            features = cuda_features(cc)
    elif runtime == "rocm":
        if "asic" in row:
            name = row["asic"]["market_name"]
            gb = _gb(row.get("vram", {}).get("size"), "MB")
        else:
            name = row["Card series"]
            gb = _gb(row.get("VRAM Total Memory (B)"), "B")
    elif runtime == "level-zero":
        name = row["device_name"]
        gb = _gb(row.get("memory_physical_size_byte"), "B")
    else:
        if row.get("spdisplays_metal") != "spdisplays_supported":
            raise ValueError("Missing Metal support")
        name = row["sppci_model"]
        gb = None
    if (
        not isinstance(name, str)
        or name.strip().lower() in ("unknown", "n/a", "none")
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 +()._\[\]-]{0,95}", name)
    ):
        raise ValueError("Unknown model")
    return Device(name.strip(), runtime, memory_gb=gb, features=features, cuda_cc=cc)


def discover(*, runtime: str | None = None) -> dict:
    """Observe vendor-visible hardware, which may include devices outside a job allocation."""
    found = Counter()
    probes = {}
    supported = ("cuda", "rocm", "level-zero", "metal")
    for api in (runtime,) if runtime else supported:
        if api not in supported or (api == "metal" and platform.system() != "Darwin"):
            probes[api] = "unsupported"
            continue
        try:
            rows = _rows(api)
            if not isinstance(rows, list) or len(rows) > 256:
                raise ValueError("Unexpected probe response")
            probes[api] = "observed" if rows else "empty"
            for row in rows:
                try:
                    found[_device(api, row)] += 1
                except (ValueError, TypeError, KeyError, AttributeError):
                    probes[api] = "partial"
        except FileNotFoundError:
            probes[api] = "missing"
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            csv.Error,
            RecursionError,
            KeyError,
            AttributeError,
        ):
            probes[api] = "unavailable"
    return dict(
        schema_version=1,
        observed_at=time.time(),
        logical_cpus=os.cpu_count(),
        architecture=platform.machine(),
        probes=probes,
        devices=[asdict(replace(device, count=count)) for device, count in found.items()],
    )


def devices(report: dict) -> tuple[Device, ...]:
    """Read devices from a discovery snapshot, including after a JSON round trip."""
    if report.get("schema_version") != 1:
        raise ValueError("Unsupported hardware report")
    result = []
    for row in report["devices"]:
        fields = dict(row)
        if fields.get("cuda_cc") is not None:
            fields["cuda_cc"] = tuple(fields["cuda_cc"])
        result.append(Device(**fields))
    return tuple(result)
