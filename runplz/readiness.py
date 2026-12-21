"""Opt-in execution-site checks and offline evaluation of readiness receipts."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import shlex
import socket
import ssl
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

__all__ = ["Endpoint", "Profile", "Receipt", "NativeEnvironment", "probe", "assess", "scope_key"]


@dataclass(frozen=True)
class Endpoint:
    """A required HTTPS resource. Accept only the declared unauthenticated status codes."""

    url: str
    expected: tuple[int, ...] = (200,)

    def __post_init__(self):
        parts = urlsplit(self.url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.port not in (None, 443)
            or parts.query
            or parts.fragment
            or not self.expected
            or any(type(x) is not int or not 100 <= x <= 599 for x in self.expected)
        ):
            raise ValueError("Use an HTTPS endpoint without credentials, query or fragment")
        object.__setattr__(self, "expected", tuple(self.expected))


@dataclass(frozen=True)
class Profile:
    """Name a versioned software stack and the requirements for this kind of work."""

    software: str
    endpoints: tuple[Endpoint, ...] = ()
    metadata: bool = False
    return_path: bool = True
    ttl_seconds: int = 600

    def __post_init__(self):
        if (
            not self.software
            or type(self.ttl_seconds) is not int
            or self.ttl_seconds <= 0
            or not all(isinstance(e, Endpoint) for e in self.endpoints)
            or not (self.endpoints or self.metadata or self.return_path)
        ):
            raise ValueError("Specify a software version, requirements and positive TTL")
        object.__setattr__(self, "endpoints", tuple(self.endpoints))


@dataclass(frozen=True)
class NativeEnvironment:
    """An existing GCE image and its immutable numeric ID, with a preinstalled interpreter."""

    image: str
    image_id: str
    python: str
    imports: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not re.fullmatch("[a-z][a-z0-9-]*", self.image)
            or not re.fullmatch("[0-9]+", self.image_id)
            or not re.fullmatch(r"/[a-zA-Z0-9._/-]+", self.python)
            or ".." in self.python.split("/")
            or not all(re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", m) for m in self.imports)
        ):
            raise ValueError("Expected an image name, numeric ID, absolute Python path and modules")
        object.__setattr__(self, "imports", tuple(self.imports))

    def check_command(self):
        """Verify imports in the same isolated interpreter used at dispatch."""
        imports = "import " + ", ".join(("runplz", *self.imports))
        return f"{self.python} -I -c {shlex.quote(imports)}"


@dataclass(frozen=True)
class Receipt:
    scope: str
    observed_at: float
    checks: tuple[tuple[str, bool], ...]

    def __post_init__(self):
        object.__setattr__(self, "checks", tuple((k, v) for k, v in self.checks))
        if (
            type(self.observed_at) not in (float, int)
            or not math.isfinite(self.observed_at)
            or len(dict(self.checks)) != len(self.checks)
            or any(type(v) is not bool for k, v in self.checks)
        ):
            raise ValueError("Invalid readiness receipt")


def scope_key(cfg, *, image_family=None):
    """Bind checks to placement and software without revealing private endpoint names."""
    native = cfg.native_environment
    data = [
        cfg.project,
        cfg.zone.rsplit("-", 1)[0],
        cfg.network,
        cfg.subnet,
        cfg.no_address,
        cfg.service_account,
        cfg.scopes,
        cfg.image_project,
        cfg.use_docker,
        asdict(native) if native else image_family or cfg.image_family,
        asdict(cfg.readiness),
    ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _endpoint(endpoint, timeout):
    parts = urlsplit(endpoint.url)
    stage = "dns"
    result = {}
    try:
        socket.getaddrinfo(parts.hostname, 443, type=socket.SOCK_STREAM)
        result[stage] = True
        stage = "route"
        with socket.create_connection((parts.hostname, 443), timeout=timeout) as raw:
            result[stage] = True
            stage = "tls"
            with ssl.create_default_context().wrap_socket(
                raw, server_hostname=parts.hostname
            ) as tls:
                result[stage] = True
                stage = "http"
                conn = http.client.HTTPSConnection(parts.hostname, timeout=timeout)
                conn.sock = tls
                conn.request("HEAD", parts.path or "/")
                with conn.getresponse() as response:
                    result[stage] = response.status in endpoint.expected
    except (OSError, ValueError, http.client.HTTPException):
        result[stage] = False
    return result


def probe(cfg, *, image_family=None, metadata=None, return_path=None, timeout=5):
    """Run explicitly on a representative worker. Optional callbacks return booleans."""
    if not cfg.readiness or not 0 < timeout <= 60:
        raise ValueError("Configure readiness and a bounded timeout")
    stamp = time.time()
    results = {}
    for index, endpoint in enumerate(cfg.readiness.endpoints):
        results.update({f"{index}.{k}": v for k, v in _endpoint(endpoint, timeout).items()})
    for key, check in (("metadata", metadata), ("return_path", return_path)):
        if getattr(cfg.readiness, key) and check:
            try:
                results[key] = check() is True
            except Exception:
                results[key] = False
    return Receipt(scope_key(cfg, image_family=image_family), stamp, tuple(results.items()))


def assess(cfg, *, image_family=None, now=None):
    """Evaluate only the required checks. Unknowns and stale observations never pass."""
    spec = cfg.readiness
    if spec is None:
        return {"status": "not_required"}
    receipt = cfg.readiness_receipt
    expected = [
        f"{i}.{stage}"
        for i in range(len(spec.endpoints))
        for stage in ("dns", "route", "tls", "http")
    ]
    expected.extend(k for k in ("metadata", "return_path") if getattr(spec, k))
    checks = dict(receipt.checks) if receipt else {}
    failed = [k for k in expected if checks.get(k) is False]
    missing = [k for k in expected if k not in checks]
    scope = scope_key(cfg, image_family=image_family)
    if receipt is None:
        status = "missing"
    elif receipt.scope != scope:
        status = "mismatch"
    elif not 0 <= (time.time() if now is None else now) - receipt.observed_at < spec.ttl_seconds:
        status = "stale"
    else:
        status = "failed" if failed else "missing" if missing else "ready"
    return dict(
        status=status,
        scope=scope,
        observed_at=receipt.observed_at if receipt else None,
        ttl_seconds=spec.ttl_seconds,
        missing=missing,
        failed=failed,
    )
