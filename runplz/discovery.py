"""Local backend discovery and ordered selection without binding or launching an App."""

from __future__ import annotations

import configparser
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from runplz.backends import registry

__all__ = ["BackendAvailability", "detect_backends", "resolve_backend"]


@dataclass(frozen=True)
class BackendAvailability:
    """Evidence of local setup. The source names a setting or file, never its contents."""

    available: bool
    reason: str
    source: str | None = None


_DEFAULT_ORDER = ("modal", "slurm", "brev", "gcp", "aws", "local")
_CHECKS = {
    "modal": (sys.executable, "-m", "modal", "app", "list", "--json"),
    "slurm": ("squeue", "--noheader"),
    "brev": ("brev", "ls", "--json"),
    "gcp": ("gcloud", "projects", "list", "--limit=1", "--quiet"),
    "aws": ("aws", "sts", "get-caller-identity"),
    "cloudflare": ("wrangler", "containers", "list"),
    "local": ("docker", "info"),
}


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _read(path: Path) -> str:
    # A bad config path (including a FIFO) must not hang discovery.
    limit = 256 * 1024
    if not path.is_file() or path.stat().st_size > limit:
        return ""
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    return data.decode("utf-8") if len(data) <= limit else ""


def _modal() -> BackendAvailability:
    if importlib.util.find_spec("modal") is None:
        return BackendAvailability(False, "Modal Python package missing")
    if _env("MODAL_TOKEN_ID") and _env("MODAL_TOKEN_SECRET"):
        return BackendAvailability(True, "Modal token pair found", "environment")
    if "MODAL_TOKEN_ID" in os.environ or "MODAL_TOKEN_SECRET" in os.environ:
        return BackendAvailability(False, "Incomplete Modal token pair", "environment")

    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    override = _env("MODAL_CONFIG_PATH")
    source = "MODAL_CONFIG_PATH" if override else "~/.modal.toml"
    path = Path(override) if override else Path.home() / ".modal.toml"
    profiles = tomllib.loads(_read(path))
    if not all(isinstance(p, dict) for p in profiles.values()):
        return BackendAvailability(False, "Invalid Modal profiles", source)
    name = _env("MODAL_PROFILE") or next(
        (key for key, p in profiles.items() if p.get("active") is True), "default"
    )
    profile = profiles.get(name, {})
    if all(
        isinstance(v, str) and v.strip()
        for v in (profile.get("token_id"), profile.get("token_secret"))
    ):
        return BackendAvailability(True, "Modal token pair found", source)
    return BackendAvailability(False, "No token pair for selected Modal profile", source)


def _ini(path: Path, section: str) -> dict[str, str]:
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(_read(path))
    return dict(config[section]) if config.has_section(section) else {}


def _cloud_source(name: str) -> str | None:
    if name == "brev":
        if _env("BREV_API_KEY"):
            return "BREV_API_KEY"
        credentials = json.loads(_read(Path.home() / ".brev/credentials.json") or "{}")
        if isinstance(credentials, dict) and any(
            isinstance(value, str) and value.strip()
            for value in (credentials.get("access_token"), credentials.get("api_key"))
        ):
            return "~/.brev/credentials.json"
    elif name == "aws":
        if _env("AWS_ACCESS_KEY_ID"):
            return "environment" if _env("AWS_SECRET_ACCESS_KEY") else None
        profile = _env("AWS_DEFAULT_PROFILE") or _env("AWS_PROFILE") or "default"
        for variable, filename, section in (
            ("AWS_SHARED_CREDENTIALS_FILE", "credentials", profile),
            (
                "AWS_CONFIG_FILE",
                "config",
                "default" if profile == "default" else f"profile {profile}",
            ),
        ):
            path = Path(_env(variable)) if _env(variable) else Path.home() / ".aws" / filename
            cfg = _ini(path, section)
            if (
                (cfg.get("aws_access_key_id") and cfg.get("aws_secret_access_key"))
                or cfg.get("sso_session")
                or cfg.get("sso_start_url")
                or cfg.get("credential_process")
                or (cfg.get("role_arn") and cfg.get("source_profile"))
            ):
                return variable if _env(variable) else f"~/.aws/{filename}"
    elif name == "gcp":
        override = _env("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE")
        if override:
            return "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE" if Path(override).is_file() else None
        if _env("CLOUDSDK_AUTH_ACCESS_TOKEN"):
            return "CLOUDSDK_AUTH_ACCESS_TOKEN"
        root = Path(_env("CLOUDSDK_CONFIG") or Path.home() / ".config/gcloud")
        active = (
            _env("CLOUDSDK_ACTIVE_CONFIG_NAME")
            or _read(root / "active_config").strip()
            or "default"
        )
        account = _env("CLOUDSDK_CORE_ACCOUNT") or _ini(
            root / "configurations" / f"config_{active}", "core"
        ).get("account")
        if account and (root / "credentials.db").is_file():
            return "gcloud active configuration"
    elif name == "cloudflare":
        if _env("CLOUDFLARE_API_TOKEN") and _env("CLOUDFLARE_ACCOUNT_ID"):
            return "environment"
    return None


def _local(name: str) -> BackendAvailability:
    spec = registry.get(name)
    if name == "modal":
        return _modal()
    if spec.requires_host:
        return BackendAvailability(False, "Supply an explicit host when binding")
    if name == "colab":
        return BackendAvailability(False, "Select Colab explicitly with OAuth keyring or ADC")
    tool = {"local": "docker", "slurm": "sbatch", "gcp": "gcloud", "cloudflare": "wrangler"}.get(
        name, name
    )
    tools = [tool]
    if spec.stages_with_rsync:
        tools.extend(["ssh", "rsync"])
    if name == "cloudflare":
        tools.append("docker")
    for binary in tools:
        if not shutil.which(binary):
            return BackendAvailability(False, f"{binary} missing from PATH")
    if name in ("local", "slurm"):
        return BackendAvailability(True, f"{tool} found", "PATH")
    source = _cloud_source(name)
    if not source:
        return BackendAvailability(False, f"No local {tool} credentials detected")
    return BackendAvailability(True, f"{tool} configuration found", source)


def _detect(name: str, verify_network: bool) -> BackendAvailability:
    try:
        result = _local(name)
    except (OSError, ValueError, RuntimeError, configparser.Error):
        return BackendAvailability(False, "Cannot read local configuration")
    if not verify_network or not result.available:
        return result
    try:
        check = subprocess.run(
            _CHECKS[name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            env={**os.environ, "AWS_PAGER": "", "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"},
        )
    except subprocess.TimeoutExpired:
        return BackendAvailability(False, "Verification timed out", result.source)
    except OSError:
        return BackendAvailability(False, "Verification command unavailable", result.source)
    if check.returncode:
        return BackendAvailability(False, "Verification failed", result.source)
    return BackendAvailability(True, "Verification passed", result.source)


def detect_backends(*, verify_network: bool = False) -> dict[str, BackendAvailability]:
    """Report current setup for every registered backend, without starting jobs.

    By default only check local files, environment and tool presence. With
    verify_network=True also run a bounded provider or daemon query for each
    plausible candidate. Neither mode guarantees permissions, quota or capacity.
    """
    return {name: _detect(name, verify_network) for name in registry.names()}


def resolve_backend(
    backend: str = "auto",
    *,
    prefer: Sequence[str] = _DEFAULT_ORDER,
    verify_network: bool = False,
) -> str:
    """Choose an explicit name, RUNPLZ_BACKEND override, or first available preference.

    Explicit selections are validated without probing. For auto selection, prefer
    is the complete ordered list of candidates. Raise ValueError for invalid input
    and RuntimeError if none of the candidates appear ready.
    """
    if backend == "auto":
        backend = _env("RUNPLZ_BACKEND") or "auto"
    if backend != "auto":
        return registry.get(backend).name
    if not isinstance(prefer, Sequence) or isinstance(prefer, str) or not prefer:
        raise ValueError("prefer must be a non-empty sequence of backend names")
    candidates = [registry.get(name).name for name in prefer]
    failures = []
    for name in dict.fromkeys(candidates):
        result = _detect(name, verify_network)
        if result.available:
            return name
        failures.append(f"{name} ({result.reason})")
    raise RuntimeError("No available backend among " + ", ".join(failures))
