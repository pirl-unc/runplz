"""Shared runtime wire contract connecting every compute backend to ``runplz.bootstrap`` (#230).

Replaces duplicated per-backend env assembly with one canonical path for:
- Normalizing and validating declarative ``@app.function(outputs=...)`` destinations.
- Collecting and rehydrating non-secret named :class:`StorageProfile` definitions
  via ``RUNPLZ_STORAGE_PROFILES`` so remote workers resolve named profiles identically
  across all 8 compute backends.
- Serializing ``RUNPLZ_VOLUMES``, ``RUNPLZ_OUTPUTS``, and ``RUNPLZ_RUN_ID`` uniformly.
"""

from __future__ import annotations

__all__ = [
    "ENV_STORAGE_PROFILES",
    "ENV_VOLUMES",
    "ENV_OUTPUTS",
    "ENV_RUN_ID",
    "ENV_CHECKPOINT_REF",
    "ENV_SYNC_OUTPUTS_REF",
    "RPC_TYPE_KEY",
    "RPC_RESULT_RELPATH",
    "encode_rpc_value",
    "decode_rpc_value",
    "write_rpc_result",
    "read_rpc_result",
    "clear_rpc_result",
    "archive_attempt_output",
    "normalize_outputs",
    "validate_outputs",
    "function_outputs",
    "function_volumes",
    "function_local_nvme_gb",
    "normalize_secrets",
    "function_secrets",
    "resolve_runtime_secrets",
    "resolve_dispatch_secrets",
    "resolve_object_store_endpoint",
    "required_secret_env_vars",
    "collect_runtime_profiles",
    "rehydrate_runtime_profiles",
    "build_bootstrap_env",
    "resolve_host_bind_mount",
    "coerce_sync_ref",
    "sync_dir_from_uri",
    "sync_dir_to_uri",
    "PeriodicDirSyncer",
]

import fnmatch
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from runplz.storage.collection import validate_local_files
from runplz.storage.errors import StorageConfigError, StorageConflictError, StorageNotFoundError
from runplz.storage.publication import OutputDestination, PublicationReceipt
from runplz.storage.registry import (
    get_profile,
    list_profiles,
    parse_ref,
    register_profile,
    resolve_provider,
)
from runplz.storage.types import ObjectInfo, StorageProfile, StorageRef, VolumeSpec
from runplz.storage.volumes import ResolvedVolume

ENV_STORAGE_PROFILES = "RUNPLZ_STORAGE_PROFILES"
ENV_VOLUMES = "RUNPLZ_VOLUMES"
ENV_OUTPUTS = "RUNPLZ_OUTPUTS"
ENV_RUN_ID = "RUNPLZ_RUN_ID"
ENV_CHECKPOINT_REF = "RUNPLZ_CHECKPOINT_REF"
ENV_SYNC_OUTPUTS_REF = "RUNPLZ_SYNC_OUTPUTS_REF"
RPC_TYPE_KEY = "__runplz_type__"
RPC_RESULT_RELPATH = ".runplz/result.json"

_RPC_DECODERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "StorageRef": StorageRef.from_dict,
    "VolumeSpec": VolumeSpec.from_dict,
    "OutputDestination": OutputDestination.from_dict,
    "PublicationReceipt": PublicationReceipt.from_dict,
}


class _InvalidRPCKey(ValueError):
    """A mapping would lose key identity at the JSON boundary."""


def encode_rpc_value(value: Any) -> Any:
    """Recursively convert supported ``runplz.storage`` descriptors into tagged JSON dicts.

    Plain JSON primitives, lists, and dicts pass through untouched so existing
    ``RUNPLZ_ARGS`` / ``RUNPLZ_KWARGS`` payloads stay byte-for-byte identical.
    """
    if isinstance(value, (StorageRef, VolumeSpec, OutputDestination, PublicationReceipt)):
        return {RPC_TYPE_KEY: type(value).__name__, "data": value.to_dict()}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise _InvalidRPCKey("RPC dictionary keys must be strings at every level.")
        if RPC_TYPE_KEY in value:
            raise ValueError(f"Reserved key {RPC_TYPE_KEY!r} cannot appear in user dict arguments.")
        return {k: encode_rpc_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_rpc_value(v) for v in value]
    return value


def decode_rpc_value(value: Any) -> Any:
    """Recursively restore tagged ``runplz.storage`` descriptors decoded from JSON."""
    if isinstance(value, dict):
        if RPC_TYPE_KEY in value and set(value.keys()) == {RPC_TYPE_KEY, "data"}:
            tag = value[RPC_TYPE_KEY]
            decoder = _RPC_DECODERS.get(tag)
            if decoder is None:
                raise StorageConfigError(f"Unknown tagged RPC type {tag!r}.")
            return decoder(value["data"])
        return {k: decode_rpc_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_rpc_value(v) for v in value]
    return value


def write_rpc_result(out_dir: Union[str, Path], value: Any) -> Path:
    """Persist a function return value atomically to ``<out_dir>/.runplz/result.json``.

    JSON-serializable values and ``runplz.storage`` descriptors (``StorageRef``,
    ``VolumeSpec``, ``OutputDestination``, ``PublicationReceipt``) are encoded
    via :func:`encode_rpc_value` so attached ``Function.remote()`` / ``.map()``
    calls return the typed object directly. Non-serializable objects are recorded
    with ``serializable=False`` so existing jobs returning arbitrary Python
    objects never fail.
    """
    dest = Path(out_dir) / RPC_RESULT_RELPATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        encoded = encode_rpc_value(value)
        payload = json.dumps({"version": 1, "serializable": True, "value": encoded})
    except _InvalidRPCKey:
        raise
    except (TypeError, ValueError, RecursionError):
        payload = json.dumps(
            {
                "version": 1,
                "serializable": False,
                "type": type(value).__name__,
                "repr": repr(value)[:512],
            }
        )
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(dest.parent),
            prefix=".runplz-result-",
            delete=False,
            encoding="utf-8",
        ) as tf:
            tmp_path = tf.name
            tf.write(payload + "\n")
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return dest


def read_rpc_result(outputs_dir: Union[str, Path]) -> tuple[bool, Any]:
    """Read and decode ``<outputs_dir>/.runplz/result.json`` if present and serializable.

    Returns ``(True, decoded_value)`` when a serializable result envelope was
    found, or ``(False, None)`` when absent, corrupt, or non-serializable.
    """
    path = Path(outputs_dir) / RPC_RESULT_RELPATH
    if not path.is_file():
        return False, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, None
    if not isinstance(raw, dict) or raw.get("serializable") is not True or "value" not in raw:
        return False, None
    return True, decode_rpc_value(raw["value"])


def archive_attempt_output(path: Path, attempt: int) -> Path:
    """Move failed output aside without deleting its contents."""
    return path.rename(path.with_name(f"{path.name}.attempt-{attempt}-{uuid.uuid4().hex}"))


def clear_rpc_result(outputs_dir: Union[str, Path]) -> None:
    """Remove any stale ``<outputs_dir>/.runplz/result.json`` before a new run."""
    path = Path(outputs_dir) / RPC_RESULT_RELPATH
    try:
        path.unlink()
    except OSError:
        pass


def _collect_rpc_profile_names(value: Any, out: set[str]) -> None:
    if isinstance(value, StorageRef):
        if value.profile:
            out.add(value.profile)
    elif isinstance(value, VolumeSpec):
        if value.source.profile:
            out.add(value.source.profile)
    elif isinstance(value, OutputDestination):
        if value.target.profile:
            out.add(value.target.profile)
    elif isinstance(value, PublicationReceipt):
        for d in value.destinations:
            if d.target_profile:
                out.add(d.target_profile)
            for pf in d.files:
                if pf.profile:
                    out.add(pf.profile)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_rpc_profile_names(v, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_rpc_profile_names(item, out)


def _coerce_destination(
    fn_name: str,
    item: Any,
    *,
    default_name: str,
    forced_name: Optional[str] = None,
) -> OutputDestination:
    if isinstance(item, OutputDestination):
        if forced_name is not None and item.name != forced_name:
            if item.name == "default":
                return replace(item, name=forced_name)
            raise ValueError(
                f"{fn_name}: OutputDestination.name ({item.name!r}) conflicts with "
                f"outputs key ({forced_name!r})."
            )
        return item
    if isinstance(item, (str, Path, StorageRef)):
        target_ref = parse_ref(item, kind="prefix")
        return OutputDestination(name=forced_name or default_name, target=target_ref)
    raise ValueError(
        f"{fn_name}: outputs entry must be a URI/Path/StorageRef or OutputDestination; "
        f"got {type(item).__name__}."
    )


def normalize_outputs(fn_name: str, outputs: Any) -> tuple[OutputDestination, ...]:
    """Validate and normalize ``@app.function(outputs=...)`` into :class:`OutputDestination`s.

    Accepted ergonomic shapes:
    - ``None`` -> ``()``
    - ``"s3://bucket/prefix"`` / ``Path`` / ``StorageRef`` -> single ``"default"`` destination
    - ``OutputDestination`` -> single destination
    - ``{"name": "s3://..." | OutputDestination, ...}`` -> named destinations
    - ``[OutputDestination | "s3://...", ...]`` -> ordered destinations
    """
    if outputs is None:
        return ()

    dests: list[OutputDestination] = []
    if isinstance(outputs, (str, Path, StorageRef, OutputDestination)):
        dests.append(_coerce_destination(fn_name, outputs, default_name="default"))
    elif isinstance(outputs, dict):
        for raw_key, raw_val in outputs.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(
                    f"{fn_name}: outputs dict keys must be non-empty strings; got {raw_key!r}."
                )
            dests.append(
                _coerce_destination(
                    fn_name,
                    raw_val,
                    default_name=raw_key.strip(),
                    forced_name=raw_key.strip(),
                )
            )
    elif isinstance(outputs, (list, tuple)):
        for idx, item in enumerate(outputs):
            dests.append(_coerce_destination(fn_name, item, default_name=f"output-{idx}"))
    else:
        raise ValueError(
            f"{fn_name}: outputs must be a URI/StorageRef, OutputDestination, dict, or sequence; "
            f"got {type(outputs).__name__}."
        )

    seen: set[str] = set()
    for dest in dests:
        if dest.name in seen:
            raise ValueError(f"{fn_name}: duplicate output destination name {dest.name!r}.")
        seen.add(dest.name)
    return tuple(dests)


def function_outputs(function: Any) -> tuple[OutputDestination, ...]:
    """Safely extract declared :class:`OutputDestination`s from a Function or test double."""
    raw = getattr(function, "outputs", None)
    if isinstance(raw, (list, tuple)):
        return tuple(d for d in raw if isinstance(d, OutputDestination))
    return ()


def function_volumes(function: Any) -> dict[str, Any]:
    """Safely extract declared ``volumes`` mapping from a Function or test double."""
    raw = getattr(function, "volumes", None)
    return dict(raw) if isinstance(raw, dict) else {}


def function_local_nvme_gb(function: Any) -> Optional[float]:
    """Safely extract declared ``local_nvme_gb`` from a Function or test double (#266).

    Guards against ``bool`` and truthy ``unittest.mock.Mock`` attributes.
    """
    raw = getattr(function, "local_nvme_gb", None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return None


_SECRET_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# These are the worker's call envelope. Other RUNPLZ_* settings (for
# example telemetry and checkpoint options) remain configurable.
_DISPATCH_FIELDS = frozenset(
    {
        "RUNPLZ_SCRIPT",
        "RUNPLZ_FUNCTION",
        "RUNPLZ_ARGS",
        "RUNPLZ_KWARGS",
        "RUNPLZ_OUT",
        "RUNPLZ_SCRATCH",
        ENV_RUN_ID,
        ENV_STORAGE_PROFILES,
        ENV_VOLUMES,
        ENV_OUTPUTS,
    }
)


def _check_dispatch_fields(fn_name: str, names: Iterable[str]) -> None:
    for key in names:
        if str(key) in _DISPATCH_FIELDS:
            raise ValueError(
                f"{fn_name}: {key} is reserved for dispatch. Remove it from env or secrets."
            )


def normalize_secrets(
    fn_name: str,
    secrets: Any,
    *,
    env_keys: Iterable[str] = (),
) -> tuple[str, ...]:
    """Validate ``@app.function(secrets=...)`` key names (never secret values)."""
    env_set = set(env_keys)
    _check_dispatch_fields(fn_name, env_set)
    if secrets is None:
        return ()
    if isinstance(secrets, (str, bytes)) or not isinstance(secrets, (list, tuple, set, frozenset)):
        raise ValueError(
            f"@app.function({fn_name}): secrets must be a sequence/set of env var names "
            f"(e.g. ('R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY')); got {type(secrets).__name__}."
        )
    _check_dispatch_fields(fn_name, secrets)
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in secrets:
        if not isinstance(raw, str) or "=" in raw or not _SECRET_KEY_RE.fullmatch(raw):
            raise ValueError(
                f"@app.function({fn_name}): secrets entries must be env var names (not "
                f"'KEY=VALUE' pairs or invalid identifiers); got {raw!r}."
            )
        if raw in env_set:
            raise ValueError(
                f"@app.function({fn_name}): key {raw!r} cannot appear in both env= and secrets=. "
                "Keep secret values out of env= (which is logged and persisted in run.json)."
            )
        if raw not in seen_set:
            seen.append(raw)
            seen_set.add(raw)
    return tuple(seen)


def function_secrets(function: Any) -> tuple[str, ...]:
    """Safely extract declared secret env var names from a Function or test double."""
    raw = getattr(function, "secrets", None)
    if isinstance(raw, (list, tuple)):
        return tuple(k for k in raw if isinstance(k, str))
    return ()


def resolve_runtime_secrets(
    secret_names: Sequence[str],
    *,
    fn_name: str = "function",
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Resolve declared secret env vars from the submitter environment before provisioning."""
    if not secret_names:
        return {}
    source = os.environ if environ is None else environ
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for name in secret_names:
        val = source.get(name, "")
        if not val:
            missing.append(name)
        else:
            resolved[name] = val
    if missing:
        raise ValueError(
            f"{fn_name}: missing required secret environment variable(s): "
            f"{', '.join(missing)}. Set them in the submitter environment before dispatching."
        )
    return resolved


def required_secret_env_vars(profiles: Sequence[StorageProfile]) -> tuple[str, ...]:
    """Derive the runtime secret env var names needed by non-anonymous :class:`StorageProfile`s."""
    keys: list[str] = []
    seen: set[str] = set()

    def _add(var: str) -> None:
        if var and var not in seen:
            keys.append(var)
            seen.add(var)

    for prof in profiles:
        if prof.anonymous:
            continue
        if prof.scheme in ("s3", "r2", "b2"):
            prefix = prof.credentials_env_prefix or (
                "R2_" if prof.scheme == "r2" else "B2_" if prof.scheme == "b2" else "AWS_"
            )
            _add(f"{prefix}ACCESS_KEY_ID")
            _add(f"{prefix}SECRET_ACCESS_KEY")
        elif prof.scheme == "gs":
            prefix = prof.credentials_env_prefix or "GCS_"
            _add(f"{prefix}ACCESS_TOKEN")
        elif prof.scheme in ("https", "http"):
            opts = dict(prof.options)
            auth_var = opts.get("auth_header_env")
            if auth_var:
                _add(auth_var)
    return tuple(keys)


def validate_outputs(
    outputs: Sequence[OutputDestination],
    *,
    fn_name: str = "function",
) -> None:
    """Verify every declared output destination resolves to a writable provider at bind time."""
    for dest in outputs:
        provider, profile = resolve_provider(dest.target)
        caps = provider.capabilities(profile)
        if not caps.write:
            raise ValueError(
                f"{fn_name}: output destination {dest.name!r} ({dest.target.uri}) uses provider "
                f"{provider.name!r}, which does not support writes."
            )


def collect_runtime_profiles(
    resolved_volumes: Sequence[ResolvedVolume] = (),
    outputs: Sequence[OutputDestination] = (),
    rpc_values: Sequence[Any] = (),
) -> list[StorageProfile]:
    """Collect all registered non-secret :class:`StorageProfile`s for worker rehydration.

    Every registered profile is pure JSON metadata (credentials are never stored on
    :class:`StorageProfile`), so forwarding all registered profiles ensures both
    declarative ``volumes=``/``outputs=`` and imperative ``storage.ref(..., profile=...)``
    calls inside remote worker code work uniformly across all backends.
    """
    names: set[str] = set(list_profiles())
    for rv in resolved_volumes:
        if rv.source.profile:
            names.add(rv.source.profile)
    for dest in outputs:
        if dest.target.profile:
            names.add(dest.target.profile)
    for val in rpc_values:
        _collect_rpc_profile_names(val, names)
    profiles: list[StorageProfile] = []
    for name in sorted(names):
        profiles.append(get_profile(name))
    return profiles


def rehydrate_runtime_profiles(raw_json: str) -> list[StorageProfile]:
    """Deserialize ``RUNPLZ_STORAGE_PROFILES`` inside ``runplz.bootstrap``."""
    try:
        items = json.loads(raw_json)
    except ValueError as exc:
        raise StorageConfigError(f"Invalid {ENV_STORAGE_PROFILES} JSON payload: {exc}") from exc
    if not isinstance(items, list):
        raise StorageConfigError(f"{ENV_STORAGE_PROFILES} must decode to a JSON list.")
    rehydrated: list[StorageProfile] = []
    for item in items:
        prof = StorageProfile.from_dict(item)
        register_profile(prof, replace=True)
        rehydrated.append(prof)
    return rehydrated


_NON_SECRET_STORAGE_ENV_BY_SCHEME: dict[str, tuple[str, ...]] = {
    "r2": ("R2_ENDPOINT_URL", "CLOUDFLARE_ACCOUNT_ID", "R2_ACCOUNT_ID"),
    "s3": ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL", "AWS_REGION", "AWS_DEFAULT_REGION"),
    "b2": ("B2_REGION",),
}


def resolve_object_store_endpoint(
    scheme: str,
    profile: Optional[StorageProfile] = None,
    *,
    account_id: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve custom object-store endpoint URL from profile or standard env vars (#266).

    Shared across Modal ``CloudBucketMount``, Colab FUSE mounts, and Cloudflare
    R2/S3 mounts so ``R2_ENDPOINT_URL``, ``R2_ACCOUNT_ID``, ``CLOUDFLARE_ACCOUNT_ID``,
    ``AWS_ENDPOINT_URL_S3``, ``AWS_ENDPOINT_URL``, and inline ``endpoint_url=...``
    behave identically across every backend.
    """
    if profile is not None and profile.endpoint:
        return profile.endpoint.rstrip("/")
    source = os.environ if environ is None else environ
    norm = (scheme or "").strip().lower()
    if norm == "r2":
        r2_ep = source.get("R2_ENDPOINT_URL", "").strip().rstrip("/")
        if r2_ep:
            return r2_ep
        acct = (
            (account_id or "").strip()
            or source.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            or source.get("R2_ACCOUNT_ID", "").strip()
        )
        if acct:
            return f"https://{acct}.r2.cloudflarestorage.com"
        return None
    if norm == "s3":
        s3_ep = (
            (source.get("AWS_ENDPOINT_URL_S3") or source.get("AWS_ENDPOINT_URL") or "")
            .strip()
            .rstrip("/")
        )
        return s3_ep or None
    if norm == "b2":
        reg = source.get("B2_REGION", "").strip()
        if reg:
            return f"https://s3.{reg}.backblazeb2.com"
        return None
    return None


def _collect_storage_refs_from_value(val: Any, out: list[StorageRef]) -> None:
    if isinstance(val, StorageRef):
        out.append(val)
    elif isinstance(val, VolumeSpec):
        out.append(val.source)
    elif isinstance(val, OutputDestination):
        out.append(val.target)
    elif isinstance(val, dict):
        for v in val.values():
            _collect_storage_refs_from_value(v, out)
    elif isinstance(val, (list, tuple)):
        for item in val:
            _collect_storage_refs_from_value(item, out)


def _collect_function_storage_refs(
    function: Any,
    *,
    args: Sequence[Any] = (),
    kwargs: Optional[Mapping[str, Any]] = None,
) -> list[StorageRef]:
    refs: list[StorageRef] = []
    for raw_vol in function_volumes(function).values():
        if isinstance(raw_vol, VolumeSpec):
            refs.append(raw_vol.source)
        elif isinstance(raw_vol, StorageRef):
            refs.append(raw_vol)
        elif isinstance(raw_vol, str) and "://" in raw_vol:
            try:
                refs.append(parse_ref(raw_vol))
            except Exception:
                pass
    for dest in function_outputs(function):
        refs.append(dest.target)
    retries_obj = getattr(function, "retries", None)
    ckpt_uri = getattr(retries_obj, "checkpoint_uri", None) if retries_obj is not None else None
    if ckpt_uri is not None:
        try:
            refs.append(coerce_sync_ref(ckpt_uri))
        except Exception:
            pass
    raw_env = getattr(function, "env", None)
    if isinstance(raw_env, Mapping):
        for env_key in (ENV_CHECKPOINT_REF, ENV_SYNC_OUTPUTS_REF):
            raw_ref = raw_env.get(env_key)
            if isinstance(raw_ref, str) and raw_ref.strip():
                try:
                    refs.append(StorageRef.from_dict(json.loads(raw_ref)))
                except Exception:
                    pass
    if args:
        _collect_storage_refs_from_value(args, refs)
    if kwargs:
        _collect_storage_refs_from_value(dict(kwargs), refs)
    return refs


def _read_compact_authorized_user_adc(path_str: str) -> Optional[str]:
    """Read an ``authorized_user`` Google ADC JSON file as a compact single-line string."""
    try:
        data = json.loads(Path(path_str).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("type") != "authorized_user":
        return None
    if not (data.get("client_id") and data.get("client_secret") and data.get("refresh_token")):
        return None
    return json.dumps(data, separators=(",", ":"))


def resolve_dispatch_secrets(
    function: Any,
    *,
    args: Sequence[Any] = (),
    kwargs: Optional[Mapping[str, Any]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Resolve required explicit ``secrets=`` plus best-effort storage credentials (#266).

    Explicitly declared ``@app.function(secrets=...)`` keys are required and fail
    fast if unset. For non-anonymous object-store references (``r2://``, ``s3://``,
    ``b2://``, ``gs://``, or ``https://`` with ``auth_header_env``) declared via
    ``volumes=``, ``outputs=``, or RPC args, matching credentials present in the
    submitter environment are automatically forwarded through the backend's
    redacted secret channel (never baked into images, ``run.json``, or argv).
    Missing ambient storage credentials are NOT an error so cloud workers can
    continue using EC2/GCE IAM metadata servers.
    """
    fn_name = str(getattr(function, "name", "function"))
    source = os.environ if environ is None else environ
    explicit_names = function_secrets(function)
    _check_dispatch_fields(fn_name, explicit_names)
    resolved = resolve_runtime_secrets(explicit_names, fn_name=fn_name, environ=source)

    raw_env = getattr(function, "env", None)
    user_env_keys = set(raw_env.keys()) if isinstance(raw_env, Mapping) else set()
    refs = _collect_function_storage_refs(function, args=args, kwargs=kwargs)

    def _forward_if_present(var: str) -> bool:
        if not var or var in resolved or var in user_env_keys:
            return var in resolved
        _check_dispatch_fields(fn_name, (var,))
        val = source.get(var, "")
        if val:
            resolved[var] = val
            return True
        return False

    for ref in refs:
        prof: Optional[StorageProfile] = None
        if ref.profile:
            try:
                prof = get_profile(ref.profile)
            except Exception:
                prof = None
        if prof is not None and prof.anonymous:
            continue

        scheme = prof.scheme if prof is not None else ref.scheme
        if scheme in ("r2", "s3", "b2"):
            prefixes: list[str] = []
            if prof is not None and prof.credentials_env_prefix:
                prefixes.append(prof.credentials_env_prefix)
            elif scheme == "r2":
                prefixes.extend(["R2_", "AWS_"])
            elif scheme == "b2":
                prefixes.extend(["B2_", "AWS_"])
            else:
                prefixes.append("AWS_")
            for prefix in prefixes:
                ak_k = f"{prefix}ACCESS_KEY_ID"
                sk_k = f"{prefix}SECRET_ACCESS_KEY"
                tok_k = f"{prefix}SESSION_TOKEN"
                if source.get(ak_k) and source.get(sk_k):
                    _forward_if_present(ak_k)
                    _forward_if_present(sk_k)
                    _forward_if_present(tok_k)
                    break
        elif scheme == "gs":
            forwarded_gcs = False
            if prof is not None and prof.credentials_env_prefix:
                forwarded_gcs = _forward_if_present(f"{prof.credentials_env_prefix}ACCESS_TOKEN")
            for var in (
                "GCS_ACCESS_TOKEN",
                "GOOGLE_OAUTH_ACCESS_TOKEN",
                "GOOGLE_APPLICATION_CREDENTIALS_JSON",
            ):
                if _forward_if_present(var):
                    forwarded_gcs = True
            if (
                not forwarded_gcs
                and "GOOGLE_APPLICATION_CREDENTIALS_JSON" not in user_env_keys
                and source.get("GOOGLE_APPLICATION_CREDENTIALS")
            ):
                compact = _read_compact_authorized_user_adc(
                    source["GOOGLE_APPLICATION_CREDENTIALS"]
                )
                if compact:
                    resolved["GOOGLE_APPLICATION_CREDENTIALS_JSON"] = compact
        elif scheme in ("https", "http") and prof is not None:
            auth_var = dict(prof.options).get("auth_header_env")
            if auth_var:
                _forward_if_present(auth_var)

    return tuple(resolved.keys()), resolved


def build_bootstrap_env(
    *,
    script_path: str,
    function_name: str,
    args: Sequence[Any],
    kwargs: dict[str, Any],
    out_path: str,
    user_env: Optional[dict[str, Any]] = None,
    run_id: Optional[str] = None,
    staged_volumes: Sequence[ResolvedVolume] = (),
    outputs: Sequence[OutputDestination] = (),
    scratch_path: Optional[str] = None,
    storage_schemes: Iterable[str] = (),
) -> dict[str, str]:
    """Assemble the canonical ``runplz._bootstrap`` environment dict for any backend."""
    _check_dispatch_fields(function_name, user_env or {})
    env: dict[str, str] = {
        "RUNPLZ_OUT": out_path,
        "RUNPLZ_SCRIPT": script_path,
        "RUNPLZ_FUNCTION": function_name,
        "RUNPLZ_ARGS": json.dumps(encode_rpc_value(list(args))),
        "RUNPLZ_KWARGS": json.dumps(encode_rpc_value(dict(kwargs))),
    }
    if scratch_path:
        env["RUNPLZ_SCRATCH"] = scratch_path

    # Forward non-secret storage endpoint/region configuration for referenced
    # object-store schemes when present in submitter env (user_env overrides below).
    active_schemes: set[str] = {str(s).lower() for s in storage_schemes if s}
    for rv in staged_volumes:
        active_schemes.add(rv.source.scheme)
    for dest in outputs:
        active_schemes.add(dest.target.scheme)
    rpc_refs: list[StorageRef] = []
    _collect_storage_refs_from_value((args, kwargs), rpc_refs)
    if user_env:
        for env_key in (ENV_CHECKPOINT_REF, ENV_SYNC_OUTPUTS_REF):
            raw_ref = user_env.get(env_key)
            if isinstance(raw_ref, str) and raw_ref.strip():
                try:
                    rpc_refs.append(StorageRef.from_dict(json.loads(raw_ref)))
                except Exception:
                    pass
    for r in rpc_refs:
        active_schemes.add(r.scheme)
    for scheme in sorted(active_schemes):
        for var in _NON_SECRET_STORAGE_ENV_BY_SCHEME.get(scheme, ()):
            val = os.environ.get(var, "").strip()
            if val:
                env[var] = val

    if user_env:
        for k, v in user_env.items():
            env[str(k)] = str(v)
    if run_id:
        env[ENV_RUN_ID] = run_id
    profiles = collect_runtime_profiles(
        staged_volumes, outputs, rpc_values=(args, kwargs, rpc_refs)
    )
    if profiles:
        env[ENV_STORAGE_PROFILES] = json.dumps([p.to_dict() for p in profiles])
    if staged_volumes:
        env[ENV_VOLUMES] = json.dumps([rv.to_dict() for rv in staged_volumes])
    if outputs:
        env[ENV_OUTPUTS] = json.dumps([dest.to_dict() for dest in outputs])
    return env


def resolve_host_bind_mount(
    rv: ResolvedVolume,
    *,
    worker_id: Optional[str] = None,
) -> str:
    """Translate a host/cluster ``delivery == 'mount'`` volume into a Docker ``-v`` spec.

    Resolves remote ``shared://`` / ``cluster://`` roots purely from the
    :class:`StorageProfile` root mapping without probing the local submitter
    filesystem, since the shared mount lives on the remote compute worker.
    """
    from pathlib import PurePosixPath

    from runplz.storage.cluster import SharedFilesystemProvider, build_container_bind

    provider, profile = resolve_provider(rv.source)
    if isinstance(provider, SharedFilesystemProvider):
        loc = rv.source.location.lstrip("/")
        _, _, rel = loc.partition("/")
        root_str: Optional[str] = None
        if profile is not None:
            opts = dict(profile.options)
            roots_map = json.loads(opts.get("roots_json") or "{}")
            if worker_id and worker_id in roots_map:
                root_str = roots_map[worker_id]
            elif "default_root" in opts:
                root_str = opts["default_root"]
        if root_str is None:
            raise StorageConfigError(
                f"No shared filesystem root configured for {rv.source.uri} "
                f"(worker_id={worker_id!r}, profile={rv.source.profile!r})."
            )
        host_path = str(PurePosixPath(root_str) / rel) if rel else root_str
    else:
        host_path = rv.source.location
    return build_container_bind(host_path, rv.target, access=rv.access)


def coerce_sync_ref(raw: Any, *, drive_mount_point: Optional[str] = None) -> StorageRef:
    """Coerce a checkpoint or output-sync target URI / path / ``StorageRef`` (#273, #274).

    Supports object stores (``r2://``, ``s3://``, ``gs://``, ``b2://``), local
    paths / ``file://``, and ``drive://MyDrive/...`` (mapped onto the active
    Colab Drive mount point when resolved inside a worker).
    """
    if isinstance(raw, StorageRef):
        ref = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise StorageConfigError("Sync URI must be non-empty.")
        ref = parse_ref(text) if "://" in text else StorageRef(scheme="file", location=text)
    else:
        raise StorageConfigError(f"Unsupported sync target: {raw!r}.")
    if ref.scheme == "drive":
        mp = (
            drive_mount_point or os.environ.get("RUNPLZ_DRIVE_MOUNT_POINT") or "/content/drive"
        ).rstrip("/")
        sub = ref.location.lstrip("/")
        local_loc = f"{mp}/{sub}" if sub else mp
        return StorageRef(scheme="file", location=local_loc, kind="prefix")
    return ref


def _child_sync_ref(base_ref: StorageRef, rel_posix: str) -> StorageRef:
    if "\\" in rel_posix or rel_posix.rstrip() != rel_posix:
        raise StorageConfigError(f"Cannot represent sync path {rel_posix!r} without changing it.")
    return base_ref.join(rel_posix, kind="file")


def _relative_entry_path(base_ref: StorageRef, entry_ref: StorageRef) -> Optional[str]:
    if base_ref.scheme in ("file", "local"):
        base_root = Path(base_ref.location).expanduser().resolve()
        entry_path = Path(entry_ref.location).expanduser().resolve()
        try:
            rel = entry_path.relative_to(base_root).as_posix()
        except ValueError:
            return None
        return rel if rel and rel != "." else None
    prefix = base_ref.location.rstrip("/") + "/"
    if entry_ref.scheme != base_ref.scheme or not entry_ref.location.startswith(prefix):
        return None
    rel = entry_ref.location[len(prefix) :]
    if any(part in ("", ".", "..") for part in rel.split("/")):
        return None
    return rel


def sync_dir_from_uri(raw_target: Any, local_dir: Path) -> int:
    """Restore existing files from ``raw_target`` into ``local_dir`` (#274).

    Missing remote prefixes are treated cleanly as empty (0 files restored) so
    attempt 1 starts without error.
    """
    state, _ = _restore_directory(raw_target, local_dir)
    return len(state)


def _signature(path: Path) -> tuple[int, ...]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size


def _write_condition(info: ObjectInfo) -> Optional[str]:
    # S3 If-Match takes the quoted entity tag, not the object version ID.
    if info.ref.scheme in ("s3", "r2", "b2"):
        return json.dumps(info.etag.strip('"')) if info.etag else None
    return info.version


def _restore_directory(raw_target: Any, local_dir: Path):
    ref = coerce_sync_ref(raw_target)
    if ref.scheme in ("gs", "s3", "b2", "r2"):
        ref = replace(ref, kind="prefix")
    provider, profile = resolve_provider(ref)
    local_dir.mkdir(parents=True, exist_ok=True)
    token: Optional[str] = None
    tokens: set[str] = set()
    files: list[tuple[str, ObjectInfo]] = []
    while True:
        try:
            page = provider.list(ref, token=token, profile=profile)
        except StorageNotFoundError:
            if token is not None:
                raise
            break
        for entry in page.entries:
            if entry.is_dir:
                continue
            rel = _relative_entry_path(ref, entry.ref)
            if rel and not rel.startswith(".runplz/"):
                _child_sync_ref(ref, rel)
                files.append((rel, entry))
        if not page.truncated:
            break
        token = page.next_token
        if not token or token in tokens:
            raise StorageConfigError("Missing or repeated checkpoint continuation token.")
        tokens.add(token)

    validate_local_files(local_dir, (rel for rel, _ in files))
    state: dict[str, tuple[int, ...]] = {}
    versions: dict[str, Optional[str]] = {}
    for rel, entry in files:
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        provider.materialize(entry.ref, dest, overwrite=True, profile=profile)
        state[rel] = _signature(dest)
        versions[rel] = _write_condition(entry)
    return state, versions


def _matches_sync_patterns(rel_posix: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    name = rel_posix.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


def sync_dir_to_uri(
    local_dir: Path,
    raw_target: Any,
    *,
    include: Sequence[str] = (),
    state: Optional[dict[str, tuple[int, ...]]] = None,
) -> int:
    """Incrementally upload new/changed files in ``local_dir`` to ``raw_target`` (#273, #274)."""
    return _sync_directory(local_dir, raw_target, include, state, None)


def _sync_directory(local_dir, raw_target, include, state, versions) -> int:
    if not local_dir.is_dir():
        return 0
    ref = coerce_sync_ref(raw_target)
    provider, profile = resolve_provider(ref)
    root = local_dir.resolve()
    # Validate every selected name before committing files or incremental state.
    pending = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".runplz")
        for fname in sorted(filenames):
            if fname.startswith(".runplz-tmp-"):
                continue
            path = Path(dirpath) / fname
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if not _matches_sync_patterns(rel, include):
                continue
            try:
                sig = _signature(path)
            except OSError:
                continue
            if state is not None and state.get(rel) == sig:
                continue
            pending.append((path, rel, sig, _child_sync_ref(ref, rel)))
    guarded = versions is not None and provider.capabilities(profile).conditional_write
    for path, rel, sig, dest_ref in pending:
        if guarded:
            expected = versions.get(rel)
            if rel in versions and not expected:
                raise StorageConflictError(f"Missing version for restored checkpoint {rel!r}.")
            info = provider.put(
                dest_ref,
                path,
                overwrite=expected is not None,
                if_match=expected,
                if_none_match=expected is None,
                profile=profile,
            )
            versions[rel] = _write_condition(info)
        else:
            provider.put(dest_ref, path, overwrite=True, profile=profile)
        if state is not None:
            state[rel] = sig
    return len(pending)


class PeriodicDirSyncer:
    """Background daemon that periodically syncs a local worker directory to a URI (#273, #274)."""

    def __init__(
        self,
        local_dir: Path,
        target: Any,
        *,
        interval_s: float = 300.0,
        include: Sequence[str] = (),
        label: str = "sync",
    ) -> None:
        self.local_dir = Path(local_dir)
        self.target = target
        self.interval_s = max(0.0, float(interval_s))
        self.include = tuple(include)
        self.label = label
        self._state: dict[str, tuple[int, ...]] = {}
        self._versions: Optional[dict[str, Optional[str]]] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def restore(self) -> int:
        """Restore checkpoints and establish the baseline for all later flushes."""
        with self._lock:
            self._state, self._versions = _restore_directory(self.target, self.local_dir)
            return len(self._state)

    def flush(self) -> int:
        with self._lock:
            try:
                return _sync_directory(
                    self.local_dir, self.target, self.include, self._state, self._versions
                )
            except Exception as exc:  # noqa: BLE001 - best-effort durability sync
                print(
                    f"[runplz] warning: {self.label} sync failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return 0

    def start(self) -> None:
        if self.interval_s <= 0 or self._thread is not None:
            return

        def _loop() -> None:
            while not self._stop.wait(self.interval_s):
                self.flush()

        self._thread = threading.Thread(
            target=_loop,
            name=f"runplz-{self.label}-sync",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        return self.flush()
