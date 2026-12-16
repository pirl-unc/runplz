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
    "RPC_TYPE_KEY",
    "RPC_RESULT_RELPATH",
    "encode_rpc_value",
    "decode_rpc_value",
    "write_rpc_result",
    "read_rpc_result",
    "clear_rpc_result",
    "normalize_outputs",
    "validate_outputs",
    "function_outputs",
    "function_volumes",
    "normalize_secrets",
    "function_secrets",
    "resolve_runtime_secrets",
    "required_secret_env_vars",
    "collect_runtime_profiles",
    "rehydrate_runtime_profiles",
    "build_bootstrap_env",
    "resolve_host_bind_mount",
]

import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from runplz.storage.errors import StorageConfigError
from runplz.storage.publication import OutputDestination, PublicationReceipt
from runplz.storage.registry import (
    get_profile,
    list_profiles,
    parse_ref,
    register_profile,
    resolve_provider,
)
from runplz.storage.types import StorageProfile, StorageRef, VolumeSpec
from runplz.storage.volumes import ResolvedVolume

ENV_STORAGE_PROFILES = "RUNPLZ_STORAGE_PROFILES"
ENV_VOLUMES = "RUNPLZ_VOLUMES"
ENV_OUTPUTS = "RUNPLZ_OUTPUTS"
ENV_RUN_ID = "RUNPLZ_RUN_ID"
RPC_TYPE_KEY = "__runplz_type__"
RPC_RESULT_RELPATH = ".runplz/result.json"

_RPC_DECODERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "StorageRef": StorageRef.from_dict,
    "VolumeSpec": VolumeSpec.from_dict,
    "OutputDestination": OutputDestination.from_dict,
    "PublicationReceipt": PublicationReceipt.from_dict,
}


def encode_rpc_value(value: Any) -> Any:
    """Recursively convert supported ``runplz.storage`` descriptors into tagged JSON dicts.

    Plain JSON primitives, lists, and dicts pass through untouched so existing
    ``RUNPLZ_ARGS`` / ``RUNPLZ_KWARGS`` payloads stay byte-for-byte identical.
    """
    if isinstance(value, (StorageRef, VolumeSpec, OutputDestination, PublicationReceipt)):
        return {RPC_TYPE_KEY: type(value).__name__, "data": value.to_dict()}
    if isinstance(value, dict):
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
    except (TypeError, ValueError):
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


_SECRET_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def normalize_secrets(
    fn_name: str,
    secrets: Any,
    *,
    env_keys: Iterable[str] = (),
) -> tuple[str, ...]:
    """Validate ``@app.function(secrets=...)`` key names (never secret values)."""
    if secrets is None:
        return ()
    if isinstance(secrets, (str, bytes)) or not isinstance(secrets, (list, tuple, set, frozenset)):
        raise ValueError(
            f"@app.function({fn_name}): secrets must be a sequence/set of env var names "
            f"(e.g. ('R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY')); got {type(secrets).__name__}."
        )
    env_set = set(env_keys)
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
) -> dict[str, str]:
    """Assemble the canonical ``runplz._bootstrap`` environment dict for any backend."""
    env: dict[str, str] = {
        "RUNPLZ_OUT": out_path,
        "RUNPLZ_SCRIPT": script_path,
        "RUNPLZ_FUNCTION": function_name,
        "RUNPLZ_ARGS": json.dumps(encode_rpc_value(list(args))),
        "RUNPLZ_KWARGS": json.dumps(encode_rpc_value(dict(kwargs))),
    }
    if user_env:
        for k, v in user_env.items():
            env[str(k)] = str(v)
    if run_id:
        env[ENV_RUN_ID] = run_id
    profiles = collect_runtime_profiles(staged_volumes, outputs, rpc_values=(args, kwargs))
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
