"""Modal backend.

Generates a per-invocation Python file with a module-scope `modal.App`
+ `@app.function` + `@app.local_entrypoint`, then runs
`modal run <generated>.py::main`. Module-scope decorators avoid the
Python-version-matching requirement that `serialized=True` carries.

Two image shapes supported:
- `Image.from_dockerfile(path, context=...)`: rendered as
  `modal.Image.from_dockerfile(path, context_dir=context)`.
- `Image.from_registry(ref).apt_install(...).pip_install(...)
  .pip_install_local_dir(".")`: rendered as a `modal.Image` op chain.
  All image build layers run on Modal's build cluster and are cached.

Outputs, by default: the remote function tars `/out` and returns the
bytes; the local entrypoint writes them to a file we extract to the host.
Modal caps a function return at ~256 MB, so that path suits smoketests and
single-model training (~10 MB weights) but not a full ensemble run.

Above that, mount a volume at the outputs directory:

    @app.function(image=image, volumes={"/out": "training-outputs"})

which renders `modal.Volume.from_name(name, create_if_missing=True)` into
the generated entrypoint, skips the tar entirely, and downloads the volume
afterwards with `modal volume get`. Names, not `modal.Volume` objects —
this backend generates a file and shells to `modal run`, so nothing built
in the caller's process can reach it (#143).
"""

# `run` and `list_jobs` are the driver contract the registry calls; the
# rest is this driver's own testable surface.
__all__ = [
    "run",
    "list_jobs",
    "bake_environment",
    "APP_PREFIX",
    "CONTAINER_OUT",
    "gpu_for",
    "validate_disk",
    "memory_mib_for",
]


import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from runplz import monitor
from runplz.backends.listing import JobRecord
from runplz.backends.registry import resolve_detach
from runplz.config import resolve_backend_config
from runplz.errors import FinalizationError, classify_failure
from runplz.excludes import DEFAULT_TRANSFER_EXCLUDES

_ENTRYPOINT_TEMPLATE = '''\
"""Generated Modal entrypoint for runplz. Do not edit."""

import io
import json
import os
import subprocess
import sys
import tarfile

import modal


_APP_NAME = {app_name!r}
_GPU = {gpu!r}
_CPU = {cpu!r}
_MEMORY = {memory!r}
_TIMEOUT = {timeout!r}
_OUT_BLOB = {out_blob!r}
_CONTAINER_ENV = {container_env!r}
_VOLUMES = {volumes!r}
# True when the outputs directory itself is volume-backed, in which case the
# results are already durable and must not also be tarred into the function
# return -- that return is capped at ~256 MB, which is the whole reason a
# volume was asked for.
_OUT_ON_VOLUME = {out_on_volume!r}
_DETACHED_RECEIPT = {detached_receipt!r}
_RUN_ID = {run_id!r}
_SECRET_NAMES = ()


{image_construction}


app = modal.App(_APP_NAME)

def _build_modal_volume(spec):
    if isinstance(spec, str):
        name = spec
        return modal.Volume.from_name(name, create_if_missing=True)
    if spec["kind"] == "modal_volume":
        return modal.Volume.from_name(
            spec["name"], create_if_missing=bool(spec.get("create_if_missing", False))
        )
    if spec["kind"] == "cloud_bucket":
        kw = {{"read_only": bool(spec.get("read_only", False))}}
        if spec.get("endpoint"):
            kw["bucket_endpoint_url"] = spec["endpoint"]
        if spec.get("prefix"):
            kw["key_prefix"] = spec["prefix"]
        return modal.CloudBucketMount(spec["bucket"], **kw)
    raise ValueError(f"Unsupported Modal volume spec: {{spec!r}}")


# Built here rather than passed in: a Volume object cannot cross from the
# process that generated this file into `modal run`.
volumes = {{path: _build_modal_volume(spec) for path, spec in _VOLUMES.items()}}
secrets = (
    [modal.Secret.from_dict({{k: os.environ[k] for k in _SECRET_NAMES}})]
    if _SECRET_NAMES
    else []
)


# Modal accepts None for cpu/memory — picks a default. Exact GPU string
# passed through.
@app.function(
    image=image,
    gpu=_GPU,
    cpu=_CPU,
    memory=_MEMORY,
    timeout=_TIMEOUT,
    volumes=volumes,
    secrets=secrets,
)
def runner():
    out = _CONTAINER_ENV["RUNPLZ_OUT"]
    os.makedirs(out, exist_ok=True)
    if _DETACHED_RECEIPT:
        code = None
        try:
            code = subprocess.run(["python", "-m", "runplz._bootstrap"]).returncode
            meta = os.path.join(out, ".runplz")
            os.makedirs(meta, exist_ok=True)
            with open(os.path.join(meta, "modal-result.json"), "w") as f:
                json.dump({{"run_id": _RUN_ID, "exit_code": code}}, f)
        finally:
            # Ordinary failures must preserve partial outputs too. Do not
            # replace a bootstrap/metadata error with a secondary commit error.
            unwinding = sys.exc_info()[0] is not None
            try:
                volumes["/out"].commit()
            except Exception:
                if not unwinding:
                    raise
                print("[runner] volume commit also failed", file=sys.stderr)
        return code
    subprocess.run(
        ["python", "-m", "runplz._bootstrap"],
        check=True,
    )
    if _OUT_ON_VOLUME:
        # Modal commits the volume on function exit; runplz downloads it
        # locally afterwards. Nothing goes through the return value.
        return b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        if _CONTAINER_ENV.get("RUNPLZ_OUTPUTS"):
            meta_dir = os.path.join("/out", ".runplz")
            if os.path.isdir(meta_dir):
                tar.add(meta_dir, arcname=".runplz")
        else:
            tar.add("/out", arcname=".")
    return buf.getvalue()


@app.local_entrypoint()
def main():
    if _DETACHED_RECEIPT:
        from runplz.backends.modal_runs import record_launch
        record_launch(_DETACHED_RECEIPT, app, runner, volumes["/out"])
        return
    blob = runner.remote()
    with open(_OUT_BLOB, "wb") as f:
        f.write(blob)
    print(f"[runner] wrote {{len(blob)}} bytes to {{_OUT_BLOB}}")
'''


def _modal_cli_prefix() -> list[str]:
    """Invoke Modal via the active Python interpreter instead of bare PATH lookup (#178)."""
    return [sys.executable, "-m", "modal"]


def list_jobs() -> list[JobRecord]:
    """Return Modal apps created by runplz.

    Filters on the ``runplz-`` prefix that the entrypoint generator stamps on
    every app name (see :data:`_ENTRYPOINT_TEMPLATE`). Runs dispatched before
    the prefix was introduced won't show up — those eventually finish on their
    own.

    Uses ``modal app list --json`` when available and falls back to text
    parsing. The json flag has been supported for a while but this keeps the
    command usable against older Modal CLIs.
    """
    try:
        import modal  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "Cannot import Modal. Install Runplz and its dependencies in this environment "
            "with `python -m pip install runplz`, then run `modal setup`."
        ) from None

    r = subprocess.run(
        [*_modal_cli_prefix(), "app", "list", "--json"],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0 and r.stdout.strip().startswith(("[", "{")):
        return _jobs_from_modal_json(r.stdout)

    # Fallback: parse the plain-text table.
    r = subprocess.run(
        [*_modal_cli_prefix(), "app", "list"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"`modal app list` failed (rc={r.returncode}). stderr: {(r.stderr or '').strip()[:300]}"
        )
    return _jobs_from_modal_text(r.stdout)


# The prefix `_ENTRYPOINT_TEMPLATE` stamps on every app runplz creates, and the
# only thing that distinguishes ours from the user's other Modal apps.
APP_PREFIX = "runplz-"

# Where the display name lives depends on the Modal client. 1.1.4 reports it
# under `Description`; older shapes used `name`. Listed rather than assumed
# because the failure mode when it moves is silence, not an error.
_NAME_FIELDS = ("name", "App Name", "Name", "Description")


def _display_name(row: dict) -> str:
    """The app's display name, wherever this Modal CLI decided to put it.

    Prefers whichever candidate actually carries a runplz app name over field
    order. Modal moved the display name to `Description` in 1.1.4 and runplz
    went blind: no field matched, the name came back empty, every app failed
    the prefix filter, and `runplz ps` reported no Modal jobs at all rather
    than erroring (#142). Trusting the first non-empty field would break the
    same way the next time a field is added ahead of the real one.
    """
    candidates = [str(row.get(field) or "").strip() for field in _NAME_FIELDS]
    ours = next((c for c in candidates if c.startswith(APP_PREFIX)), None)
    return ours if ours is not None else next((c for c in candidates if c), "")


def _jobs_from_modal_json(stdout: str) -> list[JobRecord]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return []
    rows = (
        data if isinstance(data, list) else data.get("apps", []) if isinstance(data, dict) else []
    )
    jobs = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _display_name(row)
        state = row.get("state") or row.get("State") or ""
        if not name.startswith(APP_PREFIX):
            continue
        # Skip terminal states — we want running/active apps.
        if str(state).lower() in {"stopped", "finished", "terminated", "deleted"}:
            continue
        app_name, fn_name = _split_modal_app_name(name)
        jobs.append(
            JobRecord(
                backend="modal",
                name=name,
                app=app_name,
                function=fn_name,
                started=row.get("created_at") or row.get("Created at") or "",
                status=str(state),
            )
        )
    return jobs


def _jobs_from_modal_text(stdout: str) -> list[JobRecord]:
    """Parse the plain-text `modal app list` table.

    Format is column-delimited; we look for lines containing ``runplz-`` and
    split on runs of whitespace. Best-effort — used only when ``--json`` isn't
    available. Columns we look for (order varies across Modal CLI versions):
    App ID, Name, State, Created at.
    """
    jobs = []
    for line in stdout.splitlines():
        if APP_PREFIX not in line:
            continue
        parts = [p.strip() for p in re.split(r"\s{2,}|\|", line.strip()) if p.strip()]
        name = next((p for p in parts if p.startswith(APP_PREFIX)), "")
        if not name:
            continue
        app_name, fn_name = _split_modal_app_name(name)
        # Pick the token that looks like a known state; leave blank otherwise.
        state_tokens = {"running", "ready", "stopped", "finished", "terminated", "deploying"}
        state = next((p for p in parts if p.lower() in state_tokens), "")
        if state.lower() in {"stopped", "finished", "terminated"}:
            continue
        jobs.append(
            JobRecord(
                backend="modal",
                name=name,
                app=app_name,
                function=fn_name,
                started="",
                status=state,
            )
        )
    return jobs


def _split_modal_app_name(name: str) -> tuple[str, str]:
    """Reverse of ``runplz-{app}-{function}``. Takes the final hyphen segment
    as the function name and everything before it as the app name."""
    if not name.startswith(APP_PREFIX):
        return ("", "")
    core = name[len(APP_PREFIX) :]
    parts = core.split("-")
    if len(parts) < 2:
        return ("", "")
    return ("-".join(parts[:-1]), parts[-1])


def bake_environment(
    cfg,
    *,
    name: str,
    source_image: str | None = None,
    python: str | None = None,
    imports: tuple[str, ...] = (),
    profile=None,
):
    """Validate and record a Modal registry image as a generalized BakedEnvironment (#522)."""
    import time

    from runplz import readiness
    from runplz.config import ModalConfig

    if not isinstance(cfg, ModalConfig):
        raise ValueError("Modal baking requires a ModalConfig")
    if profile is not None and not isinstance(profile, readiness.Profile):
        raise ValueError("Expected a readiness.Profile")
    image_ref = (source_image or name or "").strip()
    if not image_ref or any(ch.isspace() for ch in image_ref):
        raise ValueError("Modal bake_environment requires a non-empty registry image reference")
    digest = ""
    if "@sha256:" in image_ref:
        candidate = image_ref.rsplit("@sha256:", 1)[1].strip().lower()
        if not re.fullmatch(r"[a-f0-9]{64}", candidate):
            raise ValueError(f"Invalid SHA-256 image digest in {image_ref!r}")
        digest = f"sha256:{candidate}"
    baked_initial = readiness.BakedEnvironment.for_modal(
        image_ref,
        digest=digest,
        python=python,
        imports=tuple(imports),
        software=profile.software if profile else None,
        metadata=(("name", name),) if name else (),
    )
    receipt = None
    if profile is not None:
        from dataclasses import replace

        checks: list[tuple[str, bool]] = []
        if profile.return_path:
            checks.append(("return_path", True))
        if profile.metadata:
            checks.append(("metadata", True))
        target_cfg = replace(
            cfg,
            baked_environment=baked_initial,
            readiness=profile,
            readiness_receipt=None,
        )
        receipt = readiness.Receipt(readiness.scope_key(target_cfg), time.time(), tuple(checks))
    return readiness.BakedEnvironment.for_modal(
        image_ref,
        digest=digest,
        python=python,
        imports=tuple(imports),
        readiness_receipt=receipt,
        software=profile.software if profile else None,
        metadata=(("name", name),) if name else (),
    )


def run(app, function, args, kwargs, *, outputs_dir: str = "out", detach=None):
    try:
        import modal  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Modal backend requires `pip install modal` and `modal setup` (run once)."
        ) from exc

    from runplz import readiness

    repo = app.require_repo_root(context="modal.run()")
    modal_cfg = resolve_backend_config(app, "modal", function)
    assessment = readiness.assess(modal_cfg)
    if assessment["status"] not in ("not_required", "ready"):
        raise RuntimeError(f"Modal readiness check failed ({assessment['status']})")

    host_out = (repo / outputs_dir).resolve()
    host_out.mkdir(parents=True, exist_ok=True)

    rel_script = Path(function.module_file).resolve().relative_to(repo)

    effective_image = function.image
    if modal_cfg.baked_environment is not None and function.image.dockerfile is None:
        from dataclasses import replace

        effective_image = replace(function.image, base=modal_cfg.baked_environment.artifact_ref)
    image_src = _render_modal_image(
        effective_image,
        repo=repo,
        exclude=modal_cfg.exclude,
        script_rel=rel_script,
    )
    image_src += "\nimage = image.env(_CONTAINER_ENV)"

    validate_disk(function)
    modal_gpu = gpu_for(function)
    detached = resolve_detach("modal", detach, modal_cfg.detach)

    from runplz.storage.runtime import (
        build_bootstrap_env,
        function_local_nvme_gb,
        function_outputs,
        function_volumes,
        resolve_dispatch_secrets,
    )

    secret_names, secret_env = resolve_dispatch_secrets(function, args=args, kwargs=kwargs)
    volumes = function_volumes(function)
    modal_volumes_arg, staged_volumes, modal_out_volume_name, out_on_volume = (
        _prepare_modal_volumes(volumes, fn_name=function.name, detached=detached)
    )
    outputs = function_outputs(function)

    container_env = build_bootstrap_env(
        script_path=f"/workspace/{rel_script}",
        function_name=function.name,
        args=args,
        kwargs=kwargs,
        out_path="/out",
        preconditions=getattr(function, "preconditions", None),
        user_env=function.env,
        staged_volumes=staged_volumes,
        outputs=outputs,
        scratch_path="/tmp/runplz-scratch"
        if function_local_nvme_gb(function) is not None
        else None,
        storage_schemes=[rv.source.scheme for rv in staged_volumes],
    )
    receipt_path = None
    run_id = None
    if detached:
        from runplz.backends.modal_runs import prepare_run

        receipt_path, receipt = prepare_run(
            host_out, app.name, function.name, modal_out_volume_name
        )
        run_id = receipt["run_id"]
    elif modal_out_volume_name is not None:
        run_id = uuid.uuid4().hex
    if run_id:
        # Named volumes outlive an invocation. The worker and the downloader
        # must agree on exactly one attempt's subtree.
        container_env["RUNPLZ_OUT"] = f"/out/runplz/{run_id}"
        container_env["RUNPLZ_RUN_ID"] = run_id

    blob_path = ""
    if not detached:
        with tempfile.NamedTemporaryFile(
            suffix=".tar.gz", prefix="runplz-modal-", delete=False
        ) as blob:
            blob_path = blob.name

    entrypoint_src = _ENTRYPOINT_TEMPLATE.format(
        app_name=f"{APP_PREFIX}{app.name}-{function.name}",
        gpu=modal_gpu,
        cpu=function.min_cpu,
        memory=memory_mib_for(function),
        timeout=function.timeout,
        out_blob=blob_path,
        container_env=container_env,
        image_construction=image_src,
        volumes=modal_volumes_arg,
        out_on_volume=out_on_volume,
        detached_receipt=str(receipt_path) if receipt_path else None,
        run_id=run_id,
    )
    if secret_names:
        entrypoint_src = entrypoint_src.replace(
            "_SECRET_NAMES = ()", f"_SECRET_NAMES = {secret_names!r}", 1
        )

    entry_file = tempfile.NamedTemporaryFile(
        suffix="_modal_entry.py", prefix="runplz-", delete=False, mode="w"
    )
    entry_file.write(entrypoint_src)
    entry_file.close()

    cmd = [
        *_modal_cli_prefix(),
        "run",
        *(["--detach"] if detached else []),
        f"{entry_file.name}::main",
    ]
    print("+ " + " ".join(cmd), flush=True)
    extra_secret_env = {k: v for k, v in secret_env.items() if os.environ.get(k) != v}
    try:
        try:
            monitor.event("queued" if detached else "running")
            if extra_secret_env:
                subprocess.run(cmd, check=True, env={**os.environ, **extra_secret_env})
            else:
                subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            if detached:
                print(
                    f"Modal launch interrupted or failed; receipt retained at {receipt_path}. "
                    "Submission may have succeeded: inspect status before launching again.",
                    flush=True,
                )
            elif exc.returncode in (137, 124):
                raise classify_failure(
                    f"Modal run for {function.name!r} exited with code {exc.returncode}.",
                    exit_code=exc.returncode,
                    backend="modal",
                ) from exc
            raise
        except BaseException:
            if detached:
                print(
                    f"Modal launch interrupted or failed; receipt retained at {receipt_path}. "
                    "Submission may have succeeded: inspect status before launching again.",
                    flush=True,
                )
            raise
        if detached:
            assert receipt_path is not None
            receipt = json.loads(receipt_path.read_text())
            if not receipt.get("call_id"):
                raise RuntimeError(
                    f"Modal returned without a submission receipt at {receipt_path}; "
                    "submission is unconfirmed. Inspect the app before retrying."
                )
            print(
                f"Modal run submitted: {receipt['call_id']} (app {receipt['app_id']}).\n"
                f"Receipt: {receipt_path}\n"
                f"Collect later: runplz collect --outputs-dir {shlex.quote(str(host_out))}",
                flush=True,
            )
            return receipt
        try:
            if modal_out_volume_name is not None:
                remote = container_env["RUNPLZ_OUT"].removeprefix("/out")
                _download_volume(modal_out_volume_name, host_out, remote)
            elif not out_on_volume:
                _check_output_blob_size(blob_path)
                _extract_tar(blob_path, host_out)
        except Exception as exc:
            raise FinalizationError(f"Modal job completed but collection failed: {exc}") from exc
    finally:
        for path in (entry_file.name, blob_path):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
    print(f"Modal run complete. Outputs in {host_out}", flush=True)


# Where the bootstrap writes results inside the container. A volume mounted
# here is what takes the outputs off the ~256 MB return path entirely.
CONTAINER_OUT = "/out"


def _outputs_are_volume_backed(volumes: dict) -> bool:
    """True when the outputs directory itself is on a mounted volume.

    Only an exact mount at the outputs directory counts. A volume mounted
    somewhere else is durable storage the job may use, but the outputs still
    have to come home through the return value.
    """
    return CONTAINER_OUT in volumes


def _prepare_modal_volumes(volumes: dict, *, fn_name: str, detached: bool = False):
    """Translate legacy bare strings and typed VolumeSpecs for Modal."""
    from runplz.storage.registry import get_profile
    from runplz.storage.volumes import resolve_volumes

    resolved = resolve_volumes("modal", volumes, fn_name=fn_name, detached=detached)
    modal_mounts: dict = {}
    staged_or_published = []
    modal_out_volume_name = None
    out_on_volume = False

    for rv in resolved:
        if rv.target == CONTAINER_OUT:
            out_on_volume = True
        if rv.delivery == "mount":
            if rv.is_legacy_shorthand and rv.shorthand_name is not None:
                modal_mounts[rv.target] = rv.shorthand_name
                if rv.target == CONTAINER_OUT:
                    modal_out_volume_name = rv.shorthand_name
            elif rv.source.scheme == "modal":
                vol_name = rv.source.location.strip("/")
                modal_mounts[rv.target] = {
                    "kind": "modal_volume",
                    "name": vol_name,
                    "create_if_missing": rv.create_if_missing,
                }
                if rv.target == CONTAINER_OUT:
                    modal_out_volume_name = vol_name
            else:
                from runplz.storage.runtime import resolve_object_store_endpoint

                bucket, _, prefix = rv.source.location.lstrip("/").partition("/")
                prof = get_profile(rv.source.profile) if rv.source.profile else None
                endpoint = resolve_object_store_endpoint(rv.source.scheme, prof)
                modal_mounts[rv.target] = {
                    "kind": "cloud_bucket",
                    "bucket": bucket,
                    "prefix": prefix or None,
                    "endpoint": endpoint,
                    "read_only": rv.access == "ro",
                }
        else:
            staged_or_published.append(rv)

    return modal_mounts, staged_or_published, modal_out_volume_name, out_on_volume


def _download_volume(volume_name: str, host_out, remote: str) -> None:
    """Fetch one attempt. Modal CLI versions differ in their directory layout."""
    root = Path(host_out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"+ modal volume get {volume_name} {remote} -> {root}", flush=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".modal-") as tmp:
        result = subprocess.run(
            [*_modal_cli_prefix(), "volume", "get", "--force", volume_name, remote, tmp],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            fetch = shlex.join(["modal", "volume", "get", volume_name, remote, str(root)])
            raise RuntimeError(
                f"Modal download failed (rc={result.returncode}): "
                f"{(result.stderr or '').strip()[:300]}. "
                f"Outputs are still in the volume. Fetch them with {fetch}."
            )
        # CLI versions may include the remote directory name under an
        # existing destination. Never infer the layout from prior local runs.
        stage = Path(tmp)
        for candidate in (stage / remote.lstrip("/"), stage / Path(remote).name, stage):
            if candidate.is_dir():
                break
        for source in candidate.rglob("*"):
            if source.is_file():
                target = root / source.relative_to(candidate)
                if target.resolve() != target:
                    raise ValueError(f"Refusing symlink destination: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)


# Modal function return values are capped at ~256 MB. We return outputs as
# a tar.gz blob, so large /out directories can silently overflow (issue #19).
# These thresholds apply to the compressed tar, not the raw /out tree.
_MODAL_OUTPUT_WARN_BYTES = 200 * 1024 * 1024
_MODAL_OUTPUT_LIMIT_BYTES = 256 * 1024 * 1024


def _check_output_blob_size(blob_path: str) -> None:
    """Warn or raise when the returned output tar is near / over Modal's
    ~256 MB return-value cap. At this point the blob has already been
    written locally — if it landed truncated we want to surface that
    instead of silently unpacking a broken archive (issue #19)."""
    try:
        size = os.path.getsize(blob_path)
    except OSError:
        return
    if size >= _MODAL_OUTPUT_LIMIT_BYTES:
        raise RuntimeError(
            f"Modal output tar is {size / 1024 / 1024:.1f} MB, at or above "
            f"Modal's ~{_MODAL_OUTPUT_LIMIT_BYTES // 1024 // 1024} MB "
            f"return-value cap. The archive may be truncated and extracting "
            f"it would silently lose data.\n"
            f"Fix: write large outputs to a Modal Volume instead of /out, "
            f"e.g. `modal.Volume.from_name('my-vol', create_if_missing=True)` "
            f"mounted at /out, then download after the run with "
            f"`volume.batch_iter(...)`. See Modal docs on Volumes."
        )
    if size >= _MODAL_OUTPUT_WARN_BYTES:
        print(
            f"+ warning: Modal output tar is {size / 1024 / 1024:.1f} MB, "
            f"approaching Modal's ~{_MODAL_OUTPUT_LIMIT_BYTES // 1024 // 1024} "
            f"MB return-value cap. Future runs with larger outputs will fail. "
            f"Consider writing large artifacts to a Modal Volume instead.",
            flush=True,
        )


_MODAL_GPU_VRAM_RE = re.compile(r"-(\d+)GB\b", re.IGNORECASE)
_MODAL_GPU_COUNT_RE = re.compile(r":(\d+)$")

# GPU families where Modal accepts an explicit "-<N>GB" VRAM suffix, mapped to
# their supported VRAM tiers in ascending order (#179).
_MODAL_SIZED_GPU_VRAM: dict[str, tuple[int, ...]] = {
    "A100": (40, 80),
}

# Fixed-memory Modal GPU names and their VRAM (GB). Modal rejects "-<N>GB"
# suffixes on these (e.g. "H100-80GB" fails with InvalidError). Exact-model
# names like "H100!" map to the same VRAM as their base model (#179).
_MODAL_FIXED_GPU_VRAM: dict[str, int] = {
    "T4": 16,
    "L4": 24,
    "A10": 24,
    "A10G": 24,
    "L40S": 48,
    "H100": 80,
    "H200": 141,
    "B200": 192,
}

# Cheapest Modal GPU model that satisfies a given VRAM minimum (GB). Used
# when the user passes `min_gpu_memory=` without `gpu=` so the same script
# works on Modal as on Brev. Ordered by VRAM ascending; we pick the first
# entry whose VRAM >= the requested minimum.
_MODAL_VRAM_LADDER = (
    (16, "T4"),
    (24, "L4"),
    (40, "A100-40GB"),
    (80, "A100-80GB"),
    (141, "H200"),
    (192, "B200"),
)


def _modal_single_gpu_string(gpu: str, min_gpu_memory, min_gpus: int = 1) -> str:
    """Translate a single Modal GPU spec, applying VRAM suffixes only where Modal supports them."""
    count_match = _MODAL_GPU_COUNT_RE.search(gpu)
    if ":" in gpu:
        if (
            not count_match
            or gpu.count(":") != 1
            or not count_match.start()
            or int(count_match[1]) < 1
        ):
            raise ValueError(f"Invalid Modal GPU count in {gpu!r}")
        if int(count_match[1]) < min_gpus:
            raise ValueError(f"Modal GPU count in {gpu!r} is below min_gpus={min_gpus}")
        base = gpu[: count_match.start()]
        count_suffix = count_match.group(0)
    else:
        base = gpu
        count_suffix = f":{int(min_gpus)}" if min_gpus > 1 else ""

    vram_match = _MODAL_GPU_VRAM_RE.search(base)
    if vram_match:
        if min_gpu_memory is not None and min_gpu_memory > int(vram_match.group(1)):
            raise ValueError(
                f"min_gpu_memory={min_gpu_memory!r} GB exceeds explicit VRAM "
                f"({vram_match.group(1)} GB) of Modal GPU {base!r}."
            )
        return f"{base}{count_suffix}"

    if min_gpu_memory is not None:
        normalized = base.rstrip("!").upper()
        if normalized in _MODAL_SIZED_GPU_VRAM:
            tiers = _MODAL_SIZED_GPU_VRAM[normalized]
            selected = next((tier for tier in tiers if min_gpu_memory <= tier), None)
            if selected is None:
                raise ValueError(
                    f"min_gpu_memory={min_gpu_memory!r} GB exceeds the largest "
                    f"Modal {normalized} VRAM tier ({tiers[-1]} GB)."
                )
            base = f"{base}-{selected}GB"
        elif normalized in _MODAL_FIXED_GPU_VRAM:
            fixed_vram = _MODAL_FIXED_GPU_VRAM[normalized]
            if min_gpu_memory > fixed_vram:
                raise ValueError(
                    f"min_gpu_memory={min_gpu_memory!r} GB exceeds the fixed VRAM "
                    f"({fixed_vram} GB) of Modal GPU {base!r}."
                )
            # Fixed-memory Modal GPU: preserve its accepted name without a -<N>GB suffix.

    return f"{base}{count_suffix}"


def _modal_gpu_string(gpu, min_gpu_memory, min_gpus: int = 1):
    """Translate (gpu, min_gpu_memory, min_gpus) into Modal's gpu specification.

    Modal accepts ``-<N>GB`` VRAM suffixes only for variable-memory families
    such as ``A100`` (``A100-40GB``, ``A100-80GB``). Fixed-memory GPUs like
    ``H100``, ``H100!``, ``L4``, ``T4``, and ``H200`` reject ``-<N>GB``
    suffixes, so ``min_gpu_memory`` is validated against their known VRAM and
    their accepted name is preserved (#179).

    When ``gpu`` is None and ``min_gpu_memory`` is set, we derive a default
    model from ``_MODAL_VRAM_LADDER`` so a function written as
    ``min_gpu_memory=24`` works on Modal the same way it works on Brev.
    Fallback lists (``list``/``tuple`` of GPU strings) are translated
    element-wise.
    """
    if gpu is None and min_gpu_memory is None:
        return None
    if isinstance(gpu, (list, tuple)):
        from runplz.backends.provisioning import eligible_gpus

        return [
            _modal_single_gpu_string(item, min_gpu_memory, min_gpus)
            for item in eligible_gpus(gpu, min_gpu_memory)
        ]
    if gpu is None:
        gpu = _modal_default_gpu_for_vram(min_gpu_memory)
    return _modal_single_gpu_string(gpu, min_gpu_memory, min_gpus)


def validate_disk(function):
    """Reject a disk request that Modal cannot apply to a function."""
    if function.min_disk is not None:
        raise ValueError(
            f"min_disk={function.min_disk!r} is not supported on the Modal backend. "
            "Remove min_disk or mount a Modal Volume for durable storage."
        )


def gpu_for(function):
    """Return the exact GPU spec Modal will receive."""
    return _modal_gpu_string(
        function.gpu, function.min_gpu_memory, getattr(function, "min_gpus", 1) or 1
    )


def memory_mib_for(function):
    """Return the integer MiB request sent to Modal, or None for its default."""
    return math.ceil(function.min_memory * 1024) if function.min_memory is not None else None


def _modal_default_gpu_for_vram(min_gpu_memory) -> str:
    """Pick the cheapest Modal-supported model that meets a VRAM minimum."""
    for vram_gb, model in _MODAL_VRAM_LADDER:
        if min_gpu_memory <= vram_gb:
            return model
    raise ValueError(
        f"min_gpu_memory={min_gpu_memory!r} GB exceeds the largest known "
        f"Modal GPU model ({_MODAL_VRAM_LADDER[-1][1]} = "
        f"{_MODAL_VRAM_LADDER[-1][0]} GB). Pin gpu=... explicitly."
    )


_MODAL_NOISE_EXCLUDES = (
    ".git",
    ".venv",
    "__pycache__",
    "*.egg-info",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
)


def _read_gitignore_patterns(local_dir: Path) -> list[str]:
    """Read non-empty, non-comment patterns from `local_dir/.gitignore` if present."""
    gitignore = local_dir / ".gitignore"
    if not gitignore.is_file():
        return []
    patterns: list[str] = []
    for raw in gitignore.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(line)
    return patterns


def _build_modal_ignore_list(local_dir: Path, exclude: tuple[str, ...] = ()) -> list[str]:
    """Combine secret excludes, VCS/cache noise, `.gitignore`, and user excludes."""
    seen: set[str] = set()
    ordered: list[str] = []
    for pat in (
        *DEFAULT_TRANSFER_EXCLUDES,
        *_MODAL_NOISE_EXCLUDES,
        *_read_gitignore_patterns(local_dir),
        *exclude,
    ):
        if pat not in seen:
            seen.add(pat)
            ordered.append(pat)
    return ordered


def _render_modal_image(
    image,
    *,
    repo: Path,
    exclude: tuple[str, ...] = (),
    script_rel: Path | None = None,
) -> str:
    """Render an `image = ...` assignment using Modal's Image DSL.

    Maps our Image layer ops 1:1 onto modal.Image methods.
    """
    if image.dockerfile is not None:
        df, ctx = image.resolve(repo)
        return f"image = modal.Image.from_dockerfile({str(df)!r}, context_dir={str(ctx)!r})"
    if image.base is None:
        raise ValueError("Image has neither base nor dockerfile")
    lines = [f"image = modal.Image.from_registry({image.base!r})"]
    for op in image.ops:
        kw = op.kwargs_dict()
        if op.kind == "apt_install" and op.args:
            args = ", ".join(repr(a) for a in op.args)
            lines.append(f"image = image.apt_install({args})")
        elif op.kind == "pip_install" and op.args:
            args = ", ".join(repr(a) for a in op.args)
            extra = f", index_url={kw['index_url']!r}" if "index_url" in kw else ""
            lines.append(f"image = image.pip_install({args}{extra})")
        elif op.kind == "pip_install_local_dir":
            path = kw.get("path", ".")
            editable = kw.get("editable", "1") == "1"
            local_dir = (repo / path).resolve()
            flags = "-e " if editable else ""
            # Plumb secret excludes, VCS/cache noise, `.gitignore`, and
            # `ModalConfig.exclude` into Modal's `add_local_dir` so large
            # untracked/excluded trees (e.g. `artifacts/`, `data/`, `.git/`)
            # are pruned instead of uploaded into the Modal image layer.
            ignore_list = _build_modal_ignore_list(local_dir, exclude=exclude)
            lines.append(
                f"image = image.add_local_dir({str(local_dir)!r}, "
                f"remote_path='/workspace', copy=True, "
                f"ignore={ignore_list!r}).run_commands("
                f"'pip install {flags}/workspace')"
            )
            if script_rel is not None and (exclude or (local_dir / ".gitignore").is_file()):
                script_abs = (repo / script_rel).resolve()
                if script_abs.is_file():
                    lines.append(
                        f"image = image.add_local_file({str(script_abs)!r}, "
                        f"remote_path={f'/workspace/{script_rel.as_posix()}'!r}, copy=True)"
                    )
        elif op.kind == "run" and op.args:
            args = ", ".join(repr(a) for a in op.args)
            lines.append(f"image = image.run_commands({args})")
    return "\n".join(lines)


def _extract_tar(blob_path: str, dest: Path):
    with open(blob_path, "rb") as f:
        blob = f.read()
    buf = io.BytesIO(blob)
    with tarfile.open(fileobj=buf, mode="r:gz") as tar:
        members = _validated_tar_members(tar, dest)
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:
            tar.extractall(dest, members=members)


def _validated_tar_members(tar: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """Reject tar members that would escape `dest` or create links.

    The Modal backend round-trips `/out` through a returned tarball, so we
    treat that archive as untrusted input. Extracting `../x` or symlink
    members verbatim would let a malformed archive write outside the outputs
    dir. Python 3.14 also tightens tar extraction defaults in this direction.
    """
    base = dest.resolve()
    safe_members = []
    for member in tar.getmembers():
        target = (base / member.name).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing to extract unsafe tar member {member.name!r} outside {dest}."
            ) from exc
        if member.issym() or member.islnk():
            raise RuntimeError(f"Refusing to extract tar link member {member.name!r}.")
        safe_members.append(member)
    return safe_members
