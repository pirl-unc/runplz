"""In-container bootstrap: the orchestrator/container wire contract.

This module is the far side of every dispatch. A backend starts a container
or a remote process, sets the environment below, and runs::

    python -m runplz._bootstrap

`bootstrap` imports the user's job script by file path. It invokes the named
worker through `.local(*args, **kwargs)` when available, or directly when
the driver registered a plain module-level callable.

Environment contract — backends MUST set these:

===================  =====================================================
`RUNPLZ_SCRIPT`      absolute path to the user's script inside the container
`RUNPLZ_FUNCTION`    module-level name of the worker in that script
`RUNPLZ_OUT`         outputs directory; **user code reads this** and it is
                     documented in the README as public API
`RUNPLZ_SCRATCH`     optional fast local scratch directory provisioned when
                     ``@app.function(local_nvme_gb=...)`` is declared (#266)
`RUNPLZ_GPU`         allocated GPU tier/model (e.g. ``A100``, ``L4``, ``T4``),
                     populated from the backend or probed via ``nvidia-smi`` (#272)
`RUNPLZ_GPU_VRAM_GB` total VRAM in GB of the allocated GPU when available (#272)
`RUNPLZ_ATTEMPT`     1-based attempt number across ``Retries(...)`` (#274)
`RUNPLZ_MAX_ATTEMPTS` total attempts configured for this invocation (#274)
`RUNPLZ_PREV_FAILURE` failure class of the previous attempt (``preempted``,
                     ``oom``, ``timeout``, ``error``) when ``attempt > 1`` (#274)
`RUNPLZ_CHECKPOINT_DIR` persistent checkpoint directory synced to/from
                     ``Retries(checkpoint_uri=...)`` across retries (#274)
`RUNPLZ_ARGS`        JSON list of positional args (optional, default `[]`)
`RUNPLZ_KWARGS`      JSON dict of keyword args (optional, default `{}`)
`RUNPLZ_PRECONDITIONS` optional JSON resource checks before job import
===================  =====================================================

The driver and worker can run different versions. The worker image or
staged project must supply runplz. Backends keep invoking the compatible
module path `python -m runplz._bootstrap` and existing environment variable
names remain stable across versions.

Import semantics: the script is loaded by path under the module name
`_runplz_user_job`, so it does not need to be installed or importable as a
package. Two directories are importable from it:

- the **repo root**, because `sys.path[0]` is the process CWD and runplz
  runs from the staged repo. This is first, so it wins on a name clash.
- the **script's own directory**, appended at dispatch (see
  `_add_script_dir_to_path`), so a job laid out as a directory of modules
  can import its siblings.

Note this is *not* what plain `python path/to/job.py` does: that puts the
script's directory first and does not put the repo root on the path at all.
The order here is deliberate — see `_add_script_dir_to_path` for why.
"""

__all__ = ["main"]


import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from runplz.app import invoke_sync
from runplz.hardware import cuda_model as _normalize_gpu_name
from runplz.preconditions import evaluate_preconditions

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX
    _resource = None


def _add_script_dir_to_path(script_path: str) -> None:
    """Let a job script import modules sitting next to it.

    The script is loaded by path, which puts nothing on `sys.path`, so
    `sys.path[0]` stays the process CWD -- the repo root. A job could import
    from the repo root but not from its own directory, so a job laid out as a
    directory of modules (a trainer plus `data.py`, `model.py` beside it)
    failed on dispatch. Issue #89.

    Appended, not inserted, and this is the whole design:

    * Plain `python jobs/train.py` puts the script's directory at
      `sys.path[0]` and does *not* have the repo root on the path at all --
      the exact opposite of what runplz does. Adopting Python's order would
      break every job that imports from the repo root today, which is the
      working behavior and the one that matches what runplz stages.
    * Appending is a strict superset: nothing that resolves today changes,
      and siblings newly resolve.
    * Landing after the stdlib and site-packages means a `jobs/types.py`
      does not shadow the stdlib for the rest of the run. Plain Python would
      let it. The cost is that a sibling whose name collides with a stdlib
      module stays unimportable -- a deliberate trade.
    """
    script_dir = str(Path(script_path).resolve().parent)
    if script_dir not in sys.path:
        sys.path.append(script_dir)


def _populate_gpu_env(report=None) -> None:
    """Expose ``RUNPLZ_GPU`` and ``RUNPLZ_GPU_VRAM_GB`` in the worker env (#272).

    Uses ``os.environ.setdefault`` so an explicit value provided by the backend
    is preserved, while still filling in whichever field is missing via a
    best-effort ``nvidia-smi`` probe across all backends.
    """
    if os.environ.get("RUNPLZ_GPU") and os.environ.get("RUNPLZ_GPU_VRAM_GB"):
        return
    if report is not None:
        for card in report["devices"]:
            if card["runtime"] == "cuda" and card["memory_gb"]:
                os.environ.setdefault("RUNPLZ_GPU", _normalize_gpu_name(card["name"]))
                gib = round(card["memory_gb"] * 1e9 / 2**30, 1)
                os.environ.setdefault("RUNPLZ_GPU_VRAM_GB", f"{gib:g}")
                return
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if res.returncode != 0:
        return
    for raw_line in (res.stdout or "").splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        raw_name, raw_mib = (part.strip() for part in line.split(",", 1))
        if raw_name:
            os.environ.setdefault("RUNPLZ_GPU", _normalize_gpu_name(raw_name))
        try:
            vram_gb = round(float(raw_mib) / 1024.0, 1)
            if vram_gb > 0:
                os.environ.setdefault("RUNPLZ_GPU_VRAM_GB", f"{vram_gb:g}")
        except ValueError:
            pass
        break


def _gpu_sizes_mib() -> list[int]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return [int(n) for n in result.stdout.splitlines() if n.strip()]


def _check_preconditions(preconditions: dict, sizes: list[int] | None = None) -> None:
    observed: dict[str, float | None] = {}
    for key, path in (("shm_gb", "/dev/shm"), ("disk_free_gb", "~")):
        if key in preconditions:
            try:
                observed[key] = shutil.disk_usage(Path(path).expanduser()).free / 2**30
            except (OSError, RuntimeError):
                observed[key] = None
    if "gpu_count" in preconditions or "gpu_memory_gb" in preconditions:
        if sizes is None:
            try:
                sizes = _gpu_sizes_mib()
            except FileNotFoundError:
                sizes = []
            except (OSError, subprocess.SubprocessError, ValueError):
                pass  # Unknown readings warn below.
        if sizes is not None:
            observed["gpu_count"] = len(sizes)
            observed["gpu_memory_gb"] = min(sizes, default=0) / 1024
    evaluate_preconditions("worker", preconditions, observed)


def _verify_gpu_memory(minimum_gb: float, count: int) -> list[int]:
    """Validate each assigned device before importing the job. GB are decimal."""
    try:
        sizes = _gpu_sizes_mib()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Cannot verify min_gpu_memory on this worker") from exc
    if len(sizes) < count or any(mib * 2**20 < minimum_gb * 10**9 for mib in sizes):
        raise RuntimeError(
            f"Expected at least {count} GPU(s) with min_gpu_memory={minimum_gb} GB "
            f"per GPU. Observed MiB per visible device: {sizes}"
        )
    return sizes


def main():
    sizes = None
    if os.environ.get("RUNPLZ_MIN_GPU_MEMORY_GB"):
        sizes = _verify_gpu_memory(
            float(os.environ["RUNPLZ_MIN_GPU_MEMORY_GB"]),
            int(os.environ.get("RUNPLZ_MIN_GPUS", "1")),
        )
    if raw_conditions := os.environ.get("RUNPLZ_PRECONDITIONS"):
        _check_preconditions(json.loads(raw_conditions), sizes)
    raw_profiles = os.environ.get("RUNPLZ_STORAGE_PROFILES")
    if raw_profiles:
        from runplz.storage.runtime import rehydrate_runtime_profiles

        rehydrate_runtime_profiles(raw_profiles)

    script_path = os.environ["RUNPLZ_SCRIPT"]
    function_name = os.environ["RUNPLZ_FUNCTION"]
    raw_args = json.loads(os.environ.get("RUNPLZ_ARGS", "[]"))
    raw_kwargs = json.loads(os.environ.get("RUNPLZ_KWARGS", "{}"))
    from runplz.storage.runtime import decode_rpc_value

    args = decode_rpc_value(raw_args)
    kwargs = decode_rpc_value(raw_kwargs)

    script_path = str(Path(script_path).resolve())
    _add_script_dir_to_path(script_path)
    spec = importlib.util.spec_from_file_location("_runplz_user_job", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load user job from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_runplz_user_job"] = module
    spec.loader.exec_module(module)

    fn = getattr(module, function_name, None)
    if fn is None:
        raise RuntimeError(f"Function {function_name!r} not found in {script_path}")

    raw_volumes = os.environ.get("RUNPLZ_VOLUMES")
    stage_ctx = None
    if raw_volumes:
        from runplz.storage.volumes import (
            ResolvedVolume,
            StageContext,
            publish_volumes_after_run,
            stage_into_container_paths,
        )

        resolved = [ResolvedVolume.from_dict(item) for item in json.loads(raw_volumes)]
        cache = os.environ.get("RUNPLZ_INPUT_CACHE")
        if cache:
            from runplz.metrics import write_metadata

            counts = {"hits": 0, "misses": 0}
            publish_targets = stage_into_container_paths(resolved, cache_dir=cache, counts=counts)
            path = Path(os.environ["RUNPLZ_OUT"]) / ".runplz/cache.json"
            write_metadata(path, json.dumps(counts))
        else:
            publish_targets = stage_into_container_paths(resolved)
        stage_ctx = StageContext(
            run_id=os.environ.get("RUNPLZ_RUN_ID", "bootstrap"),
            publish_targets=publish_targets,
        )

    raw_outputs = os.environ.get("RUNPLZ_OUTPUTS")
    output_dests = None
    if raw_outputs:
        from runplz.storage.publication import OutputDestination

        output_dests = [OutputDestination.from_dict(item) for item in json.loads(raw_outputs)]

    raw_scratch = os.environ.get("RUNPLZ_SCRATCH", "").strip()
    if raw_scratch:
        Path(raw_scratch).mkdir(parents=True, exist_ok=True)

    probe_nvidia = os.environ.get("RUNPLZ_ACCELERATOR_RUNTIME", "cuda") == "cuda"
    hardware_report = None
    perf_id = os.environ.get("RUNPLZ_PERFORMANCE_ID")
    runtime = os.environ.get("RUNPLZ_ACCELERATOR_RUNTIME")
    if perf_id or runtime:
        from runplz.hardware import discover

        hardware_report = discover(runtime=runtime)
    if probe_nvidia:
        _populate_gpu_env(hardware_report)

    os.environ.setdefault("RUNPLZ_ATTEMPT", "1")
    os.environ.setdefault("RUNPLZ_MAX_ATTEMPTS", "1")

    raw_out_for_sync = os.environ.get("RUNPLZ_OUT")
    sync_out_path = Path(raw_out_for_sync) if raw_out_for_sync else Path("/out")
    active_syncers: list[object] = []

    raw_ckpt_dir = os.environ.get("RUNPLZ_CHECKPOINT_DIR", "").strip()
    raw_ckpt_ref = os.environ.get("RUNPLZ_CHECKPOINT_REF", "").strip()
    raw_ckpt_uri = os.environ.get("RUNPLZ_CHECKPOINT_URI", "").strip()
    if raw_ckpt_ref or raw_ckpt_uri:
        from runplz.storage.runtime import PeriodicDirSyncer
        from runplz.storage.types import StorageRef

        ckpt_target: object = (
            StorageRef.from_dict(json.loads(raw_ckpt_ref)) if raw_ckpt_ref else raw_ckpt_uri
        )
        if raw_ckpt_dir:
            ckpt_dir = Path(raw_ckpt_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Never overlay another invocation's checkpoints, even on a reused mount.
            ckpt_dir = sync_out_path / "checkpoints"
            try:
                ckpt_dir.mkdir(parents=True)
            except FileExistsError:
                ckpt_dir = Path(tempfile.mkdtemp(prefix="checkpoints-", dir=sync_out_path))
        ckpt_interval = float(os.environ.get("RUNPLZ_CHECKPOINT_INTERVAL", "300") or 0)
        ckpt_syncer = PeriodicDirSyncer(
            ckpt_dir,
            ckpt_target,
            interval_s=ckpt_interval,
            label="checkpoint",
        )
        # A partial restore must never become the next successful checkpoint.
        restored = ckpt_syncer.restore()
        if restored:
            print(f"[runplz] restored {restored} checkpoint file(s) into {ckpt_dir}", flush=True)
        os.environ["RUNPLZ_CHECKPOINT_DIR"] = str(ckpt_dir)
        ckpt_syncer.start()
        active_syncers.append(ckpt_syncer)

    raw_sync_ref = os.environ.get("RUNPLZ_SYNC_OUTPUTS_REF", "").strip()
    raw_sync_uri = os.environ.get("RUNPLZ_SYNC_OUTPUTS_URI", "").strip()
    if raw_sync_ref or raw_sync_uri:
        from runplz.storage.runtime import PeriodicDirSyncer
        from runplz.storage.types import StorageRef

        sync_target: object = (
            StorageRef.from_dict(json.loads(raw_sync_ref)) if raw_sync_ref else raw_sync_uri
        )
        sync_interval = float(os.environ.get("RUNPLZ_SYNC_OUTPUTS_INTERVAL", "300") or 0)
        raw_patterns = os.environ.get("RUNPLZ_SYNC_OUTPUTS_PATTERNS", "").strip()
        patterns = tuple(json.loads(raw_patterns)) if raw_patterns else ()
        sync_out_path.mkdir(parents=True, exist_ok=True)
        out_syncer = PeriodicDirSyncer(
            sync_out_path,
            sync_target,
            interval_s=sync_interval,
            include=patterns,
            label="outputs",
        )
        out_syncer.start()
        active_syncers.append(out_syncer)

    prev_sigterm = None
    installed_sigterm = False
    if active_syncers and threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _flush_on_sigterm(signum, frame):
            for syncer in active_syncers:
                getattr(syncer, "flush")()
            if callable(prev_sigterm):
                prev_sigterm(signum, frame)
            else:
                raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, _flush_on_sigterm)
        installed_sigterm = True

    user_exc: BaseException | None = None
    started_mono = time.monotonic()
    ru_self_before = _resource.getrusage(_resource.RUSAGE_SELF) if _resource is not None else None
    ru_child_before = (
        _resource.getrusage(_resource.RUSAGE_CHILDREN) if _resource is not None else None
    )
    callable_seconds = None
    try:
        # Registration may happen only in the driver. Resolve the entry point
        # before invoking it so a worker exception never triggers a second call.
        local = getattr(fn, "local", None)
        call_fn = local if callable(local) else fn
        if not callable(call_fn):
            raise TypeError(f"Worker {function_name!r} in {script_path} is not callable")
        call_start = time.monotonic() if perf_id else None
        result = invoke_sync(call_fn, *args, **kwargs)
        if call_start is not None:
            callable_seconds = time.monotonic() - call_start
        if result is not None:
            # Emit a sentinel for CLI consumers, but keep stdout human-readable.
            print(f"[runplz] result: {result!r}")
        raw_out_dir = os.environ.get("RUNPLZ_OUT")
        out_path = Path(raw_out_dir) if raw_out_dir else Path("/out")
        if raw_out_dir or out_path.is_dir():
            from runplz.storage.runtime import write_rpc_result

            write_rpc_result(out_path, result)
    except BaseException as exc:
        user_exc = exc
        raise
    finally:
        if installed_sigterm and prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (OSError, ValueError):
                pass
        for syncer in active_syncers:
            getattr(syncer, "stop")()

        if not raw_ckpt_dir:
            os.environ.pop("RUNPLZ_CHECKPOINT_DIR", None)

        # Record worker resource telemetry before output publication so direct
        # outputs and metadata-only syncs both carry .runplz/metrics.json (#259).
        try:
            raw_out_dir = os.environ.get("RUNPLZ_OUT")
            metrics_out = Path(raw_out_dir) if raw_out_dir else Path("/out")
            if raw_out_dir or metrics_out.is_dir():
                from runplz.metrics import (
                    probe_gpu_peak_vram_mb,
                    rusage_maxrss_to_mb,
                    write_run_metrics,
                )

                elapsed_s = round(max(0.0, time.monotonic() - started_mono), 3)
                metrics_payload: dict[str, object] = {
                    "elapsed_seconds": elapsed_s,
                    "backend_state": "succeeded" if user_exc is None else "failed",
                    "exit_code": 0 if user_exc is None else 1,
                }
                if hardware_report is not None:
                    metrics_payload["hardware"] = hardware_report
                if perf_id and user_exc is None:
                    metrics_payload.update(
                        performance_id=perf_id, callable_seconds=callable_seconds
                    )
                if _resource is not None:
                    ru_self_after = _resource.getrusage(_resource.RUSAGE_SELF)
                    ru_child_after = _resource.getrusage(_resource.RUSAGE_CHILDREN)
                    peak_raw = max(ru_self_after.ru_maxrss, ru_child_after.ru_maxrss)
                    metrics_payload["max_rss_mb"] = rusage_maxrss_to_mb(peak_raw)
                    if ru_self_before is not None and ru_child_before is not None:
                        cpu_user = max(
                            0.0,
                            (ru_self_after.ru_utime - ru_self_before.ru_utime)
                            + (ru_child_after.ru_utime - ru_child_before.ru_utime),
                        )
                        cpu_sys = max(
                            0.0,
                            (ru_self_after.ru_stime - ru_self_before.ru_stime)
                            + (ru_child_after.ru_stime - ru_child_before.ru_stime),
                        )
                        metrics_payload["cpu_user_seconds"] = round(cpu_user, 3)
                        metrics_payload["cpu_system_seconds"] = round(cpu_sys, 3)
                        metrics_payload["cpu_total_seconds"] = round(cpu_user + cpu_sys, 3)
                peak_vram = probe_gpu_peak_vram_mb() if probe_nvidia else None
                if peak_vram is not None:
                    metrics_payload["peak_vram_mb"] = peak_vram
                write_run_metrics(metrics_out, metrics_payload)
        except Exception as metrics_exc:
            print(
                f"[runplz] failed to write worker metrics: {metrics_exc}",
                file=sys.stderr,
                flush=True,
            )

        delivery_exc: Exception | None = None
        if stage_ctx is not None and stage_ctx.publish_targets:
            try:
                publish_volumes_after_run(stage_ctx)
            except Exception as pub_exc:
                if user_exc is None:
                    delivery_exc = pub_exc
                else:
                    print(
                        f"[runplz] volume publish also failed after job error: {pub_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
        if output_dests:
            from runplz.storage.publication import (
                PUBLICATION_RECEIPT_RELPATH,
                publish_outputs,
                write_publication_receipt,
            )

            out_dir = Path(os.environ.get("RUNPLZ_OUT", "/out"))
            out_dir.mkdir(parents=True, exist_ok=True)
            receipt_path = out_dir / PUBLICATION_RECEIPT_RELPATH
            try:
                receipt = publish_outputs(
                    out_dir,
                    output_dests,
                    run_id=os.environ.get("RUNPLZ_RUN_ID") or None,
                    # A disconnected client can locate the committed manifest
                    # from the launch ID even after a worker self-deletes.
                    attempt_id="detached" if os.environ.get("RUNPLZ_DETACHED") == "1" else None,
                    compute_status="succeeded" if user_exc is None else "failed",
                    compute_exit_code=0 if user_exc is None else 1,
                )
                write_publication_receipt(receipt_path, receipt)
                if user_exc is None and not receipt.delivery_ok:
                    failed = [
                        f"{d.name} ({d.status}: {d.error or 'failed'})"
                        for d in receipt.destinations
                        if d.required and d.status != "published"
                    ]
                    if delivery_exc is None:
                        delivery_exc = RuntimeError(
                            "Direct output publication failed for required destination(s): "
                            + "; ".join(failed)
                        )
            except Exception as out_exc:
                if user_exc is None:
                    if delivery_exc is None:
                        delivery_exc = out_exc
                else:
                    print(
                        f"[runplz] output publication also failed after job error: {out_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
        if delivery_exc is not None and user_exc is None:
            raise delivery_exc


if __name__ == "__main__":
    main()
