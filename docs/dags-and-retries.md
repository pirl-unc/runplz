# DAG Waves, Retries, Telemetry & Preconditions

A submission captures its backend, repository, options and argument values.
Rebinding the app later affects future calls. For inspectable Python functions,
Runplz checks the whole batch against the function signature before preparing
a backend or starting any shard. Use string keys in all argument and result
dictionaries, including nested ones. This avoids losing distinct keys in JSON.

Local Docker jobs run the exact image ID returned by their build. A batch
shares that ID across shards. With `build=False` the tag must exist locally.
Runplz resolves the tag once and logs the selected ID before launch.

## Parallel fan-out: `.map()` and `.starmap()`

Fan out one function across many inputs concurrently, isolating each shard under `<outputs_dir>/shard-0000/`, `shard-0001/`, etc.:

```python
results = process_shard.map(
    items,
    max_concurrency=16,
    return_exceptions=False,     # True returns failed ShardResult(error=...) instead of raising MapError
    retries=2,
)
values = [r.value for r in results]
```

Backends run an automatic one-time `prepare_fanout()` hook before spawning worker threads (e.g. Slurm atomically pre-pulls the Apptainer `.sif` once with `flock`; Local/SSH Docker builds the image once).

## Heterogeneous concurrent waves: `.spawn()` and `runplz.gather()`

Launch distinct functions (e.g. GPU stages on a GPU partition/VM alongside CPU stages on CPU nodes) simultaneously and synchronize when the wave completes:

```python
import runplz

@app.local_entrypoint()
def main():
    f_gpu = gpu_stage.spawn("sample-1")
    f_cpu = cpu_stage.spawn("sample-1")
    gpu_out, cpu_out = runplz.gather(f_gpu, f_cpu)  # also accepts a list/generator of futures
    print(f_gpu.metrics_summary(), f_cpu.metrics_summary())
```

- Each `.spawn()` call receives its own isolated outputs subdirectory (`<outputs_dir>/spawn-<slug>-<id8>`, or custom relative `outputs_subdir=...`).
- `runplz.gather(...)` waits for all siblings before raising a task failure. If 1 future fails, `gather()` re-raises that exact exception; if 2+ fail, it raises `GatherError` (with `.futures` and `.failures`). Pass `return_exceptions=True` to collect exceptions alongside values.
- A queued cancellation counts as finished immediately. `gather(timeout=...)` uses one deadline for all siblings. At the deadline it raises `TimeoutError` if work is pending. Pending jobs continue running. Keep their futures to call `.get()` or `gather()` again. With `return_exceptions=True`, each cancelled position contains a `CancelledError`.
- `RemoteFuture` supports `.get(timeout=...)`, `.result(timeout=...)`, `.done()`, `.running()`, `.exception()`, `.cancel()`, `.cancelled()`, `.outputs_dir`, `.attempts`, `.metrics`, and `.metrics_summary()`.

## `Retries` and automatic OOM / timeout escalation

Pass a plain integer for simple retries (`retries=2`) or `Retries(...)` for exponential backoff and automatic resource escalation:

```python
from runplz import Retries

@app.function(
    image=image,
    min_memory=16,
    timeout=1800,
    retries=Retries(
        max_retries=3,
        delay=2.0,
        backoff=2.0,
        memory_multiplier=2.0,      # scales min_memory on host OutOfMemoryError (16 -> 32 -> 64 GB)
        max_memory=128,             # upper host-RAM cap in GB
        gpu_memory_multiplier=1.5,  # scales min_gpu_memory on GpuOutOfMemoryError (e.g. T4 -> L4 -> A100)
        max_gpu_memory=80,          # upper per-GPU VRAM cap in GB
        timeout_multiplier=1.5,     # scales timeout (+ max_runtime_seconds) on JobTimeoutError
        checkpoint_uri="r2://my-bucket/runs/exp1/ckpt",  # optional persistent checkpoint URI
        checkpoint_interval=300, # periodic sync interval in seconds (also flushes on SIGTERM/exit)
    ),
)
def heavy_stage(sample: str): ...
```

`retries=` works identically on `@app.function(...)`, `fn.with_options(retries=...)`, `fn.remote(..., retries=...)`, `fn.spawn(..., retries=...)`, `fn.map(..., retries=...)`, and `fn.starmap(..., retries=...)`.

### Checkpoint-aware retries (`RUNPLZ_ATTEMPT` + `checkpoint_uri`)

Every attempt injects retry metadata into the worker environment across all backends:
- `RUNPLZ_ATTEMPT` — 1-based attempt number (`1`, `2`, ...)
- `RUNPLZ_MAX_ATTEMPTS` — total configured attempts (`max_retries + 1`)
- `RUNPLZ_PREV_FAILURE` — previous attempt's failure class (`preempted`, `gpu_oom`, `oom`, `container_launch_failed`, `disk_full`, `timeout`, or `error`) when `attempt > 1`
- `RUNPLZ_CHECKPOINT_DIR` — worker directory synced to/from `Retries(checkpoint_uri=...)` (read this variable in the job)

When `checkpoint_uri` is set (`r2://`, `s3://`, `gs://`, `drive://`, `file://`, local path, or `storage.ref(...)`), `runplz` automatically forwards matching credentials/profiles, pre-stages existing checkpoints into `$RUNPLZ_CHECKPOINT_DIR` before your function starts, and syncs new/modified files back periodically, on `SIGTERM`, and on exit.

For `map` and `starmap`, each shard gets a stable directory such as
`<checkpoint_uri>/shard-0000/`, based on its zero-based index. Retries of
that shard reuse the same directory. Use a separate root for each independent
batch and preserve input order when resuming. A single `remote` or `spawn`
uses the configured root directly, even with zero retries.

Runplz starts each managed restore in a fresh directory. It uses
`$RUNPLZ_OUT/checkpoints` when available and a unique sibling on reuse.
If you set `checkpoint_dir`, dedicate it to one checkpoint source.
A restore error stops the attempt before user code or upload can run.
Sync rejects names that would change in storage, including trailing
whitespace and backslashes. Colab respects the configured Drive mount.

Each attached call owns its output while running and collecting its result.
Overlapping `remote()` calls use a fresh `concurrent-*` child when the root
is busy. The launcher prints that path. For `map`, `starmap` and `spawn`,
a reused path or a path nested inside another job gets a fresh directory
under the shared output root. Reservations live in `.runplz/shards`, so a
retry can archive its own files without moving another job.
Read `outputs_dir` on the shard or future for its actual location.

With local Docker and `outputs=`, each attempt publishes from a fresh
`/out` mount. Its files then move to the requested collection directory,
preserving unrelated files already there. Mount input volumes elsewhere.

Use a dedicated subdirectory for each spawned or mapped job. A retry
keeps the failed directory beside it with an `.attempt-N-<id>` suffix.
Allow disk space for those attempts. Dot paths and symlink aliases are
rejected before dispatch.

Checkpoint restore lists only descendants of the configured directory.
It checks all listing pages and destination names before downloading.
Unchanged files stay untouched on every flush, including the final one.
If the provider supports conditional writes, a concurrent update produces
a sync warning and the newer remote file stays in place. Final sync also
detects files replaced with the same size and modification time.

A retry never reduces a resource minimum. A cap at or below the current
request leaves that request unchanged. If local receipt persistence fails,
Runplz retries the atomic write once. If the backend succeeded but finalization
still fails, `runplz.errors.FinalizationError` reports the problem without
launching the job again, even with `on=(Exception,)`. If both steps fail,
the original job error controls retry behavior.

### Typed failure hierarchy

All backends classify failures into typed subclasses of `RuntimeError` (so default retries automatically catch them without duplicating per-backend logic):

- `JobFailureError` — base class carrying `.backend`, `.exit_code`, `.backend_state`, `.reason`.
- `GpuOutOfMemoryError` — subclass of `OutOfMemoryError` raised on CUDA/accelerator OOM (for example `torch.OutOfMemoryError: CUDA out of memory`). Escalates `min_gpu_memory` to the next eligible GPU VRAM tier without inflating host RAM.
- `OutOfMemoryError` — Slurm `OUT_OF_MEMORY` / exit 137, Docker/Modal/Colab/Cloudflare/SSH host OOM (exit 137 / OOM-killer). Escalates `min_memory` on retry (capped to the largest eligible GPU offering on GCE/EC2).
- `ContainerLaunchError` — confirmed non-transport container startup failure before user code starts (for example missing NVIDIA CDI/persistenced runtime socket). Retried with unchanged resources.
- `DiskFullError` — disk exhaustion (`ENOSPC`). Escalates `min_disk` / `local_nvme_gb` on retry.
- `JobTimeoutError` — Slurm `TIMEOUT` / `DEADLINE`, runtime cap, exit 124. Escalates `timeout` (and `max_runtime_seconds` when configured) on retry.
- `PreemptedError` — Slurm `PREEMPTED` / `NODE_FAIL`, GCP/AWS Spot instance reclamation. Retries cleanly without inflating resources.

## Per-call overrides with `Function.with_options(...)`

Runplz reserves the worker's script, function, arguments, output and
scratch paths, run ID, volumes, output destinations and storage profiles.
Supplying these fields in `env=` or `secrets=` raises `ValueError` before
launch. You can still configure options such as `RUNPLZ_TELEMETRY`.

Return a thread-safe, non-mutating clone of any decorated function with adjusted resources, retries, or `backend_config`:

```python
big_align = align.with_options(min_memory=128, backend_config={"slurm": {"partition": "bigmem"}})
big_align.remote("large-sample")
```

## Resource metrics telemetry

Every completed or failed run records resource metrics in `<outputs_dir>/.runplz/run.json` (combining in-container `rusage` + `nvidia-smi` telemetry from `bootstrap.py` with scheduler accounting such as multi-step Slurm `sacct` `MaxRSS` / `TotalCPU` / `ElapsedRaw`):
- CLI: `runplz status --outputs-dir <dir>` prints the metrics line (`wall=... | peak_rss=... | cpu=... | peak_vram=...`).
- Python: inspect `ShardResult.metrics` / `.metrics_summary()` from `.map()` or `RemoteFuture.metrics` / `.metrics_summary()` from `.spawn()`.

## Remote preconditions

Check the available resources before loading the job. Memory and disk
preconditions use GiB, and GPU memory is measured per device.

```python
@app.function(
    image=image,
    gpu="A100",
    min_gpus=8,
    preconditions={"shm_gb": 32, "disk_free_gb": 50, "gpu_count": 8, "gpu_memory_gb": 80},
)
def train(): ...
```

SSH, Brev, GCP and AWS probe the remote host before launch. Local Docker,
Modal, Cloudflare and Slurm check the assigned worker before importing
the job. They measure free space in the home filesystem and `/dev/shm`,
GPU count and the smallest GPU memory. A missing reading or a value below
the requested minimum produces a warning. A reading below half the minimum
raises `PreconditionFailed`. These worker checks require runplz 5.31.0 or
later in the launcher and the worker image.

Colab checks its runtime before bootstrap and fails on any measured
shortfall. Its disk check uses `/content` and its shared memory check
uses the size of `/dev/shm` when available.
