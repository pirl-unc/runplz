# runplz

[![PyPI](https://img.shields.io/pypi/v/runplz.svg)](https://pypi.org/project/runplz/)

Tiny Modal-shaped job harness — one Python decoration, nine backends (`local`, `brev`, `ssh`, `gcp`, `aws`, `modal`, `colab`, `cloudflare`, `slurm`).

## Smallest working example

Install runplz with `python -m pip install runplz` and start Docker. Save
the following file as `jobs/train.py` in a new directory. A single registered
function automatically becomes the CLI entrypoint.

```python
# jobs/train.py
from runplz import App, Image

app = App("my-job")
image = Image.from_registry("python:3.12-slim").pip_install("runplz")

@app.function(image=image)
def train(steps: int = 100):
    return {"steps": steps}
```

```bash
runplz local jobs/train.py --steps 250
```

Look for `[runplz] result: {'steps': 250}` in the output. The driver and the
worker each need runplz. The image installs it explicitly so the example works
outside this checkout. Add `.pip_install_local_dir(".")` only if your project
has Python packaging metadata.

## Constraints, outputs, and return values

Declare minimums with `min_cpu`, `min_memory`, `min_gpu_memory`, `min_gpus`, `min_disk` and `local_nvme_gb`.
Attached jobs normally collect files from `$RUNPLZ_OUT` under `./out/`.
Use [output destinations](docs/storage.md#outputs--runplz_out) for direct publication.

| Attached call | How to read the result |
| --- | --- |
| `value = fn.remote(x)` | Returns the worker value for supported serializable results. |
| `shards = fn.map(inputs)` | Returns ordered `ShardResult` objects. Read `shard.value` and `shard.outputs_dir`. |
| `future = fn.spawn(x)` | Returns a `RemoteFuture`. Use `future.get()` or `runplz.gather(...)`. |

Detached jobs return a submission receipt. Use `runplz.reattach("out")`
with the actual output directory to get a `DetachedRun` handle.
For large or nonserializable results, write files to `$RUNPLZ_OUT`.

```python
# jobs/train.py
import os
from pathlib import Path
from runplz import App, Image

app = App("my-job")

image = (
    Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime")
    .pip_install("runplz", "pandas>=2.0", "scikit-learn")
)

@app.function(image=image, min_gpu_memory=24, min_cpu=4, min_memory=16)
def train(steps: int = 1000):
    out = Path(os.environ["RUNPLZ_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.txt").write_text(f"trained {steps} steps\n")
    return {"steps": steps, "status": "ok"}
```

```bash
runplz brev jobs/train.py --steps=5000
```

Your repository is staged to `/workspace` (minus `.env`, private keys, `.git`, and caches — see [`docs/storage.md`](docs/storage.md)), so relative paths like `data/train.csv` work just like they do locally.

## Multi-step drivers, parallel fan-out, and retries

Add one `@app.local_entrypoint()` when you need multiple stages, concurrent waves, or post-processing:

```python
import runplz
from runplz import App, Image, Retries

app = App("pipeline")
image = Image.from_registry("python:3.12-slim").pip_install("runplz")

@app.function(
    image=image,
    gpu="L4",
    min_memory=32,
    retries=Retries(2, memory_multiplier=2.0, max_memory=128),
)
def train_fold(fold: int):
    return {"fold": fold, "loss": 0.12}

@app.function(image=image, min_cpu=4)
def summarize(fold_results: list[dict]):
    return {"n_folds": len(fold_results)}

@app.local_entrypoint()
def main(folds: int = 4):
    # Homogeneous parallel fan-out:
    shards = train_fold.map(range(folds), max_concurrency=4)
    # Or heterogeneous non-blocking waves with .spawn() + runplz.gather():
    # fut_a, fut_b = stage_a.spawn(), stage_b.spawn()
    # res_a, res_b = runplz.gather(fut_a, fut_b)
    print(summarize.remote([s.value for s in shards]))
```

Use synchronous module-level workers. Wrap async work in a synchronous
function and consume generators there. Keep the original worker name bound
in its defining module. The CLI also requires a synchronous driver.

- `fn.map(*iterables)` / `fn.starmap(items)` run calls concurrently. Use each result's `outputs_dir` for the actual path, especially on repeat runs and in VM pools.
- `fn.local(*args, **kwargs)` — run in-process with no container or remote dispatch (great for `pytest`).
- `fn.with_options(...)` — return a non-mutating clone with overridden resources, retries, or `backend_config`.

You can also register a plain function from a separate module in your driver
with `work = app.function(image=image)(workers.summarize)`. Call
`work.remote(...)` as usual. Define `summarize` at module level in `workers.py`
so the worker can load it by name. With runplz 5.29.2 or later **on the worker**,
`workers.py` can omit the runplz import and App setup.

For attached Docker jobs on GCP, AWS or Brev VMs, use
`with app.reuse_workers(max_workers=2, calls_per_worker=8):`
around a map to run up to 16 concurrent shards on two VMs.
See [VM sizing and cleanup](docs/reuse-and-retention.md#run-multiple-shards-per-vm).

## CLI cheat sheet

Use `runplz --help` for commands and `runplz local jobs/train.py --help`
for job arguments. The latter imports the script without dispatching work.
Keep driver logic inside an entrypoint or a main guard.

If a parameter such as `stage` also names a run option, use `--` to separate
them. For a job accepting `stage`, `runplz local job.py --stage batch -- --stage train`
sets the monitoring label to `batch` and passes `stage="train"` to the job.
Use `--gpu none` to clear model, memory and multi-GPU requirements.

```bash
# Run a script on any backend (optional --gpu A100,L4,T4 overrides GPU fallback)
runplz local      jobs/train.py [--no-build]
runplz brev       jobs/train.py [--instance my-box]
runplz ssh        jobs/train.py --host gpu.example.com
runplz gcp        jobs/train.py [--detach] [--gpu A100,L4,T4]
runplz aws        jobs/train.py [--gpu A100,L4,T4]
runplz modal      jobs/train.py [--detach] [--gpu A100,L4,T4]
runplz colab      jobs/train.py [--detach] [--gpu A100,L4,T4]
runplz cloudflare jobs/train.py [--detach]
runplz slurm      jobs/train.py [--host login.cluster.edu] [--detach]

# Preview a job, diagnose setup, and follow a group of calls
runplz plan gcp jobs/train.py --duration-seconds 300 900 --prices rates.json --json
runplz plan modal jobs/train.py --duration-seconds 60 120 --n-shards 50 --max-concurrency 8 --json
runplz doctor [--project PROJECT --network VPC]
runplz gcp jobs/train.py --group experiment-17 --stage train
runplz group experiment-17 --watch 5 --html timeline.html

# Inspect, follow, stop, or collect runs
runplz ps [backend]                # list active runplz jobs
runplz status [--outputs-dir out]  # state, last event, peak RSS/VRAM/walltime metrics
runplz tail   [-f] [-n 120]        # stream remote driver log
runplz kill   [--timeout 60]       # SIGTERM -> SIGKILL the run's full process tree
runplz collect [--outputs-dir out] # fetch artifacts from detached runs
```

Or bind programmatically from a notebook, REPL, or `if __name__ == "__main__":` block:

```python
app.bind("local")                         # or "brev", "modal", "gcp", "aws", "slurm", ...
app.bind("ssh", host="gpu.example.com")
result = train.remote(steps=5000)
```

To choose a backend in a driver, use [backend discovery](docs/backends.md#choosing-a-backend).
The default check stays offline. Limit the candidates to backends your app supports.

```python
import runplz

print(runplz.detect_backends()["modal"])
backend = runplz.resolve_backend("auto", prefer=("modal", "slurm", "local"))
app.bind(backend)
```

## Image DSL

Declared once, translated per backend:

```python
image = (
    Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime")
    .apt_install("bzip2", "rsync")
    .pip_install("pandas>=2.0", index_url="https://...")
    .pip_install_local_dir(".", editable=True)
    .run_commands("echo ready")
)
# Or bring your own Dockerfile (Docker-capable backends + Modal):
image = Image.from_dockerfile("Dockerfile")
```

## Object storage & fast local scratch

Use `runplz.storage` (`ref`, `volume`, `output`, `profile`) for S3, Cloudflare R2, Backblaze B2, GCS, HTTPS, cluster filesystems, and SSH storage — with automatic redacted credential forwarding (never baked into images) and optional fast local scratch via `local_nvme_gb`:

```python
from runplz import App, Image, storage

app = App("io-heavy")

@app.function(
    image=Image.from_registry("python:3.12-slim").pip_install("runplz"),
    local_nvme_gb=375,  # GCP Local SSD / Slurm $SLURM_TMPDIR / AWS NVMe -> $RUNPLZ_SCRATCH
    volumes={"/data": storage.volume("r2://my-bucket/inputs", access="ro")},
    outputs=storage.output("r2://my-bucket/out"),
)
def run_job():
    ...
```

## Experiment archives on Google Cloud Storage

Install `runplz[experiments]` on the driver and authenticate `gcloud`. Use an
existing, dedicated bucket. Publishing writes `EXPERIMENT.yaml` alongside the
artifacts in a UTC folder such as `2026-01-01-03h04m05s-baseline/`. You can
publish outputs from any backend.

```bash
runplz experiments publish out/artifacts --bucket gs://my-archive --name baseline
runplz experiments reindex --bucket gs://my-archive --region US-EAST1
```

The equivalent Python calls are `publish_experiment("out/artifacts",
bucket="gs://my-archive", name="baseline")` and
`reindex_experiments_bucket("gs://my-archive", region="US-EAST1")` from
`runplz.experiments`. Publication verifies object names and byte counts, then
rebuilds `INDEX.yaml`, `MANIFEST.tsv` and `README.md`. Reindex separately after
editing catalog notes or adding reusable data under `shared/<asset>/` with
an optional `ASSET.yaml`. The region labels the index and defaults to the
previous value or `US-EAST1`.

To publish automatically, give your App a dedicated artifact directory
relative to the repository root. The CLI and `app.run_entrypoint()` wait for
spawned tasks and publish once after a successful attached driver run.
Direct calls to individual workers do not trigger the hook. For detached
runs, publish explicitly after collecting outputs.

```python
from runplz import App
from runplz.experiments import ExperimentArchive

app = App("baseline", experiment_archive=ExperimentArchive(
    bucket="gs://my-archive", directory="out/artifacts", metadata={"note": "First run"}
))
```

Use a fresh artifact directory containing only files you intend to share.
The upload skips symlinks, `.git`, `.runplz`, Python caches and `.DS_Store`.
An existing timestamped name is preserved. Publication refuses occupied
folders by default. To retry a partial upload, pass the full folder as
`--name` and use `--allow-overwrite` after checking the destination. Extra
remote files block the retry and are never deleted.

## Install

```bash
pip install runplz              # core + Modal SDK
pip install 'runplz[obstore]'   # optional Rust-accelerated S3/R2/GCS transfers
```

Backends shell out to standard vendor CLIs you already authenticate with (`docker`, `brev`, `ssh`/`rsync`, `gcloud`, `aws`, `modal`, `colab`, `wrangler`, `sbatch`/`squeue`/`sacct`).

## Documentation

- [**Worker reuse and intermediate cleanup**](docs/reuse-and-retention.md) covers VM pools, pre-staging verified inputs on idle GCE workers, retention classes and exact-version expiry.
- [**Discover hardware and estimate performance**](docs/hardware.md#discover-hardware-and-estimate-performance) covers `runplz hardware`, measurements from real jobs, throughput and candidate-specific cost estimates.
- [**Request accelerators by capability**](docs/hardware.md#request-accelerators-by-capability) covers device memory, runtimes, precision, CUDA compute capability and site-defined Slurm devices.
- [**Compare independent targets**](docs/planning.md#compare-independent-targets-for-one-function) shows how to schedule one function on different machines and backends with `with_options(...).for_backend(...)`.
- [**Placement**](docs/planning.md) covers candidate selection, worker lifetime and readiness.
- [**Pricing**](docs/pricing.md) covers rate files, durations and transfer budgets.
- [**Quotas**](docs/quotas.md) covers admission and shared reservations.
- [**Monitoring**](docs/monitoring.md) covers group timelines and telemetry.

- [**Backends & Config Reference**](docs/backends.md) — all 9 backends, `*Config` fields (`BrevConfig`, `SshConfig`, `GcpConfig`, `AwsConfig`, `ModalConfig`, `ColabConfig`, `CloudflareConfig`, `SlurmConfig`), per-function `backend_config`, `local_nvme_gb`, and detached runs.
- [**Storage, Volumes & Secrets**](docs/storage.md) — `runplz.storage` (`ref`, `volume`, `output`, `profile`), R2 / custom S3 `endpoint_url`, credential forwarding & Google ADC, transfer exclusions, and import rules.
- [**DAG Waves, Retries & Telemetry**](docs/dags-and-retries.md) — `.map()`, `.starmap()`, `.spawn()`, `gather()`, `Retries(...)` with OOM/timeout escalation, typed errors, receipt metrics, and preconditions.
- [**Architecture and public API**](docs/architecture.md) — public module surface, shared backend contracts, `runplz._bootstrap` wire format, process-tree `kill`, test tiers and [upgrading from 4.x to 5.0](docs/migration-5.md).

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
