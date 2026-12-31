# Backends & Config Reference

Attach optional backend configs to `App(...)` — each defaults cleanly (except `GcpConfig` and `AwsConfig`, which require an explicit project/zone or region/key so `runplz` never provisions in the wrong account):

```python
from runplz import (
    App, AwsConfig, BrevConfig, CloudflareConfig,
    ColabConfig, GcpConfig, ModalConfig, SlurmConfig, SshConfig,
)

app = App(
    "my-job",
    brev_config=BrevConfig(on_finish="delete"),
    slurm_config=SlurmConfig(partition="general", gpu_partition="l40-gpu", gpu_qos="gpu_access"),
)
```

Override any backend config field per function via `backend_config={...}` or `fn.with_options(backend_config={...})`:

```python
@app.function(
    image=image,
    min_memory=256,
    backend_config={"slurm": {"partition": "bigmem"}, "gcp": {"spot": True}},
)
def big_stage(): ...
```

## Choosing a backend

```python
import runplz

for name, status in runplz.detect_backends().items():
    print(name, status.available, status.reason, status.source)

backend = runplz.resolve_backend(
    "auto", prefer=("modal", "slurm", "brev", "gcp", "aws", "local")
)
```

The example shows the default order. An explicit name such as
`resolve_backend("ssh")` wins. With `"auto"`, a nonblank `RUNPLZ_BACKEND`
other than `auto` wins even if absent from `prefer`. Both choices are checked
against the registry and returned without probing. Otherwise the first
available candidate in `prefer` wins. Invalid names and empty preferences
raise `ValueError`. If no candidate appears ready, `RuntimeError` lists the
reasons. Include `local` for a Docker fallback.

Each call checks current settings. The default probe reads local configuration
and checks for installed tools without executing commands or contacting providers.
Each `BackendAvailability` reports the signal used without exposing its value.

| Backend | Local evidence |
|---|---|
| Modal | Python SDK and both `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or a token pair in the selected profile in `~/.modal.toml` or `MODAL_CONFIG_PATH`. `MODAL_PROFILE` takes precedence over the active profile, then `default`. Partial environment pairs are rejected. |
| Slurm, local | `sbatch` or `docker`, respectively, on PATH. |
| Brev | `brev` with `BREV_API_KEY` or saved credentials. |
| GCP | `gcloud` with an active account and credentials database, an access token or a credential file override. |
| AWS | `aws` with environment keys or a selected profile configured for keys, SSO, an external credential process or a role with a source profile. |
| Cloudflare | `wrangler`, Docker, `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Include `cloudflare` in `prefer` to consider it. |
| SSH, Colab | Select these explicitly. Discovery cannot infer an SSH host and leaves the Colab OAuth keyring untouched. |

Brev, GCP and AWS also require `ssh` and `rsync`. Selection only returns a
name. Pass it to `app.bind` with any required host and provide the usual
`GcpConfig` or `AwsConfig` on your App. Restrict `prefer` to supported
targets and account for explicit overrides when deciding where to dispatch.

Both helpers accept `verify_network=True`. This runs a provider listing,
identity query, scheduler query or Docker daemon check with a five-second
timeout per locally available candidate. The resolver stops at the first
success. These commands may refresh provider caches. No job is launched.
Neither check guarantees job permissions, capacity or successful execution.

## Dispatch options

All nine backends support `outputs_dir`, `fn.plan()`, `fn.worker_plan()`
and [preconditions](dags-and-retries.md#remote-preconditions). Use
`fn.plan("modal", detach=True)` for an offline report. A blocked request
returns `ok=False` with the placement error in `worker.error`.
`fn.worker_plan()` raises on invalid placement. A valid plan cannot guarantee
capacity, credentials or a working runtime.

| Backend | Target or build option | Detached submission | Scoped worker reuse |
|---|---|---|---|
| Local | `build=False` reuses a tagged image | No | No |
| SSH | `host` required | No | No |
| Brev | Optional existing `instance` | No | New VMs |
| GCP | Project and zone | Yes, automatic deletion requires retained remote outputs or explicit discard | Yes |
| AWS | Region and key name | No | Yes |
| Modal | Managed container | Writable Modal Volume at `/out` | No |
| Cloudflare | Managed CPU container | Writable R2 bucket at `/out` | No |
| Colab | Managed runtime | Yes | No |
| Slurm | Optional login `host` | Yes | No |

Pass a boolean `detach` override only on supported backends. Omit it to
use the backend configuration. Detached Modal and Cloudflare runs require
one output mount without nested mounts under `/out`.

## Resource constraints across backends

Memory and disk requests must be finite and positive. GPU counts are
positive integers. Minimum requests round up when the provider requires
whole units, including Modal MiB, Brev vCPUs and VM boot disk GB.
Cloudflare checks pinned instance types against the requested resources.
An explicit Modal GPU count must meet `min_gpus`.
GCP and AWS check CPU, memory and GPU minima on machines in the catalog.
Custom machine types can require provider validation. A standalone
`GcpConfig(accelerator="nvidia-tesla-t4")` selects a compatible host and
attaches the GPU. For a bundled accelerator such as `nvidia-l4`, runplz
selects the corresponding machine family. An explicit machine with
built-in GPUs takes precedence over `accelerator`.

| Kwarg | `local` | `brev` | `gcp` / `aws` | `modal` | `slurm` | `ssh` | `colab` | `cloudflare` |
|---|---|---|---|---|---|---|---|---|
| `gpu` | — | `--gpu-name` (ordered fallback) | machine / accelerator (ordered fallback) | `gpu=` (native list fallback) | `--gres=gpu:...` + `gpu_partition` | spec warn | `--gpu` (fast 503 failover) | raises (CPU-only) |
| `min_gpus` | — | `--min-gpus` | multi-GPU shape | `:N` suffix | `--gres=gpu:...:N` | spec warn | raises if >1 | raises |
| `min_cpu` | — | `--min-vcpu` | shape filter | `cpu=` | `--cpus-per-task` | spec warn | — | shape (<=4 vCPU) |
| `min_memory` | — | `--min-ram` | shape filter | `memory=` (MiB) | `--mem=...M` | spec warn | `--high-mem` (>12 GB) | shape (<=12 GiB) |
| `min_gpu_memory` | — | `--min-vram` | VRAM shape filter | VRAM suffix / ladder | — | spec warn | VRAM ladder | raises |
| `min_disk` | — | `--min-disk` | boot / EBS GB | raises (use Volume) | — | — | raises | shape (<=20 GB) |
| `local_nvme_gb` | temp `/scratch` | NVMe / `/tmp` -> `/scratch` | GCP Local SSD / AWS NVMe -> `/scratch` | `/tmp/runplz-scratch` | `--tmp` or `--gres=tmp:` + `$SLURM_TMPDIR` -> `/scratch` | NVMe / `/tmp` -> `/scratch` | `/tmp/runplz-scratch` | disk check (<=20 GB) + `/tmp/runplz-scratch` |

**Ordered GPU fallback & worker hardware env vars:** pass an ordered list such as `gpu=["A100", "L4", "T4"]` (or CLI `--gpu A100,L4,T4`) to fail over immediately when the top tier hits deterministic capacity exhaustion (Colab HTTP 503 / `--high-mem` fallback, GCP `ZONE_RESOURCE_POOL_EXHAUSTED`, AWS `InsufficientInstanceCapacity`, Brev ranked search, Modal native fallback). Inside the worker, `runplz.bootstrap` exposes `$RUNPLZ_GPU` (e.g. `A100`, `L4`, `T4`) and `$RUNPLZ_GPU_VRAM_GB` across all backends via backend metadata or `nvidia-smi`.

Treat `min_gpu_memory` as GB **per GPU**. An ordered list keeps the relative order
of eligible models. For example, `gpu=["T4", "L4"], min_gpu_memory=24` excludes the
16 GB T4. A request for two GPUs still requires 24 GB on each. Known undersized
choices are excluded before allocation. For requests with this constraint, the
worker checks device count and memory with `nvidia-smi` before loading the job.
The check requires every visible card to meet the minimum in decimal GB. A
missing probe or insufficient memory fails the job. Unknown hardware and pinned
provider types can incur setup costs before this check.

Brev reserves one available type per preferred model up to
`instance_type_fallback_count`, then uses additional lower-cost types from the
earlier models. A cap of one or a pinned type gives one create option. Slurm
prints its single effective GRES request, using the first eligible preference
unless `SlurmConfig.gres` overrides it.

### Planning placement and worker lifetime

Use `train.worker_plan("gcp", worker_lifetime_seconds=1800)` or
`runplz plan gcp job.py --worker-lifetime-seconds 1800 --json` to inspect the
effective worker policy offline. The JSON adds `worker` alongside the transfer
plan. Use `--detach` to plan a detached submission. The placement list makes no
capacity reservation.

To require a provider deadline, use `app.bind("gcp", worker_lifetime_seconds=1800)`
or `runplz gcp --worker-lifetime-seconds 1800 job.py`. GCE installs this deadline
at creation, so setup consumes the budget even if the launcher disappears.
Normal completion and cancellation still trigger early cleanup. Attached
`max_runtime_seconds` stays a separate execution watchdog. On detached workers
the earlier of the requested bound and the configured runtime limit applies.
The plan reports the expiry action and storage consequences. A deadline can
interrupt an active transfer. With attached deletion the provider can remove
the boot disk before local retrieval, so allow time for setup and output sync.

Other backends and GCE `on_finish="leave"` reject a required worker lifetime
before provisioning. A Slurm allocation or Modal invocation can end on its own
timer. Neither guarantees deletion of a VM. Launcher-side monitoring on AWS,
Brev and SSH needs a live client. Local and user-owned machines keep their own
lifecycle.

`local_nvme_gb` exposes fast ephemeral scratch via `$RUNPLZ_SCRATCH` (automatically created by `runplz.bootstrap`). On GCP it attaches `ceil(local_nvme_gb / 375)` `--local-ssd=interface=NVME` partitions (snapped to valid GCE counts 1..8, 16, 24); on GCP/AWS/Brev/SSH `prepare_local_nvme_scratch()` formats/mounts unmounted local NVMe drives (RAID-0 when multiple + `mdadm`) at `/mnt/runplz-scratch` and bind-mounts `/scratch` into Docker containers.

## Checking a detached job

Use `runplz.reattach("out").poll()` to read the state, exit code and
diagnostics without printing the CLI report. Modal, Cloudflare, Colab
and Slurm use the same structured probes for `poll()` and `runplz status`.
Paths, job names and diagnostic text cannot determine job success.
`wait()` preserves reported exit codes when classifying failures.

A saved handle stays bound to the job you attached to. If the directory
now identifies a different job, attach again to operate on that job.
When an attached call reuses an output directory, previous receipts move
to `.runplz/history/<id>-<attempt>/.runplz/`. To recover a prior publication,
point `runplz collect --outputs-dir` at the enclosing `<id>-<attempt>`
directory. The original working files remain in place.

Local jobs record a provisional state before starting. If the final
receipt write fails, polling can still show the last known in-progress
state. Check the launcher error before deciding whether to retry.

For attached jobs, each dispatch merges worker metrics with scheduler
accounting written during that attempt. Reusing an output directory
does not carry over the previous attempt's exit code or resource peaks.
Local reattachment reports a failed launch even if the worker never
started and produced no exit code.

## `local`

Runs `docker build` + `docker run` on your machine, auto-detecting NVIDIA runtime via `docker info`. Pass `--no-build` (CLI) or `app.bind("local", build=False)` to reuse the last tagged image. Concurrent `.map()` / `.spawn()` calls share a per-`(repo, tag)` build lock.

## `BrevConfig`

Three instance paths:
1. **Omit `--instance` (ephemeral):** auto-names a box matching your constraints, creates it, runs, and deletes it on exit.
2. **`--instance my-box` (exists):** attaches (auto-starting if stopped).
3. **`--instance my-box` (missing):** fails fast (typo guard) unless `BrevConfig(auto_create_instances=True)`.

For a new box, runplz checks the Brev instance ID after creation, before
dispatch and before cleanup. Stop and delete requests use that ID. If a
create reports a name conflict or the ID cannot be confirmed, runplz
refuses to use or clean up the box by name. Check `brev ls --json` and
billing before retrying. A lost response can leave a running instance.

| Field | Default | Notes |
|---|---|---|
| `auto_create_instances` | `False` | Opt in to auto-creating missing named instances |
| `instance_type` | `None` | Pin an exact Brev instance type string |
| `mode` | `"container"` | `"container"` (default, inline DSL ops, no DinD) or `"vm"` (full VM + Docker) |
| `use_docker` | `True` | VM mode only; `False` installs a native venv |
| `on_finish` | `"stop"` | `"stop"`, `"delete"`, or `"leave"` |
| `max_runtime_seconds` | `None` | Wall-clock kill-switch (`SIGTERM` -> `SIGKILL`) |
| `max_inactivity_seconds` | `None` | Application-silence watchdog (`inactivity_action="diagnose"` or `"terminate"`) |
| `ssh_ready_wait_seconds` | `1800` | Wait budget for newly provisioned boxes |
| `instance_type_fallback_count` | `3` | Ranked fallback candidates passed to `brev create` |
| `exclude_providers` | `("oci",)` | Provider prefixes excluded from `brev search` auto-pick |

## `SshConfig`

Requires `--host <target>` (or `app.bind("ssh", host=...)`). User-owned box — `on_finish` is pinned to `"leave"`. Probes hardware before launch and warns on spec mismatches. Supports `user`, `port`, `ssh_key_path`, `use_docker=True`, `max_runtime_seconds`, `max_inactivity_seconds`, `inactivity_action`, `ssh_ready_wait_seconds`.

SSH Docker jobs launch the image ID recorded by their build. All shards
of one `.map()` or `.starmap()` share a single build, even when other jobs
build images on the same host. If you call the SSH driver directly, pass
the entire result of `prepare_fanout()` to `run()` as keyword arguments.
Setting `skip_image_build=True` alone cannot identify the prepared image.

On SSH and cloud VMs running Docker, `Image.from_registry(...)` jobs start in
`/workspace`. Runplz mounts the repository uploaded for that run there, so
the worker script and relative paths are available even when you install all
dependencies from a package index. With `pip_install_local_dir()`, the worker
uses the copy built into the image. With `Image.from_dockerfile(...)`, your
Dockerfile sets the working directory and must place the worker script under
`/workspace` at its repository-relative path.

## `GcpConfig`

Use `no_address=True` for an internal-only VM. By default SSH and rsync use an IAP tunnel.
The caller needs [IAP access and a firewall rule for SSH](https://cloud.google.com/iap/docs/using-tcp-forwarding).
Set `iap_tunnel=False` to use the VM's internal IP from a connected network.
The first connection runs a bounded `gcloud compute ssh --command=true` to register the
selected key, then resolves the SSH identity for subsequent connections.
Concurrent launches in one Python process serialize each gcloud SSH setup command,
including identity lookup and external-IP `config-ssh`. They retry OS Login concurrent
mutation errors and release the lock during backoff. VM provisioning, job execution
and file transfers can proceed in parallel. Separate controller processes do not
share the lock. Runplz dry runs do not contact Google Cloud.

| Field | Default | Notes |
|---|---|---|
| `project`, `zone` | **required** | Explicit to prevent billing the wrong project |
| `machine_type`, `accelerator` | derived | Override shape table |
| `capacity_wait_seconds` | `0` | Optional deadline in seconds for retrying confirmed stockouts |
| `fallback_zones` | `()` | Additional distinct zones in the same region, in preference order |
| `image_family`, `image_project` | `None` (auto-selected) | `ubuntu-2404-lts-amd64` (`ubuntu-os-cloud`) for CPU; R580/R595 GPU image when GPUs are requested |
| `minimum_driver_major` | None | NVIDIA branch floor for all GPU placements. See [image selection](planning.md#require-an-nvidia-driver-branch). |
| `boot_disk_gb`, `boot_disk_type` | `Function.min_disk` | Persistent boot disk |
| `network`, `subnet` | default VPC | Pinned, never created |
| `no_address` | `False` | Omit the external IP |
| `iap_tunnel` | `None` | Defaults to `no_address` |
| `dns_fallback_nameservers` | `("8.8.8.8", "8.8.4.4")` | UDP/53 fallback resolvers applied on worker if default DNS fails; `()` disables |
| `ssh_user`, `ssh_key_path` | `None`, `None` | Optional SSH login and key overrides |
| `service_account`, `scopes` | default | Detached delete and stop use `cloud-platform` unless scopes are specified |
| `spot` | `False` | Spot VM, subject to reclamation |
| `spot_fallback_to_on_demand` | `False` | With `spot=True`, fall back to on-demand on Spot stockout or final preemption retry |
| `flex_start` | `None` | [Attached provider queue](planning.md#queue-a-bounded-gce-worker) with explicit validity and VM lifetime |
| `exclude_gpus` | `()` | Exclude GCE models from the requested choices |
| `on_finish` | `"delete"` | `"delete"`, `"stop"`, or `"leave"` |
| `detach` | `False` | Return a submission receipt once startup is confirmed |
| `discard_outputs` | `False` | Allow detached deletion without durable output publication |
| `max_runtime_seconds` | `None` | Detached delete and stop default to seven days from VM startup, including setup |
| `max_inactivity_seconds`, `inactivity_action` | `None`, `"diagnose"` | Attached jobs only |
| `dry_run` | `False` | Print `gcloud` commands without executing |

For example, `zone="us-east1-b", fallback_zones=("us-east1-c",)` tries each
GPU in both zones before moving to the next model. Only confirmed placement
failures advance. A timeout or name conflict requires verification in the
original zone. A launch label and numeric instance ID protect attached and
detached cleanup. With a [single T4](https://docs.cloud.google.com/compute/docs/gpus#n1-gpus),
four vCPUs and 15 GB fit `n1-standard-4`. More than 15 GB needs a larger size.
The [standard N1 catalog](https://docs.cloud.google.com/compute/docs/general-purpose-machines)
also includes one- and two-vCPU options for smaller requests. CPU-only placements
scale up to `c2d-standard-112`, `n2-standard-128`, `n2d-standard-128`, and
`n2d-standard-224`. Run `runplz doctor --project PROJECT --network VPC` to inspect
local CLI tools and detect private root (`.`) Cloud DNS peering/forwarding zones
missing a `googleapis.com.` override before launching cross-region workers.

On Ubuntu workers, a regional GCE archive returning HTTP 5xx during
package setup can prevent Docker or rsync installation. Runplz switches
that mirror to `archive.ubuntu.com` in the worker's Ubuntu sources and
retries the index update. Package signature checks stay enabled.

### Waiting for GCE capacity

Set `GcpConfig(..., capacity_wait_seconds=120)` for a two-minute window.
The initial pass always runs. Additional attempts start only within the
window, measured from the first create. A create already in flight can
finish later. The default of zero tries each allowed placement once.
The worker lifetime still starts at VM startup.

After a full round of confirmed stockouts the driver waits with jittered
exponential backoff capped at 30 seconds, then retries in order. If GCE
explicitly reports that a machine or accelerator type does not exist in
the requested zone, the driver skips that placement for the remaining
rounds. A timeout, uncertain response, quota or permission error never
advances to another create. An uncertain launch can proceed only after
ownership verification. Job retries cannot extend the placement budget.
Once a worker starts, the ordinary job retry policy applies.

```python
from runplz import CapacityExhausted

future = job.spawn()
try:
    result = future.get()
except CapacityExhausted as error:
    print(error.attempts, error.waited_seconds, error.worker_created)
```

This exception means the supported placements ran out of capacity and
no worker started. If every placement is unsupported, setup fails without
waiting. A failure after an earlier job attempt cannot guarantee that no
worker started.
`future.cancel()` can interrupt a capacity wait. It returns false during
a create. Group events record `capacity_attempts`, cumulative
`capacity_wait_seconds` and terminal `capacity_exhausted`. The job attempt
counter stays separate.

Keep any [pending quota claim](quotas.md#share-claims-across-local-drivers)
throughout the wait. After the future finishes, call
`ledger.release_if_unallocated(token, future)` with its own reservation.
It releases only on confirmed exhaustion or safe cancellation before work.
For other outcomes reconcile with a fresh provider observation.

### Detached GCP runs

Declare a required, retained remote output destination when the VM will delete itself.

```python
from runplz import App, GcpConfig, Image

app = App("batch", gcp_config=GcpConfig(
    project="my-project", zone="us-central1-a", no_address=True,
    detach=True, max_runtime_seconds=14400,
))

@app.function(image=Image.from_registry("python:3.12-slim"), outputs="gs://my-bucket/results")
def report():
    import os
    from pathlib import Path

    (Path(os.environ["RUNPLZ_OUT"]) / "report.txt").write_text("finished")
```

Run `runplz gcp --detach job.py` and follow with `runplz status` or `runplz tail -f`.
Both Docker and native jobs record live logs on the VM. Use `runplz collect` after
publication, even if the VM has gone away. For several named destinations, pass
`--destination NAME`. Collection verifies the run ID in the committed output manifest.
The launcher keeps connection and VM identity data under
`${XDG_STATE_HOME:-~/.local/state}/runplz/gcp`. Use the same account and output
directory for follow-up commands. Use a different `--outputs-dir` for each concurrent job.

After teardown, status and reattachment use committed manifests to recover
the compute outcome. At least one manifest must be available and every
required destination must have one. Missing optional outputs appear in
the diagnostics. If evidence is insufficient, reattachment reports the
VM state and cannot confirm successful completion.

Before self-deletion the guest checks the current detached attempt's publication
receipt for every required destination. A failed computation can still publish
diagnostics successfully. Failed, missing or stale delivery evidence produces
`publication_unconfirmed` and keeps the VM available for recovery. The GCE
deadline **stops** a protected VM even if the guest never writes a receipt.
The boot disk remains billable. Local SSD scratch is disposable.

1. Run `runplz status --outputs-dir out` and verify the recorded instance and zone.
2. If already stopped, restart the same verified VM. The [GCE duration resets on restart](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).
3. Use `runplz collect --vm-local --outputs-dir out` to recover job files over SSH.
   Verify the recovered files before using `runplz kill --outputs-dir out`. An
   explicit kill with the delete policy removes the VM and its disks.

- Set `discard_outputs=True` only for disposable jobs or jobs that persist their own results.
  This bypasses the delivery check and allows deletion at the deadline.
  VM-only files and logs disappear on deletion. If you need SSH access after completion,
  use `on_finish="leave"` and manage billing yourself. Stopped VMs must be restarted for SSH.
- Give the guest service account permission to delete or stop its instance and to publish
  to the chosen destination. The [OAuth scope and IAM roles](https://docs.cloud.google.com/compute/docs/access/service-accounts)
  both apply. Private VMs need network access to the APIs and package sources used by the job.
- The guest retries failed cleanup through the Compute API, then tries shutdown. Check
  `.runplz/run_driver.log` on the guest for diagnostics. A failed delete can leave stopped
  disks billing. [GCE runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)
  provide a backstop from 30 seconds through 120 days. Stopping discards local SSD scratch.
  Detached runs reject inactivity limits and reject runtime limits with `on_finish="leave"`.

## `AwsConfig`

Provisions an ephemeral EC2 instance via `aws ec2 run-instances` with `--client-token` idempotency and `DeleteOnTermination=true`.

| Field | Default | Notes |
|---|---|---|
| `region`, `key_name` | **required** | Key pair required to SSH |
| `instance_type` | derived | From `gpu=` / `min_gpus` / CPU/RAM constraints |
| `ami` | SSM Deep Learning / Ubuntu AMI | Region-aware lookup |
| `ssh_user`, `ssh_key_path` | `"ubuntu"`, `None` | Passed with `IdentitiesOnly=yes` |
| `subnet_id`, `security_group_id`, `iam_instance_profile` | account default | Pinned, never created |
| `volume_gb` | `min_disk` (+ `local_nvme_gb` fallback) | `gp3` root EBS |
| `spot` | `False` | Spot EC2; reclamation classifies as `PreemptedError` |
| `on_finish` | `"delete"` | `"delete"`, `"stop"`, or `"leave"` |
| `dry_run` | `False` | Print `aws` commands without executing |

## `ModalConfig`

`ModalConfig(detach=False, exclude=())`. Generates a per-invocation Python entrypoint and shells to `modal run`. For outputs > 256 MB or `--detach`, mount a Modal Volume at `/out` (`volumes={"/out": "my-vol"}`) and write to `$RUNPLZ_OUT`. Track and fetch detached runs with `runplz status` and `runplz collect`.

Each attempt on a named Modal output volume uses its own
`/out/runplz/<run-id>` directory. Use `$RUNPLZ_OUT` for files you want
collected. If the download fails, the error includes a command to
retrieve that directory without launching compute again.

## `ColabConfig`

Runs on Google Colab CPU / GPU (`T4`, `L4`, `G4`, `A100`, `H100`) / TPU (`v5e1`, `v6e1`) runtimes via `google-colab-cli`. Supports `auth="oauth2"|"adc"`, `high_mem`, `tpu`, `mount_drive`, `fuse_mode="auto"|"mount"|"stage"`, `on_finish="stop"|"leave"`, `detach=True`, and `dry_run`.

- **Post-disconnect attach/collect:** `.runplz/run.json` is written immediately after `colab new` for both foreground and `--detach` runs, so `runplz status`, `runplz tail`/`logs -f`, `runplz kill`, and `runplz collect` can re-attach even if the local driver disconnects mid-run.
- **Periodic live `RUNPLZ_OUT` sync:** set `sync_outputs_interval=300` (with optional `sync_outputs_patterns=("*.jsonl", "latest.pt")`) to pull periodic snapshots into local `--outputs-dir`, or add `sync_outputs_uri="r2://bucket/out"` / `"drive://MyDrive/out"` to push incrementally directly from the Colab VM (including on `SIGTERM`).

## `CloudflareConfig`

Runs CPU-only containerized jobs (up to 4 vCPU, 12 GiB RAM, 20 GB disk per microVM) on Cloudflare Containers via `wrangler`. Supports `instance_type`, `on_finish="destroy"|"sleep"`, `keep_worker`, `detach=True` (with R2 `/out` bucket), `r2_mount_mode="auto"|"worker"|"fuse"`, and `dry_run`.

## `SlurmConfig`

Attached runs require terminal accounting for success. If accounting
remains unavailable after bounded retries, inspect the submitted job ID
before starting another job. A queue failure still counts as a failure.
Once compute succeeds, a collection error can be retried separately with
`runplz collect --outputs-dir <path>`.

Submits jobs via `sbatch` either directly on a Slurm login node (`host=None`) or remotely over SSH (`host="login.cluster.edu"` or `--host ...`), running inside rootless Apptainer/Singularity (default), Docker, or bare host Python.

| Field | Default | Notes |
|---|---|---|
| `host`, `ssh_key_path`, `port` | `None` | Omit `host` when running on a login node |
| `partition`, `qos`, `account` | `None` | Default partition / QoS / Slurm account |
| `gpu_partition`, `gpu_qos` | `None` | Auto-routed whenever `gpu=` or `gres=` requests GPUs |
| `gres` | derived from `gpu`/`min_gpus` | Explicit override, e.g. `"gpu:l40s:2"` |
| `scratch_directive` | `"tmp"` | How `local_nvme_gb` renders: `"tmp"` (`#SBATCH --tmp=...M`), `"gres"` (combined `#SBATCH --gres=...,tmp:...G`), or `"none"` |
| `runtime` | `"apptainer"` | `"apptainer"`, `"singularity"`, `"docker"`, or `"host"` |
| `image_uri`, `sif_cache_dir` | derived | Atomic `flock`-guarded `.sif` pre-pull cache shared across `.map()` and `.spawn()` |
| `work_dir`, `bind_paths`, `extra_sbatch_args` | `$SCRATCH/runplz-slurm`, `()`, `()` | Staging directory and extra container/sbatch flags |
| `poll_interval_s`, `detach`, `dry_run` | `5.0`, `False`, `False` | Supports `ps` / `status` / `tail` / `kill` / `collect` |
