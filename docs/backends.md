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

## Resource constraints across backends

All memory/disk fields are in **GB**; GPU counts are positive integers.

| Kwarg | `local` | `brev` | `gcp` / `aws` | `modal` | `slurm` | `ssh` | `colab` | `cloudflare` |
|---|---|---|---|---|---|---|---|---|
| `gpu` | — | `--gpu-name` (ordered fallback) | machine / accelerator (ordered fallback) | `gpu=` (native list fallback) | `--gres=gpu:...` + `gpu_partition` | spec warn | `--gpu` (fast 503 failover) | raises (CPU-only) |
| `min_gpus` | — | `--min-gpus` | multi-GPU shape | `:N` suffix | `--gres=gpu:...:N` | spec warn | raises if >1 | raises |
| `min_cpu` | — | `--min-vcpu` | shape filter | `cpu=` | `--cpus-per-task` | spec warn | — | shape (<=4 vCPU) |
| `min_memory` | — | `--min-ram` | shape filter | `memory=` (MB) | `--mem=...M` | spec warn | `--high-mem` (>12 GB) | shape (<=12 GiB) |
| `min_gpu_memory` | — | `--min-vram` | VRAM shape filter | VRAM suffix / ladder | — | spec warn | VRAM ladder | raises |
| `min_disk` | — | `--min-disk` | boot / EBS GB | raises (use Volume) | — | — | raises | shape (<=20 GB) |
| `local_nvme_gb` | temp `/scratch` | NVMe / `/tmp` -> `/scratch` | GCP Local SSD / AWS NVMe -> `/scratch` | `/tmp/runplz-scratch` | `--tmp` or `--gres=tmp:` + `$SLURM_TMPDIR` -> `/scratch` | NVMe / `/tmp` -> `/scratch` | `/tmp/runplz-scratch` | disk check (<=20 GB) + `/tmp/runplz-scratch` |

**Ordered GPU fallback & worker hardware env vars:** pass an ordered list such as `gpu=["A100", "L4", "T4"]` (or CLI `--gpu A100,L4,T4`) to fail over immediately when the top tier hits deterministic capacity exhaustion (Colab HTTP 503 / `--high-mem` fallback, GCP `ZONE_RESOURCE_POOL_EXHAUSTED`, AWS `InsufficientInstanceCapacity`, Brev ranked search, Modal native fallback). Inside the worker, `runplz.bootstrap` exposes `$RUNPLZ_GPU` (e.g. `A100`, `L4`, `T4`) and `$RUNPLZ_GPU_VRAM_GB` across all backends via backend metadata or `nvidia-smi`.

`local_nvme_gb` exposes fast ephemeral scratch via `$RUNPLZ_SCRATCH` (automatically created by `runplz.bootstrap`). On GCP it attaches `ceil(local_nvme_gb / 375)` `--local-ssd=interface=NVME` partitions (snapped to valid GCE counts 1..8, 16, 24); on GCP/AWS/Brev/SSH `prepare_local_nvme_scratch()` formats/mounts unmounted local NVMe drives (RAID-0 when multiple + `mdadm`) at `/mnt/runplz-scratch` and bind-mounts `/scratch` into Docker containers.

## `local`

Runs `docker build` + `docker run` on your machine, auto-detecting NVIDIA runtime via `docker info`. Pass `--no-build` (CLI) or `app.bind("local", build=False)` to reuse the last tagged image. Concurrent `.map()` / `.spawn()` calls share a per-`(repo, tag)` build lock.

## `BrevConfig`

Three instance paths:
1. **Omit `--instance` (ephemeral):** auto-names a box matching your constraints, creates it, runs, and deletes it on exit.
2. **`--instance my-box` (exists):** attaches (auto-starting if stopped).
3. **`--instance my-box` (missing):** fails fast (typo guard) unless `BrevConfig(auto_create_instances=True)`.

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

## `GcpConfig`

Use `no_address=True` for an internal-only VM. By default SSH and rsync use an IAP tunnel.
The caller needs [IAP access and a firewall rule for SSH](https://cloud.google.com/iap/docs/using-tcp-forwarding).
Set `iap_tunnel=False` to use the VM's internal IP from a connected network.
The first connection runs a bounded `gcloud compute ssh --command=true` to register the
selected key, then resolves the SSH identity for subsequent connections. Runplz dry runs
do not contact Google Cloud.

| Field | Default | Notes |
|---|---|---|
| `project`, `zone` | **required** | Explicit to prevent billing the wrong project |
| `machine_type`, `accelerator` | derived | Override shape table |
| `image_family`, `image_project` | Deep Learning VM | Ships NVIDIA drivers + Docker |
| `boot_disk_gb`, `boot_disk_type` | `Function.min_disk` | Persistent boot disk |
| `network`, `subnet` | default VPC | Pinned, never created |
| `no_address` | `False` | Omit the external IP |
| `iap_tunnel` | `None` | Defaults to `no_address` |
| `ssh_user`, `ssh_key_path` | `None`, `None` | Optional SSH login and key overrides |
| `service_account`, `scopes` | default | Detached delete and stop use `cloud-platform` unless scopes are specified |
| `spot` | `False` | Spot VM, subject to reclamation |
| `on_finish` | `"delete"` | `"delete"`, `"stop"`, or `"leave"` |
| `detach` | `False` | Return a submission receipt once startup is confirmed |
| `discard_outputs` | `False` | Allow detached deletion without durable output publication |
| `max_runtime_seconds` | `None` | Detached delete and stop default to seven days from VM startup, including setup |
| `max_inactivity_seconds`, `inactivity_action` | `None`, `"diagnose"` | Attached jobs only |
| `dry_run` | `False` | Print `gcloud` commands without executing |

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

- Set `discard_outputs=True` only for disposable jobs or jobs that persist their own results.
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

## `ColabConfig`

Runs on Google Colab CPU / GPU (`T4`, `L4`, `G4`, `A100`, `H100`) / TPU (`v5e1`, `v6e1`) runtimes via `google-colab-cli`. Supports `auth="oauth2"|"adc"`, `high_mem`, `tpu`, `mount_drive`, `fuse_mode="auto"|"mount"|"stage"`, `on_finish="stop"|"leave"`, `detach=True`, and `dry_run`.

- **Post-disconnect attach/collect:** `.runplz/run.json` is written immediately after `colab new` for both foreground and `--detach` runs, so `runplz status`, `runplz tail`/`logs -f`, `runplz kill`, and `runplz collect` can re-attach even if the local driver disconnects mid-run.
- **Periodic live `RUNPLZ_OUT` sync:** set `sync_outputs_interval=300` (with optional `sync_outputs_patterns=("*.jsonl", "latest.pt")`) to pull periodic snapshots into local `--outputs-dir`, or add `sync_outputs_uri="r2://bucket/out"` / `"drive://MyDrive/out"` to push incrementally directly from the Colab VM (including on `SIGTERM`).

## `CloudflareConfig`

Runs CPU-only containerized jobs (up to 4 vCPU, 12 GiB RAM, 20 GB disk per microVM) on Cloudflare Containers via `wrangler`. Supports `instance_type`, `on_finish="destroy"|"sleep"`, `keep_worker`, `detach=True` (with R2 `/out` bucket), `r2_mount_mode="auto"|"worker"|"fuse"`, and `dry_run`.

## `SlurmConfig`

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
