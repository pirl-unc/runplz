# Architecture, Public API & 5.0 Migration

## How backends are structured

All SSH-reachable remote backends (`brev`, `ssh`, `gcp`, `aws`) share one dispatch core in `runplz.backends.ssh_common.dispatch_to_target` (staging, preconditions, NVMe scratch setup, image build, container/native launch, log streaming, failure tails, output salvage, cleanup). Provisioning clouds wrap it in `run_on_provisioned_vm` for signal-safe teardown so an interrupted orchestrator never leaks a billed VM.

| Shared layer | Per-backend responsibility |
|---|---|
| `runplz.backends.ssh_common` — staging, streaming, NVMe scratch, salvage, remote-path validation | Create a machine |
| `runplz.backends.docker` — container labels and `docker ps` parsing | Reach it over SSH |
| `runplz.backends.provisioning` — instance naming, GPU shape tables, teardown contract | Tear it down |
| `runplz.backends.registry` — backend capabilities and `list_jobs` scope validation | Provider-specific shapes |
| `runplz.storage.runtime` — bootstrap env, profile serialization, safe credential forwarding | — |

## Public API

Everything below is importable and covered by semantic versioning. Each module declares an `__all__`; names outside `__all__` are internal.

| Module | What it is |
|---|---|
| `runplz` | Top-level exports most scripts need: `App`, `Function`, `Retries`, `ShardResult`, `MapError`, `RemoteFuture`, `GatherError`, `gather`, `CapacityExhausted`, `JobFailureError`, `OutOfMemoryError`, `DiskFullError`, `JobTimeoutError`, `PreemptedError`, `DetachedRun`, `reattach`, `Image`, `ImageOp`, `storage`, and the 8 `*Config` classes (`AwsConfig`, `BrevConfig`, `CloudflareConfig`, `ColabConfig`, `GcpConfig`, `ModalConfig`, `SlurmConfig`, `SshConfig`). |
| `runplz.app` | `App`, `Function`, `Retries`, `ShardResult`, `MapError`, `RemoteFuture`, `GatherError`, `gather`, `repo_root_for`, `validate_image_vs_brev_mode`, `PRECONDITION_KEYS`, `DEFAULT_MAP_MAX_CONCURRENCY`. |
| `runplz.discovery` | `BackendAvailability`, `detect_backends` and `resolve_backend` are also available directly from `runplz`. |
| `runplz.config` | `BrevConfig`, `SshConfig`, `ModalConfig`, `GcpConfig`, `AwsConfig`, `ColabConfig`, `CloudflareConfig`, `SlurmConfig`, `resolve_backend_config`. |
| `runplz.errors` | `JobFailureError`, `OutOfMemoryError`, `DiskFullError`, `JobTimeoutError`, `PreemptedError`, `classify_failure`. |
| `runplz.workers` | Scoped worker reuse with `WorkerReuse`, `WorkerPool` and `WorkerLost`. Each idle worker has its own pre-staging queue. A lease cancels that idle period's transfers without waiting for I/O. |
| `runplz.storage.ranges` | Worker transfer limits with `TransferBudget`, ordered range reads and download counters. |
| `runplz.storage.retention` | Named retention classes, cleanup previews and exact version cleanup. |
| `runplz.planning` | Offline placement and cost estimates via `Function.plan`, `plan_call` and `placements_for`. Combine successive and parallel calls with `summarize_plans`. |
| `runplz.prices` | `list_prices` returns a private copy of the dated GCE and Modal rates. `AS_OF` and `SOURCES` describe the GCE snapshot. |
| `runplz.readiness` | Execution profiles, explicit probes, preinstalled native environments and scoped readiness receipts. |
| `runplz.telemetry` | Opt-in bounded application observations and publication counters. |
| `runplz.network` | Scoped network dependency reports and redacted observations. |
| `runplz.hardware` | Read-only hardware discovery and device descriptions. |
| `runplz.performance` | Local workload measurements and empirical runtime estimates. |
| `runplz.accelerators` | Portable `Accelerator` requirements, `Device` capabilities and backend matching. |
| `runplz.inventory` | Scoped catalog snapshots, capacity forecasts, bucket metadata and freshness checks. |
| `runplz.locality` | Storage and compute locations, directional transfer charges and unknown costs. |
| `runplz.quota` | Explicit quota reads with `snapshot`, offline `assess` and process-local `Reservations`. |
| `runplz.monitor` | Group journals, `groups`, `group_status` and `replay`. |
| `runplz.dashboard` | Read-only HTML timeline via `render`. |
| `runplz.metrics` | Worker and scheduler resource telemetry helpers (`merge_metrics`, `format_metrics_summary`, `read_receipt_metrics`, `update_receipt_metrics`). |
| `runplz.image` | `Image` and `ImageOp`. |
| `runplz.cli` | The `runplz` console script (`main`). |
| `runplz.runs` | Run inspection and control verbs (`tail`, `status`, `kill`, `collect`), programmatic `DetachedRun` / `reattach`, and `run.json` receipt readers. |
| `runplz.bootstrap` | In-container loader and wire-format env contract (`RUNPLZ_SCRIPT`, `RUNPLZ_FUNCTION`, `RUNPLZ_OUT`, `RUNPLZ_SCRATCH`, `RUNPLZ_ARGS`, `RUNPLZ_KWARGS`). |
| `runplz.storage` | User-facing storage surface (`ref`, `volume`, `output`, `profile`, `register_profile`, `unregister_profile`, `get_profile`, `list_profiles`, `StorageRef`, `VolumeSpec`, `OutputDestination`, `PublicationReceipt`, `StorageProfile`, `ObjectInfo`, and the `StorageError` hierarchy). |
| `runplz.backends.registry` | Single source of truth for registered backends (`list_jobs`, `get`, `load`, `names`). |
| `runplz.backends.listing` | `JobRecord`, `ScopeField`, `ListingSpec`, `MissingScope`, `InvalidScope`, `ListingUnsupported`. |
| `runplz.backends.ssh_common` | Shared SSH dispatch layer (`dispatch_to_target`, `run_on_provisioned_vm`, `prepare_local_nvme_scratch`, and pipeline stages). |
| `runplz.backends.provisioning` | Cloud CLI retry policy, GPU shape tables, instance naming, and teardown contract. |
| `runplz.backends.docker` | Container label and `docker ps` helpers. |
| `runplz.backends.modal_runs` | Detached Modal receipts (`prepare_run`, `record_launch`), `status`, and `collect`. |
| `runplz.backends.cloudflare_runs` | Detached Cloudflare receipts (`prepare_run`, `record_launch`, `read_receipt`), `status`, `tail`, `kill`, and R2 `collect`. |
| `runplz.backends.local`, `runplz.backends.ssh`, `runplz.backends.brev`, `runplz.backends.modal`, `runplz.backends.gcp`, `runplz.backends.aws`, `runplz.backends.colab`, `runplz.backends.cloudflare`, `runplz.backends.slurm` | Backend drivers exporting `run` (and `list_jobs` / `prepare_fanout` / lifecycle verbs where supported). |
| `runplz.selector` | `pick_machine` / `pick_machines` — cost-tolerance shape selection with availability tiebreak. |
| `runplz.excludes` | `DEFAULT_TRANSFER_EXCLUDES` — secret-shaped patterns excluded from host → remote transfers. |
| `runplz.logcapture` | Tees driver stdout/stderr to `--log-file`. |

## Wire-contract compatibility (`runplz._bootstrap`)

`runplz` does **not** ship itself to the remote — only your repo goes over the wire, so the container's `runplz` version can differ from the orchestrator's. Backends intentionally continue emitting `python -m runplz._bootstrap` (kept by the thin `runplz/_bootstrap.py` entry point alongside `runplz/_cli.py`), and `RUNPLZ_*` environment variable names are append-only.

## Process-tree `kill` semantics

Every remote run exports its unique `RUNPLZ_RUN_ID` in the environment, inherited by all child processes (including DataLoader workers orphaned to init). `runplz kill` signals every process carrying that ID (`SIGTERM`, wait `--timeout`, then `SIGKILL`) plus the named Docker container when running in Docker mode, and returns deterministic exit codes: `0` (confirmed stopped), `2` (unreachable / unconfirmed), `3` (survivors remain).

## Tests

```bash
./format.sh
./lint.sh
./test.sh
```

Over 1,950 offline tests run across Python 3.10 / 3.11 / 3.12 with a 95% coverage floor and a billed-CLI guard (`tests/conftest.py`) that blocks unmocked calls to `brev`, `gcloud`, `aws`, `ssh`, `rsync`, `modal`, `colab`, and `wrangler`. Tiers include unit tests, stub-CLI cloud lifecycle tests (`test_e2e_fake_cloud.py`), real loopback/Docker `sshd` tests (`test_e2e_localhost.py`), and botocore EC2 shape catalogue verification (`test_cloud_catalogue.py`).

The SSH test harness uses the Docker CLI for its optional Linux endpoint.
Docker setup has a 180-second deadline covering the image build, container
startup and SSH readiness. The port binds to loopback. Auto mode warns and
tries a local sshd after Docker startup failure. Explicit
`--e2e-remote=docker` fails the test if Docker cannot start the endpoint.

## Upgrading from 4.x to 5.0

`v5.0.0` trims accumulated API surface and removes overdue 3.x deprecation shims:

1. **Grouped retry kwargs into `Retries(...)`:**
   - Simple integer retries are unchanged (`retries=2`).
   - Replace flat kwargs (`retry_delay`, `retry_backoff`, `retry_on`, `retry_memory_multiplier`, `max_memory`, `retry_timeout_multiplier`) on `@app.function`, `with_options`, `.remote()`, `.spawn()`, `.map()`, and `.starmap()` with `retries=Retries(max_retries=..., delay=..., backoff=..., on=..., memory_multiplier=..., max_memory=..., timeout_multiplier=...)`.
2. **Removed legacy `num_gpus` alias:** use `min_gpus=` everywhere (`@app.function`, `with_options`, `Function.min_gpus`).
3. **Removed 3.x shims scheduled for 4.0:**
   - `App._entrypoint` → `App.entrypoint`
   - `App._repo_root` → `App.repo_root`
   - `runplz.backends._ssh_common` → `runplz.backends.ssh_common`
   - `runplz.backends.brev.<moved_ssh_common_name>` → import directly from `runplz.backends.ssh_common`
4. **Trimmed `runplz.storage.__all__` (130 → 22 symbols):** `dir(runplz.storage)` now lists only the 4 core verbs (`ref`, `volume`, `output`, `profile`), profile registry helpers, core descriptors/receipts, and typed errors. Provider/plumbing symbols remain in their submodules (`runplz.storage.object_store`, `runplz.storage.volumes`, etc.) and resolve lazily on `runplz.storage` for compatibility.
