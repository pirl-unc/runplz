# Active Tasks

Keep this checklist focused on active and upcoming work (#202). Completed PR
reviews belong on their PRs; durable operational rules live in
`tasks/lessons.md`.

## Current Queue

### #521 — Non-blocking / parallel GCE VM teardown after verified output delivery (`v5.33.0`)

- Owner: Antigravity.
- Goal: Add a shared bounded `TeardownPool` (`runplz/teardown.py`) with
  `teardown_scope()`, `wait_for_teardowns()`, and `atexit` drain safety;
  add `async_teardown: bool = False` uniformly on `GcpConfig`, `AwsConfig`,
  and `BrevConfig`; retire pooled workers in parallel on `WorkerPool.__exit__`;
  keep `teardown="requested"` → `teardown="released"` monitor transitions
  thread-safe; drain same-zone pending teardowns on quota rejections; and
  refactor long `_run()` / `dispatch_to_target()` functions into clear
  lifecycle helpers.
- Acceptance tests: `tests/test_teardown.py` (pool parallelism, context-manager
  drain, timeout, failure warning, monitor replay accuracy, quota-triggered
  same-zone drain, GCP/AWS/Brev async teardown parity, parallel WorkerPool
  retirement) plus full offline suite + CI.
- Next step: Implement `runplz/teardown.py`, backend wiring, and lifecycle refactor.

### #522 — Provider-agnostic placement failover, generalized `BakedEnvironment`, and remote controller (`v5.34.0` + `v5.35.0`)

- Owner: Antigravity.
- Dependencies: Builds on `runplz/teardown.py` (#521) for quota-triggered
  teardown draining inside the unified failover loop.
- Approach:
  1. (`v5.34.0`) Add `runplz/placement.py` (`PlacementCandidate`, `StockoutLedger`,
     `PlacementPolicy`, `failover_allocate`) shared across `gcp`, `aws`, and
     `slurm`, plus `AwsConfig` fallback/spot/capacity-wait parity and offline
     `plan_worker` integration.
  2. (`v5.35.0`) Generalize `BakedEnvironment`, `scope_key`, `assess`, and
     `bake_environment` across GCE images, EC2 AMIs (`aws_bake.py`), Modal
     images, and Slurm Apptainer SIF bundles; add detached execution parity
     to `aws.py`; and add `runplz/controller.py` (`ControllerSpec`,
     `ControllerHandle`, `launch_controller`, `plan_controller`) with durable
     object-storage log/status streaming across providers.
- Acceptance tests: `tests/test_placement.py`, `tests/test_baked_environment.py`,
  `tests/test_controller.py`, plus full offline suite + CI.

### #519 — GCP worker DNS fallback can stall or report a failed installation as successful

- Codex owns this follow-up (filed as
  [#519](https://github.com/pirl-unc/runplz/issues/519)).
- Reproduced with the existing shell and UDP test. Looking up
  unreachable.invalid exceeded the ten-second test timeout before the
  fallback could respond. The getent and getaddrinfo checks lack deadlines.
  The final shell command also reported success unconditionally after
  removing the old resolver file and attempting to write a replacement.
- Bound default resolution and atomically replace a temporary resolver
  configuration. Test a stalled resolver, a healthy host, an unreachable
  fallback, the Python-free path and a failed replacement without touching
  the system resolver. All 48 GCP placement and archive tests passed,
  including the stalled lookup and a read-only destination.
- The SSH handoff integration test also attempted to install fallback
  nameservers when public DNS failed. The missing sudo error was previously
  hidden. Verify the requested host and exercise the SSH probe on localhost
  with no fallback addresses. The test must never change host DNS.
- The handoff test passed separately and in the full suite. All 3,273
  offline tests passed, six live smoke tests skipped, 95.92% coverage.

### #476 — Shared Google Cloud Storage experiment archives

- Codex owns the archive API and opt-in App hook. Keep naming, publication,
  verification and indexing independent of the backend and the calling tool.
- Use the existing gcloud CLI and an optional YAML dependency. Read prior
  metadata, protect existing objects and regenerate the three root documents.
- Check UTC names, exclusions, failed transfers, object and byte mismatches,
  curated entries and shared assets offline. Verify successful attached runs
  publish exactly once and failed or detached runs never upload.
- Verified 314 archive, CLI and public API cases, an end-to-end upload
  and repeat reindex with gcloud and a loopback bucket, two-way compatibility
  with the v0.7.8 catalog reader and three downstream scheduling cases.
  Format, lint, the full suite and local package checks passed.
  Push the branch and link CI and release evidence to
  [#476](https://github.com/pirl-unc/runplz/issues/476) when DNS recovers.

### #485 — Invoke plain callables registered dynamically with App.function

- Codex owns the bootstrap fix. Allow a driver to register a module-level
  worker without requiring the worker module to construct an App at import.
- Keep the existing script path, function name and argument encoding. Prefer
  a callable `.local` and otherwise call the module attribute directly.
- Verify dynamic registration in a fresh Python worker, structured results,
  decorated functions, error propagation and invalid targets. Check the
  downstream workaround and release through the normal CI and PyPI gates.
- Reproduced the missing `.local` failure on 5.29.1. With the fix, 39
  focused tests passed. Four downstream tests passed both with and without
  the compatibility wrapper in isolated copies. Track the full suite, CI
  and 5.29.2 release evidence on [PR #488](https://github.com/pirl-unc/runplz/pull/488).

### #482 — Concurrent Docker dispatches can launch another build's image

- Codex owns the SSH fix. Pin Docker's build result within each existing
  remote run directory. Share the preparation run ID across map shards.
- Direct callers skipping a build need the ID returned by `prepare_fanout`.
  The App and CLI manage this automatically. No downstream callers of the
  low-level flag were found in the four checked repositories.
- The [shell regression](../tests/test_ssh_backend.py) passed for both build
  forms, fanout reuse and missing or malformed IDs. Direct and detached
  checks passed. Track CI and release evidence on
  [PR #486](https://github.com/pirl-unc/runplz/pull/486).

### #484 — Avoid Brev cleanup by name after an ambiguous create

- Codex owns the Brev fix. Require a successful create and unique provider
  ID for new boxes. Check it after startup and before cleanup. Preserve
  explicit selection of existing instances.
- [Offline tests](../tests/test_brev_backend.py) passed for collisions, ID
  changes and cleanup retries. Format, lint and two downstream storage
  checks passed. Track full verification and PyPI publication with #482
  on [PR #486](https://github.com/pirl-unc/runplz/pull/486).

### #480 — Support intra-VM multi-shard packing on GCP, AWS and Brev VM pools

- Owner is Codex. Allow bounded concurrent calls on each scoped VM while
  keeping the existing one-call default and independent shard results.
- Dependencies include placement planning, the shared SSH dispatcher,
  provider ownership and cleanup, and the retry and receipt paths.
- Add zero-argument defaults and `calls_per_worker`. Reserve slots only on
  ready compatible workers, isolate runs and GPU assignments, and drain
  failed workers before retirement. Keep provider deadlines explicit.
- Verify cold starts, capacity limits, output and retry isolation, warm-up,
  failure and cleanup on offline VMs. Check downstream API compatibility,
  formatting, lint, the full suite and CI before release.
- Verified the initial base and PyPI version (5.28.2) and downstream 5.x
  requirements. The initial suite passed 3,111 tests with six skips.
  The [18 focused tests](../tests/test_worker_reuse.py) also cover
  packed image tags ([#482](https://github.com/pirl-unc/runplz/issues/482))
  and Brev identity checks ([#484](https://github.com/pirl-unc/runplz/issues/484)).
  Track final suite results and release on [PR #483](https://github.com/pirl-unc/runplz/pull/483)
  and its [CI checks](https://github.com/pirl-unc/runplz/pull/483/checks).

### 5.28.0 — pre-stage verified inputs on idle workers (#473)

- [x] Accept a mapping of input names to pinned file references or handoff
  records on the active pool. Snapshot the bindings before queuing a Future.
  Use the ID from warm-up and reject foreign, busy or expired workers.
- [x] Run transfers using the worker's existing SSH target and options.
  Use the worker identity for storage access, the normal digest cache and
  private staging paths. Avoid starting a job or forwarding app secrets.
- [x] Cancel the idle period's work before leasing, expiring or retiring a
  worker. Never take a lease, reset idle time or wait for I/O while holding
  the pool lock. Cancel queued work on scope exit and reap remote helpers.
- [x] Reuse verified bytes for cached volumes and direct materialization.
  Fall back to ordinary storage reads if bytes are missing or corrupt.
  Test repeated batches, real local transfers, cancellation, expiry,
  cache isolation, and native and Docker cache locations offline.
- [x] Document the contract, bump the version and review format, lint,
  focused tests and the complete suite. Track CI and release on the PR.

### 5.28.0 review

Format and lint passed, including type checks. All 281 focused tests
passed. The full offline suite passed 3,069 tests with six skips and
95.86% coverage. A separate loopback SSH check verified a completed
file and interrupted a second download mid-read. Only the verified
file remained. No cloud jobs or workload benchmarks were run.

- [x] [#177](https://github.com/pirl-unc/runplz/issues/177): Selective detached-run artifact collection with size preflight and disk headroom checks.
- [x] [#212](https://github.com/pirl-unc/runplz/issues/212): Cluster filesystems and SSH/SFTP/rsync transfers independent of the compute host.
- [x] [#213](https://github.com/pirl-unc/runplz/issues/213): Bounded HTTPS reads, verified mirrors, and resumable input caching.
- [x] [#214](https://github.com/pirl-unc/runplz/issues/214): Offline transfer planning, preflight checks, and policy enforcement.
- [x] [#215](https://github.com/pirl-unc/runplz/issues/215): Direct remote output publication, integrity verification, and recovery.
- [x] [#230](https://github.com/pirl-unc/runplz/issues/230): Streamline storage API and wire `volumes=`/`outputs=`/profiles across all 8 backends.
- [x] [#231](https://github.com/pirl-unc/runplz/issues/231): Unify `runplz collect` and run-lifecycle dispatch across all backends.
- [x] [#232](https://github.com/pirl-unc/runplz/issues/232): Cloud IAM metadata-server authentication for S3 and GCS storage providers.
- [x] [#238](https://github.com/pirl-unc/runplz/issues/238): Transparent `StorageRef` / `PublicationReceipt` serialization in `.remote()` / `.map()`.
- [x] [#239](https://github.com/pirl-unc/runplz/issues/239): Per-shard retries on `Function.map` / `starmap` and opt-in live cloud smoke suite.
- [x] [#237](https://github.com/pirl-unc/runplz/issues/237): Safe runtime secret forwarding across all backends (`@app.function(secrets=...)`).
- [x] [#236](https://github.com/pirl-unc/runplz/issues/236): Streaming downloads and multipart/resumable uploads in `object_store.py`.
- [x] [#244](https://github.com/pirl-unc/runplz/issues/244): Structured return values from `Function.remote()` and `Function.map()`.
- [x] [#245](https://github.com/pirl-unc/runplz/issues/245): Optional `obstore` runtime acceleration and concurrent multipart/publication uploads.
- [x] [#246](https://github.com/pirl-unc/runplz/issues/246): HPC Slurm batch scheduler backend with rootless Apptainer/Singularity runtime.
- [x] [#252](https://github.com/pirl-unc/runplz/issues/252): Colab `--detach` and `status`/`tail`/`kill`/`collect` lifecycle parity.
- [x] [#253](https://github.com/pirl-unc/runplz/issues/253): Colab Google Drive and cloud FUSE (`rclone`/`gcsfuse`) mount support.
- [x] [#256](https://github.com/pirl-unc/runplz/issues/256) / [#260](https://github.com/pirl-unc/runplz/issues/260): Per-function backend config overrides across all backends + Slurm GPU/CPU partition/QoS auto-routing + `#SBATCH` directive placement fix.
- [x] [#258](https://github.com/pirl-unc/runplz/issues/258): Shared `prepare_fanout()` hook + Slurm Apptainer/Singularity `.sif` pre-pull/locking + Local/SSH image build deduplication.
- [x] [#259](https://github.com/pirl-unc/runplz/issues/259): Unified peak RSS, CPU time, walltime, and GPU VRAM telemetry in job receipts across all backends.
- [x] [#257](https://github.com/pirl-unc/runplz/issues/257): Typed failure taxonomy + OOM/timeout/preemption retries with memory & timeout escalation on `.remote()` and `.map()` across backends.
- [x] [#265](https://github.com/pirl-unc/runplz/issues/265) / [#267](https://github.com/pirl-unc/runplz/issues/267): Non-blocking `Function.spawn()` / `RemoteFuture` / `runplz.gather()` for concurrent heterogeneous DAG waves across all backends + Slurm `outputs_dir` relative-to-`repo_root` parity fix.
- [x] [#266](https://github.com/pirl-unc/runplz/issues/266): First-class Cloudflare R2 / custom S3 endpoint support, safe credential forwarding (including GCS ADC), and `local_nvme_gb` / `RUNPLZ_SCRATCH` across all backends.
- [x] `v5.0.0` API & docs cleanup: group retry/escalation kwargs into `Retries(...)` (23 → 16 `@app.function` kwargs), remove `num_gpus` and overdue 3.x shims (`_entrypoint`, `_repo_root`, `brev` 3.20 forwarding, `_ssh_common.py`), trim `runplz.storage.__all__` (130 → 22), and split concise `README.md` + `docs/`.
- [x] [#271](https://github.com/pirl-unc/runplz/issues/271) / [#275](https://github.com/pirl-unc/runplz/issues/275): Non-interactive Colab OAuth re-attach hardening + `apt-get` skip-if-installed & transient exit-100 retries.
- [x] [#272](https://github.com/pirl-unc/runplz/issues/272): Cross-backend ordered GPU fallback (`gpu=[...]`), fast capacity failover, and worker `RUNPLZ_GPU` / `RUNPLZ_GPU_VRAM_GB` env vars.
- [x] [#273](https://github.com/pirl-unc/runplz/issues/273) / [#274](https://github.com/pirl-unc/runplz/issues/274): Always-written session receipts + shared periodic/SIGTERM output & checkpoint sync (`Retries(checkpoint_uri=...)`, `RUNPLZ_ATTEMPT`).

## GCP review fixes for PR #280 (v5.3.0)

- [x] #285 / #286. Execute the actual listing command against local files. Limit paired fake
  provider exemptions to the two expected SSH/IAP shapes with verified paths. Test the
  classifier without invoking providers.
- [x] #281. Resolve the selected user and key for both private routes, run a bounded gcloud
  connection for first-use authorization, use the internal address for direct SSH, and keep
  dry runs offline. Test an initially unenrolled key and propagate setup failures.
- [x] #282. Separate launcher-owned GCP connection and identity data from output transfers.
  Exclude local SSH settings from downloads and reconstruct IAP from validated fields.
  Match the launch record and GCE instance ID and label before destructive actions.
- [x] #283. Confirm detached startup, tolerate failed Docker observations, retry guest cleanup
  with HTTP and shutdown fallbacks, and apply a finite provider backstop. Reject unsupported
  detached watchdog settings before a VM is created. Execute the emitted scripts with stubs.
- [x] #284. Persist the launch before execution and return its receipt without a racing download.
  Expose Docker logs, resolve published outputs by run after teardown, and surface retention
  limits before launch. Test quick exits and reused output directories.
- [x] Document the output retention rule, VM permissions, connection state, and runtime limits.
  Exercise the fixes offline and track full suite, CI and release results on
  [PR #280](https://github.com/pirl-unc/runplz/pull/280).

### Review

The regression tests run the emitted shell with stubbed cloud and Docker commands and
exercise local rsync in both transfer modes. A bootstrap job publishes a file and
collection recovers it after simulated VM deletion with a stale local receipt.
All 58 GCP private SSH and detach cases pass, including preflight checks for local,
optional and ephemeral destinations. Detached deletion requires a retained remote
destination or explicit `discard_outputs=True`, including during dry runs.

## GCP safety and worker placement (v5.4.0)

- [x] #294. Resolve RPC and metrics state only under the bound job root. Skip all
  clearing, receipt writes and stale reads on dry runs. Cover absolute paths,
  sibling caller directories, failures and absent output trees.
- [x] #288 / #298. Label every launch with an opaque ID. Check name, label and
  numeric identity before SSH and again before cleanup. Allow explicitly listed
  same-region fallback zones in GPU-major order. Advance only on definite
  capacity failures. Resolve a lost create reply at the same placement or fail
  closed. Show attempts offline and propagate actual placement everywhere.
- [x] #287. Gate guest deletion on a current, complete required publication
  receipt for both native and Docker. Preserve files and signal recovery on
  missing or failed delivery. Permit explicit discard. Use provider STOP to
  bound compute and preserve the boot disk when delivery is uncertain.
  Offer verified VM-local collection and explain recovery and ongoing costs.
- [x] #295. Expose the provider deadline, clock, resource, storage outcome and
  effect of launcher loss in a common Python and offline CLI plan. Support an
  explicit independent worker lifetime for attached and detached GCP. Reject
  unsupported guarantees before launch. Preserve execution timeout semantics.
- [x] #296 / #297 / #299. Filter each GPU by per-device memory before fallback,
  include exclusions and limits in plans, check unknown allocations at runtime,
  cap and balance Brev types, disclose single GRES choices and extend the
  single-T4 standard N1 catalog. Test ordered, pinned and ineligible requests.
- [x] #300. The live workload started despite SSH status 1. Reconcile every
  failed startup response with the remote event before any teardown, remove
  the early PID race and repeat the live test. Verify the deletion principal.
- [x] Exercise offline provider fakes and emitted shell, run format, lint and
  full tests. Use a uniquely named, capped private CPU-only GCE worker on the
  existing subnet, verify IAP execution and guest deletion, check for leaks.
  No firewall or IAM changes.

### Review

The first private VM ran the job even though the SSH launcher returned 1.
After the startup fix, a fresh private CPU-only Ubuntu worker in us-east1-b
completed native detached execution over IAP. The test used an explicit
discard policy and a 900-second provider deadline. VM-local collection
returned the expected 27 bytes. Compute Engine recorded the guest service
account's deletion as DONE. Status reported DELETED and no audit VM or boot
disk remained from either launch. No IAM or network changes were made.

Tests exercise native and Docker publication guards, failed and incomplete
delivery, matching and conflicting ownership, VM replacement, loss of the
launcher response, cancellation, provider budgets, and forced zone failover.
The GPU allocation and publication-failure scenarios used offline providers.

Repository-local format and lint checks passed. The full suite passed with
2,129 tests, seven skips and 95.25% coverage.

## Transfer, placement, quotas and grouped monitoring (v5.5.0)

- [x] #289 Validate both copy endpoints, including unresolved profiles and
  unknown regions. Classify locality separately from who transfers bytes.
  Include each known logical copy once in the overall budget and expose
  provider, worker and submitter totals. Check strict budgets and staging.
- [x] #291 Build a serializable Function.plan and CLI report on the existing
  selectors. Carry effective region, zone, hardware, scratch and boot volumes,
  provisioning model and ordered alternatives. Accept dated, caller-supplied
  USD rates and duration intervals including separate setup and rounding.
  Leave unknown prices and durations explicit. Record actual worker events
  and allocation windows in receipts where the provider confirms them.
- [x] #301 Evaluate timestamped project and region quotas against the same
  per-candidate requests. Allow supplied snapshots and explicit GCE reads.
  Check GPU count, CPU, disk and scratch, pending reservations and freshness.
  Distinguish headroom from capacity. Return unknown for incomplete evidence.
  Prevent concurrent callers in one process from reserving the same headroom.
- [x] #292 Support opt-in run groups across CLI and Python calls. Assign
  invocation, stage, shard and attempt identity before dispatch. Persist
  allowlisted event records outside output cleanup, replay on restart, show
  last observations and distinguish compute, publication and teardown.
  Provide JSON, watch and a standalone offline timeline. Test concurrent
  fanout, retries, bad delivery, missing workers, stale data and redaction.
- [x] Verify generated CLI scripts and mixed CPU/GPU fanout with small offline
  fixtures, benchmark repeated planning and event replay. Run format, lint,
  full tests and public API checks. Use PR checks, PyPI hashes and the tag
  as external release evidence.

### Dashboard design review

Use ink #172c43, water #16699b, teal #117564, amber #945710, brick #b2333a
and ice #f0f6fa. Avenir Next with system fallbacks for labels and tabular
figures. Use one aligned time scale with status-colored attempt bars.
Compare a grid of totals with an integrated job ledger.

    [jobs] [busy] [data]       |    Group             time extent
    [list of current states]   |    Work     ──── occupied workers
                               |    stage    ├───┤  retry    bytes

Choose the ledger. Operators can align overlapping attempts with worker
occupancy, inspect retries and see delivery failures beside compute. Keep
text left-aligned, numeric columns right-aligned, compress lanes for narrow
screens and retain text labels, keyboard navigation and no network requests.

### Review of v5.5.0

Format, lint and the full local suite passed with 2,160 tests, seven skips
and 95.33% coverage. Checked the documented example via Python and CLI.
The two-zone plan returned both accelerator choices. A 24 GB minimum excluded
the smaller model. With eight simultaneous two-GPU requests and three free
GPUs, one reservation succeeded. Checked a generated launch, replay after a
truncated write, cancellation, failed upload and two browser widths.

For 1,000 synthetic jobs with six observations each, a local replay took
about 53 ms and HTML generation about 8 ms. These measure driver overhead.
Quota, provider inventory and workflow timings were not measured live.

## Scoped workers and intermediate expiry (v5.6.0)

### Specification and plan

- [x] #293 Expose an opt-in App context for attached GCE Docker workers.
  Keep the default independent. Declare support in the registry and return
  offline errors for unsupported modes. Bound workers by a GCE STOP deadline,
  an idle timer and a concurrency limit. Keep one active call per worker.
  Match the real selected shape, disks, GPU, zone and effective configuration.
  Validate VM identity before reuse and cleanup. A soft placement preference
  permits fresh compatible capacity within the configured region. Hard worker
  affinity fails with the producer identity on loss or incompatibility.
- [x] Keep each image, container, output directory and receipt independent.
  Explicitly share scratch only within one trusted worker. Cache read-only
  digest-pinned staged files when requested, verify hits, refill from committed
  references on replacement, and record worker and cache evidence. Stop on
  ambiguous or failed delivery to preserve the boot disk. Ensure idle, scope
  exit, cancellation and exception teardown paths converge.
- [x] #290 Add named retention classes with per-class roots and grace periods.
  Preserve default retention and legacy receipts. Pin file references by
  version and digest. Bind cleanup eligibility to a verified completion manifest
  for an exclusive, isolated attempt, successful compute and required delivery.
- [x] Provide deterministic offline cleanup previews with exclusion reasons,
  caller release or terminal timestamps and holds/live references. Recompute
  before explicit execution. Verify ownership and current version, then delete
  only exact versions on supported providers. Keep changed, ambiguous and
  unversioned objects. No listing or recursive deletion. Document lifecycle
  policy and noncurrent version caveats.
- [x] Exercise fake clocks, GCE ownership, concurrency, publication loss,
  immutable staging, retention and replacement races offline. Run format, lint,
  tests and downstream compatibility checks. Track CI, release files and
  the tag externally against the tested tree.

### Review of v5.6.0

Format and lint passed. The full suite passed with 2,185 tests, seven
skips and 95.44% coverage. Two offline readers of a 16 MiB file performed
one download on a reused worker and two with separate caches. The bootstrap
verified corrupted cache recovery. Worker replacement, required affinity,
cancellation and failed delivery used simulated GCE infrastructure.
Cleanup tests used an in-memory versioned provider and fake cloud transports,
including a concurrent same-content replacement and interrupted cleanup.
Five downstream offline tests passed with cluster setup isolated. Generated
CPU and GPU launcher blocks passed with mocked submission. No paid worker
or live bucket was used for these tests.

## Shared quota accounting and offline prices

- [x] #304 Add an optional SQLite ledger for independent drivers on a single host.
  Preserve the in-memory API. Acquire the write lock before reading pending
  placements. Reserve only on a fresh matching quota observation and a fits
  decision. Store only placement fields. Retain claims across a process exit
  until explicit, idempotent release. No implicit TTL or provider writes.
  Test with concurrent interpreters, stale data and distinct project/region scopes.
- [x] #305 Supply a small dated USD rate snapshot for verified GCE on-demand
  placements. Preserve site files, report provenance, and leave unpriced
  components unknown. Keep ordinary planning offline and test partial costs,
  stale and missing inputs, and CLI output.
- [x] Run format, lint, tests and review. Bump the minor version for the new API.

Review complete. One of four independent processes acquired the final GPU allocation. The other three saw exhausted quota. Checked the on-demand snapshot, override precedence and unknown regions. Format and lint passed. The full suite passed 2,148 tests, skipped 21 and reached 95.35% coverage.

- [x] Verify the combined v5.6.0 worker changes with this feature on v5.7.0.

After integrating v5.6.0, format and lint passed. The full suite reached
95.47% coverage with 2,173 passes and 21 skips. A downstream four-container
Docker workload verified all six transferred files and their contents.

## GCE capacity waits (#309, v5.8.0)

- [x] Add a zero-default GcpConfig.capacity_wait_seconds budget to offline
  planning and provisioning. Revisit only the original ordered placements
  after a complete confirmed stockout. Bound jittered backoff with a monotonic
  deadline. Preserve GPU, region, spot and lifetime restrictions.
- [x] Return a typed no-worker failure across remote, spawn and map. Keep
  ambiguous mutations single-shot, verify launch ownership before dispatch,
  and prevent the outer retry loop from repeating a failed allocation.
- [x] Allow cancellation only during a safe wait. Record placement count and
  time waited in the invocation journal. Keep quota claims across retries and
  allow explicit reconciliation only after proof no worker was started.
- [x] Use fake clocks and fake GCE calls for recovery, deadline, cancellation,
  pool safety, uncertain responses, terminal errors and worker failure.
  Document the contract. Run format, lint and full tests. Review and ship
  separately from GCS transfers.

Review for #309. Format and lint passed. The full suite passed 2,205 tests,
skipped seven and reached 95.46% coverage. A simulated recovery dispatched
one worker across three attempts. A separate SQLite connection saw the claim
until cancellation. Ambiguous errors retained it. The fake gcloud subprocess
issued one create and a read-only ownership check after a lost response.
Real GCE inventory was not queried.

## Verified parallel GCS downloads (#308, v5.9.0)

- [x] For large files with a positive generation and SHA-256, get pinned
  metadata, then request only that generation. Keep small files, unpinned
  reads, encoded objects and explicitly serial transfers on the stream path.
- [x] Bound simultaneous requests and buffered bytes across GCS materializations
  in one worker process. Consume a sliding window in order, holding permits
  until consumption. Never block trying to expand a nonempty window.
- [x] Validate HTTP 206, offsets, total, generation when present, and lengths.
  Retry transient failures with a hard limit. Stop on cancellation, errors or
  corruption. Verify in one pass and atomically replace only on success.
- [x] Expose verified digest and timing, byte, retry and peak concurrency
  measurements without object names or credentials. Use this proof for cache
  fills while retaining independent checks of files already on disk.
- [x] Exercise fake transports, bounded memory with a stalled head, simultaneous
  objects, overwrites, malformed replies, cancellation, cleanup and integrity.
  Supply a one/two-object benchmark with isolated baseline and parallel trials.
  Run format, lint and full tests, review and release after #309.

Review for #308 and #311. Format and lint passed. The suite passed 2,237
tests with seven skips and 95.49% coverage. Reproduced selective collection
dropping a version before the fix and checked the same case afterwards.
Confirmed that concurrent GCS uploads share admission with downloads.
Three loopback trials with 96 MiB synthetic objects and a 2 ms delay per
256 KiB per stream gave median times of 1.2213 s to 0.4457 s for one object
and 1.2180 s to 0.4744 s for two simultaneous objects. The billed 60 GiB
same-region comparison remains unmeasured.

### CI follow-up for #313

- [x] Keep the group journal tail inspection and the entire record append
  under one file lock. Finish short writes before releasing the lock. Keep
  existing damaged-tail recovery and best-effort monitoring on IO failure.
- [x] Force concurrent short writes, verify every record is whole, repeat
  the original failing case, rerun format, lint, full suite and CI.

Review for #313. The short-write reproducer failed before the fix and passed
afterwards. Repeated the original concurrent scenario 40 times and checked
2,400 distinct records from eight local processes. Format and lint passed.
The full suite passed 2,238 tests, skipped seven and reached 95.48% coverage.

## Provider placement and evidence (#314, #315, #316, v5.10.0)

- [x] Add attached GCE Flex-start with explicit queue validity, independent
  provider lifetime, preemptible admission and model-specific prices. Preserve
  allowlisted zones and private networking. Track a single queued operation,
  require ownership before use or cleanup and retry only definitive stockouts.
  Test deadline, interruption, cancellation and lost responses without launches.
- [x] Share G4 and A3 hardware restrictions between plan and create. Account
  for bundled accelerators, valid models, gVNIC, boot and local disks, image
  requirements, per-device VRAM, quota and exclusions.
- [x] Expose sanitized live events and per-placement receipts for spawned
  calls, including capacity or quota rejection, allocation and teardown.
  Keep ambiguous results distinct from proof of no worker.
- [x] Implement exact-zone GCE capacity advice with model-specific fields.
  Build explicit scoped read-only catalogs for GCE and AWS with source,
  freshness, constraints and partial or unknown facts. Separate offerings,
  forecasts, quota and reservations from measured allocation.
- [x] Add metadata-only storage locality and directional, volume-aware
  transfer evidence, with explicit unknowns and verified zeros. Ordinary
  planning stays offline. Reject out-of-scope requests before provider calls.
- [x] Test with isolated provider fixtures, document public Python APIs and
  limitations, run format, lint and full tests. Check downstream reports.

### Review

The four-A100 single-zone plan preserves the private subnet, separate
1,200-second queue and 7,200-second runtime, and preemptible admission.
Operation fixtures exercise successful dispatch, stockouts, transport loss,
cancellation, unknown ownership and cleanup verification. GCP and AWS
catalog, advice and bucket fixtures check scope and stale evidence. Transfer
tests keep zero and unknown costs distinct. No live workers launched.

Format and lint passed. The full suite passed 2,305 tests, skipped six and
reached 95.44% coverage. CI, merge and clean-main publication are tracked
by the linked PR and release tag.

## Scheduling across sites, release series

Compare sites using separately scoped facts. A catalog, quota claim, readiness
receipt, network check or forecast must never trigger paid fallback, data
movement, network changes or cleanup. Keep credentials and resource paths out
of public events. Keep normal planning offline. Verify each release with
format, lint, offline tests, PR checks, clean-main deploy and wheel checks.

### 5.11.0 – GCE inventory and network dependencies (#320, #322)

- [x] Separate static attachment compatibility from zonal device observations.
  Add N1 highmem combinations with explicit unknowns, including a regression
  for both 96-vCPU variants. Preserve existing standard machine selection.
- [x] Check canonical subnet identity before and after paginated multi-project
  instance and optional NAT reads. Include stopped machines, all interfaces,
  missing scopes, stale results and other unsupported dependencies. Expose
  redacted journal observations. Never assert exclusive ownership.
- [x] Exercise missing projections, denial, partial pages, changed identity,
  new consumers, stale samples and allowlists. Document scheduler use.

### Subsequent releases

- [x] Private readiness and native execution (#318). Bind receipts to execution
  profiles, make checks explicit and use immutable offline images.
- [x] Fast verified publication and active telemetry (#319, #323). Share a
  bounded redacted transport and terminal reconciliation across backends.
- [x] Scoped EC2 placement and quota (#321). Verify subnet and identity,
  preserve uncertainty, track reservations and confirm teardown.

### Review

The read-only inventory and network fixtures passed, including the two
96-vCPU shapes and the private subnet projection regression. Standard GPU
selection remains unchanged. Format and lint passed. The full suite passed
2,326 tests with six skips and 95.46% coverage.

### 5.12.0 – Execution profiles and offline bootstrap (#318)

- [x] Add opt-in endpoint requirements, redacted stage-specific probes and
  supplied receipts with scope and freshness checks. Ordinary plans stay
  offline. Check required readiness again before each paid placement.
- [x] Support a preinstalled native GCE boot image pinned by numeric identity,
  validate the actual boot disk and configured Python imports before execution.
  Use the priced auto-delete boot disk only. Skip package and container setup.
- [x] Preserve timing, setup failure and teardown evidence. Test missing DNS,
  HTTPS, return and storage checks, expiry, scope drift, offline setup,
  dispatch, failure and owned cleanup without provisioning.

### Review

Format and lint passed. All 2,343 tests passed with six skips and 95.48%
coverage. Simulated private workers confirmed readiness gating, import
failure, owned deletion, source-image mismatch and no job replay.

### 5.13.0 – Live samples and verified publication (#319, #323)

- [x] Add an opt-in structured channel from the worker output directory.
  Redact on both sides, scope to invocation and attempt, limit writes and
  history, deduplicate on sequence and expose a cursor, age and gaps.
  Use local mounts and the existing SSH log connection. Reconcile the
  terminal receipt on failure and retry. Never fail a job on sample loss.
- [x] Add a bounded GCS parallel composite mode for large files. Bind each
  source to a generation and verify server checksums before composition,
  preserve destination preconditions, remove owned components and commit
  the manifest last. Report timed phases and confirmed bytes.
- [x] Simulate two active workers, retries, gaps, transport failure, stalled
  writes, conflicts, cancellation, corruption and cleanup. Include a
  reproducible, isolated synthetic transfer comparison and pricing caveats.

### Review

Format, lint and a clean full run passed with 2,367 tests, six skips and
95.49% coverage. A 512 MiB synthetic transport comparison measured 110.9
MiB/s sequentially and 232.6 MiB/s with four parts. See docs/planning.md
for CPU, memory, operation counts and limitations. No live uploads.

### 5.14.0 – Scoped EC2 dispatch and independent targets (#321)

- [x] Resolve an explicit subnet against the inventory account, profile,
  region, allowed zone and stable AZ ID. Bind the verified facts to plans
  and refresh them before each launch, rejecting stale or changed evidence.
- [x] Read regional EC2 vCPU quotas and timestamped usage for the exact
  purchasing model and family pool. Include pending claims across zones.
  Surface missing permissions, usage, shapes and stale data as unknown.
- [x] Exhaust only approved types on definitive stockouts. Keep ambiguous
  create failures terminal. Verify ownership before scoped teardown and
  wait for confirmation. Surface limits of launcher-dependent cleanup.
- [x] Bind independent function handles to different backends and resource
  options. Preserve source binding, explicit routing and per-job policy.
  Document offline comparison, quota checks and explicit dispatch.
- [x] Exercise simulated identities, AZ aliases, quota pools, loss of
  contact, fallback, cleanup and cross-backend execution. Run formatting,
  lint, the full suite, CI and publish from clean main after merge.

### Review

Format and lint passed. The full suite passed with 2,402 tests, six
skips and 95.51% coverage. A second run of the documented scheduling
example planned local, GCE and EC2 targets with simulated provider reads.
Concurrent dispatch used independent output directories. No paid calls.
CI and publication are tracked on the release PR.

## Accelerator requirements and non-NVIDIA placement (5.15.0)

- [x] Add an immutable Accelerator requirement and Device description.
  Match kind, compatible runtime alternatives, exact feature requirements,
  count, per-device memory and optional CUDA compute capability. Make
  missing evidence explicit. Preserve the existing gpu= API unchanged.
- [x] Use GCE, EC2 and Modal device and placement rules for compatible
  CUDA models only. Resolve the same choices before planning and dispatch.
  Check pinned types, count, exclusions and retries. Never fall back to CPU.
- [x] Support ordered site declarations for Slurm typed GRES including
  non-NVIDIA GPUs and distinct non-GPU kinds. Render ROCm with Apptainer,
  CUDA with NVIDIA flags, and allow host execution for other runtimes.
  Reject unsupported combinations before staging or launching.
- [x] Show the request and selected capabilities in plans. Cover concurrent
  target handles, map, spawn, override conflicts, count, memory, missing
  runtime support, malformed site declarations and rendered job scripts.
- [x] Document capability sources and the hardware/software boundary,
  run format, lint, full tests and release through a versioned PR.

### Review

Format and lint passed. The full offline suite passed with 2,434 tests,
six skips and 95.56% coverage. The documentation example returned eligible
GCE, EC2, Modal and site-defined Slurm devices. Generated Slurm scripts
passed shell syntax checks. No hardware or provider allocations were made.
Release checks and publication follow the branch review.

## Automatic discovery and workload performance (5.16.0)

- [x] Add bounded read-only, dependency-free local probes for NVIDIA CUDA,
  AMD ROCm, Intel Level Zero and Apple Metal. Expose sanitized JSON and
  Device objects. Distinguish unsupported, missing, failed and partial reads.
  Do not infer free capacity, assigned devices or dedicated RAM from host RAM.
- [x] Collect hardware automatically on accelerator or opted-in workload
  runs in worker metrics. Preserve runtime isolation and prevent probe
  failures or missing tools from failing the job. Measure just the callable.
- [x] Add an opt-in, versioned workload key and unit count. Store successful,
  matched first attempts locally in SQLite. Deduplicate by sample ID. Exclude
  retries, stale receipts, failed delivery, unknown or mixed devices and dry
  runs. Allow explicit measurements for workloads benchmarked elsewhere.
- [x] Compare exact batch sizes and targets across families by median duration,
  observed range and throughput. Keep cold targets unknown. Use fresh samples
  only, with at least three per target before influencing price. Respect
  explicit duration ranges. Never allocate or reorder resources while planning.
- [x] Verify probes, malformed responses, worker metrics, concurrent updates,
  isolation, planning and prices offline. Smoke-test the local hardware and
  isolated wheel. Run format, lint, tests and ship via the versioned PR.

### Review

Format, lint and all 2,461 tests passed with six skips and 95.62% coverage.
A local host-mode smoke test detected Apple M1 Pro via Metal, executed
three generated job scripts without a scheduler and verified per-run
measurement capture and planning in an isolated history. This checked the
data path only. CUDA, ROCm and Level Zero probes used offline fixtures.
The release PR tracks CI and publication.

## Scheduling releases, first step (#331, #332)

Release sequence and dependencies
1. Resolve GCE CPU shape, networking and disk policy (#331, #332).
2. Expose retained GCS composite upload risk (#337).
3. Match empirical CPU targets and expand verified rates (#333, #334).
4. Reuse native and capability workers with bounded warm-up (#336).
5. Build and verify immutable GCE images (#335).

### Specification

- [x] Keep automatic CPU selection on N2. Look up explicitly selected C3/C4 VM
  capacities and fixed local SSD quantities in the published machine tables.
  Report them consistently in plans and inventory. Reject excess or unsupported
  scratch before create and preserve private networking in the gVNIC flag.
- [x] Resolve portable balanced/fast boot tiers and defaults per candidate.
  Validate explicit disk types against documented family support in the
  shared planning, matching and launch path. Preserve existing N2 defaults.
- [x] Test exact capacities, invalid requests, mixed accelerator candidates,
  create flags and cost inputs offline. Document the source differences,
  bump the version, run format, lint and tests, then release via PR.

### Review

Format and lint passed. All 2,479 tests passed with six skips and 95.63% coverage. Checked candidate-specific disk tiers, VM inventory, quota, pricing and command generation offline. Google's C3 table lists 32 × 375 GiB on c3-standard-176-lssd and allows pd-ssd. C4 uses Hyperdisk. No live VM was launched.

## GCS composite retention (#337)

- [x] Report soft-delete seconds on scoped GCS bucket reads, preserving
  unknowns for unavailable, malformed or absent policies. Keep S3 unchanged.
- [x] For composite GCS publications, opt-in metadata preflight reads only the
  target bucket policy once per bucket and profile. Use the configured storage
  credentials. Warn about possible ongoing charges for retained or unknown
  parts without blocking access, changing policy or requesting a write probe.
  Honor function env overrides and keep planning offline by default.
- [x] Test disabled, retained and inaccessible policies, redaction and read
  scope, document the public interfaces and verify the versioned release.

### Review

Format, lint and 2,493 tests passed with six skips and 95.65% coverage. The tests use fake bucket responses, including denied access, and check that ordinary planning does not request metadata.

## CPU workload estimates and regional price cards (#333, #334)

- [x] Add a canonical CPU target using logical CPU count and architecture,
  keeping machine and backend in the history key. Classify actual CPU-only
  calls during dispatch. Reject mismatched or incomplete worker evidence and
  preserve all invocation, retry and freshness gates for every target.
- [x] Match only known CPU VM shapes when planning. Include explicit EC2 C7i
  VM sizes without changing automatic selection. Unknown shapes stay unpriced
  or unmeasured where inputs are missing.
- [x] Expand the dated GCE rate table for us-central1, Hyperdisk, C3 local SSD
  totals and A3. Use supported provisioning models, keep Spot rates unknown
  and document variable rates and site overrides.
- [x] Test worker-to-plan round trips, isolation, explicit durations, total costs
  and unsupported combinations. Verify format, lint, tests and wheel packaging.

### Review

Format, lint and 2,498 tests passed with six skips and 95.64% coverage. Simulated dispatch verified exact CPU history and allocation estimates. The DWS table is a variable reference, with an eight-GPU price different from Google's accelerator table. No Spot price or capacity was inferred.

## Bounded worker preparation (#336)

- [x] Allow attached preinstalled native environments under the existing
  deletion and immutable source-image checks. Reject ad hoc native setup.
  Compile accelerator requests with the GCE resolver and validate every
  candidate against eligible labels, counts, memory and host minima.
- [x] Implement pool.warm(fn) as an opt-in Future in an active scope.
  Use the ordinary lease, placement key and ownership checks. Limit active
  warm requests, workers and deadlines. Prepare SSH and the registry base or
  isolated native import check only. Never stage code, inputs or outputs,
  call user code or claim a warm worker as an affinity producer.
- [x] Drain pending warm requests at scope exit and release failed speculative
  workers safely. Preserve existing job results on dispatch failures. Verify
  native reuse, concurrency, idle expiry, cleanup and receipt isolation with
  fake VMs, document bounds and run release checks.

### Review

Format, lint and 2,506 tests passed with six skips and 95.59% coverage. Offline VM tests verified immutable image checks, host imports, unsupported candidates, async preparation, idle expiry, close during pull, worker handoff and preservation of failed call outputs. Dockerfile builds still require staging and take place at dispatch.

## Native GCE image baking (#335)

- [x] Add an opt-in readiness.bake_native_environment Python API. Validate
  the base configuration, target, lifetime and script before creating a VM.
  Use an isolated labelled builder, a DELETE deadline, auto-delete boot
  disk and the existing GCE SSH/IAP setup. Pass user setup only on stdin.
- [x] Verify rsync, Python, runplz and requested imports before stopping.
  Capture only the owned stopped boot disk. Verify the finished image's
  numeric ID, source disk ID and operation labels. Return JSON-serializable
  native environment metadata. Optionally bind fresh readiness checks from
  the builder to the baked configuration without inventing missing evidence.
- [x] Always reconcile the builder in a finally block, including ambiguous
  creates. Recheck identity before destructive actions and verify the VM
  and disk are gone. Record pending local cleanup before creating resources,
  with an explicit recovery API for process loss during the stopped window.
  Preserve the final image and refuse foreign or unverified resources.
- [x] Exercise successful and failed control-plane operations, interrupted
  SSH and cleanup, stale ownership and JSON round trips with simulated
  cloud responses. Document cost, scope and recovery. Run the release gates.

### Review

Format, lint and 2,527 tests passed with six skips and 95.60% coverage. The first full run caught a private cross-module import, resolved by exporting the shared JSON receipt helper and GCE checks. Verified the installed gcloud flags, shell syntax, rsync and isolated local Python imports. Builder control-plane and IAP lifecycle tests used fake responses. No live GCE resources or charges were requested.

## Concurrent GCE SSH registration (#345)

### Specification

Concurrent launches from one controller can both observe a missing local key
or attempt to mutate the same OS Login account. Each VM still needs its own
authorization and identity lookup. Coordinate gcloud's SSH setup commands
across threads, including config-ssh and the identity dry run. Do not cache
a successful VM's user, route or key for another VM.

- [x] Reproduce overlapping launches and OS Login mutation conflicts offline.
  Exercise the real command and retry path with a fake subprocess and
  explicitly coordinate the interleaving. Verify both workers can proceed.
- [x] Share one process-local lock across SSH setup attempts. Release it on
  every exit and before any backoff. Bound waiting by the retry deadline.
  Keep unrelated cloud commands, VM creation, remote calls and transfers
  independent. Preserve the local dry-run guarantee and custom SSH flags.
- [x] Retry the reported concurrent mutation message within the SSH budget.
  Keep normal connection retries and surface permanent errors immediately.
  Verify exhaustion, timeout, release, public/private overlap and key routing.
- [x] Document the scope, bump to 5.21.2 and run format, lint, focused and
  complete offline tests. Prepare the release for CI and wheel verification.

### Verification update (#346)

- [x] The full run blocked on a real Docker request from the SSH credentials
  test. Select the mocked SSH backend explicitly in this test and retain its
  key and port assertions. Leave the CLI's default fan-out and its tests
  unchanged. Restart the full suite and verify that all tests finish.

### Review

Five regression cases failed on 5.21.1. All 140 focused tests passed with
the fix. A 12-worker Function.spawn check with simulated provisioning
used 25 fake gcloud subprocesses. One key was created, one OS Login
conflict recovered and all 12 workers resolved their own targets with
no overlapping writes. No live cloud resources were used.

The full run passed after isolating the SSH test in #346. Formatting and
lint passed, with 2,540 tests passed, 6 skipped and 95.59% coverage.

## GCE builder diagnostics (#348)

### Specification

Make the failing SSH stage actionable without persisting output by default
or buffering an entire build in memory. Keep sending scripts over SSH stdin.
The output of a trusted script may be sensitive. Never include its input,
the log location or the output in the baked environment or recovery journal.

- [x] Reproduce missing diagnostics and verify CLI isolation with a local
  subprocess. Check exit code, stage, timeout, invalid bytes, mixed streams,
  a long line and a large volume of output.
- [x] Drain merged stdout and stderr as the subprocess runs. Keep at most
  16 KiB and the last 60 lines for an error. Keep successful calls quiet.
  Preserve the caller's budget, interrupted-build recovery and VM cleanup.
- [x] Add optional log_path to readiness.bake_native_environment. Create it
  privately before allocating a builder and refuse to overwrite a file.
  Stream all SSH stages to that file. Test full output, failure and cleanup.
- [x] Document privacy and usage, bump to 5.22.0, run format, lint and full
  tests. Prepare a release PR with isolated wheel checks.

Follow with #349 in its own release. Validate preemptible scratch quota and
the GCE driver requirement across plans and launches, preserving image pins.

### Review

On 5.21.2 both a timeout and an exit with code 23 returned a generic
message. Guarded local SSH subprocesses now preserve both diagnostics.
All 28 builder tests passed, including mixed output, a 1 MiB line, file
permissions, write failures and cleanup. Formatting and lint passed.
The full offline run passed 2,547 tests with 6 skipped and 95.57% coverage.

## GCE scratch quota and NVIDIA driver requirements (#349, #350)

### Specification

Keep placement and dispatch consistent when GCE uses preemptible scratch
quota and when a caller requires a newer NVIDIA driver. No implicit cloud
queries or guesses from a container tag. The builder diagnostics release
precedes this change.

- [x] For attached Local SSD on Spot and Flex-start check regional
  PREEMPTIBLE_LOCAL_SSD_GB in addition to the existing machine-family check.
  Account for rounded capacity and outstanding claims across families in
  the same region. Preserve on-demand, bundled storage and EC2 behavior.
- [x] Mark unavailable Cloud Quotas metrics on a successful regional
  inventory read as cloud_quotas_unobserved (#350). Missing measurements
  remain unknown, zero quota is exhausted and failed reads stay distinct.
  A quota value alone cannot establish current usage.
- [x] Add GcpConfig.minimum_driver_major as an opt-in hard floor. Select
  an appropriate image family and project for default GPU placements,
  including Ubuntu 24.04 NVIDIA 595. Keep existing defaults without the
  option and preserve native and custom pins. Reject a known conflict or
  unsupported automatic choice before creating anything. Match readiness
  receipts to the effective image and validate actual GPU driver versions
  on SSH before dispatch and warm-up.
- [x] Test offline plans, launch commands, probes, mixed placements, driver
  failures and quota reservations. Document scope, bump to 5.23.0, run
  format, lint and the full suite before a separate release PR.

### Review

G4-48 and G4-96 Spot and Flex-start requests incorrectly fit a zero
preemptible SSD quota before this change. All 160 focused tests passed,
including shared reservations, missing measurements, quota exhaustion,
image selection, fallback, readiness and driver rejection before staging.
Three G4-96 dry runs verified eight disks and the R595 image without
starting subprocesses. Formatting and lint passed. The offline suite passed
2,569 tests with 6 skipped and 95.59% coverage.

The #350 marker lets callers identify unavailable dimensions. It does not
fetch live Cloud Quotas usage. Local gcloud needs reauthentication, so
live quota reads, GPU boots and application compatibility remain unverified.

## GCE default images, Docker wait, and standalone native runs (#354, #356, #357, v5.23.1)

- [x] Replace deleted `common-cu123-py310` default with `None` auto-selecting
  `ubuntu-2404-lts-amd64` (`ubuntu-os-cloud`) for CPU and R580/R595 for GPU (#354).
- [x] Fix `ensure_docker()` timeout race with POSIX-sh `docker_wait_script()`
  reserving a fallback cushion and fast-pathing when `cloud-init` is idle (#356).
- [x] Support standalone script directories without `pyproject.toml` in
  `run_native()` while installing `runplz` into the worker venv (#357).

## Non-catalog CPU quota, high-core AMD shapes, and GCE DNS resilience (#353, #355, v5.24.0)

- [x] Guard GPU quota metric generation in `quota.assess()` so non-catalog CPU
  shapes never emit `NVIDIA_None_GPUS`, and add `c2d-standard-112`,
  `n2d-standard-128`, and `n2d-standard-224` to `GCP_CPU_SHAPES` (#353).
- [x] Add `GcpConfig.dns_fallback_nameservers`, worker DNS probing and atomic
  `/etc/resolv.conf` fallback in GCE `verify_worker`, read-only `check_vpc_dns` /
  `runplz doctor`, and bounded transient DNS/connection retries in `runplz.storage` (#355).

## Docs and high-core CPU list prices (v5.24.1)

- [x] Update `docs/backends.md` and `README.md` for auto-selected GCE images,
  `dns_fallback_nameservers`, high-core AMD CPU shapes, and `runplz doctor`.
- [x] Add verified `us-east1`/`us-central1` Linux on-demand list prices for
  `c2d-standard-112`, `n2-standard-128`, `n2d-standard-128`, and `n2d-standard-224`
  in `runplz/prices.py` with regression coverage in `tests/test_cpu_history.py`.

## Verified publication recovery and local transfers (#362–#366, v5.24.2)

### Specification

- [x] Reproduce the five reports offline on 5.24.1. Cover missing members of
  a pair, changed bytes, filtered and complete archives, destination changes,
  conditional races, bounded reads and conflicting data and manifests.
- [x] Stage local writes in the destination directory, hash in bounded blocks,
  check source stability and pins before commit, clean up failures, and
  return metadata for the staged inode. Use atomic create and synchronize
  version comparisons with replacements across threads and processes.
- [x] Snapshot selected relative paths, sizes and SHA-256 values before
  transferring anything. Preserve the intended set on failed receipts.
  Bind retries to the resolved attempt prefix, profile, volume, isolation
  and selection. Reject ambiguous legacy retries and duplicate names.
- [x] Share upload, verification and manifest-last commit logic across worker
  and durable recovery. Choose sources by coverage, reuse verified targets,
  reject missing or changed inputs, and require explicit overwrite for
  collisions. Bound cross-provider downloads and verification reads, using
  temporary disk for providers that require a seekable upload path.
- [x] Document compatibility and storage tradeoffs, bump the patch version,
  run format, lint, focused tests and the complete offline suite. Review
  the diff and check both release distributions.

Release via a linked PR after CI, then run deploy.sh from clean main,
verify PyPI and the tag, and review the remaining issues.

### Review

On 5.24.1, all 11 original transfer regressions and 28 recovery cases
failed. A 16 MiB local transfer allocated over 16 MiB. With 5.24.2,
local materialize, put and copy each peaked below 150 KiB on both 16 and
64 MiB files. Rebuilding from a memory provider to local storage used
about 8.1 MiB in both cases. Measurements used tracemalloc.

Formatting and lint passed. The first parallel suite exposed an unrelated
builder timeout (#368). Its isolated rerun and the full offline rerun passed
(2,648 passed, six live-cloud tests skipped, 95.66% coverage). Two additional
source-pin tests bring focused coverage to 137 passing tests. Both release
artifacts passed Twine checks and 57 tests passed against the isolated wheel.
SSH remote conditional writes are tracked separately in #367.

## Conditional SSH uploads and deterministic builder timeout tests (#367, #368, v5.24.3)

### Specification

- [x] Reproduce the check-then-replace race, ignored version and staging
  collisions on 5.24.2. Run the emitted Python commands against a temporary
  filesystem for rsync and SFTP. Check the real SSH harness too.
- [x] Give every transfer a unique sibling staging path. Verify staged content
  and return metadata for the uploaded object. Use atomic hard-link creates
  and lock all replacements through the remote version comparison. Report
  typed conflicts without retrying them. Clean up only this writer's stage
  after upload, verification or commit failures.
- [x] Return usable current-object versions on stat and put, and honor
  pins when reading. Preserve no-agent-forwarding and host-key settings.
  Cover competing writers, stale, missing and changed objects, interrupted
  transfers, paths with spaces and directory listings. Fix the invalid
  list command and check rsync compatibility found during verification.
- [x] Reproduce a timeout before the local fake SSH child produces any
  output. Use a child readiness signal to separate startup from the actual
  timeout. Retain the real subprocess deadline, output assertion and budget
  in production. Repeat the regression under parallel load.
- [x] Document the remote requirements, bump to 5.24.3, run format, lint,
  focused and full tests, check the built package and review the diff.

Land via linked PR and CI, then deploy from clean main and verify PyPI,
the remote tag and follow-up issues.

### Review

5.24.2 failed 18 new conditional-write and cleanup cases. Executing the
original listing script exposed #370, and the system openrsync client
rejected protected arguments (#371). The private SSH server passed both
rsync and SFTP tests on 5.24.3, including racing creates, conditional
updates and directory downloads with spaces. A lost commit reply never
replays the mutation. Cleanup is best effort if SSH remains unreachable.

Delaying fake SSH output past one second reproduced #368. The synchronized
test passed on all eight workers together with the same one-second deadline.
Production timeouts and capture are unchanged. Format and lint passed.
The full suite passed 2,673 tests with 95.70% coverage and six opt-in
live-cloud skips. Both distributions passed Twine checks. All 65 packaged
Python files matched the checkout and 56 focused tests passed from the wheel.

## Reliable publication, downloads and source staging

- [x] Reproduce #361, #373 and #377–383 offline with real files, simulated
  transfers, competing writers, JSON receipts and Git selections. Record
  behavior before and after. Keep live provider launches out of tests.
- [x] Use a single final file commit for local downloads, SSH, HTTP, mirrors
  and object stores, including accelerated transfers. Create exclusively
  unless overwrite is explicit. Stream HTTPS to staging with bounded memory,
  length and digest verification, and cleanup on error. Distinguish a missing
  SFTP directory from an empty one. Normalize source-relative sync paths.
- [x] Reserve the root publication marker before transfer. Use lossless
  paths for accepted receipt entries, reject unsupported paths before I/O,
  and bind retry to non-secret destination identity. Verify the live marker
  and inventory of explicitly requested published destinations. Report
  missing or changed data, preserve subset retries and healthy idempotence.
- [x] Validate the entry script against the source snapshot before remote
  allocation. Never expand an ignored tree into a blanket upload. Cover
  ignored roots, excluded scripts, valid subdirectories and non-Git staging.
- [x] Document behavior, integrate 5.25.0, bump to 5.25.1, review the
  diff, run format and lint, and verify distribution contents.

Release gates are the full local test suite and CI, a linked PR, deployment
from clean main, confirmation on PyPI and GitHub, and follow-up triage.

### Review

The original regressions failed on 5.24.3. The shared writer brought a
synthetic 32 MiB HTTPS download from 67.9 MiB to about 0.1 MiB in traced
allocations. Six competing processes produced one complete file, five
conflicts and no leftover staging files. Worker and credential changes
keep the original profile binding, while a redirected root fails before
any writes. Stale published objects and markers now block requested retries.
Older named-profile receipts without the binding remain collectable.

The full run exposed missing entry scripts in simulated dispatch tests
and a fabricated Git directory in a fanout test. Both fixture patterns
now create valid inputs. Format, lint, 464 backend tests and the targeted
62-test fanout and recovery run passed. Twine checked both distributions,
all 65 packaged modules matched the checkout, and 104 tests passed using
the wheel. The PR and release logs record full-suite and CI results.

## 5.25.2 — Verified transfers and structured run outcomes

- [x] Reproduce #386–393 on 5.25.1 with offline HTTP bodies, changing
  validators and cache roots, aliased output directories, actual launch
  records and controlled provider probes. Keep the cloud guard in place.
- [x] Make whole-object HTTP response checks shared by full S3 reads and
  streamed downloads. Check status and declared size before commit. Apply
  the same HTTPS version rule to HEAD, full GET and ranged GET. Preserve
  redirects, byte caps, HTTP error handling and temporary-file cleanup.
- [x] Bind each cache fill and partial to one source, validator and length.
  Invalidate incomplete or changed transfers before cache promotion. Reuse
  bounded streaming for lengthless HTTPS. Preserve resume budgets, offline
  hits and digest checks. Share non-secret location identity with publication
  and reject overlapping manifest targets before writing, including retries.
- [x] Replace stdout parsing with structured backend probes used by the CLI
  and reattach. Keep exact exit codes and keep paths and diagnostics out of
  classification. Use one GCP publication recovery decision for status and
  polling, requiring evidence for required outputs and surfacing optional
  failures separately. Check missing evidence and unsuccessful compute.
- [x] Preserve compute exit codes in new and rebuilt manifests (#394).
  Accept older matching manifests that lack the field. Check failed jobs
  through the original receipt, recovered receipt and detached wait.
- [x] Document the cache migration and recovery contract, bump to 5.25.2,
  review the diff and run format, lint, type and wheel checks.
- [x] Gate merge on the full offline suite and PR checks. Deploy from
  clean main and verify PyPI, the tag, CI and linked issues.

### Review

The eight initial reproductions gave 32 failures and 10 passing controls
on 5.25.1. Recovery also lost exit code 137 in a separate local round trip.
The fixed round trip returned 137. Real stdlib HTTP truncation preserved
the old file. A generated 32 MiB lengthless cache fill peaked at 146 KiB
of traced allocations, down from 64.1 MiB. Twine and pip checks passed.
All 66 modules matched the wheel and 222 tests passed from that wheel.
The PR and deployment logs record the full-suite and release checks.

## 5.25.2 offline audit

- [x] Exercise output identity with distinct manifest paths and intersecting
  physical files. Compare fresh delivery with immediate retry or collection.
- [x] Use local files and in-memory HTTP responses to test interrupted cache
  fills, byte budgets, wrong response ranges, and memory for cross-provider copies.
- [x] Compare job handles with durable state on failed or interrupted local runs,
  lost connections, and remote job teardown. Do not provision infrastructure.
- [x] Recheck findings against tagged code and existing tickets. File reproducible
  defects with minimal examples and recommend a fix order. No release changes.

### Review

Verified #396–404 on the tagged checkout and on the extracted 5.25.2 wheel.
The 146 focused tests passed, including existing disconnect and teardown
coverage. New probes used local files, simulated provider transports and
controlled dispatch failures. No cloud infrastructure was provisioned.
Prioritize S3 operation results, actual upload bytes, destination collisions
and range pins (#396–399), then invocation-scoped state (#400–401) and
verified partials, bounded copies and mirror budgets (#402–404).

## 5.25.3 — Verify transfer results and isolate run attempts

- [x] Convert the offline reproductions for #396–404 into failing tests on
  5.25.2. Use temporary local and shared roots, controlled transports, and
  the real dispatch and reattach APIs. Keep the live-cloud guard enabled.
- [x] Validate S3 completion and copy XML before accepting a commit (#396).
  Check each upload against its preflight digest and size using the exact
  ordered bytes submitted once, independent of part retries (#397). Reject
  inconsistent versions, intervals and lengths on S3 reads (#399).
- [x] Preflight resolved output objects, including all payloads and markers,
  before publication and subset retry. Account for nested prefixes, shared
  filesystem aliases, and independently valid layouts (#398).
- [x] Respect failed dispatch evidence even when no worker started (#400).
  Isolate receipt metrics across attempts and preserve fresh backend
  accounting and execution details (#401).
- [x] Verify partial bytes against a rolling checkpoint hash (#402). Stream
  unknown-size cross-provider inputs through verified staging (#403).
  Enforce mirror transfer budgets or reject before I/O if the provider
  cannot guarantee the cap (#404).
- [x] Review compatibility and document behavior, bump the patch version,
  run format, lint, focused tests and packaged-wheel checks.

Release gates are the full suite, PR checks, merge, clean-main deployment,
tag and PyPI verification. Record those results on the PR.

### Review

The 5.25.2 baseline failed 26 of 30 new regression cases. All 30 now
pass, along with the obstore snapshot test. The 213-test focused run
passed. Twine checked both distributions, all 66 modules matched the
checkout, and 320 tests passed from the wheel. Lengthless HTTPS copies
peaked at 0.14 MiB of traced allocations over inputs from 4 to 32 MiB.
The 32 MiB baseline peaked at 64.07 MiB. Use the explicit localhost SSH
harness for release verification after the Docker helper stalled (#405).

## 5.25.3 offline audit

- [x] Check current issues and review recent changes on the clean release.
  Run focused tests as controls. Keep all experiments isolated from cloud
  services, the user's checkout and shared environments.
- [x] Trace metadata and content identity across provider reads, copies,
  publication and retries. Perturb a single response or input per probe.
  Compare persisted bytes and reported success with the requested source.
- [x] Compare local dispatch and reattachment against the latest attempt,
  including failures before and after worker execution. Inspect how cache
  and output paths are shared across separate invocations.
- [x] Reproduce confirmed defects with controls on the tagged source and
  release wheel. Check for duplicates and file concise issues with evidence.
  Record the review and prioritize fixes. This audit makes no code changes.

### Review

The 200 targeted tests passed, including local reattachment after failed
dispatch and reuse of a job directory. Ten additional failure cases were
reproduced both on the tagged checkout and on the extracted 5.25.3 wheel
whose digest matched PyPI. The tests used temporary files, simulated HTTP
responses and controlled local backend calls. No cloud jobs ran.

Prioritize checkpoint root isolation (#407), consistent reads and copies
(#408–412) and canonical publication targets (#413). Share attempt setup
across dispatch paths (#414), enforce byte limits before reading (#415)
and recognize atomic checkpoint replacement during final sync (#416).
All ten reports are open with reproduction steps. #405 remains separate.

## Reliability releases after 5.25.3

### 5.25.4 — Checkpoint recovery and retry dispatch

- [x] #407. Treat object-store checkpoint roots as directories across all
  listing pages. Never flatten a neighboring key into the requested tree.
  Keep local path semantics and test nested, sibling and empty prefixes.
- [x] #414. Use one attempt loop for remote, spawn, map and starmap. Apply
  the effective checkpoint policy on the first attempt and every retry.
  Preserve detached launch, escalation, backoff, metrics and cleanup rules.
  Give shards stable subdirectories under the checkpoint root.
- [x] #416. Detect replaced checkpoints even if their length and mtime
  match. Preserve the fast path for unchanged files and retry failed puts.
- [x] Compare regression cases with 5.25.3 and check worker environments,
  real local sync and simulated object-store restoration.

#### Review

Ten of thirteen new cases failed on 5.25.3. All thirteen and the broader
172-test selection now pass. The same attempt loop handles all four entry
points. Real disk replacements and two-page S3 and GCS listings exercise
checkpoint identity. Release checks are tracked on the PR.

### 5.25.5 — SSH integration setup

- [x] #405. Give Docker setup and teardown bounded subprocesses with step
  diagnostics and unique resources. Keep explicit Docker strict. Permit
  a visible localhost fallback in auto mode. Simulate a stalled helper
  offline and keep CI exercising both real SSH backends.

#### Review

The twelve harness and script tests pass. A fixture starts a blocking
helper under a mock Docker executable with a 200 ms deadline. Separate
tests cover cleanup after a partial start and auto versus explicit mode.
Docker uses a unique local image and a loopback-only port per session.
The Linux container job exercises the real CLI on CI.

### 5.25.6 — Transfer integrity and publication identity

- [x] #408, #411. Route copies without a stable identity through a single
  bounded stream. Verify pinned digests before changing a destination and
  preserve write conditions, cleanup and bounded memory.
- [x] #409, #410. Share GCS response checks across streams and buffered
  reads. Reject contradictory generations and incomplete objects before
  commit. Invalidate prior unverified cache entries.
- [x] #412. Follow GCS rewrite continuations to a confirmed completion,
  preserve preconditions and reject invalid or stalled responses.
- [x] #413. Compare canonical provider locations across publication plans
  including manifests, payloads and retries. Keep configuration identity
  checks for retry and preserve independent storage endpoints.
- [x] #415. Enforce transfer limits before unsafe reads. Verify behavior
  when an HTTP server ignores Range and ensure verified hits work offline.

#### Review

The 331 targeted tests passed, including all 33 new transfer cases and
an optional obstore copy check. Twenty-two of the first thirty cases
failed on the previous tree. Valid requests preserve conditions and
invalid responses leave old files intact. The cache key changes for
digest-free GCS references and staged copy costs are documented.

For each release, update docs and version, run format, lint and the full
test script, check CI, merge the tested tree and run deploy.sh from clean
main. Verify both PyPI files and the tag. Record release gates on each PR.

## 5.25.6 follow-up review

- [x] Compare documented guarantees with publication retry, checkpoint dispatch and storage behavior.
- [x] Exercise counterexamples off cloud with small disposable fixtures and positive controls. Verify any issue against the released package.
- [x] Check for duplicates in the tracker, file confirmed bugs and summarize severity, scope and limits.

This is an audit only. Keep the main checkout unchanged. Test failures should demonstrate user-visible behavior on valid inputs and separate the source of the failure from the symptoms.

#### Review

Filed #420–429 against the PyPI wheel after checking its digest. The most
urgent work is to prevent cleanup of shared job directories, bind storage
operations to effective endpoints, and isolate checkpoint staging. The
other findings concern range consistency, filesystem name equivalence,
Drive mounts and repeated fallback downloads. Simulated providers, local
files and Colab dry runs kept all tests offline. Cleanup was intercepted.
No production changes were requested for this review.

## Reliability wave starting at 5.25.6

Keep the current public methods and options. Put invariants at the point
where the program has enough information to enforce them. No new user
flags. Use offline reproductions, real local files and injected transports.

- [x] 5.25.7 — #426, #421, #427, #428. Validate attempt directories once
  for spawn, map and starmap. Permit cleanup only in a dedicated child.
  Give managed checkpoints a fresh restore area. Leave explicit worker
  directories under caller control. Resolve Drive at the effective mount.
  Reject ambiguous sync paths before the first write or state change.
- [x] 5.25.8 — #420, #425, #424. Resolve the effective storage service
  consistently for cache entries, retries and retention. Compare local
  destination aliases according to the actual filesystem. Test both kinds
  of case sensitivity and a changed endpoint with no live cloud requests.
- [x] 5.25.9 — #422, #423. Share the immutable-version rule and compare
  ranged responses with the expected whole size before any commit.
  Check resumed and fresh downloads and copies. Avoid reusing unsafe hits.
- [x] 5.25.10 — #429. Allow a single streaming full download if a server
  ignores Range and fallback is enabled. Bound memory, preserve byte
  budgets and verify version, size and digest before publishing.

For each PR, reproduce failures, verify controls and prior behavior, update
docs and version, run format, lint, tests and CI. Merge only the tested
tree. Deploy from clean main. Verify tags, PyPI artifacts and the remaining
issue queue. Record the results on each PR and summarize below.


### 5.25.7 review

All 17 new regression cases failed on 5.25.6. All 227 focused cases
passed with the changes. The retry test also checks that failed output is
preserved. Restore errors now stop the attempt before sync starts.

### 5.25.8 review

Nine cases reproduced endpoint drift, incorrect expiry eligibility and
case aliases on macOS. All 137 focused cases passed after keeping profile
name validation ahead of provider resolution. No live delete was issued.

### 5.25.9 review

The 12 new tests reproduced the mixed S3 null version, contradictory
totals on a second range and resume, and replacement of a local file.
All 150 targeted cases passed. The shared reader keeps the declared total
for cache and copy verification without changing the provider signature.

### 5.25.10 review

Eight of the first 11 cases reproduced repeated transfers or unsafe
fallback behavior. The final 16 cases pass in a 397-test selection.
For 8,388,609 bytes, cache GETs fell from nine to one and copy GETs from
two to one. Tests include loss of range support partway through resume,
truncation, changed versions, excess content and a digest mismatch.

### Compatibility follow-up

- [x] #434. Restore WorkerPool.archive_attempt(path, attempt), share the
  archive operation between both retry paths and compare signatures with
  5.25.6. Test the method with real local files before shipping 5.25.10.

The compatibility test reproduced AttributeError before the fix. The
original method now archives the failed directory and updates the index
under the pool lock. Both retry paths use the same rename operation.

## 5.25.10 core review

- [x] Compare documented behavior with dispatch, retry, worker and result-handling code.
- [x] Exercise valid inputs and counterexamples on the published wheel with local
  temporary files, deterministic coordination and a fake backend. No real jobs.
- [x] Check existing issues, file confirmed failures with controls, then prioritize
  shared fixes that keep the current API readable. Keep production files unchanged.

### Review findings

Reproduced eight bugs and one preflight gap on the 5.25.10 wheel after
checking its SHA-256 against the published release metadata. Used temporary
local destinations, fake backend calls and simulated Docker commands.
No real jobs were submitted. Verified the titles, bodies and open state of
pirl-unc/runplz#435 through #443.

- Prioritize private attempt directories and result ownership (#435, #436).
- Capture the binding, validated inputs and prepared image at submission
  (#437, #439, #442, #443). Keep the public call methods unchanged.
- Separate job retries from receipt persistence and preserve resource
  minimums (#438, #440). Treat cancellation as completion in gather (#441).

Review only. No production changes, PR or release.

## Core reliability releases

Keep the public App and Function methods and the usual collection paths.
Exercise each counterexample offline against the prior behavior, then test
the shared boundary. Release the following changes in dependency order.

- [x] 5.25.11 (#435, #436). Give attached jobs exclusive output ownership.
  Use fresh directories for overlapping calls and reused shards. Keep a
  private source for each local publication attempt and collect into the
  requested path without clearing it. Test overlaps, retry, stale files,
  public receipts, dry runs and unrelated sentinels.
- [x] 5.25.12 (#437, #439, #442, #443). Capture the bound app, function,
  arguments and prepared Docker image at submission. Bind arguments and
  validate RPC dictionaries before work starts. Exercise rebinding,
  interleaved builds, mixed dictionary keys and invalid batches.
- [x] 5.25.13 (#438, #440). Separate backend failure from postprocessing.
  Preserve primary errors and monotonic resource requests. Count calls on
  write failures and check caps below, equal to and above the current floor.
- [x] 5.25.14 (#441). Wait on public future completion with one deadline.
  Cover queued cancellation before and during gather, live siblings,
  ordering, duplicates and ordinary timeout behavior.
- [x] Run format, lint and the offline suite per change. Track CI, merge,
  clean-main deployment, artifact verification and open issues per release.

### 5.25.11 review

Four cases failed before the change. The same three event-controlled
overlaps and local publication retry now pass with independent results
and receipts, a current-only publication and an intact sentinel. All
105 focused tests passed. Collection preserves prior files and requires
a separate mount for input volumes when publishing locally.

### 5.25.12 review

The original queued call consumed changed arguments, environment and
backend. The original Docker launch reused the last tag. Nine failing
cases exercise these races, unbindable calls and loss of nested keys.
The new tests also cover Python call shapes and a malformed build ID.
Existing public method signatures remain unchanged. Local reuse now
requires an inspectable image. RPC dictionaries require string keys.

### 5.25.13 review

Four original failures reproduced. The focused suite passed 324 tests.
A launcher receipt gets one additional atomic write on I/O failure.
A persistent failure is terminal even with broad retry policies. A
simultaneous backend error stays primary. Memory escalation now follows
the same increase-only rule as disk escalation. Tested the real filesystem
conflict, bad result decoding and caps below, at and above the request.

### 5.25.14 review

A queued cancelled future previously caused a timeout while another
task occupied the only worker. Future.exception() already wakes on
cancellation and returns task exceptions. Using that public wait
primitive avoids callback registration and cleanup on timeout. The
second pass preserves result order, exception identity and duplicates.

The combined tree passed formatting, lint, type checks and 2,919 tests
with 95.84% coverage. Six live tests were skipped. Compared with 5.25.10,
all 107 existing public signatures in the affected modules are unchanged.
Six independent processes sharing the output root returned six distinct
values, directories and receipts. For final release status use the merged
PRs, tags and published distributions.

## 5.25.14 follow-up audit

- [x] Trace result, retry, publication and lifecycle ownership across overlapping
  and sequential jobs. Review worker-side exit behavior and cancellation.
- [x] Reproduce candidates on the verified wheel with isolated temporary paths,
  in-process backend doubles and controlled ordering. No real cloud jobs.
- [x] Cross-check the tracker. File distinct confirmed failures with controls
  and identify the smallest shared fixes. Keep production code unchanged.

### Follow-up review

Filed #448–#459. Prioritize binding live actions and collection to one
job, retaining authoritative scheduler outcomes and keeping backend
collection errors outside compute retries. Test ancestor ownership and
volume isolation. Restore checkpoints from complete listings into
distinct paths, track unchanged files, and protect the validated RPC
fields. Used the matching published wheel, no live scheduler, provider
or Docker actions. This audit changes no production files.

## Runplz 5.25.15–18 reliability plan

Preserve existing call signatures. Use shared checks at the boundaries
where a validated call becomes worker inputs, execution becomes delivery,
a listing becomes files, and a path becomes an action on a specific job.

- [x] 5.25.15 #457. Reserve the bootstrap identity, arguments and owned
  paths across env, secrets, overrides and backend preparation. Reject a
  collision before submission. Keep documented tuning fields available.
- [x] 5.25.16 #448 #451 #452 #458. Require evidence of Slurm completion,
  preserve explicit failure and uncertain states, and prevent resubmission
  on backend collection errors. Give attached Modal volumes a path per
  attempt. Keep process outcomes separate from callable metrics.
- [x] 5.25.17 #454 #455 #456. Validate whole listings and local path
  uniqueness before materialization. Only sync changed checkpoint files
  and protect concurrent updates using provider versions where supported.
- [x] 5.25.18 #449 #450 #453 #459. Pin handles to a job and provider,
  tie collection to current receipts, and establish ownership before work.
  Reserve directory subtrees across retries without moving another job.
- [x] Repeat the offline reproductions and review public behavior. Run
  format, lint and full tests per PR, then CI, clean-main deployment,
  package verification and the final tracker review. Never launch live jobs.

### 5.25.15 review

Shared dispatch checks reject all ten owned fields and leave tuning keys available. 136 focused tests passed, including the detached backend guards.

### 5.25.16 review

195 focused tests passed, including delayed and missing accounting, terminal failures, one submission on collection failure, distinct Modal volume paths for overlapping calls and map shards, and required versus optional publication outcomes.

### 5.25.17 review

118 focused tests passed. Invalid listings stop before downloads, bootstrap and final sync. Collection and restore share filesystem preflight. Unchanged checkpoints produce zero writes. Changes use conditional writes when supported and conflicts follow the existing sync warning policy.

### 5.25.18 review

602 focused tests passed, including both nested start orders, retention of the earlier run for explicit recovery, a failed local receipt write, and job substitution at the backend read for poll, wait, collect and kill. Existing public signatures were checked against 5.25.14.

All 16 original offline reproductions passed against the combined source. The first three PRs passed their local and remote checks. The final PR repeats those gates, including the documented recovery behavior, before the release is checked against the published wheel.

## 5.26.0 backend discovery (#467)

- [x] Expose frozen BackendAvailability records and detect_backends() for every
  registry entry. Use fresh environment, bounded local file reads and PATH
  checks only. Respect the selected Modal profile and config path. Never
  include credential values, raw parse errors or provider output in reports.
- [x] Resolve explicit names before RUNPLZ_BACKEND, then scan the caller's
  ordered candidates with Modal first by default. Validate names, report
  exhausted choices, and leave dispatch and application config untouched.
  Only verify locally plausible candidates on request, with timed,
  non-provisioning checks and no interactive input.
- [x] Exercise the public contract with isolated synthetic profiles, no
  network or subprocesses in offline mode, stubbed verification, and a
  local timing check. Document limitations, update the API table and bump.
- [x] Run format, lint, tests and review the diff. Track CI, deployment
  from clean main and distribution verification on the PR.

### 5.26.0 review

All 244 focused tests passed. The full suite passed with 3,016 tests,
6 skips and 95.84% coverage. With an isolated home, a synthetic active
Modal profile and tools on PATH, the first detection across nine backends
took 2.11 ms and the median over 501 calls was 0.47 ms. Provider queries
were stubbed. No live jobs were launched.

## 5.26.1 pooled worker cleanup (#464)

- [x] Trace warm-up, failed leases, ordinary retirement and GCE deadline
  creation. Both the deadline and the error path force a stop for a job.
- [x] Keep the default disk recovery policy. Add strict boolean options
  to WorkerReuse and App.reuse_workers. With preserve_on_error=False,
  respect the effective on_finish at provider expiry and on failures,
  including timeout, interrupt and unconfirmed publication. Keep ownership
  checks and honor an explicit stop policy.
- [x] #469. With single_use=True, hold a warmed VM until a matching job arrives
  or it expires. Retire it immediately after that job. Keep cleanup in
  the active job's receipt and isolate unrelated idle worker retirement.
- [x] Check plans, GCE arguments, receipt state and teardown calls with an
  offline VM. Check validation, retries, defaults and uncertain identity.
  Document the risk of losing uncollected files, bump the version, run
  format, lint and full tests, then track CI and deployment on the PR.

### 5.26.1 review

Reproduced #469 by advancing a fake clock through worker expiry during
a call. The group counted one GPU after successful deletion and now
counts zero. Eviction leaves the next worker allocated. Checked warm and
cold cleanup, success, timeout, interruption, required delivery failure,
explicit stop, default preservation and identity mismatch. All 175 focused
tests passed. Format, lint and the full suite passed with 3,029 tests,
6 skips and 95.85% coverage. No live cloud workers were launched.

## 5.27.0 Modal rates and multi-wave estimates (#471)

- [x] Check the Modal Functions list prices, CPU units, resource floors,
  GPU aliases and billing assumptions against the provider docs. Trace
  worker selection, memory conversion, map concurrency and transfer locality.
- [x] Bundle a dated modal/default/on_demand card with per-second rates
  and source. Use the resolved GPU order and count, physical CPU cores
  converted to vCPUs and MiB-rounded requested RAM. Leave actual location
  unknown. Keep site cards authoritative and missing components unknown.
- [x] Preserve per-call candidate estimates. Add a summary across alternative
  placements for n_shards and max_concurrency, defaulting to the map limit.
  Multiply USD by shard count and elapsed time by the number of batches.
  Sum sequential waves and use the longest parallel branch per wave.
  Propagate missing bounds separately for compute, transfer, total and time.
- [x] Expose the shard options in the plan CLI, cover Python and CLI behavior
  offline, update the guide and bump the version. Verify custom billing
  increments, fallback choices, unknown transfers and mixed backends.
- [x] Run format, lint and the full suite. Review the diff and record findings
  here. Track the final test run, CI, merge and clean-main release on the PR.

### 5.27.0 review

Reproduced unknown CPU, L4, A10G and H100 costs before the change. The
first full run caught a missing public export for the shared map limit.
Declared the export and included the price module in the API checks.
Format, lint and all 372 focused tests passed after the fix.

Checked 35 shard count and concurrency pairs
against independent cost and time calculations. The guide example gives
210–400 seconds for 86 shards. A 501-shard offline plan gave the same
totals and date after a JSON round trip of the rate card. No provider
jobs were submitted.

## #477 Prewarm ownership verification leaks a GCE worker

Owner is Codex. Goal is to prevent a failed boot from stranding its replacement
or blocking the next warm request. Depends on the existing launch labels,
numeric ID, confirmed deletion and worker pool lease. No downstream changes.

- [x] Trace the reported insert and delete operations and the release callback.
  The replacement started four seconds after deletion and had a new ID.
  Both inserts were Flex-start and had the launch label.
- [x] Reproduce with an offline provider and real identity checks for both
  Flex-start and ordinary creates. Exercise a full warm lease and retirement.
- [x] Recheck identity before dead-boot cleanup (#478). Only replace after verified
  deletion. Start the replacement with fresh identity, preserving all pins
  within one launch and keeping receipt metadata in sync.
- [x] Reconcile uncertain creates and failed ownership reads before teardown
  across GCE modes. Require exact name, launch labels and numeric identity.
  Fail closed on ambiguity, preserve explicit cleanup policies and avoid
  job replay or a second create on lost responses.
- [x] Shorten stalled prewarm ownership and SSH waits (#479). Preserve explicit
  shorter waits, Flex-start queue semantics and ordinary job budgets.
  Test with a fake clock, timeouts, cancellation and foreign identities.
- [x] Document behavior, bump the patch version and run format, lint, tests
  and downstream compatibility checks. Review the diff and record evidence.
  Track green CI, merge and clean-main PyPI deployment on the PR.

### 5.28.2 review

The original verifier rejected four of four simulated replacements across
ordinary and Flex-start allocation with and without prewarming. It compared
the new worker to the deleted worker's numeric ID. The same stale ID blocked
Flex-start cleanup. A failed confirmation could also cause two delete calls.

Replaying the event stream exposed two more failures in #478. The monitor
carried the release across placements and could hide a failed deletion
behind an earlier success event. Both replay cases now pass. A live
replacement counts as one GPU and failed confirmation stays visible.

The regression tests now use distinct provider IDs and exercise the real
verifier. They cover lost and incomplete responses, foreign identities,
SSH stalls, scope exit and deletion that cannot be confirmed. Format and
lint and 83 focused tests passed. Two downstream prewarm controller tests
passed using the checkout. The full suite results are tracked on the PR.
Only existing provider operation and audit records were read. The tests
created no cloud resources. See [PR #481](https://github.com/pirl-unc/runplz/pull/481)
for CI and release evidence.

## #489–#496 · Worker execution, VM limits, planning and CLI contracts

Owner is Codex. Goal is reliable admission, dispatch and preview with accurate
examples. Depends on the 5.29.2 bootstrap protocol and 5.29 VM pools. Preserve
existing worker environment keys, compatible scripts and pool limit spelling.

- [x] Reproduce the eight findings against 5.29.2 with local scripts and the
  offline VM fixture. Verify the existing focused tests pass.
- [x] Stop admissions on failed retirement, share effective placement logic,
  and accept max_workers alongside the existing pool limit.
- [x] Validate worker and driver targets, separate CLI argument scopes, fix CPU
  overrides and keep JSON reports parseable. Test collisions and lazy bodies.
- [x] Verify standalone examples, reorganize the guides and check links.
- [x] Run format, lint, tests and downstream compatibility checks. Track the
  full loopback run and release evidence on [PR #497](https://github.com/pirl-unc/runplz/pull/497).

Verified offline eviction, idle expiry, single-use admission and queued waiters.
Planner and worker tests passed, including a shorter binding deadline. The
CLI and bootstrap tests covered both registration styles, parsing and JSON.
All 47 Python snippets parsed and all 36 local document links resolved.
Format, lint and two downstream prewarm controller tests passed. The README
worker returned the expected 250 steps from a fresh directory. Both offline
5.30.0 distributions passed Twine validation and the built wheel passed an
isolated import and pool limit check.

The sandbox run passed 3,139 tests with 22 skips and 95.66% coverage. Five
prestage fixtures could not bind localhost. They passed in the earlier 255-test
worker and planning run with loopback enabled. GitHub main and PyPI both
reported 5.29.2 when the branch was pushed. The [PR checks](https://github.com/pirl-unc/runplz/pull/497/checks)
cover Python 3.10 through 3.12, two Modal SDK ranges and Docker SSH.
Require a green full run and CI before merge, then verify the
[5.30.0 release](https://pypi.org/project/runplz/5.30.0/) against its built files.

## #503 and #504 · GPU Docker setup and host collection

Codex owns the 5.30.2 patch. The goal is to run GPU shards and collect
their results across the Docker user boundary. This depends on the SSH
staging layout, GCE placement and pool ownership checks in 5.30.1.

- [x] Reproduce private metrics, publication and RPC result files (#505).
- [x] Test atomic host-readable worker output and private launcher records.
- [x] Exercise installation with CPU, bare NVIDIA and ready Docker hosts.
  Cover regional Ubuntu mirror failures and empty GCE pool disks (#501).
- [x] Verify fallback for unsupported zonal hardware (#502), with no
  replay for uncertain creates. Check automatic and pinned GPU images.
- [x] Run format, lint, focused tests and downstream checks.
- [ ] Verify the full suite and CI, then merge and verify the release.
  Track results in [PR #506](https://github.com/pirl-unc/runplz/pull/506).
- [x] Verified the [CI run](https://github.com/pirl-unc/runplz/actions/runs/52987700914),
  release tag and both [5.30.2 distributions](https://pypi.org/project/runplz/5.30.2/).

A root worker wrote the four JSON files on a Docker volume under umask
`077`. UID 1001 collected byte-identical copies with both full and
metadata-only rsync. Bash tests use stub tools for host setup. The
read-only GCE image catalog reported both selected image families ready.
No paid worker was launched.

The first full run identified a private import across modules. The shared
writer now lives with the public receipt helpers in `runplz.metrics`.
All 278 focused tests and three downstream worker reuse tests passed.
The patch meets the declared downstream 5.x constraints. An older
downstream environment still pins the 4.x line.

## #507 · Offline plans approve requests their launchers reject

Owner: Codex. Align backend validation, selection and worker checks across
the nine drivers. Depend on the registry and existing provider selectors.
Preserve provider constraints and keep planning offline.

- [x] Reproduce the discrepancies on 5.30.2 and file #507–#511.
- [x] Extend the resource checks to VM pins. Reproduced undersized
  fixed instances (#512) and a dropped standalone GCE accelerator (#513).
- [x] Share catalog facts with estimates, retain custom machine support,
  and verify both attached and bundled GCE accelerators in the create command.
- [x] Share resource selection and detach validation (#507, #508).
  Compare plan errors to direct calls and check mounted output requirements.
- [x] Round up fractional requests and check explicit pins (#509, #510).
  Compare the selected shapes and actual arguments at provider boundaries.
- [x] Carry effective preconditions to the four missing workers (#511).
  Exercise warnings and failures before import and preserve host checks.
- [x] Check all driver signatures and document supported features.
- [ ] Verify local, downstream and CI checks, then the release.

All 745 focused cases passed. On a Docker volume the worker failed an
undersized shared-memory check before importing an absent script, then
passed smaller memory and disk checks and generated four collectable files.
Follow the full suite and release evidence in
[PR #514](https://github.com/pirl-unc/runplz/pull/514).

### #515 · A private worker directory blocks local and Slurm collection

Codex reproduced rsync exit 23 with a fresh Docker mount, a UID 0 worker
and umask 077. Prepare the metadata directory in the launcher, including
private local publication attempts and Slurm batch scripts. The generated
Slurm setup let UID 1001 retrieve all four files without changing directory
mode 0700. Verify the combined changes in [PR #514](https://github.com/pirl-unc/runplz/pull/514).
