# Reusing workers and expiring handoffs

## Use one worker for compatible calls

Calls normally allocate independently. To reuse a VM, bind an App and put
the calls in a worker scope. The first supported backend is attached GCE
with Docker or a preinstalled `NativeEnvironment` (`use_docker=False`).
Ad hoc host installation is unsupported. A scope belongs to one trusted application run. It never
discovers or borrows an existing VM by name.

```python
from runplz import App, GcpConfig, Image, storage
from runplz.workers import WorkerReuse

app = App("batch", gcp_config=GcpConfig(
    project="example", zone="us-east1-b", boot_disk_gb=100,
))
image = Image.from_registry("python:3.12").pip_install("runplz>=5.6")

@app.function(image=image, gpu="L4")
def summarize():
    from pathlib import Path
    return Path("/input/data").stat().st_size

limits = dict(lifetime_seconds=3600, idle_seconds=120, max_concurrency=1)
plan = summarize.plan("gcp", reuse=WorkerReuse(**limits))
print(plan["worker"]["reuse_supported"], plan["worker"].get("error"))
```

For a previously published file, use its exact receipt to prepare the job.
The following code assumes the driver has loaded a successful `receipt`.
Run dispatch code in a local entrypoint or under a main guard.

```python
from runplz.storage.publication import resolve_published_artifact

data = resolve_published_artifact(receipt, "handoff", "data.bin")
job = summarize.with_options(volumes={
    "/input/data": storage.volume(data, mode="stage", lifetime="cache")
})
app.bind("gcp", group_id="batch-17")
with app.reuse_workers(**limits) as scope:
    first = job.remote()
    second = job.remote()
    print(scope.outputs)
```

A lease handles one call at a time. Increase `max_concurrency` to allow
multiple VMs for independent work. Finish spawned futures inside the scope.
Closing it releases idle workers, refuses queued requests and retires busy
workers when their calls return. Avoid rebinding the app during a scope.

- The default `affinity="prefer"` tries compatible idle workers first.
  Compatibility requires matching effective GCP configuration, ordered
  hardware and zone candidates, boot and local SSD sizes and lifetime.
  Requests for smaller or different hardware can allocate separately. The
  region and zone choices come solely from the call's GCP configuration.
  A lost VM can be replaced and a committed input staged again.
- Use `affinity="require"` with one worker if the next task needs that
  exact machine. Also set `share_scratch=True` to share `RUNPLZ_SCRATCH`
  at `/scratch` between those calls. Use the same local SSD request
  throughout the chain. Without a local SSD, scratch uses the boot disk.
  Lost or expired workers raise `WorkerLost` with the first producer name.
  Start a fresh scope with a committed input or rerun that producer.
  Scratch is disposable and must never be the only copy of a required result.
- Each call has its own remote run root and local receipt. Docker calls
  also get separate containers. Native calls share the host environment.
  For volumes, only staged, read-only, SHA-256-pinned files marked
  `lifetime="cache"` use the worker cache. The worker checks the digest before reusing bytes,
  then copies them into the container. Budget space for the cache, per-call
  work and outputs. Use separate scopes for different trust boundaries.
  The execution receipt includes worker ID, actual placement, reuse and cache
  counts. Placement estimates assume cold starts. Inspect receipts to see
  which allocations and transfers were shared.

The idle timer runs on the driver. By default, the maximum lifetime uses
a GCE STOP deadline starting at VM startup. A shorter bound set at bind time
wins. Successful scope exit honors `on_finish`. Failure or cancellation
requests a stop to keep the boot disk recoverable. The same deadline
protects against launcher loss. Stopped VMs can incur disk charges and
lose local SSD contents. Inspect the instance and run ID in the receipt,
recover required files, and explicitly retire the stopped instance when
safe. A hard deadline can interrupt a long-running call.

### Retire a prewarmed worker after one call

For a job with disposable VM storage and `GcpConfig(on_finish="delete")`,
use both options below to release the worker after its call and delete its
boot disk even if the call fails.

```python
with app.reuse_workers(
    lifetime_seconds=3600,
    idle_seconds=120,
    single_use=True,
    preserve_on_error=False,
) as pool:
    pool.warm(job).result()
    result = job.remote()
```

- `single_use=True` keeps the warmed worker available until the first
  compatible call or idle expiry. After a call the driver retires the
  worker immediately. A retry or subsequent call needs another worker.
  This option conflicts with `affinity="require"` and shared scratch.
- `preserve_on_error=False` applies the effective `on_finish` to errors,
  cancellation, timeouts and the GCE deadline, including launcher loss.
  An explicit `"stop"` still retains the disk. **Deletion can destroy the
  only copy of uncollected files, even if required publication failed.**
  Use this option only when those files are disposable or recoverable.

Both options are independent. Inspect `job.plan()["worker"]["lifetime"]`
inside the scope to check the provider action before allocating a worker.

## Prepare the next stage

```python
with app.reuse_workers(**limits) as pool:
    ready = pool.warm(job)
    # Upstream work can continue here without the job's final input bindings.
    worker_id = ready.result()
    result = job.remote()
```

Warm-up is opt-in and can start billing immediately. It checks the job's
placement, including `Accelerator` requirements and readiness, then leases a
worker under the normal concurrency and lifetime limits. The Future returns
the worker ID or raises the setup error. A closed or foreign scope rejects
requests. At most `max_concurrency` warm requests can be outstanding.
An available matching worker can be warmed again. Warm-up waits if all
worker slots are busy. Reserve a slot for overlap within one pool.

Warm-up checks SSH and pulls the registry base. Dockerfile builds and image
operations run at dispatch, after the repository is available. Preinstalled
native workers verify the immutable source image ID, rsync, Python and
imports. No application code, inputs, secrets or receipt are staged by the
warm request. A speculative worker has no producer or reserved next call.
The idle clock starts when preparation finishes. A subsequent call checks
worker health and can replace an expired worker. Scope exit cancels queued
warm requests and waits for active setup and cleanup. Provider and SSH
operations already in flight may take time to return.

During GCE warm-up, each ownership or insert-status lookup gets up to two
10-second attempts with a one-second pause for transient failures. The
Flex-start queue keeps its configured validity window. SSH registration
and readiness share up to 180 seconds per VM, subject to a shorter
`ssh_ready_wait_seconds` or remaining worker lifetime. Image pulls and
provider cleanup can take additional time.

If a boot fails before dispatch, runplz checks the live VM identity again
before cleanup. It can replace a failed boot once, only after confirming
deletion. Each replacement gets its own name, launch label and numeric ID.
If an ownership lookup fails, runplz checks the original launch again for
cleanup only. An unresolved identity leaves the VM untouched and prints
a billing warning. Check the named instance in the indicated project and
zone if you see that warning.

### Pre-stage verified inputs while waiting for other producers

As each publication finishes, queue its verified files on the idle GCE
worker. For example, if `early_receipt` is available while another
producer is still running, let that producer overlap the first download.

```python
from runplz.storage.publication import resolve_published_artifact

with app.reuse_workers(**limits) as pool:
    worker_id = pool.warm(job).result()
    early = resolve_published_artifact(early_receipt, "handoff", "data.bin")
    pending = pool.prestage(worker_id, {"data": early})
    last = resolve_published_artifact(last_receipt.result(), "handoff", "index.bin")
    bound = job.with_options(volumes={
        "/input/data": storage.volume(early, mode="stage", lifetime="cache"),
        "/input/index": storage.volume(last, mode="stage", lifetime="cache"),
    })
    result = bound.remote()
```

Each batch is a nonempty mapping. Values can also be handoff records
with `uri` and `sha256` (in `sha256:<64 hex digits>` form), plus optional
`version` and `profile`. Supply verified files from GCS, S3, R2, B2 or
HTTPS. Names are labels. Only the digest determines the cache filename.
Submit additional batches to the same worker as more files become ready.
They run in order, independently of other VMs. No job or receipt is created.

The returned Future yields `None` on success and raises on transfer failure.
You can inspect it later. Dispatch can start immediately. A lease, expiry
or scope exit cancels unfinished work (`CancelledError`), leaving completed
files available on that VM. Pre-staging does not reserve a worker or extend
its idle deadline. A busy, expired or unknown ID raises `WorkerLost`.
Always supply the normal job inputs so a replacement VM can fetch them.

The VM needs storage access through its own identity or anonymous reads.
Only referenced storage profiles are sent. The helper runs on the host
using Python 3.10+ (`python3` for Docker or the configured native Python).
For local SSD requests warm-up prepares the scratch mount. Otherwise the
cache uses the boot disk. Budget space for both cached and per-call copies.
With runplz 5.28+ on the consumer, direct `ref.materialize(path)` calls
also check the pre-staged cache for SHA-256-pinned files. The copy is
verified before publication. Missing or corrupt entries fall back to the
storage provider.

## Choose retention by destination

```python
policy = storage.RetentionProfile("batch", {
    "handoff": ("gs://example-bucket/work", 3600),
    "diagnostics": ("gs://example-bucket/logs", 7 * 86400),
    "report": ("gs://example-bucket/reports", None),
})

outputs = (
    policy.output("handoff", include=("data.bin",)),
    policy.output("diagnostics", include=("logs/**",)),
    policy.output("report", include=("report.json",)),
)
```

Pass `outputs` to the producer's decorator. A root can also be a
`storage.ref(..., profile="...")` for a named transport profile.
Supply each root once. Only the chosen destinations are serialized.
`None` means retain indefinitely. The ordinary `storage.output` default
is retained. Legacy ephemeral receipts have no expiry authority.

Load the local publication receipt and use a committed file reference as
above. File references pin the recorded version or generation where
available and include the SHA-256 digest. An unversioned provider cannot
restore an overwritten object. Use verified materialization for such files.

## Preview and explicitly clean a released attempt

```python
from runplz.storage.publication import read_publication_receipt

receipt = read_publication_receipt("out/.runplz/publication.json")
data = resolve_published_artifact(receipt, "handoff", "data.bin")
# While a consumer can still retry, keep its input live.
print(policy.preview(receipt, live_refs=[data], holds=["diagnostics"]))

# Persist this timestamp when the last consumer releases the input.
# Reuse that saved timestamp on later cleanup passes.
def expire(released_at, active_references, holds):
    opts = dict(released_at=released_at, live_refs=active_references, holds=holds)
    preview = policy.preview(receipt, **opts)
    print(preview["eligible_bytes"], preview["destinations"])
    if preview["eligible_bytes"]:
        return policy.cleanup(receipt, confirm=True, **opts)
```

The application owns consumer state, including retries, references shared
by other runs and administrative holds. Serialize cleanup with admission of
new consumers. Supply a trusted local receipt and profile. Pass the last
release time or `terminal_at` in Unix seconds. The grace interval starts
at the latest supplied timestamp or publication, whichever is later.
A live reference or hold on a run ID, destination name, prefix or file
protects the entire destination. No timer deletes data automatically.

Preview uses local declarations only. Cleanup re-evaluates policy using
the current clock, checks the live completion manifest and compares the
entire file inventory to the receipt. It skips failed delivery, unsuccessful
compute, ambiguous paths, retained data, unknown versions and reconstructed
or shared outputs. Each delete targets an exact committed identity. A
replacement can block cleanup without losing the replacement. Interrupted
cleanup can be repeated. The completion marker is removed last. Inspect
per-destination status for skipped, incomplete or already absent objects.

Automatic eligibility requires an adapter that enforces conditional deletion.
[Cloud Storage generation matching](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/delete)
and [version-specific S3 deletion](https://docs.aws.amazon.com/AmazonS3/latest/API/API_DeleteObject.html)
are supported on standard endpoints. Custom endpoints, unversioned S3,
local files and unsupported providers are skipped. Cleanup never lists or
recursively removes a prefix. Deleted bytes count accepted payload deletes.
Soft delete, retention locks, lifecycle rules and noncurrent versions can
delay or prevent reclamation. Deleting a current S3 version can expose an
older version. Configure bucket policy separately and ensure it cannot
expire live inputs or diagnostic copies earlier than intended.
