# Plan and monitor a set of calls

## Inspect a placement before launch

```python
from runplz import App, GcpConfig, Image, storage

app = App("batch", gcp_config=GcpConfig(
    project="example", zone="us-east1-b", fallback_zones=("us-east1-c",),
    boot_disk_gb=40, boot_disk_type="pd-balanced",
))
storage.profile("input", "s3", region="us-west-2", register=True)

@app.function(image=Image.from_registry("python:3.12"), stage="process",
              gpu=["L4", "T4"], min_cpu=4, min_memory=15,
              volumes={"/data": storage.volume("s3://example/data", profile="input", mode="stage")})
def process(index):
    return index

# No credentials or dispatch needed. Inspect the exact override you intend to run.
task = process.with_options(min_gpu_memory=24)
plan = task.plan("gcp", duration_seconds=(600, 1200), size_estimates={"/data": 2**30})
for candidate in plan["candidates"]:
    print(candidate["machine"], candidate["zone"], candidate["estimate"]["unknowns"])
```

The first candidate matches the transfer plan at the top level. Each alternative
uses its own zone for transfer pricing. The worker section includes effective
fallback, excluded GPUs and lifetime guarantees. Selectors can delegate the
choice to a scheduler. For example, the Slurm GRES string describes a request.
The eventual machine and region can remain unknown. A plan reserves nothing.
Use a job script whose import is free of side effects. The CLI imports the script
to find its decorated functions.

```sh
runplz plan gcp job.py --function process --gpu L4,T4 --duration-seconds 600 1200 \
  --prices rates.json --sizes sizes.json --json
```

Pass the same JSON mappings as Python `prices=` and `size_estimates=`. An
example sizes file is `{"/data": 1073741824}`. Output estimates use
`/out#DESTINATION_NAME`. These **illustrative** prices are in USD.

```json
{
  "as_of": "2026-12-01",
  "rates": {
    "gcp/us-east1/on_demand": {
      "machines": {"g2-standard-4": 1.2, "n1-standard-4": 0.3},
      "gpus": {"T4": 0.4},
      "boot_gb": {"pd-balanced": 0.0002},
      "local_ssd_gb": 0.0001,
      "transfer_per_gib": {"cross_provider_egress": 0.08, "same_region": 0},
      "startup_seconds": 120,
      "minimum_seconds": 60,
      "rounding_seconds": 1
    }
  }
}
```

Key rates by provider, region and `on_demand`, `spot` or `flex_start`. Machine prices
include bundled accelerators. Only separately attached devices add a per-GPU
hourly rate. Boot and local SSD rates are per provisioned GB per hour. GCE
rounds requested scratch to supported 375 GB partitions. AWS uses the effective
root volume for additional scratch. The boot type `default` requires an
explicit price if used. Missing size, location or rates yield partial estimates.

Supply predicted execution seconds or a low/high interval. The planner adds
startup, applies the minimum and rounds upward by the billing increment. It
never infers duration from a timeout. The result estimates allocation and data
movement separately. Include expected idle time in the interval. Retained disk
charges after release, discounts, taxes and provider-specific invoice rules
are outside this estimate.

### Offline defaults

Omit `--prices` or Python `prices=` to use the bundled [USD list prices](../runplz/prices.py).
The GCE snapshot dated 2026-12-23 covers selected A2,
A3, G2, G4, N2 and C3 Linux on-demand machines in `us-east1` and
`us-central1`, plus zonal disks including Hyperdisk Balanced capacity. It includes the [machine tables](https://cloud.google.com/products/compute/pricing/general-purpose),
[accelerator prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[South Carolina](https://instances.usage.ai/gcp/compute/region/us-east1) and
[Iowa](https://instances.usage.ai/gcp/compute/region/us-central1) machine totals,
[disk prices](https://cloud.google.com/compute/disks-image-pricing) and
[one-minute billing minimum](https://cloud.google.com/compute/all-pricing).
The snapshot assumes the input duration includes all billable setup, idle
and teardown time. It adds zero additional setup seconds.

```sh
runplz plan gcp job.py --function process --duration-seconds 600 1200 --json
```

Check `estimate.rate_source`, `as_of`, `rate_urls` and `unknowns` for each
candidate. Unpriced transfers leave the total unknown even when allocation
costs are known. No automatic price lookup or currency conversion occurs.
Pass a current site file for other placements, default boot disks, separate
accelerators, spot prices, discounts or transfer rates. A supplied file
replaces the entire snapshot. Verify prices before committing spend.

The C3 local SSD machine total already includes fixed SSDs. A3 High on
demand is priced for eight GPUs. The [DWS Flex-start table](https://cloud.google.com/products/dws/pricing)
supplies variable reference rates for 1, 2, 4 and 8 GPUs. These have
`estimate.reference_only=True` for both regions. Google also lists a
different eight-GPU Flex-start price on the accelerator pricing page.
Confirm your site rate and zonal availability. To supply a current rate,
copy `runplz.prices.list_prices()`, set the matching
`rates["gcp/us-central1/flex_start"]["machines"]["a3-highgpu-1g"]` in USD
per hour and pass the full card to `fn.plan(prices=card)`. Add measured
transfer prices under `transfer_per_gib` for the applicable route classes.

### Modal Functions

The `modal/default/on_demand` card uses [Modal Functions rates](https://modal.com/pricing)
checked on 2026-12-29. It prices the request without assuming a machine or
region. Transfer locality can still be unknown. The planner rounds each
shard up to a whole second and adds no startup time or minimum duration.

- `min_cpu=1` requests one physical core, equivalent to two vCPUs. The card
  stores USD per vCPU-second in `vcpu_second`.
- `min_memory` is converted to integer MiB as at launch. The rate in
  `memory_gib_second` is per GiB-second. The planner uses Modal's minimum
  request of 0.125 cores and 128 MiB when resources are omitted.
- `gpu_second` maps each model to USD per GPU-second. It covers T4, L4,
  A10 (keyed as A10G), L40S, A100-40GB, A100-80GB, H100, H200 and B200.
  [Modal bills A100 at the 40 GB rate and H100! at the H100 rate](https://modal.com/docs/guide/gpu).
  A count such as `"L4:2"` doubles the GPU component alone.

[Modal bills CPU and memory usage above the request](https://modal.com/docs/guide/resources).
The upper estimate reflects the supplied durations at requested resources.
Leave room for higher usage, retries and unmodeled overhead in any budget.
For custom prices, edit `card = runplz.prices.list_prices()` and pass it to
`fn.plan(prices=card, ...)`. Set `card["rates"]["modal/default/on_demand"]["as_of"]`
to the date you checked the rates. A rate entry's own date takes precedence
over the required top-level `as_of` date.

## Estimate shards and successive waves

Pass the duration of **one shard** to `fn.plan` or `runplz.planning.plan_call`.
Five calls with two running at once take three batches. At 60–120 seconds
each, the map takes 180–360 seconds and incurs five calls' costs.

```python
from runplz import App, Image
from runplz.planning import summarize_plans

app = App("batch")

@app.function(image=Image.from_registry("python:3.12"), min_cpu=1, min_memory=2)
def process(index):
    return index

gpu = process.with_options(gpu="L4")
first = gpu.plan("modal", n_shards=5, max_concurrency=2, duration_seconds=(60, 120))
print(first["summary"]["wall_seconds"])  # [180, 360]
second = process.plan("modal", n_shards=80, max_concurrency=8, duration_seconds=(2, 4))
audit = process.plan("modal", duration_seconds=30)
summary = summarize_plans([first, [second, audit]])
print(summary["wall_seconds"])  # [210, 400]
print(summary["allocation_usd"], summary["transfer_usd"], summary["total_usd"])
```

Each outer entry is one successive wave. A list or tuple groups calls
that start together with independent concurrency limits. The slowest branch
determines each end of the wave's elapsed range. Costs add across all calls.
The equivalent CLI for the first map is
`runplz plan modal job.py --gpu L4 --duration-seconds 60 120 --n-shards 5 --max-concurrency 2 --json`.

Both counts must be positive integers. Defaults are one shard and the
`Function.map` limit of 32. The summary uses the supplied or predicted
duration for wall time, excluding any billing adjustments. Candidate
estimates, quota checks, transfer sizes and policy checks describe one
shard. The summary repeats its costs for every shard, with no assumed
cache savings. Alternative placements contribute the lowest and highest
estimates across candidates. Each unknown component makes that range
`None` across the workflow. A missing transfer price leaves compute and
time visible. Check `ok` and require a known `total_usd` before comparing
its upper value with a budget.

With [worker reuse](reuse-and-retention.md#run-multiple-shards-per-vm),
`fn.plan` uses the active scope or an explicit `reuse=WorkerReuse(...)`.
Candidates and quota checks describe one VM sized for all slots.
The summary limits concurrent shards to the pool capacity and charges
compute per occupied VM in each batch, assuming a cold start each time.
Transfers are counted for every shard. Allow separately for idle time
and retries. AWS and Brev pool lifetimes require a live driver.

## Account for transfers

`plan_transfers(..., worker_region=..., worker_zone=...)` also works
independently. Declare the actual region and optionally zone on each storage
profile. Both endpoints must pass scheme, profile and region allowlists.
Unknown regions fail a strict allowlist. S3's default signing region
does not establish the location of a bucket. A worker without a known location
leaves remote locality unknown. A custom S3 endpoint alone cannot establish
the cloud operator.

`total_known_transfer_bytes` and the hard transfer budget count each logical
transfer once, including provider copies in the same region. They measure
payload, excluding protocol overhead, retransmits and additional relay legs.
`bytes_by_mover` separates provider, worker and submitter payloads. Mounts
contribute zero planned copy bytes. Missing sizes appear under `unknowns`
and block a strict budget. Egress rates apply to each payload by locality.
Use `cross_provider_egress`, `cross_region`, `cross_zone`, `same_region`
and `same_zone` according to your actual route. Unknown locality stays unpriced.

## Bound pending work

```python
from runplz import quota

choice = plan["candidates"][0]
observed = quota.snapshot(choice)  # Explicit read-only GCE calls
ledger = quota.Reservations()      # Share one ledger across driver threads
decision = ledger.reserve(choice, observed, max_age=300)
if decision["status"] == "fits":
    token = decision["reservation"]
    # Keep this reservation until cancellation or a fresh snapshot includes the job.
    # Then call ledger.release(token).
else:
    print(decision["status"], decision["checks"])
```

Reuse a snapshot for placements in one project and region. Save it as JSON
for `--quota-snapshot FILE` or `task.plan(..., quota_snapshot=observed)`.
`--live-quota` and `live_quota=True` explicitly read project and regional
quotas, independently of storage preflight. The snapshot timestamp is Unix
time in seconds. Each check reports the request, limit, observed usage,
pending demand and remaining headroom before the new request. The default
freshness window is 300 seconds. `quota.assess` also accepts a sequence of
pending candidate dictionaries for callers that manage their own ledger.

A `fits` result covers only the checked quotas. Live inventory remains unknown.
`exhausted` identifies a measured shortage. Missing permissions, stale data,
unknown disk requirements and unsupported providers can give `unknown`.
For a usable disk check supply the actual boot size and type. For family-specific
scratch quota, supply a regional entry such as
`"LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/N1": {"limit": 1500, "usage": 375}`
from a trusted snapshot when absent from the regional API. Google documents
[allocation and local SSD quotas](https://docs.cloud.google.com/compute/resource-usage)
and [regional quota records](https://docs.cloud.google.com/compute/docs/reference/rest/v1/regions).

For Spot and Flex-start with attached Local SSD, include the regional
`PREEMPTIBLE_LOCAL_SSD_GB` limit and usage as well as the family entry.
The request uses the rounded disk capacity. Pending claims in the same
project and region count across machine families. Bundled disks skip both
checks. Google documents [when separate preemptible quotas apply](https://docs.cloud.google.com/compute/resource-usage#preemptible_quota).
If the preemptible metric is absent, runplz conservatively reports unknown
headroom for that check.

A successful Compute Engine regional lookup can omit G4 GPU, Hyperdisk
Balanced or per-family Local SSD metrics. Their missing checks carry
`source="cloud_quotas_unobserved"`. A failed regional read does not set
this marker. Supply a fresh snapshot with measured limits and usage for
strict admission. Missing observations never authorize a reservation.

The application decides whether to queue or launch. The plan's `ok` describes
configuration and transfer policy. Inspect quota separately for **each**
candidate. To enforce a reservation, pin the chosen shape and zone or account
for possible fallback before dispatch.

### Share claims across local drivers

Use the **same SQLite file** in a private, persistent local directory for
all drivers sharing a project, including drivers in different regions.

```python
from pathlib import Path
from runplz import quota

state = Path.home() / ".runplz"
state.mkdir(mode=0o700, exist_ok=True)
ledger = quota.Reservations(state / "pending.sqlite")
decision = ledger.reserve(choice, observed)
```

Each reserve operation locks the database before checking a fresh snapshot
against all outstanding requests. Keep the reservation token until the
launch is cancelled or a new observation includes that allocation.
`ledger.pending()` lists claims for reconciliation and `ledger.release(token)`
is idempotent. Claims survive driver exit. Verify actual provider state
before clearing abandoned claims. No age-based expiry can safely establish
that a VM was never launched.

Calling `Reservations()` without a path still shares state only within that
instance. The file option coordinates cooperating processes on a single
machine. Separate hosts need a central coordinator. Avoid placing the
database on an object-store mount or a network filesystem. The ledger
cannot reserve capacity with a provider. The provider exception `CloudCliError.kind` distinguishes
`quota`, `capacity`, `validation` and `unknown`. Quota and validation errors
stop automatic cloud allocation retries. No region changes are automatic.

## Discover hardware and estimate performance

Run `runplz hardware --json` on a machine to inspect locally visible devices.
Use `--runtime cuda`, `rocm`, `level-zero` or `metal` to limit the probes.
The Python equivalent returns JSON-compatible evidence. Identical devices
share a row with a count.

```python
from runplz import Accelerator, hardware

report = hardware.discover()
print(report["logical_cpus"], report["architecture"], report["probes"])
need = Accelerator(runtimes=("cuda", "rocm"), min_memory_gb=24)
for device in hardware.devices(report):
    print(device.name, device.count, need.mismatches(device))
```

Each probe has a three-second timeout. The probes read
[NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/),
[AMD SMI](https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-cli-tool.html)
with a legacy ROCm SMI fallback,
[Intel XPU Manager's xpu-smi](https://github.com/intel/xpumanager)
and macOS System Profiler. Reports omit vendor command output, UUIDs,
serial numbers and hostnames. Memory uses decimal GB. Missing information
stays unknown, including dedicated memory for Apple unified memory devices.
Discovery reports the devices visible to vendor tools. Scheduler assignment,
free memory, installed libraries and job compatibility require separate checks.
A probe can see additional cards outside a container or Slurm allocation.
Custom runtimes, including XLA, currently return `unsupported`.

### Learn from a workload

Give comparable work a stable, non-sensitive versioned label. Change it when
the implementation, image, input distribution, precision or batch policy
changes. Each measurement covers one call. Keep the size and unit explicit.

```python
from runplz import Accelerator, App, GcpConfig, Image, Workload, performance

work = Workload("encode-v1", units=100, unit="frames")
app = App("video", gcp_config=GcpConfig(project="example", zone="us-east1-b"))

@app.function(image=Image.from_registry("python:3.12"),
              accelerator=Accelerator(min_memory_gb=24), workload=work)
def encode(batch):
    return len(batch)  # Replace with the workload being measured.

if __name__ == "__main__":
    for candidate in encode.plan("gcp")["candidates"]:
        print(candidate["machine"], candidate["performance"], candidate["estimate"]["total_usd"])
    for row in performance.compare(work):
        print(row["model"], row["samples"], row["median_seconds"], row["units_per_second"])
```

The example only plans. The driver records samples when you actually submit
jobs. Set `fn.with_options(workload=work)` per batch or pass `workload=None`
to disable learning. The key and units define the comparison group even
across functions. Avoid reusing the same key for unrelated jobs.

CPU jobs use a separate history for each backend, machine, logical CPU count
and architecture. With `workload=work` and no accelerator requirements,
a CPU-only worker needs a machine identity and its own hardware report.
The planner recognizes N2, C3, C4, M6i and explicitly pinned
[C7i](https://aws.amazon.com/ec2/instance-types/c7i/) VMs. A history query
for a specific machine can use
`performance.estimate(work, performance.cpu_target(176, "x86_64"), backend="gcp", machine="c3-standard-176-lssd")`.
Discovered accelerators on a CPU request make the sample ambiguous.
Unknown architectures and shapes never borrow another machine's timings.

Workers with `accelerator=` or `workload=` include discovery evidence in
their metrics. An attached, successful first attempt contributes its own
call time when the receipt matches the invocation and a single homogeneous
device group matches the requested count. GCE and EC2 also need matching
allocation evidence. Check `execution.performance_sample` on the receipt.
Detached, dry-run, failed and retried jobs do not automatically train the
estimator. Discovery alone does not add a timing.

The local history at `$XDG_STATE_HOME/runplz/performance.sqlite` defaults to
`~/.local/state/runplz/performance.sqlite`. It retains the latest 51 samples
per workload and target. Only samples from the last 30 days count. A target
includes backend, machine type for GCE and EC2, device model, runtime, kind
and device count. For a Slurm alias set
`Device("gpu:site_amd", "rocm", model="AMD Instinct MI300X", count=4)`
using the exact model name from discovery. Modal alternatives appear in
`plan["worker"]["performance"]`.

You can also import a trusted measurement from a separate benchmark. For
example, for one L4 on GCE pass the measured callable time in seconds.

```python
from runplz import Device

def add_result(seconds, run_id):
    return performance.record(work, Device("L4", "cuda"), seconds,
                              backend="gcp", machine="g2-standard-4", sample_id=run_id)
```

Use a distinct opaque ID per benchmark run. Duplicate IDs in the retained
history are ignored. No arguments, logs, image names or paths are stored.
For unsupported discovery tools, explicit records can still be compared
by device family.

At least three fresh samples give a median and an observed minimum-to-maximum
range for an exact batch size. Throughput is units divided by the median.
One or two samples give `limited` evidence. An unseen target remains
`unknown`. There is no extrapolation across GPU generations or device
counts. These are empirical measurements of the callable, excluding queue,
setup, staging and publication. The range is not a confidence interval.
Planning applies the measured range to the existing billing model unless
you supply `duration_seconds`. Include overhead explicitly for budget limits.
Estimates never reorder candidates or authorize a launch.

## Request accelerators by capability

Use `accelerator=` to describe the hardware a stage can use. This example
asks for one GPU with at least 24 GB and BF16 support. The application
accepts either CUDA or ROCm. Site-specific names stay in the driver.

```python
from runplz import Accelerator, App, AwsConfig, Device, GcpConfig, Image, SlurmConfig

need = Accelerator(
    kind="gpu", count=1, min_memory_gb=24,
    runtimes=("cuda", "rocm"), features=("bf16",),
)
batch = App(
    "portable",
    gcp_config=GcpConfig(project="example", zone="us-east1-b"),
    aws_config=AwsConfig(region="us-east-1", key_name="runner"),
    slurm_config=SlurmConfig(devices=(
        Device("gpu:site_amd", "rocm", memory_gb=64, count=4, features=("bf16",)),
        Device("gpu:site_cuda", "cuda", memory_gb=80, count=2,
               features=("bf16",), cuda_cc=(9, 0)),
    )),
)

@batch.function(image=Image.from_registry("python:3.12"), accelerator=need)
def inspect_target():
    import os
    return os.environ["RUNPLZ_ACCELERATOR_RUNTIME"]

if __name__ == "__main__":
    for backend in ("gcp", "aws", "modal", "slurm"):
        report = inspect_target.plan(backend)
        print(backend, report["ok"], report["worker"].get("devices", []))
```

Use the actual [typed GRES](https://slurm.schedmd.com/gres.html) names from
your cluster. `Device.count` describes available hardware per node in the site
catalog. The job requests exactly `Accelerator.count` devices of one type.
Memory is per device in decimal GB. Two 16 GB chips cannot meet a 32 GB
per-device request. Runtime alternatives are inclusive. Every feature must
be present. Empty runtimes accept any runtime for that kind. Avoid this
for jobs tied to a specific software stack. Missing required facts prevent
a match. `need.matches(device)` and `need.mismatches(device)` also work
directly with other offline device inventories.

| Backend | How placement works |
|---|---|
| GCE and EC2 | Use the known NVIDIA catalog, check host shape and device count, enforce machine pins and exclusions, then try eligible models in ascending memory order. |
| [Modal](https://modal.com/docs/guide/gpu) | Pass the compatible model list and count to the scheduler. |
| Slurm | Choose the first matching site declaration with a supported runtime. CUDA uses NVIDIA flags. AMD ROCm uses [Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html) or host execution. |
| Other backends | Capability requests fail before dispatch. Existing model-based requests keep their previous behavior. |

For a CUDA-specific job use `Accelerator(min_cuda_cc=(8, 0), features=("tf32",))`.
The bundled feature labels are `fp16`, `bf16`, `tf32` and `fp8`. See the
[NVIDIA device table](https://developer.nvidia.com/cuda/gpus),
[legacy devices](https://developer.nvidia.com/cuda-legacy-gpus) and
[CUDA compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).
Use `gpu=` for explicit model ordering. To switch an existing capability
request to a pinned model, call `fn.with_options(accelerator=None, gpu="L4")`.

For Intel GPUs, TPUs or another runtime, a site can provide a typed GRES
and a working host environment. For example, pair
`Accelerator(kind="tpu", runtimes=("xla",), count=4)` with
`SlurmConfig(runtime="host", devices=(Device("tpu:site", "xla", kind="tpu", count=8),))`.
This requires the cluster to handle device isolation and software setup.
It does not provision a managed TPU service.

The worker receives `RUNPLZ_ACCELERATOR_KIND`, `RUNPLZ_ACCELERATOR_RUNTIME`
and `RUNPLZ_ACCELERATOR_COUNT`. Select a compatible image or host environment
for each target. A capability match describes hardware or a site declaration.
It cannot establish installed drivers, framework compatibility, throughput
or current availability. Review `worker.devices`, `worker.accelerator_source`
and any `worker.excluded_accelerators` before admitting a route.

## Compare independent targets for one function

Configure each provider once. Create the handles on the driver and keep one
per target while jobs overlap. `with_options` selects task resources and
per-backend config. `for_backend` takes the same options as `App.bind`,
validates the chosen function, and leaves the source app and other handles
alone. The repository, group, stage and any required worker deadline carry
over by default. Specify each target's host, instance, output directory
and detach settings explicitly. Worker pools stay with the app that owns them.

```python
from runplz import App, AwsConfig, GcpConfig, Image, inventory, quota

batch = App("batch",
    aws_config=AwsConfig(region="us-east-1", key_name="runner"),
    gcp_config=GcpConfig(project="example", zone="us-east1-b"),
)

@batch.function(image=Image.from_registry("python:3.12"))
def work(index):
    return index

def choices():
    # This is the only provider read in this example. Run it on the driver.
    scope = inventory.Scope("aws", "123456789012", "us-east-1",
                            ("us-east-1a", "us-east-1b"), profile="work")
    pin = inventory.resolve_subnet(scope, "subnet-123abc")
    return {
        "cpu": work.with_options(min_cpu=4).for_backend("local", outputs_dir="cpu"),
        "l4": work.with_options(gpu="L4", min_gpu_memory=24).for_backend(
            "gcp", outputs_dir="l4", worker_lifetime_seconds=1800),
        "t4": work.with_options(gpu="T4", backend_config={"aws": {
            "placement": pin, "instance_type": "g4dn.xlarge", "spot": True,
        }}).for_backend("aws", outputs_dir="t4"),
    }

if __name__ == "__main__":
    targets = choices()
    plans = {name: job.plan(duration_seconds=600) for name, job in targets.items()}
    for name, report in plans.items():
        print(name, report["ok"], report["worker"], report["candidates"])
```

A driver can call `targets[name].spawn(index)` on each admitted target
and `gather` the futures. Apply stage compatibility, budgets, storage access,
data movement policy and concurrency limits before submission. Pin one
machine per handle when the scheduler must admit each alternative separately.
An ordered GPU list permits the backend to try eligible alternatives within
that call. No cross-provider fallback is implicit.

### Check EC2 admission

A subnet resolution uses STS, DescribeSubnets and DescribeAvailabilityZones.
The subnet must be available and owned by the approved account. The plan
includes the account in `project`, region, subnet, zone name and stable
`zone_id`. The same CLI profile follows provisioning through cleanup.
The default resolution lifetime is 300 seconds. Refresh it before queuing
a new batch. Each launch rechecks the identity and mapping. Existing
network access and SSH requirements still apply.

```python
job = targets["t4"]
candidate = plans["t4"]["candidates"][0]
scope = job.app.resolve_config("aws", job).placement.scope
forecast = inventory.forecast(scope, candidate)
observed = quota.snapshot(candidate, scope=scope)
decision = quota.assess(candidate, observed)
```

`job.plan(live_quota=True)` reads all the pools needed by its candidates.
An external driver can use `quota.snapshot(first, scope=scope, alternatives=others)`
and the same reservation ledger as GCE. The account, region, purchasing
model and [EC2 family pool](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)
determine which vCPUs compete across zones. The bundled EC2 shapes cover
Standard, G and VT, and P pools. Usage comes from the
[Service Quotas metric dimensions](https://docs.aws.amazon.com/servicequotas/2019-06-24/apireference/API_MetricInfo.html)
and the latest one-minute CloudWatch maximum. Inspect `usage_observed_at`
as well as the snapshot time. Unknown machine sizes, missing permissions
and absent or stale samples leave headroom unknown. Spot scores and
availability remain separate from quota. Planning never reserves a slot.

Only explicit stockouts across every permitted type raise
`runplz.CapacityExhausted` with `worker_created=False`. Keep the claim and
reconcile with EC2 after an inconclusive launch. Scoped cleanup checks the
account, instance, client token, subnet, type and zone, then waits for EC2
to confirm stopped or terminated before recording `teardown="released"`.
This confirms compute release only. Stopped instances and retained disks
can still incur storage charges. The EC2 driver cannot enforce a worker
deadline after launcher loss. A required independent deadline excludes it.

## Follow a group

```python
app.bind("gcp", group_id="batch-17")
results = task.map(range(4), max_concurrency=2)
```

Use the same group ID across apps or driver restarts. For a generated job
script use `--group batch-17 --stage process` or set `RUNPLZ_GROUP_ID` and
`RUNPLZ_STAGE` in the launcher's environment. Function stages override the
launch default. Choose short opaque, non-sensitive labels. The worker receives
the group, invocation, attempt and optional shard and stage via
`RUNPLZ_GROUP_ID`, `RUNPLZ_INVOCATION_ID`, `RUNPLZ_ATTEMPT`,
`RUNPLZ_SHARD_ID` and `RUNPLZ_STAGE`.

```sh
runplz group
runplz group batch-17 --json
runplz group batch-17 --watch 5 --html timeline.html
```

Open the HTML file locally. Watch replaces it atomically and refreshes the
page. Ctrl-C stops the watcher. The default group age threshold is 900 seconds.
Set `--stale-after` in seconds to suit long, quiet jobs. Unknown and stale
observations do not establish that a worker has stopped. The view reads
local observations. It never starts jobs or polls providers. Explicit status
and collection commands can add evidence for detached runs when available.
The existing single-job commands still use their own outputs directory.

The opt-in journal lives under
`${XDG_STATE_HOME:-~/.local/state}/runplz/groups/GROUP.jsonl` on the launcher.
Rows use schema version 1 and Unix timestamps. The group view keeps one row
per invocation, with an attempt history. `runplz.monitor.group_status` and
`runplz.monitor.replay` expose the same data to dashboards. The allowlist
excludes arguments, paths, logs, environment values and URLs. Each run's
`.runplz/run.json` also carries an `execution` summary where a local receipt
is available. Placement attempts and observed allocation and release times
reflect driver evidence. Asynchronous release requests have no confirmed
release time. Published bytes count known successful destination writes
across attempts. Worker occupancy reflects observed allocations, separate
from GPU utilization. A failed delivery can follow successful compute.

## Queue a bounded GCE worker

```python
from runplz import App, FlexStart, GcpConfig, Image

app = App("batch", gcp_config=GcpConfig(
    project="example", zone="us-east1-b", no_address=True, subnet="private",
    flex_start=FlexStart(request_valid_for_seconds=1200, max_run_seconds=7200),
    boot_disk_gb=100, boot_disk_type="pd-balanced", on_finish="delete",
    exclude_gpus=("G4",),
))

@app.function(image=Image.from_registry("python:3.12"), gpu="A100", min_gpus=4)
def work():
    return 1

candidate = work.plan("gcp")["candidates"][0]
```

[Standalone Flex-start](https://docs.cloud.google.com/compute/docs/instances/create-flex-start-vm)
accepts zero wait or 90–7200 seconds per request and 600–604800 seconds
of runtime. It uses [preemptible quota](https://docs.cloud.google.com/compute/docs/instances/about-flex-start-vms).
Use attached jobs with delete or stop. A shorter worker lifetime wins and
must still meet the minimum. The execution timeout is independent. Queue
time is excluded from the allocation estimate. Supply a dated
`gcp/us-east1/flex_start` rate card to price this example. Rates never
carry across purchasing models.

runplz submits one asynchronous insert, follows its operation and checks
ownership and RUNNING state before dispatch. A lost response triggers
reconciliation in the same zone. An inconclusive result stops placement.
Only confirmed stockouts advance through approved choices. Budget for
each queue separately when enabling fallback zones or capacity retries.
Allow up to five additional minutes for status collection plus in-flight
control-plane reads. A queued future accepts `cancel()` during polling.
Cleanup checks ownership before deletion and verifies the resulting state.
Inspect the final teardown event. An unknown or failed result warrants
checking the VM in the console even if the call was cancelled.

For [accelerator-optimized machines](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines),
1, 2 and 4 H100 A3 High workers require Spot or Flex-start. They use
gVNIC and 750 GB of bundled local SSD per GPU. Whole-device G4
(`gpu="G4"` or `"RTX PRO 6000"`) is distinct from RTX A6000. G4 uses
Hyperdisk Balanced, gVNIC and optional scratch in groups of four
375 GB disks per GPU. The default image switches to an
[R580 driver](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu)
family. Check custom image compatibility yourself. Provisioned Hyperdisk
IOPS and throughput beyond the baseline need separate pricing. Exclusions apply before launch and never introduce
a different region or purchasing model.

### Require an NVIDIA driver branch

For a workload tested with NVIDIA driver branch 595, use
`GcpConfig(project="example", zone="us-east1-b", minimum_driver_major=595)`.
On the default GPU image configuration this selects
`ubuntu-accelerator-2404-amd64-with-nvidia-595` from
`ubuntu-os-accelerator-images` across GPU fallbacks. The plan includes
the effective `image_project`, `image_family` and `minimum_driver_major`.
CPU placements keep their image. For a CPU builder targeting that GPU
environment, specify the image project and family explicitly.

Automatic selection supports floors up to 580 on the R580 family and up
to 595 on the R595 family. Higher requirements need a compatible custom or
native image. G4 retains its 580 minimum. Explicit pins are preserved and
known incompatible driver branches on provider images fail during planning.
When a minimum is set, runplz checks every driver version reported by
`nvidia-smi` after SSH connects, before warming or staging work. Missing
or unreadable versions stop the launch. Without the option, existing
defaults and launch probes are unchanged.

Choose the minimum for the application and verify the image includes the
runtime it uses, including NVIDIA Container Toolkit for Docker GPU jobs.
The driver branch alone cannot guarantee CUDA feature compatibility.
Consult [NVIDIA's CUDA 13.3.1 release notes](https://docs.nvidia.com/cuda/archive/13.3.1/cuda-toolkit-release-notes/)
and [minor version compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

## Sample an approved site

```python
from runplz import inventory, quota

scope = inventory.Scope("gcp", "example", "us-east1", ("us-east1-b",))
# Explicit provider reads, independent of work.plan().
catalog = inventory.snapshot(scope, ["a2-highgpu-4g", "n1-standard-8"])
signal = inventory.forecast(scope, candidate, vm_count=1)
admission = quota.assess(candidate, quota.snapshot(candidate))
print(inventory.status(signal), signal.get("wait_category"), admission["status"])
```

These calls use the local gcloud or AWS CLI identity. A scope names one
account, region and allowed zones. Use a separate scope for each site.
For AWS supply a 12-digit account ID and optionally `profile=`. runplz
checks STS identity first. [EC2 offerings](https://docs.aws.amazon.com/cli/latest/reference/ec2/describe-instance-type-offerings.html)
describe the catalog. For [Spot placement scores](https://docs.aws.amazon.com/cli/latest/reference/ec2/get-spot-placement-scores.html),
pass a Spot candidate with an explicit approved AZ in `zone`. AWS scores
are regional queries filtered by the account's zone ID. Other backends
can return `unsupported`. No read reserves capacity or starts a worker.

[Compute Engine advice](https://docs.cloud.google.com/compute/docs/instances/view-vm-availability)
uses the Spot beta or Flex-start preview endpoint, one exact zone and shape
per call. Spot includes N1 device model and count and optional scratch.
Spot uptime is a preemption forecast. Flex-start includes the effective
runtime and reports a wait category. The high-or-unknown sentinel has
no numeric bound. Unsupported requests include on-demand forecasts and
Flex-start advice for additional attached devices or optional scratch.
Missing, unavailable and partial results remain explicit. Check
`inventory.status(sample)` again when reading a cache. It uses the UNIX
sample time and TTL and rejects future timestamps. Check quota separately.

## Price both transfer directions

```python
from runplz import locality, storage
import time

src = storage.ref("gs://example-input/data", version="123")
source = locality.resolve(src, live_scope=scope)
worker = locality.site(scope, zone="us-east1-b", kind="scratch")
# Illustrative caller rates only. Use the applicable storage class and path.
rates = {locality.route_key(source, worker): dict(
    status="observed", origin="example tariff", observed_at=time.time(),
    ttl_seconds=3600, usd_per_gib=dict(egress=0.01, ingress=0, retrieval=0, nat=0),
)}
inbound = locality.quote(source, worker, 2**30, rates=rates)
outbound = locality.quote(worker, source, 2**30, rates=rates)  # no reverse rate
```

Without `live_scope`, `resolve` uses only the supplied storage profile.
For live discovery, pass the matching profile for a named reference.
Only bucket metadata and account identity are read. `pinned` records
whether a version or digest was supplied. Multi-region locations retain
their scope. Never infer an individual zone from them. Use `site` for
known workers, shared mounts and scratch space. Quote each leg including
destinations, using rates applicable to its volume. Keep explicit zeros.
Missing or stale evidence leaves the total unknown. This separate quote
does not alter the ordinary offline estimate or grant permission to move data.

## Inspect a running placement

After binding the app, read `future.events()` on the object returned by
`work.spawn()` during or after execution. Each call returns a snapshot
of transitions, including placement start, attempt number, machine, zone,
allocation, reason, observed allocation time and teardown when known.
`no_worker_created=1` applies only to that rejected placement. The default
omits user labels. `events(redact=False)` includes group, worker, function
and stage identifiers. Neither form includes provider commands, arguments,
credentials or output paths. Dry runs return no allocation history.
Group journals remain available for monitoring across processes.

## Compare attached accelerators and shared networks

For N1 hosts, inspect each offering's `attachment_coverage` alongside
`zonal_device_status` and `zonal_accelerators`. The [N1 compatibility
limits](https://docs.cloud.google.com/compute/docs/gpus#n1-gpus) are
independent of the smaller automatic selection table. An empty `attached`
list can mean a missing compatibility rule or unavailable device data.
Keep quota, reservations and the outcome of a real placement separate.
To use a high-memory host pin `machine_type="n1-highmem-96"` and request
`gpu="T4", min_gpus=4`. Default machine preferences are unchanged.

```python
from runplz import inventory, network

scope = inventory.Scope("gcp", "example", "us-east1", ("us-east1-b",))
base = "projects/example/regions/us-east1/"
sample = network.dependencies(
    scope, base + "subnetworks/workers",
    nat=base + "routers/router/nats/gateway",
    include_shared=True, group_id="batch",
)
print(inventory.status(sample), sample["observed_vms"], sample["unknowns"])
```

This explicit metadata read checks the regional subnet across all zones
in the host project, including stopped guests. `include_shared=True`
also authorizes queries of the host's [Shared VPC service projects](https://docs.cloud.google.com/compute/docs/reference/rest/v1/projects/getXpnResources).
Pass the previous `identity` as `expected_identity` to detect replacement
of the subnet or router. NAT mappings cover the entire gateway. They cannot
rule out stopped guests, other consumers or attachments after observation.
Counts are lower bounds. Check the scope, freshness, unknowns and unsupported
classes on each use. No result establishes ownership or authorizes deletion.
With a group ID the journal and dashboard show redacted counts and coverage.

## Check execution readiness before launch

For private GCE workers, use a versioned software profile per execution
environment. Supply the same profile to a probe running **on that network**
and to the driver. The probe uses DNS, TCP, verified TLS and HTTPS HEAD.
It does not follow redirects or fetch object payloads. Run it explicitly
on an already approved representative machine. No VM is launched by the probe.

```python
from dataclasses import asdict, replace
from runplz import GcpConfig, readiness

cfg = GcpConfig(
    project="example", zone="us-east1-b", subnet="private", no_address=True,
    service_account="worker@example.iam.gserviceaccount.com",
    readiness=readiness.Profile(
        software="stack-v3",
        endpoints=(readiness.Endpoint("https://registry.example.com/v2/", (401,)),),
        metadata=True, return_path=True, ttl_seconds=300,
    ),
)
# Callbacks on the representative worker return True for a successful
# authenticated metadata check and an independently confirmed return path.
receipt = readiness.probe(cfg, metadata=check_metadata, return_path=check_return_path)
# Transport asdict(receipt) through a trusted channel to the driver.
checked = replace(cfg, readiness_receipt=readiness.Receipt(**asdict(receipt)))
print(readiness.assess(checked))
```

Use the checked configuration on the app. A plan reports missing, failed,
mismatched or stale evidence without a network call. Dispatch checks again
before each placement. Only a ready receipt passes. For a different effective
image, pass the candidate's `image_project` and `image_family` to `probe`
and to standalone `assess` calls. Configuration
fingerprints bind the network, region, identity, image, checks and software
version. They cannot authenticate who produced a receipt. Use trustworthy
callbacks with their own timeouts and update the software version for changes
to the workload environment. Monitor readiness, setup duration and cleanup
through `future.events()`. These opt-in launches disable job-level retries.

For an offline native deployment specify `use_docker=False`, `on_finish="delete"`,
`image_project="example"` and
`native_environment=readiness.NativeEnvironment("stack-v3", "123456789",
"/opt/venv/bin/python", imports=("numpy",))` on the config **before probing**.
The prebuilt boot image must include rsync, Python, runplz and dependencies.
The driver checks the boot disk's numeric source image ID, then checks imports
with the specified interpreter. No environment download or installation is
performed. Source staging still uses rsync. Only the existing auto-deleted
boot disk is needed. Set its size and type to price it. Account separately
for image storage, image creation and any applicable cross-region costs.

### Bake a native GCE image

`readiness.bake_native_environment` is an explicit, billable Python API.
The builder runs in the specified project, zone and network and honors IAP.
Supply a base family and project or a verified native base. The default VM
is `n2-standard-2` unless you pin a machine type. Use an attached configuration
without Flex-start. Any readiness requirements on the base must already pass.
Choose a new image name and a trusted setup script. Make sure the guest can
install the exact software you need. Do not write credentials to the disk.

```python
from dataclasses import replace
from pathlib import Path
from runplz import GcpConfig, readiness

base = GcpConfig(
    project="example", zone="us-east1-b", boot_disk_gb=50,
    image_project="ubuntu-os-cloud", image_family="ubuntu-2204-lts",
    machine_type="n2-standard-4", no_address=True, subnet="private",
)
baked = readiness.bake_native_environment(
    base, image="worker-v3", lifetime_seconds=3600,
    setup=Path("setup.sh").read_text(),
    python="/opt/worker/bin/python", imports=("numpy",),
)
Path("worker-v3.json").write_text(baked.to_json())
worker = replace(
    base, image_project=baked.image_project, use_docker=False,
    native_environment=baked.native_environment, on_finish="delete",
)
```

Setup runs as the SSH user with Bash error checking. Use noninteractive
commands, `sudo` as needed, and install rsync, runplz and all declared modules.
Script content goes over SSH stdin. Python runs in isolated mode for validation.

If an SSH stage fails, the error reports its name, exit code or timeout and
up to 60 lines from the last 16 KiB of combined stdout and stderr. To save
the full output from all SSH stages as they run, pass
`log_path=Path("worker-v3.log")`. Use a new file in an existing directory.
The helper creates it locally with mode 0600 before launching the VM.
Keep credentials out of output and shell tracing. Treat exception text and
logs as sensitive. Successful stages stay quiet on the console.

The output image belongs to the builder project. Keep it until all workers
are retired. The helper never overwrites or deletes an image. After an
interrupted capture, inspect the named image before trying again.

Pass an optional `profile=readiness.Profile(...)` for the resulting worker.
Provide `metadata_check=` and `return_path_check=` Bash scripts exactly when
required by that profile. Each must exit zero only after verifying its
respective requirement from the builder. HTTPS profiles require runplz
5.21 or later on the builder for the endpoint probe. Assign the same profile
and `baked.readiness_receipt` to the worker config. The timestamp precedes capture. Check freshness with
`readiness.assess(worker)` and re-probe on a representative worker as needed.
The receipt records builder-site checks and cannot prove a later boot succeeded.

The temporary VM has a DELETE deadline and an auto-deleting boot disk.
The helper [stops the VM for capture](https://docs.cloud.google.com/compute/docs/images/create-custom)
and verifies the [source disk ID](https://docs.cloud.google.com/compute/docs/reference/rest/v1/images).
It checks both VM and disk deletion on success and failure.
[GCE clears the deadline when stopped](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).
If the driver is killed or access is lost, a stopped VM or disk can remain
billable. After the driver exits, inspect the pending JSON record under
`$XDG_STATE_HOME/runplz/builders/` (default `~/.local/state/runplz/builders/`).
Call `readiness.cleanup_native_builder(launch_id)` with its filename stem
from the original account. Recovery refuses changed identities. If it
cannot verify ownership, inspect the named resources in GCE.

## Observe running work

Enable `env={"RUNPLZ_TELEMETRY": "1"}` on a function. The worker can emit
`telemetry.emit("wait", "task_1", reason="ram", requested={"ram_bytes": 2**30})`
or `telemetry.emit("sample", "task_1", observed={"gpu": 0, "gpu_percent": 80})`
using `from runplz import telemetry`. Other lifecycle kinds are `admit`
and `release`. Metrics accept nonnegative CPU, CPU percent, RAM bytes,
disk bytes, GPU index, GPU percent and VRAM bytes. Use opaque task identifiers
of at most 48 letters, digits, underscores or hyphens. Never use secrets.

Poll `batch = future.observations(cursor)` with an initial cursor of zero.
Consume `batch["events"]`, then advance to `batch["cursor"]`. The cursor
orders arrivals. Use `attempt_id`, `sequence` and `observed_at` to replay
worker order. Missing sequence numbers appear as gaps until late delivery.
Check `dropped`, `saturated`, `age_seconds` and `status` before making
scheduling decisions. A quiet channel provides no proof of free resources.
The driver keeps 256 observations, with up to 8,192 records of 1 KiB each
per attempt on the worker. Samples are limited to five per second per
worker process. Emit from a single coordinator. The terminal execution
receipt includes retained samples for each attempt.

Local Docker uses the output mount. Attached SSH, GCE, AWS and Brev runs use
a dedicated file on the existing SSH log connection. Application logs
continue on stderr. Missing transport can mean incomplete observations.
Other backends and detached calls report unsupported. No observation
triggers a retry, new login, allocation, provider switch or cancellation.

## Publish large GCS files in parallel

Set `RUNPLZ_GCS_COMPOSITE_PARTS=4` in worker env to opt in. Without this
setting GCS uses its ordinary upload path. Choose 2–32 components for
files above the multipart threshold (64 MiB by default), up to 128 GiB
per file. Allow up to one extra copy per in-flight file in the destination
bucket. The JSON driver uses generation conditions on each temporary
object, checks server-supplied component checksums against the bytes used
to compute the file SHA-256, then [composes pinned generations](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/compose).
Uploads share the worker transfer budget. Each file uses at most eight
upload threads. The final manifest is committed after verified publication.
Resuming with `skip_verified` rechecks a pinned generation by reading its
bytes. This incurs reads. The driver tries to remove only its own temporary
generations, including on failure. Check bucket lifecycle rules for crashes
or permission loss. [Retention and soft deletion](https://docs.cloud.google.com/storage/docs/parallel-composite-uploads)
can retain chargeable data. Use a bucket where temporary writes, reads,
composition and deletion are permitted.

With telemetry enabled, `future.events()` includes throttled publication
updates. The publication receipt's `progress` includes acknowledged payload
bytes, timestamp of last progress, retries and times in seconds. Durations
measure work and may overlap. Upload time includes provider-side verification
and retries. Counters are provisional until the manifest succeeds.

### Reproduce the offline comparison

From the repository with the test dependencies installed, save this script
as `/tmp/compare_upload.py`, then run
`PYTHONPATH=. python /tmp/compare_upload.py 0` and
`PYTHONPATH=. python /tmp/compare_upload.py 4` in separate processes.

```python
import resource, runpy, sys, tempfile, time
from pathlib import Path
from runplz.storage.object_store import GCSProvider

fake = runpy.run_path("tests/test_composite.py")
store = fake["Store"](delay=0.04)
parts = int(sys.argv[1])
provider = GCSProvider(transport=store, multipart_part_size=8*1024**2)
with tempfile.TemporaryDirectory() as d:
    path = Path(d)/"synthetic"
    with path.open("wb") as f:
        f.truncate(512*1024**2)
    start, cpu = time.monotonic(), time.process_time()
    info = provider.put(fake["REF"],path,profile=fake["PROFILE"],overwrite=False,composite_parts=parts)
    seconds = time.monotonic()-start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(parts, round(seconds,2), round(time.process_time()-cpu,2),
          round(512/seconds,1), round(rss/(2**20 if sys.platform=="darwin" else 1024),1),
          {k:store.actions.count(k) for k in ("POST","PUT","DELETE")})
```

One macOS run with 512 MiB, 8 MiB chunks and a simulated 40 ms delay per
PUT produced these results. The transport computes checksums in process.
This measures sensitivity to latency and excludes real network costs.

| Parts | Seconds | CPU seconds | MiB/s | Peak RSS MiB | POST / PUT / DELETE |
|---|---|---|---|---|---|
| Sequential | 4.62 | 1.33 | 110.9 | 44.1 | 1 / 64 / 0 |
| 4 | 2.20 | 2.15 | 232.6 | 73.7 | 5 / 64 / 4 |

### GCE boot disks and fixed scratch

Use `GcpConfig(boot_disk_type="balanced")` or `"fast"` to keep different GPU
families eligible for an `Accelerator` request. The plan shows the concrete disk
for each candidate. Fast requests use pd-ssd where supported. C4 and G4 use
hyperdisk-balanced for both tiers. With the type unset, C3, C4 and G4 default
to hyperdisk-balanced, N1, A2, A3 High and G2 to pd-balanced, and N2 keeps
the provider default. Use the resolved keys in custom price cards. Explicit
provider types are pins. Incompatible candidates appear in the accelerator
exclusions and incompatible pinned launches fail before VM creation.

Automatic CPU selection still uses N2. For a C3 or C4 VM specify
`machine_type`, for example `"c3-standard-176-lssd"`. The plan includes
176 vCPUs, 704 GB RAM and 12,000 GiB of fixed scratch (32 × 375 GiB).
The scratch request is a minimum against the fixed capacity. A plain C3/C4
VM has none. The create command uses gVNIC and never adds extra SSDs.
These tables cover virtual machines, excluding bare metal.

Sources include Google's [general-purpose machine
tables](https://docs.cloud.google.com/compute/docs/general-purpose-machines)
and [GPU machine disk support](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines).
