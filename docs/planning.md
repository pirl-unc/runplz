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

Key rates by provider, region and `on_demand` or `spot`. Machine prices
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

Omit `--prices` or Python `prices=` for a small USD list-price snapshot
dated 2026-12-18. The [snapshot](../runplz/prices.py) covers selected A2,
G2, N2 and C3 Linux on-demand machines in `us-east1` and specified zonal
disk types. It includes the [machine tables](https://cloud.google.com/products/compute/pricing/general-purpose),
[accelerator prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[regional A2 cross-check](https://instances.usage.ai/gcp/compute/region/us-east1),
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
