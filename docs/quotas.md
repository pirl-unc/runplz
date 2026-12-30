# Quotas, reservations and capacity

Use a candidate from the [placement guide](planning.md#inspect-a-placement-before-launch). Taking a snapshot contacts the provider. Reserving against that snapshot only coordinates participating drivers.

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
