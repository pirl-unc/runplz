# Estimate costs and duration

Start with the [placement example](planning.md#inspect-a-placement-before-launch). Pass a rate file or use the bundled estimates. The examples below use the same job and sizes as that guide.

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
