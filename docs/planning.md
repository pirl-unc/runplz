# Plan placement before launch

Use `fn.worker_plan()` for placement and expiry. Use `fn.plan()` for the same policy plus candidates, transfers, costs and blocked reasons. In a [worker pool](reuse-and-retention.md#run-multiple-shards-per-vm), both size the whole VM. Invalid placement raises from `worker_plan()` and appears as an error in the full report.

- [Pricing, durations and transfers](pricing.md)
- [Quotas and reservations](quotas.md)
- [Hardware and performance](hardware.md)
- [Monitoring](monitoring.md)
- [Parallel GCS publication](storage.md#publish-large-gcs-files-in-parallel)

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

task = process.with_options(min_gpu_memory=24)

if __name__ == "__main__":
    plan = task.plan("gcp", duration_seconds=(600, 1200), size_estimates={"/data": 2**30})
    for candidate in plan["candidates"]:
        print(candidate["machine"], candidate["zone"], candidate["estimate"]["unknowns"])
```

Save this as `job.py`. Running `python job.py` previews the clone with a 24 GB minimum. The CLI below selects the registered `process` function with its original requirements. For the same minimum in both paths, set it on the decorator. See [the price and size files](pricing.md) for the optional JSON inputs.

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
The driver advances on confirmed stockouts and skips a machine or
accelerator type that GCE explicitly reports missing in that zone. Budget for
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

The default GPU family is `common-cu129-ubuntu-2404-nvidia-580` from
`deeplearning-platform-release`. Automatic selection supports floors up to
580 on this family and up to 595 on the R595 family. When runplz installs
Docker on an NVIDIA host, it configures the NVIDIA Container Toolkit,
refreshes the Container Device Interface (CDI) device list and restarts
Docker before launch. An existing, reachable daemon keeps its configuration.

Higher requirements need a compatible custom or native image. G4 retains
its 580 minimum. Explicit pins are preserved and
known incompatible driver branches on provider images fail during planning.
When a minimum is set, runplz checks every driver version reported by
`nvidia-smi` after SSH connects, before warming or staging work. Missing
or unreadable versions stop the launch.

Choose the minimum for the application. For images that already have
Docker, verify that the NVIDIA runtime is ready for GPU jobs.
The driver branch alone cannot guarantee CUDA feature compatibility.
Consult [NVIDIA's CUDA 13.3.1 release notes](https://docs.nvidia.com/cuda/archive/13.3.1/cuda-toolkit-release-notes/)
and [minor version compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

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
