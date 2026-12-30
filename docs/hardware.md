# Hardware and performance

Inspect devices, describe requirements and measure a workload before [comparing placements](planning.md#compare-independent-targets-for-one-function).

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
