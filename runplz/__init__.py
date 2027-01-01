"""runplz — tiny Modal-shaped job harness.

One Python decoration, nine backends (local Docker, Brev, SSH, GCP, AWS,
Modal, Colab, Cloudflare, Slurm). Smallest working script — a single
``@app.function`` is enough; runplz auto-runs it as the entrypoint when
there's exactly one:

    # jobs/train.py
    from runplz import App, Image

    app = App("my-job")

    @app.function(
        image=Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime"),
        gpu="T4",
    )
    def train():
        import torch
        print("cuda available:", torch.cuda.is_available())

Run it from the CLI:

    runplz local jobs/train.py                       # docker on your machine
    runplz brev  jobs/train.py                       # ephemeral GPU box
    runplz ssh   --host gpu.example.com jobs/train.py
    runplz gcp   jobs/train.py                       # ephemeral GCE VM
    runplz aws   jobs/train.py                       # ephemeral EC2 instance
    runplz modal jobs/train.py
    runplz slurm jobs/train.py                       # HPC Slurm batch job

Multi-step driver? Add an explicit ``@app.local_entrypoint()`` and call
``.remote()``, ``.map()``, or ``.spawn()`` + ``gather()``.
"""

from runplz import storage
from runplz.accelerators import Accelerator, Device
from runplz.app import (
    App,
    Function,
    GatherError,
    MapError,
    RemoteFuture,
    Retries,
    ShardResult,
    gather,
)
from runplz.backends.provisioning import CapacityExhausted, WorkerBootError
from runplz.config import (
    AwsConfig,
    BrevConfig,
    CloudflareConfig,
    ColabConfig,
    FlexStart,
    GcpConfig,
    ModalConfig,
    SlurmConfig,
    SshConfig,
)
from runplz.controller import (
    ControllerHandle,
    ControllerSpec,
    launch_controller,
    plan_controller,
)
from runplz.discovery import BackendAvailability, detect_backends, resolve_backend
from runplz.errors import (
    ContainerLaunchError,
    DiskFullError,
    GpuOutOfMemoryError,
    JobFailureError,
    JobTimeoutError,
    OutOfMemoryError,
    PreemptedError,
)
from runplz.image import Image, ImageOp
from runplz.performance import Workload
from runplz.placement import PlacementCandidate, PlacementPolicy, StockoutLedger
from runplz.readiness import BakedEnvironment, bake_environment, cleanup_builder
from runplz.runs import DetachedRun, reattach
from runplz.teardown import TeardownPool, TeardownRecord, teardown_scope, wait_for_teardowns
from runplz.version import __version__

__all__ = [
    "App",
    "BackendAvailability",
    "detect_backends",
    "resolve_backend",
    "Accelerator",
    "Device",
    "Workload",
    "PlacementCandidate",
    "PlacementPolicy",
    "StockoutLedger",
    "BakedEnvironment",
    "bake_environment",
    "cleanup_builder",
    "ControllerSpec",
    "ControllerHandle",
    "launch_controller",
    "plan_controller",
    "Function",
    "Retries",
    "ShardResult",
    "MapError",
    "RemoteFuture",
    "GatherError",
    "CapacityExhausted",
    "WorkerBootError",
    "gather",
    "JobFailureError",
    "OutOfMemoryError",
    "GpuOutOfMemoryError",
    "ContainerLaunchError",
    "DiskFullError",
    "JobTimeoutError",
    "PreemptedError",
    "DetachedRun",
    "reattach",
    "TeardownPool",
    "TeardownRecord",
    "teardown_scope",
    "wait_for_teardowns",
    "Image",
    "ImageOp",
    "storage",
    "AwsConfig",
    "BrevConfig",
    "CloudflareConfig",
    "ColabConfig",
    "FlexStart",
    "GcpConfig",
    "ModalConfig",
    "SlurmConfig",
    "SshConfig",
    "__version__",
]
