"""Per-backend config objects.

Validation runs at construction time so invalid configs raise before the
job ever starts. Defaults rely on each tool's native auth (`brev login`,
`~/.modal.toml`).

There's no shared base config today — see README "Why not one unified
config?". Brev has several meaningful provisioning knobs; Modal has
nothing we expose. If that ever changes (e.g. both grow a shared
concept like per-App secrets), factor into a `BaseConfig` then.
"""

__all__ = [
    "BrevConfig",
    "SshConfig",
    "ModalConfig",
    "FlexStart",
    "GcpConfig",
    "AwsConfig",
    "ColabConfig",
    "CloudflareConfig",
    "SlurmConfig",
    "BACKEND_CONFIG_TYPES",
    "BACKEND_CONFIG_ATTRS",
    "validate_backend_config_overrides",
    "apply_backend_config_overrides",
    "resolve_backend_config",
]


import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from runplz.inventory import Ec2Placement
    from runplz.placement import PlacementPolicy

from runplz.accelerators import Device
from runplz.readiness import BakedEnvironment, NativeEnvironment, Profile, Receipt

_VALID_BREV_MODES = ("vm", "container")
_VALID_BREV_ON_FINISH = ("stop", "delete", "leave")

# SSH-backend on_finish: user owns the VM lifecycle, so runplz never
# stops/deletes on our end. "leave" is the only valid option.
_VALID_SSH_ON_FINISH = ("leave",)


@dataclass(frozen=True)
class BrevConfig:
    # When True and `--instance <name>` points at a box that does not exist,
    # runplz provisions it via `brev create`. When False (default), a missing
    # instance is a hard error so a typoed instance name can't silently create
    # a brand-new billed box — opt in explicitly when you actually want
    # programmatic creation.
    auto_create_instances: bool = False
    # Optional explicit instance type (e.g. "n1-standard-4:nvidia-tesla-t4:1").
    # When set, takes precedence over the constraint-based picker. When None
    # (default), `brev search` is driven by the function's resource
    # constraints and the cheapest matching type is picked.
    instance_type: Optional[str] = None
    # Provisioning mode:
    # - "container" (default): `brev create --mode container --container-image
    #   <base>` where `<base>` comes from Image.from_registry(...). The box
    #   *is* the user's image; our backend skips docker entirely and runs the
    #   declared apt/pip layer ops inline over ssh. Lighter host footprint
    #   and sidesteps the `docker run --gpus all` path that historically
    #   wedged SSH on Brev GPU boxes (see docs/brev-ssh-bug-report.md).
    #   Requires Image.from_registry(...) — Dockerfile images don't
    #   translate to inline installs.
    # - "vm": `brev create` provisions a full VM with Brev's sidecar stack
    #   (grafana, influxdb, jupyter, cloudflared). User code runs inside
    #   `docker run --gpus all ...` on top of that. Use when you need a
    #   user Dockerfile (`Image.from_dockerfile`) or the legacy native path
    #   (`use_docker=False`).
    mode: str = "container"
    # Legacy escape hatch for VM mode — skip docker, install the training
    # environment natively (apt + python3-venv + pip) and run the user's job
    # directly over ssh. Kept for boxes where mode="container" isn't an
    # option (different provider / legacy flow).
    use_docker: bool = True
    # What to do with the Brev box when the App exits (success OR failure).
    # Matches Modal's ephemeral-compute model by default.
    # - "stop" (default): `brev stop <instance>`. Disk + image cached so the
    #   next run starts fast. Incurs a small disk charge while stopped.
    # - "delete": `brev delete <instance>`. Zero ongoing cost; full rebuild
    #   on next run.
    # - "leave": never touch the box. Opt-in for interactive workflows where
    #   you're using the same box for dev + jobs. Current pre-3.2 behavior.
    on_finish: str = "stop"
    # Wall-clock cap on the remote run. When None (default), the job runs
    # until it finishes or the user Ctrl-Cs. When set, runplz kills the
    # remote container/process after this many seconds and raises
    # RuntimeError, so a wedged/infinite-loop job can't keep billing
    # forever. Distinct from `Function(timeout=...)` which applies only
    # to Modal — this is a Brev-specific kill-switch enforced by runplz.
    max_runtime_seconds: Optional[int] = None
    # Optional application-progress watchdog for detached runs. Disabled by
    # default because legitimate build/download phases can be quiet.
    max_inactivity_seconds: Optional[int] = None
    inactivity_action: str = "diagnose"
    # When True, normal completion triggers VM stop/delete in a bounded
    # background thread pool so downstream stages start immediately (#521).
    async_teardown: bool = False
    # How long to wait for the freshly-provisioned Brev box to become
    # SSH-reachable before giving up. Default 1800s (30 min) covers
    # 8×A100/H100 cold boots on Denvr / OCI (observed 15-18 min). Bump
    # to 2400+ for exotic shapes that take longer (issue #34).
    ssh_ready_wait_seconds: int = 1800
    # How many fallback instance types to pass to `brev create`. When
    # > 1, runplz feeds the selector's top-N ranked candidates via
    # repeated `--type` flags and Brev's own retry loop tries them in
    # order — if Nebius fails on type A, Brev transparently falls back
    # to type B on e.g. OCI. Only applies to auto-picked types; when
    # `instance_type` is pinned explicitly, that one type is still the
    # only one passed. Set to 1 for the pre-3.9 behavior (single type).
    instance_type_fallback_count: int = 3
    # Provider prefixes to drop from `brev search` results before the
    # selector ranks candidates. Match is case-insensitive against the
    # type string's leading dotted/underscored segment(s) — e.g. the
    # default `("oci",)` filters out types like `oci.a100x8.sxm.brev-dgxc`.
    # Default blocks OCI because Brev support has confirmed (issue #62)
    # that the OCI launchpad path is broken at their backend layer
    # (cloudCredId/workspaceGroupId rejection on every create call), so
    # silently feeding it to runplz costs the user a confusing failure
    # that no client-side fix can resolve. Set to () to disable, or
    # extend if other providers misbehave for your org.
    exclude_providers: tuple = ("oci",)

    def __post_init__(self):
        if self.mode not in _VALID_BREV_MODES:
            raise ValueError(
                f"BrevConfig.mode must be one of {_VALID_BREV_MODES}; got {self.mode!r}."
            )
        if self.mode == "container" and not self.use_docker:
            raise ValueError(
                "BrevConfig(mode='container', use_docker=False) is contradictory. "
                "use_docker only applies to mode='vm'. In mode='container' the "
                "box itself is the user's image — there's no inner docker to skip."
            )
        if self.instance_type is not None and not self.instance_type.strip():
            raise ValueError("BrevConfig.instance_type must be a non-empty string (or None).")
        _validate_remote_common("BrevConfig", self, valid_on_finish=_VALID_BREV_ON_FINISH)
        if (
            not isinstance(self.instance_type_fallback_count, int)
            or self.instance_type_fallback_count < 1
        ):
            raise ValueError(
                f"BrevConfig.instance_type_fallback_count must be a positive int "
                f"(1 = no fallback); got {self.instance_type_fallback_count!r}."
            )
        if not isinstance(self.exclude_providers, tuple):
            raise ValueError(
                f"BrevConfig.exclude_providers must be a tuple of strings; "
                f"got {type(self.exclude_providers).__name__}."
            )
        for prefix in self.exclude_providers:
            if not isinstance(prefix, str) or not prefix.strip():
                raise ValueError(
                    f"BrevConfig.exclude_providers entries must be non-empty strings; "
                    f"got {prefix!r}."
                )


@dataclass(frozen=True)
class SshConfig:
    """Config for the `ssh` backend — dispatch to a user-owned remote box.

    The actual ssh target (hostname / alias) isn't stored here; it comes
    through `App.bind("ssh", host=...)` or `runplz ssh --host ...`, same
    shape as `BrevConfig` + `--instance`. This dataclass holds everything
    that's shape-of-the-remote, not which remote.

    Lifecycle is minimal: runplz never provisions and never tears down.
    We assume the user manages their own box. `on_finish` is pinned to
    `"leave"` for that reason.
    """

    # Optional ssh user. When None, the local ssh config / URL is used.
    user: Optional[str] = None
    # Optional ssh port. When None, ssh's default (22 or whatever the user's
    # config sets).
    port: Optional[int] = None
    # Private key to authenticate with. None → ssh's own resolution (agent,
    # ~/.ssh/id_*, or an IdentityFile entry). Set it when the box uses a
    # key that ssh would not otherwise offer.
    ssh_key_path: Optional[str] = None
    # True (default): build/pull a docker image on the remote and `docker
    # run` the bootstrap. Mirrors BrevConfig(mode="vm", use_docker=True).
    # False: install a python venv on the remote and run the bootstrap
    # natively. Mirrors BrevConfig(mode="vm", use_docker=False).
    use_docker: bool = True
    # The user owns the box; runplz never stops or deletes it.
    on_finish: str = "leave"
    # Wall-clock kill-switch on the remote run. Same semantics as
    # BrevConfig.max_runtime_seconds.
    max_runtime_seconds: Optional[int] = None
    max_inactivity_seconds: Optional[int] = None
    inactivity_action: str = "diagnose"
    # How long to wait for the SSH box to become reachable before giving
    # up. Default 1800s (30 min). Mostly matters when the user is
    # booting the box themselves just before the runplz invocation;
    # for always-on dev boxes the ssh probe succeeds on the first try.
    ssh_ready_wait_seconds: int = 1800

    def __post_init__(self):
        if self.port is not None and not (0 < self.port < 65536):
            raise ValueError(
                f"SshConfig.port must be a valid TCP port (1-65535) or None; got {self.port!r}."
            )
        _validate_ssh_key_path("SshConfig", self.ssh_key_path)
        if self.user is not None and not self.user.strip():
            raise ValueError("SshConfig.user must be a non-empty string (or None).")
        _validate_remote_common(
            "SshConfig",
            self,
            valid_on_finish=_VALID_SSH_ON_FINISH,
            on_finish_note=" (runplz never stops/deletes a user-owned SSH box.)",
        )


@dataclass(frozen=True)
class ModalConfig:
    """Modal launch policy. Auth and environment use the Modal CLI's configuration.

    Detached jobs return after submission and require a volume mounted at /out.
    Use `runplz collect` later to download their run-specific outputs.
    """

    detach: bool = False
    # Extra dockerignore/gitignore-style patterns excluded when Modal copies the
    # local repo into `/workspace` via `Image.pip_install_local_dir(...)`. The
    # entrypoint script itself is always preserved.
    exclude: tuple = ()
    baked_environment: Optional[BakedEnvironment] = None
    readiness: Optional[Profile] = None
    readiness_receipt: Optional[Receipt] = None

    def __post_init__(self):
        if not isinstance(self.detach, bool):
            raise ValueError("ModalConfig.detach must be a bool.")
        if not isinstance(self.exclude, tuple):
            raise ValueError(
                f"ModalConfig.exclude must be a tuple of glob patterns; "
                f"got {type(self.exclude).__name__}."
            )
        for pattern in self.exclude:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(
                    f"ModalConfig.exclude entries must be non-empty strings; got {pattern!r}."
                )
        _validate_baked_and_readiness("ModalConfig", self, backend="modal")


_VALID_CLOUD_ON_FINISH = ("delete", "stop", "leave")


@dataclass(frozen=True)
class FlexStart:
    """GCE standalone queue validity and mandatory VM runtime, in seconds."""

    request_valid_for_seconds: int
    max_run_seconds: int

    def __post_init__(self):
        wait = self.request_valid_for_seconds
        if type(wait) is not int or (wait != 0 and not 90 <= wait <= 7200):
            raise ValueError("Flex-start wait must be zero or 90–7200 seconds")
        if type(self.max_run_seconds) is not int or not 600 <= self.max_run_seconds <= 604800:
            raise ValueError("Flex-start runtime must be 600–604800 seconds")


@dataclass(frozen=True)
class GcpConfig:
    """Config for the `gcp` backend — provision a GCE VM, run, tear down.

    runplz shells out to `gcloud` rather than the Python SDK: the core
    stays dependency-free, and the test suite's billed-CLI guard already
    covers `gcloud` (see tests/conftest.py), so a test that forgets to mock
    cannot quietly launch a paid instance.

    Auth is whatever `gcloud` already has — ADC or `gcloud auth login`.
    runplz never handles credentials and never writes them anywhere.

    Networking is pinned, never created: pass an existing `network` /
    `subnet` if the default VPC isn't what you want. runplz will not create
    firewall rules for you.
    """

    # Required. The GCP project and zone to create the instance in.
    project: str = ""
    zone: str = ""
    # Machine type (e.g. "a2-highgpu-1g"). None → derived from the
    # function's gpu / min_gpus / min_cpu / min_memory.
    machine_type: Optional[str] = None
    # Accelerator type (e.g. "nvidia-tesla-a100"). None → derived from
    # `Function.gpu`. Ignored when the machine type has GPUs built in
    # (a2/a3 shapes ship with their accelerators attached).
    accelerator: Optional[str] = None
    # Boot image. None -> auto-selected per placement: Ubuntu 24.04 LTS for CPU
    # workers, Deep Learning VM (driver 580) or Ubuntu accelerator image (driver
    # 595) for GPU workers. Set both `image_family` and `image_project` to pin
    # an explicit family, or `image_project` alone with `native_environment`.
    image_family: Optional[str] = None
    image_project: Optional[str] = None
    # Boot disk. None → Function.min_disk, else GCP's default.
    boot_disk_gb: Optional[int] = None
    # Portable tier (balanced/fast), exact provider type, or family default.
    boot_disk_type: Optional[str] = None
    # Existing network / subnet to attach to. None → project default.
    network: Optional[str] = None
    subnet: Optional[str] = None
    # Omit external IP (`--no-address`), required by org policies enforcing
    # `constraints/compute.vmExternalIpAccess`.
    no_address: bool = False
    # Tunnel SSH and rsync through Identity-Aware Proxy (`gcloud compute
    # start-iap-tunnel`). None (default) enables IAP automatically when
    # `no_address=True` and uses external-IP `config-ssh` otherwise.
    iap_tunnel: Optional[bool] = None
    # Optional SSH login user / private key override for IAP or private-IP SSH.
    # None → resolved from `gcloud compute ssh --dry-run` (supports both OS
    # Login and project-metadata keys).
    ssh_user: Optional[str] = None
    ssh_key_path: Optional[str] = None
    # Service account + scopes for the instance. None → project default
    # (or `cloud-platform` when `detach=True` with `on_finish` in delete/stop
    # so the VM can invoke Compute Engine APIs to tear itself down).
    service_account: Optional[str] = None
    scopes: Optional[str] = None
    # Spot (preemptible) capacity. Cheaper, can be reclaimed mid-run.
    spot: bool = False
    # When True (with spot=True), automatically fall back to on-demand capacity
    # if all Spot placements stock out, or on the final retry after PreemptedError.
    spot_fallback_to_on_demand: bool = False
    # What to do with the instance when the run ends. "delete" is the
    # default because an ephemeral box nothing will reuse is a pure
    # billing leak if left running.
    on_finish: str = "delete"
    # When True, verified completions trigger VM stop/delete in a bounded
    # background thread pool so downstream stages start immediately (#521).
    async_teardown: bool = False
    # Launch the workload detached and return immediately without holding SSH
    # open. When True, `on_finish` (`delete`/`stop`) is delegated to the VM
    # itself via a post-exit cleanup hook with a seven-day provider limit
    # unless max_runtime_seconds specifies another duration.
    detach: bool = False
    # Explicitly allow deletion even when durable output delivery is unconfirmed.
    discard_outputs: bool = False
    # Build/pull a docker image on the instance (True) vs installing a
    # python venv natively (False). Same meaning as SshConfig.use_docker.
    use_docker: bool = True
    max_runtime_seconds: Optional[int] = None
    # Application-progress watchdog, same semantics as BrevConfig/SshConfig.
    # Disabled by default because build and download phases are legitimately
    # quiet.
    max_inactivity_seconds: Optional[int] = None
    inactivity_action: str = "diagnose"
    ssh_ready_wait_seconds: int = 1800
    # Additional zones in the primary region, tried in order per GPU model.
    fallback_zones: tuple[str, ...] = ()
    # Print every gcloud command instead of running it. Nothing is created,
    # nothing is billed — for checking what a config would actually do.
    dry_run: bool = False
    # Deadline for starting extra placement attempts after a full stockout.
    capacity_wait_seconds: int = 0
    flex_start: Optional[FlexStart] = None
    exclude_gpus: tuple[str, ...] = ()
    native_environment: Optional[NativeEnvironment] = None
    baked_environment: Optional[BakedEnvironment] = None
    readiness: Optional[Profile] = None
    readiness_receipt: Optional[Receipt] = None
    # Optional NVIDIA driver branch floor for every GPU placement.
    minimum_driver_major: Optional[int] = None
    # Fallback nameservers applied on GCE workers when the default resolver
    # (169.254.169.254) fails lookup (e.g. region-scoped VPC Cloud DNS peering).
    # Pass () to disable the worker DNS probe and fallback.
    dns_fallback_nameservers: tuple[str, ...] = ("8.8.8.8", "8.8.4.4")
    # Optional provider-agnostic placement & stockout failover policy (#522).
    placement_policy: Optional["PlacementPolicy"] = None

    @property
    def provisioning(self):
        return "flex_start" if self.flex_start else ("spot" if self.spot else "on_demand")

    def __post_init__(self):
        _validate_baked_and_readiness("GcpConfig", self, backend="gcp")
        for field_name in ("image_family", "image_project"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"GcpConfig.{field_name} must be a non-empty string or None")
        if self.image_family and not self.image_project:
            raise ValueError(
                "GcpConfig.image_project is required when image_family is set "
                "(e.g. image_project='ubuntu-os-cloud' or 'deeplearning-platform-release')"
            )
        if self.image_project and not self.image_family and self.native_environment is None:
            raise ValueError(
                "GcpConfig.image_family is required when image_project is set "
                "(unless native_environment selects an explicit image)"
            )
        if not isinstance(self.dns_fallback_nameservers, (tuple, list)):
            raise ValueError(
                "GcpConfig.dns_fallback_nameservers must be a sequence of IP addresses"
            )
        normalized_ns = []
        for ns in self.dns_fallback_nameservers:
            if not isinstance(ns, str):
                raise ValueError(f"Invalid DNS fallback nameserver: {ns!r}")
            try:
                normalized_ns.append(str(ipaddress.ip_address(ns.strip())))
            except ValueError as exc:
                raise ValueError(f"Invalid DNS fallback nameserver: {ns!r}") from exc
        object.__setattr__(self, "dns_fallback_nameservers", tuple(normalized_ns))
        if self.minimum_driver_major is not None and (
            type(self.minimum_driver_major) is not int or self.minimum_driver_major <= 0
        ):
            raise ValueError("GcpConfig.minimum_driver_major must be a positive integer")
        if self.native_environment is not None and (
            not isinstance(self.native_environment, NativeEnvironment)
            or self.use_docker
            or self.on_finish != "delete"
            or self.detach
        ):
            raise ValueError("Preinstalled images require attached native workers with deletion")
        if self.readiness is not None and not isinstance(self.readiness, Profile):
            raise ValueError("Expected a readiness.Profile")
        if self.readiness_receipt is not None and (
            not self.readiness or not isinstance(self.readiness_receipt, Receipt)
        ):
            raise ValueError("A readiness.Receipt needs its execution profile")
        if self.flex_start is not None:
            if not isinstance(self.flex_start, FlexStart):
                raise ValueError("Use FlexStart for GcpConfig.flex_start")
            if self.spot or self.detach or self.on_finish == "leave":
                raise ValueError(
                    "Flex-start requires attached, non-Spot workers with delete or stop"
                )
        if not isinstance(self.exclude_gpus, (tuple, list)) or not all(
            isinstance(g, str) and g.strip() for g in self.exclude_gpus
        ):
            raise ValueError("exclude_gpus must be a sequence of GPU names")
        object.__setattr__(self, "exclude_gpus", tuple(self.exclude_gpus))
        if (
            type(self.capacity_wait_seconds) is not int
            or not 0 <= self.capacity_wait_seconds <= 86400
        ):
            raise ValueError("GcpConfig.capacity_wait_seconds must be an integer from 0 to 86400.")
        _validate_remote_common("GcpConfig", self, valid_on_finish=_VALID_CLOUD_ON_FINISH)
        if not (self.project or "").strip():
            raise ValueError(
                "GcpConfig.project is required, e.g. GcpConfig(project='my-proj', "
                "zone='us-central1-a'). runplz does not guess it from your "
                "gcloud config — an instance billed to the wrong project is "
                "worse than an error."
            )
        if not (self.zone or "").strip():
            raise ValueError(
                "GcpConfig.zone is required, e.g. GcpConfig(project='my-proj', "
                "zone='us-central1-a'). GPU availability is per-zone, so there "
                "is no safe default."
            )
        if not isinstance(self.fallback_zones, (tuple, list)):
            raise ValueError("GcpConfig.fallback_zones must be an ordered sequence of zones.")
        if self.fallback_zones:
            zones = (self.zone, *self.fallback_zones)
            if any(
                not isinstance(z, str)
                or not re.fullmatch(r"[a-z][a-z0-9-]*[0-9]-[a-z]", z)
                or z[:-2] != self.zone[:-2]
                for z in zones
            ) or len(set(zones)) != len(zones):
                raise ValueError("GcpConfig requires distinct zones in the same region.")
            object.__setattr__(self, "fallback_zones", tuple(self.fallback_zones))
        if not isinstance(self.no_address, bool):
            raise ValueError("GcpConfig.no_address must be a bool.")
        if self.iap_tunnel is not None and not isinstance(self.iap_tunnel, bool):
            raise ValueError("GcpConfig.iap_tunnel must be a bool or None.")
        if not isinstance(self.detach, bool):
            raise ValueError("GcpConfig.detach must be a bool.")
        if not isinstance(self.spot_fallback_to_on_demand, bool):
            raise ValueError("GcpConfig.spot_fallback_to_on_demand must be a bool.")
        if self.spot_fallback_to_on_demand and (not self.spot or self.flex_start is not None):
            raise ValueError(
                "GcpConfig.spot_fallback_to_on_demand requires spot=True without flex_start."
            )
        if not isinstance(self.discard_outputs, bool):
            raise ValueError("GcpConfig.discard_outputs must be a bool.")
        if self.ssh_user is not None and not (
            isinstance(self.ssh_user, str) and self.ssh_user.strip()
        ):
            raise ValueError("GcpConfig.ssh_user must be a non-empty string (or None).")
        _validate_ssh_key_path("GcpConfig", self.ssh_key_path)
        _validate_placement_policy("GcpConfig", self.placement_policy)


@dataclass(frozen=True)
class AwsConfig:
    """Config for the `aws` backend — provision an EC2 instance, run, tear down.

    Shells out to the `aws` CLI for the same reasons as :class:`GcpConfig`.
    Auth is whatever the CLI already has: profile, env vars, or an
    instance/SSO role.

    Unlike GCP, EC2 has no `config-ssh` equivalent that publishes an ssh
    alias for you, so `key_name` is required and the target is built from
    the instance's public IP.

    Point `ssh_key_path` at the private half of that key pair; runplz passes
    it as `-i` (with `IdentitiesOnly=yes`, so a loaded agent cannot offer its
    other keys first and trip the server's MaxAuthTries). Leave it None if
    the key is already agent-loaded or named in your ssh config.

    Networking is pinned, never created: pass an existing `subnet_id` /
    `security_group_id`. The security group must allow inbound TCP 22 from
    wherever you are running runplz, or the run will hang waiting for ssh.
    """

    # Required. Region to launch in.
    region: str = ""
    # Instance type (e.g. "g5.xlarge"). None → derived from the function's
    # gpu / min_gpus / min_cpu / min_memory.
    instance_type: Optional[str] = None
    # AMI id. None → resolve the current Deep Learning AMI from SSM, which
    # ships NVIDIA drivers + docker. AMI ids are region-specific and roll
    # monthly, so hardcoding one would rot.
    ami: Optional[str] = None
    # Required: the EC2 key pair whose private half you hold locally.
    # Without it the instance launches with no way to ssh in.
    key_name: Optional[str] = None
    # Login user for the AMI. Deep Learning AMIs are Ubuntu-based.
    ssh_user: str = "ubuntu"
    # Private half of `key_name`, e.g. "~/.ssh/my-key.pem". None → ssh's own
    # resolution (agent, default name, or an IdentityFile entry). EC2 keys
    # are conventionally saved under a name ssh will not offer on its own,
    # and no Host block can be written in advance because the instance IP
    # does not exist yet — so setting this is usually what you want.
    ssh_key_path: Optional[str] = None
    # Existing VPC bits to attach to. None → account default VPC.
    subnet_id: Optional[str] = None
    security_group_id: Optional[str] = None
    iam_instance_profile: Optional[str] = None
    # Root volume size. None → Function.min_disk, else the AMI's default.
    volume_gb: Optional[int] = None
    # Spot capacity. Cheaper, can be reclaimed mid-run.
    spot: bool = False
    # When True (with spot=True), automatically fall back to on-demand capacity
    # if all Spot placements stock out (#522, parity with GcpConfig).
    spot_fallback_to_on_demand: bool = False
    # Additional subnets in the same region tried in order on capacity stockout (#522).
    fallback_subnets: tuple[str, ...] = ()
    # Deadline for retrying after a full stockout round (#522, parity with GcpConfig).
    capacity_wait_seconds: int = 0
    on_finish: str = "delete"
    async_teardown: bool = False
    # Launch the workload detached and return immediately without holding SSH
    # open, delegating `on_finish` to the EC2 instance itself (#522).
    detach: bool = False
    # Explicitly allow deletion even when durable output delivery is unconfirmed.
    discard_outputs: bool = False
    use_docker: bool = True
    max_runtime_seconds: Optional[int] = None
    # Same watchdog as the other three remote configs; see GcpConfig.
    max_inactivity_seconds: Optional[int] = None
    inactivity_action: str = "diagnose"
    ssh_ready_wait_seconds: int = 1800
    dry_run: bool = False
    # A read-only subnet resolution pins the launch profile, account and AZ.
    placement: Optional["Ec2Placement"] = None
    # Optional provider-agnostic placement & stockout failover policy (#522).
    placement_policy: Optional["PlacementPolicy"] = None
    baked_environment: Optional[BakedEnvironment] = None
    readiness: Optional[Profile] = None
    readiness_receipt: Optional[Receipt] = None

    def __post_init__(self):
        if self.placement is not None:
            from runplz.inventory import Ec2Placement

            if not isinstance(self.placement, Ec2Placement):
                raise ValueError("Expected a resolved EC2 placement")
            if self.region != self.placement.scope.region or self.subnet_id not in (
                None,
                self.placement.subnet_id,
            ):
                raise ValueError("AwsConfig conflicts with resolved EC2 placement")
            object.__setattr__(self, "subnet_id", self.placement.subnet_id)
        if not isinstance(self.detach, bool):
            raise ValueError("AwsConfig.detach must be a bool.")
        if not isinstance(self.discard_outputs, bool):
            raise ValueError("AwsConfig.discard_outputs must be a bool.")
        if not isinstance(self.spot_fallback_to_on_demand, bool):
            raise ValueError("AwsConfig.spot_fallback_to_on_demand must be a bool.")
        if self.spot_fallback_to_on_demand and not self.spot:
            raise ValueError("AwsConfig.spot_fallback_to_on_demand requires spot=True.")
        if not isinstance(self.fallback_subnets, (tuple, list)) or not all(
            isinstance(s, str) and s.strip() for s in self.fallback_subnets
        ):
            raise ValueError(
                "AwsConfig.fallback_subnets must be an ordered sequence of subnet IDs."
            )
        object.__setattr__(
            self, "fallback_subnets", tuple(s.strip() for s in self.fallback_subnets)
        )
        if (
            type(self.capacity_wait_seconds) is not int
            or not 0 <= self.capacity_wait_seconds <= 86400
        ):
            raise ValueError("AwsConfig.capacity_wait_seconds must be an integer from 0 to 86400.")
        _validate_placement_policy("AwsConfig", self.placement_policy)
        _validate_remote_common("AwsConfig", self, valid_on_finish=_VALID_CLOUD_ON_FINISH)
        _validate_ssh_key_path("AwsConfig", self.ssh_key_path)
        if not (self.region or "").strip():
            raise ValueError(
                "AwsConfig.region is required, e.g. AwsConfig(region='us-east-1', "
                "key_name='my-key'). GPU availability and pricing are "
                "per-region, so there is no safe default."
            )
        _validate_baked_and_readiness("AwsConfig", self, backend="aws")


_VALID_COLAB_AUTH = ("oauth2", "adc")
_VALID_COLAB_ON_FINISH = ("stop", "leave")
_VALID_COLAB_TPUS = ("v5e1", "v6e1")
_VALID_COLAB_FUSE_MODES = ("auto", "rclone", "gcsfuse", "stage")


@dataclass(frozen=True)
class ColabConfig:
    """Config for the `colab` backend — provision a Google Colab VM via `colab` CLI.

    Shells out to `colab` (`google-colab-cli`) so the core stays dependency-free
    and the test suite's billed-CLI guard covers `colab` automatically.

    Auth uses `google-colab-cli`'s own OAuth2 keyring token (`auth="oauth2"`,
    default — ideal for personal Google AI / Colab Pro+ / Ultra accounts without
    disturbing GCP service-account ADC) or Application Default Credentials
    (`auth="adc"`).
    """

    auth: str = "oauth2"
    tpu: Optional[str] = None
    high_mem: bool = False
    fallback_to_standard_mem: bool = True
    on_finish: str = "stop"
    max_runtime_seconds: Optional[int] = None
    session_config_path: Optional[str] = None
    client_oauth_config: Optional[str] = None
    exclude: tuple = ()
    mount_drive: bool = False
    drive_mount_point: str = "/content/drive"
    fuse_mode: str = "auto"
    sync_outputs_interval: Optional[int] = None
    sync_outputs_uri: Optional[str] = None
    sync_outputs_patterns: tuple = ()
    detach: bool = False
    dry_run: bool = False

    def __post_init__(self):
        if self.auth not in _VALID_COLAB_AUTH:
            raise ValueError(
                f"ColabConfig.auth must be one of {_VALID_COLAB_AUTH}; got {self.auth!r}."
            )
        if self.tpu is not None:
            if not isinstance(self.tpu, str) or self.tpu.strip().lower() not in _VALID_COLAB_TPUS:
                raise ValueError(
                    f"ColabConfig.tpu must be one of {_VALID_COLAB_TPUS} (or None); "
                    f"got {self.tpu!r}."
                )
        if not isinstance(self.high_mem, bool):
            raise ValueError("ColabConfig.high_mem must be a bool.")
        if not isinstance(self.fallback_to_standard_mem, bool):
            raise ValueError("ColabConfig.fallback_to_standard_mem must be a bool.")
        if self.on_finish not in _VALID_COLAB_ON_FINISH:
            raise ValueError(
                f"ColabConfig.on_finish must be one of {_VALID_COLAB_ON_FINISH}; "
                f"got {self.on_finish!r}."
            )
        if self.max_runtime_seconds is not None and (
            not isinstance(self.max_runtime_seconds, int) or self.max_runtime_seconds <= 0
        ):
            raise ValueError(
                f"ColabConfig.max_runtime_seconds must be a positive int (or None); "
                f"got {self.max_runtime_seconds!r}."
            )
        if self.session_config_path is not None and not str(self.session_config_path).strip():
            raise ValueError("ColabConfig.session_config_path must be a non-empty path (or None).")
        if self.client_oauth_config is not None and not str(self.client_oauth_config).strip():
            raise ValueError("ColabConfig.client_oauth_config must be a non-empty path (or None).")
        if not isinstance(self.exclude, tuple):
            raise ValueError(
                f"ColabConfig.exclude must be a tuple of glob patterns; "
                f"got {type(self.exclude).__name__}."
            )
        for pattern in self.exclude:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(
                    f"ColabConfig.exclude entries must be non-empty strings; got {pattern!r}."
                )
        if not isinstance(self.mount_drive, bool):
            raise ValueError("ColabConfig.mount_drive must be a bool.")
        if (
            not isinstance(self.drive_mount_point, str)
            or not self.drive_mount_point.startswith("/")
            or len(self.drive_mount_point.strip()) < 2
        ):
            raise ValueError(
                "ColabConfig.drive_mount_point must be an absolute path; "
                f"got {self.drive_mount_point!r}."
            )
        if self.fuse_mode not in _VALID_COLAB_FUSE_MODES:
            raise ValueError(
                f"ColabConfig.fuse_mode must be one of {_VALID_COLAB_FUSE_MODES}; "
                f"got {self.fuse_mode!r}."
            )
        if self.sync_outputs_interval is not None and (
            isinstance(self.sync_outputs_interval, bool)
            or not isinstance(self.sync_outputs_interval, int)
            or self.sync_outputs_interval <= 0
        ):
            raise ValueError(
                "ColabConfig.sync_outputs_interval must be a positive int (seconds) or None; "
                f"got {self.sync_outputs_interval!r}."
            )
        if self.sync_outputs_uri is not None and (
            not isinstance(self.sync_outputs_uri, str) or not self.sync_outputs_uri.strip()
        ):
            raise ValueError(
                "ColabConfig.sync_outputs_uri must be a non-empty URI/path string or None; "
                f"got {self.sync_outputs_uri!r}."
            )
        if not isinstance(self.sync_outputs_patterns, tuple):
            raise ValueError(
                "ColabConfig.sync_outputs_patterns must be a tuple of glob patterns; "
                f"got {type(self.sync_outputs_patterns).__name__}."
            )
        for pat in self.sync_outputs_patterns:
            if not isinstance(pat, str) or not pat.strip():
                raise ValueError(
                    f"ColabConfig.sync_outputs_patterns entries must be non-empty strings; "
                    f"got {pat!r}."
                )
        if not isinstance(self.detach, bool):
            raise ValueError("ColabConfig.detach must be a bool.")
        if not isinstance(self.dry_run, bool):
            raise ValueError("ColabConfig.dry_run must be a bool.")


_VALID_CLOUDFLARE_INSTANCES = (
    "lite",
    "basic",
    "standard-1",
    "standard-2",
    "standard-3",
    "standard-4",
)
_VALID_CLOUDFLARE_ON_FINISH = ("destroy", "sleep")
_VALID_CLOUDFLARE_R2_MODES = ("auto", "worker", "fuse")
_CLOUDFLARE_WORKER_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


@dataclass(frozen=True)
class CloudflareConfig:
    """Configuration for the Cloudflare Containers backend (`runplz cloudflare`).

    Targets Cloudflare Containers under the `durable_object` scheduling policy
    for CPU-only horizontal fan-out (up to 4 vCPU, 12 GiB RAM, 20 GB disk per
    container instance). Auth relies on `wrangler login` or
    `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`.
    """

    account_id: Optional[str] = None
    worker_name: Optional[str] = None
    instance_type: Optional[str] = None
    enable_internet: bool = True
    on_finish: str = "destroy"
    keep_worker: bool = True
    max_runtime_seconds: Optional[int] = None
    detach: bool = False
    r2_mount_mode: str = "auto"
    exclude: tuple = ()
    dry_run: bool = False

    def __post_init__(self):
        if self.account_id is not None and (
            not isinstance(self.account_id, str) or not self.account_id.strip()
        ):
            raise ValueError("CloudflareConfig.account_id must be a non-empty string (or None).")
        if self.worker_name is not None:
            if not isinstance(self.worker_name, str) or not _CLOUDFLARE_WORKER_NAME_RE.fullmatch(
                self.worker_name
            ):
                raise ValueError(
                    "CloudflareConfig.worker_name must be 1-63 lowercase letters, digits, "
                    "or hyphens (not starting or ending with a hyphen); "
                    f"got {self.worker_name!r}."
                )
        if self.instance_type is not None and self.instance_type not in _VALID_CLOUDFLARE_INSTANCES:
            raise ValueError(
                f"CloudflareConfig.instance_type must be one of {_VALID_CLOUDFLARE_INSTANCES} "
                f"(or None); got {self.instance_type!r}."
            )
        if not isinstance(self.enable_internet, bool):
            raise ValueError("CloudflareConfig.enable_internet must be a bool.")
        if self.on_finish not in _VALID_CLOUDFLARE_ON_FINISH:
            raise ValueError(
                f"CloudflareConfig.on_finish must be one of {_VALID_CLOUDFLARE_ON_FINISH}; "
                f"got {self.on_finish!r}."
            )
        if not isinstance(self.keep_worker, bool):
            raise ValueError("CloudflareConfig.keep_worker must be a bool.")
        if self.max_runtime_seconds is not None and (
            isinstance(self.max_runtime_seconds, bool)
            or not isinstance(self.max_runtime_seconds, int)
            or self.max_runtime_seconds <= 0
        ):
            raise ValueError(
                f"CloudflareConfig.max_runtime_seconds must be a positive int (or None); "
                f"got {self.max_runtime_seconds!r}."
            )
        if not isinstance(self.detach, bool):
            raise ValueError("CloudflareConfig.detach must be a bool.")
        if self.r2_mount_mode not in _VALID_CLOUDFLARE_R2_MODES:
            raise ValueError(
                f"CloudflareConfig.r2_mount_mode must be one of {_VALID_CLOUDFLARE_R2_MODES}; "
                f"got {self.r2_mount_mode!r}."
            )
        if not isinstance(self.exclude, tuple):
            raise ValueError(
                f"CloudflareConfig.exclude must be a tuple of glob patterns; "
                f"got {type(self.exclude).__name__}."
            )
        for pattern in self.exclude:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(
                    f"CloudflareConfig.exclude entries must be non-empty strings; got {pattern!r}."
                )
        if not isinstance(self.dry_run, bool):
            raise ValueError("CloudflareConfig.dry_run must be a bool.")


_VALID_SLURM_RUNTIMES = ("apptainer", "singularity", "docker", "host")
_VALID_SLURM_SCRATCH_DIRECTIVES = ("tmp", "gres", "none")


@dataclass(frozen=True)
class SlurmConfig:
    """Configuration for the HPC Slurm batch scheduler backend (`runplz slurm`).

    Supports both local login-node submission (``host=None``) and remote
    submission over SSH (``host="longleaf.unc.edu"`` or ``--host ...``), with
    rootless Apptainer/Singularity containers by default.
    """

    host: Optional[str] = None
    partition: Optional[str] = None
    gpu_partition: Optional[str] = None
    account: Optional[str] = None
    qos: Optional[str] = None
    gpu_qos: Optional[str] = None
    gres: Optional[str] = None
    scratch_directive: str = "tmp"
    runtime: str = "apptainer"
    image_uri: Optional[str] = None
    sif_cache_dir: Optional[str] = None
    work_dir: Optional[str] = None
    bind_paths: tuple[str, ...] = ()
    extra_sbatch_args: tuple[str, ...] = ()
    ssh_key_path: Optional[str] = None
    port: Optional[int] = None
    poll_interval_s: float = 5.0
    detach: bool = False
    exclude: tuple[str, ...] = ()
    dry_run: bool = False
    devices: tuple[Device, ...] = ()
    placement_policy: Optional["PlacementPolicy"] = None
    baked_environment: Optional[BakedEnvironment] = None
    readiness: Optional[Profile] = None
    readiness_receipt: Optional[Receipt] = None

    def __post_init__(self):
        if not isinstance(self.devices, tuple):
            raise ValueError("Expected a tuple of Slurm devices in site preference order")
        seen = set()
        for device in self.devices:
            if not isinstance(device, Device) or not re.fullmatch(
                r"[\w.-]+:[\w.-]+", device.name, re.ASCII
            ):
                raise ValueError("Expected a typed Slurm resource name such as gpu:mi250")
            if (device.name.split(":")[0] == "gpu") != (
                device.kind == "gpu"
            ) or device.name in seen:
                raise ValueError("Inconsistent or duplicate Slurm device")
            seen.add(device.name)
        for field_name in (
            "host",
            "partition",
            "gpu_partition",
            "account",
            "qos",
            "gpu_qos",
            "gres",
            "image_uri",
            "sif_cache_dir",
            "work_dir",
            "ssh_key_path",
        ):
            val = getattr(self, field_name)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(
                    f"SlurmConfig.{field_name} must be a non-empty string (or None); got {val!r}."
                )
        if self.runtime not in _VALID_SLURM_RUNTIMES:
            raise ValueError(
                f"SlurmConfig.runtime must be one of {_VALID_SLURM_RUNTIMES}; got {self.runtime!r}."
            )
        if self.scratch_directive not in _VALID_SLURM_SCRATCH_DIRECTIVES:
            raise ValueError(
                f"SlurmConfig.scratch_directive must be one of "
                f"{_VALID_SLURM_SCRATCH_DIRECTIVES}; got {self.scratch_directive!r}."
            )
        for tuple_field in ("bind_paths", "extra_sbatch_args", "exclude"):
            tval = getattr(self, tuple_field)
            if not isinstance(tval, tuple):
                raise ValueError(
                    f"SlurmConfig.{tuple_field} must be a tuple of strings; "
                    f"got {type(tval).__name__}."
                )
            for item in tval:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"SlurmConfig.{tuple_field} entries must be non-empty strings; "
                        f"got {item!r}."
                    )
        if self.port is not None:
            if (
                isinstance(self.port, bool)
                or not isinstance(self.port, int)
                or not (1 <= self.port <= 65535)
            ):
                raise ValueError(
                    f"SlurmConfig.port must be an int in 1..65535 (or None); got {self.port!r}."
                )
        if (
            isinstance(self.poll_interval_s, bool)
            or not isinstance(self.poll_interval_s, (int, float))
            or self.poll_interval_s <= 0
        ):
            raise ValueError(
                f"SlurmConfig.poll_interval_s must be a positive number; "
                f"got {self.poll_interval_s!r}."
            )
        if not isinstance(self.detach, bool):
            raise ValueError("SlurmConfig.detach must be a bool.")
        if not isinstance(self.dry_run, bool):
            raise ValueError("SlurmConfig.dry_run must be a bool.")
        _validate_placement_policy("SlurmConfig", self.placement_policy)
        _validate_baked_and_readiness("SlurmConfig", self, backend="slurm")


def _validate_baked_and_readiness(cls_name: str, cfg: Any, *, backend: str) -> None:
    baked = getattr(cfg, "baked_environment", None)
    if baked is not None:
        if not isinstance(baked, BakedEnvironment):
            raise ValueError(
                f"{cls_name}.baked_environment must be a readiness.BakedEnvironment (or None); "
                f"got {type(baked).__name__}."
            )
        if baked.backend != backend:
            raise ValueError(
                f"{cls_name}.baked_environment has backend={baked.backend!r}, expected {backend!r}."
            )
        if backend == "gcp":
            if getattr(cfg, "native_environment", None) is None and baked.native_environment:
                object.__setattr__(cfg, "native_environment", baked.native_environment)
            if getattr(cfg, "image_project", None) is None and baked.image_project:
                object.__setattr__(cfg, "image_project", baked.image_project)
        elif backend == "aws":
            if baked.location and cfg.region != baked.location:
                raise ValueError(
                    f"AwsConfig.baked_environment is in region {baked.location!r}, "
                    f"not {cfg.region!r}."
                )
            if cfg.ami is None:
                object.__setattr__(cfg, "ami", baked.artifact_id or baked.artifact_ref)
        elif backend == "slurm":
            if cfg.image_uri is None and baked.artifact_ref:
                object.__setattr__(cfg, "image_uri", baked.artifact_ref)
        if (
            getattr(cfg, "readiness", None) is not None
            and getattr(cfg, "readiness_receipt", None) is None
            and baked.readiness_receipt is not None
        ):
            object.__setattr__(cfg, "readiness_receipt", baked.readiness_receipt)

    if getattr(cfg, "readiness", None) is not None and not isinstance(cfg.readiness, Profile):
        raise ValueError("Expected a readiness.Profile")
    if getattr(cfg, "readiness_receipt", None) is not None and (
        not getattr(cfg, "readiness", None) or not isinstance(cfg.readiness_receipt, Receipt)
    ):
        raise ValueError("A readiness.Receipt needs its execution profile")


def _validate_placement_policy(cls_name: str, policy: Any) -> None:
    if policy is None:
        return
    from runplz.placement import PlacementPolicy

    if not isinstance(policy, PlacementPolicy):
        raise ValueError(
            f"{cls_name}.placement_policy must be a PlacementPolicy (or None); "
            f"got {type(policy).__name__}."
        )


def _validate_ssh_key_path(cls_name: str, path) -> None:
    """Reject a key path that ssh will silently ignore.

    `IdentitiesOnly=yes` accompanies `-i`, which is what stops a loaded agent
    from offering its other keys first — but it also means a typo'd path
    doesn't fall back to the agent, it just fails with `Permission denied`.
    On a provisioning backend that surfaces as a 30-minute ssh wait on a
    billed box, so catch it here instead.
    """
    if path is None:
        return
    if not str(path).strip():
        raise ValueError(f"{cls_name}.ssh_key_path must be a non-empty path (or None).")
    if not os.path.exists(os.path.expanduser(str(path))):
        raise ValueError(
            f"{cls_name}.ssh_key_path={path!r} does not exist. runplz passes it "
            f"to ssh as `-i` with IdentitiesOnly=yes, so a wrong path fails "
            f"authentication outright rather than falling back to your agent."
        )


def _validate_remote_common(
    cls_name: str, cfg, *, valid_on_finish, on_finish_note: str = ""
) -> None:
    """Field validation every remote backend config shares.

    All four remote configs carry `on_finish`, `max_runtime_seconds` and
    `ssh_ready_wait_seconds` with identical rules; only the set of valid
    `on_finish` values differs (SSH allows "leave" alone, since runplz never
    owns a user's box). One implementation means the message a user sees has
    the same shape whichever backend they mistyped.
    """
    if cfg.on_finish not in valid_on_finish:
        raise ValueError(
            f"{cls_name}.on_finish must be one of {valid_on_finish}; "
            f"got {cfg.on_finish!r}.{on_finish_note}"
        )
    if cfg.max_runtime_seconds is not None and cfg.max_runtime_seconds <= 0:
        raise ValueError(
            f"{cls_name}.max_runtime_seconds must be a positive int (or None); "
            f"got {cfg.max_runtime_seconds!r}."
        )
    inactivity_seconds = getattr(cfg, "max_inactivity_seconds", None)
    if inactivity_seconds is not None and inactivity_seconds <= 0:
        raise ValueError(
            f"{cls_name}.max_inactivity_seconds must be a positive int (or None); "
            f"got {inactivity_seconds!r}."
        )
    inactivity_action = getattr(cfg, "inactivity_action", "diagnose")
    if inactivity_action not in ("diagnose", "terminate"):
        raise ValueError(
            f"{cls_name}.inactivity_action must be 'diagnose' or 'terminate'; "
            f"got {inactivity_action!r}."
        )
    if not isinstance(cfg.ssh_ready_wait_seconds, int) or cfg.ssh_ready_wait_seconds <= 0:
        raise ValueError(
            f"{cls_name}.ssh_ready_wait_seconds must be a positive int; "
            f"got {cfg.ssh_ready_wait_seconds!r}."
        )
    async_td = getattr(cfg, "async_teardown", False)
    if not isinstance(async_td, bool):
        raise ValueError(f"{cls_name}.async_teardown must be a bool; got {async_td!r}.")


BACKEND_CONFIG_TYPES: dict[str, type[Any]] = {
    "brev": BrevConfig,
    "ssh": SshConfig,
    "modal": ModalConfig,
    "gcp": GcpConfig,
    "aws": AwsConfig,
    "colab": ColabConfig,
    "cloudflare": CloudflareConfig,
    "slurm": SlurmConfig,
}

BACKEND_CONFIG_ATTRS: dict[str, str] = {name: f"{name}_config" for name in BACKEND_CONFIG_TYPES}

_REQUIRED_CONFIG_BACKENDS = frozenset({"gcp", "aws"})


def validate_backend_config_overrides(
    fn_name: str,
    backend_config: Optional[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate and normalize per-function ``backend_config`` overrides (#256).

    Accepts ``{backend_name: {config_field: value, ...}}`` for any backend that
    has a ``*Config`` dataclass. Keys are validated eagerly against the target
    config dataclass's fields so typos fail at decoration time even when running
    on a different backend; field values are validated via ``dataclasses.replace``
    when the backend is bound or dispatched.
    """
    if backend_config is None:
        return {}
    if not isinstance(backend_config, Mapping):
        raise ValueError(
            f"@app.function({fn_name}): backend_config must be a mapping of "
            f"{{backend_name: {{field: value}}}}; got {type(backend_config).__name__}."
        )
    valid_backends = tuple(BACKEND_CONFIG_TYPES)
    normalized: dict[str, dict[str, Any]] = {}
    for raw_backend, raw_overrides in backend_config.items():
        if not isinstance(raw_backend, str) or raw_backend not in BACKEND_CONFIG_TYPES:
            raise ValueError(
                f"@app.function({fn_name}): backend_config key {raw_backend!r} is not a "
                f"configurable backend; expected one of {valid_backends}."
            )
        if not isinstance(raw_overrides, Mapping):
            raise ValueError(
                f"@app.function({fn_name}): backend_config[{raw_backend!r}] must be a "
                f"dict of {BACKEND_CONFIG_TYPES[raw_backend].__name__} field overrides; "
                f"got {type(raw_overrides).__name__}."
            )
        config_cls = BACKEND_CONFIG_TYPES[raw_backend]
        valid_fields = {f.name for f in fields(config_cls)}
        cleaned: dict[str, Any] = {}
        for field_name, val in raw_overrides.items():
            if not isinstance(field_name, str) or field_name not in valid_fields:
                raise ValueError(
                    f"@app.function({fn_name}): unknown {config_cls.__name__} field "
                    f"{field_name!r} in backend_config[{raw_backend!r}]; valid fields: "
                    f"{sorted(valid_fields)}."
                )
            cleaned[field_name] = val
        if cleaned:
            normalized[raw_backend] = cleaned
    return normalized


def apply_backend_config_overrides(base_config: Any, backend: str, function: Any) -> Any:
    """Return ``base_config`` with any per-function ``backend_config[backend]`` applied.

    Returns a fresh frozen dataclass instance via ``dataclasses.replace`` (which
    runs ``__post_init__`` validation) without mutating ``base_config``.
    """
    if (
        base_config is None
        or function is None
        or isinstance(base_config, type)
        or not is_dataclass(base_config)
    ):
        return base_config
    raw_bc = getattr(function, "backend_config", None)
    if not isinstance(raw_bc, Mapping):
        return base_config
    overrides = raw_bc.get(backend)
    if not isinstance(overrides, Mapping) or not overrides:
        return base_config
    return replace(base_config, **dict(overrides))


def resolve_backend_config(app: Any, backend: str, function: Any = None) -> Any:
    """Resolve the effective config dataclass for ``(app, backend, function)``.

    Starts from ``getattr(app, f"{backend}_config")`` (constructing the default
    dataclass when unset for optional-config backends), then overlays any
    per-function overrides from ``function.backend_config[backend]``.
    """
    if backend not in BACKEND_CONFIG_TYPES:
        return None
    attr = BACKEND_CONFIG_ATTRS[backend]
    base_cfg = getattr(app, attr, None)
    if base_cfg is None and backend not in _REQUIRED_CONFIG_BACKENDS:
        base_cfg = BACKEND_CONFIG_TYPES[backend]()
    return apply_backend_config_overrides(base_cfg, backend, function)
