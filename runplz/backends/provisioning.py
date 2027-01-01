"""Pieces shared by the backends that provision a machine.

Brev, GCP and AWS differ in almost everything about *how* you ask for a box,
and almost nothing about *what* runplz needs from one: a name, a shape that
matches the function's resource request, and a way to make it go away again.
This module holds that common middle — naming, GPU-shape lookup, CLI
invocation with useful errors, and dry-run rendering — so each driver is
left with only its own provider's vocabulary.

Both drivers shell out to the vendor CLI rather than a Python SDK. The core
stays dependency-free, and `tests/conftest.py` already guards `gcloud` and
`aws` as billed commands, so a test that forgets to mock cannot quietly
launch a paid instance.
"""

import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
import uuid
from _thread import LockType
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

__all__ = [
    "CloudCliError",
    "ProvisioningError",
    "CapacityExhausted",
    "WorkerBootError",
    # Naming: two halves of one contract, they must agree.
    "INSTANCE_PREFIX",
    "make_instance_name",
    "split_instance_name",
    # Talking to a vendor CLI.
    "run_cli",
    "render_command",
    # Choosing a machine for a function's resource request.
    "MachineOffering",
    "GpuShapes",
    "AWS_CPU_SHAPES",
    "AWS_PINNED_CPU",
    "GCP_CPU_SHAPES",
    "GCP_PINNED_CPU",
    "GCP_GPUS",
    "n1_attachment_counts",
    "AWS_GPUS",
    "gpu_candidates",
    "resolve_gpu_label",
    "resolve_gpu_labels",
    "is_capacity_error",
    "gpu_count",
    "eligible_gpus",
    "gpu_vram_gb",
    "next_gpu_vram_tier",
    "max_host_memory_gb",
    "check_pinned_memory",
    "machine_offering",
    "validate_pinned_machine",
    "resolve_gpu_in_table",
    "select_machine",
    # Giving the machine back.
    "apply_teardown",
    "AWS_RETRY_POLICY",
    "AWS_TEARDOWN_POLICY",
    "GCP_TEARDOWN_POLICY",
    "GCP_RETRY_POLICY",
    "run_with_retries",
    "retry_budget_spent",
    "NO_RETRIES",
    "RetryPolicy",
    # --- retry classification tables -------------------------------------
    "GCP_TRANSIENT",
    "GCP_NON_RETRIABLE",
    "AWS_TRANSIENT",
    "AWS_NON_RETRIABLE",
    # gcp.py reads this to tell a benign "already exists" (a retried create
    # whose first attempt landed) from a real failure.
    "ALREADY_EXISTS",
    # Detached cloud launch state & publication recovery shared by GCP and AWS.
    "validate_detached_durable_outputs",
    "build_publication_guard_shell",
    "launch_state_path",
    "write_launch_record",
    "save_detached_launch",
    "load_detached_launch",
    "recover_detached_publication",
    "detached_publication_status",
]

# Instance names have to be DNS-ish on both clouds: lowercase alphanumerics
# and dashes, starting with a letter.
_NAME_SAFE_RE = re.compile(r"[^a-z0-9-]+")


class CloudCliError(RuntimeError):
    """A vendor CLI call failed. Carries the stderr that explains why."""

    @property
    def kind(self) -> str:
        message = str(self).lower().split("  stderr: ", 1)[-1]
        if any(
            token in message for token in ("quota", "vcpulimitexceeded", "instancelimitexceeded")
        ):
            return "quota"
        if any(
            word in message
            for word in (
                "permission",
                "invalid",
                "billing",
                "unauthorized",
                "forbidden",
                "constraint",
            )
        ):
            return "validation"
        if is_capacity_error(message, "gcp") or is_capacity_error(message, "aws"):
            return "capacity"
        return "unknown"


class ProvisioningError(CloudCliError):
    """A failed allocation or ownership check. Never replay via job retries."""


class CapacityExhausted(ProvisioningError):
    """Every permitted placement explicitly rejected creation for lack of stock."""

    worker_created = False

    def __init__(self, message, *, attempts, waited_seconds):
        super().__init__(message)
        self.attempts = attempts
        self.waited_seconds = waited_seconds


class WorkerBootError(ProvisioningError):
    """A newly created VM failed to boot or accept SSH before any user code ran.

    ``worker_released`` is ``True`` only when cleanup explicitly confirmed the
    unhealthy VM was deleted, so callers and placement pools can safely fail
    over without risking a leaked billing instance or duplicate execution.
    """

    def __init__(
        self,
        message: str,
        *,
        worker_released: bool = False,
        reason: str = "boot_failed",
    ):
        super().__init__(message)
        self.worker_released = bool(worker_released)
        self.reason = str(reason)


INSTANCE_PREFIX = "runplz-"
_SLUG_LIMIT = 18


def make_instance_name(app_name: str, fn_name: str) -> str:
    """Build a unique, DNS-safe instance name tagged as runplz's.

    Shape: ``runplz-<app>-<fn>-<uuid8>``. The prefix and the random suffix
    both matter — the prefix makes a leaked box obvious in a console full of
    unrelated instances, and the suffix means two concurrent runs of the same
    function never collide on a name (which every provider treats as an
    error, not a queue).

    Paired with :func:`split_instance_name`, which every provider's job
    listing uses to read an app/function back out of a name. The two must
    agree, so they live together.
    """

    def slug(value: str, limit: int) -> str:
        out = _NAME_SAFE_RE.sub("-", (value or "").lower()).strip("-")
        return (out[:limit].strip("-")) or "x"

    return (
        f"{INSTANCE_PREFIX}{slug(app_name, _SLUG_LIMIT)}-"
        f"{slug(fn_name, _SLUG_LIMIT)}-{uuid.uuid4().hex[:8]}"
    )


def split_instance_name(name: str) -> tuple:
    """Best-effort reverse of :func:`make_instance_name`.

    App and function names keep their hyphens through slugification, so the
    split can't be unambiguous. Trim the prefix and the trailing uuid, then
    treat the last remaining segment as the function and everything before it
    as the app — the common shape for a provisioned run. Returns empty
    strings when the name isn't one of ours.
    """
    if not name.startswith(INSTANCE_PREFIX):
        return ("", "")
    parts = name[len(INSTANCE_PREFIX) :].split("-")
    if len(parts) < 3:
        return ("", "")
    parts = parts[:-1]  # drop the uuid8 suffix
    if len(parts) < 2:
        return ("", "")
    return ("-".join(parts[:-1]), parts[-1])


def render_command(cmd: list) -> str:
    """Render an argv list as a copy-pasteable shell command."""
    return " ".join(shlex.quote(str(part)) for part in cmd)


# --- retrying a vendor CLI ------------------------------------------------
#
# Every provider's control plane is flaky in its own vocabulary. The attempt
# loop is identical; the *classification* is not — Brev's org/config gaps,
# GCP's ZONE_RESOURCE_POOL_EXHAUSTED and AWS's throttling look nothing like
# each other. So the loop lives here and each backend brings its own tables.


@dataclass(frozen=True)
class RetryPolicy:
    """When to try a vendor CLI again, and when not to bother.

    `waits` is the sleep *before* each attempt, so its length is the attempt
    count and its first entry is normally 0.

    `is_non_retriable` matters as much as `is_transient`: without it a run
    burns the whole budget on guaranteed-fail attempts and delays the real
    error by minutes (issue #62). An unclassified failure is neither — it
    stops immediately, because retrying an error we don't understand is a
    guess made at the user's expense.
    """

    waits: tuple = (0,)
    is_transient: Optional[Callable[[str], bool]] = None
    is_non_retriable: Optional[Callable[[str], bool]] = None
    # Stop starting new attempts once this much wall time has passed. Without
    # it a 3-attempt policy triples the worst case: a hung 900s create becomes
    # 45 minutes, and a hung teardown holds the process long after the job is
    # done.
    deadline_s: Optional[int] = None
    # A timeout carries no output to classify, so it is retried on the
    # assumption that the command is idempotent. Both provisioning creates
    # are: aws sends --client-token, and gcp verifies the owner after
    # a name conflict. Set False for anything that is not.
    retry_timeouts: bool = True
    # Serialize only the CLI subprocess when attempts share mutable state.
    attempt_lock: Optional[LockType] = None
    # Optional liveness probe called (outside attempt_lock) after a transient
    # failure or timeout with (elapsed_s, last_error). Returning a non-empty
    # string aborts retries immediately with a CloudCliError carrying that reason.
    should_abort: Optional[Callable[[float, str], Optional[str]]] = None

    @property
    def attempts(self) -> int:
        return len(self.waits)

    def transient(self, err: str) -> bool:
        return bool(self.is_transient and self.is_transient(err))

    def non_retriable(self, err: str) -> bool:
        return bool(self.is_non_retriable and self.is_non_retriable(err))


NO_RETRIES = RetryPolicy()


def retry_budget_spent(
    policy: RetryPolicy, started_all: float, now: Optional[float] = None
) -> bool:
    """True once the policy's overall wall-clock budget is spent.

    `now` lets a caller supply its own clock, so a loop that measures elapsed
    time with one clock does not compare it against another's.
    """
    if policy.deadline_s is None:
        return False
    if now is None:
        now = time.monotonic()
    if now - started_all < policy.deadline_s:
        return False
    print(f"+ giving up: retry budget of {policy.deadline_s}s is spent", flush=True)
    return True


@contextmanager
def _attempt_window(policy, started_all, timeout, label):
    """Keep queueing and subprocess time inside a serialized command's budget."""
    lock = policy.attempt_lock
    if lock is None:
        yield timeout
        return

    deadline = started_all + policy.deadline_s if policy.deadline_s is not None else None
    wait = max(0.0, deadline - time.monotonic()) if deadline is not None else timeout
    if not lock.acquire(timeout=wait):
        raise CloudCliError(f"`{label}` timed out waiting for another CLI operation")
    try:
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise CloudCliError(f"`{label}` retry deadline reached before launch")
        yield timeout
    finally:
        lock.release()


def run_with_retries(
    cmd: list,
    *,
    label: str,
    timeout: int,
    policy: RetryPolicy = NO_RETRIES,
    sleep=None,
    announce: Optional[str] = None,
):
    """Run a vendor CLI with `policy`, returning the last CompletedProcess.

    Does not raise on a non-zero exit — some callers treat that as data (a
    `brev ls` that lists nothing is not an error). It raises only when every
    attempt timed out, because there is no CompletedProcess to hand back.
    """
    if not policy.waits:
        raise CloudCliError(
            f"`{label}` was given a retry policy with no attempts; "
            f"RetryPolicy.waits must contain at least one entry."
        )
    total = policy.attempts
    if announce:
        print(f"+ {announce}", flush=True)
    last = None
    started_all = time.monotonic()
    # Resolved per call, not bound as a default: a default would capture
    # time.sleep at import and quietly ignore any later patch of it, which
    # is how a mocked test suite ends up really sleeping.
    nap = sleep or time.sleep
    for attempt, wait_s in enumerate(policy.waits, start=1):
        if wait_s:
            if policy.attempt_lock is not None and policy.deadline_s is not None:
                # No time for the next attempt. Preserve the last CLI diagnostic.
                if time.monotonic() + wait_s >= started_all + policy.deadline_s:
                    if last is not None:
                        return last
                    raise CloudCliError(f"`{label}` retry deadline reached before launch")
            nap(wait_s)
        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        started = time.monotonic()
        if total > 1:
            print(f"+ {label} attempt {attempt}/{total} started {started_at}", flush=True)
        try:
            # An SDK retry could hide a lost launch response behind a later
            # stockout, incorrectly authorizing a second paid placement.
            env = None
            if cmd[:3] == ["aws", "ec2", "run-instances"]:
                env = {**os.environ, "AWS_MAX_ATTEMPTS": "1"}
            with _attempt_window(policy, started_all, timeout, label) as attempt_timeout:
                last = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=attempt_timeout, env=env
                )
        except subprocess.TimeoutExpired:
            elapsed_s = time.monotonic() - started
            print(
                f"+ {label} attempt {attempt}/{total} timed out "
                f"after {elapsed_s:.1f}s (timeout={timeout}s)",
                flush=True,
            )
            if (
                attempt < total
                and policy.retry_timeouts
                and not retry_budget_spent(policy, started_all)
            ):
                abort_reason = (
                    policy.should_abort(
                        time.monotonic() - started_all, f"timed out after {timeout}s"
                    )
                    if policy.should_abort is not None
                    else None
                )
                if abort_reason:
                    print(f"+ {label} aborted early: {abort_reason}", flush=True)
                    raise CloudCliError(f"`{label}` aborted: {abort_reason}") from None
                print(f"+ {label} attempt {attempt}/{total} will retry", flush=True)
                continue
            raise CloudCliError(
                f"`{label}` timed out after {timeout}s on all {total} attempts."
            ) from None
        elapsed_s = time.monotonic() - started
        # Coerce in case stdout/stderr are Mocks (test harness) or None.
        stdout = str(last.stdout or "")
        stderr = str(last.stderr or "")
        if total > 1:
            print(
                f"+ {label} attempt {attempt}/{total} finished "
                f"rc={last.returncode} elapsed={elapsed_s:.1f}s",
                flush=True,
            )
        if (last.returncode != 0 or attempt > 1) and stdout.strip():
            print(f"+ {label} attempt {attempt} stdout:\n{stdout.rstrip()}", flush=True)
        if (last.returncode != 0 or attempt > 1) and stderr.strip():
            print(f"+ {label} attempt {attempt} stderr:\n{stderr.rstrip()}", flush=True)
        if last.returncode == 0:
            if attempt > 1:
                print(f"+ {label} succeeded on attempt {attempt}", flush=True)
            return last
        err = stderr + stdout
        if policy.non_retriable(err) or CloudCliError(err).kind == "quota":
            print(
                f"+ {label} attempt {attempt}/{total} hit a non-retriable "
                f"error; bailing out rather than burning the retry budget",
                flush=True,
            )
            return last
        if (
            policy.transient(err)
            and attempt < total
            and not retry_budget_spent(policy, started_all)
        ):
            abort_reason = (
                policy.should_abort(time.monotonic() - started_all, err)
                if policy.should_abort is not None
                else None
            )
            if abort_reason:
                print(f"+ {label} aborted early: {abort_reason}", flush=True)
                raise CloudCliError(f"`{label}` aborted: {abort_reason}") from None
            print(
                f"+ {label} attempt {attempt}/{total} hit transient error; retrying",
                flush=True,
            )
            continue
        return last
    assert last is not None  # for type checkers; the loop returns or raises
    return last


# Cloud control planes fail in ways that clear on their own — a 503 from the
# API, a throttle, a lock on a resource still settling — and in ways that
# never will. Retrying the first costs seconds; retrying the second costs
# minutes of a user's time before showing them the error that mattered.

# Written against the strings the CLIs actually print, not from memory: an
# earlier cut had "internalerror" (no space) and a contiguous "quota
# exceeded", neither of which gcloud ever emits, so the GCP half retried
# nothing. Substrings are kept specific enough not to fire on an instance
# name — a bare "503" matched runplz-app-fn-a503bcd1.

GCP_TRANSIENT = (
    "internal error",  # "Internal error. Please try again or contact Google Support."
    "internal_error",
    "backend error",
    "backenderror",
    "service unavailable",
    "serviceunavailable",
    "http 503",
    "code: 503",
    "try again",  # gcloud's own advice when it means it
    "rate limit",
    "ratelimitexceeded",
    "is not ready",  # "The resource 'projects/...' is not ready"
    "operation is already in progress",
    "connection reset",
    "connection refused",
    "i/o timeout",
    "read timed out",
    "deadline exceeded",
    "unavailable_error",
)
GCP_NON_RETRIABLE = (
    "zone_resource_pool_exhausted",
    "resource_exhausted",
    "permission",
    "billing account",
    "invalid value",
    "invalid_argument",
    "was not found",
    "required 'compute",
    "constraint",
)

AWS_TRANSIENT = (
    "throttl",  # Throttling, ThrottlingException, RequestThrottled
    "rate exceeded",
    "requestlimitexceeded",
    "serviceunavailable",
    "service unavailable",
    "internal error",
    "internalerror",
    "http 503",
    "please try again",
    "connection reset",
    "could not connect to the endpoint",
    "timed out",
    # Eventual consistency right after run-instances — the single most
    # likely describe-instances failure, and the reason it is retried.
    "invalidinstanceid.notfound",
)
AWS_NON_RETRIABLE = (
    "insufficientinstancecapacity",
    "unauthorizedoperation",
    "authfailure",
    "invalidkeypair.notfound",
    "invalidami",
    "invalidsubnetid",
    "invalidgroup.notfound",
    "invalidparametervalue",
    "vcpulimitexceeded",
    "instancelimitexceeded",
    "optinrequired",
)

# gcloud reports a create that already landed this way. It means the box
# exists and must be torn down, so it is neither transient nor a plain
# failure — see gcp.provision.
ALREADY_EXISTS = "already exists"


def _matcher(patterns: tuple):
    def matches(err: str) -> bool:
        low = (err or "").lower()
        return any(pat in low for pat in patterns)

    return matches


def _gcp_non_retriable(err: str) -> bool:
    low = (err or "").lower()
    if _matcher(GCP_NON_RETRIABLE)(low):
        return True
    # "Quota 'NVIDIA_T4_GPUS' exceeded. Limit: 1.0" — the two words are never
    # adjacent, so a substring match misses the most common final error.
    return "quota" in low and "exceeded" in low


GCP_RETRY_POLICY = RetryPolicy(
    waits=(0, 3, 8),
    is_transient=_matcher(GCP_TRANSIENT),
    is_non_retriable=_gcp_non_retriable,
    deadline_s=1800,
)
AWS_RETRY_POLICY = RetryPolicy(
    waits=(0, 3, 8),
    is_transient=_matcher(AWS_TRANSIENT),
    is_non_retriable=_matcher(AWS_NON_RETRIABLE),
    deadline_s=1800,
)
# Teardown runs in a finally, and every second of backoff is a second in
# which a Ctrl-C abandons the delete and leaves the box billing. One quick
# retry for a blip, then give up and shout.
GCP_TEARDOWN_POLICY = dataclasses.replace(GCP_RETRY_POLICY, waits=(0, 2), deadline_s=90)
AWS_TEARDOWN_POLICY = dataclasses.replace(AWS_RETRY_POLICY, waits=(0, 2), deadline_s=90)


def run_cli(
    cmd: list,
    *,
    label: str,
    timeout: int = 300,
    dry_run: bool = False,
    parse_json: bool = False,
    check: bool = True,
    policy: RetryPolicy = NO_RETRIES,
):
    """Invoke a vendor CLI, printing the command so runs are auditable.

    A multi-attempt `policy` retries transient control-plane failures and
    gives up immediately on the ones that will never clear — see
    :class:`RetryPolicy`.

    On `dry_run` the command is printed and *not* executed, and the call
    returns None — the driver keeps walking its own logic so you can see the
    whole sequence a config would produce without creating anything.

    Failures raise `CloudCliError` carrying stderr. The vendor CLIs put the
    actionable part (quota exceeded, no capacity in this zone, missing
    permission) on stderr and nothing useful in the exit code, so swallowing
    it would turn a fixable problem into a mystery.
    """
    printable = render_command(cmd)
    if dry_run:
        print(f"+ [dry-run] {printable}", flush=True)
        return None

    try:
        # Always through the one loop, and always announcing the full argv:
        # the machine type, accelerator, disk size and network that were
        # actually requested belong in the log of a *successful* run, not
        # only in the error message of a failed one.
        r = run_with_retries(
            cmd,
            label=label,
            timeout=timeout,
            policy=policy,
            announce=printable,
        )
    except FileNotFoundError as exc:
        raise CloudCliError(
            f"`{cmd[0]}` not found on PATH. Install the {cmd[0]} CLI and "
            f"authenticate it before using this backend."
        ) from exc

    if check and r.returncode != 0:
        raise CloudCliError(
            f"`{label}` exited {r.returncode}.\n"
            f"  command: {printable}\n"
            f"  stderr: {(r.stderr or '').strip()[:2000]}"
        )
    if parse_json:
        text = (r.stdout or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise CloudCliError(
                f"`{label}` returned output that is not JSON: {text[:500]}"
            ) from exc
    return r


# --- GPU shape lookup ----------------------------------------------------
#
# Deliberately a static table rather than a live pricing/availability query.
# A lookup would be one more failure mode on the critical path, and #25
# explicitly defers the cost-minimising selector. Users who want an exact
# shape pass machine_type / instance_type and skip all of this.


@dataclass(frozen=True)
class MachineOffering:
    """One provider machine type and the resources it actually supplies.

    Selection and validation consume the same records. That prevents the old
    split-brain design where production built a plausible name arithmetically
    while tests separately asserted a hand-written list of names.
    """

    name: str
    vcpus: int
    memory_gb: float
    gpus: int = 0
    bundled_nvme_gb: int = 0

    def satisfies(self, *, min_cpu: float, min_memory: float, gpus: int) -> bool:
        return self.gpus == gpus and self.vcpus >= min_cpu and self.memory_gb >= min_memory


@dataclass(frozen=True)
class GpuShapes:
    """All machine offerings for one GPU model on one provider."""

    # GCP needs an accelerator name for shapes with separately attached GPUs.
    # AWS and GCP's accelerator-optimized machine families bundle the GPU.
    accelerator: Optional[str]
    family: str
    vram_gb: int
    offerings: tuple[MachineOffering, ...]
    attached: bool = False

    @property
    def gpu_counts(self) -> tuple[int, ...]:
        return tuple(sorted({offering.gpus for offering in self.offerings}))


def _offering(name: str, vcpus: int, memory_gb: float, gpus: int = 0) -> MachineOffering:
    return MachineOffering(name, vcpus, memory_gb, gpus)


# Exact capabilities from the provider machine-type specifications. Ordering is
# deliberately smallest-first: select_machine returns the first offering that
# satisfies every declared minimum. A request beyond the last entry raises; it
# never clamps to an undersized but syntactically valid machine.
AWS_CPU_SHAPES = tuple(
    _offering(name, vcpus, vcpus * 4)
    for name, vcpus in (
        ("m6i.large", 2),
        ("m6i.xlarge", 4),
        ("m6i.2xlarge", 8),
        ("m6i.4xlarge", 16),
        ("m6i.8xlarge", 32),
        ("m6i.12xlarge", 48),
        ("m6i.16xlarge", 64),
        ("m6i.24xlarge", 96),
        ("m6i.32xlarge", 128),
    )
)

# https://aws.amazon.com/ec2/instance-types/c7i/ (explicit VM pins only)
AWS_PINNED_CPU = {
    f"c7i.{size}": _offering(f"c7i.{size}", cores, 2 * cores)
    for size, cores in (
        ("large", 2),
        ("xlarge", 4),
        *((f"{n}xlarge", 4 * n) for n in (2, 4, 8, 12, 16, 24, 48)),
    )
}


GCP_CPU_SHAPES = (
    *(
        _offering(f"n2-standard-{vcpus}", vcpus, vcpus * 4)
        for vcpus in (2, 4, 8, 16, 32, 48, 64, 80, 96)
    ),
    _offering("c2d-standard-112", 112, 448),
    _offering("n2-standard-128", 128, 512),
    _offering("n2d-standard-128", 128, 512),
    _offering("n2d-standard-224", 224, 896),
)


# Explicit GCE VM pins only. Keep automatic selection on GCP_CPU_SHAPES.
# https://docs.cloud.google.com/compute/docs/general-purpose-machines
def _gce_cpu_vms():
    for family, disks, ratios in (
        ("c3", {4: 1, 8: 2, 22: 4, 44: 8, 88: 16, 176: 32}, (4, 2, 8)),
        (
            "c4",
            {2: 0, 4: 1, 8: 1, 16: 2, 24: 4, 32: 5, 48: 8, 96: 16, 144: 24, 192: 32, 288: 48},
            (3.75, 2, 7.75),
        ),
    ):
        for kind, ratio in zip(("standard", "highcpu", "highmem"), ratios):
            for cores, count in disks.items():
                name = f"{family}-{kind}-{cores}"
                memory = int(cores * ratio)
                yield MachineOffering(name, cores, memory)
                if count and (kind == "standard" or (family, kind) == ("c4", "highmem")):
                    yield MachineOffering(
                        name + "-lssd", cores, memory, bundled_nvme_gb=count * 375
                    )


GCP_PINNED_CPU = {shape.name: shape for shape in _gce_cpu_vms()}


# Attachment limits are independent of the default dispatch preferences.
# https://docs.cloud.google.com/compute/docs/gpus#n1-gpus
_N1_LIMITS = {"T4": {1: 48, 2: 48, 4: 96}, "V100": {1: 12, 2: 24, 4: 48, 8: 96}}


def n1_attachment_counts(machine, label):
    """Known device counts for a predefined GCE host, independent of auto selection."""
    if machine.startswith("n1-standard-") and label in _N1_LIMITS:
        return [s.gpus for s in GCP_GPUS[label].offerings if s.name == machine]
    host = re.fullmatch(r"n1-(highmem|highcpu)-(2|4|8|16|32|64|96)", machine)
    return [
        n for n, maximum in _N1_LIMITS.get(label, {}).items() if host and int(host[2]) <= maximum
    ]


def _n1_offerings(gpu_counts_and_sizes: dict) -> tuple[MachineOffering, ...]:
    """Build the finite standard N1 shapes allowed for attached GPUs.

    GCE publishes different maximum vCPU ranges for each GPU/count pair.
    N1 standard shapes carry 3.75 GB per vCPU (not 4 GB); keeping that fact
    here prevents memory minima from silently receiving a smaller machine.
    """
    return tuple(
        _offering(f"n1-standard-{vcpus}", vcpus, vcpus * 3.75, gpus)
        for gpus, sizes in gpu_counts_and_sizes.items()
        for vcpus in sizes
    )


GCP_GPUS = {
    "T4": GpuShapes(
        "nvidia-tesla-t4",
        "n1-standard",
        16,
        _n1_offerings({1: (1, 2, 4, 8, 16, 32), 2: (8, 16, 32), 4: (16, 32, 64, 96)}),
        attached=True,
    ),
    "V100": GpuShapes(
        "nvidia-tesla-v100",
        "n1-standard",
        16,
        _n1_offerings({1: (8,), 2: (8, 16), 4: (16, 32), 8: (32, 64, 96)}),
        attached=True,
    ),
    "L4": GpuShapes(
        "nvidia-l4",
        "g2-standard",
        24,
        (
            _offering("g2-standard-4", 4, 16, 1),
            _offering("g2-standard-8", 8, 32, 1),
            _offering("g2-standard-12", 12, 48, 1),
            _offering("g2-standard-16", 16, 64, 1),
            _offering("g2-standard-32", 32, 128, 1),
            _offering("g2-standard-24", 24, 96, 2),
            _offering("g2-standard-48", 48, 192, 4),
            _offering("g2-standard-96", 96, 384, 8),
        ),
    ),
    "A100-40GB": GpuShapes(
        "nvidia-tesla-a100",
        "a2-highgpu",
        40,
        tuple(
            _offering(f"a2-highgpu-{gpus}g", vcpus, memory, gpus)
            for gpus, vcpus, memory in (
                (1, 12, 85),
                (2, 24, 170),
                (4, 48, 340),
                (8, 96, 680),
            )
        ),
    ),
    "A100-80GB": GpuShapes(
        "nvidia-a100-80gb",
        "a2-ultragpu",
        80,
        tuple(
            _offering(f"a2-ultragpu-{gpus}g", vcpus, memory, gpus)
            for gpus, vcpus, memory in (
                (1, 12, 170),
                (2, 24, 340),
                (4, 48, 680),
                (8, 96, 1360),
            )
        ),
    ),
    "H100": GpuShapes(
        "nvidia-h100-80gb",
        "a3-highgpu",
        80,
        tuple(_offering(f"a3-highgpu-{n}g", 26 * n, 234 * n, n) for n in (1, 2, 4, 8)),
    ),
    "G4": GpuShapes(
        "nvidia-rtx-pro-6000",
        "g4-standard",
        96,
        tuple(_offering(f"g4-standard-{48 * n}", 48 * n, 180 * n, n) for n in (1, 2, 4, 8)),
    ),
}


def _aws_scale(family: str, one_gpu_memory: int) -> tuple[MachineOffering, ...]:
    """Common G4dn/G5/G6/G6e layout for 1, 4 and 8 GPU offerings."""
    one_gpu = tuple(
        _offering(f"{family}.{size}", vcpus, memory, 1)
        for size, vcpus, memory in (
            ("xlarge", 4, one_gpu_memory),
            ("2xlarge", 8, one_gpu_memory * 2),
            ("4xlarge", 16, one_gpu_memory * 4),
            ("8xlarge", 32, one_gpu_memory * 8),
            ("16xlarge", 64, one_gpu_memory * 16),
        )
    )
    four_gpu = (
        _offering(f"{family}.12xlarge", 48, one_gpu_memory * 12, 4),
        _offering(f"{family}.24xlarge", 96, one_gpu_memory * 24, 4),
    )
    eight_gpu = (_offering(f"{family}.48xlarge", 192, one_gpu_memory * 48, 8),)
    if family == "g4dn":
        four_gpu = (_offering("g4dn.12xlarge", 48, 192, 4),)
        eight_gpu = (_offering("g4dn.metal", 96, 384, 8),)
    return one_gpu + four_gpu + eight_gpu


AWS_GPUS = {
    "T4": GpuShapes(None, "g4dn", 16, _aws_scale("g4dn", 16)),
    "V100": GpuShapes(
        None,
        "p3",
        16,
        (
            _offering("p3.2xlarge", 8, 61, 1),
            _offering("p3.8xlarge", 32, 244, 4),
            _offering("p3.16xlarge", 64, 488, 8),
        ),
    ),
    "A10G": GpuShapes(None, "g5", 24, _aws_scale("g5", 16)),
    "L4": GpuShapes(None, "g6", 24, _aws_scale("g6", 16)),
    "L40S": GpuShapes(None, "g6e", 48, _aws_scale("g6e", 32)),
    "A100-40GB": GpuShapes(None, "p4d", 40, (_offering("p4d.24xlarge", 96, 1152, 8),)),
    "A100-80GB": GpuShapes(None, "p4de", 80, (_offering("p4de.24xlarge", 96, 1152, 8),)),
    "H100": GpuShapes(
        None,
        "p5",
        80,
        (
            _offering("p5.4xlarge", 16, 256, 1),
            _offering("p5.48xlarge", 192, 2048, 8),
        ),
    ),
}


def _resource_minimums(function) -> tuple[float, float]:
    min_cpu = float(getattr(function, "min_cpu", None) or 0) or 2
    min_memory = float(getattr(function, "min_memory", None) or 0)
    return min_cpu, min_memory


def select_machine(
    function,
    offerings: tuple[MachineOffering, ...],
    *,
    cloud: str,
    gpus: int = 0,
    gpu_label: Optional[str] = None,
) -> MachineOffering:
    """Choose the smallest known offering satisfying every resource minimum.

    The function is intentionally provider-neutral. Provider drivers supply
    only their ordered catalogue and vocabulary; count validation, CPU/RAM
    validation and the fail-instead-of-clamp contract live here once.
    """
    min_cpu, min_memory = _resource_minimums(function)
    matching_count = tuple(offering for offering in offerings if offering.gpus == gpus)
    if not matching_count:
        counts = sorted({offering.gpus for offering in offerings})
        resource = gpu_label or "GPU"
        raise CloudCliError(
            f"{cloud} sells {resource} in {counts} GPU counts, not {gpus}. "
            f"Pass an explicit machine type to use a shape runplz doesn't know."
        )
    for offering in matching_count:
        if offering.satisfies(min_cpu=min_cpu, min_memory=min_memory, gpus=gpus):
            return offering
    largest = max(matching_count, key=lambda item: (item.vcpus, item.memory_gb))
    resource = f"{gpu_label} with {gpus} GPU(s)" if gpu_label else "CPU-only"
    raise CloudCliError(
        f"{cloud} has no known {resource} machine satisfying "
        f"min_cpu={min_cpu:g}, min_memory={min_memory:g} GB. "
        f"Largest known is {largest.name} ({largest.vcpus} vCPU, "
        f"{largest.memory_gb:g} GB). Pass an explicit machine type to use "
        f"a shape runplz doesn't know."
    )


def gpu_candidates(gpu) -> list[str]:
    """Normalize a single GPU string or ordered fallback sequence into a list of SKU strings."""
    if gpu is None:
        return []
    if isinstance(gpu, str):
        cleaned = gpu.strip()
        return [cleaned] if cleaned else []
    if isinstance(gpu, (list, tuple)):
        out: list[str] = []
        for item in gpu:
            cleaned = str(item).strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
        return out
    cleaned = str(gpu).strip()
    return [cleaned] if cleaned else []


def machine_offering(backend: str, machine: str) -> tuple[MachineOffering | None, str | None]:
    """Look up a VM and its bundled GPU label for selection and estimation."""
    if backend == "gcp":
        cpu, pinned, gpu = GCP_CPU_SHAPES, GCP_PINNED_CPU, GCP_GPUS
        if re.fullmatch("n1-highmem-(2|4|8|16|32|64|96)", machine):
            cores = int(machine.rsplit("-", 1)[1])
            return _offering(machine, cores, 6.5 * cores), None
    elif backend == "aws":
        cpu, pinned, gpu = AWS_CPU_SHAPES, AWS_PINNED_CPU, AWS_GPUS
    else:
        raise ValueError(f"No VM catalog for {backend!r}")
    for label, entry in gpu.items():
        for shape in entry.offerings:
            if shape.name == machine:
                if entry.attached:
                    # Device count on these machines comes from the separate request.
                    return _offering(machine, shape.vcpus, shape.memory_gb), None
                return shape, label
    return pinned.get(machine) or next((s for s in cpu if s.name == machine), None), None


def validate_pinned_machine(backend, machine, function, accelerator=None):
    """Check declared minima on known pins, leaving custom shapes to the provider."""
    table = GCP_GPUS if backend == "gcp" else AWS_GPUS
    check_pinned_memory(machine, function, table, accelerator)
    shape, _ = machine_offering(backend, machine)
    if shape is None:
        return
    for key, capacity in (("min_cpu", shape.vcpus), ("min_memory", shape.memory_gb)):
        minimum = getattr(function, key, None)
        if minimum and capacity < minimum:
            raise CloudCliError(f"Pinned {machine} cannot meet {key}={minimum} (has {capacity})")
    count = gpu_count(function)
    if accelerator and machine.startswith("n1-"):
        for label, entry in table.items():
            if entry.accelerator == accelerator and (
                not entry.attached or count not in n1_attachment_counts(machine, label)
            ):
                raise CloudCliError(f"Pinned {machine} cannot attach {count} {label} GPU(s)")
        return
    requested = (
        accelerator or getattr(function, "gpu", None) or getattr(function, "min_gpu_memory", None)
    )
    if (requested or count > 1) and shape.gpus < count:
        raise CloudCliError(f"Pinned {machine} cannot meet min_gpus={count} (has {shape.gpus})")


def check_pinned_memory(machine, function, table, accelerator=None):
    minimum = getattr(function, "min_gpu_memory", None)
    if not minimum:
        return
    for name, entry in table.items():
        matches = (
            entry.accelerator == accelerator
            if entry.attached
            else any(o.name == machine for o in entry.offerings)
        )
        if matches and entry.vram_gb < minimum:
            raise CloudCliError(
                f"Pinned {machine} ({name}) cannot meet min_gpu_memory={minimum} GB per device"
            )


def gpu_vram_gb(label: str) -> Optional[int]:
    """Nominal per-card GB, including portable names, size and count suffixes."""
    base = label.split(":", 1)[0].upper().rstrip("!").replace(" ", "-")
    explicit = re.fullmatch(r"(.+)-(\d+)GB", base)
    if explicit:
        base = explicit[1]
    if base == "A100":
        return int(explicit[2]) if explicit else 80
    shape = GCP_GPUS.get(base) or AWS_GPUS.get(base)
    if shape is not None:
        return shape.vram_gb
    return {"A10": 24, "H200": 141, "B200": 192, "RTX-PRO-6000": 96, "NVIDIA-RTX-PRO-6000": 96}.get(
        base, int(explicit[2]) if explicit else None
    )


_STANDARD_GPU_VRAM_TIERS: tuple[int, ...] = (16, 24, 40, 48, 80, 96, 141, 192)
# PyTorch reports usable GiB (~7-10% below nominal decimal GB due to GiB->GB
# conversion plus ECC/driver overhead). Scaling by 1.12 cleanly separates every
# NVIDIA GPU tier (T4 14.56 GiB -> 16.3, L4 22.3 GiB -> 25.0, A100-40 39.4 -> 44.1).
_OBSERVED_GIB_TO_NOMINAL_GB_FACTOR = 1.12


def _expand_provider_gpu_labels(
    function,
    table: dict[str, GpuShapes],
    *,
    exclude_gpus: tuple[str, ...] = (),
) -> list[str]:
    excluded: set[str] = set()
    for raw in exclude_gpus:
        if raw.upper() == "A100":
            excluded.update(k for k in table if k.startswith("A100-"))
            continue
        mapped = resolve_gpu_in_table(raw, table, None)
        if mapped:
            excluded.add(mapped)

    raw_gpu = getattr(function, "gpu", None)
    candidates = gpu_candidates(raw_gpu)
    if not candidates:
        return [
            name
            for _, name in sorted(
                (entry.vram_gb, label) for label, entry in table.items() if label not in excluded
            )
        ]

    expanded: list[str] = []
    for cand in candidates:
        base = cand.split(":", 1)[0].rstrip("!").strip()
        if base.upper() == "A100":
            for variant in ("A100-40GB", "A100-80GB"):
                if variant in table and variant not in excluded and variant not in expanded:
                    expanded.append(variant)
            continue
        mapped = resolve_gpu_in_table(cand, table, None)
        if mapped is not None and mapped not in excluded and mapped not in expanded:
            expanded.append(mapped)
    return expanded


def max_host_memory_gb(
    function,
    *,
    backend: Optional[str] = None,
    exclude_gpus: tuple[str, ...] = (),
) -> Optional[float]:
    """Return the maximum host RAM (GB) across eligible GPU shapes on ``backend``.

    Uses the exact same ``resolve_gpu_labels`` resolution as the GCE and EC2
    drivers so host-RAM OOM retries cap to a shape that ``select_machine`` can
    actually provision. Returns ``None`` for CPU-only functions or backends
    without a VM catalog.
    """
    if backend not in ("gcp", "aws"):
        return None
    if not (getattr(function, "gpu", None) or getattr(function, "min_gpu_memory", None)):
        return None
    table = GCP_GPUS if backend == "gcp" else AWS_GPUS
    try:
        labels = resolve_gpu_labels(function, table)
    except CloudCliError:
        return None
    excluded: set[str] = set()
    for raw in exclude_gpus:
        if raw.upper() == "A100":
            excluded.update(k for k in table if k.startswith("A100-"))
            continue
        mapped = resolve_gpu_in_table(raw, table, None)
        if mapped:
            excluded.add(mapped)
    min_cpu, _ = _resource_minimums(function)
    gpus = gpu_count(function)
    best: Optional[float] = None
    for label in labels:
        if label in excluded:
            continue
        entry = table[label]
        for offering in entry.offerings:
            if offering.gpus == gpus and offering.vcpus >= min_cpu:
                if best is None or offering.memory_gb > best:
                    best = offering.memory_gb
    return best


def next_gpu_vram_tier(
    function,
    *,
    backend: Optional[str] = None,
    observed_capacity_gb: Optional[float] = None,
    multiplier: float = 1.5,
    max_gpu_memory: Optional[float] = None,
    exclude_gpus: tuple[str, ...] = (),
) -> Optional[int]:
    """Return the next higher per-GPU VRAM floor (GB) after a GPU OOM.

    Keeps the user's GPU preference list and host CPU/RAM constraints valid on
    catalog-backed providers (``gcp`` / ``aws``) so retries step cleanly from
    e.g. T4 (16 GB) -> L4 (24 GB) -> A100-40GB (40 GB) -> A100-80GB (80 GB)
    without inflating host RAM or selecting an impossible VM shape.
    """
    if multiplier <= 1.0:
        return None
    declared_vram = float(getattr(function, "min_gpu_memory", None) or 0)
    raw_gpu = getattr(function, "gpu", None)
    candidates = gpu_candidates(raw_gpu)

    valid_tiers: list[int] = []
    primary_vram: float = 0.0
    if backend in ("gcp", "aws"):
        table = GCP_GPUS if backend == "gcp" else AWS_GPUS
        labels = _expand_provider_gpu_labels(function, table, exclude_gpus=exclude_gpus)
        min_cpu, min_memory = _resource_minimums(function)
        gpus = gpu_count(function)
        feasible: list[tuple[int, str]] = []
        for label in labels:
            entry = table[label]
            if any(
                o.satisfies(min_cpu=min_cpu, min_memory=min_memory, gpus=gpus)
                for o in entry.offerings
            ):
                feasible.append((entry.vram_gb, label))
        for vram, _ in feasible:
            if vram >= declared_vram:
                primary_vram = float(vram)
                break
        valid_tiers = sorted({vram for vram, _ in feasible})
    elif candidates:
        tiers: list[int] = []
        for cand in candidates:
            base = cand.split(":", 1)[0].rstrip("!").strip()
            if base.upper() == "A100":
                tiers.extend((40, 80))
                continue
            size = gpu_vram_gb(cand)
            if size is not None:
                tiers.append(size)
        for vram in tiers:
            if vram >= declared_vram:
                primary_vram = float(vram)
                break
        valid_tiers = sorted(set(tiers))
    else:
        primary_vram = declared_vram
        valid_tiers = list(_STANDARD_GPU_VRAM_TIERS)

    observed_floor = (
        float(observed_capacity_gb) * _OBSERVED_GIB_TO_NOMINAL_GB_FACTOR
        if observed_capacity_gb is not None and observed_capacity_gb > 0
        else 0.0
    )
    failed_floor = max(declared_vram, primary_vram, observed_floor)
    higher = [
        tier
        for tier in valid_tiers
        if tier > failed_floor and (max_gpu_memory is None or tier <= float(max_gpu_memory))
    ]
    if not higher:
        return None
    base_nominal = max(
        declared_vram,
        primary_vram,
        float(observed_capacity_gb) if observed_capacity_gb and observed_capacity_gb > 0 else 0.0,
    )
    target = base_nominal * float(multiplier) if base_nominal > 0 else 0.0
    for tier in higher:
        if tier >= target:
            return tier
    return higher[-1]


def eligible_gpus(gpu, minimum) -> list[str]:
    """Keep preference order. Unknown models require worker verification."""
    names = gpu_candidates(gpu)
    if not minimum:
        return names
    eligible = [n for n in names if (size := gpu_vram_gb(n)) is None or size >= minimum]
    if names and not eligible:
        raise ValueError(f"No GPU in {names} satisfies min_gpu_memory={minimum} GB per device")
    return eligible


def is_capacity_error(err: str, cloud: str) -> bool:
    """True when a cloud CLI failure indicates deterministic GPU/capacity exhaustion (#272)."""
    low = (err or "").lower()
    if cloud == "gcp":
        if any(
            word in low
            for word in (
                "quota",
                "permission",
                "billing",
                "invalid",
                "forbidden",
                "unauthorized",
                "timed out",
            )
        ):
            return False
        return bool(
            re.search(r"\bzone_resource_pool_exhausted(?:_with_details)?\b", low)
            or re.match(r"^stockout(?:$|:)", low.strip())
            or "does not have enough resources available to fulfill the request" in low
        )
    if cloud == "aws":
        return bool(
            re.fullmatch(
                r"(?:an error occurred \(insufficientinstancecapacity\)"
                r" when calling the runinstances operation: [^\n]*"
                r"|insufficientinstancecapacity(?: for [\w.-]+)?)",
                low.strip(),
            )
        )
    return False


def resolve_gpu_in_table(raw_label: str, table: dict, need_vram) -> Optional[str]:
    label = raw_label.split(":", 1)[0].rstrip("!").strip()
    if "G4" in table and label.upper().replace(" ", "-") in ("RTX-PRO-6000", "NVIDIA-RTX-PRO-6000"):
        return "G4"
    if label in table:
        return label
    sized = re.fullmatch(r"(.+)-(\d+)GB", label.upper())
    if sized and sized[1] in table and table[sized[1]].vram_gb == int(sized[2]):
        return sized[1]
    # Portable aliases like bare "A100" -> "A100-40GB" / "A100-80GB".
    if label.upper() == "A100":
        prefer = "A100-80GB" if (need_vram is not None and float(need_vram) > 40) else "A100-40GB"
        if prefer in table:
            return prefer
    for key in table:
        if key.lower() == label.lower():
            return key
    return None


def resolve_gpu_labels(function, table: dict) -> list[str]:
    """Return ordered provider GPU labels matching ``function.gpu`` or ``min_gpu_memory`` (#272).

    For a single explicit string, raises ``CloudCliError`` if it has no mapping.
    For an ordered fallback list, preserves priority order and skips models not
    offered by this cloud as long as at least one candidate maps cleanly.
    """
    raw_gpu = getattr(function, "gpu", None)
    need_vram = getattr(function, "min_gpu_memory", None)
    candidates = gpu_candidates(raw_gpu)
    if candidates:
        resolved: list[str] = []
        for cand in candidates:
            mapped = resolve_gpu_in_table(cand, table, need_vram)
            if mapped is not None and need_vram and table[mapped].vram_gb < need_vram:
                continue
            if mapped is not None and mapped not in resolved:
                resolved.append(mapped)
        if not resolved:
            raise CloudCliError(
                f"gpu={raw_gpu!r} has no mapping for this cloud. "
                f"Requested min_gpu_memory={need_vram} GB per device. "
                f"Known: {', '.join(sorted(table))}. "
                f"Pass an explicit machine type to use a shape runplz "
                f"doesn't know about."
            )
        return resolved
    if not need_vram:
        return []
    fitting = sorted(
        (entry.vram_gb, name) for name, entry in table.items() if entry.vram_gb >= need_vram
    )
    if not fitting:
        raise CloudCliError(
            f"min_gpu_memory={need_vram} GB exceeds every GPU runplz knows "
            f"for this cloud (largest: {max(e.vram_gb for e in table.values())} GB)."
        )
    return [fitting[0][1]]


def resolve_gpu_label(function, table: dict) -> Optional[str]:
    """Pick the primary GPU label to provision for, honouring min_gpu_memory.

    Explicit names must fit per-device memory. Otherwise select the smallest
    GPU in the table that fits, so `min_gpu_memory=40` doesn't silently
    land on a T4 that cannot hold the model.
    """
    labels = resolve_gpu_labels(function, table)
    return labels[0] if labels else None


def gpu_count(function) -> int:
    return max(1, int(getattr(function, "min_gpus", None) or 1))


def apply_teardown(
    *,
    on_finish: str,
    target: str,
    run_action,
    check_hint: str,
    where: str = "",
) -> None:
    """Run a provisioning backend's teardown under one safety contract.

    Every provider spells the action differently (`brev delete`, `gcloud
    compute instances delete`, `aws ec2 terminate-instances`), but the rules
    around it are identical and are what actually protect the user's bill:

    - ``on_finish="leave"`` announces and does nothing.
    - Teardown never raises. It runs inside a ``finally``, so raising here
      would mask whatever really went wrong with the run.
    - But it never fails *quietly* either. A teardown that silently didn't
      happen is a box that bills until someone notices, so a failure prints
      loudly and tells the user exactly how to check.

    ``run_action`` receives the on_finish value and does the provider-specific
    work; raising from it is how it reports failure.
    """
    from runplz import monitor

    if on_finish == "leave":
        monitor.event(teardown="retained")
        print(f"+ on_finish=leave: {target} left running{where}", flush=True)
        return
    try:
        run_action(on_finish)
    except Exception as exc:  # noqa: BLE001 - teardown must never propagate
        monitor.event(teardown="failed")
        print(
            f"+ warning: on_finish={on_finish} failed for {target}: "
            f"{type(exc).__name__}: {exc}\n"
            f"  It may still exist and still be billing. Check: {check_hint}",
            flush=True,
        )


_PUBLICATION_CHECK_SCRIPT = """
import json, sys
path, run, names = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    receipt = json.load(f)
required = sorted(json.loads(names))
published = []
for d in receipt["destinations"]:
    if d["required"] is True:
        if d["status"] != "published" or not d.get("manifest_uri"):
            sys.exit(1)
        published.append(d["name"])
sys.exit(0 if required and sorted(published) == required
    and receipt["schema_version"] == 2 and receipt["delivery_ok"] is True
    and receipt["run_id"] == run and receipt["attempt_id"] == "detached" else 1)
"""


def validate_detached_durable_outputs(cfg, function, *, backend_label: str) -> bool:
    """Require a retained remote output destination before scheduling detached deletion."""
    from runplz.storage.runtime import function_outputs

    durable = any(
        d.target.scheme not in ("file", "local") and d.retention == "retain" and d.required
        for d in function_outputs(function)
    )
    if not durable and cfg.on_finish == "delete" and not cfg.discard_outputs:
        raise ValueError(
            f"Detached {backend_label} deletion needs a required, retained remote outputs= "
            "destination. Set discard_outputs=True for a disposable job or "
            "use on_finish='leave' for SSH collection."
        )
    return durable


def build_publication_guard_shell(required_outputs: tuple[str, ...]) -> str:
    """Return a shell guard that aborts VM self-deletion if publication is unconfirmed."""
    from runplz.storage.publication import PUBLICATION_RECEIPT_RELPATH

    return rf"""
  local receipt="$RUNPLZ_WORKER_OUT/{PUBLICATION_RECEIPT_RELPATH}"
  local -a reader=(python3 -IS)
  if [[ -f "$receipt" && ! -r "$receipt" ]]; then
    reader=(sudo -n /usr/bin/python3 -IS)
  fi
  if ! "${{reader[@]}}" -c {shlex.quote(_PUBLICATION_CHECK_SCRIPT)} \
    "$receipt" "$RUNPLZ_RUN_ID" {shlex.quote(json.dumps(required_outputs))}; then
    runplz_event publication_unconfirmed || true
    echo "runplz: publication unconfirmed. Use runplz collect --vm-local." >&2
    return 0
  fi"""


def launch_state_path(backend: str, outputs_dir: Path) -> Path:
    """Return the local XDG state record path for a detached cloud VM launch."""
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    digest = hashlib.sha256(os.fsencode(outputs_dir.resolve())).hexdigest()
    return root / "runplz" / backend / f"{digest}.json"


def write_launch_record(path: Path, data: dict) -> None:
    """Atomically write a 0600 JSON record inside a 0700 parent directory."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, indent=2).encode())
    os.replace(f.name, path)


def save_detached_launch(
    backend: str, meta_key: str, out: Path, manifest: dict, opts, outputs
) -> None:
    """Persist launcher-owned connection/identity authority outside ``out``."""
    from runplz.backends.ssh_common import REMOTE_META_DIRNAME

    path = launch_state_path(backend, out)
    if path.resolve().is_relative_to(out.resolve()):
        raise ValueError(f"{backend.upper()} launch state must be outside the outputs directory")
    state = {
        key: manifest[key] for key in ("run_id", "target", meta_key, "detached", "remote_paths")
    }
    state["identity_file"] = str(opts.identity_file) if opts and opts.identity_file else None
    state["outputs"] = [dest.to_dict() for dest in outputs]
    write_launch_record(path, state)
    write_launch_record(out / REMOTE_META_DIRNAME / "run.json", manifest)


def load_detached_launch(backend: str, meta_key: str, outputs_dir: Path) -> dict:
    """Load and cross-check local launcher state against ``outputs_dir/.runplz/run.json``."""
    from runplz import receipts
    from runplz.backends.ssh_common import REMOTE_META_DIRNAME

    manifest_path = outputs_dir / REMOTE_META_DIRNAME / "run.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"No run manifest at {manifest_path}.")
    manifest = receipts.read(manifest_path)
    label = backend.upper()
    try:
        state = json.loads(launch_state_path(backend, outputs_dir).read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Missing or unreadable local {label} launch record.") from exc
    if (
        not isinstance(state, dict)
        or manifest.get("backend") != backend
        or any(
            state.get(k) != manifest.get(k)
            for k in ("run_id", "target", meta_key, "detached", "remote_paths")
        )
    ):
        raise RuntimeError(f"{label} manifest does not match the local launch record.")
    return state


def recover_detached_publication(launch: dict, destination: Optional[str], *, backend: str):
    """Rebuild a collection receipt from a detached run's committed output manifest."""
    from runplz.storage.publication import (
        MANIFEST_FILENAME,
        DestinationStatus,
        OutputDestination,
        PublicationReceipt,
        PublishedFile,
    )
    from runplz.storage.registry import resolve_provider
    from runplz.storage.types import redact_uri

    outputs = [OutputDestination.from_dict(d) for d in launch["outputs"]]
    name = destination or (outputs[0].name if len(outputs) == 1 else "default")
    dest = next((d for d in outputs if d.name == name), None)
    if dest is None:
        raise ValueError("Choose --destination from " + ", ".join(d.name for d in outputs))
    run_id = launch["run_id"]
    root = dest.attempt_root(run_id, "detached")
    ref = root.join(MANIFEST_FILENAME)
    provider, profile = resolve_provider(ref)
    with provider.open_read(ref, profile=profile) as stream:
        data = json.load(stream)
    if (
        not isinstance(data, dict)
        or data.get("run_id") != run_id
        or data.get("attempt_id") != "detached"
        or not isinstance(data.get("files"), list)
        or not isinstance(data.get("compute_status"), str)
        or not isinstance(data.get("published_at"), str)
        or (
            data.get("compute_exit_code") is not None and type(data["compute_exit_code"]) is not int
        )
        or data.get("destination") != name
        or data.get("complete") is not True
    ):
        raise RuntimeError(f"No completed publication for the current {backend.upper()} run.")
    try:
        files = tuple(PublishedFile.from_dict(f) for f in data["files"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Invalid published file record.") from exc
    for f in files:
        if (
            f.path.startswith(("/", ".runplz/"))
            or f.uri != redact_uri(root.join(f.path).uri)
            or f.profile != root.profile
            or not f.sha256
        ):
            raise RuntimeError("Published file does not match this output destination.")
    result = DestinationStatus(
        name=name,
        status="published",
        required=dest.required,
        retention=dest.retention,
        target_uri=root.uri,
        target_profile=root.profile,
        manifest_uri=ref.uri,
        volume_id=dest.volume_id,
        files=files,
    )
    return PublicationReceipt(
        run_id=run_id,
        attempt_id="detached",
        compute_status=data["compute_status"],
        compute_exit_code=data.get("compute_exit_code"),
        destinations=(result,),
        backend=backend,
        created_at=data["published_at"],
    )


def detached_publication_status(launch: dict, *, recover_fn) -> tuple:
    """Recover a detached job outcome only when durable receipts cover all required outputs."""
    from runplz.backends.status import BackendStatus

    delivered = []
    messages = []
    missing_required = False
    for output in launch["outputs"]:
        name = output["name"]
        try:
            receipt = recover_fn(launch, name)
        except (OSError, RuntimeError, ValueError) as exc:
            missing_required |= output.get("required", True)
            messages.append(f"publication {name}: unavailable ({exc})")
        else:
            delivered.append(receipt)
            messages.append(f"publication {name}: complete (compute {receipt.compute_status})")
    detail = "\n".join(messages)
    if not delivered or missing_required:
        return BackendStatus("unknown", detail=detail), delivered
    for receipt in delivered:
        if receipt.compute_status != "succeeded" or receipt.compute_exit_code:
            return BackendStatus("failed", receipt.compute_exit_code, detail), delivered
    return BackendStatus("succeeded", 0, detail), delivered
