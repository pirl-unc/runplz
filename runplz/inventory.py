"""Explicit, scoped, read-only provider observations. No scheduling side effects."""

from __future__ import annotations

import http.client
import json
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from runplz.backends import gcp
from runplz.backends.provisioning import GCP_GPUS, n1_attachment_counts
from runplz.config import FlexStart, GcpConfig
from runplz.planning import hardware

__all__ = [
    "Scope",
    "snapshot",
    "forecast",
    "status",
    "bucket_location",
    "Ec2Placement",
    "resolve_subnet",
    "ec2_quota",
]


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", value):
        raise ValueError("Expected an explicit provider identifier")
    return value


@dataclass(frozen=True)
class Scope:
    """One approved provider/account and region, with an explicit zone allowlist."""

    provider: str
    account: str
    region: str
    zones: tuple[str, ...]
    profile: str | None = None

    def __post_init__(self):
        for value in (self.provider, self.account, self.region):
            _identifier(value)
        if self.profile is not None:
            _identifier(self.profile)
            if self.provider != "aws":
                raise ValueError("Only AWS supports a named CLI profile")
        if self.provider == "aws" and not re.fullmatch("[0-9]{12}", self.account):
            raise ValueError("Expected an AWS account number")
        if not isinstance(self.zones, (tuple, list)) or not self.zones:
            raise ValueError("Specify approved zones")
        object.__setattr__(self, "zones", tuple(dict.fromkeys(self.zones)))
        for zone in self.zones:
            _identifier(zone)
            suffix = {"gcp": "-[a-z]", "aws": "[a-z]"}.get(self.provider)
            if suffix and not re.fullmatch(re.escape(self.region) + suffix, zone):
                raise ValueError("Zone outside approved region")

    def observation(self, method, ttl):
        if type(ttl) is not int or ttl <= 0:
            raise ValueError("Expected positive integer TTL")
        return dict(
            schema_version=1,
            scope=dict(
                provider=self.provider,
                account=self.account,
                region=self.region,
                zones=list(self.zones),
            ),
            method=method,
            origin=self.provider,
            observed_at=time.time(),
            ttl_seconds=ttl,
            status="missing",
        )


def status(sample, *, now=None):
    """Check cached evidence again before use. Future or invalid timestamps fail closed."""
    stamp, ttl = sample.get("observed_at"), sample.get("ttl_seconds")
    if (
        type(stamp) not in (float, int)
        or type(ttl) is not int
        or not (0 <= (time.time() if now is None else now) - stamp < ttl)
    ):
        return "stale"
    return sample.get("status", "missing")


def _read(*argv):
    return subprocess.run(list(argv), check=True, capture_output=True, text=True, timeout=30).stdout


def _aws(scope, service, action, *args):
    profile = ["--profile", scope.profile] if scope.profile else []
    return json.loads(
        _read(
            "aws",
            service,
            action,
            *args,
            "--region",
            scope.region,
            *profile,
            "--output",
            "json",
            "--no-cli-pager",
        )
    )


def _account(scope):
    if _aws(scope, "sts", "get-caller-identity").get("Account") != scope.account:
        raise ValueError("AWS identity outside approved account")


@dataclass(frozen=True)
class Ec2Placement:
    """An account-relative AZ name pinned to an observed subnet and stable zone ID."""

    scope: Scope
    subnet_id: str
    zone: str
    zone_id: str
    observed_at: float
    ttl_seconds: int

    def validate(self, *, live=False):
        if self.scope.provider != "aws" or self.zone not in self.scope.zones:
            raise ValueError("EC2 placement outside approved scope")
        if status(vars(self)) == "stale":
            raise ValueError("Expired subnet resolution. Resolve the subnet again.")
        if live:
            current = resolve_subnet(self.scope, self.subnet_id)
            if (current.zone, current.zone_id) != (self.zone, self.zone_id):
                raise ValueError("EC2 placement changed since planning")


def resolve_subnet(scope: Scope, subnet_id: str, *, ttl_seconds=300) -> Ec2Placement:
    """Read STS and EC2 only. Fail closed on incomplete or ambiguous placement."""
    if (
        scope.provider != "aws"
        or not isinstance(subnet_id, str)
        or not re.fullmatch("subnet-[0-9a-f]+", subnet_id)
    ):
        raise ValueError("Expected an AWS scope and an explicit subnet ID")
    stamp = scope.observation("ec2.describe-subnets", ttl_seconds)
    try:
        _account(scope)
        rows = _aws(scope, "ec2", "describe-subnets", "--subnet-ids", subnet_id)["Subnets"]
        if len(rows) != 1 or rows[0]["SubnetId"] != subnet_id or rows[0]["State"] != "available":
            raise ValueError("Expected one available EC2 subnet")
        zone = rows[0]["AvailabilityZone"]
        zone_id = _identifier(rows[0]["AvailabilityZoneId"])
        if zone not in scope.zones or rows[0]["OwnerId"] != scope.account:
            raise ValueError("EC2 subnet outside approved scope")
        zones = _aws(scope, "ec2", "describe-availability-zones", "--zone-names", zone)[
            "AvailabilityZones"
        ]
        if (
            len(zones) != 1
            or zones[0]["RegionName"] != scope.region
            or zones[0]["ZoneName"] != zone
            or zones[0]["ZoneId"] != zone_id
        ):
            raise ValueError("EC2 subnet zone identity mismatch")
    except _READ_ERRORS as exc:
        raise ValueError("Could not verify EC2 subnet and identity") from exc
    return Ec2Placement(scope, subnet_id, zone, zone_id, stamp["observed_at"], ttl_seconds)


def _usage(scope, metric):
    # Use the pool's own dimensions. Inferring from visible instances misses
    # other consumers and in-flight Spot requests.
    dimensions = metric["MetricDimensions"]
    if (
        not dimensions
        or metric["MetricNamespace"] != "AWS/Usage"
        or metric["MetricName"] != "ResourceCount"
    ):
        return {}
    now = time.time()
    points = _aws(
        scope,
        "cloudwatch",
        "get-metric-statistics",
        "--namespace",
        "AWS/Usage",
        "--metric-name",
        "ResourceCount",
        "--dimensions",
        json.dumps([{"Name": k, "Value": v} for k, v in dimensions.items()]),
        "--period",
        "60",
        "--statistics",
        "Maximum",
        "--start-time",
        datetime.fromtimestamp(now - 900, timezone.utc).isoformat(),
        "--end-time",
        datetime.fromtimestamp(now, timezone.utc).isoformat(),
    )["Datapoints"]
    samples = []
    for point in points:
        stamp = datetime.fromisoformat(point["Timestamp"].replace("Z", "+00:00"))
        if stamp.tzinfo is not None:
            samples.append((stamp.timestamp(), point["Maximum"]))
    if not samples:
        return {}
    observed, usage = max(samples)
    return {"usage": usage, "usage_observed_at": observed}


def ec2_quota(scope: Scope, names):
    """Read exact regional Service Quotas pools and their latest usage samples."""
    if scope.provider != "aws":
        raise ValueError("Expected AWS scope")
    result = {}
    try:
        _account(scope)
        entries = _aws(scope, "service-quotas", "list-service-quotas", "--service-code", "ec2")[
            "Quotas"
        ]
        for entry in entries:
            name = entry["QuotaName"]
            if name not in names or entry.get("GlobalQuota"):
                continue
            row = {"limit": entry["Value"], "code": entry["QuotaCode"]}
            result[name] = row
            try:
                row.update(_usage(scope, entry["UsageMetric"]))
            except (*_READ_ERRORS, ValueError):
                pass  # Preserve the limit even when CloudWatch access is denied.
    except _READ_ERRORS:
        return {}
    return result


def _gce(scope, kind, zone, machines=None):
    filters = (
        ["--zones=" + zone, "--filter=name=(" + " ".join(machines) + ")"]
        if machines
        else ["--filter=zone:(" + zone + ")"]
    )
    return json.loads(
        _read(
            "gcloud",
            "compute",
            kind,
            "list",
            "--project=" + scope.account,
            *filters,
            "--format=json",
            "--quiet",
        )
    )


def _attachments(machine, devices):
    coverage = {}
    attached = []
    for label, entry in GCP_GPUS.items():
        if not entry.attached:
            continue
        counts = n1_attachment_counts(machine, label)
        offered = devices.get(entry.accelerator)
        coverage[label] = dict(
            compatibility="supported" if counts else "unknown",
            compatible_counts=counts,
            zonal="unknown" if offered is None else "offered",
        )
        if offered is not None and counts:
            maximum = offered.get("maximumCardsPerInstance")
            allowed = [n for n in counts if maximum is None or n <= maximum]
            if allowed:
                attached.append(dict(gpu=label, gpu_memory_gb=entry.vram_gb, counts=allowed))
    return attached, coverage


def _gcp_rows(scope, machines):
    for zone in scope.zones:
        data = _gce(scope, "machine-types", zone, machines)
        devices = {}
        device_status = "not_applicable"
        if any(m.startswith("n1-") for m in machines):
            try:
                devices = {
                    d["name"]: d
                    for d in _gce(scope, "accelerator-types", zone)
                    if d["zone"].split("/")[-1] == zone
                }
                device_status = "observed"
            except _READ_ERRORS:
                device_status = "unavailable"
        for row in data:
            machine = row["name"]
            if machine not in machines or row["zone"].split("/")[-1] != zone:
                continue
            props = hardware("gcp", machine, None)
            props.update(vcpus=row.get("guestCpus"), memory_gb=row["memoryMb"] / 1024)
            attached, compatibility = (
                _attachments(machine, devices) if machine.startswith("n1-") else ([], {})
            )
            cfg = GcpConfig(project=scope.account, zone=zone, spot=True)
            try:
                policy = gcp.placement_policy(cfg, machine, None, None)
            except ValueError:
                policy = {}
            props.setdefault("bundled_nvme_gb", policy.get("local_ssd_gb"))
            yield dict(
                zone=zone,
                machine=machine,
                **props,
                attached=attached,
                attachment_coverage=compatibility,
                zonal_device_status=device_status,
                zonal_accelerators=sorted(devices),
                boot_type=policy.get("boot_type"),
                nic_type=policy.get("nic_type"),
                minimum_driver_major=policy.get("minimum_driver_major"),
                optional_nvme_gb=props["gpu_count"] * 1500 if props["gpu"] == "G4" else None,
                accelerators=row.get("accelerators", []),
            )


def _aws_rows(scope, machines):
    _account(scope)
    types = _aws(scope, "ec2", "describe-instance-types", "--instance-types", *machines)
    by_name = {t["InstanceType"]: t for t in types["InstanceTypes"]}
    offerings = _aws(
        scope,
        "ec2",
        "describe-instance-type-offerings",
        "--location-type",
        "availability-zone",
        "--filters",
        "Name=instance-type,Values=" + ",".join(machines),
        "Name=location,Values=" + ",".join(scope.zones),
    )
    for item in offerings["InstanceTypeOfferings"]:
        machine = item["InstanceType"]
        zone = item["Location"]
        if machine not in machines or zone not in scope.zones:
            continue
        row = by_name[machine]
        storage = row.get("InstanceStorageInfo", {})
        devices = row.get("GpuInfo", {}).get("Gpus", [])
        yield dict(
            machine=machine,
            zone=zone,
            vcpus=row["VCpuInfo"]["DefaultVCpus"],
            memory_gb=row["MemoryInfo"]["SizeInMiB"] / 1024,
            gpu_bundled=bool(devices),
            accelerators=[
                dict(
                    gpu=d["Name"],
                    gpu_count=d["Count"],
                    gpu_memory_gb=d["MemoryInfo"]["SizeInMiB"] / 1024,
                )
                for d in devices
            ],
            disks=storage.get("Disks", []),
            nvme=storage.get("NvmeSupport"),
            ebs=row.get("EbsInfo"),
            network=row.get("NetworkInfo"),
        )


_READ_ERRORS = (
    OSError,
    subprocess.SubprocessError,
    http.client.HTTPException,
    json.JSONDecodeError,
    KeyError,
    TypeError,
    AttributeError,
)


def snapshot(scope: Scope, machines, *, ttl_seconds=3600):
    """Read only catalog offerings. No capacity, reservation or quota is implied."""
    if not isinstance(machines, (tuple, list)) or not machines:
        raise ValueError("Specify machine names")
    machines = list(dict.fromkeys(_identifier(m) for m in machines))
    method = {
        "gcp": "compute.machineTypes + acceleratorTypes",
        "aws": "ec2.describe-instance-types + describe-instance-type-offerings",
    }
    data = scope.observation(method.get(scope.provider, "unsupported"), ttl_seconds)
    rows = []
    data.update(
        machines=machines,
        offerings=rows,
        quota="unknown",
        reservation="unknown",
        availability="unknown",
        allocation="unknown",
    )
    reader = {"gcp": _gcp_rows, "aws": _aws_rows}.get(scope.provider)
    if reader is None:
        return {**data, "status": "unsupported"}
    try:
        rows.extend(reader(scope, machines))
    except _READ_ERRORS:
        return {**data, "status": "partial" if rows else "unavailable"}
    if any(r.get("zonal_device_status") == "unavailable" for r in rows):
        return {**data, "status": "partial"}
    return {**data, "status": "observed" if rows else "missing"}


def _advice(scope, payload, flex):
    token = _read("gcloud", "auth", "print-access-token", "--quiet").strip()
    version = "v1" if flex else "beta"
    path = f"/compute/{version}/projects/{scope.account}/regions/{scope.region}/advice/capacity"
    if flex:
        path += "?$apiVersion=2026-12-01-preview"
    conn = http.client.HTTPSConnection("compute.googleapis.com", timeout=30)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(payload),
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status in (400, 404, 501):
            return {"status": "unsupported"}
        if response.status != 200:
            return {"status": "unavailable"}
        return json.loads(response.read())
    finally:
        conn.close()


def _gce_forecast(scope, candidate, count):
    zone = candidate["zone"]
    machine = candidate["machine"]
    flex = candidate["provisioning"] == "flex_start"
    model = "FLEX_START" if flex else "SPOT"
    scheduling = {"provisioningModel": model}
    choice = {"machineTypes": [machine]}
    accel = candidate.get("accelerator")
    scratch = candidate.get("local_ssd_gb") or 0
    if flex:
        duration = FlexStart(0, candidate.get("worker_lifetime_seconds")).max_run_seconds
        scheduling["maxRunDuration"] = f"{duration}s"
        if accel or (scratch and not candidate.get("bundled_ssd")):
            return {"status": "unsupported"}
    if accel:
        match = re.fullmatch(r"type=([a-z0-9-]+),count=([1248])", accel)
        if not match or not machine.startswith("n1-"):
            raise ValueError("Expected an exact N1 accelerator and count")
        choice["guestAccelerators"] = [
            dict(acceleratorCount=int(match[2]), acceleratorType=match[1])
        ]
    if scratch and not candidate.get("bundled_ssd"):
        if type(scratch) is not int or not 375 <= scratch <= 32 * 375 or scratch % 375:
            raise ValueError("Expected whole scratch disks")
        choice["disks"] = [{"type": "SCRATCH"} for _ in range(scratch // 375)]
    payload = dict(
        instanceProperties={"scheduling": scheduling},
        instanceFlexibilityPolicy={"instanceSelections": {"choice": choice}},
        distributionPolicy={"targetShape": "ANY_SINGLE_ZONE", "zones": [{"zone": "zones/" + zone}]},
        size=count,
    )
    result = _advice(scope, payload, flex)
    for rec in result.get("recommendations", []):
        shards = rec.get("shards", [])
        if len(shards) != 1:
            continue
        shard = shards[0]
        if (
            shard.get("zone", "").split("/")[-1] != zone
            or shard.get("machineType") != machine
            or shard.get("provisioningModel") != model
            or shard.get("instanceCount") != count
        ):
            continue
        scores = rec.get("scores", {})
        if flex:
            category = {
                "1800s": "within_30_minutes",
                "999999999s": "over_30_minutes_or_unknown",
            }.get(scores.get("estimatedWaitDuration"))
            if category:
                return dict(
                    status="observed",
                    wait_category=category,
                    wait_upper_seconds=1800 if category == "within_30_minutes" else None,
                )
        else:
            score = scores.get("obtainability")
            uptime = re.fullmatch(r"([0-9]+)s", scores.get("estimatedUptime", ""))
            if type(score) in (int, float) and 0 <= score <= 1 and uptime:
                return dict(status="observed", obtainability=score, uptime_seconds=int(uptime[1]))
    return {
        "status": result["status"]
        if result.get("status") in ("unavailable", "unsupported")
        else "missing"
    }


def _aws_forecast(scope, candidate, count):
    _account(scope)
    zone = candidate["zone"]
    zones = _aws(scope, "ec2", "describe-availability-zones", "--zone-names", zone)
    ids = {z["ZoneId"] for z in zones["AvailabilityZones"] if z["ZoneName"] == zone}
    if candidate.get("zone_id") and ids != {candidate["zone_id"]}:
        raise ValueError("EC2 forecast zone ID outside approved scope")
    data = _aws(
        scope,
        "ec2",
        "get-spot-placement-scores",
        "--single-availability-zone",
        "--instance-types",
        candidate["machine"],
        "--region-names",
        scope.region,
        "--target-capacity",
        str(count),
    )
    for row in data["SpotPlacementScores"]:
        if row["Region"] == scope.region and row.get("AvailabilityZoneId") in ids:
            return dict(status="observed", placement_score=row["Score"])
    return dict(status="missing")


def forecast(scope: Scope, candidate, *, vm_count=1, ttl_seconds=60):
    """Sample an exact plan candidate in one approved zone. Never substitute another model."""
    if type(vm_count) is not int or not 1 <= vm_count <= 1000:
        raise ValueError("Expected 1–1000 instances")
    if (
        candidate.get("provider") != scope.provider
        or candidate.get("region") != scope.region
        or candidate.get("zone") not in scope.zones
        or (scope.provider == "gcp" and candidate.get("project") != scope.account)
        or (scope.provider == "aws" and candidate.get("project") not in (None, scope.account))
    ):
        raise ValueError("Candidate outside approved scope")
    _identifier(candidate["machine"])
    method = {"gcp": "compute.advice.capacity", "aws": "ec2.get-spot-placement-scores"}
    data = scope.observation(method.get(scope.provider, "unsupported"), ttl_seconds)
    data.update(
        vm_count=vm_count,
        quota="unknown",
        reservation="unknown",
        allocation="unknown",
        **{
            k: candidate.get(k)
            for k in (
                "machine",
                "zone",
                "zone_id",
                "accelerator",
                "provisioning",
                "worker_lifetime_seconds",
                "local_ssd_gb",
            )
        },
    )
    provider = scope.provider
    if provider not in method or not (
        data["provisioning"] == "spot"
        or (provider == "gcp" and data["provisioning"] == "flex_start")
    ):
        return {**data, "status": "unsupported"}
    try:
        data.update(
            (_gce_forecast if provider == "gcp" else _aws_forecast)(scope, candidate, vm_count)
        )
    except _READ_ERRORS:
        data["status"] = "unavailable"
    return data


def bucket_location(scope: Scope, bucket: str, *, ttl_seconds=3600):
    """Read location metadata for one bucket. No object or prefix is accessed."""
    _identifier(bucket)
    data = scope.observation("bucket metadata", ttl_seconds)
    data.update(provider=scope.provider, kind="bucket", region=None, zone=None)
    if scope.provider == "gcp":
        data["soft_delete_retention_seconds"] = None
    try:
        if scope.provider == "aws":
            _account(scope)
            row = _aws(
                scope,
                "s3api",
                "get-bucket-location",
                "--expected-bucket-owner",
                scope.account,
                "--bucket",
                bucket,
            )
            name = row["LocationConstraint"]
            region = {None: "us-east-1", "EU": "eu-west-1"}.get(name, name)
            data.update(method="s3.get-bucket-location", region=region, location_type="region")
        elif scope.provider == "gcp":
            project = json.loads(
                _read(
                    "gcloud",
                    "projects",
                    "describe",
                    scope.account,
                    "--format=json(projectNumber)",
                    "--quiet",
                )
            )
            row = json.loads(
                _read(
                    "gcloud",
                    "storage",
                    "buckets",
                    "describe",
                    "gs://" + bucket,
                    "--project=" + scope.account,
                    "--raw",
                    "--format=json",
                    "--quiet",
                )
            )
            if str(row["projectNumber"]) != str(project["projectNumber"]) or row["name"] != bucket:
                raise ValueError("Bucket outside approved project")
            from runplz.storage.object_store import gcs_soft_delete_seconds

            data["soft_delete_retention_seconds"] = gcs_soft_delete_seconds(row)
            location = row["location"].lower()
            kind = row["locationType"].lower()
            data.update(
                method="storage.buckets.get",
                location=location,
                location_type=kind,
                regions=[
                    r.lower() for r in row.get("customPlacementConfig", {}).get("dataLocations", [])
                ],
            )
            if kind == "region":
                data.update(region=location)
            elif kind == "zone":
                data.update(zone=location, region=location.rsplit("-", 1)[0])
            elif kind not in ("multi-region", "dual-region"):
                return data
        else:
            return {**data, "status": "unsupported"}
    except _READ_ERRORS:
        return {**data, "status": "unavailable"}
    if (data["zone"] and data["zone"] not in scope.zones) or (
        data["region"] and data["region"] != scope.region
    ):
        raise ValueError("Bucket outside approved location")
    return {**data, "status": "observed"}
