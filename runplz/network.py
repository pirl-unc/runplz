"""Read-only GCE dependency observations. No ownership or deletion decisions."""

from __future__ import annotations

import http.client
import json
import re
import subprocess
from urllib.parse import urlencode

from runplz import inventory, monitor

__all__ = ["dependencies", "check_vpc_dns"]

_ID = r"[a-z0-9][a-z0-9-]*"
_ERRORS = (
    OSError,
    subprocess.SubprocessError,
    http.client.HTTPException,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
)


def _get(token, path, **query):
    conn = http.client.HTTPSConnection("compute.googleapis.com", timeout=30)
    try:
        conn.request(
            "GET",
            "/compute/v1/" + path + "?" + urlencode(query),
            headers={"Authorization": "Bearer " + token},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise OSError("Inventory read failed")
        result = json.loads(response.read())
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError("Malformed inventory")
        return result
    finally:
        conn.close()


def _pages(token, path, **params):
    seen = set()
    while True:
        page = _get(token, path, **params)
        yield page
        if page.get("unreachables") or page.get("warning", {}).get("code") not in (
            None,
            "NO_RESULTS_ON_PAGE",
        ):
            raise ValueError("Incomplete page")
        cursor = page.get("nextPageToken")
        if not cursor:
            return
        if not isinstance(cursor, str) or cursor in seen:
            raise ValueError("Invalid pagination")
        seen.add(cursor)
        params["pageToken"] = cursor


def _resource(value):
    return re.sub(r"^https://(?:www|compute)\.googleapis\.com/compute/v1/", "", value)


def _identity(token, subnet, nat):
    detail = _get(token, subnet, fields="id,selfLink,network")
    if _resource(detail["selfLink"]) != subnet or not str(detail["id"]).isdigit():
        raise ValueError("Invalid subnet identity")
    identity = [str(detail["id"])]
    if nat:
        router, name = nat.split("/nats/")
        data = _get(token, router, fields="id,selfLink,network,nats(name)")
        if (
            _resource(data["selfLink"]) != router
            or data["network"] != detail["network"]
            or not str(data["id"]).isdigit()
            or name not in {n["name"] for n in data["nats"]}
        ):
            raise ValueError("Invalid NAT identity")
        identity.append(str(data["id"]))
    return identity


def _instances(token, project, subnet, seen, issues):
    for page in _pages(
        token,
        f"projects/{project}/aggregated/instances",
        returnPartialSuccess="true",
        fields="items/*(instances(id,status,networkInterfaces(subnetwork)),warning),nextPageToken,unreachables,warning",
    ):
        for zone in page["items"].values():
            if zone.get("warning", {}).get("code") == "NO_RESULTS_ON_PAGE":
                continue
            if zone.get("warning") or "instances" not in zone:
                issues.add("incomplete_zone")
            for vm in zone.get("instances", []):
                interfaces = vm.get("networkInterfaces")
                if not interfaces or not vm.get("status"):
                    issues.add("missing_projection")
                matches = 0
                for nic in interfaces or ():
                    link = _resource(nic.get("subnetwork", ""))
                    if not re.fullmatch(rf"projects/{_ID}/regions/{_ID}/subnetworks/{_ID}", link):
                        issues.add("missing_projection")
                    elif link == subnet:
                        matches += 1
                if matches:
                    seen[(project, vm["id"])] = (matches, vm.get("status") == "TERMINATED")


def dependencies(
    scope: inventory.Scope,
    subnet: str,
    *,
    nat=None,
    include_shared=False,
    expected_identity=None,
    ttl_seconds=60,
    group_id=None,
):
    """Inspect all GCE VM interfaces using a regional subnet, including stopped guests.

    Set include_shared to authorize reading the host's attached service projects.
    Counts are lower bounds. NAT mappings are gateway-wide corroboration only.
    """
    prefix = f"projects/{scope.account}/regions/{scope.region}/"
    if (
        scope.provider != "gcp"
        or not re.fullmatch(_ID, scope.account)
        or not re.fullmatch(re.escape(prefix) + "subnetworks/" + _ID, subnet)
        or (
            nat is not None
            and not re.fullmatch(re.escape(prefix) + rf"routers/{_ID}/nats/{_ID}", nat)
        )
    ):
        raise ValueError("Expected canonical GCE resources inside the approved scope")
    monitor.label(group_id)
    report = scope.observation("compute.aggregatedList + getXpnResources", ttl_seconds)
    report.update(
        subnet=subnet,
        nat=nat,
        identity=None,
        unsupported=["non_vm_consumers"],
        exclusive_ownership="unknown",
        nat_mappings=None,
    )
    issues = set()
    seen = {}
    projects = {scope.account}
    covered = 0
    try:
        token = subprocess.run(
            ["gcloud", "auth", "print-access-token", "--quiet"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        initial = _identity(token, subnet, nat)
        report["identity"] = initial
        if expected_identity is not None and list(expected_identity) != initial:
            issues.add("identity_changed")
        try:
            for page in _pages(token, f"projects/{scope.account}/getXpnResources"):
                for resource in page["resources"]:
                    if resource.get("type") != "PROJECT" or not re.fullmatch(_ID, resource["id"]):
                        issues.add("unsupported_shared_resource")
                    elif include_shared:
                        projects.add(resource["id"])
                    else:
                        issues.add("shared_projects_excluded")
        except _ERRORS:
            issues.add("shared_projects_unavailable")
        for project in sorted(projects):
            incomplete = set()
            try:
                _instances(token, project, subnet, seen, incomplete)
            except _ERRORS:
                incomplete.add("project_unavailable")
            issues.update(incomplete)
            covered += int(not incomplete)
        if nat:
            try:
                router, name = nat.split("/nats/")
                count = 0
                for page in _pages(token, router + "/getNatMappingInfo", natName=name):
                    for vm in page["result"]:
                        count += len(vm["interfaceNatMappings"])
                report["nat_mappings"] = count
                if count and not seen:
                    issues.add("nat_without_observed_guests")
            except _ERRORS:
                issues.add("nat_unavailable")
        if initial != _identity(token, subnet, nat):
            issues.add("identity_changed")
    except _ERRORS:
        issues.add("identity_unverified")
    report.update(
        status="partial" if issues else "observed",
        unknowns=sorted(issues),
        projects_requested=len(projects),
        projects_covered=covered,
        observed_vms=len(seen),
        observed_nics=sum(v[0] for v in seen.values()),
        stopped_vms=sum(v[1] for v in seen.values()),
        dependency="observed" if seen else "unknown",
    )
    if group_id:
        monitor.record_network(group_id, report)
    return report


def _normalize_network_name(network: str) -> str:
    cleaned = _resource(network.strip())
    if "/global/networks/" in cleaned:
        return cleaned.rsplit("/global/networks/", 1)[1].strip("/")
    return cleaned.strip("/")


def check_vpc_dns(project: str, network: str, *, regions=()) -> dict:
    """Inspect Cloud DNS private zones on a VPC for cross-region root peering risks (#355).

    Read-only: runs ``gcloud dns managed-zones list`` and warns when ``network``
    is attached to a root (``.``) DNS peering or forwarding zone without a
    ``googleapis.com.`` Private Google Access override zone.
    """
    proj = str(project or "").strip()
    net = _normalize_network_name(str(network or ""))
    if not proj or not re.fullmatch(_ID, proj) or not net or not re.fullmatch(_ID, net):
        raise ValueError("Expected non-empty canonical GCP project and VPC network name")
    region_list = sorted({str(r).strip() for r in regions if str(r).strip()})
    multi_region = len(region_list) > 1
    result: dict = {
        "provider": "gcp",
        "project": proj,
        "network": net,
        "regions": region_list,
        "multi_region": multi_region,
        "status": "unknown",
        "root_peering_zones": [],
        "googleapis_override_zones": [],
        "warnings": [],
    }
    try:
        proc = subprocess.run(
            [
                "gcloud",
                "dns",
                "managed-zones",
                "list",
                f"--project={proj}",
                "--format=json",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        zones = json.loads(proc.stdout)
        if not isinstance(zones, list):
            raise ValueError("Expected a JSON list of Cloud DNS managed zones")
    except _ERRORS as exc:
        result["reason"] = f"Cloud DNS managed-zones inspection unavailable: {exc}"
        return result

    root_peering = []
    google_overrides = []
    for zone in zones:
        if not isinstance(zone, dict) or zone.get("visibility") != "private":
            continue
        vis = zone.get("privateVisibilityConfig") or {}
        attached = [
            _normalize_network_name(str(item.get("networkUrl") or ""))
            for item in (vis.get("networks") or ())
            if isinstance(item, dict)
        ]
        if net not in attached:
            continue
        dns_name = str(zone.get("dnsName") or "").lower()
        zone_name = str(zone.get("name") or "")
        if dns_name == "." and (zone.get("peeringConfig") or zone.get("forwardingConfig")):
            root_peering.append(zone_name)
        if dns_name in (
            "googleapis.com.",
            "private.googleapis.com.",
            "restricted.googleapis.com.",
        ):
            google_overrides.append(zone_name)

    result["root_peering_zones"] = sorted(root_peering)
    result["googleapis_override_zones"] = sorted(google_overrides)
    if root_peering and not google_overrides:
        scope_note = (
            f" Multi-region placement ({', '.join(region_list)}) is especially exposed."
            if multi_region
            else ""
        )
        result["status"] = "warning"
        result["warnings"].append(
            {
                "code": "vpc_root_dns_peering_without_googleapis_override",
                "message": (
                    f"VPC {net!r} in project {proj!r} has private root ('.') DNS peering/"
                    f"forwarding zone(s) {sorted(root_peering)} without a 'googleapis.com.' "
                    f"Private Google Access override zone.{scope_note} Cross-region GCE "
                    "workers may fail hostname lookups via 169.254.169.254; add a "
                    "'googleapis.com.' override zone or keep GcpConfig.dns_fallback_nameservers "
                    "enabled."
                ),
            }
        )
    else:
        result["status"] = "ok"
    return result
