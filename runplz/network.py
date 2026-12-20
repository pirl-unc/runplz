"""Read-only GCE dependency observations. No ownership or deletion decisions."""

from __future__ import annotations

import http.client
import json
import re
import subprocess
from urllib.parse import urlencode

from runplz import inventory, monitor

__all__ = ["dependencies"]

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
