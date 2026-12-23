"""Scoped network observations never grant deletion authority."""

import json
from unittest.mock import patch

import pytest

from runplz import dashboard, inventory, monitor, network

S = inventory.Scope("gcp", "host", "us-east1", ("us-east1-b",))
NAME = "projects/host/regions/us-east1/subnetworks/private"
ROUTER = "projects/host/regions/us-east1/routers/private"
NAT = ROUTER + "/nats/private-nat"
ROOT = "https://www.googleapis.com/compute/v1/"


def test_n1_catalog():
    hosts = ["n1-standard-96", "n1-highmem-96", "n1-custom-12-20000", "n1-highmem-8"]
    rows = [
        dict(name=m, zone=S.zones[0], guestCpus=int(m.split("-")[-1]), memoryMb=624 * 1024)
        for m in hosts
    ]
    devices = [dict(name=f"nvidia-tesla-{g}", zone=S.zones[0]) for g in ("v100", "t4", "unknown")]
    with patch.object(inventory, "_gce", side_effect=[rows, devices]):
        a, b, c, d = inventory.snapshot(S, hosts)["offerings"]
        assert a["attached"] == b["attached"]
        assert [x["counts"] for x in b["attached"]] == [[4], [8]]
        assert b["memory_gb"] == 624
        assert c["attachment_coverage"]["T4"] == dict(
            compatibility="unknown", compatible_counts=[], zonal="offered"
        )
        assert "nvidia-tesla-unknown" in c["zonal_accelerators"]
        assert d["attached"][0]["counts"] == [1, 2, 4]
    with patch.object(inventory, "_gce", side_effect=[rows, PermissionError()]):
        result = inventory.snapshot(S, hosts)
        assert result["status"] == "partial"
        assert result["offerings"][1]["attachment_coverage"]["T4"]["zonal"] == "unknown"


def test_explicit_highmem():
    from runplz import App, FlexStart, GcpConfig, Image

    cfg = GcpConfig(
        project="host", zone=S.zones[0], machine_type="n1-highmem-96", flex_start=FlexStart(90, 600)
    )
    app = App("example", gcp_config=cfg)

    @app.function(image=Image.from_registry("python"), gpu="T4", min_gpus=4)
    def job():
        pass

    (c,) = job.plan("gcp")["candidates"]
    assert (c["vcpus"], c["memory_gb"], c["gpu_count"]) == (96, 624, 4)


def vm(n, status="RUNNING"):
    return dict(
        id=str(n),
        name="private-name",
        status=status,
        networkInterfaces=[
            {"subnetwork": ROOT + NAME + "2"},
            {"subnetwork": ROOT + NAME, "networkIP": "10.0.0.1"},
        ],
    )


def fake(token, path, **params):
    if path in (NAME, ROUTER):
        return dict(id="10", selfLink=ROOT + path, network="vpc", nats=[dict(name="private-nat")])
    if path.endswith("getXpnResources"):
        return dict(resources=[dict(type="PROJECT", id="shared")])
    if path.endswith("getNatMappingInfo"):
        assert params["natName"] == "private-nat"
        return dict(result=[{"interfaceNatMappings": [{}]}])
    assert "networkInterfaces(subnetwork)" in params["fields"]
    if "pageToken" in params:
        return dict(items={"zones/z": {"instances": [vm(2, "TERMINATED")]}})
    return dict(items={"zones/z": {"instances": [vm(1)]}}, nextPageToken="page2")


@pytest.fixture(autouse=True)
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with patch.object(network.subprocess, "run") as run:
        run.return_value.stdout = "secret"
        yield run


def test_live_retrospective(tmp_path):
    with patch.object(network, "_get", side_effect=fake):
        sample = network.dependencies(S, NAME, nat=NAT, include_shared=True, group_id="group")
    assert sample["status"] == "observed" and sample["projects_covered"] == 2
    assert sample["observed_nics"] == 4 and sample["stopped_vms"] == 2
    assert sample["nat_mappings"] == 1 and sample["exclusive_ownership"] == "unknown"
    record = monitor.group_status("group")
    assert not record["jobs"] and record["networks"][0]["observed_vms"] == 4
    html = dashboard.render(record)
    assert "4 VMs observed" in html
    journal = next(tmp_path.rglob("group.jsonl")).read_text()
    assert all(s not in journal + html for s in ("private", "10.0.0.1", "secret", "projects/host"))
    assert monitor.replay([json.loads(journal)], now=sample["observed_at"] + 61)["networks"][0][
        "stale"
    ]


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("projection", "missing_projection"),
        ("denied", "project_unavailable"),
        ("missing", "incomplete_zone"),
        ("nat", "nat_unavailable"),
        ("warning", "project_unavailable"),
        ("unavailable", "shared_projects_unavailable"),
        ("replaced", "identity_changed"),
        ("loop", "project_unavailable"),
        ("shared", "shared_projects_excluded"),
        ("changed", "identity_changed"),
        ("bad", "identity_unverified"),
        ("nat-only", "nat_without_observed_guests"),
    ],
)
def test_partial(mode, reason):
    identities = iter(["1", "2"])

    def inspect(token, path, **kw):
        result = fake(token, path, **kw)
        if path == NAME and mode == "changed":
            result["id"] = next(identities)
        if path == ROUTER and mode == "bad":
            result["network"] = "other"
        if path.endswith("getXpnResources") and mode == "unavailable":
            raise PermissionError()
        if path.endswith("getNatMappingInfo") and mode == "nat":
            return {}
        if path.endswith("instances"):
            if mode == "projection":
                return dict(items={"zone": {"instances": [{"name": "private"}]}})
            if mode == "denied" and "/shared/" in path:
                raise OSError()
            if mode == "warning":
                result["unreachables"] = ["zone"]
            if mode == "loop":
                result["nextPageToken"] = "page2"
            if mode == "missing":
                return dict(items={"z": {}})
            if mode == "nat-only":
                return dict(items={"z": {"warning": {"code": "NO_RESULTS_ON_PAGE"}}})
        return result

    with patch.object(network, "_get", side_effect=inspect):
        sample = network.dependencies(
            S,
            NAME,
            nat=NAT,
            include_shared=mode != "shared",
            expected_identity=["3", "10"] if mode == "replaced" else None,
        )
    assert sample["status"] == "partial" and reason in sample["unknowns"]
    assert sample["dependency"] in ("observed", "unknown")


def test_resample_and_read_only(cli):
    with pytest.raises(ValueError):
        network.dependencies(S, NAME + "/wrong")
    cli.assert_not_called()
    responses = [
        dict(id="1", selfLink=NAME),
        dict(resources=[]),
        dict(items={}),
        dict(id="1", selfLink=NAME),
    ]
    with patch("http.client.HTTPSConnection") as http:
        conn = http.return_value
        resp = conn.getresponse.return_value
        resp.status = 200
        resp.read.side_effect = list(map(json.dumps, responses))
        first = network.dependencies(S, NAME)
        assert first["dependency"] == "unknown"
        assert all(c.args[0] == "GET" for c in conn.request.call_args_list)
        resp.status = 403
        assert network.dependencies(S, NAME)["status"] == "partial"
    with patch.object(network, "_get", side_effect=fake):
        assert network.dependencies(S, NAME)["observed_vms"] == 2


def test_check_vpc_dns_and_doctor_cli(cli, capsys):
    from runplz import cli as runplz_cli

    def _zone(name, dns_name, net_url, *, peering=False, forwarding=False, vis="private"):
        z = {
            "name": name,
            "dnsName": dns_name,
            "visibility": vis,
            "privateVisibilityConfig": {"networks": [{"networkUrl": net_url}]},
        }
        if peering:
            z["peeringConfig"] = {"targetNetwork": {"networkUrl": "projects/hub/global/networks/h"}}
        if forwarding:
            z["forwardingConfig"] = {"targetNameServers": [{"ipv4Address": "10.0.0.2"}]}
        return z

    net_url = "https://www.googleapis.com/compute/v1/projects/host/global/networks/lab-vpc"

    # 1. Root peering without googleapis.com override -> warning (including multi-region note).
    cli.return_value.stdout = json.dumps(
        [
            _zone("campus-root", ".", net_url, peering=True),
            _zone("other-vpc-root", ".", "projects/host/global/networks/other", peering=True),
            _zone("public-zone", ".", net_url, peering=True, vis="public"),
        ]
    )
    warn = network.check_vpc_dns("host", net_url, regions=("us-east1", "us-central1"))
    assert warn["status"] == "warning"
    assert warn["multi_region"] is True
    assert warn["root_peering_zones"] == ["campus-root"]
    assert warn["googleapis_override_zones"] == []
    assert warn["warnings"][0]["code"] == "vpc_root_dns_peering_without_googleapis_override"
    assert "Multi-region placement" in warn["warnings"][0]["message"]

    # 2. Single-region warning omits multi-region clause.
    single = network.check_vpc_dns("host", "lab-vpc", regions=("us-east1",))
    assert single["status"] == "warning" and not single["multi_region"]
    assert "Multi-region placement" not in single["warnings"][0]["message"]

    # 3. Root forwarding WITH googleapis.com override -> ok.
    cli.return_value.stdout = json.dumps(
        [
            _zone("campus-root", ".", net_url, forwarding=True),
            _zone("google-pga", "googleapis.com.", net_url),
        ]
    )
    ok = network.check_vpc_dns("host", "lab-vpc", regions=("us-east1", "us-central1"))
    assert ok["status"] == "ok" and ok["warnings"] == []
    assert ok["googleapis_override_zones"] == ["google-pga"]

    # 4. Malformed / failed gcloud dns response -> unknown (never crashes).
    cli.return_value.stdout = "{}"
    unk = network.check_vpc_dns("host", "lab-vpc")
    assert unk["status"] == "unknown" and "unavailable" in unk["reason"]

    # 5. Invalid project / network raises ValueError.
    with pytest.raises(ValueError, match="canonical GCP"):
        network.check_vpc_dns("bad/proj", "lab-vpc")

    # 6. `runplz doctor` CLI paths (plain, VPC DNS warning human + JSON, invalid project, error).
    assert runplz_cli.main(["doctor"]) == 0
    assert "tool gcloud:" in capsys.readouterr().out

    cli.return_value.stdout = json.dumps([_zone("campus-root", ".", net_url, peering=True)])
    assert (
        runplz_cli.main(
            [
                "doctor",
                "--project",
                "host",
                "--network",
                "lab-vpc",
                "--region",
                "us-east1",
                "--region",
                "us-central1",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "WARNING [vpc_root_dns_peering_without_googleapis_override]" in out

    assert runplz_cli.main(["doctor", "--project", "host", "--network", "lab-vpc", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["vpc_dns"]["status"] == "warning"

    cli.return_value.stdout = "{}"
    assert runplz_cli.main(["doctor", "--project", "host", "--network", "lab-vpc"]) == 0
    assert "note:" in capsys.readouterr().out

    assert runplz_cli.main(["doctor", "--project", "bad/proj", "--network", "lab-vpc"]) == 2
    with pytest.raises(SystemExit):
        runplz_cli.main(["doctor", "--project", "host"])
