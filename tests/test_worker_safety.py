"""Worker allocation, output safety and offline planning regressions."""

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import pytest

from runplz import (
    App,
    AwsConfig,
    BrevConfig,
    GcpConfig,
    Image,
    SlurmConfig,
    bootstrap,
    cli,
    runs,
    storage,
)
from runplz.backends import aws, brev, colab, gcp, modal, provisioning, slurm
from runplz.backends import ssh_common as sc
from runplz.metrics import read_receipt_metrics, write_run_metrics
from runplz.storage.runtime import write_rpc_result


def job(root, **kw):
    root.mkdir(exist_ok=True)
    script = root / "job.py"
    script.write_text("# worker tests")
    app = App("workers", gcp_config=GcpConfig(project="p", zone="us-east1-b", **kw))

    @app.function(image=Image.from_registry("python:3.12-slim"))
    def work():
        pass

    work.module_file = str(script)
    app.repo_root = root
    return app, work


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("mode", ["dry", "success", "fail", "no-output"])
def test_single_output_root(tmp_path, monkeypatch, absolute, mode):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    code = tmp_path / "code"
    app, work = job(code, dry_run=mode == "dry")
    target = tmp_path / "absolute" if absolute else code / "out"
    unrelated = caller / "out"

    def seed(d):
        write_rpc_result(d, "old")
        write_run_metrics(d, {"elapsed_seconds": 123})

    def snapshot(d):
        return {f: f.read_bytes() for f in d.rglob("*") if f.is_file()}

    seed(unrelated)
    if mode != "no-output":
        seed(target)
    old, other = snapshot(target), snapshot(unrelated)
    app.bind("gcp", outputs_dir=str(target) if absolute else "out", repo_root=code)

    def dispatch(*a, **kw):
        assert not snapshot(target)
        if mode == "success":
            write_rpc_result(target, "new")
        if mode == "fail":
            raise RuntimeError("job failed")

    if mode == "dry":
        assert work.remote() is None
        assert snapshot(target) == old
    else:
        with mock.patch.object(gcp, "run", side_effect=dispatch):
            if mode == "fail":
                with pytest.raises(RuntimeError, match="job failed"):
                    work.remote()
                assert read_receipt_metrics(target)["backend_state"] == "failed"
            else:
                assert work.remote() == ("new" if mode == "success" else None)
    assert snapshot(unrelated) == other


@pytest.mark.parametrize("bad", ["wrong-id", "wrong-label", "no-labels", "not-found", "unreadable"])
def test_attached_rechecks_identity_before_cleanup(tmp_path, bad):
    app, fn = job(tmp_path)
    info = {}

    def fake(cmd, **kw):
        if "create" in cmd:
            token = next(c for c in cmd if c.startswith("--labels=")).split("=")[-1]
            info.update(
                id="45",
                name=cmd[4],
                status="RUNNING",
                labels={"runplz": "1", "runplz-launch": token},
            )
        if "describe" in cmd:
            return info.copy()

    def after(*a, **kw):
        if bad == "wrong-id":
            info["id"] = "46"
        if bad == "wrong-label":
            info["labels"]["runplz-launch"] = "foreign"
        if bad == "no-labels":
            info["labels"] = None
        return SimpleNamespace(
            returncode=int(bad == "not-found"),
            stderr="was not found",
            stdout="?" if bad == "unreadable" else json.dumps(info),
        )

    with (
        mock.patch.object(gcp, "run_cli", side_effect=fake),
        mock.patch.object(gcp, "_config_ssh"),
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(sc, "wait_until_ssh_reachable"),
        mock.patch.object(sc, "dispatch_to_target"),
        mock.patch.object(gcp.subprocess, "run", side_effect=after),
        mock.patch.object(gcp, "apply_on_finish") as finish,
    ):
        gcp.run(app, fn, [], {})
        finish.assert_not_called()


@pytest.mark.parametrize("error", ["already exists", "timed out", "HTTP 503"])
def test_ambiguous_or_foreign_create_never_advances(tmp_path, error):
    app, fn = job(tmp_path, fallback_zones=["us-east1-c"])
    foreign = {"id": "10", "labels": {"runplz": "1"}, "name": "foreign"}
    with (
        mock.patch.object(
            gcp,
            "run_cli",
            side_effect=[provisioning.CloudCliError(error), foreign, foreign],
        ) as calls,
        mock.patch.object(gcp, "_config_ssh") as connect,
        mock.patch.object(gcp, "apply_on_finish") as cleanup,
        pytest.raises(provisioning.CloudCliError, match="ownership"),
    ):
        gcp.run(app, fn, [], {})
    assert [c.args[0][3] for c in calls.call_args_list] == ["create", "describe", "describe"]
    connect.assert_not_called()
    cleanup.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        "RESOURCE_EXHAUSTED",
        "quota stockout",
        "permission denied",
        "billing",
        "invalid argument",
        "Invalid value for field 'resource.machineType': 'wrong'. "
        "Machine type with name 'wrong' does not exist in zone 'us-east1-b'.",
        "  command: create --project=stockout\n  stderr: unknown failure",
    ],
)
def test_non_capacity_fail_closed(tmp_path, error):
    app, fn = job(tmp_path, fallback_zones=["us-east1-c"])
    with (
        mock.patch.object(gcp, "run_cli", side_effect=provisioning.CloudCliError(error)) as calls,
        pytest.raises(provisioning.CloudCliError),
    ):
        gcp.run(app, fn, [], {})
    verbs = [c.args[0][3] for c in calls.call_args_list]
    if error == "RESOURCE_EXHAUSTED" or "unknown failure" in error:
        assert verbs == ["create", "describe"]  # inconclusive create, cleanup only
    else:
        assert verbs == ["create"]


@pytest.mark.parametrize("missing_types", [False, True])
def test_zone_order_and_ownership(tmp_path, capsys, missing_types):
    app, fn = job(tmp_path, fallback_zones=["us-east1-c"], no_address=True, subnet="private")
    fn = fn.with_options(gpu=["L4", "T4"], min_cpu=4, min_memory=15)
    app.bind("gcp", worker_lifetime_seconds=1800)
    placements = fn.worker_plan()["placement"]
    assert [p["gpu"] for p in placements] == ["L4", "L4", "T4", "T4"]
    assert [(p["machine"], p["zone"]) for p in placements] == [
        (machine, "us-east1-" + zone)
        for machine in ("g2-standard-4", "n1-standard-4")
        for zone in "bc"
    ]
    created = []

    def run_cli(cmd, **kw):
        if "create" in cmd:
            created.append(cmd)
            if missing_types and len(created) == 2:
                raise provisioning.CloudCliError(
                    "ERROR: (gcloud.compute.instances.create) Could not fetch resource:\n"
                    " - Invalid value for field 'resource.machineType': "
                    "'zones/us-east1-c/machineTypes/g2-standard-4'. "
                    "Machine type with name 'g2-standard-4' does not exist in zone 'us-east1-c'."
                )
            if missing_types and len(created) == 3:
                raise provisioning.CloudCliError(
                    "Accelerator type 'nvidia-tesla-t4' does not exist in zone 'us-east1-b'."
                )
            if len(created) < 4:
                raise provisioning.CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
        if "describe" in cmd:
            assert "--zone=us-east1-c" in cmd
            token = next(t for t in created[-1] if t.startswith("--labels=")).split("=")[-1]
            return {"id": "44", "name": cmd[4], "labels": {"runplz": "1", "runplz-launch": token}}

    with (
        mock.patch.object(gcp, "run_cli", side_effect=run_cli),
        mock.patch.object(gcp, "resolve_private_ssh", return_value=("user@box", None)) as connect,
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(sc, "wait_until_ssh_reachable"),
        mock.patch.object(sc, "dispatch_to_target") as dispatch,
        mock.patch.object(gcp, "instance_state", return_value="RUNNING") as check,
        mock.patch.object(gcp, "apply_on_finish") as cleanup,
    ):
        fn.remote()
    assert len(created) == 4
    for p, cmd in zip(placements, created):
        assert {
            "--machine-type=" + p["machine"],
            "--zone=" + p["zone"],
            "--no-address",
            "--subnet=private",
            "--max-run-duration=1800s",
        } <= set(cmd)
    assert connect.call_args.args[0].zone == cleanup.call_args.args[0].zone == "us-east1-c"
    assert check.call_args.args[0]["instance_id"] == "44"
    assert dispatch.call_args.kwargs["manifest_extra"]["gcp"]["zone"] == "us-east1-c"
    app.gcp_config = replace(app.gcp_config, dry_run=True)
    capsys.readouterr()
    fn.remote()
    lines = [s for s in capsys.readouterr().out.splitlines() if "gcp: placement" in s]
    assert [s.split("gpu=")[1] for s in lines] == [
        f"{p['gpu']} zone={p['zone']}" for p in placements
    ]


@pytest.mark.parametrize(
    "zones", [["us-east1-b"], ["us-west1-c"], ["us-east1-c", "us-east1-c"], "us-east1-c"]
)
def test_invalid_zones(zones):
    with pytest.raises(ValueError):
        GcpConfig(project="p", zone="us-east1-b", fallback_zones=zones)


@pytest.mark.parametrize("mode", ["native", "docker"])
@pytest.mark.parametrize(
    "publication", ["published", "failed", "absent", "wrong-run", "partial", "broken", "discard"]
)
def test_delivery_guard_on_actual_shell(tmp_path, mode, publication):
    app, fn = job(tmp_path, detach=True, discard_outputs=publication == "discard")
    rr = replace(
        sc.make_remote_run_context(backend="gcp", target="box", function_name="t"), detached=True
    )
    hook = gcp.build_vm_self_finish_hook(app.gcp_config, "box", required_outputs=("data",))
    meta = tmp_path / rr.meta_rel
    meta.mkdir(parents=True)
    (tmp_path / rr.out_rel / "data.txt").write_text("only copy")
    receipt = {
        "schema_version": 2,
        "delivery_ok": publication != "failed",
        "run_id": "stale" if publication == "wrong-run" else rr.run_id,
        "attempt_id": "detached",
        "compute_status": "failed",
        "destinations": [
            {
                "name": "different" if publication == "partial" else "data",
                "required": True,
                "manifest_uri": "s3://example/manifest",
                "status": "failed" if publication == "failed" else "published",
            }
        ],
    }
    if publication not in ("absent", "discard"):
        (meta / "publication.json").write_text(
            "invalid" if publication == "broken" else json.dumps(receipt)
        )
    if mode == "native":
        cmd = sc._wrap_remote_command_for_logging("exit 17", rr, post_exit_hook=hook)
    else:
        (tmp_path / rr.run_root_rel / "image.id").write_text("sha256:" + "a" * 64)
        with mock.patch.object(sc, "launch_detached_and_wait") as launcher:
            sc.run_container_detached(
                target="box",
                container_name="probe",
                function=fn,
                rel_script="job.py",
                args=[],
                kwargs={},
                gpu_flag="",
                app_name=app.name,
                remote_run=rr,
                post_exit_hook=hook,
            )
        cmd = launcher.call_args.kwargs["wrapped_command"]
    # No provider or power CLI is executed. The same hooks run inside the
    # actual native EXIT trap and the Docker monitor after docker wait.
    shell = """
gcloud() { echo "$*" >> "$HOME/actions"; }
timeout() { shift; "$@"; }
sudo() { if [[ "$1" == cat ]]; then cat "$2"; elif [[ "$2" == wait ]]; then echo 17; fi; }
curl() { exit 98; }
sleep() { /bin/sleep 0.05; }
"""
    result = subprocess.run(
        ["bash", "-s"],
        input=shell + cmd,
        text=True,
        capture_output=True,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        timeout=6,
    )
    assert result.returncode == (17 if mode == "native" else 0), result.stderr
    events = (meta / "events.ndjson").read_text()
    if publication in ("published", "discard"):
        assert "instances delete box" in (tmp_path / "actions").read_text()
    else:
        assert "publication_unconfirmed" in runs._status_event_sections(events)["LAST_EVENT"]
        assert not (tmp_path / "actions").exists()
        assert (tmp_path / rr.out_rel / "data.txt").read_text() == "only copy"


@pytest.mark.parametrize("gpu", [None, "L4"])
@pytest.mark.parametrize(
    "detach,discard,expected",
    [(False, False, "DELETE"), (True, True, "DELETE"), (True, False, "STOP")],
)
def test_lifetime_plan_matches_command(tmp_path, gpu, detach, discard, expected):
    app, fn = job(tmp_path, detach=detach, discard_outputs=discard, max_runtime_seconds=3600)
    fn = fn.with_options(gpu=gpu)
    if detach and not discard:
        with pytest.raises(ValueError, match="discard_outputs"):
            fn.worker_plan("gcp")
        fn = fn.with_options(outputs=storage.output("gs://example/out"))
    cfg = app.gcp_config
    app.bind("gcp", worker_lifetime_seconds=1800)
    info = fn.worker_plan()
    assert info["lifetime"]["survives_launcher_loss"] is True
    assert info["lifetime"]["termination_action"] == expected
    cmd = gcp.build_create_command(
        cfg,
        fn,
        name="box",
        machine_type=info["placement"][0]["machine"],
        accelerator=None,
        detached=detach,
        worker_lifetime_seconds=1800,
    )
    assert "--max-run-duration=1800s" in cmd
    assert "--instance-termination-action=" + expected in cmd
    assert gcp.worker_deadline(cfg, True, 6000)[0] == 3600
    assert gcp.worker_deadline(cfg, False) == (None, None)


@pytest.mark.parametrize("value", [29, 120 * 86400 + 1, True, 1.5])
def test_reject_bad_worker_guarantees_before_billing(tmp_path, value):
    app, fn = job(tmp_path)
    with pytest.raises(ValueError, match="worker_lifetime"):
        app.bind("gcp", worker_lifetime_seconds=value)
    with pytest.raises(ValueError, match="cannot guarantee"):
        app.bind("local", worker_lifetime_seconds=45)
    with pytest.raises(ValueError, match="cannot guarantee"):
        fn.worker_plan("brev", worker_lifetime_seconds=45)
    app.gcp_config = replace(app.gcp_config, on_finish="leave")
    with pytest.raises(ValueError, match="leave"):
        app.bind("gcp", worker_lifetime_seconds=45)


@pytest.mark.parametrize("prefs", [["T4", "L4"], ["L4", "T4"]])
def test_per_device_preference_filters(tmp_path, prefs):
    app, fn = job(tmp_path)
    app.aws_config = AwsConfig(region="us-east-1", key_name="k")
    fn = fn.with_options(gpu=prefs, min_gpu_memory=24)
    assert gcp.resolve_shapes(app.gcp_config, fn) == [("g2-standard-4", None)]
    assert aws.resolve_instance_types(app.aws_config, fn) == ["g6.xlarge"]
    assert colab.gpu_flags_for(prefs, 24) == ["L4"]
    assert modal.gpu_for(fn) == ["L4"]
    assert slurm.resolve_gres(fn, SlurmConfig()) == "gpu:l4:1"
    with pytest.raises(ValueError, match="CPU-only"):
        fn.worker_plan("cloudflare")
    for backend in ("modal", "colab", "slurm", "brev", "ssh", "local", "aws", "gcp"):
        plan = fn.worker_plan(backend)
        assert "T4" in plan["excluded_gpus"]
        assert plan["lifetime"]["worker_lifetime_seconds"] is None
    with (
        mock.patch.object(
            gcp, "run_cli", side_effect=provisioning.CloudCliError("ZONE_RESOURCE_POOL_EXHAUSTED")
        ) as calls,
        pytest.raises(provisioning.CloudCliError),
    ):
        gcp.run(app, fn, [], {})
    assert calls.call_count == 1
    assert "--machine-type=g2-standard-4" in calls.call_args.args[0]


@pytest.mark.parametrize("gpu", ["T4", "T4:2", ["T4", "L4"]])
def test_no_eligible_gpu(tmp_path, gpu):
    app, fn = job(tmp_path)
    fn = fn.with_options(gpu=gpu, min_gpus=2, min_gpu_memory=30)
    with pytest.raises(provisioning.CloudCliError, match="min_gpu_memory"):
        gcp.resolve_shapes(app.gcp_config, fn)
    with pytest.raises(provisioning.CloudCliError, match="min_gpu_memory"):
        aws.resolve_instance_types(AwsConfig(region="us-east-1", key_name="x"), fn)
    with pytest.raises(ValueError):
        modal.gpu_for(fn)
    with pytest.raises(ValueError):
        colab.gpu_flags_for(gpu, 30)
    with pytest.raises(ValueError):
        brev._pick_instance_types(fn, n=2)


def test_runtime_memory_probe(tmp_path):
    app, fn = job(tmp_path)
    fn = fn.with_options(min_gpu_memory=24, gpu="unlisted")
    app.bind("gcp")
    with mock.patch.object(gcp, "run") as dispatch, pytest.MonkeyPatch.context() as patch:
        fn.remote()
        env = dispatch.call_args.args[1].env
        patch.setenv("RUNPLZ_MIN_GPU_MEMORY_GB", env["RUNPLZ_MIN_GPU_MEMORY_GB"])
        patch.setenv("RUNPLZ_MIN_GPUS", "2")
        with (
            mock.patch.object(
                bootstrap.subprocess, "run", return_value=SimpleNamespace(stdout="24576\n16384\n")
            ),
            pytest.raises(RuntimeError, match="per GPU"),
        ):
            bootstrap.main()
    with (
        mock.patch.object(bootstrap.subprocess, "run", side_effect=OSError),
        pytest.raises(RuntimeError, match="Cannot verify"),
    ):
        bootstrap._verify_gpu_memory(24, 1)
    with mock.patch.object(
        bootstrap.subprocess, "run", return_value=SimpleNamespace(stdout="23034\n23034\n")
    ):
        bootstrap._verify_gpu_memory(24, 2)


@pytest.mark.parametrize("cap,expected", [(1, ["l1"]), (2, ["l1", "t1"]), (3, ["l1", "l2", "t1"])])
def test_brev_final_types(cap, expected, tmp_path):
    _, fn = job(tmp_path)
    fn = fn.with_options(gpu=["A100", "L4", "T4"])
    creates = []

    def fake(cmd, **kw):
        if "search" in cmd:
            tier = cmd[cmd.index("--gpu-name") + 1]
            names = {"A100": [], "L4": ["l1", "l1", "l2", "l3"], "T4": ["t1", "t2", "t3"]}[tier]
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    [{"type": v, "hourly_price": i + 1} for i, v in enumerate(names)]
                ),
            )
        creates.append(cmd)
        return SimpleNamespace(returncode=0)

    with (
        mock.patch.object(brev, "_brev_capture", side_effect=fake),
        mock.patch.object(brev, "_verify_post_action_state"),
    ):
        brev._create_instance(
            "x", cfg=BrevConfig(instance_type_fallback_count=cap), function=fn, image=fn.image
        )
        brev._create_instance(
            "x", cfg=BrevConfig(instance_type="pinned"), function=fn, image=fn.image
        )
    assert [[cmd[i + 1] for i, w in enumerate(cmd) if w == "--type"] for cmd in creates] == [
        expected,
        ["pinned"],
    ]


def test_t4_catalog_and_pins(tmp_path):
    app, fn = job(tmp_path)
    cfg = app.gcp_config
    for cpus, ram, expected in [(1, 3, 1), (2, 7.5, 2), (4, 15, 4), (4, 15.1, 8)]:
        item = fn.with_options(min_cpu=cpus, min_memory=ram, gpu="T4")
        assert gcp.resolve_shape(cfg, item) == (
            f"n1-standard-{expected}",
            "type=nvidia-tesla-t4,count=1",
        )
    assert gcp.resolve_shape(cfg, fn.with_options(gpu="T4", min_gpus=2))[0] == "n1-standard-8"
    high = fn.with_options(gpu=["L4", "T4"], min_gpu_memory=24)
    with pytest.raises(provisioning.CloudCliError, match="Pinned"):
        gcp.resolve_shape(
            replace(cfg, machine_type="n1-standard-4", accelerator="nvidia-tesla-t4"), high
        )
    with pytest.raises(provisioning.CloudCliError, match="Pinned"):
        aws.resolve_instance_type(
            AwsConfig(instance_type="g4dn.xlarge", region="us-east-1", key_name="k"), high
        )
    assert provisioning.gpu_vram_gb("A100-40GB:2") == 40
    assert provisioning.eligible_gpus(["A100-40GB", "A100", "T4"], 80) == ["A100"]
    assert provisioning.resolve_gpu_in_table("H100-80GB", provisioning.GCP_GPUS, 80) == "H100"


@pytest.mark.parametrize(
    "override,expected", [(None, "gpu:l4:1"), ("gpu:custom:1", "gpu:custom:1")]
)
def test_one_slurm_request_with_diagnostic(tmp_path, capsys, override, expected):
    _, fn = job(tmp_path)
    fn = fn.with_options(gpu=["L4", "T4"])
    script = slurm.render_sbatch_script(
        job_name="probe",
        run_dir="/d",
        repo_dir="/d/r",
        out_dir="/d/o",
        log_path="/d/l",
        script_rel="job.py",
        function=fn,
        config=SlurmConfig(gres=override),
        env={},
    )
    assert script.count("#SBATCH --gres=") == 1
    assert "#SBATCH --gres=" + expected in script
    message = capsys.readouterr().err
    assert "fallback unsupported" in message and expected in message


def test_offline_plan_cli(tmp_path, capsys):
    script = tmp_path / "work.py"
    script.write_text("""from runplz import App, GcpConfig, Image
app=App("plan",gcp_config=GcpConfig(project="p",zone="us-east1-b",fallback_zones=["us-east1-c"]))
@app.function(image=Image.from_registry("python"),gpu=["L4","T4"],min_gpu_memory=24)
def run():
    pass
""")
    args = ["plan", "gcp", str(script), "--json", "--worker-lifetime-seconds", "300"]
    assert cli.main([*args, "--detach"]) == 2
    assert "discard_outputs" in json.loads(capsys.readouterr().out)["worker"]["error"]
    assert cli.main(args) == 0
    worker = json.loads(capsys.readouterr().out)["worker"]
    assert worker["lifetime"]["worker_lifetime_seconds"] == 300
    assert worker["excluded_gpus"] == {"T4": "below per-device memory minimum"}
    assert [p["zone"] for p in worker["placement"]] == ["us-east1-b", "us-east1-c"]
    args[1] = "modal"
    assert cli.main(args) == 2
    assert "cannot guarantee" in json.loads(capsys.readouterr().out)["worker"]["error"]
    assert cli.main(["plan", "gcp", str(script)]) == 0
    assert "Compute Engine" not in capsys.readouterr().out


def test_missing_configuration_and_runtime_scope(tmp_path):
    app, fn = job(tmp_path, max_runtime_seconds=300)
    assert fn.worker_plan("gcp")["lifetime"]["enforcer"] == "launcher"
    assert fn.worker_plan("aws")["lifetime"]["survives_launcher_loss"] is None
    app.gcp_config = None
    assert fn.worker_plan("gcp")["placement"].startswith("unknown")
    with pytest.raises(ValueError, match="GcpConfig"):
        fn.worker_plan("gcp", worker_lifetime_seconds=60)
    with pytest.raises(ValueError, match="detached"):
        fn.worker_plan("local", detach=True)


def test_brev_duplicate_rows_and_unavailable_models(tmp_path):
    _, fn = job(tmp_path)
    fn = fn.with_options(gpu=["A100", "L4", "T4"])

    def search(cmd, **kw):
        model = cmd[cmd.index("--gpu-name") + 1]
        names = {"A100": [], "L4": ["shared", "other"], "T4": ["shared", "shared", "last"]}[model]
        return SimpleNamespace(returncode=0, stdout=json.dumps([{"type": n} for n in names]))

    with mock.patch.object(brev, "_brev_capture", side_effect=search):
        assert brev._pick_instance_types(fn, n=2) == ["shared", "last"]


@pytest.mark.parametrize("outcome", ["normal", "cancel", "detached", "lost-response"])
def test_gce_deadline_and_selected_zone_survive_handoff(tmp_path, sandbox_bin, outcome):
    import fake_cloud

    fake_cloud.install_unreachable_ssh(sandbox_bin)
    detached = outcome in ("detached", "lost-response")
    log = fake_cloud.install(
        sandbox_bin,
        name="gcloud",
        fail_times={"compute/instances/create": 1},
        fail_message="ZONE_RESOURCE_POOL_EXHAUSTED",
    )
    app, fn = job(tmp_path, detach=detached, fallback_zones=("us-east1-c",), no_address=True)
    fn = fn.with_options(outputs=storage.output("gs://example/out"))
    app.bind("gcp", worker_lifetime_seconds=300)
    with (
        mock.patch.object(gcp, "ensure_worker_dns", return_value="ok"),
        mock.patch.object(sc, "wait_until_ssh_reachable"),
        mock.patch.object(sc, "dispatch_to_target") as dispatch,
    ):
        if outcome == "cancel":
            dispatch.side_effect = KeyboardInterrupt()
            with pytest.raises(KeyboardInterrupt):
                fn.remote()
        elif outcome == "lost-response":
            dispatch.side_effect = sc._UnconfirmedLaunch("indeterminate")
            with pytest.raises(sc._UnconfirmedLaunch):
                fn.remote()
        else:
            fn.remote()
    opts = dispatch.call_args.kwargs
    assert "--zone=us-east1-c" in opts["ssh_opts"].proxy_command
    meta = opts["manifest_extra"]["gcp"]
    assert meta["zone"] == "us-east1-c" and meta["instance_id"].isdigit()
    assert meta["worker_lifetime_seconds"] == 300
    command = fake_cloud.calls_matching(log, "create")[-1]
    assert "--max-run-duration=300s" in command
    if detached:
        assert "--instance-termination-action=STOP" in command
        assert not fake_cloud.calls_matching(log, "delete")
        assert "--zone=us-east1-c" in opts["post_exit_hook"]
        assert "publication_unconfirmed" in opts["post_exit_hook"]
    else:
        assert "--instance-termination-action=DELETE" in command
        assert opts["post_exit_hook"] is None
        (delete,) = fake_cloud.calls_matching(log, "delete")
        assert meta["instance"] in delete and "--zone=us-east1-c" in delete
