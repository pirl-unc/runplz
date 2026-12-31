"""Local backend: docker build + docker run.

Auto-detects NVIDIA runtime via `docker info`; passes `--gpus all` when
available, omits otherwise. The training library handles CPU/MPS/CUDA
selection on its own.

Accepts both `Image.from_dockerfile(...)` (build from a user Dockerfile)
and `Image.from_registry(...).apt_install/pip_install/...` (synthesize
a Dockerfile on the fly, build from repo root as context).
"""

# `run` and `list_jobs` are the driver contract the registry calls; the
# rest is this driver's own testable surface.
__all__ = [
    "run",
    "prepare_fanout",
    "list_jobs",
    "IMAGE_TAG_DEFAULT",
]


import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

from runplz import monitor, output_paths
from runplz.backends import docker
from runplz.backends.listing import JobRecord
from runplz.errors import on_completion
from runplz.storage.runtime import (
    build_bootstrap_env,
    function_local_nvme_gb,
    function_outputs,
    function_volumes,
    resolve_dispatch_secrets,
)

IMAGE_TAG_DEFAULT = "runplz-local"
_BUILD_LOCKS_GUARD = threading.Lock()
_BUILD_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _build_lock_for(repo: Path, tag: str) -> threading.Lock:
    key = (str(repo.resolve()), tag)
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[key] = lock
        return lock


def prepare_fanout(
    app,
    function,
    *,
    image_tag: str = IMAGE_TAG_DEFAULT,
    build: bool = True,
    **_,
) -> dict:
    """Build or verify the local Docker image once before concurrent `.map()` fan-out (#258)."""
    repo = app.require_repo_root(context="local.prepare_fanout()")
    image = (
        _build_image(function.image, repo, image_tag) if build else _print_reused_image(image_tag)
    )
    return {"build": False, "image_tag": image, "_skip_reuse_notice": True}


def run(
    app,
    function,
    args,
    kwargs,
    *,
    image_tag: str = IMAGE_TAG_DEFAULT,
    build: bool = True,
    outputs_dir: str = "out",
    _skip_reuse_notice: bool = False,
):
    repo = app.require_repo_root(context="local.run()")
    _, secret_env = resolve_dispatch_secrets(function, args=args, kwargs=kwargs)

    host_out = (repo / outputs_dir).resolve()
    host_out.mkdir(parents=True, exist_ok=True)

    if build:
        image_tag = _build_image(function.image, repo, image_tag)
    elif not _skip_reuse_notice:
        image_tag = _print_reused_image(image_tag)

    script_in_container = _container_path_for(function.module_file, repo)

    raw_volumes = function_volumes(function)
    from runplz.storage.volumes import (
        publish_volumes_after_run,
        resolve_volumes,
        stage_volumes_for_run,
    )

    resolved_volumes = resolve_volumes("local", raw_volumes, fn_name=function.name)
    out_mounted_explicitly = any(rv.target == "/out" for rv in resolved_volumes)
    workspace_mounted_explicitly = any(rv.target == "/workspace" for rv in resolved_volumes)
    outputs = function_outputs(function)
    if outputs and out_mounted_explicitly:
        raise ValueError(
            "Local publication needs a private /out. Mount the volume at another path."
        )
    stage_ctx = stage_volumes_for_run(resolved_volumes) if resolved_volumes else None
    run_id = (
        stage_ctx.run_id if stage_ctx is not None else (uuid.uuid4().hex[:12] if outputs else None)
    )
    scratch_host = (
        tempfile.mkdtemp(prefix="runplz-scratch-")
        if function_local_nvme_gb(function) is not None
        else None
    )
    container_env = build_bootstrap_env(
        script_path=script_in_container,
        function_name=function.name,
        args=args,
        kwargs=kwargs,
        out_path="/out",
        preconditions=getattr(function, "preconditions", None),
        user_env=function.env,
        run_id=run_id,
        outputs=outputs,
        scratch_path="/scratch" if scratch_host is not None else None,
        storage_schemes=[rv.source.scheme for rv in resolved_volumes],
    )

    container_suffix = uuid.uuid4().hex[:8]
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        f"runplz-{app.name}-{function.name}-{container_suffix}",
        *docker.label_args(app.name, function.name),
    ]
    if function.image.dockerfile is None and not workspace_mounted_explicitly:
        cmd += ["-v", f"{repo}:/workspace"]
    # The publisher inventories all of /out. A collection directory can also
    # contain previous runs, other jobs and their receipts.
    mount = Path(tempfile.mkdtemp(dir=host_out, prefix=".attempt-")) if outputs else host_out
    if not out_mounted_explicitly:
        # The launcher must be able to traverse and move worker metadata even
        # when a root container uses umask 077.
        (mount / ".runplz").mkdir(exist_ok=True)
        cmd += ["-v", f"{mount}:/out"]
    if scratch_host is not None:
        cmd += ["-v", f"{scratch_host}:/scratch:rw"]
    if stage_ctx is not None:
        for host_path, target_path, access in stage_ctx.bind_mounts:
            mode_flag = "ro" if access == "ro" else "rw"
            cmd += ["-v", f"{host_path}:{target_path}:{mode_flag}"]
    cmd += ["-w", "/workspace"]
    for k, v in container_env.items():
        cmd += ["-e", f"{k}={v}"]
    # Pass secret key names ONLY (never values in argv/logs); Docker inherits from child env.
    for sk in secret_env:
        cmd += ["-e", sk]
    if _nvidia_available():
        cmd += ["--gpus", "all"]
    cmd += [image_tag, "python", "-m", "runplz._bootstrap"]

    _print_cmd(cmd)
    run_env = {**os.environ, **secret_env} if secret_env else None

    def collect(error):
        try:
            if error is None and stage_ctx is not None and stage_ctx.publish_targets:
                publish_volumes_after_run(stage_ctx)
        finally:
            if stage_ctx is not None:
                stage_ctx.cleanup()
            if scratch_host is not None:
                shutil.rmtree(scratch_host, ignore_errors=True)
            if mount != host_out:
                output_paths.collect_attempt(mount, host_out)

    with on_completion(collect):
        try:
            monitor.event("running")
            subprocess.run(cmd, check=True, env=run_env)
        except subprocess.CalledProcessError as exc:
            if exc.returncode in (137, 124):
                from runplz.errors import classify_failure

                raise classify_failure(
                    f"Local Docker run for {function.name!r} exited with code {exc.returncode}.",
                    exit_code=exc.returncode,
                    backend="local",
                ) from exc
            raise


def _image_id(value: str) -> str:
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", value):
        raise ValueError("Docker did not return an immutable image ID.")
    return value


def _build_image(image, repo: Path, tag: str) -> str:
    """Keep the user-facing tag, but run exactly the image produced by this build."""
    with _build_lock_for(repo, tag), tempfile.TemporaryDirectory() as tmp:
        iid = Path(tmp) / "image.id"
        if image.dockerfile is not None:
            df, ctx = image.resolve(repo)
            cmd = ["docker", "build", "-f", str(df)]
            dockerfile = None
        else:
            ctx = repo
            cmd = ["docker", "build", "-f", "-"]
            dockerfile = image.render_dockerfile()
        cmd += ["--iidfile", str(iid), "-t", tag, str(ctx)]
        _print_cmd(cmd)
        if dockerfile is None:
            subprocess.run(cmd, check=True)
        else:
            subprocess.run(cmd, check=True, input=dockerfile, text=True)
        return _image_id(iid.read_text().strip())


def _nvidia_available() -> bool:
    r = subprocess.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0 and "nvidia" in r.stdout


def _container_path_for(host_path: str, repo: Path) -> str:
    # Assumes the image bakes the repo at /workspace.
    rel = Path(host_path).resolve().relative_to(repo)
    return str(Path("/workspace") / rel)


def _print_cmd(cmd):
    # flush=True matches the convention in brev/modal backends — lets
    # users tailing a log file see status prints land before subprocess
    # output.
    print("+ " + " ".join(cmd), flush=True)


def list_jobs() -> list[JobRecord]:
    """Return runplz jobs currently running under the local docker daemon.

    Filters on the ``runplz=1`` label so this never returns unrelated
    containers a user may have started by hand.

    A non-running Docker daemon is treated as "0 local jobs" (silent
    return), not an error: there cannot be running local containers if
    docker isn't running, and on dev machines docker is often off until
    explicitly needed. Other failures (docker-cli missing, permissions
    issues) still raise.
    """
    try:
        r = subprocess.run(
            ["docker", *docker.ps_args()],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        # No `docker` binary on PATH — treat the same as "no daemon": there
        # are no local runplz containers because there's no docker at all.
        return []
    if r.returncode != 0:
        if docker.looks_like_daemon_down((r.stderr or "") + (r.stdout or "")):
            return []
        raise RuntimeError(
            f"`docker ps` failed (rc={r.returncode}). stderr: {(r.stderr or '').strip()[:300]}"
        )
    return docker.parse_ps_rows(r.stdout, backend="local")


def _print_reused_image(tag: str) -> str:
    """Resolve an explicitly reused tag once, before launching any containers."""
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}} {{.Created}}", tag],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"Cannot reuse image {tag!r}: not found locally. {result.stderr.strip()}")
    identity, _, created = result.stdout.strip().partition(" ")
    image_id = _image_id(identity)
    print(f"+ build=False: reusing image {tag!r} ({image_id}, created {created})", flush=True)
    return image_id
