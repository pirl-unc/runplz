"""Google Colab backend.

Shells out to the official `colab` CLI (`google-colab-cli`) to provision an
ephemeral Google Colab runtime (CPU, GPU: T4/L4/G4/A100/H100, or TPU:
v5e1/v6e1), upload the repository archive, apply declared `Image` layer ops
inline, invoke the runplz bootstrap module, download `/content/out` (including
partial outputs on failure), and release the VM on exit.

Colab sessions are Google-managed Linux VMs without nested Docker, so
`Image.from_dockerfile(...)` is rejected upfront and `Image.from_registry(...)`
ops (`apt_install`, `pip_install`, `pip_install_local_dir`, `run_commands`)
execute directly on the VM.

Authentication is owned by `google-colab-cli` (`--auth=oauth2` or
`--auth=adc`). runplz never stores or touches Google credentials.
"""

__all__ = [
    "run",
    "list_jobs",
    "poll_status",
    "status",
    "tail",
    "kill",
    "collect",
    "build_colab_mount_specs",
    "gpu_flag_for",
    "gpu_flags_for",
    "resolve_resources",
    "gpu_memory_gb",
    "SESSION_PREFIX",
    "REMOTE_WORKSPACE",
    "REMOTE_OUT",
]

import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Sequence

from runplz import monitor, receipts
from runplz.backends.listing import JobRecord
from runplz.backends.registry import resolve_detach
from runplz.backends.status import BackendStatus
from runplz.excludes import DEFAULT_TRANSFER_EXCLUDES

SESSION_PREFIX = "runplz-"
REMOTE_WORKSPACE = "/content/workspace"
REMOTE_OUT = "/content/out"
_REMOTE_REPO_TAR = "/content/runplz-repo.tar.gz"
_REMOTE_OUT_TAR = "/content/runplz-out.tar.gz"
_REMOTE_OUT_SNAPSHOT_TAR = "/content/runplz-out-snapshot.tar.gz"
_REMOTE_RESULT_JSON = "/content/runplz-result.json"
_REMOTE_WORKER_PY = "/content/runplz-worker.py"
_REMOTE_JOB_LOG = "/content/runplz-job.log"
_REMOTE_TAIL_OFFSET = "/content/runplz-tail.offset"
_REMOTE_WORKER_PID = "/content/runplz-worker.pid"
_REMOTE_DONE_FLAG = "/content/runplz-done"

# Colab accepts a single GPU per session from this exact set. Unrecognized
# names silently fall back to A100 inside colab-cli, so we validate upfront.
_COLAB_GPU_ALIASES = {
    "t4": "T4",
    "l4": "L4",
    "g4": "G4",
    "g4-96gb": "G4",
    "rtx-pro-6000": "G4",
    "a100": "A100",
    "a100-40gb": "A100",
    "a100-80gb": "A100",
    "h100": "H100",
    "h100!": "H100",
    "h100-80gb": "H100",
}

_COLAB_VRAM_LADDER = (
    (16, "T4"),
    (24, "L4"),
    (40, "A100"),
    (80, "H100"),
    (96, "G4"),
)
_COLAB_VRAM_BY_MODEL = {model: vram for vram, model in _COLAB_VRAM_LADDER}

# Single-shape / high-RAM-only accelerators reject `shape=hm` with HTTP 400 on
# `/tun/m/assign` (G4, H100) or emit a warning (L4); omit `--high-mem` even when
# `high_mem=True` or `min_memory > 12`.
_HIGH_MEM_ONLY_ACCELERATORS = frozenset({"L4", "G4", "H100"})

_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s+\|\s+"
    r"Hardware:\s+(?P<hardware>[^|]+?)\s+\|\s+"
    r"Shape:\s+(?P<shape>[^|]+?)\s+\|\s+"
    r"Variant:\s+(?P<variant>[^|]+?)(?:\s+\|\s+Status:\s+(?P<status>.+))?$"
)

_WORKER_TEMPLATE = '''\
"""Generated detached Google Colab worker for runplz. Do not edit."""

import fnmatch
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

_WORKSPACE = {workspace!r}
_OUT_DIR = {out_dir!r}
_REPO_TAR = {repo_tar!r}
_OUT_TAR = {out_tar!r}
_RESULT_JSON = {result_json!r}
_DONE_FLAG = {done_flag!r}
_JOB_LOG = os.path.join(os.path.dirname(_RESULT_JSON), "runplz-job.log")
_SECRETS_JSON = os.path.join(os.path.dirname(_RESULT_JSON), "runplz-secrets.json")
_IMAGE_OPS = {image_ops!r}
_CONTAINER_ENV = {container_env!r}
_PRECONDITIONS = {preconditions!r}
_TIMEOUT = {timeout!r}
_MOUNT_SPECS = []
_SYNC_SNAPSHOT_INTERVAL = 0
_SYNC_SNAPSHOT_PATTERNS = ()
_OUT_SNAPSHOT_TAR = os.path.join(os.path.dirname(_OUT_TAR), "runplz-out-snapshot.tar.gz")
_TERM_GRACE_S = max(
    0.0,
    float(
        _CONTAINER_ENV.get(
            "RUNPLZ_TERM_GRACE_SECONDS",
            os.environ.get("RUNPLZ_TERM_GRACE_SECONDS", "15"),
        )
    ),
)


def _pack_out_dir(out_dir: str, out_tar_tmp: str, patterns: tuple = ()) -> None:
    """Archive out_dir while dereferencing valid symlinks and skipping broken/cyclic ones."""
    visited_dirs = set()
    root_st = os.stat(out_dir)
    visited_dirs.add((root_st.st_dev, root_st.st_ino))

    def _matches(rel: str, name: str) -> bool:
        if not patterns:
            return True
        clean = rel.lstrip("./")
        return any(fnmatch.fnmatch(clean, p) or fnmatch.fnmatch(name, p) for p in patterns)

    def _walk(tar: tarfile.TarFile, cur_dir: str, rel_prefix: str) -> None:
        for entry in sorted(os.scandir(cur_dir), key=lambda e: e.name):
            rel = f"{{rel_prefix}}/{{entry.name}}" if rel_prefix else entry.name
            if not os.path.exists(entry.path):
                print(
                    f"[runplz] warning: skipping dangling symlink in outputs: {{rel}}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            try:
                st = os.stat(entry.path)
            except OSError as exc:
                print(
                    f"[runplz] warning: skipping unreadable output {{rel}}: {{exc}}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if os.path.isdir(entry.path):
                key = (st.st_dev, st.st_ino)
                if key in visited_dirs:
                    print(
                        f"[runplz] warning: skipping cyclic directory symlink in outputs: {{rel}}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                visited_dirs.add(key)
                if not patterns:
                    tar.add(entry.path, arcname=rel, recursive=False)
                _walk(tar, entry.path, rel)
            elif _matches(rel, entry.name):
                tar.add(entry.path, arcname=rel, recursive=False)

    with tarfile.open(out_tar_tmp, "w:gz", dereference=True) as tar:
        if _CONTAINER_ENV.get("RUNPLZ_OUTPUTS"):
            meta_dir = os.path.join(out_dir, ".runplz")
            if os.path.isdir(meta_dir):
                tar.add(meta_dir, arcname=".runplz", recursive=False)
                _walk(tar, meta_dir, ".runplz")
            job_log_copy = os.path.join(out_dir, "runplz-job.log")
            if os.path.isfile(job_log_copy):
                tar.add(job_log_copy, arcname="runplz-job.log", recursive=False)
        else:
            _walk(tar, out_dir, ".")


def _safe_extract(tar_path: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    base = Path(dest).resolve()
    with tarfile.open(tar_path, "r:gz") as tar:
        members = []
        for member in tar.getmembers():
            target = (base / member.name).resolve()
            target.relative_to(base)
            if member.issym() or member.islnk():
                raise RuntimeError(f"Refusing link member {{member.name!r}}")
            members.append(member)
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:
            tar.extractall(dest, members=members)


def _stream(cmd, *, shell: bool = False, cwd=None, env=None, timeout=None) -> int:
    proc = subprocess.Popen(
        cmd,
        shell=shell,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdout is not None

    def _pump() -> None:
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
        except ValueError:
            pass

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if _TERM_GRACE_S > 0:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                proc.terminate()
            try:
                proc.wait(timeout=_TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                proc.kill()
            proc.wait()
        reader.join(timeout=2.0)
        if not reader.is_alive():
            proc.stdout.close()
        raise
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()
        proc.wait()
        reader.join(timeout=2.0)
        if not reader.is_alive():
            proc.stdout.close()
        raise
    reader.join(timeout=5.0)
    if not reader.is_alive():
        proc.stdout.close()
    return rc


def _stream_check(cmd, *, shell: bool = False, cwd=None, env=None) -> None:
    rc = _stream(cmd, shell=shell, cwd=cwd, env=env)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _apt_pkg_installed(pkg: str) -> bool:
    name = pkg.split("=", 1)[0].strip()
    if not name:
        return True
    try:
        res = subprocess.run(
            ["dpkg", "-s", name],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return res.returncode == 0 and "Status: install ok installed" in res.stdout


def _apt_install(pkgs: list, *, no_install_recommends: bool = True) -> None:
    missing = [p for p in pkgs if not _apt_pkg_installed(p)]
    if not missing:
        print(
            f"[runplz] apt packages already installed; skipping apt-get: {{', '.join(pkgs)}}",
            flush=True,
        )
        return
    update_cmd = [
        "apt-get",
        "update",
        "-qq",
        "-o",
        "Acquire::Retries=3",
        "--allow-releaseinfo-change",
    ]
    install_cmd = ["apt-get", "install", "-y", "-qq", "-o", "Acquire::Retries=3"]
    if no_install_recommends:
        install_cmd.append("--no-install-recommends")
    install_cmd += missing
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        rc = _stream(update_cmd)
        failed_cmd = update_cmd
        if rc == 0:
            rc = _stream(install_cmd)
            failed_cmd = install_cmd
        if rc == 0:
            return
        if rc == 100 and attempt < max_attempts:
            wait_s = 2 * attempt
            print(
                f"[runplz] apt-get failed with exit code 100 "
                f"(attempt {{attempt}}/{{max_attempts}}); retrying in {{wait_s}}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)
            continue
        raise subprocess.CalledProcessError(rc, failed_cmd)


def _apply_image_ops() -> None:
    for op in _IMAGE_OPS:
        kind = op["kind"]
        args = op["args"]
        kw = op["kwargs"]
        if kind == "apt_install" and args:
            _apt_install(list(args), no_install_recommends=True)
        elif kind == "pip_install" and args:
            cmd = [sys.executable, "-m", "pip", "install", "-q"]
            if "index_url" in kw:
                cmd += ["--index-url", kw["index_url"]]
            cmd += list(args)
            _stream_check(cmd)
        elif kind == "pip_install_local_dir":
            rel = kw.get("path", ".")
            editable = kw.get("editable", "1") == "1"
            target = str((Path(_WORKSPACE) / rel).resolve())
            cmd = [sys.executable, "-m", "pip", "install", "-q"]
            if editable:
                cmd.append("-e")
            cmd.append(target)
            _stream_check(cmd)
        elif kind == "run" and args:
            for shell_cmd in args:
                _stream_check(shell_cmd, shell=True, cwd=_WORKSPACE)
    if importlib.util.find_spec("runplz") is None:
        _stream_check([sys.executable, "-m", "pip", "install", "-q", "runplz"])


def _check_preconditions() -> None:
    if not _PRECONDITIONS:
        return
    if "disk_free_gb" in _PRECONDITIONS:
        need = _PRECONDITIONS["disk_free_gb"]
        free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
        if free_gb < need:
            raise RuntimeError(f"Precondition disk_free_gb failed: {{free_gb:.1f}} < {{need}}")
    if "shm_gb" in _PRECONDITIONS and os.path.exists("/dev/shm"):
        shm_gb = shutil.disk_usage("/dev/shm").total / (1024 ** 3)
        if shm_gb < _PRECONDITIONS["shm_gb"]:
            raise RuntimeError(
                f"Precondition shm_gb failed: {{shm_gb:.1f}} < {{_PRECONDITIONS['shm_gb']}}"
            )
    if "gpu_count" in _PRECONDITIONS or "gpu_memory_gb" in _PRECONDITIONS:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        mems = [float(line.strip()) / 1024.0 for line in r.stdout.splitlines() if line.strip()]
        if "gpu_count" in _PRECONDITIONS and len(mems) < _PRECONDITIONS["gpu_count"]:
            raise RuntimeError(
                f"Precondition gpu_count failed: {{len(mems)}} < {{_PRECONDITIONS['gpu_count']}}"
            )
        if "gpu_memory_gb" in _PRECONDITIONS and (
            not mems or min(mems) < _PRECONDITIONS["gpu_memory_gb"]
        ):
            got = min(mems) if mems else 0.0
            need = _PRECONDITIONS["gpu_memory_gb"]
            raise RuntimeError(f"Precondition gpu_memory_gb failed: {{got:.1f}} < {{need}}")


def _setup_mounts(env: dict) -> list:
    if not _MOUNT_SPECS:
        return []
    active_fuse = []
    mounted_drives = set()
    for spec in _MOUNT_SPECS:
        kind = spec.get("kind")
        target = spec["target"]
        if kind == "drive":
            mp = spec.get("mount_point", "/content/drive")
            if mp not in mounted_drives:
                from google.colab import drive  # type: ignore[import-not-found]

                drive.mount(mp, force_remount=False)
                mounted_drives.add(mp)
            subpath = spec.get("subpath", "").lstrip("/")
            src = os.path.join(mp, subpath) if subpath else mp
            if os.path.abspath(target) != os.path.abspath(src):
                os.makedirs(os.path.dirname(target) or "/", exist_ok=True)
                if os.path.islink(target):
                    os.unlink(target)
                elif os.path.isdir(target) and not os.listdir(target):
                    os.rmdir(target)
                if not os.path.exists(target):
                    os.symlink(src, target)
            continue
        if kind == "fuse":
            os.makedirs(target, exist_ok=True)
            scheme = spec["scheme"]
            bucket = spec["bucket"]
            prefix = spec.get("prefix") or ""
            readonly = spec.get("access") == "ro"
            fmode = spec.get("fuse_mode", "auto")
            use_gcsfuse = scheme == "gs" and fmode in ("auto", "gcsfuse") and (
                shutil.which("gcsfuse") is not None or fmode == "gcsfuse"
            )
            if use_gcsfuse:
                if shutil.which("gcsfuse") is None:
                    raise RuntimeError(
                        "gcsfuse is not installed on the Colab VM; add .apt_install('gcsfuse') "
                        "or use ColabConfig(fuse_mode='rclone' | 'stage')."
                    )
                cmd = ["gcsfuse", "--implicit-dirs"]
                if prefix:
                    cmd += ["--only-dir", prefix]
                if readonly:
                    cmd += ["-o", "ro"]
                cmd += [bucket, target]
                subprocess.run(cmd, env=env, check=True)
                active_fuse.append(target)
                continue
            need_mount_pkgs = []
            if shutil.which("rclone") is None:
                need_mount_pkgs.append("rclone")
            if shutil.which("fusermount3") is None and shutil.which("fusermount") is None:
                need_mount_pkgs.append("fuse3")
            if need_mount_pkgs:
                _apt_install(need_mount_pkgs, no_install_recommends=False)
            r_env = dict(env)
            remote = "runplz"
            if scheme == "gs":
                r_env["RCLONE_CONFIG_RUNPLZ_TYPE"] = "google cloud storage"
                if spec.get("anonymous"):
                    r_env["RCLONE_CONFIG_RUNPLZ_ANONYMOUS"] = "true"
            else:
                r_env["RCLONE_CONFIG_RUNPLZ_TYPE"] = "s3"
                provider_label = {{
                    "r2": "Cloudflare",
                    "b2": "Other",
                    "s3": "AWS",
                }}.get(scheme, "Other")
                r_env["RCLONE_CONFIG_RUNPLZ_PROVIDER"] = provider_label
                if spec.get("region"):
                    r_env["RCLONE_CONFIG_RUNPLZ_REGION"] = spec["region"]
                if spec.get("endpoint"):
                    r_env["RCLONE_CONFIG_RUNPLZ_ENDPOINT"] = spec["endpoint"]
                if not spec.get("anonymous"):
                    cp = spec.get("credentials_env_prefix") or (
                        "R2_" if scheme == "r2" else ("B2_" if scheme == "b2" else "AWS_")
                    )
                    ak = env.get(f"{{cp}}ACCESS_KEY_ID") or env.get("AWS_ACCESS_KEY_ID") or ""
                    sk = (
                        env.get(f"{{cp}}SECRET_ACCESS_KEY")
                        or env.get("AWS_SECRET_ACCESS_KEY")
                        or ""
                    )
                    if ak and sk:
                        r_env["RCLONE_CONFIG_RUNPLZ_ENV_AUTH"] = "false"
                        r_env["RCLONE_CONFIG_RUNPLZ_ACCESS_KEY_ID"] = ak
                        r_env["RCLONE_CONFIG_RUNPLZ_SECRET_ACCESS_KEY"] = sk
            src_spec = f"{{remote}}:{{bucket}}/{{prefix}}" if prefix else f"{{remote}}:{{bucket}}"
            cmd = ["rclone", "mount", "--daemon", "--vfs-cache-mode", "writes"]
            if readonly:
                cmd.append("--read-only")
            cmd += [src_spec, target]
            subprocess.run(cmd, env=r_env, check=True)
            active_fuse.append(target)
    return active_fuse


def _teardown_mounts(active_fuse: list) -> None:
    for target in reversed(active_fuse):
        for umount in (["fusermount", "-uz", target], ["umount", "-l", target]):
            if shutil.which(umount[0]) is not None:
                subprocess.run(umount, check=False, capture_output=True)
                break


def _main() -> None:
    exit_code = 1
    error_msg = ""
    active_mounts = []
    snap_stop = threading.Event()
    snap_thread = None
    os.makedirs(_OUT_DIR, exist_ok=True)
    try:
        if os.path.exists(_WORKSPACE):
            shutil.rmtree(_WORKSPACE)
        _safe_extract(_REPO_TAR, _WORKSPACE)
        _apply_image_ops()
        _check_preconditions()
        env = os.environ.copy()
        env.update(_CONTAINER_ENV)
        if os.path.isfile(_SECRETS_JSON):
            try:
                with open(_SECRETS_JSON, "r", encoding="utf-8") as sf:
                    sec_map = json.load(sf)
                if isinstance(sec_map, dict):
                    for sk, sv in sec_map.items():
                        env[str(sk)] = str(sv)
            finally:
                try:
                    os.unlink(_SECRETS_JSON)
                except OSError:
                    pass
        env["PYTHONUNBUFFERED"] = "1"
        active_mounts = _setup_mounts(env)
        if _SYNC_SNAPSHOT_INTERVAL > 0:
            def _snapshot_loop() -> None:
                while not snap_stop.wait(_SYNC_SNAPSHOT_INTERVAL):
                    try:
                        snap_tmp = _OUT_SNAPSHOT_TAR + ".tmp"
                        _pack_out_dir(_OUT_DIR, snap_tmp, patterns=_SYNC_SNAPSHOT_PATTERNS)
                        os.replace(snap_tmp, _OUT_SNAPSHOT_TAR)
                    except Exception:
                        pass

            snap_thread = threading.Thread(target=_snapshot_loop, daemon=True)
            snap_thread.start()
        exit_code = _stream(
            [sys.executable, "-m", "runplz._bootstrap"],
            cwd=_WORKSPACE,
            env=env,
            timeout=_TIMEOUT,
        )
        if exit_code != 0:
            error_msg = f"bootstrap exited with code {{exit_code}}"
    except subprocess.TimeoutExpired:
        exit_code = 124
        error_msg = f"job timed out after {{_TIMEOUT}}s"
        print(f"[runplz] {{error_msg}}", file=sys.stderr, flush=True)
    except BaseException as exc:
        exit_code = 1
        error_msg = f"{{type(exc).__name__}}: {{exc}}"
        print(f"[runplz] {{error_msg}}", file=sys.stderr, flush=True)
    finally:
        snap_stop.set()
        if snap_thread is not None:
            snap_thread.join(timeout=2.0)
        _teardown_mounts(active_mounts)
        sys.stdout.flush()
        sys.stderr.flush()
        log_tail = ""
        try:
            if os.path.isfile(_JOB_LOG):
                shutil.copy2(_JOB_LOG, os.path.join(_OUT_DIR, "runplz-job.log"))
                if exit_code != 0:
                    with open(_JOB_LOG, "rb") as lf:
                        lf.seek(0, os.SEEK_END)
                        size = lf.tell()
                        lf.seek(max(0, size - 4096))
                        log_tail = lf.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        out_tar_tmp = _OUT_TAR + ".tmp"
        _pack_out_dir(_OUT_DIR, out_tar_tmp)
        os.replace(out_tar_tmp, _OUT_TAR)
        result_tmp = _RESULT_JSON + ".tmp"
        receipt_obj = {{"exit_code": exit_code, "error": error_msg}}
        if log_tail:
            receipt_obj["log_tail"] = log_tail
        with open(result_tmp, "w") as f:
            json.dump(receipt_obj, f)
        os.replace(result_tmp, _RESULT_JSON)
        with open(_DONE_FLAG, "w") as f:
            f.write("done\\n")


_main()
'''

_TAIL_SNIPPET = """\
def _pid_alive(pid_path: str) -> bool:
    if not os.path.exists(pid_path):
        return False
    try:
        pid = int(open(pid_path).read().strip())
        os.kill(pid, 0)
        return True
    except (ValueError, ProcessLookupError, OSError):
        return False


def _tail_until_done(log_path: str, offset_path: str, pid_path: str, done_path: str) -> None:
    offset = 0
    if os.path.exists(offset_path):
        try:
            offset = int(open(offset_path).read().strip())
        except ValueError:
            offset = 0
    while True:
        if os.path.exists(log_path):
            with open(log_path, "rb") as fh:
                fh.seek(offset)
                chunk = fh.read()
            if chunk:
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                offset += len(chunk)
                with open(offset_path, "w") as oh:
                    oh.write(str(offset))
                continue
        if os.path.exists(done_path):
            break
        if not _pid_alive(pid_path):
            time.sleep(0.5)
            if os.path.exists(log_path):
                with open(log_path, "rb") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                if chunk:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                    offset += len(chunk)
                    with open(offset_path, "w") as oh:
                        oh.write(str(offset))
            break
        time.sleep(1.0)
"""

_RUNNER_TEMPLATE = (
    '''\
"""Generated Google Colab launcher for runplz. Do not edit."""

import os
import subprocess
import sys
import time

_WORKER_PY = {worker_py!r}
_JOB_LOG = {job_log!r}
_TAIL_OFFSET = {tail_offset!r}
_WORKER_PID = {worker_pid!r}
_DONE_FLAG = {done_flag!r}
_WORKER_SRC = {worker_src!r}
_DETACH = False

'''
    + _TAIL_SNIPPET
    + """

def _launch() -> None:
    for p in (_DONE_FLAG, _TAIL_OFFSET, _WORKER_PID):
        if os.path.exists(p):
            os.remove(p)
    with open(_WORKER_PY, "w") as fh:
        fh.write(_WORKER_SRC)
    log_fh = open(_JOB_LOG, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-u", _WORKER_PY],
        start_new_session=True,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
    log_fh.close()
    with open(_WORKER_PID, "w") as ph:
        ph.write(str(proc.pid))
    if _DETACH:
        print("[runplz] colab runner started (detached)", flush=True)
        return
    print("[runplz] colab runner started", flush=True)
    _tail_until_done(_JOB_LOG, _TAIL_OFFSET, _WORKER_PID, _DONE_FLAG)


_launch()
"""
)

_ATTACH_TEMPLATE = (
    '''\
"""Generated Google Colab log-attach helper for runplz. Do not edit."""

import os
import sys
import time

_JOB_LOG = {job_log!r}
_TAIL_OFFSET = {tail_offset!r}
_WORKER_PID = {worker_pid!r}
_DONE_FLAG = {done_flag!r}

'''
    + _TAIL_SNIPPET
    + """

_tail_until_done(_JOB_LOG, _TAIL_OFFSET, _WORKER_PID, _DONE_FLAG)
"""
)


def gpu_memory_gb(label: str) -> int:
    """Return the per-device minimum guaranteed by a supported Colab flag."""
    return _COLAB_VRAM_BY_MODEL[_COLAB_GPU_ALIASES[label.lower()]]


def gpu_flags_for(
    gpu: Any,
    min_gpu_memory: Optional[float],
    min_gpus: int = 1,
) -> list[str]:
    """Translate ``(gpu, min_gpu_memory, min_gpus)`` into ordered ``colab --gpu`` flags (#272).

    Accepts a single GPU string or an ordered fallback list (e.g.
    ``["A100", "L4", "T4"]``). Returns ``[]`` for CPU runtimes. Raises
    ``ValueError`` on multi-GPU requests or unsupported GPU models.
    """
    if min_gpus > 1:
        raise ValueError(
            f"Google Colab supports at most 1 GPU per session (got min_gpus={min_gpus}). "
            "Use modal, brev, gcp, or aws for multi-GPU jobs."
        )
    if gpu is None and min_gpu_memory is None:
        return []
    if gpu is not None:
        raw_items = list(gpu) if isinstance(gpu, (list, tuple)) else [gpu]
        flags: list[str] = []
        for item in raw_items:
            key = str(item).strip().lower()
            mapped = _COLAB_GPU_ALIASES.get(key)
            if mapped is None:
                supported = ", ".join(sorted(set(_COLAB_GPU_ALIASES.values())))
                raise ValueError(
                    f"GPU {item!r} is not supported on Google Colab. "
                    f"Supported Colab GPUs: {supported}."
                )
            if min_gpu_memory and _COLAB_VRAM_BY_MODEL[mapped] < min_gpu_memory:
                continue
            if mapped not in flags:
                flags.append(mapped)
        if not flags:
            raise ValueError(
                f"No Colab GPU in {raw_items} meets min_gpu_memory={min_gpu_memory} GB per device"
            )
        return flags
    assert min_gpu_memory is not None
    for vram_gb, model in _COLAB_VRAM_LADDER:
        if min_gpu_memory <= vram_gb:
            return [model]
    raise ValueError(
        f"min_gpu_memory={min_gpu_memory!r} GB exceeds the largest Google Colab GPU "
        f"({_COLAB_VRAM_LADDER[-1][1]} = {_COLAB_VRAM_LADDER[-1][0]} GB)."
    )


def gpu_flag_for(
    gpu: Any,
    min_gpu_memory: Optional[float],
    min_gpus: int = 1,
) -> Optional[str]:
    """Translate (gpu, min_gpu_memory, min_gpus) into a `colab --gpu` flag.

    Returns None when neither `gpu` nor `min_gpu_memory` is set (CPU runtime).
    Raises ValueError on multi-GPU requests or unsupported GPU models so users
    never hit colab-cli's silent fallback to A100.
    """
    flags = gpu_flags_for(gpu, min_gpu_memory, min_gpus)
    return flags[0] if flags else None


def _colab_base_cmd(
    *,
    auth: str = "oauth2",
    session_config_path: Optional[str] = None,
    client_oauth_config: Optional[str] = None,
) -> list[str]:
    cmd = ["colab", f"--auth={auth}"]
    if session_config_path:
        cmd += ["--config", str(session_config_path)]
    if client_oauth_config:
        cmd += ["--client-oauth-config", str(client_oauth_config)]
    return cmd


def _ensure_colab_cli() -> None:
    if shutil.which("colab") is None:
        raise RuntimeError(
            "Google Colab backend requires `google-colab-cli` on PATH. "
            "Install with `pip install google-colab-cli` (or `uv tool install google-colab-cli`)."
        )


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return cleaned or "job"


def _session_name(app_name: str, fn_name: str) -> str:
    suffix = uuid.uuid4().hex[:6]
    return f"{SESSION_PREFIX}{_slug(app_name)}-{_slug(fn_name)}-{suffix}"


def _split_session_name(name: str) -> tuple[str, str]:
    if not name.startswith(SESSION_PREFIX):
        return ("", "")
    core = name[len(SESSION_PREFIX) :]
    parts = core.split("-")
    if len(parts) < 3:
        return ("", "")
    return ("-".join(parts[:-2]), parts[-2])


def list_jobs(
    *,
    auth: Optional[str] = None,
    config: Optional[str] = None,
) -> list[JobRecord]:
    """Return active Google Colab sessions created by runplz."""
    _ensure_colab_cli()
    resolved_auth = auth or "oauth2"
    if resolved_auth not in ("oauth2", "adc"):
        raise ValueError(f"colab auth must be 'oauth2' or 'adc'; got {resolved_auth!r}.")
    cmd = [*_colab_base_cmd(auth=resolved_auth, session_config_path=config), "sessions"]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip()[:300]
        raise RuntimeError(f"`colab sessions` failed (rc={r.returncode}): {detail}")
    return _parse_sessions_output(r.stdout)


def _parse_sessions_output(stdout: str) -> list[JobRecord]:
    jobs: list[JobRecord] = []
    for raw_line in stdout.splitlines():
        match = _SESSION_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        name = match.group("name").strip()
        if not name.startswith(SESSION_PREFIX):
            continue
        app_name, fn_name = _split_session_name(name)
        hardware = match.group("hardware").strip()
        shape = match.group("shape").strip()
        status = (match.group("status") or "").strip()
        state = f"{hardware}/{shape}" + (f" ({status})" if status else "")
        jobs.append(
            JobRecord(
                backend="colab",
                name=name,
                app=app_name,
                function=fn_name,
                started="",
                status=state,
            )
        )
    return jobs


_NOISE_EXCLUDES = (
    ".git",
    ".venv",
    "__pycache__",
    "*.egg-info",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
    "out",
)


def _is_excluded(rel_posix: str, name: str, extra_excludes: tuple[str, ...] = ()) -> bool:
    parts = Path(rel_posix).parts
    prefixes = tuple("/".join(parts[:i]) for i in range(1, len(parts) + 1))
    for pattern in (*_NOISE_EXCLUDES, *DEFAULT_TRANSFER_EXCLUDES, *extra_excludes):
        pat = pattern.rstrip("/")
        if (
            fnmatch.fnmatch(name, pat)
            or any(fnmatch.fnmatch(part, pat) for part in parts)
            or any(fnmatch.fnmatch(prefix, pat) for prefix in prefixes)
        ):
            return True
    return False


def _iter_repo_files(repo: Path) -> list[Path]:
    """List repo files honoring `.gitignore` when inside a git worktree."""
    if (repo / ".git").exists():
        r = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            capture_output=True,
        )
        if r.returncode == 0:
            files = []
            for raw in r.stdout.decode("utf-8", errors="ignore").split("\0"):
                if not raw:
                    continue
                fpath = repo / raw
                if fpath.is_file() and not fpath.is_symlink():
                    files.append(Path(raw))
            return sorted(files)
    collected: list[Path] = []
    for root, dirs, files in os.walk(repo):
        rel_root = Path(root).relative_to(repo)
        dirs[:] = sorted(
            d
            for d in dirs
            if not _is_excluded((rel_root / d).as_posix(), d) and not (Path(root) / d).is_symlink()
        )
        for fname in sorted(files):
            fpath = Path(root) / fname
            if not fpath.is_symlink():
                collected.append(rel_root / fname)
    return collected


def _pack_repo(
    repo: Path,
    tar_path: Path,
    *,
    extra_excludes: tuple[str, ...] = (),
    always_include: Optional[Path] = None,
) -> None:
    included: set[str] = set()
    with tarfile.open(tar_path, "w:gz") as tar:
        for rel in _iter_repo_files(repo):
            rel_posix = rel.as_posix()
            if _is_excluded(rel_posix, rel.name, extra_excludes):
                continue
            tar.add(repo / rel, arcname=rel_posix)
            included.add(rel_posix)
        if always_include is not None:
            rel_posix = always_include.as_posix()
            if rel_posix not in included and (repo / always_include).is_file():
                tar.add(repo / always_include, arcname=rel_posix)


def _extract_tar(tar_path: Path, dest: Path) -> None:
    with tarfile.open(tar_path, mode="r:gz") as tar:
        members = _validated_tar_members(tar, dest)
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:
            tar.extractall(dest, members=members)


def _validated_tar_members(tar: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    base = dest.resolve()
    safe_members = []
    for member in tar.getmembers():
        target = (base / member.name).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing to extract unsafe tar member {member.name!r} outside {dest}."
            ) from exc
        if member.issym() or member.islnk():
            raise RuntimeError(f"Refusing to extract tar link member {member.name!r}.")
        safe_members.append(member)
    return safe_members


_TRANSIENT_ATTEMPTS = 3
_TRANSIENT_BACKOFF_S = 2.0
_TRANSFER_ATTEMPTS = 6
_TRANSFER_BACKOFF_S = 5.0
_RUNNER_STARTED_SENTINEL = "[runplz] colab runner started"
_COLAB_AUTH_PROMPT_PATTERNS = (
    "To authorize colab-cli",
    "Enter the authorization code:",
)
_COLAB_HANG_PATTERNS = (
    "RuntimeError: Connection was lost.",
    *_COLAB_AUTH_PROMPT_PATTERNS,
)
_COLAB_HANG_GRACE_S = 5.0
_COLAB_AUTH_PROMPT_RC = 78


def _refresh_oauth_token(refresh_cmd: list[str]) -> bool:
    """Refresh cached OAuth2 credentials non-interactively via `colab usage` (#271)."""
    try:
        res = subprocess.run(
            refresh_cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    if any(pat in combined for pat in _COLAB_AUTH_PROMPT_PATTERNS):
        return False
    return res.returncode == 0


def _raise_auth_prompt_error() -> None:
    raise RuntimeError(
        "Colab CLI prompted for interactive OAuth authorization during a non-interactive "
        "runplz command. Refresh credentials with `colab --auth=oauth2 usage` (or switch "
        "to `ColabConfig(auth='adc')`) and retry."
    )


def _exec_colab_once(
    cmd: list[str],
    *,
    cmd_timeout: float,
    hang_grace_s: float = _COLAB_HANG_GRACE_S,
) -> tuple[int, bool]:
    """Run `colab exec`, streaming output live and reaping wedged CLI children.

    `google-colab-cli` 0.8.0 can print `RuntimeError: Connection was lost.` and
    fail to exit because a non-daemon WebSocket thread stays alive after an
    exception, or prompt interactively for OAuth re-authorization on reconnect
    (#271). Always run with `stdin=subprocess.DEVNULL` and watch the combined
    output stream so disconnected or prompting children are reaped promptly.

    Returns `(returncode, runner_started)`.
    """
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    stdout = proc.stdout
    started = False
    hang_seen_at: Optional[float] = None
    auth_prompt_seen = False

    def _pump() -> None:
        nonlocal started, hang_seen_at, auth_prompt_seen
        for line in stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if _RUNNER_STARTED_SENTINEL in line:
                started = True
            if any(pat in line for pat in _COLAB_AUTH_PROMPT_PATTERNS):
                auth_prompt_seen = True
            if hang_seen_at is None and any(pat in line for pat in _COLAB_HANG_PATTERNS):
                hang_seen_at = time.monotonic()

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + cmd_timeout
    rc: Optional[int] = None
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        now = time.monotonic()
        if auth_prompt_seen:
            print(
                "[runplz] colab CLI prompted for interactive OAuth authorization; "
                "aborting non-interactive command",
                file=sys.stderr,
                flush=True,
            )
            proc.kill()
            proc.wait()
            rc = _COLAB_AUTH_PROMPT_RC
            break
        if now >= deadline:
            print(
                f"[runplz] colab exec exceeded hard timeout ({cmd_timeout:.0f}s); terminating CLI",
                file=sys.stderr,
                flush=True,
            )
            proc.kill()
            proc.wait()
            rc = 124
            break
        if hang_seen_at is not None and (now - hang_seen_at) >= hang_grace_s:
            print(
                "[runplz] colab exec hung after WebSocket disconnect; reaping CLI process",
                file=sys.stderr,
                flush=True,
            )
            proc.kill()
            proc.wait()
            rc = 1
            break
        time.sleep(0.1)
    reader.join(timeout=2.0)
    if auth_prompt_seen and rc != 0:
        rc = _COLAB_AUTH_PROMPT_RC
    return rc, started


_MAX_RECONNECTS = 20
_RECONNECT_BACKOFF_S = 5.0
_OAUTH_REFRESH_AGE_S = 45 * 60.0


def _run_colab_exec(
    cmd: list[str],
    *,
    dry_run: bool,
    cmd_timeout: float,
    retries: int = _TRANSIENT_ATTEMPTS,
    hang_grace_s: float = _COLAB_HANG_GRACE_S,
    attach_cmd: Optional[list[str]] = None,
    max_reconnects: int = _MAX_RECONNECTS,
    refresh_cmd: Optional[list[str]] = None,
    oauth_refresh_age_s: float = _OAUTH_REFRESH_AGE_S,
) -> subprocess.CompletedProcess:
    print("+ " + " ".join(shlex.quote(part) for part in cmd), flush=True)
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    start_t = time.monotonic()
    last_refresh_at = start_t
    overall_deadline = start_t + cmd_timeout
    last_rc = 1
    started = False
    refreshed_initial = False
    for attempt in range(1, max(1, retries) + 1):
        remaining = max(1.0, overall_deadline - time.monotonic())
        rc, started = _exec_colab_once(cmd, cmd_timeout=remaining, hang_grace_s=hang_grace_s)
        last_rc = rc
        if rc == _COLAB_AUTH_PROMPT_RC and not started:
            if refresh_cmd is not None and not refreshed_initial and attempt < retries:
                refreshed_initial = True
                print(
                    "[runplz] colab CLI hit OAuth prompt; refreshing cached token "
                    "non-interactively...",
                    file=sys.stderr,
                    flush=True,
                )
                if _refresh_oauth_token(refresh_cmd):
                    last_refresh_at = time.monotonic()
                    continue
            _raise_auth_prompt_error()
        if rc == 0 or started or attempt >= retries:
            break
        wait_s = _TRANSIENT_BACKOFF_S * attempt
        print(
            f"[runplz] colab exec disconnected before runner started (rc={rc}); "
            f"retrying ({attempt}/{retries - 1}) in {wait_s:.0f}s...",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(wait_s)
    if last_rc != 0 and started and attach_cmd is not None:
        quick_fails = 0
        auth_prompt_fails = 0
        for reconn in range(1, max(1, max_reconnects) + 1):
            remaining = overall_deadline - time.monotonic()
            if remaining <= 0:
                last_rc = 124
                break
            wait_s = _RECONNECT_BACKOFF_S * min(reconn, 3)
            print(
                f"[runplz] colab WebSocket dropped mid-run (rc={last_rc}); "
                f"re-attaching to detached worker ({reconn}/{max_reconnects}) in {wait_s:.0f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)
            need_refresh = refresh_cmd is not None and (
                last_rc == _COLAB_AUTH_PROMPT_RC
                or (time.monotonic() - last_refresh_at) >= oauth_refresh_age_s
            )
            if need_refresh and refresh_cmd is not None:
                _refresh_oauth_token(refresh_cmd)
                last_refresh_at = time.monotonic()
            t0 = time.monotonic()
            rc, _ = _exec_colab_once(
                attach_cmd,
                cmd_timeout=max(1.0, overall_deadline - time.monotonic()),
                hang_grace_s=hang_grace_s,
            )
            last_rc = rc
            if rc == 0:
                break
            if rc == _COLAB_AUTH_PROMPT_RC:
                auth_prompt_fails += 1
                if auth_prompt_fails >= 2 or refresh_cmd is None:
                    _raise_auth_prompt_error()
                continue
            if (time.monotonic() - t0) < 15.0:
                quick_fails += 1
                if quick_fails >= 3:
                    break
            else:
                quick_fails = 0
    if last_rc != 0:
        raise subprocess.CalledProcessError(last_rc, cmd)
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


_COLAB_CAPACITY_RE = re.compile(
    r"(?<![0-9a-f])503(?![0-9a-f])|service unavailable|no backend|"
    r"cannot connect to gpu|unable to assign|cannot assign|resource exhausted|"
    r"not available|out of capacity",
    re.IGNORECASE,
)


def _is_colab_capacity_error(text: str) -> bool:
    return bool(text and _COLAB_CAPACITY_RE.search(text))


def _run_colab(
    cmd: list[str],
    *,
    dry_run: bool,
    check: bool = True,
    retries: int = 1,
    cmd_timeout: Optional[float] = 300.0,
    backoff_s: float = _TRANSIENT_BACKOFF_S,
    fail_fast_on_capacity: bool = False,
) -> subprocess.CompletedProcess:
    print("+ " + " ".join(shlex.quote(part) for part in cmd), flush=True)
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    last_result: Optional[subprocess.CompletedProcess] = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            if fail_fast_on_capacity:
                result = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=cmd_timeout,
                )
                if result.stdout:
                    sys.stdout.write(result.stdout)
                    sys.stdout.flush()
                if result.stderr:
                    sys.stderr.write(result.stderr)
                    sys.stderr.flush()
            else:
                result = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    timeout=cmd_timeout,
                )
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(cmd, 124, stdout="", stderr="timed out")
        last_result = result
        if result.returncode == 0 or attempt >= retries:
            break
        if fail_fast_on_capacity:
            combined = f"{result.stdout or ''}\n{result.stderr or ''}"
            if _is_colab_capacity_error(combined):
                print(
                    "[runplz] colab provisioning hit deterministic capacity exhaustion; "
                    "failing over immediately...",
                    file=sys.stderr,
                    flush=True,
                )
                break
        wait_s = backoff_s * attempt
        print(
            f"[runplz] colab command failed (rc={result.returncode}); "
            f"retrying ({attempt}/{retries - 1}) in {wait_s:.0f}s...",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(wait_s)
    assert last_result is not None
    if check and last_result.returncode != 0:
        raise subprocess.CalledProcessError(
            last_result.returncode,
            cmd,
            output=last_result.stdout,
            stderr=last_result.stderr,
        )
    return last_result


def resolve_resources(function, cfg) -> tuple[list[str], Optional[str], bool]:
    """Validate the image and return GPU choices, TPU type and high-memory mode."""
    if function.image.dockerfile is not None:
        raise ValueError(
            f"@app.function({function.name}): the Google Colab backend runs on Google-managed "
            "Linux VMs without nested Docker, so Image.from_dockerfile(...) is not supported. "
            "Use Image.from_registry(...) with .apt_install/.pip_install/.run_commands instead."
        )
    if function.min_disk is not None:
        raise ValueError(
            f"min_disk={function.min_disk!r} is not supported on the Google Colab backend. "
            "Colab manages VM disk capacity automatically; remove min_disk or use brev/gcp/aws."
        )
    gpu_choices = gpu_flags_for(
        function.gpu, function.min_gpu_memory, getattr(function, "min_gpus", 1) or 1
    )
    tpu_flag = cfg.tpu.strip().upper() if cfg.tpu else None
    if gpu_choices and tpu_flag:
        raise ValueError(
            f"@app.function({function.name}): cannot request both gpu={gpu_choices[0]!r} and "
            f"ColabConfig(tpu={tpu_flag!r}) on the same Colab session."
        )
    want_high_mem = cfg.high_mem or (function.min_memory is not None and function.min_memory > 12)
    if want_high_mem and tpu_flag is not None:
        want_high_mem = False
    return gpu_choices, tpu_flag, want_high_mem


def build_colab_mount_specs(resolved_volumes, cfg) -> tuple[list[dict[str, Any]], list[Any]]:
    """Split resolved Colab volumes into ``(in_vm_mount_specs, staged_volumes)``.

    Never embeds credentials in mount specs; FUSE drivers read runtime secrets
    from the worker environment on the Colab VM.
    """
    from dataclasses import replace

    from runplz.storage.registry import get_profile

    mount_specs: list[dict[str, Any]] = []
    staged: list[Any] = []
    has_drive_root = False
    for rv in resolved_volumes:
        scheme = rv.source.scheme
        if scheme == "drive":
            subpath = rv.source.location.lstrip("/")
            mount_specs.append(
                {
                    "kind": "drive",
                    "target": rv.target,
                    "subpath": subpath,
                    "mount_point": cfg.drive_mount_point,
                    "access": rv.access,
                }
            )
            if rv.target == cfg.drive_mount_point:
                has_drive_root = True
            continue
        if rv.delivery == "mount" and scheme in ("s3", "r2", "b2", "gs"):
            if cfg.fuse_mode == "stage":
                staged.append(
                    replace(
                        rv,
                        delivery="publish" if rv.access == "rw" else "stage",
                        write_visibility="on_publish" if rv.access == "rw" else "readonly",
                    )
                )
                continue
            from runplz.storage.runtime import resolve_object_store_endpoint

            loc = rv.source.location.lstrip("/")
            bucket, _, prefix = loc.partition("/")
            prof = get_profile(rv.source.profile) if rv.source.profile else None
            endpoint = resolve_object_store_endpoint(scheme, prof)
            region = prof.region if prof is not None else None
            anonymous = prof.anonymous if prof is not None else False
            cred_prefix = prof.credentials_env_prefix if prof is not None else None
            mount_specs.append(
                {
                    "kind": "fuse",
                    "scheme": scheme,
                    "bucket": bucket,
                    "prefix": prefix.strip("/"),
                    "target": rv.target,
                    "access": rv.access,
                    "endpoint": endpoint,
                    "region": region,
                    "anonymous": anonymous,
                    "credentials_env_prefix": cred_prefix,
                    "fuse_mode": cfg.fuse_mode,
                }
            )
            continue
        staged.append(rv)

    if cfg.mount_drive and not has_drive_root:
        mount_specs.insert(
            0,
            {
                "kind": "drive",
                "target": cfg.drive_mount_point,
                "subpath": "",
                "mount_point": cfg.drive_mount_point,
                "access": "rw",
            },
        )
    return mount_specs, staged


def run(app, function, args, kwargs, *, outputs_dir: str = "out", detach: Optional[bool] = None):
    """Provision a Colab session, run the function via bootstrap, and collect outputs."""
    from runplz.config import resolve_backend_config

    cfg = resolve_backend_config(app, "colab", function)
    effective_detach = resolve_detach("colab", detach, cfg.detach)
    gpu_choices, tpu_flag, want_high_mem = resolve_resources(function, cfg)
    if not cfg.dry_run:
        _ensure_colab_cli()

    repo = app.require_repo_root(context="colab.run()")
    host_out = (repo / outputs_dir).resolve()
    host_out.mkdir(parents=True, exist_ok=True)

    rel_script = Path(function.module_file).resolve().relative_to(repo)
    from runplz.storage.runtime import (
        ENV_SYNC_OUTPUTS_REF,
        build_bootstrap_env,
        coerce_sync_ref,
        function_local_nvme_gb,
        function_outputs,
        function_volumes,
        resolve_dispatch_secrets,
    )
    from runplz.storage.volumes import resolve_volumes

    extra_sync_env: dict[str, str] = {}
    need_drive_mount = False
    if cfg.sync_outputs_uri:
        raw_sync_uri = cfg.sync_outputs_uri.strip()
        if raw_sync_uri.lower().startswith("drive://"):
            need_drive_mount = True
        sync_ref = coerce_sync_ref(raw_sync_uri, drive_mount_point=cfg.drive_mount_point)
        extra_sync_env["RUNPLZ_SYNC_OUTPUTS_URI"] = sync_ref.uri
        extra_sync_env[ENV_SYNC_OUTPUTS_REF] = json.dumps(sync_ref.to_dict())
        extra_sync_env["RUNPLZ_SYNC_OUTPUTS_INTERVAL"] = str(cfg.sync_outputs_interval or 300)
        if cfg.sync_outputs_patterns:
            extra_sync_env["RUNPLZ_SYNC_OUTPUTS_PATTERNS"] = json.dumps(
                list(cfg.sync_outputs_patterns)
            )
    ckpt_uri = getattr(getattr(function, "retries", None), "checkpoint_uri", None)
    if getattr(ckpt_uri, "scheme", None) == "drive" or (
        isinstance(ckpt_uri, str) and ckpt_uri.strip().lower().startswith("drive://")
    ):
        need_drive_mount = True
    if need_drive_mount or cfg.mount_drive:
        extra_sync_env["RUNPLZ_DRIVE_MOUNT_POINT"] = cfg.drive_mount_point

    dispatch_fn = (
        function.with_options(env={**function.env, **extra_sync_env})
        if extra_sync_env and hasattr(function, "with_options")
        else function
    )
    _, secret_env = (
        ((), {}) if cfg.dry_run else resolve_dispatch_secrets(dispatch_fn, args=args, kwargs=kwargs)
    )
    raw_volumes = function_volumes(function)
    resolved_volumes = resolve_volumes("colab", raw_volumes, fn_name=function.name)
    mount_specs, staged_volumes = build_colab_mount_specs(resolved_volumes, cfg)
    if need_drive_mount and not any(m.get("kind") == "drive" for m in mount_specs):
        mount_specs.insert(
            0,
            {
                "kind": "drive",
                "target": cfg.drive_mount_point,
                "subpath": "",
                "mount_point": cfg.drive_mount_point,
                "access": "rw",
            },
        )
    outputs = function_outputs(function)
    merged_user_env = {**function.env, **extra_sync_env}
    container_env = build_bootstrap_env(
        script_path=f"{REMOTE_WORKSPACE}/{rel_script.as_posix()}",
        function_name=function.name,
        args=args,
        kwargs=kwargs,
        out_path=REMOTE_OUT,
        user_env=merged_user_env,
        staged_volumes=staged_volumes,
        outputs=outputs,
        scratch_path="/tmp/runplz-scratch"
        if function_local_nvme_gb(function) is not None
        else None,
        storage_schemes=[rv.source.scheme for rv in resolved_volumes],
    )
    image_ops = [
        {"kind": op.kind, "args": list(op.args), "kwargs": op.kwargs_dict()}
        for op in function.image.ops
    ]
    timeout_s = cfg.max_runtime_seconds or function.timeout

    session = _session_name(app.name, function.name)
    base_cmd = _colab_base_cmd(
        auth=cfg.auth,
        session_config_path=cfg.session_config_path,
        client_oauth_config=cfg.client_oauth_config,
    )

    def _render_runner_src(allocated_gpu: Optional[str]) -> str:
        env_for_run = dict(container_env)
        if allocated_gpu:
            env_for_run.setdefault("RUNPLZ_GPU", allocated_gpu)
            known_vram = _COLAB_VRAM_BY_MODEL.get(allocated_gpu)
            if known_vram is not None:
                env_for_run.setdefault("RUNPLZ_GPU_VRAM_GB", str(known_vram))
        worker_src = _WORKER_TEMPLATE.format(
            workspace=REMOTE_WORKSPACE,
            out_dir=REMOTE_OUT,
            repo_tar=_REMOTE_REPO_TAR,
            out_tar=_REMOTE_OUT_TAR,
            result_json=_REMOTE_RESULT_JSON,
            done_flag=_REMOTE_DONE_FLAG,
            image_ops=image_ops,
            container_env=env_for_run,
            preconditions=dict(function.preconditions),
            timeout=timeout_s,
        )
        if mount_specs:
            worker_src = worker_src.replace(
                "_MOUNT_SPECS = []", f"_MOUNT_SPECS = {mount_specs!r}", 1
            )
        if cfg.sync_outputs_interval and not cfg.sync_outputs_uri:
            worker_src = worker_src.replace(
                "_SYNC_SNAPSHOT_INTERVAL = 0",
                f"_SYNC_SNAPSHOT_INTERVAL = {int(cfg.sync_outputs_interval)!r}",
                1,
            )
            if cfg.sync_outputs_patterns:
                worker_src = worker_src.replace(
                    "_SYNC_SNAPSHOT_PATTERNS = ()",
                    f"_SYNC_SNAPSHOT_PATTERNS = {tuple(cfg.sync_outputs_patterns)!r}",
                    1,
                )
        rendered = _RUNNER_TEMPLATE.format(
            worker_py=_REMOTE_WORKER_PY,
            job_log=_REMOTE_JOB_LOG,
            tail_offset=_REMOTE_TAIL_OFFSET,
            worker_pid=_REMOTE_WORKER_PID,
            done_flag=_REMOTE_DONE_FLAG,
            worker_src=worker_src,
        )
        if effective_detach:
            rendered = rendered.replace("_DETACH = False", "_DETACH = True", 1)
        return rendered

    attach_src = _ATTACH_TEMPLATE.format(
        job_log=_REMOTE_JOB_LOG,
        tail_offset=_REMOTE_TAIL_OFFSET,
        worker_pid=_REMOTE_WORKER_PID,
        done_flag=_REMOTE_DONE_FLAG,
    )

    with tempfile.TemporaryDirectory(prefix="runplz-colab-") as tmp:
        tmp_dir = Path(tmp)
        local_repo_tar = tmp_dir / "repo.tar.gz"
        local_runner = tmp_dir / "runner.py"
        local_attach = tmp_dir / "attach.py"
        local_out_tar = tmp_dir / "out.tar.gz"
        local_result = tmp_dir / "result.json"

        local_attach.write_text(attach_src)
        local_secrets: Optional[Path] = None
        if secret_env:
            local_secrets = tmp_dir / "secrets.json"
            fd = os.open(str(local_secrets), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as sf:
                json.dump(secret_env, sf)
        upload_timeout = 300.0
        if not cfg.dry_run:
            out_excludes: list[str] = list(cfg.exclude)
            try:
                rel_out = host_out.relative_to(repo.resolve()).as_posix()
                if rel_out and rel_out != ".":
                    out_excludes.append(rel_out)
            except ValueError:
                pass
            _pack_repo(
                repo,
                local_repo_tar,
                extra_excludes=tuple(out_excludes),
                always_include=rel_script,
            )
            size_mb = local_repo_tar.stat().st_size / (1024 * 1024)
            upload_timeout = min(1800.0, max(300.0, size_mb * 2.0))
            print(f"+ packed repo archive: {size_mb:.2f} MB", flush=True)

        def _provision(sess: str, *, allow_high_mem: bool) -> Optional[str]:
            candidates: list[Optional[str]] = list(gpu_choices) if gpu_choices else [None]
            last_exc: Optional[subprocess.CalledProcessError] = None
            for idx, gpu_choice in enumerate(candidates):
                shape_high_mem = (
                    allow_high_mem
                    and tpu_flag is None
                    and gpu_choice not in _HIGH_MEM_ONLY_ACCELERATORS
                )
                cmd = [*base_cmd, "new", "-s", sess]
                if gpu_choice:
                    cmd += ["--gpu", gpu_choice]
                if tpu_flag:
                    cmd += ["--tpu", tpu_flag]
                if shape_high_mem:
                    cmd.append("--high-mem")
                try:
                    _run_colab(
                        cmd,
                        dry_run=cfg.dry_run,
                        retries=_TRANSIENT_ATTEMPTS,
                        cmd_timeout=300.0,
                        backoff_s=5.0,
                        fail_fast_on_capacity=True,
                    )
                    return gpu_choice
                except subprocess.CalledProcessError as exc:
                    last_exc = exc
                    if shape_high_mem and cfg.fallback_to_standard_mem:
                        fallback_cmd = [part for part in cmd if part != "--high-mem"]
                        print(
                            "[runplz] colab --high-mem provisioning failed; "
                            "retrying standard memory shape...",
                            file=sys.stderr,
                            flush=True,
                        )
                        try:
                            _run_colab(
                                fallback_cmd,
                                dry_run=cfg.dry_run,
                                retries=_TRANSIENT_ATTEMPTS,
                                cmd_timeout=300.0,
                                backoff_s=5.0,
                                fail_fast_on_capacity=True,
                            )
                            return gpu_choice
                        except subprocess.CalledProcessError as fb_exc:
                            last_exc = fb_exc
                    if idx + 1 < len(candidates):
                        next_gpu = candidates[idx + 1]
                        print(
                            f"[runplz] colab GPU {gpu_choice!r} unavailable; "
                            f"failing over to {next_gpu!r}...",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    raise last_exc
            assert last_exc is not None
            raise last_exc

        def _build_session_receipt(sess: str) -> dict[str, Any]:
            return {
                "schema_version": 1,
                "backend": "colab",
                "run_id": sess,
                "session": sess,
                "app": app.name,
                "function": function.name,
                "auth": cfg.auth,
                "session_config_path": (
                    str(cfg.session_config_path) if cfg.session_config_path else None
                ),
                "client_oauth_config": (
                    str(cfg.client_oauth_config) if cfg.client_oauth_config else None
                ),
                "on_finish": cfg.on_finish,
                "metadata_only": bool(outputs),
                "detached": effective_detach,
            }

        allocated_gpu = _provision(session, allow_high_mem=want_high_mem)
        local_runner.write_text(_render_runner_src(allocated_gpu))
        session_active = True
        # Always persist .runplz/run.json immediately after provisioning so
        # `runplz status` / `tail` / `logs` / `collect` work even if a
        # foreground driver disconnects mid-run (#273).
        if not cfg.dry_run:
            _write_receipt(host_out, _build_session_receipt(session))
        try:
            try:
                _run_colab(
                    [*base_cmd, "upload", "-s", session, str(local_repo_tar), _REMOTE_REPO_TAR],
                    dry_run=cfg.dry_run,
                    retries=_TRANSFER_ATTEMPTS,
                    cmd_timeout=upload_timeout,
                    backoff_s=_TRANSFER_BACKOFF_S,
                )
            except subprocess.CalledProcessError as upload_exc:
                if cfg.dry_run:
                    raise
                print(
                    f"[runplz] initial colab upload failed on {session!r}; "
                    "stopping broken session and re-provisioning once...",
                    file=sys.stderr,
                    flush=True,
                )
                stop_res = _run_colab(
                    [*base_cmd, "stop", "-s", session],
                    dry_run=False,
                    check=False,
                    retries=_TRANSIENT_ATTEMPTS,
                    cmd_timeout=120.0,
                )
                if stop_res.returncode != 0:
                    raise RuntimeError(
                        f"Initial upload failed on Colab session {session!r}, and stopping it "
                        f"failed (rc={stop_res.returncode}); refusing to allocate a replacement "
                        f"session. Stop manually with: colab --auth={cfg.auth} stop -s {session}"
                    ) from upload_exc
                session_active = False
                session = _session_name(app.name, function.name)
                allocated_gpu = _provision(
                    session,
                    allow_high_mem=want_high_mem and not cfg.fallback_to_standard_mem,
                )
                local_runner.write_text(_render_runner_src(allocated_gpu))
                session_active = True
                _write_receipt(host_out, _build_session_receipt(session))
                _run_colab(
                    [*base_cmd, "upload", "-s", session, str(local_repo_tar), _REMOTE_REPO_TAR],
                    dry_run=False,
                    retries=_TRANSFER_ATTEMPTS,
                    cmd_timeout=upload_timeout,
                    backoff_s=_TRANSFER_BACKOFF_S,
                )
            if local_secrets is not None:
                remote_secrets = f"{os.path.dirname(_REMOTE_RESULT_JSON)}/runplz-secrets.json"
                _run_colab(
                    [*base_cmd, "upload", "-s", session, str(local_secrets), remote_secrets],
                    dry_run=cfg.dry_run,
                    retries=_TRANSFER_ATTEMPTS,
                    cmd_timeout=120.0,
                    backoff_s=_TRANSFER_BACKOFF_S,
                )
            if effective_detach:
                _run_colab(
                    [*base_cmd, "exec", "-s", session, "-f", str(local_runner), "--timeout", "120"],
                    dry_run=cfg.dry_run,
                    retries=_TRANSIENT_ATTEMPTS,
                    cmd_timeout=180.0,
                )
                detached_receipt = _build_session_receipt(session)
                if not cfg.dry_run:
                    _write_receipt(host_out, detached_receipt)
                session_active = False
                print(
                    f"[runplz colab] submitted detached session {session!r}; "
                    f"track with `runplz status {outputs_dir}` and collect with "
                    f"`runplz collect {outputs_dir}`.",
                    flush=True,
                )
                return detached_receipt

            local_sync_stop = threading.Event()
            local_sync_thread: Optional[threading.Thread] = None
            if cfg.sync_outputs_interval and not cfg.sync_outputs_uri and not cfg.dry_run:
                snap_local = tmp_dir / "out-snapshot.tar.gz"

                def _pull_snapshots() -> None:
                    interval_s = float(cfg.sync_outputs_interval or 300)
                    while not local_sync_stop.wait(interval_s):
                        try:
                            dl = subprocess.run(
                                [
                                    *base_cmd,
                                    "download",
                                    "-s",
                                    session,
                                    _REMOTE_OUT_SNAPSHOT_TAR,
                                    str(snap_local),
                                ],
                                stdin=subprocess.DEVNULL,
                                capture_output=True,
                                text=True,
                                check=False,
                                timeout=120.0,
                            )
                            if dl.returncode == 0 and snap_local.is_file():
                                _extract_tar(snap_local, host_out)
                        except Exception:
                            pass

                local_sync_thread = threading.Thread(
                    target=_pull_snapshots,
                    name="runplz-colab-local-sync",
                    daemon=True,
                )
                local_sync_thread.start()

            exec_error: Optional[subprocess.CalledProcessError] = None
            try:
                monitor.event("running")
                _run_colab_exec(
                    [*base_cmd, "exec", "-s", session, "-f", str(local_runner), "--timeout", "0"],
                    dry_run=cfg.dry_run,
                    cmd_timeout=float(timeout_s) + 600.0,
                    retries=_TRANSIENT_ATTEMPTS,
                    attach_cmd=[
                        *base_cmd,
                        "exec",
                        "-s",
                        session,
                        "-f",
                        str(local_attach),
                        "--timeout",
                        "0",
                    ],
                    refresh_cmd=[*base_cmd, "usage"] if cfg.auth == "oauth2" else None,
                )
            except subprocess.CalledProcessError as exc:
                exec_error = exc
            finally:
                local_sync_stop.set()
                if local_sync_thread is not None:
                    local_sync_thread.join(timeout=2.0)

            if cfg.dry_run:
                _run_colab(
                    [*base_cmd, "download", "-s", session, _REMOTE_RESULT_JSON, str(local_result)],
                    dry_run=True,
                )
                _run_colab(
                    [*base_cmd, "download", "-s", session, _REMOTE_OUT_TAR, str(local_out_tar)],
                    dry_run=True,
                )
                return

            # Always attempt to collect /content/out and result.json before
            # teardown, including when exec/reconnect failed (the detached
            # worker may have finished while log streaming was down). Use a
            # tighter retry budget on the exec-error recovery path.
            dl_retries = 2 if exec_error is not None else _TRANSFER_ATTEMPTS
            dl_backoff = _TRANSIENT_BACKOFF_S if exec_error is not None else _TRANSFER_BACKOFF_S
            dl_timeout = 60.0 if exec_error is not None else 300.0

            out_dl = _run_colab(
                [*base_cmd, "download", "-s", session, _REMOTE_OUT_TAR, str(local_out_tar)],
                dry_run=False,
                check=False,
                retries=dl_retries,
                cmd_timeout=dl_timeout,
                backoff_s=dl_backoff,
            )
            out_ok = out_dl.returncode == 0 and local_out_tar.is_file()
            out_extract_error: Optional[Exception] = None
            if out_ok:
                try:
                    _extract_tar(local_out_tar, host_out)
                except Exception as exc:
                    if exec_error is None:
                        raise
                    out_ok = False
                    out_extract_error = exc
                    print(
                        f"[runplz] warning: failed to extract salvaged outputs: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

            res_dl = _run_colab(
                [*base_cmd, "download", "-s", session, _REMOTE_RESULT_JSON, str(local_result)],
                dry_run=False,
                check=False,
                retries=dl_retries,
                cmd_timeout=dl_timeout,
                backoff_s=dl_backoff,
            )
            receipt = None
            if res_dl.returncode == 0 and local_result.is_file():
                try:
                    parsed = json.loads(local_result.read_text())
                    if isinstance(parsed, dict):
                        receipt = parsed
                except (OSError, ValueError):
                    receipt = None

            if receipt is None:
                if exec_error is not None:
                    raise exec_error
                from runplz.errors import PreemptedError

                raise PreemptedError(
                    f"Colab session {session!r} finished without a result receipt "
                    f"({_REMOTE_RESULT_JSON}); partial outputs (if any) were saved to {host_out}.",
                    backend="colab",
                    backend_state="DISCONNECTED",
                )

            exit_code = int(receipt.get("exit_code", 1))
            if exit_code != 0:
                log_tail = str(receipt.get("log_tail") or "").strip()
                if log_tail:
                    print(
                        f"[runplz] remote worker log tail:\n{log_tail}",
                        file=sys.stderr,
                        flush=True,
                    )
                detail = receipt.get("error") or f"exit code {exit_code}"
                msg = (
                    f"Colab job {function.name!r} failed ({detail}). "
                    f"Partial outputs (if any) were salvaged to {host_out}."
                )
                from runplz.errors import classify_failure

                classified = classify_failure(
                    msg,
                    exit_code=exit_code,
                    backend="colab",
                    stderr=log_tail,
                )
                if exec_error is not None:
                    raise classified from exec_error
                raise classified

            if not out_ok:
                detail = (
                    str(out_extract_error)
                    if out_extract_error is not None
                    else f"download exited with code {out_dl.returncode}"
                )
                msg = (
                    f"Colab job {function.name!r} succeeded on session {session!r}, "
                    f"but failed to collect output archive {_REMOTE_OUT_TAR} ({detail}); "
                    f"outputs in {host_out} are incomplete."
                )
                if exec_error is not None:
                    raise RuntimeError(msg) from exec_error
                raise RuntimeError(msg)

            if exec_error is not None:
                print(
                    f"[runplz] colab log stream disconnected (rc={exec_error.returncode}), "
                    f"but worker receipt confirmed exit_code=0 and outputs were recovered "
                    f"to {host_out}.",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            if session_active:
                if cfg.on_finish == "stop":
                    unwinding = sys.exc_info()[0] is not None
                    try:
                        _run_colab(
                            [*base_cmd, "stop", "-s", session],
                            dry_run=cfg.dry_run,
                            check=not unwinding,
                            cmd_timeout=120.0,
                        )
                    except Exception:
                        if not unwinding:
                            raise
                        print(
                            f"[runplz] warning: failed to stop Colab session {session!r}",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    print(
                        f"[runplz] leaving Colab session {session!r} running (on_finish='leave'). "
                        f"Stop manually with: colab --auth={cfg.auth} stop -s {session}",
                        flush=True,
                    )
    print(f"Colab run complete. Outputs in {host_out}", flush=True)


# ---------------------------------------------------------------------------
# Detached Colab lifecycle (status / tail / kill / collect) (#252)
# ---------------------------------------------------------------------------


def _write_receipt(outputs_dir: Path, receipt: dict[str, Any]) -> Path:
    dest = outputs_dir / ".runplz" / "run.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return dest


def _read_receipt(outputs_dir: Path) -> dict[str, Any]:
    path = outputs_dir / ".runplz" / "run.json"
    if not path.is_file():
        raise RuntimeError(f"No Colab run receipt found at {path}.")
    data = receipts.read(path)
    if not isinstance(data, dict) or data.get("backend") != "colab":
        raise RuntimeError(f"Manifest at {path} is not a Colab run receipt.")
    return data


def _base_cmd_from_receipt(receipt: dict[str, Any]) -> list[str]:
    return _colab_base_cmd(
        auth=str(receipt.get("auth") or "oauth2"),
        session_config_path=receipt.get("session_config_path"),
        client_oauth_config=receipt.get("client_oauth_config"),
    )


def _probe_remote_state(base_cmd: list[str], session: str) -> Optional[dict[str, Any]]:
    probe_src = (
        "import json, os\n"
        f"done = os.path.exists({_REMOTE_DONE_FLAG!r})\n"
        "alive = False\n"
        f"if os.path.exists({_REMOTE_WORKER_PID!r}):\n"
        "    try:\n"
        f"        os.kill(int(open({_REMOTE_WORKER_PID!r}).read().strip()), 0)\n"
        "        alive = True\n"
        "    except Exception:\n"
        "        alive = False\n"
        "rec = None\n"
        f"if os.path.isfile({_REMOTE_RESULT_JSON!r}):\n"
        "    try:\n"
        f"        rec = json.loads(open({_REMOTE_RESULT_JSON!r}).read())\n"
        "    except Exception:\n"
        "        rec = None\n"
        "print('__RUNPLZ_PROBE__' + json.dumps({'done': done, 'alive': alive, 'receipt': rec}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="runplz-colab-probe-") as tmp:
        probe_file = Path(tmp) / "probe.py"
        probe_file.write_text(probe_src, encoding="utf-8")
        res = subprocess.run(
            [*base_cmd, "exec", "-s", session, "-f", str(probe_file), "--timeout", "60"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    if res.returncode != 0:
        return None
    for line in reversed((res.stdout or "").splitlines()):
        if "__RUNPLZ_PROBE__" in line:
            raw = line.split("__RUNPLZ_PROBE__", 1)[1].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                return None
    return None


def _probe_status(receipt: dict) -> BackendStatus:
    state = _probe_remote_state(_base_cmd_from_receipt(receipt), str(receipt["session"]))
    if state is None:
        return BackendStatus("unknown", detail="unreachable or stopped")
    worker = state.get("receipt")
    if isinstance(worker, dict):
        code = int(worker.get("exit_code", 1))
        return BackendStatus("completed" if code == 0 else "failed", code)
    if state.get("alive") and not state.get("done"):
        return BackendStatus("running")
    return BackendStatus("unknown", detail="exited (no receipt)")


def poll_status(outputs_dir: Path) -> BackendStatus:
    """Probe the Colab worker and its result receipt."""
    return _probe_status(_read_receipt(outputs_dir))


def status(outputs_dir: Path) -> int:
    """Print live status for a detached Google Colab run."""
    receipt = _read_receipt(outputs_dir)
    result = _probe_status(receipt)
    label = result.detail or result.state
    if result.exit_code is not None:
        label += f" (exit={result.exit_code})"
    print(f"colab session {receipt['session']}: {label}")
    if result.exit_code is not None:
        from runplz.metrics import format_metrics_summary, read_receipt_metrics

        summary = format_metrics_summary(read_receipt_metrics(outputs_dir))
        if summary:
            print(f"metrics: {summary}")
    return 0


def tail(outputs_dir: Path, *, lines: int = 50, follow: bool = False) -> int:
    """Show or follow logs from a detached Google Colab run."""
    receipt = _read_receipt(outputs_dir)
    session = str(receipt["session"])
    base_cmd = _base_cmd_from_receipt(receipt)
    with tempfile.TemporaryDirectory(prefix="runplz-colab-tail-") as tmp:
        script = Path(tmp) / "tail.py"
        if follow:
            script.write_text(
                _ATTACH_TEMPLATE.format(
                    job_log=_REMOTE_JOB_LOG,
                    tail_offset=_REMOTE_TAIL_OFFSET,
                    worker_pid=_REMOTE_WORKER_PID,
                    done_flag=_REMOTE_DONE_FLAG,
                ),
                encoding="utf-8",
            )
            cmd_timeout = "0"
        else:
            n_lines = max(1, int(lines))
            script.write_text(
                "import os, sys\n"
                f"p = {_REMOTE_JOB_LOG!r}\n"
                "if os.path.isfile(p):\n"
                "    data = open(p, 'r', encoding='utf-8', errors='replace').splitlines()\n"
                f"    sys.stdout.write('\\n'.join(data[-{n_lines}:]) + ('\\n' if data else ''))\n",
                encoding="utf-8",
            )
            cmd_timeout = "60"
        res = subprocess.run(
            [*base_cmd, "exec", "-s", session, "-f", str(script), "--timeout", cmd_timeout],
            stdin=subprocess.DEVNULL,
            check=False,
        )
    return int(res.returncode)


def kill(outputs_dir: Path) -> int:
    """Stop a detached Google Colab session."""
    receipt = _read_receipt(outputs_dir)
    session = str(receipt["session"])
    base_cmd = _base_cmd_from_receipt(receipt)
    res = subprocess.run(
        [*base_cmd, "stop", "-s", session],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print(res.stderr.strip() or f"colab stop failed for session {session}", file=sys.stderr)
        return int(res.returncode)
    print(f"Stopped Colab session {session}.")
    return 0


def _extract_tar_selective(
    tar_path: Path,
    dest_dir: Path,
    *,
    include: Optional[Sequence[str]],
    exclude: Optional[Sequence[str]],
    profile: Optional[str],
    min_free_bytes: Optional[int],
    max_bytes: Optional[int],
    dry_run: bool,
) -> int:
    from runplz.storage.collection import (
        CollectionEntry,
        build_collection_filter,
        preflight_collection,
    )

    dest_base = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        entries: list[CollectionEntry] = []
        meta_members: list[tarfile.TarInfo] = []
        member_by_rel: dict[str, tarfile.TarInfo] = {}
        for m in members:
            rel = PurePosixPath(m.name).as_posix().lstrip("/")
            if not rel or rel == ".":
                continue
            target = (dest_base / rel).resolve()
            target.relative_to(dest_base)
            if PurePosixPath(rel).parts[0].casefold() == ".runplz":
                meta_members.append(m)
                continue
            entries.append(CollectionEntry(path=rel, size=int(m.size)))
            member_by_rel[rel] = m

        filt = build_collection_filter(
            include=tuple(include or ()),
            exclude=tuple(exclude or ()),
            profile=profile,
        )
        plan = preflight_collection(
            entries,
            filt,
            dest_dir=dest_dir,
            min_free_bytes=min_free_bytes,
            max_bytes=max_bytes,
        )
        if not plan.ok:
            raise RuntimeError(plan.reason or "Collection preflight failed.")
        if dry_run:
            print(
                f"[runplz colab] dry-run: would collect {plan.selected_files} file(s) "
                f"({plan.selected_bytes} bytes), skipping {plan.skipped_files}."
            )
            return 0

        dest_dir.mkdir(parents=True, exist_ok=True)
        for m in [*meta_members, *(member_by_rel[p] for p in plan.selected_paths)]:
            rel = PurePosixPath(m.name).as_posix().lstrip("/")
            out_file = dest_base / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tar.extractfile(m)
            if src_fh is not None:
                with src_fh, open(out_file, "wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
    return 0


def collect(
    outputs_dir: Path,
    *,
    timeout: int = 3600,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    profile: Optional[str] = None,
    min_free_bytes: Optional[int] = None,
    max_bytes: Optional[int] = None,
    dry_run: bool = False,
) -> int:
    """Wait (up to ``timeout``s) and collect outputs from a detached Colab run."""
    receipt = _read_receipt(outputs_dir)
    session = str(receipt["session"])
    base_cmd = _base_cmd_from_receipt(receipt)

    deadline = time.monotonic() + max(0, int(timeout))
    while True:
        state = _probe_remote_state(base_cmd, session)
        if state is None:
            raise RuntimeError(f"Colab session {session!r} is unreachable or already stopped.")
        if state.get("done") or not state.get("alive"):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out after {timeout}s waiting for Colab session {session!r}.")
        time.sleep(2.0)

    has_filter = bool(
        include
        or exclude
        or profile
        or min_free_bytes is not None
        or max_bytes is not None
        or dry_run
    )
    with tempfile.TemporaryDirectory(prefix="runplz-colab-collect-") as tmp:
        tmp_dir = Path(tmp)
        local_out_tar = tmp_dir / "out.tar.gz"
        local_result = tmp_dir / "result.json"

        out_dl = _run_colab(
            [*base_cmd, "download", "-s", session, _REMOTE_OUT_TAR, str(local_out_tar)],
            dry_run=False,
            check=False,
            retries=_TRANSFER_ATTEMPTS,
            cmd_timeout=300.0,
            backoff_s=_TRANSFER_BACKOFF_S,
        )
        res_dl = _run_colab(
            [*base_cmd, "download", "-s", session, _REMOTE_RESULT_JSON, str(local_result)],
            dry_run=False,
            check=False,
            retries=_TRANSFER_ATTEMPTS,
            cmd_timeout=120.0,
            backoff_s=_TRANSFER_BACKOFF_S,
        )
        if out_dl.returncode != 0 or not local_out_tar.is_file():
            # Fallback to the latest periodic snapshot archive if the worker
            # terminated before producing the final archive (#273).
            snap_dl = _run_colab(
                [
                    *base_cmd,
                    "download",
                    "-s",
                    session,
                    _REMOTE_OUT_SNAPSHOT_TAR,
                    str(local_out_tar),
                ],
                dry_run=False,
                check=False,
                retries=2,
                cmd_timeout=120.0,
                backoff_s=_TRANSIENT_BACKOFF_S,
            )
            if snap_dl.returncode != 0 or not local_out_tar.is_file():
                raise RuntimeError(
                    f"Failed to download outputs {_REMOTE_OUT_TAR} from Colab session {session!r}."
                )
        if has_filter:
            _extract_tar_selective(
                local_out_tar,
                outputs_dir,
                include=include,
                exclude=exclude,
                profile=profile,
                min_free_bytes=min_free_bytes,
                max_bytes=max_bytes,
                dry_run=dry_run,
            )
        else:
            _extract_tar(local_out_tar, outputs_dir)
        if not dry_run:
            _write_receipt(outputs_dir, receipt)

        exit_code = 0
        if res_dl.returncode == 0 and local_result.is_file():
            worker_rec = json.loads(local_result.read_text(encoding="utf-8"))
            if isinstance(worker_rec, dict):
                exit_code = int(worker_rec.get("exit_code", 0))

    if not dry_run and receipt.get("on_finish", "stop") == "stop":
        _run_colab(
            [*base_cmd, "stop", "-s", session],
            dry_run=False,
            check=False,
            cmd_timeout=120.0,
        )

    if exit_code != 0:
        raise RuntimeError(f"Detached Colab session {session!r} failed with exit_code={exit_code}.")
    return 0
