"""Run the storage reader on a warmed VM before it has a job or a built image."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import CancelledError
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from runplz import storage
from runplz.backends.ssh_common import ssh_cmd_opts
from runplz.storage.registry import get_profile
from runplz.storage.runtime import rehydrate_runtime_profiles
from runplz.storage.types import StorageRef
from runplz.storage.volumes import cache_input


def prepare(bindings):
    """Validate the entire batch locally. Never send labels or arbitrary receipt fields."""
    if not isinstance(bindings, Mapping) or not bindings:
        raise ValueError("Expected a nonempty mapping of pre-stage inputs")
    refs = {}
    profiles = {}
    for item in bindings.values():
        if isinstance(item, Mapping):
            if item.get("verified", True) is not True:
                raise ValueError("Cannot pre-stage an unverified handoff")
            item = storage.ref(
                item.get("uri"),
                digest=item.get("sha256"),
                version=item.get("version"),
                profile=item.get("profile"),
            )
        if (
            not isinstance(item, StorageRef)
            or item.scheme not in ("gs", "s3", "r2", "b2", "https")
            or not item.sha256_pinned
        ):
            raise ValueError("Expected a SHA-256-pinned object or HTTPS file")
        if item.profile:
            profiles[item.profile] = get_profile(item.profile).to_dict()
        refs.setdefault(item.digest, item.to_dict())
    return json.dumps({"refs": list(refs.values()), "profiles": list(profiles.values())})


def fetch():
    """Guest entry point. The enclosing process owns the entire temporary directory."""
    archive = Path(sys.argv[0])
    with ZipFile(archive) as bundle:
        request = json.loads(bundle.read("request.json"))
    rehydrate_runtime_profiles(json.dumps(request["profiles"]))
    for record in request["refs"]:
        cache_input(StorageRef.from_dict(record), archive.parent.parent, staging_dir=archive.parent)


def _bundle(request):
    # Warm-up only pulls a base image. Use the driver's storage implementation,
    # without waiting for a job build, installing packages or syncing user code.
    package = Path(__file__).resolve().parents[1]
    out = io.BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as bundle:
        for path in package.rglob("*.py"):
            bundle.write(path, path.relative_to(package.parent))
        bundle.writestr("__main__.py", "from runplz.backends.prestage import fetch\nfetch()\n")
        bundle.writestr("request.json", request)
    return out.getvalue()


# Keep stdin open after the payload. EOF signals lease, retirement or driver
# loss, even during a blocked storage read. Reap the reader before deleting
# partial files. Only fully verified, atomically renamed entries survive.
_SUPERVISOR = """
import pathlib, select, subprocess, sys, tempfile
cache = pathlib.Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=cache) as tmp:
    bundle = pathlib.Path(tmp) / "fetch.pyz"
    size = int(sys.argv[2])
    data = sys.stdin.buffer.read(size)
    if len(data) != size:
        sys.exit(1)
    bundle.write_bytes(data)
    with subprocess.Popen([sys.executable, "-I", str(bundle)], stdin=subprocess.DEVNULL) as child:
        while child.poll() is None:
            if select.select([sys.stdin], [], [], 0.1)[0]:
                child.kill()
                break
        sys.exit(child.wait())
"""


def transfer(connection, python, cache_dir, request, cancel):
    """Send one batch over an independent SSH channel, closed on cancellation."""
    target, opts = connection
    payload = memoryview(_bundle(request))
    if cancel.is_set():
        raise CancelledError()
    command = shlex.join([python, "-I", "-c", _SUPERVISOR, cache_dir, str(len(payload))])
    argv = ["ssh", "-T", *ssh_cmd_opts(opts), target, command]
    with subprocess.Popen(argv, stdin=subprocess.PIPE, bufsize=0) as proc:
        assert proc.stdin
        try:
            # A stalled SSH handshake must not prevent cancellation.
            os.set_blocking(proc.stdin.fileno(), False)
            while payload and not cancel.is_set():
                written = proc.stdin.write(payload)
                if written:
                    payload = payload[written:]
                else:
                    cancel.wait(0.05)
            while proc.poll() is None and not cancel.wait(0.1):
                pass
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
        if cancel.is_set():
            raise CancelledError()
        if proc.returncode:
            raise RuntimeError(f"Worker pre-staging failed (SSH exit {proc.returncode})")
