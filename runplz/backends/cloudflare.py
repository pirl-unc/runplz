"""Cloudflare Containers backend (`runplz cloudflare`).

Dispatches CPU-only jobs to Cloudflare Containers under the ``durable_object``
scheduling policy, where each run gets its own Durable Object and isolated
Linux microVM container (up to 4 vCPU, 12 GiB RAM, 20 GB disk per instance;
horizontally scalable up to account concurrency quotas).

Architecture:
- Deploys a generated Worker + ``RunplzRunner`` Durable Object + ``linux/amd64``
  container image once per ``(worker_name, content_hash)`` via ``wrangler deploy``,
  cached in-process with a per-key lock so concurrent ``.remote()`` calls fan out
  without re-deploying.
- Locks down the Worker URL with a per-worker random bearer token stored via
  ``wrangler secret put RUNPLZ_AUTH_TOKEN`` (never passed on argv or logged).
- Dispatches each run to ``/runs/<run_id>/start``, streams logs via
  ``/runs/<run_id>/logs?offset=<n>``, collects ``/out`` as a gzipped tarball
  via ``/runs/<run_id>/outputs`` (capped at Cloudflare Workers' 100 MB body
  limit), and destroys the container in ``finally`` when ``on_finish="destroy"``.
"""

__all__ = [
    "run",
    "list_jobs",
    "select_instance_type",
    "render_dockerfile",
    "render_worker_source",
    "render_wrangler_config",
    "clear_deploy_cache",
    "INSTANCE_TYPES",
    "WORKER_PREFIX",
    "CONTAINER_OUT",
    "MAX_OUTPUT_BYTES",
    "WARN_OUTPUT_BYTES",
]

import fnmatch
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from runplz import monitor
from runplz.backends.listing import JobRecord
from runplz.excludes import DEFAULT_TRANSFER_EXCLUDES

WORKER_PREFIX = "runplz-"
CONTAINER_OUT = "/out"

# Cloudflare Workers Free/Pro request/response body cap is 100 MB.
WARN_OUTPUT_BYTES = 80 * 1024 * 1024
MAX_OUTPUT_BYTES = 100 * 1024 * 1024

# (name, vcpu, memory_gib, disk_gb) ordered smallest to largest.
INSTANCE_TYPES: tuple[tuple[str, float, float, float], ...] = (
    ("lite", 0.0625, 0.25, 2.0),
    ("basic", 0.25, 1.0, 4.0),
    ("standard-1", 0.5, 4.0, 8.0),
    ("standard-2", 1.0, 6.0, 12.0),
    ("standard-3", 2.0, 8.0, 16.0),
    ("standard-4", 4.0, 12.0, 20.0),
)

_DEFAULT_INSTANCE_TYPE = "standard-1"
_MAX_VCPU = 4.0
_MAX_MEMORY_GB = 12.0
_MAX_DISK_GB = 20.0

_WRANGLER_COMPAT_DATE = "2026-12-05"
_HTTP_TIMEOUT_S = 30
_OUTPUT_DOWNLOAD_TIMEOUT_S = 120
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_WORKER_URL_RE = re.compile(r"https://[A-Za-z0-9._-]+\.workers\.dev(?:/[^\s\"']*)?")

_VCS_AND_CACHE_EXCLUDES = (
    ".git",
    ".git/**",
    "__pycache__",
    "**/__pycache__",
    "*.pyc",
    "*.pyo",
    ".venv",
    ".venv/**",
    ".pytest_cache",
    ".pytest_cache/**",
    ".ruff_cache",
    ".ruff_cache/**",
    ".mypy_cache",
    ".mypy_cache/**",
    ".runplz",
    ".runplz/**",
    "out",
    "out/**",
    "node_modules",
    "node_modules/**",
)

_WORKER_TEMPLATE = """\
import { DurableObject } from "cloudflare:workers";

interface Env {
  RUNNER: DurableObjectNamespace<RunplzRunner>;
  RUNPLZ_AUTH_TOKEN: string;
}

interface StartPayload {
  instance?: string;
  enableInternet?: boolean;
  timeoutMs?: number;
  env?: Record<string, string>;
  secrets?: Record<string, string>;
}

const LOG_PATH = "/tmp/runplz/run.log";
const EXIT_PATH = "/tmp/runplz/exit_code";
const PID_PATH = "/tmp/runplz/run.pid";

function constantTimeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) {
    diff |= ab[i] ^ bb[i];
  }
  return diff === 0;
}

function shellQuote(val: string): string {
  return "'" + val.replace(/'/g, "'\\\\''") + "'";
}

export class RunplzRunner extends DurableObject<Env> {
  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const action = url.pathname.split("/").filter(Boolean).pop() || "";

    if (request.method === "POST" && action === "start") {
      return this.handleStart(request);
    }
    if (request.method === "GET" && action === "logs") {
      const offset = Math.max(0, Number.parseInt(url.searchParams.get("offset") || "0", 10) || 0);
      return this.handleLogs(offset);
    }
    if (request.method === "GET" && action === "outputs") {
      return this.handleOutputs(url);
    }
    if (request.method === "POST" && action === "kill") {
      return this.handleKill();
    }
    if (request.method === "POST" && action === "destroy") {
      return this.handleDestroy();
    }
    return new Response("Not Found", { status: 404 });
  }

  private async handleStart(request: Request): Promise<Response> {
    const container = this.ctx.container;
    if (!container) {
      return Response.json({ error: "Container binding unavailable" }, { status: 500 });
    }
    const payload = (await request.json()) as StartPayload;
    const instance = payload.instance || "standard-1";
    const enableInternet = payload.enableInternet ?? true;
    const timeoutMs = Math.max(60_000, payload.timeoutMs || 3_600_000);
    const envVars = { ...(payload.env || {}), ...(payload.secrets || {}) };

    if (!container.running) {
      await container.start({
        image: container.images.job,
        entrypoint: ["sleep", "infinity"],
        instance,
        enableInternet,
      });
      await container.setInactivityTimeout(timeoutMs);
    }

    // Processes started by ctx.container.exec() do not inherit container.start() env vars
    // other than PATH, so export RUNPLZ_* and user env explicitly in the launched shell.
    const exports = Object.entries(envVars)
      .map(([k, v]) => `export ${k}=${shellQuote(String(v))}`)
      .join("; ");
    const launcher = [
      "mkdir -p /out /tmp/runplz",
      "rm -f " + EXIT_PATH + " " + EXIT_PATH + ".tmp " + PID_PATH,
      ": > " + LOG_PATH,
      exports,
      "(cd /workspace && python -m runplz._bootstrap > " +
        LOG_PATH +
        " 2>&1; rc=$?; printf '%s' \"$rc\" > " +
        EXIT_PATH +
        ".tmp && mv " +
        EXIT_PATH +
        ".tmp " +
        EXIT_PATH +
        ") & echo $! > " +
        PID_PATH,
    ]
      .filter(Boolean)
      .join("; ");

    const proc = await container.exec(["sh", "-c", launcher]);
    const out = await proc.output();
    if (out.exitCode !== 0) {
      const err = new TextDecoder().decode(out.stderr);
      return Response.json({ error: "Failed to launch bootstrap", detail: err }, { status: 500 });
    }
    return Response.json({ status: "started", instance }, { status: 202 });
  }

  private async handleLogs(offset: number): Promise<Response> {
    const container = this.ctx.container;
    if (!container || !container.running) {
      return Response.json({ status: "exited", offset, chunk: "", exitCode: null });
    }
    const py = [
      "import base64, json, os",
      `off = ${offset}`,
      `log_path = ${JSON.stringify(LOG_PATH)}`,
      `exit_path = ${JSON.stringify(EXIT_PATH)}`,
      "data = b''",
      "if os.path.isfile(log_path):",
      "    with open(log_path, 'rb') as f:",
      "        f.seek(off)",
      "        data = f.read(262144)",
      "exit_code = None",
      "if os.path.isfile(exit_path):",
      "    raw = open(exit_path, 'r', encoding='utf-8').read().strip()",
      "    if raw:",
      "        exit_code = int(raw)",
      "print(json.dumps({",
      "    'status': 'exited' if exit_code is not None else 'running',",
      "    'offset': off + len(data),",
      "    'chunk_b64': base64.b64encode(data).decode('ascii'),",
      "    'exitCode': exit_code,",
      "}))",
    ].join("\\n");
    const proc = await container.exec(["python3", "-c", py]);
    const out = await proc.output();
    if (out.exitCode !== 0) {
      const err = new TextDecoder().decode(out.stderr);
      return Response.json({ error: "Log probe failed", detail: err }, { status: 500 });
    }
    return new Response(out.stdout, {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  private async handleOutputs(url: URL): Promise<Response> {
    const container = this.ctx.container;
    if (!container || !container.running) {
      return Response.json({ error: "Container is not running" }, { status: 409 });
    }
    const metadataOnly = url.searchParams.get("metadata_only") === "1";
    const tarCmd = metadataOnly
      ? "mkdir -p /out/.runplz && tar -czf - -C /out .runplz"
      : "mkdir -p /out && tar -czf - -C /out .";
    const proc = await container.exec([
      "sh",
      "-c",
      tarCmd,
    ]);
    const out = await proc.output();
    if (out.exitCode !== 0) {
      const err = new TextDecoder().decode(out.stderr);
      return Response.json({ error: "Output archive failed", detail: err }, { status: 500 });
    }
    return new Response(out.stdout, {
      status: 200,
      headers: { "Content-Type": "application/gzip" },
    });
  }

  private async handleKill(): Promise<Response> {
    const container = this.ctx.container;
    if (container && container.running) {
      try {
        await container.exec([
          "sh",
          "-c",
          `if [ -f ${PID_PATH} ]; then kill -TERM "$(cat ${PID_PATH})" 2>/dev/null || true; fi`,
        ]);
      } catch {
        // Best-effort graceful signal before destroy.
      }
      container.destroy();
    }
    return Response.json({ killed: true });
  }

  private async handleDestroy(): Promise<Response> {
    const container = this.ctx.container;
    if (container && container.running) {
      container.destroy();
    }
    return Response.json({ destroyed: true });
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const auth = request.headers.get("Authorization") || "";
    const expected = `Bearer ${env.RUNPLZ_AUTH_TOKEN || ""}`;
    if (!env.RUNPLZ_AUTH_TOKEN || !constantTimeEqual(auth, expected)) {
      return new Response("Unauthorized", { status: 401 });
    }

    const url = new URL(request.url);
    const parts = url.pathname.split("/").filter(Boolean);
    if (parts.length !== 3 || parts[0] !== "runs") {
      return new Response("Not Found", { status: 404 });
    }
    const runId = parts[1];
    if (!/^[a-zA-Z0-9_-]{4,64}$/.test(runId)) {
      return new Response("Invalid run ID", { status: 400 });
    }
    const stub = env.RUNNER.get(env.RUNNER.idFromName(runId));
    return stub.fetch(request);
  },
};
"""


@dataclass(frozen=True)
class _DeployedWorker:
    worker_name: str
    url: str
    auth_token: str
    content_hash: str


_DEPLOY_CACHE_LOCK = threading.Lock()
_DEPLOY_CACHE: dict[tuple[str, str], _DeployedWorker] = {}
_DEPLOY_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def clear_deploy_cache() -> None:
    """Clear the in-process Worker deploy cache (useful in tests or forced redeploys)."""
    with _DEPLOY_CACHE_LOCK:
        _DEPLOY_CACHE.clear()
        _DEPLOY_KEY_LOCKS.clear()


def select_instance_type(function: Any, config: Any) -> str:
    """Validate resource constraints against Cloudflare's caps and pick an instance type.

    Cloudflare Containers are CPU-only with a per-instance ceiling of
    4 vCPU, 12 GiB RAM, and 20 GB disk. Any GPU request or requirement above
    those limits raises ``ValueError`` before anything is built or deployed.
    """
    if function.gpu is not None or function.min_gpu_memory is not None:
        raise ValueError(
            f"@app.function({function.name}): Cloudflare Containers are CPU-only "
            f"(got gpu={function.gpu!r}, min_gpu_memory={function.min_gpu_memory!r}). "
            f"Use brev, modal, gcp, aws, or colab for GPU workloads."
        )
    if function.min_cpu is not None and function.min_cpu > _MAX_VCPU:
        raise ValueError(
            f"@app.function({function.name}): min_cpu={function.min_cpu} exceeds "
            f"Cloudflare Containers' per-instance maximum of {_MAX_VCPU:g} vCPU."
        )
    if function.min_memory is not None and function.min_memory > _MAX_MEMORY_GB:
        raise ValueError(
            f"@app.function({function.name}): min_memory={function.min_memory} GB exceeds "
            f"Cloudflare Containers' per-instance maximum of {_MAX_MEMORY_GB:g} GiB RAM."
        )
    if function.min_disk is not None and function.min_disk > _MAX_DISK_GB:
        raise ValueError(
            f"@app.function({function.name}): min_disk={function.min_disk} GB exceeds "
            f"Cloudflare Containers' per-instance maximum of {_MAX_DISK_GB:g} GB disk."
        )

    from runplz.storage.runtime import function_local_nvme_gb

    nvme_gb = function_local_nvme_gb(function)
    if nvme_gb is not None and nvme_gb > _MAX_DISK_GB:
        raise ValueError(
            f"@app.function({function.name}): local_nvme_gb={nvme_gb} GB exceeds "
            f"Cloudflare Containers' per-instance maximum of {_MAX_DISK_GB:g} GB disk."
        )

    if config.instance_type is not None:
        return config.instance_type

    req_cpu = function.min_cpu
    req_mem = function.min_memory
    disk_candidates = [d for d in (function.min_disk, nvme_gb) if d is not None]
    req_disk = max(disk_candidates) if disk_candidates else None
    if req_cpu is None and req_mem is None and req_disk is None:
        return _DEFAULT_INSTANCE_TYPE

    for name, vcpu, mem_gib, disk_gb in INSTANCE_TYPES:
        if req_cpu is not None and vcpu < req_cpu:
            continue
        if req_mem is not None and mem_gib < req_mem:
            continue
        if req_disk is not None and disk_gb < req_disk:
            continue
        return name

    raise ValueError(
        f"@app.function({function.name}): no Cloudflare Container instance satisfies "
        f"min_cpu={req_cpu}, min_memory={req_mem}, min_disk={req_disk}."
    )


def render_dockerfile(image: Any, repo: Path, *, fuse_mounts: bool = False) -> str:
    """Render a Cloudflare-compatible Dockerfile for ``image``.

    Ensures ``/workspace`` contains the staged repo, ``/out`` exists,
    ``RUNPLZ_OUT=/out`` is set, and the container stays alive with
    ``CMD ["sleep", "infinity"]`` so the Durable Object can invoke the
    runplz bootstrap via ``ctx.container.exec()``. When ``fuse_mounts=True``,
    installs ``fuse3`` / ``s3fs`` and copies ``sandbox-shim`` for
    ``@cloudflare/sandbox`` ``S3Mount`` support.
    """
    fuse_lines: list[str] = []
    if fuse_mounts:
        fuse_lines = [
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            "ca-certificates fuse3 s3fs && rm -rf /var/lib/apt/lists/*",
            "COPY --from=docker.io/cloudflare/sandbox:1.0.1 "
            "/usr/local/bin/sandbox-shim /usr/local/bin/sandbox-shim",
        ]

    if image.dockerfile is not None:
        df_path, _ = image.resolve(repo)
        base_text = df_path.read_text(encoding="utf-8").rstrip()
        footer = [
            "",
            "# Added by runplz for Cloudflare Containers",
            *fuse_lines,
            f"ENV RUNPLZ_OUT={CONTAINER_OUT}",
            f"RUN mkdir -p {CONTAINER_OUT}",
            'CMD ["sleep", "infinity"]',
            "",
        ]
        return base_text + "\n" + "\n".join(footer)

    base_text = image.render_dockerfile().rstrip()
    has_local_copy = any(op.kind == "pip_install_local_dir" for op in image.ops)
    extra = ["", "# Added by runplz for Cloudflare Containers"]
    extra.extend(fuse_lines)
    if not has_local_copy:
        extra.append("COPY . /workspace")
    extra.extend(
        [
            "WORKDIR /workspace",
            f"ENV RUNPLZ_OUT={CONTAINER_OUT}",
            f"RUN mkdir -p {CONTAINER_OUT}",
            'CMD ["sleep", "infinity"]',
            "",
        ]
    )
    return base_text + "\n" + "\n".join(extra)


def render_worker_source(
    *, enable_r2_binding: bool = False, enable_fuse_mounts: bool = False
) -> str:
    """Return the TypeScript Worker + Durable Object source for Cloudflare Containers."""
    src = _WORKER_TEMPLATE
    if enable_r2_binding:
        src = src.replace(
            "  RUNPLZ_AUTH_TOKEN: string;\n}",
            "  RUNPLZ_AUTH_TOKEN: string;\n  OUT_BUCKET?: R2Bucket;\n}",
            1,
        )
        src = src.replace(
            '    if (request.method === "POST" && action === "destroy") {\n'
            "      return this.handleDestroy();\n    }",
            '    if (request.method === "POST" && action === "flush-r2") {\n'
            "      return this.handleFlushR2(request);\n"
            "    }\n"
            '    if (request.method === "POST" && action === "destroy") {\n'
            "      return this.handleDestroy();\n    }",
            1,
        )
        flush_method = """
  private async handleFlushR2(request: Request): Promise<Response> {
    if (!this.env.OUT_BUCKET) {
      return Response.json({ error: "OUT_BUCKET R2 binding not configured" }, { status: 400 });
    }
    const container = this.ctx.container;
    if (!container || !container.running) {
      return Response.json({ error: "Container is not running" }, { status: 409 });
    }
    const body = (await request.json().catch(() => ({}))) as {
      prefix?: string;
      runId?: string;
      exitCode?: number | null;
    };
    const prefix = (body.prefix || "").replace(/^\\/+|\\/+$/g, "");
    const proc = await container.exec([
      "python3",
      "-c",
      "import base64, json, os\\n" +
        "root = os.environ.get('RUNPLZ_OUT', '/out')\\n" +
        "items = []\\n" +
        "for dp, _, fns in os.walk(root):\\n" +
        "    for fn in sorted(fns):\\n" +
        "        p = os.path.join(dp, fn)\\n" +
        "        if os.path.isfile(p) and not os.path.islink(p):\\n" +
        "            rel = os.path.relpath(p, root).replace(os.sep, '/')\\n" +
        "            b64 = base64.b64encode(open(p, 'rb').read()).decode('ascii')\\n" +
        "            items.append((rel, b64))\\n" +
        "print(json.dumps(items))\\n",
    ]);
    const out = await proc.output();
    if (out.exitCode !== 0) {
      return Response.json({ error: "Failed reading /out for R2 flush" }, { status: 500 });
    }
    const entries = JSON.parse(new TextDecoder().decode(out.stdout)) as [string, string][];
    for (const [rel, b64] of entries) {
      const raw = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const key = prefix ? `${prefix}/${rel}` : rel;
      await this.env.OUT_BUCKET.put(key, raw);
    }
    if (body.runId) {
      const resKey = prefix
        ? `${prefix}/.runplz/cloudflare-result.json`
        : ".runplz/cloudflare-result.json";
      await this.env.OUT_BUCKET.put(
        resKey,
        JSON.stringify({ run_id: body.runId, exit_code: body.exitCode ?? 0 }),
      );
    }
    return Response.json({ flushed: entries.length });
  }
"""
        src = src.replace(
            "  private async handleDestroy()", flush_method + "\n  private async handleDestroy()", 1
        )

    if enable_fuse_mounts:
        fuse_header = (
            'import { S3Mount } from "@cloudflare/sandbox";\n'
            'export { S3Gateway } from "@cloudflare/sandbox";\n'
        )
        src = fuse_header + src
        mount_comment = (
            "    // S3Mount routes bucket reads/writes through S3Gateway so R2/S3 credentials\n"
            "    // stay inside Worker secrets rather than entering container env.\n"
            "    const fuseMounts = (payload as Record<string, unknown>).fuseMounts as\n"
            "      | Array<{\n"
            "          target: string; bucket: string; endpoint: string;\n"
            "          prefix?: string; readOnly?: boolean;\n"
            "        }>\n"
            "      | undefined;\n"
            "    if (fuseMounts && fuseMounts.length > 0) {\n"
            "      const mounter = new S3Mount(container);\n"
            "      for (const m of fuseMounts) {\n"
            "        await mounter.mount(m.bucket, m.target, {\n"
            "          endpoint: m.endpoint,\n"
            "          prefix: m.prefix,\n"
            "          readOnly: Boolean(m.readOnly),\n"
            "        });\n"
            "      }\n"
            "    }\n"
        )
        src = src.replace(
            "    // Processes started by ctx.container.exec()",
            mount_comment + "    // Processes started by ctx.container.exec()",
            1,
        )
    return src


def render_wrangler_config(
    worker_name: str,
    *,
    dockerfile_path: str = "./Dockerfile",
    r2_buckets: tuple[str, ...] = (),
) -> str:
    """Render ``wrangler.jsonc`` configuring a ``durable_object`` container app."""
    cfg: dict[str, Any] = {
        "name": worker_name,
        "main": "src/index.ts",
        "compatibility_date": _WRANGLER_COMPAT_DATE,
        "compatibility_flags": ["nodejs_compat"],
        "containers": [
            {
                "class_name": "RunplzRunner",
                "scheduling_policy": "durable_object",
                "images": {
                    "job": {
                        "dockerfile": dockerfile_path,
                    }
                },
            }
        ],
        "durable_objects": {
            "bindings": [
                {
                    "name": "RUNNER",
                    "class_name": "RunplzRunner",
                }
            ]
        },
        "migrations": [
            {
                "tag": "v1",
                "new_sqlite_classes": ["RunplzRunner"],
            }
        ],
    }
    if r2_buckets:
        cfg["r2_buckets"] = [
            {
                "binding": "OUT_BUCKET" if idx == 0 else f"R2_BUCKET_{idx}",
                "bucket_name": bname,
            }
            for idx, bname in enumerate(r2_buckets)
        ]
    return json.dumps(cfg, indent=2) + "\n"


def _slugify(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug or "job"


def _derive_worker_name(app_name: str, content_hash: str, explicit: Optional[str]) -> str:
    if explicit is not None:
        return explicit
    suffix = content_hash[:8]
    # Keep total <= 63 chars: "runplz-" (7) + slug + "-" (1) + suffix (8)
    max_slug = 63 - len(WORKER_PREFIX) - 1 - len(suffix)
    slug = _slugify(app_name)[:max_slug].rstrip("-") or "job"
    return f"{WORKER_PREFIX}{slug}-{suffix}"


def _effective_account_id(config: Any) -> Optional[str]:
    if config.account_id:
        return config.account_id.strip()
    env_val = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    return env_val or None


def _wrangler_env(account_id: Optional[str], *, for_docker_build: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    if account_id:
        env["CLOUDFLARE_ACCOUNT_ID"] = account_id
    if for_docker_build:
        # Cloudflare Containers require linux/amd64 images (critical on Apple Silicon).
        env.setdefault("DOCKER_DEFAULT_PLATFORM", "linux/amd64")
    return env


def _collect_ignore_patterns(repo: Path, extra_exclude: tuple) -> list[str]:
    patterns: list[str] = list(DEFAULT_TRANSFER_EXCLUDES) + list(_VCS_AND_CACHE_EXCLUDES)
    gitignore = repo / ".gitignore"
    if gitignore.is_file():
        for raw_line in gitignore.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    patterns.extend(extra_exclude)
    return patterns


def _is_excluded(rel_posix: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        norm = pat[2:] if pat.startswith("./") else pat
        if fnmatch.fnmatch(name, norm) or fnmatch.fnmatch(rel_posix, norm):
            return True
        if "/" not in norm and any(
            fnmatch.fnmatch(part, norm) for part in rel_posix.split("/") if part
        ):
            return True
    return False


def _stage_build_context(
    source_root: Path,
    dest_dir: Path,
    *,
    exclude: tuple,
    keep_rel: Optional[Path] = None,
) -> str:
    """Copy non-excluded repository files into ``dest_dir`` and return a tree digest."""
    patterns = _collect_ignore_patterns(source_root, exclude)
    keep_posix = keep_rel.as_posix() if keep_rel is not None else None
    digest = hashlib.sha256()

    for root, dirs, files in os.walk(source_root, topdown=True):
        root_path = Path(root)
        rel_dir = root_path.relative_to(source_root)
        kept_dirs = []
        for d in sorted(dirs):
            rel_child = (rel_dir / d).as_posix()
            if keep_posix is not None and (
                keep_posix == rel_child or keep_posix.startswith(rel_child + "/")
            ):
                kept_dirs.append(d)
                continue
            if _is_excluded(rel_child, d, patterns):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            rel_file = (rel_dir / fname).as_posix()
            if keep_posix != rel_file and _is_excluded(rel_file, fname, patterns):
                continue
            src = root_path / fname
            if src.is_symlink():
                # Never dereference symlinks that could escape the repo.
                try:
                    resolved = src.resolve()
                    resolved.relative_to(source_root.resolve())
                except (OSError, ValueError):
                    continue
                if not resolved.is_file():
                    continue
                src = resolved
            elif not src.is_file():
                continue
            dst = dest_dir / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            data = src.read_bytes()
            digest.update(rel_file.encode("utf-8"))
            digest.update(b"\x00")
            digest.update(hashlib.sha256(data).digest())

    return digest.hexdigest()


def _token_store_path(repo: Path, worker_name: str) -> Path:
    return repo / ".runplz" / "cloudflare" / f"{worker_name}.json"


def _load_or_create_token(repo: Path, worker_name: str) -> str:
    path = _token_store_path(repo, worker_name)
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            tok = saved.get("auth_token")
            if isinstance(tok, str) and len(tok) >= 16:
                return tok
        except (OSError, ValueError):
            pass
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"worker_name": worker_name, "auth_token": token}, f)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return token


def _parse_deployed_worker_url(output: str) -> str:
    match = _WORKER_URL_RE.search(output)
    if not match:
        raise RuntimeError(
            "Could not find deployed `*.workers.dev` URL in `wrangler deploy` output.\n"
            f"Output tail:\n{output[-500:]}"
        )
    return match.group(0).rstrip("/")


def _ensure_deployed(
    *,
    app_name: str,
    repo: Path,
    image: Any,
    script_rel: Path,
    config: Any,
    account_id: Optional[str],
    outputs_dir: str = "out",
    r2_buckets: tuple[str, ...] = (),
    enable_fuse_mounts: bool = False,
) -> _DeployedWorker:
    dockerfile_text = render_dockerfile(image, repo, fuse_mounts=enable_fuse_mounts)
    worker_source = render_worker_source(
        enable_r2_binding=bool(r2_buckets), enable_fuse_mounts=enable_fuse_mounts
    )

    source_root = repo
    if image.dockerfile is not None:
        _, source_root = image.resolve(repo)

    effective_exclude = list(config.exclude)
    try:
        out_rel = (repo / outputs_dir).resolve().relative_to(source_root.resolve())
        if out_rel.parts:
            out_posix = out_rel.as_posix()
            effective_exclude.extend([out_posix, f"{out_posix}/**"])
            top = out_rel.parts[0]
            if not script_rel.parts or top != script_rel.parts[0]:
                effective_exclude.extend([top, f"{top}/**"])
    except ValueError:
        pass

    with tempfile.TemporaryDirectory(prefix="runplz-cf-build-") as tmp:
        build_dir = Path(tmp)
        tree_hash = _stage_build_context(
            source_root,
            build_dir,
            exclude=tuple(effective_exclude),
            keep_rel=script_rel if source_root == repo else None,
        )
        buckets_key = ",".join(r2_buckets)
        content_hash = hashlib.sha256(
            (
                dockerfile_text + "\x00" + worker_source + "\x00" + buckets_key + "\x00" + tree_hash
            ).encode("utf-8")
        ).hexdigest()
        worker_name = _derive_worker_name(app_name, content_hash, config.worker_name)
        cache_key = (worker_name, content_hash)

        with _DEPLOY_CACHE_LOCK:
            cached = _DEPLOY_CACHE.get(cache_key)
            if cached is not None:
                return cached
            key_lock = _DEPLOY_KEY_LOCKS.setdefault(cache_key, threading.Lock())

        with key_lock:
            with _DEPLOY_CACHE_LOCK:
                cached = _DEPLOY_CACHE.get(cache_key)
                if cached is not None:
                    return cached

            wrangler_cfg = render_wrangler_config(
                worker_name, dockerfile_path="./Dockerfile", r2_buckets=r2_buckets
            )
            (build_dir / "Dockerfile").write_text(dockerfile_text, encoding="utf-8")
            (build_dir / "wrangler.jsonc").write_text(wrangler_cfg, encoding="utf-8")
            src_dir = build_dir / "src"
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "index.ts").write_text(worker_source, encoding="utf-8")

            env = _wrangler_env(account_id, for_docker_build=True)
            print(f"+ wrangler deploy ({worker_name})", flush=True)
            deploy = subprocess.run(
                ["wrangler", "deploy", "--config", "wrangler.jsonc"],
                cwd=str(build_dir),
                env=env,
                capture_output=True,
                text=True,
            )
            combined = (deploy.stdout or "") + "\n" + (deploy.stderr or "")
            if deploy.returncode != 0:
                raise RuntimeError(
                    f"`wrangler deploy` failed for {worker_name} (rc={deploy.returncode}).\n"
                    f"{combined.strip()[-800:]}"
                )
            worker_url = _parse_deployed_worker_url(combined)

            auth_token = _load_or_create_token(repo, worker_name)
            secret = subprocess.run(
                ["wrangler", "secret", "put", "RUNPLZ_AUTH_TOKEN", "--name", worker_name],
                cwd=str(build_dir),
                env=_wrangler_env(account_id),
                input=auth_token,
                capture_output=True,
                text=True,
            )
            if secret.returncode != 0:
                err_tail = ((secret.stderr or "") + "\n" + (secret.stdout or "")).strip()[-500:]
                raise RuntimeError(
                    f"`wrangler secret put RUNPLZ_AUTH_TOKEN` failed for {worker_name} "
                    f"(rc={secret.returncode}): {err_tail}"
                )

            deployed = _DeployedWorker(
                worker_name=worker_name,
                url=worker_url,
                auth_token=auth_token,
                content_hash=content_hash,
            )
            with _DEPLOY_CACHE_LOCK:
                _DEPLOY_CACHE[cache_key] = deployed
            return deployed


def _http_request(
    method: str,
    url: str,
    *,
    auth_token: str,
    json_body: Optional[dict[str, Any]] = None,
    timeout: int = _HTTP_TIMEOUT_S,
    retries: int = 3,
) -> tuple[int, bytes]:
    data: Optional[bytes] = None
    headers = {"Authorization": f"Bearer {auth_token}"}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            if exc.code in _TRANSIENT_HTTP_CODES and attempt + 1 < retries:
                time.sleep(min(2.0, 0.25 * (2**attempt)))
                last_exc = exc
                continue
            detail = body.decode("utf-8", errors="replace").strip()[:400]
            raise RuntimeError(
                f"Cloudflare worker {method} {url} failed (HTTP {exc.code}): {detail}"
            ) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(min(2.0, 0.25 * (2**attempt)))
                continue
            raise RuntimeError(f"Cloudflare worker {method} {url} transport error: {exc}") from exc
    raise RuntimeError(f"Cloudflare worker {method} {url} failed: {last_exc}")


def _download_outputs(
    worker: _DeployedWorker,
    run_id: str,
    host_out: Path,
    *,
    metadata_only: bool = False,
) -> None:
    suffix = "?metadata_only=1" if metadata_only else ""
    url = f"{worker.url}/runs/{run_id}/outputs{suffix}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {worker.auth_token}"},
        method="GET",
    )
    host_out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="runplz-cf-out-", suffix=".tar.gz", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        total = 0
        try:
            with urllib.request.urlopen(req, timeout=_OUTPUT_DOWNLOAD_TIMEOUT_S) as resp:
                with tmp_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_OUTPUT_BYTES:
                            limit_mb = MAX_OUTPUT_BYTES // (1024 * 1024)
                            raise RuntimeError(
                                f"Cloudflare outputs exceeded the {limit_mb} MB HTTP transfer "
                                "limit. Write large outputs directly to R2 or use R2 volume "
                                "support."
                            )
                        out_f.write(chunk)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:400]
            raise RuntimeError(
                f"Cloudflare output download failed (HTTP {exc.code}): {detail}"
            ) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Cloudflare output download transport error: {exc}") from exc

        if total >= WARN_OUTPUT_BYTES:
            print(
                f"[runplz] warning: Cloudflare output archive is {total / (1024 * 1024):.1f} MB "
                f"(approaching the {MAX_OUTPUT_BYTES // (1024 * 1024)} MB Workers HTTP cap).",
                file=sys.stderr,
                flush=True,
            )
        if total > 0:
            _extract_tar(tmp_path, host_out)
    finally:
        tmp_path.unlink(missing_ok=True)


def _extract_tar(tar_path: Path, dest: Path) -> None:
    with tarfile.open(tar_path, mode="r:gz") as tar:
        members = _validated_tar_members(tar, dest)
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:
            tar.extractall(dest, members=members)


def _validated_tar_members(tar: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    base = dest.resolve()
    safe_members: list[tarfile.TarInfo] = []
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


def _delete_worker(worker_name: str, account_id: Optional[str]) -> None:
    subprocess.run(
        ["wrangler", "delete", worker_name, "--force"],
        env=_wrangler_env(account_id),
        capture_output=True,
        text=True,
    )
    with _DEPLOY_CACHE_LOCK:
        for key in [k for k in _DEPLOY_CACHE if k[0] == worker_name]:
            _DEPLOY_CACHE.pop(key, None)


def _best_effort_post(worker: _DeployedWorker, path: str) -> None:
    try:
        _http_request(
            "POST",
            f"{worker.url}{path}",
            auth_token=worker.auth_token,
            timeout=15,
            retries=1,
        )
    except Exception as exc:
        print(f"[runplz] warning: cleanup request {path} failed: {exc}", file=sys.stderr)


def _prepare_cloudflare_volumes(
    volumes: dict, *, fn_name: str, config: Any, account_id: Optional[str]
):
    """Resolve ``function.volumes`` into R2 bindings, FUSE mounts, and staged volumes."""
    if not volumes:
        return (), [], [], None, None

    from runplz.storage.registry import get_profile
    from runplz.storage.volumes import resolve_volumes

    resolved = resolve_volumes("cloudflare", volumes, fn_name=fn_name)
    r2_out_bucket: Optional[str] = None
    r2_out_profile: Optional[str] = None
    r2_buckets: list[str] = []
    fuse_mounts: list[dict[str, Any]] = []
    staged_volumes = []

    has_non_out_native = any(
        rv.delivery == "mount" and rv.target != CONTAINER_OUT for rv in resolved
    )
    use_fuse = config.r2_mount_mode == "fuse" or (
        config.r2_mount_mode == "auto" and has_non_out_native
    )

    for rv in resolved:
        if rv.delivery != "mount":
            staged_volumes.append(rv)
            continue
        bucket, _, prefix = rv.source.location.lstrip("/").partition("/")
        if rv.target == CONTAINER_OUT and rv.source.scheme == "r2":
            r2_out_bucket = bucket
            r2_out_profile = rv.source.profile
            if bucket not in r2_buckets:
                r2_buckets.insert(0, bucket)
        if use_fuse or rv.target != CONTAINER_OUT:
            from runplz.storage.runtime import resolve_object_store_endpoint

            prof = get_profile(rv.source.profile) if rv.source.profile else None
            endpoint = resolve_object_store_endpoint(rv.source.scheme, prof, account_id=account_id)
            fuse_mounts.append(
                {
                    "target": rv.target,
                    "bucket": bucket,
                    "prefix": prefix or None,
                    "endpoint": endpoint or "",
                    "readOnly": rv.access == "ro",
                }
            )
        elif bucket not in r2_buckets:
            r2_buckets.append(bucket)

    return tuple(r2_buckets), fuse_mounts, staged_volumes, r2_out_bucket, r2_out_profile


def run(
    app: Any,
    function: Any,
    args: list,
    kwargs: dict,
    *,
    outputs_dir: str = "out",
    detach: Optional[bool] = None,
) -> Any:
    """Dispatch ``function(*args, **kwargs)`` to a Cloudflare Container."""
    repo = app.require_repo_root(context="cloudflare.run()")
    from runplz.config import resolve_backend_config

    config = resolve_backend_config(app, "cloudflare", function)
    instance_type = select_instance_type(function, config)

    detached = config.detach if detach is None else detach
    if not isinstance(detached, bool):
        raise ValueError("detach must be a bool or None.")

    script_rel = Path(function.module_file).resolve().relative_to(repo)
    script_in_container = str(Path("/workspace") / script_rel)
    account_id = _effective_account_id(config)
    effective_timeout = (
        config.max_runtime_seconds if config.max_runtime_seconds is not None else function.timeout
    )

    raw_volumes = dict(getattr(function, "volumes", {}) or {})
    r2_buckets, fuse_mounts, staged_volumes, r2_out_bucket, r2_out_profile = (
        _prepare_cloudflare_volumes(
            raw_volumes, fn_name=function.name, config=config, account_id=account_id
        )
    )
    if detached:
        if r2_out_bucket is None or any(path.startswith("/out/") for path in raw_volumes):
            raise ValueError(
                "Detached Cloudflare runs require an R2 bucket mounted at '/out' "
                "(e.g. volumes={'/out': 'my-r2-bucket'} or storage.volume('r2://my-r2-bucket', "
                "access='rw')) with no nested /out mounts."
            )
        if "RUNPLZ_OUT" in function.env:
            raise ValueError(
                "Detached Cloudflare runs set RUNPLZ_OUT to their own run-specific path."
            )

    from runplz.storage.runtime import (
        build_bootstrap_env,
        function_local_nvme_gb,
        function_outputs,
        resolve_dispatch_secrets,
    )

    _, secret_env = (
        ((), {}) if config.dry_run else resolve_dispatch_secrets(function, args=args, kwargs=kwargs)
    )
    outputs = function_outputs(function)

    container_env = build_bootstrap_env(
        script_path=script_in_container,
        function_name=function.name,
        args=args,
        kwargs=kwargs,
        out_path=CONTAINER_OUT,
        user_env=function.env,
        staged_volumes=staged_volumes,
        outputs=outputs,
        scratch_path="/tmp/runplz-scratch"
        if function_local_nvme_gb(function) is not None
        else None,
        storage_schemes=[rv.source.scheme for rv in staged_volumes],
    )

    if config.dry_run:
        dockerfile_text = render_dockerfile(function.image, repo, fuse_mounts=bool(fuse_mounts))
        worker_src = render_worker_source(
            enable_r2_binding=bool(r2_buckets), enable_fuse_mounts=bool(fuse_mounts)
        )
        content_hash = hashlib.sha256(
            (dockerfile_text + "\x00" + worker_src).encode("utf-8")
        ).hexdigest()
        worker_name = _derive_worker_name(app.name, content_hash, config.worker_name)
        print(
            f"[dry-run] cloudflare: worker={worker_name} instance={instance_type} "
            f"function={function.name} timeout={effective_timeout}s "
            f"detach={detached} r2_buckets={r2_buckets} fuse_mounts={len(fuse_mounts)} "
            f"on_finish={config.on_finish}",
            flush=True,
        )
        return None

    host_out = (repo / outputs_dir).resolve()
    host_out.mkdir(parents=True, exist_ok=True)

    worker = _ensure_deployed(
        app_name=app.name,
        repo=repo,
        image=function.image,
        script_rel=script_rel,
        config=config,
        account_id=account_id,
        outputs_dir=outputs_dir,
        r2_buckets=r2_buckets,
        enable_fuse_mounts=bool(fuse_mounts),
    )

    run_id = uuid.uuid4().hex if detached else uuid.uuid4().hex[:16]
    container_env["RUNPLZ_RUN_ID"] = run_id

    if detached:
        assert r2_out_bucket is not None
        from runplz.backends import cloudflare_runs

        receipt_path, receipt = cloudflare_runs.prepare_run(
            host_out,
            app_name=app.name,
            function_name=function.name,
            bucket_name=r2_out_bucket,
            worker_name=worker.worker_name,
            worker_url=worker.url,
            token_path=_token_store_path(repo, worker.worker_name),
            account_id=account_id,
            profile=r2_out_profile,
            run_id=run_id,
        )
        container_env["RUNPLZ_OUT"] = CONTAINER_OUT + receipt["remote_path"]
        start_body: dict[str, Any] = {
            "instance": instance_type,
            "enableInternet": config.enable_internet,
            "timeoutMs": effective_timeout * 1000,
            "env": container_env,
            "detached": True,
            "r2Prefix": receipt["remote_path"].lstrip("/"),
        }
        if secret_env:
            start_body["secrets"] = secret_env
        if fuse_mounts:
            start_body["fuseMounts"] = fuse_mounts
        _http_request(
            "POST",
            f"{worker.url}/runs/{run_id}/start",
            auth_token=worker.auth_token,
            json_body=start_body,
        )
        receipt = cloudflare_runs.record_launch(receipt_path, launch_state="submitted")
        print(
            f"Cloudflare detached run submitted: {run_id} (worker {worker.worker_name}).\n"
            f"Receipt: {receipt_path}\n"
            f"Inspect: runplz status --outputs-dir {host_out}\n"
            f"Collect: runplz collect --outputs-dir {host_out}",
            flush=True,
        )
        return receipt

    monitor.event("running")
    print(
        f"+ cloudflare run {run_id} on {worker.worker_name} (instance={instance_type})",
        flush=True,
    )

    started = False
    try:
        start_payload: dict[str, Any] = {
            "instance": instance_type,
            "enableInternet": config.enable_internet,
            "timeoutMs": effective_timeout * 1000,
            "env": container_env,
        }
        if secret_env:
            start_payload["secrets"] = secret_env
        if fuse_mounts:
            start_payload["fuseMounts"] = fuse_mounts
        _http_request(
            "POST",
            f"{worker.url}/runs/{run_id}/start",
            auth_token=worker.auth_token,
            json_body=start_payload,
        )
        started = True

        deadline = time.monotonic() + effective_timeout
        offset = 0
        poll_interval = 0.25
        exit_code: Optional[int] = None

        while True:
            _, raw = _http_request(
                "GET",
                f"{worker.url}/runs/{run_id}/logs?offset={offset}",
                auth_token=worker.auth_token,
            )
            payload = json.loads(raw.decode("utf-8"))
            new_offset = int(payload.get("offset", offset))
            chunk_b64 = payload.get("chunk_b64") or ""
            if chunk_b64:
                import base64

                text = base64.b64decode(chunk_b64).decode("utf-8", errors="replace")
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    poll_interval = 0.25
            elif "chunk" in payload and payload["chunk"]:
                sys.stdout.write(str(payload["chunk"]))
                sys.stdout.flush()
                poll_interval = 0.25
            else:
                poll_interval = min(1.5, poll_interval * 1.5)
            offset = new_offset

            if payload.get("status") == "exited":
                raw_code = payload.get("exitCode")
                exit_code = int(raw_code) if raw_code is not None else 1
                break

            if time.monotonic() >= deadline:
                _best_effort_post(worker, f"/runs/{run_id}/kill")
                from runplz.errors import JobTimeoutError

                raise JobTimeoutError(
                    f"Cloudflare job {function.name!r} (run {run_id}) exceeded "
                    f"timeout of {effective_timeout}s and was terminated.",
                    backend="cloudflare",
                    backend_state="TIMEOUT",
                )
            time.sleep(poll_interval)

        def _collect_attached() -> None:
            if r2_out_bucket is not None:
                _http_request(
                    "POST",
                    f"{worker.url}/runs/{run_id}/flush-r2",
                    auth_token=worker.auth_token,
                    json_body={
                        "prefix": f"runplz/{run_id}",
                        "runId": run_id,
                        "exitCode": exit_code,
                    },
                )
                return
            _download_outputs(worker, run_id, host_out, metadata_only=bool(outputs))

        # Collect outputs on both success and failure so partial artifacts survive.
        if exit_code == 0:
            _collect_attached()
        else:
            try:
                _collect_attached()
            except Exception as salvage_exc:
                print(
                    f"[runplz] warning: failed to salvage outputs after error: {salvage_exc}",
                    file=sys.stderr,
                    flush=True,
                )
            from runplz.errors import classify_failure

            raise classify_failure(
                f"Cloudflare job {function.name!r} (run {run_id}) exited with code {exit_code}.",
                exit_code=exit_code,
                backend="cloudflare",
            )
    finally:
        if started and config.on_finish == "destroy":
            _best_effort_post(worker, f"/runs/{run_id}/destroy")
        if not config.keep_worker:
            try:
                _delete_worker(worker.worker_name, account_id)
            except Exception as exc:
                print(
                    f"[runplz] warning: failed to delete worker {worker.worker_name}: {exc}",
                    file=sys.stderr,
                )
    return None


def _split_worker_name(name: str) -> tuple[str, str]:
    if not name.startswith(WORKER_PREFIX):
        return ("", "")
    core = name[len(WORKER_PREFIX) :]
    parts = core.rsplit("-", 1)
    if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{8}", parts[1]):
        return (parts[0], "")
    return (core, "")


def _parse_json_rows(stdout: str) -> Optional[list[dict[str, Any]]]:
    text = stdout.strip()
    if not text or not text.startswith(("[", "{")):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("result", "applications", "instances", "containers"):
            val = data.get(key)
            if isinstance(val, list):
                return [row for row in val if isinstance(row, dict)]
    return None


def _parse_table_rows(stdout: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in stdout.splitlines():
        if WORKER_PREFIX not in line:
            continue
        parts = [p.strip() for p in re.split(r"\s{2,}|\|", line.strip()) if p.strip()]
        name = next((p for p in parts if p.startswith(WORKER_PREFIX)), "")
        if not name:
            continue
        app_id = parts[0] if parts and parts[0] != name else ""
        rows.append({"id": app_id, "name": name, "status": "deployed"})
    return rows


def list_jobs(account_id: Optional[str] = None) -> list[JobRecord]:
    """Enumerate ``runplz-*`` Cloudflare Container applications and active instances."""
    env = _wrangler_env(account_id)
    r = subprocess.run(
        ["wrangler", "containers", "list"],
        env=env,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"`wrangler containers list` failed (rc={r.returncode}). "
            f"stderr: {(r.stderr or '').strip()[:300]}"
        )

    apps = _parse_json_rows(r.stdout)
    if apps is None:
        apps = _parse_table_rows(r.stdout)

    jobs: list[JobRecord] = []
    for app_row in apps:
        name = str(app_row.get("name") or app_row.get("script_name") or "").strip()
        if not name.startswith(WORKER_PREFIX):
            continue
        app_id = str(app_row.get("id") or "").strip()
        app_name, fn_name = _split_worker_name(name)

        active_instances: list[dict[str, Any]] = []
        if app_id:
            inst = subprocess.run(
                ["wrangler", "containers", "instances", app_id],
                env=env,
                capture_output=True,
                text=True,
            )
            if inst.returncode == 0:
                parsed = _parse_json_rows(inst.stdout)
                if parsed:
                    active_instances = parsed

        if active_instances:
            for inst_row in active_instances:
                state = str(inst_row.get("state") or inst_row.get("status") or "running")
                if state.lower() in {"stopped", "destroyed", "terminated", "exited"}:
                    continue
                inst_id = str(inst_row.get("id") or inst_row.get("name") or "")
                location = str(inst_row.get("location") or "").strip()
                status_text = f"{state} ({location})" if location else state
                jobs.append(
                    JobRecord(
                        backend="cloudflare",
                        name=f"{name}/{inst_id}" if inst_id else name,
                        app=app_name,
                        function=fn_name,
                        started=str(inst_row.get("created_at") or ""),
                        status=status_text,
                    )
                )
        else:
            state = str(app_row.get("status") or "deployed")
            if state.lower() in {"deleted", "terminated"}:
                continue
            jobs.append(
                JobRecord(
                    backend="cloudflare",
                    name=name,
                    app=app_name,
                    function=fn_name,
                    started=str(app_row.get("created_at") or ""),
                    status=state,
                )
            )
    return jobs
