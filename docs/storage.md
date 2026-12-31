# Storage, Volumes & Secrets

## The 4-verb `runplz.storage` API

`runplz.storage` keeps the user surface to four verbs plus their descriptor and error types (`StorageRef`, `VolumeSpec`, `OutputDestination`, `PublicationReceipt`, `StorageProfile`, `ObjectInfo`, `StorageError` subclasses):

```python
from runplz import storage

# 1. Serializable reference (works locally and inside remote workers)
src = storage.ref("r2://my-bucket/inputs/data.bin", endpoint_url="https://acct.r2.cloudflarestorage.com")
info = src.stat()
with src.open("rb", offset=0, length=4096) as fh:
    header = fh.read()

# 2. Declarative volume mount or stage/publish input
vol = storage.volume("r2://my-bucket/inputs", access="ro", mode="auto")

# 3. Direct remote output publication (avoids pulling huge files back to your laptop)
out = storage.output("r2://my-bucket/results", include=("*.parquet", "*.json"))

# 4. Reusable named non-secret profile (isolated endpoints & credential prefixes)
storage.profile("mirror", "r2", account_id="acct123", register=True, replace=True)
```

Supported schemes: local paths / `file://`, `s3://`, `r2://`, `b2://`, `gs://`, `https://` / `http://`, `shared://` / `cluster://`, `ssh://` / `sftp://` / `rsync://`, `modal://`, `drive://`.

Core transfers use pure Python stdlib (zero mandatory dependencies). Install `pip install 'runplz[obstore]'` for Rust-speed parallel multipart transfers on S3, R2, B2, and GCS.

## Resuming output publication

Starting with 5.24.2, `publish_outputs` records the selected paths, byte
counts and SHA-256 digests before uploading any files. Each destination's
`inventory` describes the intended delivery, while `files` lists the objects
verified so far. A failed transfer keeps its original inventory.

```python
from runplz.storage.publication import read_publication_receipt, resume_publication

receipt = read_publication_receipt(".runplz/publication.json")
retry = resume_publication(receipt, [mirror], durable_source_destination="archive")
if not retry.delivery_ok:
    print(retry.destination("mirror").error)
```

The root names `.runplz/` and `.runplz-manifest.json` are reserved for
Runplz. Republishing a directory skips both and writes a new manifest last.
Nested files with the same name are ordinary artifacts. Filenames containing
`#`, `?` or literal percent escapes survive a receipt round trip.

When the worker and the owner of the output directory have different
user IDs, runplz writes the worker's metrics, publication, result and
cache JSON files under `.runplz/` with mode `0644`. This lets the host
collect them from a root Docker container. Keep the output directory
private if the return value is sensitive. The worker leaves permissions
on user artifacts and launcher records alone.

Each selected file and manifest needs its own path. Runplz checks the
entire layout before the first write, including destinations omitted from
a retry. Local, worker and shared filesystem paths are compared on the
publishing worker after resolving mount mappings and symlinks. When local names differ
only in case or normalization, Runplz checks the destination filesystem.
Nested destinations are fine when their files and manifests remain distinct. New manifests
retain the compute exit code for recovery after the worker exits.

Use the original destination specifications. You can retry a subset by
name. Runplz checks the resolved attempt prefix, named storage profile,
volume identity, run isolation, filters, required flag and retention settings
before writing anything. Older receipts remain readable for collection.
From 5.25.1 onward the receipt also binds a named profile to its endpoint,
account, and declared mount or SSH configuration. Credentials can rotate.
Unprofiled S3, R2 and B2 references also bind retries, expiry and cache
entries to the resolved service endpoint in 5.25.8. Refill these caches
online after upgrading. Republish older unprofiled deliveries to a new
attempt if you need to resume them. Custom S3 endpoints cannot opt into
automatic deletion through environment variables.
If a receipt lacks the original inventory, selection or required profile
identity, publish again from the complete output directory to a fresh attempt.

For each requested destination previously marked published, resume checks
the current manifest and every recorded file, including pinned versions.
A missing or changed object raises `StorageConflictError` before any repair
writes. Omitted destinations keep their previous receipt status. Include
all required destinations when checking an entire delivery. Providers
without trustworthy checksums may need to read the files again.

Pass `out_dir=...` to retry from the worker. Otherwise Runplz prefers a
complete retained archive and can fill gaps from filtered archives.
An explicit `durable_source_destination` limits recovery to that archive
and verified files already at the target. The manifest is committed only
when the full original selection is verified. A retry can reuse matching
files under `fail` and `skip_verified`. Only `conflict_policy="overwrite"`
permits replacing different content or a conflicting manifest.

Object-store destinations that share a service endpoint and object key
must use separate payload and manifest paths, even if the profiles differ
in project or signing settings. Retry still checks the original profile.

GCS rewrites follow continuation tokens through completion and report the
returned generation. For digest-pinned S3 and GCS copies, Runplz verifies a
staged file before writing, including copies within one account.
Cross-provider copies use temporary disk space for one verified file per
active transfer. Lower `max_workers` or set `TMPDIR` on the recovery host
when scratch space is limited. Local transfers stage beside the destination
and hash in 64 KiB blocks. Conditional creates use a hard link and version
updates use a directory lock shared by Runplz writers. Use a POSIX filesystem
that supports hard links and `flock`. External writers must coordinate
separately. Treat version strings as opaque and use the value returned by
`stat()` or `put()` for `if_match`.

## Download behavior

When `overwrite=False`, single-file downloads commit with an exclusive
create. Concurrent downloads to one absent path have one winner. The losing
writer raises `StorageConflictError` and removes its own staging file.
Use a local filesystem supporting hard links for these downloads.
HTTPS `materialize()` streams into a sibling staging file in 64 KiB blocks,
checks the advertised length and any requested digest, then commits.
For HTTP and HTTPS, use the exact version from `stat()` to pin a read.
The final response must include the matching ETag or, when the server
provides no ETag, the matching Last-Modified value. Whole-object S3
downloads also reject partial responses and mismatched declared lengths.
S3 range reads require a valid Content-Range and reject a conflicting
response version. GCS checks generation headers and the declared
download size before committing. Copies without a stable source version
or digest use a single streaming download, including when the size is known.

An SFTP directory sync fails if its source is missing or unreadable.
An accessible empty directory is a valid zero-file transfer.

## Input cache

`runplz.storage.https.InputCache` binds a single input to its resolved
local path or named storage configuration. Rotating credentials preserves
the key. Changing a mount mapping, endpoint or relative path's working
directory can select a different entry.

**Before going offline**, refill affected cache entries once online.
An upgrade can skip older entries whose origin or byte ranges cannot be
verified. Apply every row that matches your previous
version.

| Upgrading from | Inputs to refresh |
|---|---|
| Before 5.25.2 | All single-input entries |
| Before 5.25.8 | S3, R2 and B2 references configured through the environment |
| Before 5.25.9 | HTTP, HTTPS, S3, R2, B2 and GCS references without a pinned digest |

Runplz checks the total size declared by each range against the original
metadata and later responses. The S3 version ID `null` can change in place.
An unbudgeted fetch reads it in one stream and never resumes a partial
from that version.

A partial download resumes only when its version, total size, byte count
and SHA-256 of the saved prefix match the checkpoint. Older partials
without this checksum restart. Each range must match the selected version and
cover the requested bytes for a known-length file. An HTTPS response with
no declared length streams directly into the cache staging area on a
fresh, unbudgeted fetch. To detect changes beyond the guarantees of a
server's validators, supply a SHA-256 digest.

With `https_profile(..., allow_full_fallback=True)`, a fresh unbudgeted
cache fill or copy uses a single streaming GET. A verified partial still
resumes by range. If the server stops serving ranges, Runplz discards the
prefix and streams the whole object once. The transfer count includes any
ranges downloaded during that attempt. The default remains strict.

`max_bytes_this_attempt` limits a single-reference fetch. When a server
ignores a range request, a budgeted HTTPS fetch refuses full fallback even
when enabled on the profile. Standard S3 and GCS range reads check the
response status before consuming any data. A verified
`MirrorSet` cache hit needs no transfer. On a miss, a budgeted mirror
fetch raises `StorageUnsupportedError` before contacting any mirror
because the transfer API cannot count bytes spent on failed mirrors.

## Upload verification

The standard S3 driver checks the ordered upload bytes against the
preflight size and SHA-256 before completing multipart uploads. Part
retries reuse the same bytes. It checks multipart completion and copy
responses for XML errors even on HTTP 200. A rejected upload cannot
produce a successful publication manifest.

The optional obstore adapter uploads paths and streams from a private
verified snapshot. Allow temporary disk space for one copy per active
upload. The adapter removes each snapshot after success or failure.

## Conditional SSH and SFTP writes

With 5.24.3 or newer, the SSH storage provider stages each `put()` in a
unique file beside the destination and verifies its SHA-256 on the remote
host. Both rsync and SFTP use the same commit procedure. The storage host
needs SSH command access, Python 3 and a POSIX filesystem supporting hard
links, atomic rename and directory `flock`.

```python
from runplz import storage

target = storage.ref("ssh://storage.example.org/results/state.json")
created = target.put(b'{"step": 1}', if_none_match=True)
updated = target.put(b'{"step": 2}', if_match=created.version)
```

`if_none_match=True` and `overwrite=False` require an absent destination.
`if_match` requires the version returned by a previous `put()` or `stat()`.
A competing create, missing update target or stale version raises
`StorageConflictError`. Versions identify the current file. Pinning a
version detects replacement but does not retain historical copies.
The lock coordinates Runplz single-file writers. Other tools and bulk
rsync operations need separate coordination.

Runplz retries staging transfers. If the SSH connection drops during
commit, the file may already be in place. Check the destination before
retrying. Cleanup targets only this upload's staging file and can leave
it behind if the host becomes unreachable.

## Verified GCS downloads

Install runplz 5.9.0 or newer **on the worker** that reads the object.
The built-in GCS provider accelerates large downloads when the reference
includes a specific generation and expected SHA-256.

```python
from runplz import storage

source = storage.ref("gs://example/handoff.bin", version=generation, digest=expected_sha256)
result = source.materialize("handoff.bin")
if result.verified_digest == expected_sha256:
    consume(result.local_path)
```

Use a positive decimal string for `generation` and `sha256:` followed by
64 hex digits for `expected_sha256`. A file resolved from a publication
receipt can already carry both. Selective collection also uses the version
recorded in the receipt. If the generation has disappeared, the read fails.

The provider requests [metadata and media for the same generation](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/get).
For unencoded objects of at least 64 MiB it requests 16 MiB ranges. Each
response must be HTTP 206 with the exact byte interval and total. It also
checks the returned generation and content length when present. A transient
failure gets up to two retries of the affected range. Missing objects,
access failures, ignored ranges or invalid data fail the download. Small
files and [encoded objects subject to transcoding](https://docs.cloud.google.com/storage/docs/transcoding)
use one stream. Unpinned reads and reads without digest verification keep
their existing path.

### Limits and cancellation

The following settings apply to the built-in streaming GCS provider.
Set environment limits before the first transfer in each worker process.

| Setting | Default | Scope |
|---|---:|---|
| `max_concurrency` on a GCS storage profile | 4 | Per object. Use 1 to force one stream |
| `RUNPLZ_GCS_TRANSFER_CONCURRENCY` | 8 | Shared across simultaneous downloads and uploads, from 1 to 64 |
| `RUNPLZ_GCS_TRANSFER_BYTES` | 134217728 | Shared payload buffers in bytes, at least 262144 |

A range reserves its part and a 256 KiB read buffer until its bytes have
been hashed and written in order. When the first range stalls the window
stops growing. A budget too small for two ranges selects one stream.
These limits cover provider payload buffers. Caller-owned inputs, network
stack overhead, other processes, `open()` and optional third-party transfer
engines have separate memory requirements.

Pass `cancel=threading.Event()` to a GCS `materialize` call and set the
event from another thread to cancel. Cancellation is cooperative. A socket
read already in progress can take until its timeout. Cancellation raises
`concurrent.futures.CancelledError` before publication. The provider removes
the temporary file and preserves the previous destination on failure.

### Interpreting results

The built-in reader hashes in order while writing, then verifies before
atomic publication. `digest` is the computed SHA-256. A nonempty
`verified_digest` means the bytes matched the supplied digest, including
when an existing file was checked and reused. Callers can skip a second
scan of that file until it changes. The worker cache still hashes later hits.

* `bytes_written` gives the final file size. `bytes_transferred` counts
  media bytes consumed, including partial retries and zero on a cache hit.
* `transfer_seconds` measures wall time including admission, metadata,
  retries, hashing and disk writes. `verification_seconds` measures time
  hashing, which can overlap other requests. A skipped download reports
  zero transfer time and the time spent verifying the existing file.
* `peak_concurrency` counts simultaneous media requests for that object.
  `retries` counts extra range requests. These counters contain no URLs
  or credentials. Other providers may omit optional measurements.

### Comparing one and two objects

From a source checkout, run `python -m examples.benchmark_gcs --repeats 3`
for a loopback comparison with synthetic 96 MiB objects and an artificial
2 ms delay per 256 KiB per stream. This measures the reader under controlled
latency. It cannot predict GCS throughput.

For a same-region comparison, use a worker near the bucket with at least
120 GiB of free scratch space plus filesystem overhead. Provide two distinct
60 GiB inputs in a private JSON array. Each entry needs `uri`, `generation`
and `digest` strings as above. Use ordinary GCS credentials on the worker.
Run the following command from the checkout.

```bash
python -m examples.benchmark_gcs --manifest inputs.json --directory /scratch
```

Each trial downloads the first object alone and both objects concurrently
with per-object limits of one and four, for 360 GiB of reads per trial.
Normal cloud charges can apply. Trials alternate the ordering of the two
limits. The script removes its temporary copies and prints JSON measurements
without the input names. Compare the median wall times and inspect each
object's verification time, retries and peak concurrency.

## Cloudflare R2 & custom S3 endpoints

Any of three ways works identically across all 9 backends:

1. **Inline `endpoint_url=`** on `storage.ref()`, `storage.volume()`, or `storage.output()` — automatically registers a deterministic non-secret profile propagated via `RUNPLZ_STORAGE_PROFILES`.
2. **Environment variables** — automatically forwarded (non-secret vars only) when the scheme is referenced:
   - `r2://`: `R2_ENDPOINT_URL`, `CLOUDFLARE_ACCOUNT_ID`, or `R2_ACCOUNT_ID`
   - `s3://`: `AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`, `AWS_REGION`, `AWS_DEFAULT_REGION`
   - `b2://`: `B2_REGION`
3. **Named profile** — `storage.profile("my-r2", "r2", endpoint_url="https://...", register=True)`.

## Safe runtime secrets & automatic credential forwarding

Never put credentials in `@app.function(env=...)` (which is persisted in `run.json` and command logs). Instead:

- Declare arbitrary secrets with `@app.function(secrets=("MY_API_KEY",))` — resolved from your submitter environment at dispatch time (fails fast if unset).
- For non-anonymous `r2://`, `s3://`, `b2://`, `gs://`, and authenticated `https://` volumes/outputs/RPC refs, `runplz` **automatically forwards** matching credentials found in the submitter environment (`R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY`, `AWS_*`, `B2_*`, `GCS_ACCESS_TOKEN`, `GOOGLE_OAUTH_ACCESS_TOKEN`, or `GOOGLE_APPLICATION_CREDENTIALS` `authorized_user` ADC JSON) through each backend's redacted secret channel:
  - **Local Docker:** `-e KEY` in argv (values passed only via child process env)
  - **SSH / Brev / GCP / AWS / Slurm:** `0600` ephemeral remote secrets file written over stdin and scrubbed on `EXIT`
  - **Modal:** `modal.Secret.from_dict(...)` (no literal secrets in generated `.py`)
  - **Colab:** `0600` ephemeral `secrets.json` scrubbed after load
  - **Cloudflare:** encrypted Worker `secrets` payload

If submitter credentials are absent, auto-forwarding is a no-op so cloud workers can authenticate via EC2/ECS/GCE IAM metadata servers. Private profiles never silently downgrade to anonymous requests; use `anonymous=True` explicitly for public buckets.

## Repository staging & transfer exclusions

Before allocating a worker, GCP, AWS, Brev and SSH dispatch check that the
entry script exists under `repo_root` and will be included in the upload.
If the repository root is under an ignored directory, run
`git check-ignore -v path/to/job.py` from the enclosing worktree. Track
the intended sources or move the job to a standalone source directory.
Runplz rechecks the selection at upload time.

From a Git worktree, `runplz` stages tracked files plus non-ignored untracked files, honoring `.gitignore` and `.git/info/exclude`. To keep local secrets off remote boxes, these patterns are **always** excluded from host → remote transfers (even if tracked):

`.env`, `.env.local`, `.env.*.local`, `.env.production`, `.env.development`, `*.pem`, `*.key`, `id_rsa`, `id_rsa.*`, `id_ed25519`, `id_ed25519.*`, `credentials.json`, `.aws`, `.ssh`, `.netrc`, `.git-credentials`

## Import semantics inside remote workers

`runplz.bootstrap` imports your script by file path with two directories on `sys.path`:
1. **The staged repo root** (`sys.path[0]`, searched first)
2. **The script's own directory** (appended after stdlib and site-packages, so sibling helper modules import cleanly without shadowing stdlib modules)

## Outputs & `$RUNPLZ_OUT`

Anything written under `os.environ["RUNPLZ_OUT"]` syncs back to `--outputs-dir` (default `./out/`). For large or durable outputs:
- Declare `@app.function(outputs=storage.output("r2://..." | "gs://..." | "s3://..."))` so the worker uploads directly from the compute host and only `.runplz/publication.json` returns to your laptop.
- On Modal without `outputs=`, `/out` returns as a tarball capped at 256 MB (warns at 200 MB); mount `volumes={"/out": "my-modal-vol"}` for larger results or `--detach`.

## Advanced submodules

Provider classes, offline transfer planners, verified HTTPS mirror caches, and cluster filesystem routing live in dedicated submodules (`runplz.storage.object_store`, `runplz.storage.planning`, `runplz.storage.https`, `runplz.storage.cluster`, `runplz.storage.publication`, `runplz.storage.collection`, `runplz.storage.volumes`).

### Composite upload retention

When `RUNPLZ_GCS_COMPOSITE_PARTS` is set to 2–32, call
`fn.plan("gcp", preflight=True)` or use `runplz plan gcp ... --preflight`
before staging large files. The function environment overrides the submitter
setting. Regular planning stays offline. Metadata preflight reads the
destination bucket's soft-delete policy once per bucket and storage profile
using the profile credentials. A `gcs_soft_delete:<bucket>` warning in
`checks` means temporary parts could remain billable after deletion. It does
not block the job. Set the part count to zero or choose a scratch bucket
with a reviewed retention policy. Preflight never changes bucket policy.

`inventory.bucket_location(scope, bucket)["soft_delete_retention_seconds"]`
exposes the same policy on scoped GCS reads. Zero means explicitly disabled.
Missing, unreadable or malformed policies yield `None` and trigger the
advisory during composite upload preflight. See Google's
[bucket metadata reference](https://docs.cloud.google.com/storage/docs/json_api/v1/buckets).

## Publish large GCS files in parallel

Set `RUNPLZ_GCS_COMPOSITE_PARTS=4` in worker env to opt in. Without this
setting GCS uses its ordinary upload path. Choose 2–32 components for
files above the multipart threshold (64 MiB by default), up to 128 GiB
per file. Allow up to one extra copy per in-flight file in the destination
bucket. The JSON driver uses generation conditions on each temporary
object, checks server-supplied component checksums against the bytes used
to compute the file SHA-256, then [composes pinned generations](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/compose).
Uploads share the worker transfer budget. Each file uses at most eight
upload threads. The final manifest is committed after verified publication.
Resuming with `skip_verified` rechecks a pinned generation by reading its
bytes. This incurs reads. The driver tries to remove only its own temporary
generations, including on failure. Check bucket lifecycle rules for crashes
or permission loss. [Retention and soft deletion](https://docs.cloud.google.com/storage/docs/parallel-composite-uploads)
can retain chargeable data. Use a bucket where temporary writes, reads,
composition and deletion are permitted.

With telemetry enabled, `future.events()` includes throttled publication
updates. The publication receipt's `progress` includes acknowledged payload
bytes, timestamp of last progress, retries and times in seconds. Durations
measure work and may overlap. Upload time includes provider-side verification
and retries. Counters are provisional until the manifest succeeds.

### Reproduce the offline comparison

From the repository with the test dependencies installed, save this script
as `/tmp/compare_upload.py`, then run
`PYTHONPATH=. python /tmp/compare_upload.py 0` and
`PYTHONPATH=. python /tmp/compare_upload.py 4` in separate processes.

```python
import resource, runpy, sys, tempfile, time
from pathlib import Path
from runplz.storage.object_store import GCSProvider

fake = runpy.run_path("tests/test_composite.py")
store = fake["Store"](delay=0.04)
parts = int(sys.argv[1])
provider = GCSProvider(transport=store, multipart_part_size=8*1024**2)
with tempfile.TemporaryDirectory() as d:
    path = Path(d)/"synthetic"
    with path.open("wb") as f:
        f.truncate(512*1024**2)
    start, cpu = time.monotonic(), time.process_time()
    info = provider.put(fake["REF"],path,profile=fake["PROFILE"],overwrite=False,composite_parts=parts)
    seconds = time.monotonic()-start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(parts, round(seconds,2), round(time.process_time()-cpu,2),
          round(512/seconds,1), round(rss/(2**20 if sys.platform=="darwin" else 1024),1),
          {k:store.actions.count(k) for k in ("POST","PUT","DELETE")})
```

One macOS run with 512 MiB, 8 MiB chunks and a simulated 40 ms delay per
PUT produced these results. The transport computes checksums in process.
This measures sensitivity to latency and excludes real network costs.

| Parts | Seconds | CPU seconds | MiB/s | Peak RSS MiB | POST / PUT / DELETE |
|---|---|---|---|---|---|
| Sequential | 4.62 | 1.33 | 110.9 | 44.1 | 1 / 64 / 0 |
| 4 | 2.20 | 2.15 | 232.6 | 73.7 | 5 / 64 / 4 |
