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
