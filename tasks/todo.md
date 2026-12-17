# Active Tasks

Keep this checklist focused on active and upcoming work (#202). Completed PR
reviews belong on their PRs; durable operational rules live in
`tasks/lessons.md`.

## Current Queue

- [x] [#177](https://github.com/pirl-unc/runplz/issues/177): Selective detached-run artifact collection with size preflight and disk headroom checks.
- [x] [#212](https://github.com/pirl-unc/runplz/issues/212): Cluster filesystems and SSH/SFTP/rsync transfers independent of the compute host.
- [x] [#213](https://github.com/pirl-unc/runplz/issues/213): Bounded HTTPS reads, verified mirrors, and resumable input caching.
- [x] [#214](https://github.com/pirl-unc/runplz/issues/214): Offline transfer planning, preflight checks, and policy enforcement.
- [x] [#215](https://github.com/pirl-unc/runplz/issues/215): Direct remote output publication, integrity verification, and recovery.
- [x] [#230](https://github.com/pirl-unc/runplz/issues/230): Streamline storage API and wire `volumes=`/`outputs=`/profiles across all 8 backends.
- [x] [#231](https://github.com/pirl-unc/runplz/issues/231): Unify `runplz collect` and run-lifecycle dispatch across all backends.
- [x] [#232](https://github.com/pirl-unc/runplz/issues/232): Cloud IAM metadata-server authentication for S3 and GCS storage providers.
- [x] [#238](https://github.com/pirl-unc/runplz/issues/238): Transparent `StorageRef` / `PublicationReceipt` serialization in `.remote()` / `.map()`.
- [x] [#239](https://github.com/pirl-unc/runplz/issues/239): Per-shard retries on `Function.map` / `starmap` and opt-in live cloud smoke suite.
- [x] [#237](https://github.com/pirl-unc/runplz/issues/237): Safe runtime secret forwarding across all backends (`@app.function(secrets=...)`).
- [x] [#236](https://github.com/pirl-unc/runplz/issues/236): Streaming downloads and multipart/resumable uploads in `object_store.py`.
- [x] [#244](https://github.com/pirl-unc/runplz/issues/244): Structured return values from `Function.remote()` and `Function.map()`.
- [x] [#245](https://github.com/pirl-unc/runplz/issues/245): Optional `obstore` runtime acceleration and concurrent multipart/publication uploads.
- [x] [#246](https://github.com/pirl-unc/runplz/issues/246): HPC Slurm batch scheduler backend with rootless Apptainer/Singularity runtime.
- [x] [#252](https://github.com/pirl-unc/runplz/issues/252): Colab `--detach` and `status`/`tail`/`kill`/`collect` lifecycle parity.
- [x] [#253](https://github.com/pirl-unc/runplz/issues/253): Colab Google Drive and cloud FUSE (`rclone`/`gcsfuse`) mount support.
- [x] [#256](https://github.com/pirl-unc/runplz/issues/256) / [#260](https://github.com/pirl-unc/runplz/issues/260): Per-function backend config overrides across all backends + Slurm GPU/CPU partition/QoS auto-routing + `#SBATCH` directive placement fix.
- [x] [#258](https://github.com/pirl-unc/runplz/issues/258): Shared `prepare_fanout()` hook + Slurm Apptainer/Singularity `.sif` pre-pull/locking + Local/SSH image build deduplication.
- [x] [#259](https://github.com/pirl-unc/runplz/issues/259): Unified peak RSS, CPU time, walltime, and GPU VRAM telemetry in job receipts across all backends.
- [x] [#257](https://github.com/pirl-unc/runplz/issues/257): Typed failure taxonomy + OOM/timeout/preemption retries with memory & timeout escalation on `.remote()` and `.map()` across backends.
- [x] [#265](https://github.com/pirl-unc/runplz/issues/265) / [#267](https://github.com/pirl-unc/runplz/issues/267): Non-blocking `Function.spawn()` / `RemoteFuture` / `runplz.gather()` for concurrent heterogeneous DAG waves across all backends + Slurm `outputs_dir` relative-to-`repo_root` parity fix.
- [x] [#266](https://github.com/pirl-unc/runplz/issues/266): First-class Cloudflare R2 / custom S3 endpoint support, safe credential forwarding (including GCS ADC), and `local_nvme_gb` / `RUNPLZ_SCRATCH` across all backends.
- [x] `v5.0.0` API & docs cleanup: group retry/escalation kwargs into `Retries(...)` (23 → 16 `@app.function` kwargs), remove `num_gpus` and overdue 3.x shims (`_entrypoint`, `_repo_root`, `brev` 3.20 forwarding, `_ssh_common.py`), trim `runplz.storage.__all__` (130 → 22), and split concise `README.md` + `docs/`.
- [x] [#271](https://github.com/pirl-unc/runplz/issues/271) / [#275](https://github.com/pirl-unc/runplz/issues/275): Non-interactive Colab OAuth re-attach hardening + `apt-get` skip-if-installed & transient exit-100 retries.
- [x] [#272](https://github.com/pirl-unc/runplz/issues/272): Cross-backend ordered GPU fallback (`gpu=[...]`), fast capacity failover, and worker `RUNPLZ_GPU` / `RUNPLZ_GPU_VRAM_GB` env vars.
- [x] [#273](https://github.com/pirl-unc/runplz/issues/273) / [#274](https://github.com/pirl-unc/runplz/issues/274): Always-written session receipts + shared periodic/SIGTERM output & checkpoint sync (`Retries(checkpoint_uri=...)`, `RUNPLZ_ATTEMPT`).
