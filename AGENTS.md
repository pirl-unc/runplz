## Golden Rules

1. **Never commit to `main`.** Always `git checkout -b <feature-branch>` before editing. Land via PR.
2. Bump `runplz/version.py` in every PR, including documentation changes. Commit and push the bump with the PR. `deploy.sh` takes no version argument.
3. Wait for green CI. After merge, run `./deploy.sh` from clean `main`. It runs lint and tests, builds and uploads via Twine, then creates and pushes the release tag. Verify the version on PyPI.
4. **File problems as issues, don't silently work around them.** If you hit a bug here or in a sibling openvax/pirl-unc repo, open a GitHub issue on the correct repo and link it from the PR.
5. **After a PR ships, look for the next block of work.** Read open issues across the relevant openvax / pirl-unc repos, group by dependency + urgency. Prefer *foundational* changes that unblock multiple downstream improvements; otherwise chain the smallest independent improvements.

---

## Before Completing Any Task

Before considering any code change complete, you MUST:

1. **Run `./format.sh`** - Auto-format all code
2. **Run `./lint.sh`** - Verify linting passes (this runs `ruff check`, `ruff format --check`, and `ty check --error-on-warning`)
3. **Run `./test.sh`** - Verify all tests pass

Do not tell the user you are "done" or that changes are "complete" until all three of these pass.

## Scripts

Before merging, compare the proposed version with the latest base and published
release, check downstream compatibility and run the release checks in a repository-local
environment. Recheck the version and CI if the base changes.

- `./format.sh` - Formats code with ruff (run this first)
- `./lint.sh` - Checks linting and formatting (must pass). **Always use this for linting if it exists.**
- `./test.sh` - Runs pytest with coverage (must pass)
- `./deploy.sh` - Deploys to PyPI (gates on lint.sh and test.sh). **Always use this for deploying if it exists.**
- `./develop.sh` - Installs package in development mode (with `[dev]` extras)

## Code Style

- Use ruff for formatting and linting
- Configuration is in `pyproject.toml` under `[tool.ruff]`
- Line length: 100 characters
- Target Python version: 3.10+

## Project Scope

`runplz` is a **backend-agnostic job harness**. The only things that belong
in this repo are:

- The `App`, `Function`, `Image` and backend configuration APIs.
- Backend drivers under `runplz/backends/` (see the [README](README.md) for supported targets).
- The `bootstrap.py` in-container loader (`_bootstrap.py` stays as the
  legacy wire path backends emit; see that module's docstring).
- The `runplz` CLI entry (`cli.py`).
- Tests and offline examples.

Anything domain-specific (ML-training details, scientific pipelines,
biology libraries, project-level config) should live in the downstream
repo that depends on `runplz`, not here.

Rule of thumb: **if I remove all domain references, the repo should still
make sense.** No hardcoded references to mhcflurry, openvax datasets,
mhcgnomes types, etc.

---

## Planning and lesson history

Keep a routine fix, its reproducer and verification in the issue or PR. Before changing
a public contract, migrating data, coordinating dependent PRs or handing work off,
add an issue-titled section to `tasks/todo.md`. Record the owner, goal, dependencies,
approach, acceptance tests and next step. Update the last verified step as work proceeds.
Link the final PR and evidence. Revise the plan if an assumption fails.

Search `tasks/lessons.md` by component and symptom before starting. Create the file
on the first durable correction or recurring failure. Append a dated entry headed
`YYYY-MM-DD · component · symptom` with the cause, scope, new practice and a link
to the test, issue or run that supports it. Keep one-off choices in their PR.
Link a reversal both ways with “supersedes” and “superseded by” and preserve the
old reasoning. Use `git log -p -- tasks/lessons.md` to trace changes. Promote an
explicit standing preference or repeated lesson into this guide or a regression test.

## Public names and examples

Keep the API domain-neutral and readable to computational biologists and immunologists
who run jobs without managing infrastructure. Prefer `worker_count` to `nw` and
`timeout_seconds` to `tau`. Use established scheduler terms, expand unfamiliar
abbreviations and keep provider-specific controls in the relevant backend.

Keep reusable behavior in small public Python functions with NumPy-style docstrings.
Let the CLI parse arguments and call the same API with the same defaults. Reuse
existing library functions. Use module loggers, give actionable errors for invalid
inputs and test observable behavior with plain pytest functions, small realistic
fixtures and a regression case for each bug.

## Local checks

On a laptop, run one heavy suite at a time. Check available memory and existing
workers first. Use `TEST_SH_MAX=1 ./test.sh` under load. Keep the wrapper's memory
and load checks enabled and avoid unbounded `pytest -n auto`.

## Experiments and benchmarks

1. Search `experiments/experiment_log.md` by question and dataset. Read the linked
   baseline and latest failed or negative run. Check whether inputs, split, metric
   and compute budget match. Record what makes a repeat useful.
2. For a new comparison, create `experiments/YYYY-MM-DD_HHMM_agent_slug/README.md`
   before launch. State the question, baseline run ID, one change, primary metric,
   success threshold, budget and stop condition. Keep routine test output in the PR.
3. Save the command, commit, dependencies, hardware and seeds. Use a readable
   `manifest.tsv` with one row per input, including source, release, checksum, split,
   filters, counts and units. Smoke-test on a small subset, then run the control
   and candidate with matched inputs and resources.
4. Save artifact links, costs, failures and per-run results. Compare paired changes
   and variation, flag confounders and say what would change the conclusion. Prepend
   one entry per family to the log, creating it as needed. Include date, question,
   baseline, result with units, decision, next test and a link to the README.

## Backend-specific notes

- **local**: assumes a functioning `docker` on the dev machine. Uses
  `docker info` to auto-detect NVIDIA runtime.
- **brev**: assumes `brev` CLI is installed and the user has run
  `brev login`. Two provisioning modes — `vm` (full Brev-managed
  VM + docker) and `container` (box IS the specified container image).
  `BrevConfig(use_docker=False)` is a legacy VM-mode escape hatch.
- **modal**: is installed with Runplz. Use `modal setup` to configure it.
  Generates a per-invocation Python file at module scope and shells to
  `modal run` to avoid `serialized=True` Python-version pinning.
- **ssh** runs on an existing remote host.
- **gcp** and **aws** provision Compute Engine and EC2 instances respectively.
- **colab** uses the `colab` CLI to provision a runtime.
- **cloudflare** runs CPU jobs in Cloudflare Containers.
- **slurm** submits batch jobs with `sbatch`, locally or over SSH.
