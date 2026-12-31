"""`runplz` CLI.

Usage:
    runplz hardware [--runtime RUNTIME]
    runplz local <script.py>
    runplz brev --instance my-gpu-box <script.py>
    runplz ssh  --host gpu.example.com <script.py>
    runplz modal <script.py>
    runplz ps [local|brev|modal|ssh|gcp|aws] [--host <host>] [--region <r>]
    runplz tail [--outputs-dir <path>] [--host <host>] [--run-id <id>] [-n N] [-f]
    runplz status [--outputs-dir <path>] [--host <host>] [--run-id <id>]

Separate job flags from run options with -- when a flag has both meanings.
Use runplz BACKEND SCRIPT --help to inspect the job parameters.

    @app.local_entrypoint()
    def main(steps: int = 100, dataset: str = "small"): ...

    runplz local script.py --steps=1000 --dataset=big

Supported types: str, int, float, bool (--flag for True, --no-flag for
False, --flag=true/false/yes/no/1/0 for explicit). Optional[T] is
treated as T; default values on the entrypoint params become optional.

Loads the user's script, finds its @app.local_entrypoint, sets the backend,
and invokes it.
"""

__all__ = ["main"]


import argparse
import importlib.util
import inspect
import io
import json
import sys
import typing
import warnings
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from runplz.app import repo_root_for
from runplz.backends import listing, registry
from runplz.backends.listing import JobRecord


def main(argv=None):
    # Line-buffer stdout/stderr so subprocess output and Python prints interleave
    # correctly when the user is tailing a log file or piping through tee.
    # Without this, block buffering kicks in under `| tee` or `> file`, and
    # prints like "+ rsync ..." land minutes late, making logs unreadable.
    try:
        getattr(sys.stdout, "reconfigure")(line_buffering=True)
        getattr(sys.stderr, "reconfigure")(line_buffering=True)
    except (AttributeError, io.UnsupportedOperation):
        pass

    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "experiments":
        return _experiments_main(argv_list[1:])
    if argv_list and argv_list[0] == "hardware":
        from runplz.hardware import discover

        parser = argparse.ArgumentParser(
            prog="runplz hardware", description="Inspect locally visible accelerators."
        )
        parser.add_argument("--runtime", choices=("cuda", "rocm", "level-zero", "metal"))
        parser.add_argument("--json", action="store_true", help="Emit compact JSON.")
        options = parser.parse_args(argv_list[1:])
        print(json.dumps(discover(runtime=options.runtime), indent=None if options.json else 2))
        return 0
    if argv_list and argv_list[0] == "group":
        return _group_main(argv_list[1:])
    if argv_list and argv_list[0] == "ps":
        return _ps_main(argv_list[1:])
    if argv_list and argv_list[0] in ("tail", "logs"):
        return _tail_main(argv_list[1:])
    if argv_list and argv_list[0] == "status":
        return _status_main(argv_list[1:])
    if argv_list and argv_list[0] == "collect":
        return _collect_main(argv_list[1:])
    if argv_list and argv_list[0] == "plan":
        return _plan_main(argv_list[1:])
    if argv_list and argv_list[0] == "doctor":
        return _doctor_main(argv_list[1:])
    if argv_list and argv_list[0] in ("kill", "cancel"):
        return _kill_main(argv_list[1:], prog=argv_list[0])

    # Split before argparse can consume job flags or drop the separator
    # differently depending on where the last run option appeared.
    boundary = argv_list.index("--") if "--" in argv_list else len(argv_list)
    run_args = argv_list[:boundary]
    job_args = argv_list[boundary + 1 :]
    show_help = any(arg in ("--help", "-h") for arg in run_args)
    p = argparse.ArgumentParser(
        prog="runplz",
        description="Run a Python function on a chosen backend.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Commands
  plan                Preview placement, transfers and cost
  doctor, hardware    Check setup or inspect local accelerators
  ps, status, group   List jobs, inspect a run or follow a group
  tail (logs)         Stream logs
  kill (cancel)       Stop a run
  collect             Fetch detached outputs
  experiments         Publish or reindex a GCS experiment archive

Use runplz COMMAND --help for command options.
Use runplz BACKEND SCRIPT --help for job arguments.
Pass job arguments after -- when a name also belongs to runplz.
Example: runplz local job.py --stage train -- --stage preprocess""",
        allow_abbrev=False,
    )
    p.add_argument("backend", choices=list(registry.names()), nargs="?" if show_help else None)
    p.add_argument(
        "script",
        nargs="?" if show_help else None,
        help="Job script defining an App with one function or a local entrypoint.",
    )
    p.add_argument(
        "--outputs-dir",
        default="out",
        help="Host directory to collect outputs into (default: out/).",
    )
    p.add_argument(
        "--instance",
        help=(
            "[brev] Brev instance name. Omit for ephemeral mode: runplz "
            "auto-creates a box sized to your function's specs and deletes "
            "it on exit."
        ),
    )
    p.add_argument(
        "--host",
        help="[ssh|slurm] SSH endpoint (hostname, user@host, or ~/.ssh/config alias).",
    )
    p.add_argument(
        "--gpu",
        help=(
            "Override GPU spec for this run (e.g. 'L4', 'A100,L4,T4' ordered fallback, "
            "or 'none' for CPU)."
        ),
    )
    p.add_argument(
        "--no-build", action="store_true", help="[local] Skip docker build (reuse tagged image)."
    )
    p.add_argument(
        "--detach",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "[modal|cloudflare|slurm|colab|gcp] Return after submission; "
            "use runplz collect for persistent outputs."
        ),
    )
    p.add_argument(
        "--log-file",
        help=(
            "Tee stdout+stderr to this log file (overrides the default path). "
            "Captures the full driver trail — rsync, ssh, docker build, "
            "remote streamed logs, failure traces — so a closed terminal "
            "can't strand you without a diagnostic record."
        ),
    )
    p.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable the default log-file capture. See --log-file.",
    )
    p.add_argument("--group", help="Persist invocation events under a shared run ID")
    p.add_argument("--stage", help="Stage label for this launch")
    p.add_argument(
        "--worker-lifetime-seconds",
        type=int,
        help="Require a provider-enforced VM lifetime from startup.",
    )
    if show_help:
        run_args = [arg for arg in run_args if arg not in ("-h", "--help")]
    args, extra = p.parse_known_args(run_args)
    if show_help and not args.script:
        p.print_help()
        p.exit()

    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        p.error(f"script not found: {script_path}")

    app = _load_app(script_path)

    if args.gpu is not None:
        _apply_cli_gpu_override(app, args.gpu, p.error)

    # Before binding: bind() would reject a function-less script with a
    # generic message, and this one names the script and says what to add.
    if app.entrypoint is None:
        _install_default_entrypoint_or_error(app, script_path, p.error)

    if show_help:
        p.print_help()
    entrypoint_kwargs = _parse_entrypoint_args(
        app.entrypoint,
        extra + job_args,
        p.error,
        show_help=show_help,
        run_flags={arg.partition("=")[0] for arg in set(run_args).difference(extra)}
        if boundary == len(argv_list)
        else set(),
    )

    # The CLI binds through App.bind() rather than reimplementing it. It used
    # to set app._backend by hand with its own copy of the validation, and
    # that copy drifted: it never learned that gcp/aws require a config, so
    # `runplz gcp job.py` with no GcpConfig died on an AttributeError deep in
    # the driver instead of saying what was missing.
    try:
        app.bind(
            args.backend,
            instance=args.instance,
            host=args.host,
            outputs_dir=args.outputs_dir,
            build=not args.no_build,
            detach=args.detach,
            worker_lifetime_seconds=args.worker_lifetime_seconds,
            group_id=args.group,
            stage=args.stage,
            # The CLI knows the script being run, which beats the module a
            # function happens to be defined in — and hands bind() the answer
            # rather than making it shell out to git a second time.
            #
            # But only as a fallback: a bind(repo_root=...) argument outranks
            # a standing `app.repo_root = X`, so passing it unconditionally
            # would make that documented override a no-op on the CLI path,
            # which is the path almost everyone uses. `app.repo_root` is None
            # here unless the script assigned one, because bind() has not run.
            repo_root=None if app.repo_root is not None else repo_root_for(script_path),
        )
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))

    # Resolve the log path relative to the same outputs-dir we'll hand to
    # the backend. The log-capture has to wrap everything after this point,
    # including the entrypoint and the backend dispatch.
    from runplz.logcapture import resolve_log_path, tee_stdio_to

    outputs_dir_abs = (app.repo_root / args.outputs_dir).resolve()
    log_path = resolve_log_path(
        log_file_flag=args.log_file,
        no_log_file_flag=args.no_log_file,
        outputs_dir=outputs_dir_abs,
        app_name=app.name,
    )
    if log_path is not None:
        print(f"+ logging driver output to {log_path}", flush=True)
    with tee_stdio_to(log_path) if log_path is not None else nullcontext():
        app.run_entrypoint(**entrypoint_kwargs)


def _experiments_main(argv):
    from runplz.experiments import publish_experiment, reindex_experiments_bucket

    parser = argparse.ArgumentParser(prog="runplz experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    publish = commands.add_parser("publish", help="Archive one local artifact directory")
    publish.add_argument("local_dir", type=Path)
    publish.add_argument("--name")
    publish.add_argument("--metadata", type=json.loads, help="Provenance fields as a JSON object")
    publish.add_argument("--allow-overwrite", action="store_true")
    publish.add_argument("--no-update-index", dest="update_index", action="store_false")
    reindex = commands.add_parser("reindex", help="Rebuild INDEX.yaml, MANIFEST.tsv and README.md")
    for command in (publish, reindex):
        command.add_argument("--bucket", required=True, help="Existing gs:// bucket")
        command.add_argument("--region", help="Region label for the index")
    args = vars(parser.parse_args(argv))
    if args.pop("action") == "publish":
        if args["metadata"] is not None and not isinstance(args["metadata"], dict):
            parser.error("--metadata must be a JSON object")
        print(publish_experiment(**args)["uri"])
    else:
        print(reindex_experiments_bucket(**args)["bucket"] + "/INDEX.yaml")
    return 0


_TRUTHY = {"true", "yes", "1", "on"}
_FALSY = {"false", "no", "0", "off"}


def _parse_entrypoint_args(entrypoint, extra_argv, fail, *, show_help=False, run_flags=()):
    """Map leftover CLI argv onto the entrypoint's typed signature.

    Each `@app.local_entrypoint()` parameter becomes a `--<name>` flag with
    scalar conversion driven by the annotation. Collection annotations
    are unsupported. Parameters without a default are required.
    """
    sig = inspect.signature(entrypoint)
    if not sig.parameters and not show_help:
        if extra_argv:
            fail(
                f"entrypoint {entrypoint.__name__}() takes no arguments, "
                f"but extra CLI args were given: {' '.join(extra_argv)}"
            )
        return {}

    ep = argparse.ArgumentParser(
        prog=f"runplz ... {entrypoint.__name__}",
        description=f"Job arguments for {entrypoint.__name__}{sig}",
        allow_abbrev=False,
        add_help=False,  # --help is already owned by the outer parser
    )
    hint_target = inspect.unwrap(entrypoint)
    try:
        hints = typing.get_type_hints(hint_target)
    except Exception:
        hints = {}
    job_flags = set()
    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            fail(f"CLI entrypoint parameter {name!r} is positional-only. Use a keyword parameter.")
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            fail(
                f"entrypoint {entrypoint.__name__}() uses *args/**kwargs which "
                f"is not supported by the CLI — use explicit keyword params "
                f"with type annotations instead."
            )
        annotation = hints.get(name, param.annotation)
        declared_type = _effective_type(annotation)
        has_default = param.default is not inspect.Parameter.empty
        flag = f"--{name.replace('_', '-')}"
        flags = {flag}
        if declared_type is bool:
            flags.add("--no-" + flag[2:])
        if job_flags.intersection(flags):
            fail(f"Duplicate job option for {name!r}. Rename one of the parameters.")
        job_flags.update(flags)
        if declared_type is bool:
            _add_bool_flag(ep, flag, name, has_default, param.default)
        else:
            ep.add_argument(
                flag,
                dest=name,
                required=not has_default,
                default=param.default if has_default else None,
                type=_coercer_for(declared_type, param_name=name, fail=fail),
            )
    if show_help:
        ep.print_help()
        ep.exit()
    collisions = job_flags.intersection(run_flags)
    if collisions:
        flag = sorted(collisions)[0]
        fail(
            f"{flag} is both a run option and a job argument. "
            f"Place run options before -- and job arguments after it, e.g. -- {flag} VALUE."
        )
    try:
        ns = ep.parse_args(extra_argv)
    except SystemExit as exc:
        # argparse already printed the error to stderr; re-raise as our own
        # SystemExit so the outer main() exits with argparse's code.
        raise SystemExit(exc.code)
    return {k: v for k, v in vars(ns).items() if v is not None or k in sig.parameters}


def _effective_type(annotation):
    """Unwrap Optional[T] / `T | None` to T. Return `str` for Parameter.empty."""
    if annotation is inspect.Parameter.empty:
        return str
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is getattr(__import__("types"), "UnionType", None):
        non_none = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _coercer_for(declared_type, *, param_name, fail):
    """Return a callable that argparse uses to coerce the raw string
    CLI value to the annotated type. Surfaces a clean error on mismatch."""
    if declared_type is str:
        return str
    origin = typing.get_origin(declared_type) or declared_type
    if origin in (list, tuple, dict, set, frozenset):
        flag = param_name.replace("_", "-")
        fail(f"--{flag} requires a scalar annotation, got {declared_type!r}")

    def coerce(value):
        try:
            return declared_type(value)
        except (TypeError, ValueError) as exc:
            type_name = getattr(declared_type, "__name__", repr(declared_type))
            raise argparse.ArgumentTypeError(
                f"entrypoint param --{param_name.replace('_', '-')} "
                f"expected {type_name}, got {value!r}: {exc}"
            ) from exc

    return coerce


def _add_bool_flag(parser, flag, dest, has_default, default_value):
    """Add a boolean entrypoint flag with three accepted forms:

    - `--flag` → True
    - `--no-flag` → False
    - `--flag=true|yes|1` / `--flag=false|no|0` → explicit

    We use a small action class so the same `dest` can be driven by
    either `--flag` or `--flag=<value>` without conflict.
    """

    def str_to_bool(s):
        low = s.strip().lower()
        if low in _TRUTHY:
            return True
        if low in _FALSY:
            return False
        raise argparse.ArgumentTypeError(
            f"expected true/false (or yes/no, 1/0) for {flag}; got {s!r}"
        )

    target = parser if has_default else parser.add_mutually_exclusive_group(required=True)
    # --flag (no value → True), --flag=<bool>
    target.add_argument(
        flag,
        dest=dest,
        nargs="?",
        const=True,
        default=(default_value if has_default else argparse.SUPPRESS),
        type=str_to_bool,
    )
    # --no-flag → False
    no_flag = flag.replace("--", "--no-", 1)
    target.add_argument(
        no_flag,
        dest=dest,
        action="store_false",
        default=argparse.SUPPRESS,
    )


def _apply_cli_gpu_override(app, raw_gpu: str, fail) -> None:
    """Apply ``runplz --gpu <spec>`` (single SKU, comma fallback list, or 'none') (#272)."""
    text = raw_gpu.strip()
    if not text:
        fail("--gpu must not be empty.")
    if text.lower() == "none":
        parsed_gpu: object = None
    elif "," in text:
        parts = [tok.strip() for tok in text.split(",")]
        if any(not p for p in parts):
            fail(f"--gpu contains an empty entry: {raw_gpu!r}.")
        deduped: list[str] = []
        for tok in parts:
            if tok not in deduped:
                deduped.append(tok)
        parsed_gpu = deduped
    else:
        parsed_gpu = text

    fns = list(app.functions.values())
    if not fns:
        return
    if any(getattr(fn, "accelerator", None) is not None for fn in fns):
        fail("--gpu cannot override an accelerator requirement")
        return
    gpu_fns = [fn for fn in fns if fn.gpu is not None or fn.min_gpu_memory is not None]
    targets = gpu_fns if (len(fns) > 1 and gpu_fns) else fns
    for fn in targets:
        fn.gpu = parsed_gpu
        if parsed_gpu is None:
            fn.min_gpu_memory = None
            fn.min_gpus = 1


def _install_default_entrypoint_or_error(app, script_path, fail):
    """Synthesize a one-line entrypoint when the user didn't write one.

    The default behavior is unambiguous *only* when the script declares
    exactly one ``@app.function``: we wire that function's ``.remote(**kwargs)``
    as the entrypoint, with the function's own signature driving CLI argument
    parsing. With zero or multiple functions there's no good default — error
    out with guidance on what to do next.
    """
    fns = list(app.functions.values())
    if len(fns) == 0:
        fail(
            f"{script_path} declares no @app.function and no @app.local_entrypoint. "
            f"Add at least one @app.function so runplz has something to run."
        )
    if len(fns) > 1:
        names = ", ".join(sorted(app.functions))
        fail(
            f"{script_path} declares {len(fns)} @app.function "
            f"({names}) but no @app.local_entrypoint. "
            f"runplz only auto-runs a default function when exactly one exists. "
            f"Either remove the extras, or add an @app.local_entrypoint that picks one explicitly."
        )
    only_fn = fns[0]

    def _default_entrypoint(**kwargs):
        return only_fn.remote(**kwargs)

    # Mirror the function's signature so _parse_entrypoint_args can build the
    # right --flag set, preserve __wrapped__ so postponed annotations resolve
    # against the original function's globals, and copy the name so generated
    # --help and error messages still point at something meaningful.
    setattr(_default_entrypoint, "__signature__", inspect.signature(only_fn.fn))
    _default_entrypoint.__name__ = only_fn.name
    setattr(_default_entrypoint, "__wrapped__", only_fn.fn)
    app.entrypoint = _default_entrypoint


def _add_script_dir_to_path(script_path: Path) -> None:
    """Append the script's directory to sys.path so sibling imports resolve.

    Matches `runplz.bootstrap._add_script_dir_to_path` (#89, #195): appending
    preserves existing import precedence (CWD / repo root / stdlib / site-packages
    stay ahead of the script's directory).
    """
    script_dir = str(script_path.resolve().parent)
    if script_dir not in sys.path:
        sys.path.append(script_dir)


def _load_app(script_path: Path):
    # Show runplz's own DeprecationWarnings while executing the user's script.
    # Python's default filters only surface them in `__main__`, and this loads
    # the script as `_runplz_user_job` — so a script using a deprecated alias
    # would get no notice at all before the alias is removed in 4.0.
    warnings.filterwarnings("default", category=DeprecationWarning, module=r"runplz\..*")
    warnings.filterwarnings("default", category=DeprecationWarning, module="_runplz_user_job")
    _add_script_dir_to_path(script_path)
    spec = importlib.util.spec_from_file_location("_runplz_user_job", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_runplz_user_job"] = module
    spec.loader.exec_module(module)

    from runplz.app import App

    apps = [v for v in vars(module).values() if isinstance(v, App)]
    if not apps:
        raise SystemExit(f"No App found in {script_path}")
    if len(apps) > 1:
        raise SystemExit(f"Multiple Apps found in {script_path}; expected exactly one.")
    return apps[0]


def _ps_main(argv):
    """Dispatch ``runplz ps`` — list runplz jobs across backends.

    Every provider-specific detail here comes from the registry: the flags,
    which backends each flag reaches, and what scope a backend needs before
    it can be asked. What is left is the part that is genuinely the CLI's —
    who to ask, and what to do when one of them fails.
    """
    p = argparse.ArgumentParser(
        prog="runplz ps",
        description="List runplz jobs currently running across backends.",
    )
    p.add_argument(
        "backend",
        nargs="?",
        choices=registry.listable_names(),
        help=(
            f"Limit listing to one backend. Default: fan out to {', '.join(registry.ps_names())}."
        ),
    )
    fields = registry.scope_fields()
    for field, owners in fields:
        help_text = f"[{'|'.join(owners)}] {field.help}"
        if field.env:
            help_text += f" Or set {' / '.join(field.env)}."
        p.add_argument(
            field.flag,
            *field.aliases,
            dest=field.name,
            type=field.type,
            # Name the placeholder after the flag, not the driver keyword it
            # feeds: `--ssh-key SSH_KEY` is what the user typed and what the
            # help has always shown.
            metavar=field.flag.lstrip("-").replace("-", "_").upper(),
            help=help_text,
        )
    args = p.parse_args(argv)
    scope = {field.name: getattr(args, field.name) for field, _ in fields}
    for field, _ in fields:
        if field.validate is None or scope[field.name] is None:
            continue
        try:
            field.validate(scope[field.name])
        except ValueError as exc:
            p.error(f"{field.flag} {exc}")

    backends = _ps_selection(args.backend, scope)
    _reject_unreachable_scope(p, fields, scope, backends)

    rows = []
    errors = []
    successes = 0
    for backend, target_scope, label in _ps_targets(backends, scope):
        try:
            rows.extend(registry.list_jobs(backend, **target_scope))
            successes += 1
        except Exception as exc:  # noqa: BLE001
            errors.append((label, exc))

    # Print the table whenever at least one backend was reachable. Suppress
    # the "(no runplz jobs running)" line ONLY when every backend errored —
    # otherwise an empty result from the working backends is real
    # information the user asked for.
    if rows or successes > 0:
        _print_ps_table(rows)
    if successes > 0 and not rows and args.backend is None:
        _note_backends_not_listed(backends)
    for name, exc in errors:
        print(f"warning: {name} listing failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if errors and not rows and successes == 0 else 0


def _reject_unreachable_scope(parser, fields, scope: dict, backends: list) -> None:
    """Refuse a scope flag that no backend being listed can use.

    `runplz ps local --region us-east-1` used to run and quietly ignore the
    region, because AWS is in the default fan-out and so is never *invited* by
    a flag -- and a positional had already excluded it. The user narrowed the
    listing and scoped a backend that was not in it, which is two mistakes
    that cancel into silence.

    A flag that is accepted, validated and then dropped is the failure class
    this repo has spent several releases removing (#20, #143, #153): the
    operator believes the listing was scoped and it was not. Erroring names
    both halves -- the flag, and who would have had to be listed for it to
    mean anything.
    """
    listed = set(backends)
    for field, owners in fields:
        raw = scope[field.name]
        # Only what the user typed. `resolve_all` falls back to the
        # environment, and an `AWS_DEFAULT_REGION` that happens to be exported
        # is not a claim about this command — erroring on it would break
        # `runplz ps local` for anyone with the variable set.
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        # Supplied but naming nothing — `--host ,` — is already "scope the
        # user did not supply" everywhere else, and must stay that here.
        # `raw` is non-blank, so this never reaches the environment either.
        if not field.resolve_all(raw):
            continue
        if listed & set(owners):
            continue
        parser.error(
            f"{field.flag} only applies to {'/'.join(owners)}, which "
            f"{'is' if len(owners) == 1 else 'are'} not being listed. "
            f"Listing: {', '.join(backends)}."
        )


def _ps_selection(chosen: str, scope: dict) -> list:
    """Which backends this `runplz ps` invocation should ask.

    A backend outside the default fan-out joins as soon as the user supplies
    the scope it needs, and it does so *whether or not* a positional narrowed
    the rest: `runplz ps local --host box` has always listed local jobs and
    the box's, and dropping that would quietly lose half the answer.

    The converse is deliberately not true. Supplying `--region` does not pull
    AWS into `runplz ps local` — AWS is already in the fan-out, so the flag
    scopes a backend that was going to be asked anyway rather than adding one.
    """
    fan_out = registry.ps_names()
    selected = [chosen] if chosen else list(fan_out)
    for name in registry.listable_names():
        if name in selected or name in fan_out:
            continue
        listing_spec = registry.get(name).listing
        assert listing_spec is not None
        if listing_spec.invited_by(scope):
            selected.append(name)
    return selected


def _ps_targets(backends: list, scope: dict):
    """Expand a backend selection into `(backend, scope, error_label)` calls.

    Most backends are one call. A field marked `multiple` — ssh hosts, the
    only case — is comma-split into one call per value, so an unreachable box
    costs the user that box's row rather than every box's, and the warning
    names which one failed.
    """
    for backend in backends:
        spec = registry.get(backend).listing
        assert spec is not None
        base = {f.name: scope.get(f.name) for f in spec.scope}
        fan = next((f for f in spec.scope if f.multiple), None)
        values = fan.resolve_all(base.get(fan.name)) if fan else []
        if not values:
            # No fan-out field, or nothing supplied for it. Ask once and let
            # scope resolution report a required field the user left out.
            yield backend, base, backend
            continue
        assert fan is not None
        for value in values:
            yield backend, {**base, fan.name: value}, f"{backend}:{value}"


def _note_backends_not_listed(selected: list) -> None:
    """Say which backends went unasked when the table came back empty.

    An empty table is the one moment "nothing is running" and "nobody asked"
    look identical, and jobs on an ssh box are invisible to a bare
    `runplz ps`. Only said when there is nothing to show — once rows exist,
    the user can see what was covered.
    """
    for name in registry.listable_names():
        if name in selected:
            continue
        listing_spec = registry.get(name).listing
        assert listing_spec is not None
        required = listing_spec.required_fields()
        # A backend kept out of the fan-out without required scope cannot be
        # invited by a flag, so "pass  to include it" would name nothing.
        how = (
            f"pass {' '.join(f.flag for f in required)}" if required else f"run `runplz ps {name}`"
        )
        print(f"note: {name} was not listed; {how} to include it", file=sys.stderr)


def _print_ps_table(rows: list[JobRecord]) -> None:
    if not rows:
        print("(no runplz jobs running)")
        return
    # Columns come from the record itself, so renaming or reordering a field
    # moves its column rather than silently printing a blank one.
    keys = JobRecord.field_names()
    cells = [[str(getattr(row, key) or "") for key in keys] for row in rows]
    widths = [len(key) for key in keys]
    for row in cells:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*(key.upper() for key in keys)))
    for row in cells:
        print(fmt.format(*row))


def _tail_main(argv):
    from runplz import runs

    p = argparse.ArgumentParser(
        prog="runplz tail",
        description="Tail the remote driver log of the most recent run.",
    )
    _add_run_lookup_args(p)
    p.add_argument(
        "-n",
        dest="lines",
        type=int,
        default=120,
        help="Number of lines to show (default: 120).",
    )
    p.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Stream new lines as they arrive (passes -F to remote tail).",
    )
    args = p.parse_args(argv)
    try:
        return runs.tail(
            outputs_dir=Path(args.outputs_dir).resolve(),
            host_override=args.host,
            run_id_override=args.run_id,
            ssh_overrides=_ssh_overrides_from_args(args, p.error),
            lines=args.lines,
            follow=args.follow,
        )
    except runs.ManifestNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _status_main(argv):
    from runplz import runs

    p = argparse.ArgumentParser(
        prog="runplz status",
        description="Print a one-screen summary of the most recent run's state.",
    )
    _add_run_lookup_args(p)
    args = p.parse_args(argv)
    try:
        return runs.status(
            outputs_dir=Path(args.outputs_dir).resolve(),
            host_override=args.host,
            run_id_override=args.run_id,
            ssh_overrides=_ssh_overrides_from_args(args, p.error),
        )
    except runs.ManifestNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _collect_main(argv):
    from runplz import runs
    from runplz.storage.collection import COLLECTION_PROFILES

    p = argparse.ArgumentParser(
        prog="runplz collect",
        description=(
            "Selectively collect outputs from a saved run (Modal, Cloudflare, "
            "SSH/Brev/AWS/GCP, or a published outputs= receipt)."
        ),
    )
    _add_run_lookup_args(p)
    p.add_argument(
        "--destination",
        default=None,
        help="Named output destination to collect from .runplz/publication.json.",
    )
    p.add_argument(
        "--timeout", type=int, default=600, help="Download time limit in seconds (default: 600)."
    )
    p.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="GLOB",
        help="Include only artifacts matching this glob (repeatable; e.g. '*.csv').",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="GLOB",
        help="Exclude artifacts matching this glob (repeatable; e.g. '*.pkl').",
    )
    p.add_argument(
        "--profile",
        choices=sorted(COLLECTION_PROFILES),
        default=None,
        help="Named artifact selection profile (all, metadata, tabular, lightweight).",
    )
    p.add_argument(
        "--min-free-gb",
        type=float,
        default=None,
        help="Require at least this many GiB of local disk space to remain free after download.",
    )
    p.add_argument(
        "--max-mb",
        type=float,
        default=None,
        help="Abort before downloading if selected artifacts exceed this many MiB.",
    )
    p.add_argument(
        "--dry-run",
        "--preflight",
        dest="dry_run",
        action="store_true",
        help="Estimate selected file count, bytes, and disk headroom without downloading.",
    )
    p.add_argument(
        "--vm-local",
        action="store_true",
        help="Recover from the verified live GCP VM instead of object storage.",
    )
    args = p.parse_args(argv)
    if args.timeout <= 0:
        p.error("--timeout must be positive")
    if args.min_free_gb is not None and args.min_free_gb < 0:
        p.error("--min-free-gb must be non-negative")
    if args.max_mb is not None and args.max_mb < 0:
        p.error("--max-mb must be non-negative")
    out_dir = Path(args.outputs_dir).resolve()
    try:
        return runs.collect(
            out_dir,
            timeout=args.timeout,
            include=tuple(args.include) if args.include else None,
            exclude=tuple(args.exclude) if args.exclude else None,
            profile=args.profile,
            min_free_bytes=(
                int(args.min_free_gb * (1024**3)) if args.min_free_gb is not None else None
            ),
            max_bytes=int(args.max_mb * (1024**2)) if args.max_mb is not None else None,
            dry_run=bool(args.dry_run),
            destination=args.destination,
            vm_local=args.vm_local,
            host_override=args.host,
            run_id_override=args.run_id,
            ssh_overrides=_ssh_overrides_from_args(args, p.error) or None,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _group_main(argv):
    import math
    import tempfile
    import time

    from runplz import dashboard, monitor

    parser = argparse.ArgumentParser(
        prog="runplz group", description="Inspect a local group or list known group IDs."
    )
    parser.add_argument("group_id", nargs="?")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--watch", type=float, metavar="SECONDS")
    parser.add_argument("--stale-after", type=float, default=900)
    parser.add_argument("--html", type=Path, metavar="FILE")
    opts = parser.parse_args(argv)
    if opts.watch is not None and (not math.isfinite(opts.watch) or opts.watch < 1):
        parser.error("--watch must be at least one second")
    if not opts.group_id:
        if opts.watch or opts.html:
            parser.error("Specify a group ID for watch or HTML output")
        names = monitor.groups()
        print(json.dumps(names) if opts.json else "\n".join(names))
        return 0
    try:
        while True:
            result = monitor.group_status(opts.group_id, stale_after=opts.stale_after)
            if opts.html:
                page = dashboard.render(result, refresh=opts.watch)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=opts.html.parent, delete=False
                ) as stream:
                    stream.write(page)
                Path(stream.name).replace(opts.html)
            if opts.json:
                print(json.dumps(result), flush=True)
            else:
                print(
                    opts.group_id,
                    result["counts"],
                    "known published bytes",
                    result["known_published_bytes"],
                )
                for job in result["jobs"]:
                    print(
                        job["stage"] or job["function"],
                        job["backend"],
                        job.get("shard", "-"),
                        job["state"],
                        "attempt",
                        job["attempt"],
                        job["invocation_id"],
                    )
            if not opts.watch:
                return 0
            time.sleep(opts.watch)
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _plan_main(argv):
    from runplz.storage.planning import TransferPolicy

    p = argparse.ArgumentParser(
        prog="runplz plan",
        description=(
            "Plan placement, transfers and costs for a function or map without provisioning."
        ),
        allow_abbrev=False,
    )
    p.add_argument("backend", choices=list(registry.names()))
    p.add_argument("script", help="Path to a job script defining an App.")
    p.add_argument("--function", dest="fn_name", help="Function name to plan (default: first).")
    p.add_argument("--host", help="Optional compute host name (for ssh/shared mount routing).")
    p.add_argument("--gpu", help="Use the same GPU override as dispatch.")
    p.add_argument("--worker-lifetime-seconds", type=int)
    p.add_argument("--detach", action="store_true", default=None)
    p.add_argument(
        "--duration-seconds",
        nargs="+",
        type=float,
        help="Predicted seconds per shard, optionally a low and high pair.",
    )
    p.add_argument("--n-shards", type=int, default=1, help="Number of calls to plan.")
    p.add_argument("--max-concurrency", type=int, help="Parallel calls (default: map limit).")
    p.add_argument(
        "--prices", type=Path, help="Dated JSON rate file replacing the GCE and Modal prices"
    )
    p.add_argument("--sizes", type=Path, help="JSON byte estimates by target")
    p.add_argument("--quota-snapshot", type=Path)
    p.add_argument(
        "--live-quota", action="store_true", help="Read current GCE project and region quota usage"
    )
    p.add_argument("--quota-max-age", type=int, default=300)
    p.add_argument("--worker-id", help="Optional worker ID (for shared filesystem root lookup).")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit versioned JSON.")
    p.add_argument("--preflight", action="store_true", help="Run opt-in live/local preflight.")
    p.add_argument(
        "--write-probe",
        action="store_true",
        help="With --preflight, perform an opt-in disposable write probe on writable destinations.",
    )
    p.add_argument("--max-transfer-mb", type=float, default=None)
    p.add_argument("--max-scratch-mb", type=float, default=None)
    p.add_argument("--min-free-gb", type=float, default=None)
    p.add_argument("--allow-relay", action="store_true")
    p.add_argument("--allow-fallback-copy", action="store_true")
    p.add_argument("--allow-region", action="append", default=None)
    args = p.parse_args(argv)

    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        print(f"Script not found: {script_path}", file=sys.stderr)
        return 2
    # Import-time diagnostics must not prefix the machine-readable report.
    with redirect_stdout(sys.stderr) if args.as_json else nullcontext():
        app = _load_app(script_path)
    if args.gpu is not None:
        _apply_cli_gpu_override(app, args.gpu, p.error)
    if not app.functions:
        print(f"No @app.function found in {script_path}", file=sys.stderr)
        return 2
    if args.fn_name:
        if args.fn_name not in app.functions:
            print(f"Function {args.fn_name!r} not found in {script_path}", file=sys.stderr)
            return 2
        fn = app.functions[args.fn_name]
    else:
        fn = next(iter(app.functions.values()))

    policy = TransferPolicy(
        max_transfer_bytes=(
            int(args.max_transfer_mb * 1024**2) if args.max_transfer_mb is not None else None
        ),
        max_scratch_bytes=(
            int(args.max_scratch_mb * 1024**2) if args.max_scratch_mb is not None else None
        ),
        min_free_bytes=(int(args.min_free_gb * 1024**3) if args.min_free_gb is not None else None),
        allowed_regions=tuple(args.allow_region) if args.allow_region else None,
        allow_submitter_relay=args.allow_relay,
        allow_fallback_copy=args.allow_fallback_copy,
    )

    def read(path):
        return json.loads(path.read_text()) if path else None

    try:
        duration = args.duration_seconds
        report = fn.plan(
            args.backend,
            compute_host=args.host,
            worker_id=args.worker_id,
            policy=policy,
            preflight=args.preflight,
            write_probe=args.write_probe,
            detach=args.detach,
            worker_lifetime_seconds=args.worker_lifetime_seconds,
            duration_seconds=duration[0] if duration and len(duration) == 1 else duration,
            n_shards=args.n_shards,
            max_concurrency=args.max_concurrency,
            prices=read(args.prices),
            size_estimates=read(args.sizes),
            quota_snapshot=read(args.quota_snapshot),
            live_quota=args.live_quota,
            quota_max_age=args.quota_max_age,
        )
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Transfer Plan — {fn.name} on {args.backend}  {'OK' if report['ok'] else 'BLOCKED'}")
        print(
            "Known transfer bytes",
            report["bytes_by_mover"],
            "scratch",
            report["total_known_scratch_bytes"],
        )
        for item in report["transfers"]:
            print(
                item["target_path"], item["strategy"], item["cost_class"], item["estimated_bytes"]
            )
        for message in report["blocked_reasons"] + report["unknowns"] + report["checks"]:
            print(message)
        print("Worker plan")
        for key, value in report["worker"].items():
            print(f"  {key}: {value}")
        for candidate in report["candidates"]:
            print(
                candidate["machine"] or candidate["gpu"] or args.backend,
                candidate["zone"] or "",
                "estimated USD per shard",
                candidate["estimate"]["total_usd"],
            )
            for reason in candidate["estimate"]["unknowns"]:
                print(" ", reason)
            if "performance" in candidate:
                print("  Performance", candidate["performance"])
            if "quota" in candidate:
                print("  Quota", candidate["quota"])
        summary = report["summary"]
        print(
            summary["n_shards"],
            "shard(s), estimated USD",
            summary["total_usd"],
            "wall seconds",
            summary["wall_seconds"],
        )
    return 0 if report["ok"] else 2


def _kill_main(argv, *, prog="kill"):
    from runplz import runs
    from runplz.backends.ssh_common import DEFAULT_KILL_TIMEOUT_S

    p = argparse.ArgumentParser(
        prog=f"runplz {prog}",
        description=(
            "Stop a running detached job: signals the bootstrap's process "
            "group (workers and forked children included) plus the docker "
            "container in VM+docker mode, then records killed_by_user."
        ),
    )
    _add_run_lookup_args(p)
    p.add_argument(
        "--signal",
        default="TERM",
        choices=["TERM", "INT", "KILL"],
        help=(
            "First signal to send (default: TERM). TERM lets the job unwind — "
            "flush checkpoints, close writers — before the SIGKILL escalation."
        ),
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_KILL_TIMEOUT_S,
        help=(
            f"Seconds to wait for a clean exit before escalating to SIGKILL "
            f"(default: {DEFAULT_KILL_TIMEOUT_S})."
        ),
    )
    p.add_argument(
        "--no-escalate",
        action="store_true",
        help="Never send SIGKILL — report what survived the first signal instead.",
    )
    args = p.parse_args(argv)
    if args.timeout < 0:
        p.error("--timeout must be >= 0")
    try:
        return runs.kill(
            outputs_dir=Path(args.outputs_dir).resolve(),
            host_override=args.host,
            run_id_override=args.run_id,
            ssh_overrides=_ssh_overrides_from_args(args, p.error),
            timeout_s=args.timeout,
            escalate=not args.no_escalate,
            first_signal=args.signal,
        )
    except runs.ManifestNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _doctor_main(argv: list[str]) -> int:
    """Inspect local CLI tools and optional GCP VPC Cloud DNS peering configuration (#355)."""
    import shutil

    from runplz import network

    p = argparse.ArgumentParser(
        prog="runplz doctor",
        description="Check local dispatch tools and optional GCP VPC DNS peering health.",
    )
    p.add_argument("--project", help="GCP project ID to inspect for VPC Cloud DNS peering risks.")
    p.add_argument("--network", help="GCP VPC network name or self-link (requires --project).")
    p.add_argument(
        "--region",
        action="append",
        default=[],
        help="Target GCP region (repeatable for multi-region placements).",
    )
    p.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = p.parse_args(argv)
    if bool(args.project) != bool(args.network):
        p.error("--project and --network must be passed together")

    tools = {name: shutil.which(name) for name in ("gcloud", "ssh", "rsync", "docker")}
    report: dict[str, object] = {
        "tools": {name: {"found": path is not None, "path": path} for name, path in tools.items()},
        "warnings": [],
    }
    if args.project and args.network:
        try:
            dns_report = network.check_vpc_dns(args.project, args.network, regions=args.region)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        report["vpc_dns"] = dns_report
        report["warnings"] = list(dns_report.get("warnings", ()))

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    for name, path in tools.items():
        status = f"ok ({path})" if path else "missing"
        print(f"tool {name}: {status}")
    if "vpc_dns" in report:
        dns = report["vpc_dns"]
        assert isinstance(dns, dict)
        print(f"gcp vpc dns ({dns['project']}/{dns['network']}): {dns['status']}")
        if dns.get("reason"):
            print(f"  note: {dns['reason']}")
        for warn in dns.get("warnings", ()):
            print(f"  WARNING [{warn['code']}]: {warn['message']}")
    return 0


def _ssh_overrides_from_args(args, fail):
    """The ssh fields the user pinned on the command line, if any.

    Returned per field rather than as a whole object: `--ssh-key` alone must
    not discard the port the dispatch recorded, which is what "override"
    means to anyone reading the help text.
    """
    key = getattr(args, "ssh_key", None)
    port = getattr(args, "ssh_port", None)
    if port is not None:
        try:
            listing.tcp_port_range(port)
        except ValueError as exc:
            fail(f"--ssh-port {exc}")
    overrides = {}
    if key:
        overrides["identity_file"] = key
    if port is not None:
        overrides["port"] = port
    return overrides


def _add_run_lookup_args(parser):
    parser.add_argument(
        "--outputs-dir",
        default="out",
        help="Local outputs dir to read run.json from (default: out/).",
    )
    parser.add_argument(
        "--host",
        help="Override the SSH target. Required when --run-id is given without a local manifest.",
    )
    parser.add_argument(
        "--run-id",
        help="Pin to a specific remote run_id instead of the most recent. Requires --host.",
    )
    parser.add_argument(
        "--ssh-key",
        help=(
            "Private key to authenticate with. Defaults to whatever the run's "
            "manifest recorded, so this is only needed when following a run "
            "by --host/--run-id with no local manifest."
        ),
    )
    parser.add_argument(
        "--ssh-port",
        type=int,
        help="SSH port. Defaults to the run manifest's, then ssh's own default.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
