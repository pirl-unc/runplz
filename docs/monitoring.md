# Monitor jobs and groups

These examples use a bound app and a function such as [the example task](planning.md#inspect-a-placement-before-launch).

## Follow a group

```python
app.bind("gcp", group_id="batch-17")
results = task.map(range(4), max_concurrency=2)
```

Use the same group ID across apps or driver restarts. For a generated job
script use `--group batch-17 --stage process` or set `RUNPLZ_GROUP_ID` and
`RUNPLZ_STAGE` in the launcher's environment. Function stages override the
launch default. Choose short opaque, non-sensitive labels. The worker receives
the group, invocation, attempt and optional shard and stage via
`RUNPLZ_GROUP_ID`, `RUNPLZ_INVOCATION_ID`, `RUNPLZ_ATTEMPT`,
`RUNPLZ_SHARD_ID` and `RUNPLZ_STAGE`.

```sh
runplz group
runplz group batch-17 --json
runplz group batch-17 --watch 5 --html timeline.html
```

Open the HTML file locally. Watch replaces it atomically and refreshes the
page. Ctrl-C stops the watcher. The default group age threshold is 900 seconds.
Set `--stale-after` in seconds to suit long, quiet jobs. Unknown and stale
observations do not establish that a worker has stopped. The view reads
local observations. It never starts jobs or polls providers. Explicit status
and collection commands can add evidence for detached runs when available.
The existing single-job commands still use their own outputs directory.

The opt-in journal lives under
`${XDG_STATE_HOME:-~/.local/state}/runplz/groups/GROUP.jsonl` on the launcher.
Rows use schema version 1 and Unix timestamps. The group view keeps one row
per invocation, with an attempt history. `runplz.monitor.group_status` and
`runplz.monitor.replay` expose the same data to dashboards. The allowlist
excludes arguments, paths, logs, environment values and URLs. Each run's
`.runplz/run.json` also carries an `execution` summary where a local receipt
is available. Placement attempts and observed allocation and release times
reflect driver evidence. Asynchronous release requests have no confirmed
release time. Published bytes count known successful destination writes
across attempts. Worker occupancy reflects observed allocations, separate
from GPU utilization. A failed delivery can follow successful compute.

## Inspect a running placement

After binding the app, read `future.events()` on the object returned by
`work.spawn()` during or after execution. Each call returns a snapshot
of transitions, including placement start, attempt number, machine, zone,
allocation, reason, observed allocation time and teardown when known.
`no_worker_created=1` applies only to that rejected placement. The default
omits user labels. `events(redact=False)` includes group, worker, function
and stage identifiers. Neither form includes provider commands, arguments,
credentials or output paths. Dry runs return no allocation history.
Group journals remain available for monitoring across processes.

## Observe running work

Enable `env={"RUNPLZ_TELEMETRY": "1"}` on a function. The worker can emit
`telemetry.emit("wait", "task_1", reason="ram", requested={"ram_bytes": 2**30})`
or `telemetry.emit("sample", "task_1", observed={"gpu": 0, "gpu_percent": 80})`
using `from runplz import telemetry`. Other lifecycle kinds are `admit`
and `release`. Metrics accept nonnegative CPU, CPU percent, RAM bytes,
disk bytes, GPU index, GPU percent and VRAM bytes. Use opaque task identifiers
of at most 48 letters, digits, underscores or hyphens. Never use secrets.

Poll `batch = future.observations(cursor)` with an initial cursor of zero.
Consume `batch["events"]`, then advance to `batch["cursor"]`. The cursor
orders arrivals. Use `attempt_id`, `sequence` and `observed_at` to replay
worker order. Missing sequence numbers appear as gaps until late delivery.
Check `dropped`, `saturated`, `age_seconds` and `status` before making
scheduling decisions. A quiet channel provides no proof of free resources.
The driver keeps 256 observations, with up to 8,192 records of 1 KiB each
per attempt on the worker. Samples are limited to five per second per
worker process. Emit from a single coordinator. The terminal execution
receipt includes retained samples for each attempt.

Local Docker uses the output mount. Attached SSH, GCE, AWS and Brev runs use
a dedicated file on the existing SSH log connection. Application logs
continue on stderr. Missing transport can mean incomplete observations.
Other backends and detached calls report unsupported. No observation
triggers a retry, new login, allocation, provider switch or cancellation.
