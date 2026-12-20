"""Self-contained, read-only work timeline for a local runplz group."""

from datetime import datetime, timezone
from html import escape

__all__ = ["render"]


def _clock(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat()[11:19]


def _size(n):
    if n is None:
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{n:,} B"
        n /= 1024


def _occupancy(attempts, start, span):
    changes = {}
    intervals = {}
    for index, row in enumerate(attempts):
        if "allocated_at" not in row:
            continue
        key = row.get("worker_id") or index
        a = row["allocated_at"]
        b = row.get("released_at", row["timestamp"])
        if key in intervals:
            first, last = intervals[key]
            a, b = min(a, first), max(b, last)
        intervals[key] = (a, b)
    for a, b in intervals.values():
        if b > a:
            changes[a] = changes.get(a, 0) + 1
            changes[b] = changes.get(b, 0) - 1
    points = [(0, 0)]
    active = peak = 0
    for t, delta in sorted(changes.items()):
        active += delta
        peak = max(peak, active)
        points.append(((t - start) * 1000 / span, active))
    if not peak:
        return '<span class="muted">No confirmed allocation intervals</span>', None
    path = "M0 55" + "".join(f"H{x:.3f}V{55 - n * 50 / peak:.2f}" for x, n in points) + "H1000V55Z"
    return (
        f'<svg viewBox="0 0 1000 58" preserveAspectRatio="none" role="img" '
        f'aria-label="Peak of {peak} workers"><path d="{path}"/></svg>',
        peak,
    )


def _job(job, start, span):
    bars = []
    details = []
    for index, a in enumerate(job["history"]):
        status = job["state"] if index == len(job["history"]) - 1 else a["state"]
        left = a.get("started_at", a["timestamp"])
        width = max(0, a.get("completed_at", a["timestamp"]) - left)
        title = f"Attempt {a['attempt']} · {status} · {width:.1f}s"
        bars.append(
            f'<i class="{status}" title="{title}" '
            f'style="left:{(left - start) * 100 / span:.4f}%;width:{width * 100 / span:.4f}%"></i>'
        )
        rss = a.get("max_rss_mb")
        placement = " / ".join(
            str(s) for s in (a["machine"], a["zone"] or a["region"], a["gpu"]) if s
        )
        if a.get("worker_reused"):
            placement += " · reused worker"
        if "cache_hits" in a and "cache_misses" in a:
            placement += f" · Cache hits {a['cache_hits']} / {a['cache_hits'] + a['cache_misses']}"
        details.append(f"""<li><b>{title}</b> &nbsp; {_clock(left)} UTC &nbsp;
        {escape(placement) or "Placement unknown"}
        <br>Compute {a["compute"]} &nbsp; Delivery {a["delivery"]} &nbsp; Teardown {a["teardown"]}
        &nbsp; Peak RAM {_size(rss * 2**20 if rss is not None else None)}
        &nbsp; Published {_size(a.get("published_bytes"))}</li>""")
    name = escape(job["stage"] or job["function"] or "Job")
    if "shard" in job:
        name += f" / {job['shard']}"
    subtitle = " · ".join(
        s for s in (job["backend"], job["gpu"] or job["machine"], job["zone"]) if s
    )
    status = job["state"]
    return f"""<details><summary class="line"><span class="identity"><b>{name}</b>
      <small>{escape(subtitle)}</small></span>
      <span class="lane">{"".join(bars)}</span>
      <span class="state {status}">{status}</span>
      <span class="bytes">{_size(job.get("published_bytes"))}</span></summary>
      <section><strong>{escape(job["function"] or "Job")}</strong> &nbsp;
      {escape(job["invocation_id"])}
      <ul>{"".join(details)}</ul></section></details>"""


def render(report, *, refresh=None):
    """Render a sanitized monitor.group_status snapshot without third-party assets."""
    group = escape(report["group_id"] or "Group")
    jobs = report["jobs"]
    rows = [a for job in jobs for a in job["history"]]
    start = min(
        (
            min(a.get("allocated_at", a["timestamp"]), a.get("started_at", a["timestamp"]))
            for a in rows
        ),
        default=0,
    )
    end = max((a["timestamp"] for a in rows), default=0)
    span = max(end - start, 0.001)
    graph, peak = _occupancy(rows, start, span)
    extent = datetime.fromtimestamp(start, timezone.utc).strftime("%d %b %Y") if jobs else ""
    clock = f"{_clock(start)} – {_clock(end)} UTC" if jobs else ""
    networks = "".join(
        f"<p>Shared network · {n.get('observed_vms', 0)} VMs observed · "
        f"{'stale' if n['stale'] else n['coverage']} VM coverage"
        f"{' · identity changed' if n['identity_changed'] else ''}"
        " · retain until independently verified</p>"
        for n in report.get("networks", [])[-3:]
    )
    summary = "".join(
        f'<span class="state {state}">{count} {state}</span>'
        for state, count in sorted(report["counts"].items())
    )
    body = (
        "".join(_job(j, start, span) for j in jobs)
        or "<p>No observations yet. Launch a job with this group ID.</p>"
    )
    reload = f'<meta http-equiv="refresh" content="{max(1, int(refresh))}">' if refresh else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">{reload}
    <meta http-equiv="Content-Security-Policy"
    content="default-src 'none'; style-src 'unsafe-inline'">
    <title>{group} · runplz</title><style>{_STYLE}</style></head>
    <body><main><header><b>runplz</b> Work timeline <time>{extent} &nbsp; {clock}</time></header>
    <h1>{group}</h1><div class="counts">{summary}</div>{networks}
    <p>{len(jobs)} jobs &nbsp; / &nbsp; {len(rows)} attempts
    &nbsp; / &nbsp; {report["in_progress"]} active
    &nbsp; / &nbsp; {report["known_allocated_gpus"]} GPUs allocated
    &nbsp; / &nbsp; {_size(report["known_published_bytes"])} published across attempts</p>
    <div class="line overhead"><b>Worker occupancy</b><div class="lane">{graph}</div>
    <b>{f"Peak {peak}" if peak else "Unknown"}</b></div>
    <div class="line head"><span>Stage / worker</span>
    <span class="axis"><span>{_clock(start) if jobs else ""}</span>
    <span>{_clock(end) if jobs else ""}</span></span>
    <span>State</span><span class="bytes">Published</span></div>
    {body}<footer>Expand a row for compute, delivery and release details.
    Bars end at the last observation.
    Only observed allocation intervals and published file sizes contribute to totals.</footer>
    </main></body></html>"""


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:white;color:#172c43;font:16px/1.5 'Avenir Next',system-ui,
sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1320px;margin:auto;padding:30px 5%}
header{color:#47647b;border-bottom:2px solid #172c43;padding:0 0 14px}
header b{font-size:22px;letter-spacing:-1px;color:#172c43;margin-right:14px}
time{float:right;margin-top:6px;font-size:14px}
h1{font-size:clamp(28px,5vw,46px);letter-spacing:-.045em;line-height:1.1;
margin:36px 0 16px;overflow-wrap:anywhere}
.counts,.axis{display:flex;gap:18px;flex-wrap:wrap}
.axis{justify-content:space-between;font-size:12px}
.line{display:grid;align-items:center;grid-template-columns:minmax(160px,
23%) 1fr 108px 100px;gap:18px}
.head,footer,p,small,.muted{font-size:14px;color:#47647b}
.head{padding:12px 0 8px}
.overhead{padding:14px 0}
.overhead b:last-child{grid-column:3/-1}
.lane{height:100%;min-height:42px;display:flex;align-items:center;position:relative;overflow:hidden;
background:repeating-linear-gradient(to right,#dce6ed 0px,#dce6ed 1px,
transparent 1px,transparent 25%)}
svg{width:100%;height:58px;fill:#cde4ef;stroke:#16699b;stroke-width:2}
summary{cursor:pointer;list-style:none;min-height:70px}
summary::-webkit-details-marker{display:none}
details{border-top:1px solid #ccdbe6}
summary:hover,details[open]{background:#f0f6fa}
summary:focus-visible{outline:3px solid #16699b}
.identity{padding:9px 0 9px 20px;overflow-wrap:anywhere}
.identity:before{content:"▸";color:#16699b;margin-left:-19px;float:left}
details[open] .identity:before{content:"▾"}
small{display:block;font-size:12px}
i{position:absolute;display:block;min-width:4px;height:17px;border-radius:3px;
background:currentColor;box-shadow:-2px 0 white}
.bytes{text-align:right;font-size:14px}
.state{font-weight:600;font-size:14px}
.state:before{content:"";display:inline-block;width:8px;height:8px;
border-radius:50%;background:currentColor;margin-right:6px}
.succeeded{color:#117564}.failed{color:#b2333a}.retrying,.stale{color:#945710}
.running,.publishing,.provisioning{color:#16699b}.queued,.cancelled,.unknown{color:#586a7c}
section{padding:14px 20px;font-size:14px;overflow-wrap:anywhere}
ul{padding-left:20px}li+li{margin-top:12px}
footer{border-top:2px solid #172c43;padding-top:16px;max-width:100%}
@media(max-width:780px){
main{padding:16px}time{display:block;float:none}
.line{grid-template-columns:minmax(0,1fr) 95px 72px;gap:8px}
.lane,.axis{grid-row:2;grid-column:1/-1;min-height:24px}
.lane{margin-bottom:9px}
.overhead b:last-child{grid-column:2/-1}
.identity{padding-bottom:0}
.counts{gap:10px}
}
"""
