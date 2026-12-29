"""Describe where latency accumulated, without inferring service time from queue time."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from scripts.open_loop import percentile
from scripts.report_factor import ARMS, FOLDER, read, verify
from scripts.report_open_loop import require


def timeline(source, arm):
    # Intervals share the client clock. worker_ms is a duration on the server clock.
    # It covers admission, queueing and execution. No synchronized wall clock needed.
    rows = arm["records"]
    jobs = []
    for src, r, worker in zip(source, rows, arm["worker_ms"], strict=True):
        at = src[1] / 10000
        release, http, lag, wait, work, n = r[:6]
        sent = at + lag
        rec = at + http
        require(
            sent <= rec
            and worker >= 0
            and worker <= http - lag + 0.003
            and http + wait + work <= release + 0.003,
            "durations",
        )
        jobs.append((at, sent, rec, at + release, worker, lag, http - lag - worker, release - http, n))

    def intervals(i, j):
        events = sorted((t, x) for r in jobs if r[i] < r[j] for t, x in ((r[i], 1), (r[j], -1)))
        peak = live = 0
        for _, d in events:
            live += d
            peak = max(peak, live)
        require(live == 0, "unbalanced work")
        return peak

    def open_at(t, i=1, j=2):
        return sum(z[i] <= t < z[j] for z in jobs)

    # Use the very same slow cohort for all terms. Subtracting two P95s would be wrong.
    cutoff = percentile([r[0] for r in rows], 95)
    tail = [j for j, r in zip(jobs, rows, strict=True) if r[0] >= cutoff]
    parts = {
        k: round(mean(j[i] for j in tail), 4)
        for i, k in enumerate(("worker", "send_lag", "http_overhead", "audit"), 4)
    }
    parts["total"] = round(mean(j[3] - j[0] for j in tail), 4)
    by_ten = []
    for t in range(10000, 60001, 10000):
        group = [z for z in jobs if t - 10000 <= z[0] < t]
        by_ten.append(
            dict(
                second=t // 1000,
                n=len(group),
                http=open_at(t),
                audit=open_at(t, 2, 3),
                worker_median=round(median(j[4] for j in group), 2) if group else None,
            )
        )
    return dict(
        p95=cutoff,
        tail_n=len(tail),
        tail_mean_ms=parts,
        mean_tokens=round(mean(j[8] for j in jobs), 2),
        http_peak=intervals(1, 2),
        audit_peak=intervals(2, 3),
        http=[open_at(s * 1000) for s in range(1, 61)],
        audit=[open_at(s * 1000, 2, 3) for s in range(1, 61)],
        by_ten=by_ten,
        drain_ms=round(max(0, max(j[3] for j in jobs) - 60000), 3),
    )


def diagnostics(data):
    return {w["minute"]: {k: timeline(w["source"], w["arms"][k]) for k in ARMS} for w in data["windows"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--minute", type=int)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    data = read(a.folder)
    verify(data)
    results = diagnostics(data)
    if a.minute is not None:
        results = {a.minute: results[a.minute]}
    if a.json:
        print(json.dumps(results))
    else:
        print("minute arm P95(ms) http_peak http_outstanding_every_10s slow5%_mean_components_ms")
        for m, rows in results.items():
            for k, p in rows.items():
                print(m, k, p["p95"], p["http_peak"], p["http"][9::10], p["tail_mean_ms"])


if __name__ == "__main__":
    main()
