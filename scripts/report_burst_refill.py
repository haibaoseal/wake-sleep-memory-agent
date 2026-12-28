"""Second-ranked production windows only. Kept separate from the primary experiment."""

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.audit_natural import E5, NLI
from scripts.natural_traces import ROUNDS, TRACE_SHA, N, cap_list, order, peak, schedule, windows
from scripts.open_loop import percentile
from scripts.report_natural import DEFAULT as PRIMARY
from scripts.report_natural import export, resolution, validate
from scripts.report_open_loop import require

DEFAULT = PRIMARY.with_name("burst_refill.json")
BUNDLE = "37900e076a2886aa368676ec086b53fd3f462c62cb55ab9530c629061ff5bf83"
REFS = ("base", "v1")
ARMS = ("early", "staged", *REFS)


# Zero-based positions found by decoding the frozen second bundle and checking
# the job ID against every ledger row, independently of any model answer.
DUPLICATES = ((2, 6, 10), (13, 20, 21), (2, 10), (), (7, 14, 23), (13, 19, 22))


def unique_job_quality(rows, arm):
    """Sensitivity analysis. Never remove a request from timing or change the gate."""
    values = [
        (q, topic % 12)
        for t, duplicate in zip(rows, DUPLICATES, strict=True)
        for j, (q, topic) in enumerate(zip(t["arms"][arm]["scores"]["values"], t["order"], strict=True))
        if j not in duplicate
    ]
    return dict(
        n=len(values),
        numbers=sum(q["number"] for q, _ in values),
        topics=sum(all(q["sim"][i] > s for j, s in enumerate(q["sim"]) if j != i) for q, i in values),
    )


def short_p95(trials, arm):
    return median(
        percentile(
            [
                row["e2e_ms"]
                for row, cap in zip(t["arms"][arm]["records"], t["caps"], strict=True)
                if cap == 128
            ],
            95,
        )
        for t in trials
    )


def verify(data, source=None):
    rows = data["trials"]
    require(data["source"] == TRACE_SHA and data["trace"] == BUNDLE, "wrong source")
    require(len(rows) == ROUNDS == len({t["trace_hash"] for t in rows}), "missing trial")
    cal = data["calibration"]
    require((cal["e5"], cal["nli"]) == (E5, NLI), "judge identity")
    v = data["versions"]
    require(
        set(v) == set(ARMS)
        and v["early"] == v["staged"]
        and v["base"] == v["v1"]
        and v["base"]["vllm"] == "0.23.0"
        and all(v["base"][k] == v["early"][k] for k in ("torch", "triton", "uvicorn", "fastapi")),
        "different stack",
    )
    orig = list(windows(source, second=True)) if source else None
    offsets = set()
    for r, t in enumerate(rows):
        g = t["source"]
        require(
            t["case"] == "azure" and t["seed"] == 12003 + 100 * r and t["order"] == order(10 + r), "round"
        )
        require(
            len(g) == N
            and g[0][1] == 0
            and all(x[0] == g[0][0] + i and min(x[2:]) > 0 for i, x in enumerate(g))
            and all(a[1] <= b[1] for a, b in zip(g, g[1:]))
            and peak([x[1] for x in g]) >= 8,
            "trace metadata",
        )
        require(orig is None or g == orig[r], "wrong Azure interval")
        offsets.update(x[0] for x in g)
        require(
            t["at"] == schedule("azure", g) and t["caps"] == cap_list(g) and set(t["arms"]) == set(ARMS),
            "arrival schedule",
        )
        require(
            len(t["inputs"]) == len(set(t["inputs"])) == len(t["lengths"]) == N
            and all(0 < n <= 1024 for n in t["lengths"]),
            "contexts",
        )
        for a in ARMS:
            validate(t, a)
        c = t["arms"]["early"]["counters"]
        require(
            0 <= c["moves"] <= N
            and c["moves"] <= c["crossings"] <= min(5 * c["moves"], 3 * N)
            and c["protected"] * 3 <= c["crossings"],
            "overtake counters",
        )
    require(len(offsets) == N * ROUNDS, "reused arrivals")
    s = resolution(rows, "azure", candidate="early", control="staged", refs=REFS)
    small = {a: short_p95(rows, a) for a in ARMS}
    e, f = s["stats"]["early"], s["stats"]["staged"]
    checks = dict(
        short=small["early"] <= 1.20 * small["staged"],
        latency=e["p95_ms"] < 0.95 * f["p95_ms"],
        throughput=e["output_tps"] >= 0.97 * f["output_tps"],
    )
    return dict(
        requests=N * len(ARMS) * len(rows),
        results=s,
        unique_jobs={a: unique_job_quality(rows, a) for a in ARMS},
        short_p95_ms=small,
        policy_checks=checks,
        adopt=s["passed"] and all(checks.values()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    for k in ("raw", "scores", "trace", "source"):
        ap.add_argument("--" + k, type=Path)
    args = ap.parse_args()
    if args.raw or args.scores or args.trace:
        if not all((args.raw, args.scores, args.trace, args.source)):
            ap.error("Supply trace, raw responses, scores and Azure CSV")
        data = export(args.raw, args.trace, args.scores, expected=BUNDLE, arms=ARMS)
        data["summary"] = verify(data, args.source)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        require(verify(data, args.source) == data["summary"], "summary drift")
    s = data["summary"]
    print(
        "Joint wins",
        s["results"]["joint"],
        "of six, gate failures",
        s["results"]["failures"],
        "refill",
        s["policy_checks"],
        "adopt",
        s["adopt"],
    )


if __name__ == "__main__":
    main()
