"""Recompute paired long-output gates and public, per-response score statistics on CPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.audit_natural import E5, NLI
from scripts.natural_traces import CASES, EOS, ROUNDS, TRACE_SHA, N, cap_list, order, peak, schedule, windows
from scripts.open_loop import digest, percentile, summarize
from scripts.report_generation import COUNTERS
from scripts.report_isolated import FIELDS
from scripts.report_open_loop import require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/natural.json"
BUNDLE = "7a476dc6001a6a9db71de6de206f31fb8cf52c905312b5085fd5e0f8b217c298"
REFS = ("base", "v1", "v2")
ARMS = ("staged", "fixed2", *REFS)
EXTRA = ("staged_calls", "staged_tokens", "staged_captures")
WAKE_COUNTERS = (*COUNTERS, "prefix_queries", "prefix_hits", "expired", "rejected", "failed_batches")


def export(folder, trace, scores, *, expected=BUNDLE, arms=ARMS):
    bundle = json.loads(trace.read_bytes())
    require(digest(bundle) == expected, "unrecognized schedule")
    data = dict(
        trace=expected,
        source=TRACE_SHA,
        versions={},
        trials=[],
        calibration=json.loads((scores / "calibration.json").read_bytes()),
    )
    for t in bundle["traces"]:
        seed, case = t["seed"], t["case"]
        ps = t["prompts"]
        entry = dict(
            seed=seed,
            case=case,
            source=t["source"],
            trace_hash=digest(t),
            inputs=[digest(p["ids"]) for p in ps],
            lengths=[len(p["ids"]) for p in ps],
            order=[p["topic"] for p in ps],
            at=[p["at"] for p in ps],
            caps=[p["limit"] for p in ps],
            arms={},
        )
        for arm in arms:
            name = f"{arm}-{case}-{seed}.json"
            d = json.loads((folder / name).read_bytes())
            q = json.loads((scores / name).read_bytes())
            require(
                (arm, seed, case, entry["trace_hash"])
                == tuple(d[k] for k in ("engine", "seed", "case", "trace_hash")),
                "trial pairing",
            )
            require(data["versions"].setdefault(arm, d["versions"]) == d["versions"], "version drift")
            rows = d["rows"]
            for p, item in zip(ps, rows, strict=True):
                require(
                    "error" not in item
                    and item["tokens"] == len(p["ids"])
                    and all(p[k] == item[k] for k in ("rid", "at", "limit")),
                    "input pairing",
                )
                require(
                    len(item["out"]) == item["generated"]
                    and EOS.isdisjoint(item["out"])
                    and all(type(x) is int and 0 <= x < 151936 for x in item["out"]),
                    "bad output",
                )
            require(d["summary"] == summarize(rows), "raw summary")
            c = d["counters"]
            if arm not in REFS:
                c = {
                    **{k: c[f"ws_inference_{k}_total"] for k in WAKE_COUNTERS},
                    **{k: c[k] for k in FIELDS + EXTRA},
                    **({k: c[k] for k in ("moves", "crossings", "protected")} if arm == "early" else {}),
                }
            records = [
                {k: x[k] for k in ("generated", "finish", "lag_ms", "e2e_ms", "worker_ms")} for x in rows
            ]
            entry["arms"][arm] = dict(
                records=records,
                output_hash=digest([r["out"] for r in rows]),
                scores=q,
                counters=c,
                summary=d["summary"],
            )
        data["trials"].append(entry)
    return data


def telemetry(arm, c, inputs, output):
    require(
        all(math.isfinite(x) and x >= 0 and (k == "queue_ms" or int(x) == x) for k, x in c.items()), "counter"
    )
    if arm in REFS:
        require(c["cached_tokens"] == 0, "prefix reuse")
        if arm == "base":
            require(set(c) == {"cached_tokens"}, "base proposer")
        else:
            require(
                c["calls"] > 0 and 0 <= c["accepted"] <= c["proposed"] == int(arm[1]) * c["calls"],
                "vLLM proposer",
            )
        return
    require(
        c["sequences"] == N
        and c["prefill_tokens"] == inputs
        and not any(
            c[k]
            for k in (
                "prefix_hits",
                "prefix_queries",
                "prefix_cached_tokens",
                "waiting_prefixes",
                "static_fallbacks",
                "rejected",
                "expired",
                "failed_batches",
            )
        ),
        "private inference",
    )
    require(
        0 < c["graph_replays"] == c["forwards"] == c["host_reads"] + c["extra_steps"] <= 4 * c["host_reads"],
        "graph accounting",
    )
    require(
        c["staged_captures"] <= c["staged_calls"] <= c["staged_tokens"] <= 1024 * c["staged_calls"]
        and (arm in ("early", "staged") or not c["staged_calls"]),
        "staging",
    )
    require(
        c["depth_0"] == c["bypasses"]
        and c["depth_1"] + c["depth_2"] == c["calls"] == c["readbacks"] <= c["host_reads"]
        and c["observations"] == c["calls"] + c["bypasses"]
        and c["draft_forwards"] == c["depth_1"] + 2 * c["depth_2"]
        and not c["depth_3"]
        and not c["changes"]
        and not c["probes"],
        "depth accounting",
    )
    require(
        c["calls"] <= c["device_rows"] <= 8 * c["calls"]
        and c["device_rows"] <= c["proposed"] + c["surplus"] <= 2 * c["device_rows"]
        and c["accepted"]
        == c["hit_1"] + c["hit_2"]
        <= c["evaluated"]
        == c["tried_1"] + c["tried_2"]
        <= c["proposed"]
        and c["hit_2"] <= c["tried_2"] <= c["hit_1"] <= c["tried_1"] <= c["device_rows"]
        and c["accepted"] <= output,
        "accepted prefix",
    )


def validate(t, arm):
    e = t["arms"][arm]
    scores = e["scores"]
    require(
        scores["trace_hash"] == t["trace_hash"] and scores["output_hash"] == e["output_hash"], "score pairing"
    )
    rows = []
    for i, (row, q) in enumerate(zip(e["records"], scores["values"], strict=True)):
        length, cap = row["generated"], t["caps"][i]
        require(
            type(length) is int
            and 0 < length <= cap
            and row["finish"] == ("length" if length == cap else "stop"),
            "termination",
        )
        dt, lag, worker = (row[k] for k in ("e2e_ms", "lag_ms", "worker_ms"))
        require(
            all(math.isfinite(x) and x >= 0 for x in (dt, lag, worker)) and dt + 0.01 >= lag + worker,
            "timing",
        )
        require(len(q["sim"]) == 12 and all(-1 <= x <= 1 for x in q["sim"]), "similarity")
        if t["case"] == "essay":
            require(
                len(q["nli"]) == 2 and all(0 <= x <= 1 for x in q["nli"]) and "number" not in q, "entailment"
            )
        else:
            require(
                all(q[k] in (0, 1) for k in ("number", "first_integer", "contains"))
                and q["number"] <= q["first_integer"] <= q["contains"]
                and "nli" not in q,
                "stock",
            )
        rows.append(dict(row, at=t["at"][i], limit=cap))
    require(len(rows) == N and summarize(rows) == e["summary"], "timing statistics")
    telemetry(arm, e["counters"], sum(t["lengths"]), sum(x["generated"] for x in rows))


def counts(trials, arm):
    pairs = [
        (r, q, i % 12, c)
        for t in trials
        for r, q, i, c in zip(
            t["arms"][arm]["records"], t["arms"][arm]["scores"]["values"], t["order"], t["caps"], strict=True
        )
    ]
    entries = [t["arms"][arm] for t in trials]
    lengths = [r["generated"] for r, _, _, _ in pairs]
    n = len(lengths)
    by_cap = {}
    for cap in sorted({c for _, _, _, c in pairs}):
        rows = [r for r, _, _, c in pairs if c == cap]
        by_cap[str(cap)] = dict(
            n=len(rows),
            stops=sum(r["finish"] == "stop" for r in rows),
            p95_ms=percentile([r["e2e_ms"] for r in rows], 95),
            median_tokens=median(r["generated"] for r in rows),
        )
    out = {k: median(e["summary"][k] for e in entries) for k in ("p95_ms", "p50_ms", "output_tps", "rps")}
    out.update(
        requests=n,
        tokens=sum(lengths),
        median_tokens=median(lengths),
        long128=sum(x >= 128 for x in lengths),
        long256=sum(x >= 256 for x in lengths),
        full512=sum(x == 512 for x in lengths),
        by_cap=by_cap,
        worst_p95_ms=max(e["summary"]["p95_ms"] for e in entries),
        lag_ms=max(e["summary"]["lag_p95_ms"] for e in entries),
        capped=sum(r["finish"] == "length" for r, _, _, _ in pairs),
        similarity=round(math.fsum(q["sim"][i] for _, q, i, _ in pairs) / n, 7),
        topics=sum(all(q["sim"][i] > s for j, s in enumerate(q["sim"]) if i != j) for _, q, i, _ in pairs),
        counters={k: round(math.fsum(e["counters"][k] for e in entries), 4) for k in entries[0]["counters"]},
    )
    if trials[0]["case"] == "essay":
        oracle = [q["nli"] for _, q, _, _ in pairs]
        out["favors_claim"] = sum(a > b for a, b in oracle)
        out["supports_claim"] = sum(a >= 0.5 and b < 0.5 for a, b in oracle)
        out["supports_foil"] = sum(b >= 0.5 for a, b in oracle)
    else:
        out["numbers"] = sum(q["number"] for _, q, _, _ in pairs)
        out["first_integer"] = sum(q["first_integer"] for _, q, _, _ in pairs)
        out["contains"] = sum(q["contains"] for _, q, _, _ in pairs)
        qualified = [
            int(
                r["finish"] == "stop"
                and q["number"]
                and all(q["sim"][i] > s for j, s in enumerate(q["sim"]) if j != i)
            )
            for r, q, i, _ in pairs
        ]
        out["qualified"] = sum(qualified)
        out["qualified_rps"] = round(
            median(
                sum(qualified[j * N : (j + 1) * N]) / e["summary"]["duration_s"]
                for j, e in enumerate(entries)
            ),
            5,
        )
    return out


def wins(t, refs, candidate):
    s = t["arms"][candidate]["summary"]
    return all(
        s["p95_ms"] < t["arms"][r]["summary"]["p95_ms"]
        and s["output_tps"] > t["arms"][r]["summary"]["output_tps"]
        for r in refs
    )


def contrast(a, b, case):
    n = a["requests"]
    latency = 1 - a["p95_ms"] / b["p95_ms"]
    throughput = a["output_tps"] / b["output_tps"] - 1
    checks = dict(
        p95=latency > 0.05,
        throughput=throughput > 0.05,
        completion=a["rps"] >= 0.97 * b["rps"],
        volume=9 * b["tokens"] <= 10 * a["tokens"] <= 11 * b["tokens"],
        caps=20 * (a["capped"] - b["capped"]) <= n,
        cosine=a["similarity"] + 0.01 >= b["similarity"],
        topic=20 * (b["topics"] - a["topics"]) <= n,
    )
    if case != "essay":
        checks["number"] = 20 * (b["numbers"] - a["numbers"]) <= n
    return dict(
        p95_reduction=round(latency * 100, 4),
        tps_gain=round(throughput * 100, 4),
        rps_gain=round(100 * (a["rps"] / b["rps"] - 1), 4),
        checks=checks,
    )


def resolution(trials, name, *, candidate="staged", control="fixed2", refs=REFS):
    stats = {a: counts(trials, a) for a in (candidate, control, *refs)}
    own = stats[candidate]
    n = own["requests"]
    comp = {}
    for ref in (*refs, control):
        comp[ref] = contrast(own, stats[ref], name)
        comp[ref]["wins"] = sum(wins(t, [ref], candidate) for t in trials)
    joint = sum(wins(t, refs, candidate) for t in trials)
    failures = [r + "." + k for r in refs for k, x in comp[r]["checks"].items() if not x]
    if joint < 5:
        failures.append("joint")
    if 4 * own["topics"] < 3 * n:
        failures.append("topic_floor")
    if name != "essay" and 5 * own["numbers"] < 3 * n:
        failures.append("number_floor")
    timing = joint >= 5 and all(comp[r]["checks"][k] for r in refs for k in ("p95", "throughput"))
    return dict(
        stats=stats, references=comp, joint=joint, timing=timing, failures=failures, passed=not failures
    )


def verify(data, source=None):
    require(data["source"] == TRACE_SHA and data["trace"] == BUNDLE, "source identity")
    cal = data["calibration"]
    require((cal["e5"], cal["nli"]) == (E5, NLI), "judge identity")
    controls = cal["control"]
    require(
        len(controls) == 2 * N and all(len(row) == 2 and all(0 <= x <= 1 for x in row) for row in controls),
        "controls",
    )
    cal_hits = sum(row[i % 2] > row[1 - i % 2] for i, row in enumerate(controls))
    versions = data["versions"]
    require(
        set(versions) == set(ARMS)
        and all(versions[r] == versions["base"] for r in REFS)
        and versions["staged"] == versions["fixed2"]
        and versions["base"]["vllm"] == "0.23.0"
        and all(
            len({v[k] for v in versions.values()}) == 1 for k in ("torch", "triton", "uvicorn", "fastapi")
        ),
        "stack",
    )
    rows = data["trials"]
    size = len(CASES) * ROUNDS
    require(
        len(rows) == size == len({t["trace_hash"] for t in rows}) == len({t["seed"] for t in rows}),
        "missing group",
    )
    idx = {t["seed"]: t for t in rows}
    origins = list(windows(source)) if source else None
    input_families = set()
    articles = set()
    for r in range(ROUNDS):
        seed = 11001 + 100 * r
        group = idx[seed + 2]["source"]
        require(
            len(group) == N
            and group[0][1] == 0
            and all(x[0] == group[0][0] + i and min(x[2:]) > 0 for i, x in enumerate(group))
            and all(a[1] <= b[1] for a, b in zip(group, group[1:]))
            and peak([x[1] for x in group]) >= 9,
            "source window",
        )
        if origins is not None:
            require(group == origins[r], "wrong Azure interval")
        require(group[0][0] not in input_families, "overlapping block")
        input_families.add(group[0][0])
        for j, name in enumerate(CASES):
            t = idx[seed + j]
            require(
                t["case"] == name
                and t["order"] == order(r)
                and t["at"] == schedule(name, group)
                and t["caps"] == ([512] * N if j == 0 else cap_list(group))
                and t["source"] == ([] if j == 0 else group),
                "arrival schedule",
            )
            require(
                len(t["lengths"]) == len(t["inputs"]) == len(set(t["inputs"])) == N
                and all(0 < x <= 1024 for x in t["lengths"]),
                "input lengths",
            )
            if j == 0:
                articles.update(zip(t["order"], t["inputs"], strict=True))
            if j == 2:
                require(
                    all(t[k] == idx[seed + 1][k] for k in ("lengths", "inputs", "caps", "order")),
                    "changed paired inputs",
                )
            require(set(t["arms"]) == set(ARMS), "unpaired engines")
            for arm in ARMS:
                validate(t, arm)
    require(len(articles) == N, "essay cohort")
    results = {name: resolution([t for t in rows if t["case"] == name], name) for name in CASES}
    return dict(
        results=results,
        control_hits=cal_hits,
        requests=size * N * len(ARMS),
        quality_and_timing=all(x["passed"] for x in results.values()),
        joint=sum(x["joint"] for x in results.values()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    for arg in ("raw", "scores", "trace", "source"):
        ap.add_argument("--" + arg, type=Path)
    args = ap.parse_args()
    if args.raw or args.trace or args.scores:
        if not all((args.raw, args.trace, args.scores, args.source)):
            ap.error("Export requires --raw --scores --trace and --source")
        data = export(args.raw, args.trace, args.scores)
        data["summary"] = verify(data, args.source)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        require(verify(data, args.source) == data["summary"], "summary drift")
    meta = data["summary"]
    print("requests", meta["requests"], "all conditions", meta["quality_and_timing"])
    for name in CASES:
        d = meta["results"][name]
        print(name, d["joint"], "/ 6 matched wins. Unmet requirements", d["failures"])


if __name__ == "__main__":
    main()
