"""Render a self-contained offline report with a fixed gate and deadline sensitivity."""

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.minute_traces import layout
from scripts.report_minutes import ARMS, DEADLINES, DEFAULT, stats, verify
from scripts.report_open_loop import require

OUTPUT = DEFAULT.parents[2] / "docs/Minute-Review.html"


def sensitivity(data, scale):
    rows = []
    limits = {k: int(v * scale) for k, v in DEADLINES.items()}
    for r, t in enumerate(data["trials"]):
        plan = list(layout(t["source"], r))
        scores = {name: stats(t["arms"][name]["records"], plan, limits)[0] for name in ARMS}
        rows.append(scores)
    return rows


def make_view(data):
    result = verify(data)
    require(result == data["summary"], "invalid summary")
    preset = []
    for scale in (0.5, 1.0, 1.5, 2.0):
        rows = sensitivity(data, scale)
        if scale == 1:
            require(rows == result["windows"], "deadline drift")
        speeds = [median(row[a]["goodput"] for row in rows) for a in ARMS]
        short = [sum(t[a]["classes"]["128"]["good"] for t in rows) for a in ARMS]
        passed = [sum(t[a]["good"] for t in rows) for a in ARMS]
        wins = sum(
            all(
                t["predict"]["goodput"] > t[r]["goodput"] and t["predict"]["p95"] < t[r]["p95"]
                for r in ("base", "v1")
            )
            for t in rows
        )
        preset.append(
            dict(
                speed=speeds,
                short=short,
                good=passed,
                wins=wins,
                windows=[[t[a]["goodput"] for a in ARMS] for t in rows],
            )
        )
    summary = [result["arms"][a] for a in ARMS]
    marks = []
    for i, t in enumerate(data["trials"]):
        buckets = [0] * 60
        for x in t["source"]:
            buckets[x[1] // 10000000] += 1
        marks.append(
            dict(
                minute=t["minute"],
                load=buckets,
                peak=result["peaks"][i],
                n=len(t["source"]),
                p95=[result["windows"][i][a]["p95"] for a in ARMS],
            )
        )
    # Only numeric measurements, no text, filenames, request IDs or prompts.
    return dict(
        summary=summary,
        marks=marks,
        preset=preset,
        passed=result["passed"],
        checks=[k for k, v in result["checks"].items() if not v],
    )


def render(data):
    blob = json.dumps(make_view(data), separators=(",", ":"), allow_nan=False, sort_keys=True)
    require("<" not in blob and ">" not in blob, "unexpected markup")
    page = Path(__file__).with_name("minute_view.html").read_text(encoding="utf-8")
    return page.replace("@STUDY@", blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    page = render(json.loads(DEFAULT.read_bytes()))
    if a.check:
        require(a.out.read_text(encoding="utf-8") == page, "HTML drift")
        print("Offline minute review verified")
    else:
        with a.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(page)
        print(a.out)


if __name__ == "__main__":
    main()
