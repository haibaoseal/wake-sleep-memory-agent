"""Build or verify the single-file replay console using exported observations only."""

import argparse
import json
from pathlib import Path

from scripts.contract_traces import ARMS, BUDGETS, FIRST, GROUPS, schedule
from scripts.report_contract import DEFAULT, VIEWS, classification, verify
from scripts.report_open_loop import require

OUTPUT = DEFAULT.parents[2] / "docs/Contract-Review.html"


def clock(window, arm, generation):
    """By arrival second. Each request belongs to exactly one outcome bucket."""
    bars = [[0, 0, 0] for _ in range(60)]
    records = window["arms"][arm]["records"]
    for r, (_, at, group, _, _) in zip(
        records, schedule(window["source"], window["seed"] - FIRST), strict=True
    ):
        if generation and group == 0:
            continue
        reason = classification(r, group)
        k = 2 if reason != "ok" else int(r[0] > BUDGETS[group])
        bars[int(at // 1000)][k] += 1
    return bars


def payload(data):
    r = verify(data)
    windows = []
    for i, t in enumerate(data["windows"]):
        series = {}
        for view in ("generation", "all"):
            series[view] = {}
            for arm in ARMS:
                rows = clock(t, arm, view == "generation")
                counts = list(map(sum, zip(*rows, strict=True)))
                s = r["windows"][i][arm][view]
                require(counts == [s["good"], s["ok"] - s["good"], s["n"] - s["ok"]], "timeline drift")
                series[view][arm] = rows
        windows.append(dict(start=t["minute"], peak=r["peaks"][i], series=series))
    # Omit output hashes and per-request data from the HTML.
    return dict(arms=ARMS, groups=GROUPS, views=VIEWS, clocks=windows, result=r)


def render(data):
    body = json.dumps(payload(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    require("<" not in body and ">" not in body, "unexpected dynamic markup")
    template = Path(__file__).with_name("contract_view.html").read_text(encoding="utf-8")
    require(template.count("__PAYLOAD__") == 1, "template")
    return template.replace("__PAYLOAD__", body)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    a = ap.parse_args()
    result = render(json.loads(a.report.read_bytes()))
    if a.check:
        require(a.output.read_text(encoding="utf-8") == result, "stale contract report")
        print("Verified offline timeline, outcome counts and report")
    else:
        with a.output.open("w", encoding="utf-8", newline="\n") as f:
            f.write(result)


if __name__ == "__main__":
    main()
