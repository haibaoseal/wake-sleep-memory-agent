"""Offline review with deadline sensitivity. Rebuild strictly from verified measurements."""

import argparse
import json

from scripts.report_open_loop import require
from scripts.report_stable import ARMLABELS, ARMS, DEFAULT, ROOT, classification, verify
from scripts.stable_logits import TARGET
from scripts.stable_logits import verify as validate
from scripts.stable_sample import compare
from scripts.stable_traces import DEADLINES, schedule

OUTPUT = ROOT / "docs/Stable-Review.html"
TEMPLATE = ROOT / "scripts/stable_view.html"


def render():
    data = json.loads(DEFAULT.read_bytes())
    result = verify(data)
    logits = validate(json.loads(TARGET.read_bytes()), data)
    labels = compare(data, json.loads((DEFAULT.parent / "stable_labels.json").read_bytes()))
    windows = []
    for i, w in enumerate(data["windows"]):
        plan = list(schedule(w["source"], i))
        tests = {}
        for arm in ARMS:
            s = result["windows"][i][arm]
            records = w["arms"][arm]["records"]
            trials = [
                [r[0], r[1], tier, int(classification(r) == "ok")]
                for r, (_, _, tier, _) in zip(records, plan, strict=True)
            ]
            require(
                sum(ok and ms <= DEADLINES[k] for ms, _, k, ok in trials) == s["all"]["delivered"],
                "deadline drift",
            )
            tests[arm] = dict(trials=trials, duration=s["all"]["seconds"])
        windows.append(dict(minute=w["minute"], measurements=tests, peak=result["windows"][i]["peak400"]))
    payload = dict(
        windows=windows,
        probes=result["probes"],
        logits=logits,
        labels=labels,
        decision=result["decision"],
        arms=ARMS,
        labelsByArm=ARMLABELS,
        deadlines=DEADLINES,
    )
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    require("<" not in encoded, "unexpected markup")
    return TEMPLATE.read_text(encoding="utf-8").replace("@@PAYLOAD@@", encoded)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    page = render()
    if a.check:
        require(OUTPUT.read_text(encoding="utf-8") == page, "stale report")
    else:
        OUTPUT.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
