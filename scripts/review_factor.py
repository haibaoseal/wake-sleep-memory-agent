"""Build or byte-check the offline ablation dashboard. No per-request data is embedded."""

import argparse
import json

from scripts.factor_challenge import check, review_errors
from scripts.factor_tail import diagnostics
from scripts.factor_traces import FIRST, schedule
from scripts.report_factor import ARMS, FOLDER, ROOT, analyze, audit, read
from scripts.report_open_loop import require

OUTPUT = ROOT / "docs/Factor-Review.html"
TEMPLATE = ROOT / "scripts/factor_view.html"


def short(item):
    return {k: item["all"][k] for k in ("n", "valid", "delivered", "p95", "goodput", "extra")} | dict(
        short=item["short"]["p95"]
    )


def render():
    r = audit()
    data = read(FOLDER)
    tail = diagnostics(data)
    views = [
        dict(
            name="六窗中位数",
            n=2139,
            current=[short(r["totals"][k]) for k in ARMS],
            old=[short(r["legacy"][k]) for k in ARMS],
            effects=r["effects"],
        )
    ]
    for x, w in zip(data["windows"], r["windows"], strict=True):
        jobs = list(schedule(x["source"], x["seed"] - FIRST))
        old = [short(analyze(x["arms"][k]["records"], jobs, True)) for k in ARMS]
        views.append(
            dict(
                name=f"{x['minute']:02}′",
                n=len(jobs),
                current=[short(w[k]) for k in ARMS],
                old=old,
                effects=w["effects"],
                timeline=[tail[x["minute"]][arm]["http"] for arm in ARMS],
                slow=[tail[x["minute"]][arm]["tail_mean_ms"] for arm in ARMS],
            )
        )
    d = dict(
        views=views,
        review=r["review"],
        challenge=check(json.loads((FOLDER / "challenge.json").read_bytes())),
        errors=review_errors(FOLDER),
        decision=r["decision"],
        exact=[r["probes"][k]["all"] for k in ARMS],
        vectors=sum(r["vectors"].values()),
        paired=r["paired"],
        wins=r["decision"]["same_windows"],
    )
    payload = json.dumps(d, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    require("<" not in payload, "unexpected markup")
    return TEMPLATE.read_text(encoding="utf-8").replace("@@PAYLOAD@@", payload)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    page = render()
    if a.check:
        require(page == OUTPUT.read_text(encoding="utf-8"), "stale report")
    else:
        OUTPUT.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
