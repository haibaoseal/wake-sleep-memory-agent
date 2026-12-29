"""Blind spot check. Keep free text local and never replace live scores."""

import argparse
import json
from pathlib import Path

from scripts.contract_sample import summarize
from scripts.contract_tasks import question
from scripts.minute_traces import CAPS
from scripts.open_loop import digest
from scripts.report_open_loop import require
from scripts.report_stable import ARMS, BUNDLE, DEFAULT, FIRST, classification, verify
from scripts.stable_traces import schedule


def sample(windows):
    cells = {}
    for w in windows:
        for i, (rid, _, t, k) in enumerate(schedule(w["source"], w["seed"] - FIRST)):
            cells.setdefault((k, t), []).append((digest(["stable-review", rid]), rid, w["seed"], i))
    items = []
    for k in range(24):
        for rep in (0, 1):
            t = (k + rep) % 3
            a = ARMS[(k + rep) % 4]
            _, rid, seed, i = min(cells[k, t])
            items.append((digest(["stable-order", rid])[:12], a, seed, i, rid, k, t))
    require(len(set(c[0] for c in items)) == 48, "review identity")
    return sorted(items)


def packet(a):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    bundle = json.loads((a.folder / "stable.json").read_bytes())
    require(digest(bundle) == BUNDLE, "unknown trace")
    trials = {}
    for p in (a.folder / "raw").glob("*-stable-*.json"):
        x = json.loads(p.read_bytes())
        trials[x["engine"], x["seed"]] = x["rows"]
    sheet = []
    signatures = {}
    for code, arm, seed, i, rid, topic, t in sample(bundle["traces"]):
        r = trials[arm, seed][i]
        require(r["rid"] == rid, "request mismatch")
        text = tok.decode(r["out"], skip_special_tokens=True)
        sheet.append(dict(id=code, request=question(rid, topic, CAPS[t]), answer=text))
        signatures[code] = digest(r["out"])
    with a.sheet.open("x", encoding="utf-8") as f:
        json.dump(sheet, f, ensure_ascii=False)
    with a.sheet.with_suffix(".labels.json").open("x") as f:
        json.dump(dict(output=signatures, labels=dict.fromkeys(signatures, "")), f)


def compare(data, review):
    verify(data)
    rows = []
    for code, arm, seed, i, _, _, _ in sample(data["windows"]):
        r = data["windows"][seed - FIRST]["arms"][arm]["records"][i]
        require(review["output"][code] == r[-1], "wrong answer")
        label = review["labels"][code]
        require(type(label) is str and len(label) == 3 and set(label) <= {"0", "1"}, "label")
        rows.append(dict(id=code, label=label, judge=classification(r)))
    require(set(review["labels"]) == set(review["output"]) == {r["id"] for r in rows}, "extra labels")
    return summarize(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "folder", "sheet", "labels"):
        ap.add_argument("--" + key, type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    a = ap.parse_args()
    if a.sheet and a.folder and a.model and not a.labels:
        packet(a)
    elif a.labels and not a.sheet:
        print(
            json.dumps(
                compare(json.loads(a.report.read_bytes()), json.loads(a.labels.read_bytes())), indent=2
            )
        )
    else:
        ap.error("choose --sheet with --model and --folder or --labels")


if __name__ == "__main__":
    main()
