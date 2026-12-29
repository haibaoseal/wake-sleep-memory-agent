"""Build a score-free review sheet, then compare independent labels with the frozen judge.

Keep sheets containing responses local. Use labels only to audit the judge,
never to replace timed or scored outcomes.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.audit_contract import BUNDLE, load, output_hash
from scripts.contract_tasks import question
from scripts.contract_traces import ARMS, FIRST, schedule
from scripts.open_loop import digest
from scripts.report_contract import DEFAULT, classification, verify
from scripts.report_open_loop import require


def sample(windows):
    """Take two different tiers per subject. Selection is independent of outputs and scores."""
    cells = {}
    for t in windows:
        for j, (rid, _, g, topic, _) in enumerate(schedule(t["source"], t["seed"] - FIRST)):
            cells.setdefault((topic, g), []).append((rid, t["seed"], j))
    result = []
    for topic in range(24):
        for repeat in (0, 1):
            group = 1 + (topic + repeat) % 3
            arm = ARMS[(topic + repeat) % 4]
            rid, seed, j = min(cells[topic, group], key=lambda item: digest(["case-v1", item[0]]))
            code = digest(["order-v1", rid])[:12]
            result.append((code, rid, seed, j, arm, topic, group))
    require(len({r[0] for r in result}) == 48, "duplicate review item")
    return sorted(result)


def binding(data):
    return digest([[w["arms"][a]["output_hash"] for a in ARMS] for w in data["windows"]])


def packet(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    bundle = json.loads(args.trace.read_bytes())
    require(digest(bundle) == BUNDLE, "trace")
    trials = {(x["engine"], x["seed"]): x for _, x, _ in load(args.trace, args.raw)}
    token = digest([[output_hash(trials[arm, t["seed"]]["rows"]) for arm in ARMS] for t in bundle["traces"]])
    codes = {}
    template = args.sheet.with_suffix(".labels.json")
    if template.exists() or template == args.sheet:
        raise FileExistsError(template)
    with args.sheet.open("x", encoding="utf-8") as f:
        for code, rid, seed, j, arm, topic, g in sample(bundle["traces"]):
            codes[code] = ""
            ids = trials[arm, seed]["rows"][j]["out"]
            text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            prompt = question(rid, topic, (0, 128, 256, 512)[g])
            print(json.dumps(dict(id=code, prompt=prompt, answer=text), ensure_ascii=False), file=f)

    with template.open("x", encoding="utf-8") as f:
        json.dump(
            dict(binding=token, sheet=hashlib.sha256(args.sheet.read_bytes()).hexdigest(), labels=codes),
            f,
            indent=2,
        )


def compare(data, review):
    verify(data)
    require(review["binding"] == binding(data), "review of different outputs")
    labels = review["labels"]
    require(len(labels) == 48, "need exactly 48 independent review labels")
    out = []
    for code, _, seed, j, arm, _, group in sample(data["windows"]):
        value = labels.get(code)
        require(
            type(value) is str and len(value) == 3 and set(value) <= set("01"),
            "each label must be three bits: cause, detail, unsupported assertion",
        )
        record = data["windows"][seed - FIRST]["arms"][arm]["records"][j]
        outcome = classification(record, group)
        out.append(dict(id=code, label=value, judge=outcome))
    return out


def summarize(rows):
    def tally(index):
        return sum(r["label"][index] == "1" for r in rows)

    return dict(
        n=len(rows),
        cause=tally(0),
        detail=tally(1),
        unsupported=tally(2),
        both_and_grounded=sum(r["label"] == "110" for r in rows),
        judge_positive=sum(r["judge"] == "ok" for r in rows),
        supported_rejected=dict(
            Counter(r["judge"] for r in rows if r["judge"] != "ok" and r["label"][0] == "1")
        ),
        misses_accepted=sum(r["label"][0] == "0" and r["judge"] == "ok" for r in rows),
        weak_accepted=sum(r["label"] != "110" and r["judge"] == "ok" for r in rows),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "trace", "raw", "sheet", "labels"):
        ap.add_argument("--" + key, type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    a = ap.parse_args()
    if a.sheet:
        if a.labels or not all((a.trace, a.model, a.raw)):
            ap.error("supply model, trace and raw for a new sheet")
        packet(a)
    elif a.labels:
        rows = compare(json.loads(a.report.read_bytes()), json.loads(a.labels.read_bytes()))
        print(json.dumps(summarize(rows), indent=2))
    else:
        ap.error("choose --sheet or --labels")


if __name__ == "__main__":
    main()
