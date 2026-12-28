"""Secondary text audit. It never rescues a failed first-line contract."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.natural_traces import quantity
from scripts.open_loop import digest
from scripts.report_natural import ARMS, DEFAULT
from scripts.report_open_loop import require

REPORT = DEFAULT.with_name("inventory.json")
NUMBER = r"(?<![0-9])([0-9]{1,4})(?![0-9]|\s*[-+=*/]|[.][0-9])"
LABELS = [
    re.compile(r"(?:可用(?:库存|物资|商品|的)?(?:数目|数量|数|量)?|剩余数量)\s*(?:为|是|:|=)?\s*" + NUMBER),
    re.compile(r"\b(?:available(?: units)?|units (?:still )?available)\s*(?:is|are|:|=)\s*" + NUMBER, re.I),
    re.compile(r"\b(?:there are|we have)\s+" + NUMBER + r"\s+units? (?:still )?available\b", re.I),
]
EQUATION = re.compile(r"(?<![0-9])([0-9]{1,4})\s*-\s*([0-9]{1,4})\s*=\s*" + NUMBER)


def classify(text, stock, reserved):
    """Only unambiguous, explicit quantities in the first 384 characters."""
    cleaned = unicodedata.normalize("NFKC", text[:384]).replace("−", "-").replace("*", "")
    values = {int(m[1]) for r in LABELS for m in r.finditer(cleaned)}
    for m in EQUATION.finditer(cleaned):
        if (int(m[1]), int(m[2])) == (stock, reserved):
            values.add(int(m[3]))
    if len(values) != 1:
        return "unknown"
    value = values.pop()
    if value == stock - reserved:
        return "correct"
    return "reserved" if value == reserved else "other"


def extract(data, raw, model):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    table = {}
    for t in data["trials"]:
        if t["case"] == "essay":
            continue
        r = (t["seed"] - 11001) // 100
        for arm in ARMS:
            name = f"{arm}-{t['case']}-{t['seed']}.json"
            d = json.loads((raw / name).read_bytes())
            ids = [row["out"] for row in d["rows"]]
            require(t["trace_hash"] == d["trace_hash"], "unexpected trace")
            values = [
                classify(tok.decode(output), *quantity(r, i))
                for output, i in zip(ids, t["order"], strict=True)
            ]
            table[name] = dict(output_hash=digest(ids), values=values)
    return table


def summarize(data, table):
    results = {}
    names = set()
    for t in data["trials"]:
        case = t["case"]
        if case == "essay":
            continue
        for arm in ARMS:
            label = f"{arm}-{case}-{t['seed']}.json"
            names.add(label)
            row = table[label]
            require(row["output_hash"] == t["arms"][arm]["output_hash"], "mismatched inventory data")
            require(
                len(row["values"]) == len(t["inputs"])
                and set(row["values"]) <= {"correct", "other", "reserved", "unknown"},
                "invalid observations",
            )
            results.setdefault(case, {}).setdefault(arm, Counter()).update(row["values"])
    require(names == set(table), "inventory coverage")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--input", type=Path, default=DEFAULT)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()
    data = json.loads(args.input.read_bytes())
    if args.raw or args.model:
        if not (args.raw and args.model):
            ap.error("Supply model and raw outputs together")
        table = extract(data, args.raw, args.model)
        result = summarize(data, table)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(dict(trials=table, summary=result), f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
    else:
        saved = json.loads(args.report.read_bytes())
        result = summarize(data, saved["trials"])
        require(result == saved["summary"], "inventory drift")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
