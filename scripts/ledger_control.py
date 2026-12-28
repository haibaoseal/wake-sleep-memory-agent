"""After timing, compare typed lookup to model extraction on the actual input IDs."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts.audit_minutes import fields, load_raw
from scripts.open_loop import digest
from scripts.report_minutes import BUNDLE
from scripts.report_open_loop import require
from src.evidence import integer_record


def read_table(question):
    lines = question.strip().splitlines()
    if len(lines) < 3:
        raise ValueError("Missing rows")
    patterns = {
        "Job | stock | reserved": r"For job ([0-9]+), extract stock and reserved\.",
        "工单 | 库存 | 预留": r"仅提取工单 ([0-9]+) 的库存和预留。",
    }
    if lines[0] not in patterns or (match := re.match(patterns[lines[0]], lines[-1])) is None:
        raise ValueError("Unsupported task")
    pair = integer_record(lines[1:-1], match[1], 2)
    if pair[0] < pair[1]:
        raise ValueError("Reserved exceeds stock")
    return pair


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "model", "raw", "report"):
        ap.add_argument("--" + k, type=Path, required=True)
    a = ap.parse_args()
    require(digest(json.loads(a.trace.read_bytes())) == BUNDLE, "schedule mismatch")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    arms = {}
    checked = set()
    for _, x, t in load_raw(a.trace, a.raw):
        c = arms.setdefault(x["engine"], Counter())
        for p, row in zip(t["prompts"], x["rows"], strict=True):
            if p["limit"] != 128:
                continue
            # Read the prompt itself before consulting any labels. The parser
            # recognizes these two generated formats only, never arbitrary prose.
            question = (
                tok.decode(p["ids"], skip_special_tokens=False)
                .split("<|im_start|>user\n")[1]
                .split("<|im_end|>")[0]
            )
            answer = read_table(question)
            require(list(answer) == p["fields"], "typed input disagrees with reference")
            checked.add(p["rid"])
            z = fields(tok.decode(row["out"]))
            c["requests"] += 1
            if z is None:
                c["invalid"] += 1
            elif tuple(z) != answer:
                c["wrong_pair"] += 1
                c["example_values"] += int(z == [12, 3])
                c["one_correct"] += int(z[0] == answer[0] or z[1] == answer[1])
                alternatives = [tuple(map(int, line.split("|")[1:])) for line in question.splitlines()[1:-1]]
                c["another_row"] += int(tuple(z) in alternatives)
            elif row["finish"] == "stop":
                c["faithful"] += 1
            else:
                c["capped"] += 1
    result = dict(trace=BUNDLE, distinct=len(checked), arms=arms)
    with a.report.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
