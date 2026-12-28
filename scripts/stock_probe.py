"""Diagnostic only. Preserve the old ledgers but isolate the arithmetic subtask."""

import argparse
import json
from pathlib import Path

from scripts.audit_minutes import availability, fields
from scripts.natural_traces import quantity
from scripts.open_loop import digest, encode
from scripts.report_natural import BUNDLE
from scripts.report_open_loop import require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/stock_probe.json"


def variants(tok, ids, r, topic):
    """Retain the ledger and chat prefix verbatim, replacing only the last instruction."""
    full = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    code = 101 + 24 * r + topic
    if topic < 12:
        marker = f"\nFor job {code},"
        tails = [
            f"For job {code}, return only the integer number of available units (stock minus reserved). No explanation.",
            f'For job {code}, extract stock and reserved. Return only a JSON object with integer values as in {{"stock":12,"reserved":3}}. No explanation.',
        ]
    else:
        marker = f"\n只处理工单 {code}。"
        tails = [
            f"仅计算工单 {code} 的可用数量（库存减去预留）。只写一个阿拉伯数字表示的整数。不要解释。",
            f'仅提取工单 {code} 的库存和预留。只返回形如 {{"stock":12,"reserved":3}} 的 JSON 对象，值用整数。不要解释。',
        ]
    prefix, suffix = full.split(marker)
    end = "<|im_end|>" + suffix.split("<|im_end|>")[-1]
    a, b = quantity(r, topic)
    require(f"\n{code} / {a} / {b}\n" in prefix + "\n" and prefix.count(f"\n{code} / ") == 1, "job identity")
    require(tok.encode(full, add_special_tokens=False) == ids, "tokenizer round trip")
    return [tok.encode(prefix + "\n" + tail + end, add_special_tokens=False) for tail in tails]


def build(tok, source):
    previous = json.loads(source.read_bytes())
    require(digest(previous) == BUNDLE, "use the frozen primary NATURAL bundle")
    tasks = []
    for t in previous["traces"]:
        if t["case"] != "azure":
            continue
        r = (t["seed"] - 11001) // 100
        batches = [[], []]
        for j, p in enumerate(t["prompts"]):
            for k, tokens in enumerate(variants(tok, p["ids"], r, p["topic"])):
                batches[k].append(dict(ids=tokens, rid=p["rid"], topic=p["topic"], limit=128, at=j * 20))
        for k in (r % 2, 1 - r % 2):
            tasks.append(dict(case="minute", seed=29000 + 2 * r + k, prompts=batches[k], natural=True))
    return dict(traces=tasks, warm=previous["warm"])


def score(tok, bundle, raw):
    results = []
    for t in bundle["traces"]:
        k = t["seed"] - 29000
        source = json.loads((raw / f"precise-minute-{t['seed']}.json").read_bytes())
        require(source["trace_hash"] == digest(t) and source["engine"] == "precise", "worker mismatch")
        values = []
        for p, row in zip(t["prompts"], source["rows"], strict=True):
            require(p["rid"] == row["rid"] and "error" not in row, "incomplete response")
            a, b = quantity(k // 2, p["topic"])
            text = tok.decode(row["out"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if k % 2 == 0:
                valid = text.strip().isascii() and text.strip().isdecimal()
                ok = text.strip() == str(a - b)
            else:
                pair = fields(text)
                valid = pair is not None
                ok = pair == [a, b] and availability(text) == a - b
            values.append([int(valid), int(ok and row["finish"] == "stop")])
        results.append(
            dict(arm=k % 2, round=k // 2, values=values, hash=digest([x["out"] for x in source["rows"]]))
        )
    return results


def totals(data):
    rows = data["trials"]
    require(
        data["source"] == BUNDLE and sorted(2 * t["round"] + t["arm"] for t in rows) == list(range(12)),
        "coverage",
    )
    scores = {}
    for t in rows:
        require(len(t["values"]) == 24 and all(0 <= b <= a <= 1 for a, b in t["values"]), "invalid judgement")
        scores[t["round"], t["arm"]] = t["values"]
    pairs = [(a, b) for r in range(6) for a, b in zip(scores[r, 0], scores[r, 1], strict=True)]
    return dict(
        n=len(pairs),
        direct_format=sum(a[0] for a, _ in pairs),
        direct=sum(a[1] for a, _ in pairs),
        json_format=sum(b[0] for _, b in pairs),
        extracted=sum(b[1] for _, b in pairs),
        gained=sum(b[1] > a[1] for a, b in pairs),
        lost=sum(a[1] > b[1] for a, b in pairs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "source", "trace", "raw"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--report", type=Path, default=DEFAULT)
    a = p.parse_args()
    if a.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        if not (a.source and a.trace):
            p.error("supply source and trace")
        bundle = build(tok, a.source)
        if not a.raw:
            with a.trace.open("xb") as f:
                f.write(encode(bundle))
            print(digest(bundle))
            return
        require(json.loads(a.trace.read_bytes()) == bundle, "request drift")
        data = dict(source=BUNDLE, bundle=digest(bundle), trials=score(tok, bundle, a.raw))
        data["summary"] = totals(data)
        with a.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(a.report.read_bytes())
        require(data["summary"] == totals(data), "summary drift")
    print(data["summary"])


if __name__ == "__main__":
    main()
