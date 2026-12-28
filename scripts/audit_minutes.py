"""Anonymous offline scoring. Neither evaluator participates in serving."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.audit_natural import E5, NLI, assess
from scripts.minute_traces import CAPS
from scripts.open_loop import digest
from scripts.report_open_loop import require


def fields(text):
    """No repair, fenced text, repeated keys, booleans or accidental coercions."""

    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("Duplicate field")
        return d

    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if type(obj) is not dict or set(obj) != {"stock", "reserved"}:
        return None
    data = [obj["stock"], obj["reserved"]]
    if not all(type(n) is int for n in data) or not 0 <= data[1] <= data[0]:
        return None
    return data


def availability(text):
    pair = fields(text)
    if pair is None:
        raise ValueError("A valid stock record is required")
    return pair[0] - pair[1]


def load_raw(trace, raw):
    d = json.loads(trace.read_bytes())
    trials = {t["seed"]: t for t in d["traces"]}
    for f in sorted(raw.glob("*.json")):
        x = json.loads(f.read_bytes())
        t = trials[x["seed"]]
        require(
            x["trace_hash"] == digest(t) and f.name == f"{x['engine']}-minute-{x['seed']}.json",
            "wrong schedule",
        )
        for p, row in zip(t["prompts"], x["rows"], strict=True):
            require(
                all(p[k] == row[k] for k in ("rid", "at", "limit")) and row["tokens"] == len(p["ids"]),
                "changed request",
            )
            require(len(row["out"]) == row["generated"] and row["limit"] in CAPS, "token accounting")
        yield f.name, x, t


def score(args):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cache = {}
    keys = set()
    links = {}
    for name, x, t in load_raw(args.trace, args.raw):
        entries = []
        for p, row in zip(t["prompts"], x["rows"], strict=True):
            ids = tuple(row["out"])
            if ids not in cache:
                cache[ids] = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            text = cache[ids]
            if p["fields"] is not None:
                item = fields(text)
                value = {"valid": item is not None, "exact": item == p["fields"]}
            elif not text.strip():
                value = {"empty": True}
            else:
                value = (p["topic"], -1, text)
                keys.add(value)
            entries.append(value)
        links[name] = dict(trace=x["trace_hash"], out=digest([r["out"] for r in x["rows"]]), values=entries)
    print("Unique semantic answers", len(keys), flush=True)
    with torch.inference_mode():
        evaluated, controls = assess(
            sorted(keys, key=digest), SimpleNamespace(e5=args.e5, nli=args.nli, device="cuda")
        )
    for record in links.values():
        record["values"] = [evaluated[k] if isinstance(k, tuple) else k for k in record["values"]]
    with args.scores.open("x", encoding="utf-8") as f:
        json.dump(dict(calibration=dict(e5=E5, nli=NLI, control=controls), trials=links), f, allow_nan=False)
    print("Verified scores", len(links), len(cache), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "trace", "raw", "scores", "e5", "nli"):
        ap.add_argument("--" + k, type=Path, required=True)
    score(ap.parse_args())


if __name__ == "__main__":
    main()
