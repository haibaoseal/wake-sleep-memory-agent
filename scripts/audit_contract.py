"""Read-only join of clock, raw HTTP rows and an anonymous semantic evaluation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.audit_minutes import fields
from scripts.audit_natural import E5, NLI, assess
from scripts.contract_references import REFERENCES
from scripts.contract_traces import ARMS, FIRST, table
from scripts.natural_traces import EOS
from scripts.open_loop import digest, summarize
from scripts.report_open_loop import require

BUNDLE = "620246324080e197150e29483e23bcffc30d9617e5e88bd0f59d7dae9c46921d"
PLAN = "f8a1bfc0346e93ea6abfdb28a3880770555ff54da079c466bc131418ffe04154"


def check_row(p, row, context):
    require(
        all(row[k] == p[k] for k in ("rid", "at", "limit")) and row["tokens"] == len(p["ids"]),
        "changed input",
    )
    ids = row["out"]
    require(type(ids) is list and len(ids) == row["generated"] and not EOS.intersection(ids), "output tokens")
    if not p["group"]:
        require(
            table(p["rid"], context) == (p["lookup"], p["fields"])
            and not ids
            and row["limit"] == row["tokens"] == 0
            and row["finish"] == "lookup"
            and type(row["record"]) is str,
            "explicit table route",
        )
    else:
        require(
            "lookup" not in p
            and "record" not in row
            and row["limit"] == 512
            and 0 < row["tokens"] <= 1536
            and len(ids) <= 512
            and row["finish"] == ("stop" if len(ids) < 512 else "length")
            and all(type(i) is int and 0 <= i < 151936 for i in ids),
            "generation accounting",
        )


def load(trace, raw):
    bundle = json.loads(trace.read_bytes())
    require(digest(bundle) == BUNDLE, "unexpected input")
    trials = {t["seed"]: t for t in bundle["traces"]}
    require(set(trials) == set(range(FIRST, FIRST + 6)), "coverage")
    expected = {f"{arm}-contract-{seed}.json" for arm in ARMS for seed in trials}
    require({p.name for p in raw.glob("*.json")} == expected, "worker files")
    for name in sorted(expected):
        x = json.loads((raw / name).read_bytes())
        t = trials[x["seed"]]
        require(
            x["trace_hash"] == digest(t)
            and x["case"] == "contract"
            and name == f"{x['engine']}-contract-{x['seed']}.json",
            "trace binding",
        )
        require(summarize(x["rows"]) == x["summary"] and x["summary"]["errors"] == 0, "worker errors")
        for p, row, source in zip(t["prompts"], x["rows"], t["source"], strict=True):
            check_row(p, row, source[2])
        yield name, x, t


def output_hash(rows):
    return digest([r.get("record", r["out"]) for r in rows])


def score(args):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    keys = set()
    links = {}
    for name, x, t in load(args.trace, args.raw):
        values = []
        for p, r in zip(t["prompts"], x["rows"], strict=True):
            if not p["group"]:
                got = fields(r["record"])
                values.append(dict(valid=got is not None, exact=got == p["fields"]))
                continue
            text = tok.decode(r["out"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if not text.strip():
                values.append({"empty": True})
            else:
                key = (p["topic"], -1, text)
                keys.add(key)
                values.append(key)
        links[name] = dict(trace=x["trace_hash"], out=output_hash(x["rows"]), values=values)
    print(len(keys), "unique topic/answer pairs", flush=True)
    with torch.inference_mode():
        evaluated, controls = assess(
            sorted(keys, key=digest),
            SimpleNamespace(e5=args.e5, nli=args.nli, device="cuda"),
            descriptions=[r[0] for r in REFERENCES],
            claims=[r[1:] for r in REFERENCES],
        )
    for link in links.values():
        link["values"] = [evaluated[v] if isinstance(v, tuple) else v for v in link["values"]]
    cal = dict(e5=E5, nli=NLI, control=controls, references=digest(REFERENCES))
    with args.scores.open("x", encoding="utf-8") as f:
        json.dump(dict(calibration=cal, trials=links), f, allow_nan=False)
    print("Scored", len(links), "clock/worker pairs", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "trace", "raw", "scores", "e5", "nli"):
        ap.add_argument("--" + k, type=Path, required=True)
    score(ap.parse_args())


if __name__ == "__main__":
    main()
