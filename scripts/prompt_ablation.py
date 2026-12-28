"""Post-hoc quality check only. Same stock records, with and without example numbers."""

import argparse
import json
from pathlib import Path

from scripts.audit_minutes import fields
from scripts.open_loop import digest, encode
from scripts.report_minutes import BUNDLE
from scripts.report_open_loop import require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/prompt_ablation.json"
EXAMPLE = '{"stock":12,"reserved":3}'


def remove_example(prompt):
    original = ["with integer values as in " + EXAMPLE, "只返回形如 " + EXAMPLE + " 的 JSON 对象，值用整数"]
    revised = [
        'with keys "stock" and "reserved" and integer values',
        '只返回包含 "stock" 和 "reserved" 两个字段的 JSON 对象，值用整数',
    ]
    for a, b in zip(original, revised, strict=True):
        if prompt.count(a) == 1:
            return prompt.replace(a, b)
    raise ValueError("Expected an original numeric example")


def prepare(tok, source):
    d = json.loads(source.read_bytes())
    require(digest(d) == BUNDLE, "minute source")
    traces = []
    for i, t in enumerate(d["traces"]):
        arms = [[], []]
        for p in t["prompts"]:
            if p["limit"] != 128:
                continue
            text = tok.decode(p["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for k, question in enumerate((text, remove_example(text))):
                ids = tok.encode(question, add_special_tokens=False)
                require(k or ids == p["ids"], "input round trip")
                arms[k].append(dict(p, ids=ids, at=40 * len(arms[k])))
        for j in (i % 2, 1 - i % 2):
            traces.append(dict(natural=True, case="minute", seed=30000 + i * 2 + j, prompts=arms[j]))
    return dict(traces=traces, warm=d["warm"])


PREFIX = '{"stock":'


def prefixed(tok, paired):
    traces = []
    for t in paired["traces"]:
        if t["seed"] % 2 != 1:
            continue
        ps = []
        for p in t["prompts"]:
            prompt = tok.decode(p["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            require(prompt.endswith("<|im_start|>assistant\n"), "role boundary")
            ps.append(dict(p, ids=tok.encode(prompt + PREFIX, add_special_tokens=False)))
        traces.append(dict(t, seed=t["seed"] + 1000, prompts=ps))
    return dict(traces=traces, warm=paired["warm"])


def strict_fence(text):
    # Diagnostic only. Accept one complete Markdown code block, never search within prose.
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0] == "\x60\x60\x60json" and lines[-1] == "\x60\x60\x60":
        return fields("\n".join(lines[1:-1]))
    return None


def summarize(rows):
    require(len(rows) == 709 and len({r[0] for r in rows}) == 709, "cohort")
    scores = []
    for arm in (1, 2, 3, 4):
        require(all(r[arm] in ("correct", "invalid", "example", "wrong") for r in rows), "verdict")
        scores.append({k: sum(r[arm] == k for r in rows) for k in ("correct", "invalid", "example", "wrong")})
    return dict(
        n=len(rows),
        example=scores[0],
        names=scores[1],
        fence_only=scores[2],
        prefix=scores[3],
        gained=sum(a != "correct" and b == "correct" for _, a, b, *_ in rows),
        lost=sum(a == "correct" and b != "correct" for _, a, b, *_ in rows),
    )


def collect(tok, bundle, folder, pairs, prefix=False):
    for t in bundle["traces"]:
        x = json.loads((folder / f"precise-minute-{t['seed']}.json").read_bytes())
        require(x["engine"] == "precise" and x["trace_hash"] == digest(t), "mismatched trace")
        for p, row in zip(t["prompts"], x["rows"], strict=True):
            require(row["rid"] == p["rid"], "mismatched row")
            text = tok.decode(row["out"], skip_special_tokens=True, clean_up_tokenization_spaces=False)

            def verdict(pair):
                if pair is None or row["finish"] != "stop":
                    return "invalid"
                if pair == [12, 3]:
                    return "example"
                return "correct" if pair == p["fields"] else "wrong"

            rec = pairs.setdefault(p["rid"], [None] * 4)
            if prefix:
                rec[3] = verdict(fields(PREFIX + text))
            else:
                rec[t["seed"] % 2] = verdict(fields(text))
                if t["seed"] % 2 == 1:
                    rec[2] = verdict(strict_fence(text))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "trace", "raw", "prefix-trace", "prefix-raw"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--report", type=Path, default=DEFAULT)
    a = p.parse_args()
    if a.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        b = prepare(tok, a.source)
        modified = prefixed(tok, b)
        if not a.raw:
            target = a.prefix_trace or a.trace
            with target.open("xb") as f:
                f.write(encode(modified if a.prefix_trace else b))
            print(digest(modified if a.prefix_trace else b))
            return
        require(json.loads(a.trace.read_bytes()) == b, "changed schedule")
        require(json.loads(a.prefix_trace.read_bytes()) == modified, "prefix drift")
        pairs = {}
        collect(tok, b, a.raw, pairs)
        collect(tok, modified, a.prefix_raw, pairs, True)
        rows = [[i, *v] for i, v in sorted(pairs.items())]
        data = dict(
            source=BUNDLE, trace=digest(b), prefix_trace=digest(modified), rows=rows, summary=summarize(rows)
        )
        with a.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True)
            f.write("\n")
    else:
        data = json.loads(a.report.read_bytes())
        require(data["source"] == BUNDLE and data["summary"] == summarize(data["rows"]), "summary drift")
    print(data["summary"])


if __name__ == "__main__":
    main()
