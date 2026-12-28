"""Untimed shared-prefix diagnostics on fresh HF forward passes, without either serving scheduler."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.open_loop import digest
from scripts.report_minutes import ARMS, BUNDLE, CAPS
from scripts.report_open_loop import require


def fork(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


def select_prefixes(trace, raw):
    bundle = json.loads(trace.read_bytes())
    require(digest(bundle) == BUNDLE, "trace identity")
    comparisons = {k: Counter() for k in ARMS if k != "base"}
    cases = []
    fingerprints = {}
    for t in bundle["traces"]:
        ids = {}
        for arm in ARMS:
            key = f"{arm}-minute-{t['seed']}"
            data = json.loads((raw / (key + ".json")).read_bytes())
            require(data["trace_hash"] == digest(t), "hash")
            ids[arm] = [row["out"] for row in data["rows"]]
            require(len(ids[arm]) == len(t["prompts"]), "coverage")
            fingerprints[key] = digest(ids[arm])
        per_cap = Counter()
        for j, p in enumerate(t["prompts"]):
            b = ids["base"][j]
            for arm, c in comparisons.items():
                a = ids[arm][j]
                pos = fork(b, a)
                c["total"] += 1
                c["first"] += int(bool(a and b and a[0] == b[0]))
                c["identical"] += int(pos is None)
                if pos is not None:
                    c["shared_before_fork"] += pos
            a = ids["predict"][j]
            pos = fork(b, a)
            cap = p["limit"]
            # No stop tokens are stored. Don't guess which EOS ended the shorter reply.
            if pos is None or pos >= min(len(a), len(b)) or per_cap[cap] >= 12:
                continue
            per_cap[cap] += 1
            cases.append(
                (p["ids"] + a[:pos], a[pos], b[pos], dict(seed=t["seed"], index=j, cap=cap, common=pos))
            )
    require(cases, "no divergent non-stop token pairs")
    return comparisons, cases, fingerprints


def calculate(model_path, cases):
    import torch
    from transformers import AutoModelForCausalLM

    from src.wake_engine.packed_generation import project_logits

    torch.set_float32_matmul_precision("highest")
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )

    def hidden(prefix):
        x = torch.tensor([prefix], device="cuda")
        return model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]

    rows = []
    picks = []
    with torch.inference_mode():
        for prefix, _, _, meta in cases:
            x = hidden(prefix)
            old = project_logits(x, model.lm_head, False)[0]
            new = project_logits(x, model.lm_head, True)[0]
            a, b = old.argmax().item(), new.argmax().item()
            candidates = torch.unique(
                torch.cat([new.topk(8).indices, old.topk(8).indices, old.argmax().view(1)])
            )
            precise = model.lm_head.weight[candidates].double() @ x[0].double()
            winner = candidates[precise.argmax()].item()
            rows.append(
                dict(
                    **meta,
                    rounded_tie=int((old == old.max()).sum().item()) > 1,
                    changed=a != b,
                    old_local=a == winner,
                    new_local=b == winner,
                )
            )
            picks.append((a, b))
        # Same checkpoint promoted to FP32, TF32 disabled. This is a diagnostic reference.
        model.float()
        for (prefix, a, b, _), (left, right), result in zip(cases, picks, rows, strict=True):
            logits = model.lm_head(hidden(prefix))[0]
            top = logits.topk(2).values
            best = logits.argmax().item()
            result.update(
                gap=round((top[0] - top[1]).item(), 7),
                predict=a == best,
                base=b == best,
                old_fp32=left == best,
                new_fp32=right == best,
            )
    return rows


def summarize(rows):
    keys = "rounded_tie changed old_local new_local old_fp32 new_fp32 predict base".split()
    for r in rows:
        require(
            all(type(r[k]) is bool for k in keys)
            and not (r["predict"] and r["base"])
            and r["cap"] in CAPS
            and r["gap"] >= 0,
            "diagnostic",
        )
    return dict(
        n=len(rows), close=sum(r["gap"] < 0.25 for r in rows), **{k: sum(r[k] for r in rows) for k in keys}
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "raw", "model", "report"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    comparisons, cases, hashes = select_prefixes(a.trace, a.raw)
    print(len(cases), comparisons, flush=True)
    rows = calculate(a.model, cases)
    data = dict(trace=BUNDLE, comparisons=comparisons, outputs=hashes, rows=rows, summary=summarize(rows))
    with a.report.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    print(data["summary"])


if __name__ == "__main__":
    main()
