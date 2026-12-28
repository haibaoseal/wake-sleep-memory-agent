"""Teacher-force every timed continuation on its own prefix. Run after timing only."""

import argparse
import json
import re
from pathlib import Path

from scripts.isolated_traces import PROBES
from scripts.open_loop import digest
from scripts.report_open_loop import require


def answer_ok(text, probe):
    # Strict short answer. Do not search later explanations for the expected string.
    first = text.strip().lstrip(" *#_\"'`")
    token = re.split(r"[\s,，;；。.!！?？:：*_\x60'\"]", first, maxsplit=1)[0]
    return token.casefold() == PROBES[probe][1].casefold()


def check(model, tok, t, d):
    import torch

    require(d["trace_hash"] == digest(t), "trace mismatch")
    rows = d["rows"]
    samples = []
    hits = []
    ends = model.generation_config.eos_token_id
    stops = set(ends if isinstance(ends, list) else [ends])
    for p, r in zip(t["prompts"], rows, strict=True):
        require(p["rid"] == r["rid"] and len(r["out"]) == p["limit"], "mismatched response")
        out = r["out"]
        end = next((i for i, v in enumerate(out) if v in stops), len(out))
        if p["probe"] >= 0:
            hits.append([p["probe"], int(answer_ok(tok.decode(out[:end]), p["probe"]))])
        samples.append((p["ids"], out, min(len(out), end + 1), end < len(out)))
    samples.sort(key=lambda row: len(row[0]))
    totals = dict(argmax=0, ties=0, within_half=0, tokens=0, natural=0, natural_ties=0, eos=0)
    worst = 0.0
    for offset in range(0, len(samples), 8):
        group = samples[offset : offset + 8]
        # Right padding occurs strictly after every scored position. Causal attention
        # prevents these pad IDs from reaching any scored prefix.
        width = max(len(ids) + len(out) - 1 for ids, out, _, _ in group)
        left = min(len(ids) - 1 for ids, _, _, _ in group)
        inp = [ids + out[:-1] + [0] * (width - len(ids) - len(out) + 1) for ids, out, _, _ in group]
        logits = model(
            input_ids=torch.tensor(inp, device=model.device), use_cache=False, logits_to_keep=width - left
        ).logits
        lengths = [len(ids) - 1 - left for ids, _, _, _ in group]
        selected = torch.stack([logits[i, j : j + len(group[i][1])] for i, j in enumerate(lengths)])
        truth = torch.tensor([r[1] for r in group], device=model.device)
        peak, idx = selected.max(dim=-1)
        actual = selected.gather(-1, truth.unsqueeze(-1)).squeeze(-1)
        gaps = peak.float() - actual.float()
        mask = (
            torch.arange(truth.size(1), device=model.device)[None, :]
            < torch.tensor([r[2] for r in group], device=model.device)[:, None]
        )
        counts = torch.stack(
            [(idx == truth).sum(), (gaps == 0).sum(), (gaps <= 0.5).sum(), ((gaps == 0) & mask).sum()]
        )
        for k, count in zip(("argmax", "ties", "within_half", "natural_ties"), counts.tolist(), strict=True):
            totals[k] += count
        worst = max(worst, gaps.max().item())
        totals["tokens"] += truth.numel()
        totals["eos"] += sum(r[3] for r in group)
        totals["natural"] += sum(r[2] for r in group)
    return dict(
        **totals,
        max_gap=worst,
        answers=sorted(hits),
        trace_hash=d["trace_hash"],
        output_hash=digest([r["out"] for r in rows]),
    )


def check_first(model, t, base, device, candidate="device"):
    """Score disputed initial choices on the identical unpadded prompt, one at a time."""
    import torch

    require(base["trace_hash"] == device["trace_hash"] == digest(t), "first-token pairing")
    counts = {"both": 0, "base": 0, candidate: 0, "neither": 0}
    gap = 0.0
    for p, a, b in zip(t["prompts"], base["rows"], device["rows"], strict=True):
        require(p["rid"] == a["rid"] == b["rid"], "mismatched prompt")
        i, j = a["out"][0], b["out"][0]
        if i == j:
            continue
        tokens = torch.tensor([p["ids"]], device=model.device)
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        x, y = (logits.max() - logits[[i, j]]).tolist()
        gap = max(gap, x, y)
        counts[("both" if y == 0 else "base") if x == 0 else (candidate if y == 0 else "neither")] += 1
    return dict(counts=counts, max_gap=gap, other_hash=digest([r["out"] for r in device["rows"]]))


def main():
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--candidate", default="device", choices=("device", "steady"))
    ap.add_argument("--engines", nargs="+", required=True)
    args = ap.parse_args()
    args.scores.mkdir(parents=True, exist_ok=True)
    backend = HuggingFaceLoRABackend(args.model, load_in_4bit=False, temperature=0.0)
    traces = json.loads(args.trace.read_bytes())["traces"]
    with torch.inference_mode():
        for arm in args.engines:
            for t in traces:
                key = f"{arm}-{t['case']}-{t['seed']}.json"
                data = json.loads((args.raw / key).read_bytes())
                dest = args.scores / key
                if dest.exists():
                    prior = json.loads(dest.read_bytes())
                    require(
                        prior["trace_hash"] == digest(t)
                        and prior["output_hash"] == digest([r["out"] for r in data["rows"]]),
                        "stale scores",
                    )
                    continue
                score = check(backend.model, backend.tokenizer, t, data)
                if arm == "base":
                    other = json.loads(
                        (args.raw / (args.candidate + "-" + key.removeprefix("base-"))).read_bytes()
                    )
                    score["initial"] = check_first(backend.model, t, data, other, args.candidate)
                with dest.open("x") as f:
                    json.dump(score, f, allow_nan=False)
                print(key, score["ties"], score["tokens"], score["max_gap"], flush=True)


if __name__ == "__main__":
    main()
