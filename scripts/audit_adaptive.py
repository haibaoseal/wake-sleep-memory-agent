"""Independent full-prefix BF16 scoring on a fixed subset of the timed runs."""

import argparse
import json
from pathlib import Path

from scripts.check_generation import check
from scripts.report_adaptive import ENGINES
from scripts.report_open_loop import require


def main():
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    model = HuggingFaceLoRABackend(args.model, load_in_4bit=False, temperature=0.0).model
    require(PackedModel.supports(model), "Use the unmodified Qwen2 checkpoint")
    scores = []
    with torch.inference_mode():
        for t in json.loads(args.trace.read_bytes())["traces"]:
            if t["seed"] >= 7200:
                continue
            for a in ENGINES:
                p = args.raw / f"{a}-{t['case']}-{t['seed']}.json"
                outcome = check(model, t, p, a)
                scores.append(outcome)
                print(
                    a, t["case"], outcome["argmax"], outcome["tokens"], outcome["max_logit_gap"], flush=True
                )
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(scores, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
