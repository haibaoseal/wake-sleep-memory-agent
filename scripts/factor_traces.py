"""A fresh set of disjoint one-minute clocks. All requests are natural generations."""

import argparse
from pathlib import Path

from scripts.contract_tasks import question
from scripts.minute_traces import CAPS, layout, select
from scripts.open_loop import digest, encode
from scripts.report_open_loop import require

FIRST = 51000
ARMS = ("base", "v1", "pinned", "compact", "order", "risk", "both")
DEADLINES = (1000, 4000, 8000)
MINUTES = (1, 13, 27, 31, 42, 54)


def schedule(block, r):
    for rid, at, cap, topic in layout(block, r + 18):
        yield rid, at, CAPS.index(cap), topic


def probes(traces):
    """One input per topic, balanced across tiers. No outcome-dependent selection."""
    cells = {}
    for t in traces:
        for i, p in enumerate(t["prompts"]):
            key = (p["topic"], p["tier"])
            cells.setdefault(key, []).append((digest(["counterfactual", p["rid"]]), t["seed"], i))
    return [min(cells[j, j % 3])[1:] for j in range(24)]


def make(tok, source, pilot=False):
    def ids(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )

    traces = []
    for r, (minute, block) in enumerate(select(source, rank=3)):
        require(minute == MINUTES[r], "clock")
        items = []
        for rid, at, tier, topic in schedule(block, r):
            if pilot:
                rid += 100000
                at = len(items) * 80
                tier = len(items) % 3
            text = question(rid, topic, CAPS[tier])
            instruction = (
                " Use one paragraph. State explicitly how the reported facts explain the outcome. Avoid repetition and label any hypothetical example."
                if topic < 12
                else "只写一段话，明确说明记录中的事实如何导致这个结果。避免重复，假设的例子要注明。"
            )
            tokens = ids(text + instruction)
            require(0 < len(tokens) <= 1536, "length")
            items.append(dict(rid=rid, at=at, tier=tier, topic=topic, ids=tokens, limit=512))
            if pilot and len(items) == 18:
                break
        traces.append(
            dict(
                natural=True,
                case="factor",
                seed=FIRST + r if not pilot else 52000,
                minute=minute,
                source=[] if pilot else block,
                prompts=items,
            )
        )
        if pilot:
            break
    warm = dict(
        natural=True,
        case="factor",
        seed=5,
        prompts=[
            dict(
                ids=ids(f"Describe how label {i} can help identify a package."),
                rid=93000 + i,
                at=i * 10,
                limit=32,
            )
            for i in range(8)
        ],
    )
    return dict(traces=traces, warm=[warm], prime=[warm])


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "source", "trace"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    d = make(AutoTokenizer.from_pretrained(a.model, local_files_only=True), a.source, a.pilot)
    if not a.pilot:
        require(len(probes(d["traces"])) == 24, "coverage")
    with a.trace.open("xb") as f:
        f.write(encode(d))
    print(digest(d), [(t["minute"], len(t["prompts"])) for t in d["traces"]])


if __name__ == "__main__":
    main()
