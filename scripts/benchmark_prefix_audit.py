"""Paired local HTTP runs with a warm model, empty prefix cache and numbered questions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.benchmark_serving import compare_answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18793)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pairs = []
    for index, order in enumerate(("AB", "BA", "BA", "AB")):
        runs = {}
        for arm in order:
            path = args.output / f"raw-{index}-{arm}.json"
            cmd = [
                sys.executable,
                "-m",
                "scripts.benchmark_serving",
                "--model",
                str(args.model),
                "--port",
                str(args.port),
                "--continuous",
                "--mixed",
                "--shared-prefix-words",
                "512",
                "--page-size",
                "16",
                "--prefill-chunk",
                "1024",
                "--paged-backend",
                "triton",
                "--requests",
                "64",
                "--concurrency",
                "16",
                "--empty-prefix-cache",
                "--unique-requests",
                "--output",
                str(path),
            ]
            if arm == "B":
                cmd.append("--prefix-caching")
            subprocess.run(cmd, check=True)
            runs[arm] = json.loads(path.read_text(encoding="utf-8"))
        compare_answers(runs["A"], runs["B"])
        pair = {"order": order}
        for arm in ("A", "B"):
            (level,) = runs[arm]["levels"]
            if level.get("changed_answers", 0) or level["errors"]:
                raise RuntimeError("Answer drift or transport error")
            pair[arm] = {
                k: level[k]
                for k in (
                    "requests",
                    "concurrency",
                    "elapsed_s",
                    "qps",
                    "http_ms",
                    "exact_answers",
                    "prefix_queries",
                    "prefix_hits",
                    "prefix_cached_tokens",
                    "prefill_tokens",
                    "cleared_idle_pages",
                    "static_fallbacks",
                    "triton_decode_calls",
                )
            }
        pair["changed_answers"] = runs["B"]["levels"][0]["changed_answers"]
        pairs.append(pair)
    summary = dict(schema="prefix-audit-v1", model=args.model.name, pairs=pairs)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
