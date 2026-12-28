"""Run real-GPU HTTP serving benchmarks for Triton PagedAttention and Automatic Prefix Caching.

Produces two report JSONs in the chosen output directory:
1. ``triton_serving.json`` — Gather+SDPA vs Triton Fused PagedAttention (paged-only and chunked).
2. ``prefix_caching.json`` — Triton PagedAttention without vs with block-level Prefix Caching.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _run_bench(args: list[str], out_path: Path) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "scripts.benchmark_serving", *args, "--output", str(out_path)]
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    time.sleep(4)
    return dict(json.loads(out_path.read_text(encoding="utf-8")))


def _strip_rows(run: dict[str, Any]) -> dict[str, Any]:
    """Keep compact per-level summary metrics without verbose per-request text payloads."""
    cleaned = {k: v for k, v in run.items() if k != "levels"}
    cleaned["levels"] = [{k: v for k, v in lv.items() if k != "rows"} for lv in run["levels"]]
    return cleaned


def run_triton_serving_suite(models_dir: Path, port: int) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        specs = [
            ("Qwen2.5-1.5B-Instruct", 1024),
            ("Qwen2.5-0.5B-Instruct", 512),
        ]
        for model_name, chunk_budget in specs:
            model_path = models_dir / model_name
            common = [
                "--model",
                str(model_path),
                "--port",
                str(port),
                "--continuous",
                "--mixed",
                "--context-words",
                "1024",
                "--page-size",
                "16",
                "--requests",
                "64",
                "--concurrency",
                "8",
                "16",
            ]
            # 1) Paged-only: Gather vs Triton
            g_po_path = tmp_dir / f"{model_name}_gather_po.json"
            t_po_path = tmp_dir / f"{model_name}_triton_po.json"
            g_po = _run_bench([*common, "--paged-backend", "gather"], g_po_path)
            t_po = _run_bench(
                [*common, "--paged-backend", "triton", "--baseline", str(g_po_path)], t_po_path
            )
            runs.append({"profile": "gather_paged_only", **_strip_rows(g_po)})
            runs.append({"profile": "triton_paged_only", **_strip_rows(t_po)})

            # 2) Paged + Chunked Prefill: Gather vs Triton
            g_ch_path = tmp_dir / f"{model_name}_gather_ch.json"
            t_ch_path = tmp_dir / f"{model_name}_triton_ch.json"
            g_ch = _run_bench(
                [*common, "--prefill-chunk", str(chunk_budget), "--paged-backend", "gather"],
                g_ch_path,
            )
            t_ch = _run_bench(
                [
                    *common,
                    "--prefill-chunk",
                    str(chunk_budget),
                    "--paged-backend",
                    "triton",
                    "--baseline",
                    str(g_ch_path),
                ],
                t_ch_path,
            )
            runs.append({"profile": f"gather_chunk_{chunk_budget}", **_strip_rows(g_ch)})
            runs.append({"profile": f"triton_chunk_{chunk_budget}", **_strip_rows(t_ch)})

    return {
        "simulated": False,
        "workload": "mixed_output_lengths_plus_1024_word_long_prompts_25pct",
        "runs": runs,
    }


def run_prefix_caching_suite(models_dir: Path, port: int) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        specs = [
            ("Qwen2.5-1.5B-Instruct", 1024),
            ("Qwen2.5-0.5B-Instruct", 512),
        ]
        for model_name, chunk_budget in specs:
            model_path = models_dir / model_name
            common = [
                "--model",
                str(model_path),
                "--port",
                str(port),
                "--continuous",
                "--mixed",
                "--shared-prefix-words",
                "512",
                "--page-size",
                "16",
                "--prefill-chunk",
                str(chunk_budget),
                "--paged-backend",
                "triton",
                "--requests",
                "64",
                "--concurrency",
                "1",
                "8",
                "16",
            ]
            base_path = tmp_dir / f"{model_name}_no_apc.json"
            apc_path = tmp_dir / f"{model_name}_apc.json"
            base = _run_bench(common, base_path)
            apc = _run_bench([*common, "--prefix-caching", "--baseline", str(base_path)], apc_path)
            runs.append({"profile": "triton_no_apc", **_strip_rows(base)})
            runs.append({"profile": "triton_apc", **_strip_rows(apc)})

    return {
        "simulated": False,
        "workload": "shared_512_word_system_prompt_mixed_outputs",
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "perf")
    parser.add_argument("--port", type=int, default=18779)
    parser.add_argument("--only", choices=("all", "triton", "apc"), default="all")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "triton"):
        triton_data = run_triton_serving_suite(args.models_dir, args.port)
        (out_dir / "triton_serving.json").write_text(json.dumps(triton_data, indent=2), encoding="utf-8")
        print(f"Wrote {out_dir / 'triton_serving.json'}", flush=True)
    if args.only in ("all", "apc"):
        apc_data = run_prefix_caching_suite(args.models_dir, args.port)
        (out_dir / "prefix_caching.json").write_text(json.dumps(apc_data, indent=2), encoding="utf-8")
        print(f"Wrote {out_dir / 'prefix_caching.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
