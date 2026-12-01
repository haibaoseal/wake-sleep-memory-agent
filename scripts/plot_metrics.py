"""Generate publication-grade comparison charts from 5-cycle Wake-Sleep experiments.

Reads `outputs/wake_sleep_5cycle_metrics.json` and writes 300-DPI PNG figures
into `assets/` so they can be embedded directly in `README.md`:
  - assets/forgetting_and_accuracy_curves.png
  - assets/prompt_tokens_and_ttft.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARM_STYLES: dict[str, dict[str, Any]] = {
    "Wake-Sleep (1:3 Replay + Gate)": {
        "color": "#0F766E",
        "marker": "o",
        "linewidth": 2.6,
        "linestyle": "-",
    },
    "Wake-Sleep (0:1 No-Replay + Gate)": {
        "color": "#2563EB",
        "marker": "s",
        "linewidth": 2.0,
        "linestyle": "--",
    },
    "Naive SFT (0:1 No-Replay, Un-gated)": {
        "color": "#DC2626",
        "marker": "^",
        "linewidth": 2.4,
        "linestyle": "-",
    },
    "Long-Context Baseline": {
        "color": "#D97706",
        "marker": "D",
        "linewidth": 2.2,
        "linestyle": "-.",
    },
    "Pure RAG Baseline": {
        "color": "#6B7280",
        "marker": "v",
        "linewidth": 2.0,
        "linestyle": ":",
    },
}


def generate_plots(
    metrics_json_path: str | Path = "outputs/wake_sleep_5cycle_metrics.json",
    assets_dir: str | Path = "assets",
) -> list[Path]:
    src = Path(metrics_json_path)
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Run `python scripts/run_wake_sleep_loop.py` first."
        )

    exp = json.loads(src.read_text(encoding="utf-8"))
    arms: dict[str, list[dict[str, Any]]] = exp["arms"]
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: Conflict Resolution Accuracy & Catastrophic Forgetting
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)

    for arm_name, logs in arms.items():
        style = ARM_STYLES.get(arm_name, {"linewidth": 2.0, "marker": "o"})
        cycles = [r["cycle"] for r in logs]
        accs = [r["post_sleep_accuracy_pct"] for r in logs]
        forgets = [r["cumulative_forgetting_pct"] for r in logs]

        ax1.plot(cycles, accs, label=arm_name, **style)
        ax2.plot(cycles, forgets, label=arm_name, **style)

    ax1.set_title("Conflict Resolution Accuracy (MemoryAgentBench)")
    ax1.set_xlabel("Wake-Sleep Cycle")
    ax1.set_ylabel("Substring Exact Match (%)")
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_ylim(50, 106)

    ax2.axhline(
        1.5,
        color="#7C3AED",
        linestyle="--",
        linewidth=1.5,
        label="Shadow Gate Threshold (1.5%)",
    )
    ax2.set_title("Cumulative General Forgetting (GSM8K + MMLU)")
    ax2.set_xlabel("Wake-Sleep Cycle")
    ax2.set_ylabel("Cumulative Accuracy Drop (%)")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_ylim(-0.5, 17.0)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))

    fig1_path = out_dir / "forgetting_and_accuracy_curves.png"
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Prompt Token Slimming & TTFT Speedup
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)

    for arm_name, logs in arms.items():
        style = ARM_STYLES.get(arm_name, {"linewidth": 2.0, "marker": "o"})
        cycles = [r["cycle"] for r in logs]
        tokens = [r["post_sleep_prompt_tokens"] for r in logs]
        ttfts = [r["post_sleep_ttft_ms"] for r in logs]

        ax1.plot(cycles, tokens, label=arm_name, **style)
        ax2.plot(cycles, ttfts, label=arm_name, **style)

    ax1.set_title("Average Prompt Tokens per Query")
    ax1.set_xlabel("Wake-Sleep Cycle")
    ax1.set_ylabel("Prompt Tokens")
    ax1.set_xticks([1, 2, 3, 4, 5])

    ax2.set_title("Average Time-To-First-Token (TTFT)")
    ax2.set_xlabel("Wake-Sleep Cycle")
    ax2.set_ylabel("TTFT (ms)")
    ax2.set_xticks([1, 2, 3, 4, 5])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))

    fig2_path = out_dir / "prompt_tokens_and_ttft.png"
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return [fig1_path, fig2_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Wake-Sleep 5-cycle metrics.")
    parser.add_argument(
        "--metrics-json",
        type=str,
        default="outputs/wake_sleep_5cycle_metrics.json",
    )
    parser.add_argument("--assets-dir", type=str, default="assets")
    args = parser.parse_args()

    paths = generate_plots(args.metrics_json, args.assets_dir)
    for p in paths:
        print(f"Generated chart -> {p}")


if __name__ == "__main__":
    main()
