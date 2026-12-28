"""Render the timing figure from verified data. Additional dependencies: matplotlib, Pillow."""

import argparse
import io
import json
import math
from pathlib import Path

from scripts.report_natural import CASES, DEFAULT, REFS, verify

COLORS = ("#09675f", "#4665b0", "#ae4b19")
LABELS = ("vLLM default", "vLLM draft 1", "vLLM draft 2")
HEADS = ("Long answers", "Mixed, steady pace", "Mixed, Azure timing")


def point(t, ref):
    a = t["arms"]["staged"]["summary"]
    b = t["arms"][ref]["summary"]
    return 100 * (a["output_tps"] / b["output_tps"] - 1), 100 * (1 - a["p95_ms"] / b["p95_ms"])


def draw(data, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from PIL import Image

    meta = verify(data)
    assert data["summary"] == meta
    fg, secondary, grid = "#132840", "#496174", "#dbe3ea"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": fg,
            "axes.labelcolor": secondary,
            "xtick.color": secondary,
            "ytick.color": secondary,
            "font.size": 10,
        }
    )
    fig = plt.figure(figsize=(13, 8.6), facecolor="white")
    fig.text(
        0.064, 0.943, "Wake-Sleep  /  Long generation under open arrivals", fontsize=21, fontweight="bold"
    )
    fig.text(
        0.064,
        0.902,
        "Qwen2.5 1.5B + 0.5B    /    RTX 4080 Laptop    /    greedy EOS    /    isolated KV    /    6 paired runs per load",
        fontsize=11,
        color=secondary,
    )
    ax = fig.add_axes([0.067, 0.65, 0.882, 0.17])
    fig.text(0.064, 0.846, "24 arrivals in each production window", weight="bold", fontsize=13)
    fig.text(0.951, 0.846, "Shading marks the busiest 400 ms", ha="right", color=secondary)
    for idx, t in enumerate([x for x in data["trials"] if x["case"] == "azure"]):
        times = [v / 1000 for v in t["at"]]
        a = max(times, key=lambda k: sum(0 <= v - k < 0.4 for v in times))
        ax.barh(5 - idx, 0.4, left=a, height=0.87, color="#c6ece8", edgecolor="none")
        ax.vlines(times, 5 - idx - 0.32, 5 - idx + 0.32, color=COLORS[0], lw=1.8)
    ax.set_yticks(list(range(6)), labels=["W" + str(6 - i) for i in range(6)])
    ax.set_xlim(-0.012, 3.62)
    ax.set_xticks(
        [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], labels=["0", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5 s"]
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=grid, lw=0.75)
    fig.text(0.064, 0.556, "Does Wake improve both metrics on the same run?", weight="bold", fontsize=13)
    handles = [
        Line2D([], [], marker="o", color=c, lw=0, label=label)
        for label, c in zip(LABELS, COLORS, strict=True)
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="center right",
        bbox_to_anchor=(0.965, 0.561),
        columnspacing=1.4,
        handletextpad=0.2,
    )
    pts = [point(t, r) for t in data["trials"] for r in REFS]

    def limits(values):
        return math.floor(min(-6, min(values) - 1.5) / 5) * 5, math.ceil(max(10, max(values) + 1.5) / 5) * 5

    xlim = limits([p[0] for p in pts])
    ylim = limits([p[1] for p in pts])
    for idx, case in enumerate(CASES):
        s = meta["results"][case]
        ax = fig.add_axes([0.077 + 0.304 * idx, 0.195, 0.262, 0.272])
        ax.set_title(HEADS[idx] + "   " + str(s["joint"]) + "/6", loc="left", size=12, weight="bold", pad=11)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.fill_between([0, xlim[1]], 0, ylim[1], color="#edf8f5")
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(0, color=secondary, lw=0.85)
        ax.axhline(0, color=secondary, lw=0.85)
        for r, color in zip(REFS, COLORS, strict=True):
            coords = [point(t, r) for t in data["trials"] if t["case"] == case]
            ax.scatter(
                *zip(*coords, strict=True),
                s=47,
                color=color,
                alpha=0.80,
                edgecolors="white",
                lw=0.7,
                zorder=4,
            )
        ax.spines[:].set_color(grid)
        ax.tick_params(length=0, pad=6, labelsize=9)
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        if idx == 0:
            ax.set_ylabel("P95 reduction", labelpad=8)
        ax.set_xlabel("Output throughput gain", labelpad=7)
    fig.text(
        0.064,
        0.092,
        "Each dot compares Wake with one vLLM variant in one matched trial. The green quadrant means lower P95 and higher token throughput.",
        size=10,
        color=fg,
    )
    fig.text(
        0.064,
        0.057,
        "Counts require both wins against all three controls at once. These plots omit the separate quality, length and 5% median gates.",
        size=10,
        color=secondary,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as image:
        image.convert("RGB").save(dest, format="PNG", optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--out", type=Path, default=DEFAULT.parents[2] / "docs/natural.png")
    args = ap.parse_args()
    draw(json.loads(args.report.read_bytes()), args.out)


if __name__ == "__main__":
    main()
