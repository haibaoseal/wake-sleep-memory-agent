"""Shadow detector and readback ablation. Requires only aggregate counters, no token IDs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.report_open_loop import require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/readback.json"


class AcceptanceWindow:
    """Contrast recent and preceding first-proposal hit rates. Bounded history."""

    def __init__(self):
        self.history = []

    def observe(self, hits, tries):
        if not 0 <= hits <= tries <= 8:
            raise ValueError("Invalid first-position observations")
        if tries < 4:
            return 0
        self.history.append((hits, tries))
        self.history = self.history[-12:]
        if len(self.history) < 12:
            return 0
        old, recent = self.history[:8], self.history[8:]
        a, n = map(sum, zip(*old, strict=True))
        b, m = map(sum, zip(*recent, strict=True))
        rate = (a + b + 1) / (m + n + 2)
        change = b / m - a / n
        noise = math.sqrt(rate * (1 - rate) * (1 / m + 1 / n))
        if abs(change) >= max(0.20, 3 * noise):
            self.history.clear()
            return 1 if change > 0 else -1
        return 0


def replay(groups, method):
    from src.wake_engine.horizon import Horizon

    p = Horizon()
    recent = AcceptanceWindow()
    delays = []
    wrong = 0
    detections = 0
    boundaries = 0
    for i, g in enumerate(groups):
        expected = 0
        if i and g["kind"] != groups[i - 1]["kind"]:
            boundaries += 1
            expected = 1 if g["kind"] == "copy" else -1
        seen = False
        for j, (a, n) in enumerate(g["events"], 1):
            require(0 <= a <= n <= 8, "bad signal")
            if method == "window":
                sign = recent.observe(a, n)
            else:
                changes = p.counts["acceptance_changes"]
                prev = p.prob[0]
                # First-position rates are sufficient to replay the original detector.
                p.learn(1, [1] * a + [0] * (n - a), [1] * n)
                sign = 0
                if p.counts["acceptance_changes"] != changes:
                    sign = 1 if a / n > prev else -1
            if not sign:
                continue
            if sign == expected and not seen and j <= 8:
                seen = True
                detections += 1
                delays.append(j)
            else:
                wrong += 1
    return dict(
        boundaries=boundaries, timely=detections, other=wrong, median_delay=median(delays) if delays else None
    )


def compute(data):
    pairs = data["pairs"]
    require(len(pairs) == 12, "missing batches")
    for i, x in enumerate(pairs):
        require(
            x["group"] == i % 6 and x["first"] == ("host" if (i + i // 6) % 2 == 0 else "device"), "order"
        )
        a, b = x["host"], x["device"]
        require(
            all(a[k] == b[k] for k in ("output_hash", "accepted", "proposed", "calls", "forwards")),
            "unmatched work",
        )
        require(
            0 < a["calls"] == b["proposal_reads"] <= a["forwards"]
            and a["calls"] * 2 <= a["proposal_reads"] <= 3 * a["calls"]
            and min(a["us"], b["us"]) > 0
            and 0 <= b["accepted"] <= b["proposed"],
            "invalid counts",
        )
    out = {
        k: dict(
            median_ms=median(x[k]["us"] for x in pairs) / 1000,
            reads=sum(x[k]["proposal_reads"] for x in pairs),
        )
        for k in ("host", "device")
    }
    out["wins"] = sum(x["device"]["us"] < x["host"]["us"] for x in pairs)
    groups = data["signals"]
    require(len(groups) == 12 and [g["kind"] for g in groups] == ["copy", "open"] * 6, "bad schedule")
    out["switch"] = {}
    for method in ("cusum", "window"):
        out["switch"][method] = replay(groups, method)
        for name in ("copy", "open"):
            part = [g for g in groups if g["kind"] == name]
            out["switch"][method][name + "_alerts"] = replay(part, method)["other"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    args = ap.parse_args()
    data = json.loads(args.report.read_bytes())
    result = compute(data)
    require(result == data["summary"], "ablation drift")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
