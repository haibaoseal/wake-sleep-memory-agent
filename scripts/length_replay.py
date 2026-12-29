"""Offline length forecast comparison, before admission policy changes.

At arrival only use completions whose HTTP response was already received.
The service workload and timing model are frozen to the compact FIFO traces.
"""

import argparse
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from scripts.factor_logits import TRACE
from scripts.open_loop import digest, encode
from scripts.report_factor import FOLDER, read
from scripts.report_open_loop import require

METHODS = ("rolling", "last48", "signals")


def predict(doc, data):
    from src.api.remaining import NeighborhoodScheduler, OnlineLength
    from src.api.signals import LengthSignals

    require(digest(doc) == TRACE, "private trace mismatch")
    groups = {n: defaultdict(Counter) for n in (32, 48, 64)}
    windows = []
    for x, w in zip(doc["traces"], data["windows"], strict=True):
        require(digest(x) == w["trace_hash"], "window binding")
        signals = LengthSignals()
        old = NeighborhoodScheduler.__new__(NeighborhoodScheduler)
        old.reset_forecast()
        pending = []
        result = []
        prompts = x["prompts"]
        for i, (p, r) in enumerate(zip(prompts, w["arms"]["compact"]["records"], strict=True)):
            while pending and pending[0][0] < p["at"]:
                _, j, n = heapq.heappop(pending)
                prev = prompts[j]["ids"]
                old.forecast.append(512, n)
                old.recent.append((OnlineLength.features(prev), n))
                signals.observe(prev, n)
            tokens = p["ids"]
            for size, g in groups.items():
                g[tuple(tokens[-size:])][p["tier"]] += 1
            rolling = old.forecast.remaining(512)
            suffix = old.estimate(SimpleNamespace(tokens=tokens, limit=512))
            value = signals.estimate(tokens, 512, rolling)
            result.append([rolling, suffix, value])
            heapq.heappush(pending, (p["at"] + r[1], i, r[5]))
        windows.append(result)
    sizes = {
        str(k): dict(unique=len(g), single_tier=sum(len(v) == 1 for v in g.values()))
        for k, g in groups.items()
    }
    return dict(trace=TRACE, windows=windows, suffixes=sizes)


def verify(data, forecast):
    require(forecast["trace"] == data["trace"] == TRACE, "study")
    total = Counter()
    rows = []
    for w, preds in zip(data["windows"], forecast["windows"], strict=True):
        metrics = Counter()
        actual = w["arms"]["compact"]["records"]
        for y, r in zip(preds, actual, strict=True):
            require(len(y) == len(METHODS) and all(type(v) is int and 1 <= v <= 512 for v in y), "length")
            metrics["n"] += 1
            for k, v in zip(METHODS, y, strict=True):
                metrics[k] += abs(v - r[5])
        rows.append(dict(minute=w["minute"], **{k: round(metrics[k] / len(preds), 3) for k in METHODS}))
        total.update(metrics)
    return dict(
        windows=rows,
        n=total["n"],
        mae={k: round(total[k] / total["n"], 3) for k in METHODS},
        suffixes=forecast["suffixes"],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--trace", type=Path)
    a = ap.parse_args()
    d = read(a.folder)
    dest = a.folder / "forecasts.json"
    if a.trace:
        predictions = predict(json.loads(a.trace.read_bytes()), d)
        verify(d, predictions)
        with dest.open("xb") as f:
            f.write(encode(predictions) + b"\n")
    else:
        predictions = json.loads(dest.read_bytes())
        if a.folder.resolve() == FOLDER.resolve():
            require(digest(predictions) == "f6335456a2350af6de5b682c606e54db4953cd0371c0b743e800bcbe9ea6e797", "published predictions changed")
    print(json.dumps(verify(d, predictions), indent=2))


if __name__ == "__main__":
    main()
