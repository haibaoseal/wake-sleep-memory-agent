"""Produce a checked, immutable offline comparison for the packaged console."""

import json
from pathlib import Path

from scripts.verify_serving_audit import audit, read

TARGET = Path(__file__).resolve().parents[1] / "src/api/ui/bench.json"


def export():
    decode, prefix = read("decode"), read("prefix")
    metrics = audit(decode, prefix)
    cases = [
        dict(
            batch=c["batch"],
            length=c["length"],
            us=c["median_us"],
            trials=[{m: v["p50_us"] for m, v in r["results"].items()} for r in c["rounds"]],
        )
        for c in decode["cases"]
    ]
    return (
        json.dumps(
            dict(cases=cases, pairs=prefix["pairs"], metrics=metrics, device=decode["device"]),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    TARGET.write_text(export(), encoding="utf-8")
