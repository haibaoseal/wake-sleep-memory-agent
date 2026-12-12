"""Cross-platform task runner (mirrors Makefile targets for Windows & POSIX)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python tasks.py [test|lint|typecheck|eval-mock|eval-real|report|ci]")
        return 2

    target = sys.argv[1]
    py = sys.executable

    if target == "test":
        return _run([py, "-m", "pytest"])
    if target == "lint":
        return _run([py, "-m", "ruff", "check", "src", "scripts", "tests"])
    if target == "typecheck":
        return _run([py, "-m", "mypy", "src"])
    if target == "eval-mock":
        rc = _run([py, "-m", "scripts.run_baselines", "--source", "builtin_sample", "--backend", "mock", "--output-dir", "outputs"])
        if rc != 0:
            return rc
        return _run([py, "-m", "scripts.run_wake_sleep_loop", "--output-dir", "outputs"])
    if target == "eval-real":
        ws_home = os.environ.get("WS_HOME", "data")
        parquet = str(Path(ws_home) / "bench" / "Conflict_Resolution-00000-of-00001.parquet")
        return _run([
            py, "-m", "scripts.eval_local_mab",
            "--config", "configs/local-qwen.yaml",
            "--parquet", parquet,
            "--queries", "50",
            "--output", "reports/conflict-qwen05b-50q.json",
        ])
    if target == "report":
        print("Checking docs/EVIDENCE_MAP.md, generated results and README metrics", flush=True)
        return _run([py, "-m", "scripts.verify_report_consistency"])
    if target == "ci":
        for step in ("lint", "typecheck", "test", "eval-mock", "report"):
            rc = _run([py, "tasks.py", step])
            if rc != 0:
                return rc
        return 0

    print(f"Unknown target: {target}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
