"""CLI to reconcile Qdrant vector store against SQLite ground truth."""

from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.memory_store.episodic_db import EpisodicMemoryDB


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile Qdrant against SQLite state machine.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    db = EpisodicMemoryDB(cfg.memory_store)
    try:
        report = db.reconcile()
        print(json.dumps(report, indent=2))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
