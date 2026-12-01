"""Evaluate the same real checkpoint on a pinned local MemoryAgentBench episode."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from scripts.run_baselines import LocalHFGenerator, LongContextBaselineAgent, PureRAGBaselineAgent
from src.config import load_config
from src.eval_gate.mab_adapter import MABAdapter, MABSample, chunk_text_by_lines_or_tokens
from src.wake_engine.agent import WakeSleepMemoryAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local-qwen.yaml")
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sub-dataset", choices=["factconsolidation_sh_6k", "icl_banking77_5900shot_balance"], default="factconsolidation_sh_6k")
    parser.add_argument("--queries", type=int, default=8)
    args = parser.parse_args()
    if args.queries < 1:
        parser.error("--queries must be positive")
    cfg = load_config(args.config)
    if cfg.model.backend != "hf":
        parser.error("This evaluation requires a real HF model")
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    sub = args.sub_dataset
    split = "Test_Time_Learning" if sub.startswith("icl_") else "Conflict_Resolution"
    idx, row = next((i, r) for i, r in enumerate(pq.ParquetFile(args.parquet).read().to_pylist())
                    if r["metadata"]["source"] == sub)
    n = min(args.queries, len(row["questions"]))
    sample = MABSample(
        context_id=idx, dataset=split, sub_dataset=sub, context=row["context"],
        chunks=chunk_text_by_lines_or_tokens(row["context"]), questions=row["questions"][:n],
        answers=row["answers"][:n], qa_pair_ids=list(map(str, row["metadata"]["qa_pair_ids"][:n])),
    )
    bridge = MABAdapter(cfg.project.third_party_mab_dir)
    gen = LocalHFGenerator(cfg)
    wake = WakeSleepMemoryAgent(config=cfg, backend=gen.backend)
    try:
        agents = [PureRAGBaselineAgent(gen, top_k=cfg.memory_store.top_k), wake]
        tokenizer = gen.backend.tokenizer
        context_tokens = len(tokenizer.encode(sample.context))
        window = gen.backend.model.config.max_position_embeddings
        # Reserve room for the official template, query, chat framing and answer.
        if context_tokens + 1024 <= window:
            agents.insert(0, LongContextBaselineAgent(gen))
        results = [bridge.evaluate_agent(a, [sample]).model_dump() for a in agents]
    finally:
        wake.db.close()
    report = {"model": cfg.model.base_model_name_or_path, "backend": "hf", "episode": idx,
              "source": sub, "parquet_sha256": hashlib.sha256(args.parquet.read_bytes()).hexdigest(),
              "query_ids": sample.qa_pair_ids, "context_tokens": context_tokens, "model_window": window,
              "long_context_executed": len(agents) == 3, "wake_phase": "retrieval only", "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print([(r["agent_name"], r["num_queries"], r["primary_metric_score"]) for r in results])


if __name__ == "__main__":
    main()
