"""Phase 1 real-GPU MemoryAgentBench evaluator (>=200 queries across multiple contexts).

Evaluates Qwen2.5 on pinned official MemoryAgentBench Parquet splits:
  - Conflict_Resolution single-hop: factconsolidation_sh_6k (100q) + factconsolidation_sh_32k (100q) = 200q
  - Conflict_Resolution multi-hop:  factconsolidation_mh_6k (100q) + factconsolidation_mh_32k (100q) = 200q
  - Test_Time_Learning:             icl_banking77_5900shot_balance (100q) + icl_clinic150_7050shot_balance (100q) = 200q

Reports:
  - Official untouched MemoryAgentBench primary metric
  - Separate `label_normalized_exact_match` for TTL (stripping `label:` prefix)
  - Real target-model tokenizer + chat_template token counts (not whitespace/tiktoken)
  - Real GPU TTFT via FirstGeneratedToken streamer
  - Full provenance: git_commit, seed, model, precision, parquet_sha256, simulated=false
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from scripts.run_baselines import LocalHFGenerator, LongContextBaselineAgent, PureRAGBaselineAgent
from src.config import load_config
from src.eval_gate.mab_adapter import MABAdapter, MABSample, chunk_text_by_lines_or_tokens
from src.sleep_worker.lora_consolidator import get_git_commit
from src.wake_engine.agent import WakeSleepMemoryAgent


def _count_model_chat_tokens(tokenizer: Any, prompt: str) -> int:
    if getattr(tokenizer, "chat_template", None):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        return len(ids)
    return len(tokenizer.encode(prompt))


def _label_normalized_em(prediction: str, answers: Any) -> float:
    """Separately named metric stripping leading `label:` prefix without touching third_party MAB."""
    cleaned = re.sub(r"^\s*label\s*:\s*", "", prediction.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.splitlines()[0].strip().rstrip(".").lower()
    ans_list = [answers] if isinstance(answers, str) else [str(a) for a in answers]
    return 1.0 if any(cleaned == a.strip().lower() for a in ans_list) else 0.0


def _evaluate_arm_real_tokens(
    agent: Any,
    adapter: MABAdapter,
    samples: list[MABSample],
    tokenizer: Any,
    is_ttl: bool,
) -> dict[str, Any]:
    mab_key = (
        "Long_context_agent"
        if getattr(agent, "mab_agent_type", "") == "long_context_agent"
        else "rag"
    )
    sub_dataset = samples[0].sub_dataset
    tmpl = adapter.get_prompt_template(sub_dataset, "query", mab_key)

    official_hits = 0.0
    norm_label_hits = 0.0
    model_tokens: list[int] = []
    ttfts: list[float] = []
    per_context: list[dict[str, Any]] = []
    total_q = 0
    t0 = time.perf_counter()

    for sample in samples:
        agent.reset()
        for c_idx, chunk in enumerate(sample.chunks):
            agent.memorize(chunk, chunk_idx=c_idx, metadata={"context_id": sample.context_id})

        ctx_hits = 0.0
        ctx_norm = 0.0
        for q_idx, (q, ans) in enumerate(zip(sample.questions, sample.answers)):
            resp = agent.query(q, tmpl, context_id=sample.context_id, query_id=q_idx)
            scores, _ = adapter.score_prediction(resp, ans, sub_dataset)
            primary_key = "exact_match" if is_ttl else "substring_exact_match"
            hit = float(scores.get(primary_key, 0.0))
            official_hits += hit
            ctx_hits += hit

            if is_ttl:
                nh = _label_normalized_em(resp.output, ans)
                norm_label_hits += nh
                ctx_norm += nh

            # Measure true prompt tokens with model tokenizer + chat template
            if isinstance(agent, LongContextBaselineAgent):
                prompt_text = "[Memorized Context]\n" + "\n".join(agent._chunks) + "\n\n" + tmpl.format(question=q)
            elif isinstance(agent, PureRAGBaselineAgent):
                prompt_text = tmpl.format(question=q)
                # Approximate actual prompt passed to backend using last input_len ratio if needed,
                # or re-count directly via tokenizer on retrieved docs
                if agent._bm25 is not None and agent._docs:
                    q_toks = re.findall(r"[a-z0-9\-]+", q.lower())
                    sc = agent._bm25.get_scores(q_toks)
                    top_i = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[: agent.top_k]
                    prompt_text = "[Retrieved Memory]\n" + "\n".join(agent._docs[i] for i in top_i) + "\n\n" + prompt_text
            else:
                retrieved = agent.gate.retrieve(q, top_k=agent.config.memory_store.top_k, model_confidence=1.0)
                prompt_text = agent._build_prompt(q, tmpl, retrieved)

            model_tokens.append(_count_model_chat_tokens(tokenizer, prompt_text))
            ttfts.append(float(resp.ttft_ms))
            total_q += 1

        per_context.append(
            {
                "sub_dataset": sample.sub_dataset,
                "num_queries": len(sample.questions),
                "official_primary_score_pct": round(100.0 * ctx_hits / max(1, len(sample.questions)), 2),
                **(
                    {"label_normalized_em_pct": round(100.0 * ctx_norm / max(1, len(sample.questions)), 2)}
                    if is_ttl
                    else {}
                ),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    result: dict[str, Any] = {
        "agent_name": agent.agent_name,
        "num_queries": total_q,
        "primary_metric_name": "exact_match" if is_ttl else "substring_exact_match",
        "primary_metric_score": round(100.0 * official_hits / max(1, total_q), 2),
        "avg_model_chat_tokens": round(sum(model_tokens) / max(1, len(model_tokens)), 1),
        "avg_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 2),
        "elapsed_sec": elapsed,
        "per_context": per_context,
    }
    if is_ttl:
        result["label_normalized_exact_match_pct"] = round(
            100.0 * norm_label_hits / max(1, total_q), 2
        )
    return result


def run_suite(
    config_path: str,
    parquet_path: Path,
    sub_datasets: list[str],
    queries_per_sub: int,
    output_path: Path,
    include_long_context: bool = True,
    max_graph_hops: int = 1,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.gating.max_graph_hops = max_graph_hops

    rows = pq.ParquetFile(parquet_path).read().to_pylist()
    samples: list[MABSample] = []
    is_ttl = any(sd.startswith("icl_") for sd in sub_datasets)
    split = "Test_Time_Learning" if is_ttl else "Conflict_Resolution"

    for sd in sub_datasets:
        idx, row = next((i, r) for i, r in enumerate(rows) if r["metadata"]["source"] == sd)
        n = min(queries_per_sub, len(row["questions"]))
        samples.append(
            MABSample(
                context_id=idx,
                dataset=split,
                sub_dataset=sd,
                context=row["context"],
                chunks=chunk_text_by_lines_or_tokens(row["context"]),
                questions=row["questions"][:n],
                answers=row["answers"][:n],
                qa_pair_ids=list(map(str, row["metadata"]["qa_pair_ids"][:n])),
            )
        )

    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    gen = LocalHFGenerator(cfg)
    tokenizer = gen.backend.tokenizer
    window = int(gen.backend.model.config.max_position_embeddings)
    wake = WakeSleepMemoryAgent(config=cfg, backend=gen.backend)

    try:
        agents: list[Any] = [
            PureRAGBaselineAgent(gen, top_k=cfg.memory_store.top_k),
            wake,
        ]
        max_ctx_tokens = max(len(tokenizer.encode(s.context)) for s in samples)
        lc_ran = False
        if include_long_context and max_ctx_tokens + 1024 <= window and not is_ttl:
            # Long-Context only on contexts <= 8192 tokens to keep within 2h GPU budget
            lc_samples = [s for s in samples if len(tokenizer.encode(s.context)) <= 8192]
            if lc_samples:
                lc_agent = LongContextBaselineAgent(gen)
                lc_res = _evaluate_arm_real_tokens(lc_agent, adapter, lc_samples, tokenizer, is_ttl)
                lc_res["note"] = f"Reference only (evaluated on {len(lc_samples)}/{len(samples)} contexts <=8k tokens)"
                lc_ran = True
            else:
                lc_res = None
        else:
            lc_res = None

        results = [
            _evaluate_arm_real_tokens(a, adapter, samples, tokenizer, is_ttl)
            for a in agents
        ]
        if lc_res is not None:
            results.append(lc_res)
    finally:
        wake.db.close()

    report = {
        "git_commit": get_git_commit(),
        "seed": cfg.project.seed,
        "simulated": False,
        "backend": "hf",
        "precision": "4bit_nf4" if cfg.model.load_in_4bit else "bf16",
        "model": cfg.model.base_model_name_or_path,
        "dataset": split,
        "sub_datasets": sub_datasets,
        "total_queries": sum(len(s.questions) for s in samples),
        "parquet_sha256": hashlib.sha256(parquet_path.read_bytes()).hexdigest(),
        "model_window": window,
        "max_context_tokens": max_ctx_tokens,
        "long_context_executed": lc_ran,
        "max_graph_hops": max_graph_hops,
        "wake_phase": (
            f"retrieval_plus_active_graph_state_machine_hops{max_graph_hops}"
            if max_graph_hops > 1
            else "retrieval_plus_state_machine"
        ),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output_path}:")
    for r in results:
        extra = f" | norm_label={r['label_normalized_exact_match_pct']}%" if "label_normalized_exact_match_pct" in r else ""
        print(
            f"  {r['agent_name']} (n={r['num_queries']}): "
            f"{r['primary_metric_name']}={r['primary_metric_score']}%{extra} | "
            f"chat_toks={r['avg_model_chat_tokens']} | ttft={r['avg_ttft_ms']}ms"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local-qwen.yaml")
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--sub-datasets", nargs="+", required=True)
    parser.add_argument("--queries-per-sub", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-long-context", action="store_true")
    parser.add_argument("--max-graph-hops", type=int, default=1)
    args = parser.parse_args()

    run_suite(
        config_path=args.config,
        parquet_path=args.parquet,
        sub_datasets=args.sub_datasets,
        queries_per_sub=args.queries_per_sub,
        output_path=args.output,
        include_long_context=not args.no_long_context,
        max_graph_hops=args.max_graph_hops,
    )


if __name__ == "__main__":
    main()
