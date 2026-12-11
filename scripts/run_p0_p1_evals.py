"""Real-GPU P0/P1 Controls & Stress Tests on Qwen2.5-1.5B-Instruct (BF16, RTX 4080).

1. `a10_equal_compute` (`reports/ablation/a10_equal_compute_control.json`):
   Adds equal-compute 2-Pass Pure RAG and 2-Pass Retrieval+StateMachine baselines
   (same 2-LLM-call budget as Wake-Sleep CLS!) and executes Wake-Sleep CLS through
   the PRODUCTION `WakeSleepMemoryAgent.query(use_parametric_bridge=True)` path,
   reporting accuracy, total Pass-1+Pass-2 tokens, model TTFT, and full e2e_ms.

2. `a11_scaling_100` (`reports/ablation/a11_scaling_100_aliases.json`):
   Scales Hop-1 alias consolidation from 12 -> 100 synthetic aliases + 200 online
   streaming v1->v2 conflict updates evaluated on 100 unseen-phrasing 2-hop queries
   (5 new natural styles) with BAAI/bge-m3 and full 500-item regression check.

3. `a12_natural_dialogue` (`reports/ablation/a12_natural_dialogue_15b.json`):
   Evaluates `Qwen2.5-1.5B-Instruct` with `StructuredDialogueExtractor` vs Raw RAG
   vs Frozen Regex on BOTH:
     (a) untouched held-out `evals/free_text_conflicts_v2_test.jsonl` (105 items)
     (b) `evals/natural_dialogue_conflicts_v1.jsonl` (30 multi-turn bilingual dialogues,
         60 queries covering coreference, temporal/numeric shifts, negations, multi-fact).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from scripts.run_baselines import LocalHFGenerator, LongContextBaselineAgent
from src.config import AppConfig, load_config
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.eval_gate.stats import paired_bootstrap_ci
from src.memory_store.episodic_db import EpisodicMemoryDB, SentenceTransformerEmbedder
from src.sleep_worker.data_synthesizer import SFTExample
from src.sleep_worker.lora_consolidator import LoRAConsolidator, get_git_commit
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent
from src.wake_engine.dialogue_extractor import StructuredDialogueExtractor


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2)}


def _offload_gpu(backend: Any) -> None:
    mdl = getattr(backend, "model", None)
    if mdl is not None:
        try:
            mdl.to("cpu")
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _reload_gpu(backend: Any) -> None:
    mdl = getattr(backend, "model", None)
    if mdl is not None and torch.cuda.is_available():
        mdl.to("cuda:0")


def _chat_tokens(tokenizer: Any, prompt: str) -> int:
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return len(tokenizer.encode(rendered))
    return len(tokenizer.encode(prompt))


def _make_bge_db(cfg: AppConfig, bge_m3: SentenceTransformerEmbedder, bge_dim: int) -> EpisodicMemoryDB:
    c2 = cfg.model_copy(deep=True)
    c2.memory_store.sqlite_path = ":memory:"
    c2.memory_store.qdrant_mode = "memory"
    c2.memory_store.embedding_dim = bge_dim
    return EpisodicMemoryDB(c2.memory_store, embedder=bge_m3)


# ---------------------------------------------------------------------------
# Eval 1: Equal-Compute 2-Pass RAG & 2-Pass StateMachine Control on A10
# ---------------------------------------------------------------------------

def run_a10_equal_compute(
    cfg: AppConfig,
    gen: LocalHFGenerator,
    bge_m3: SentenceTransformerEmbedder,
    bge_dim: int,
    seeds: list[int],
    out_dir: Path,
) -> dict[str, Any]:
    """Compare equal-compute 2-Pass RAG & 2-Pass SM against production WakeSleepMemoryAgent.query()."""
    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "rag")
    lc_tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "Long_context_agent")
    sd_path = Path("evals/self_distill_anchors_qwen15b.jsonl")

    bridge_specs = [
        ("Project Nightingale", "Helios Grid", "deployment region", "us-east-1", "eu-central-1"),
        ("Operation Cobalt", "VaultDB", "storage engine", "RocksDB", "PebbleDB"),
        ("Initiative Meridian", "Gateway Alpha", "default timeout", "15 seconds", "120 seconds"),
        ("Program Solstice", "Nova OS", "release manager", "Victor Lin", "Daniel Cho"),
        ("Codebase Borealis", "Atlas Index", "primary language", "Java", "Rust"),
        ("Taskforce Zephyr", "Aegis Auth", "token protocol", "SAML", "WebAuthn"),
        ("Venture Kestrel", "Pulse Mesh", "queue broker", "RabbitMQ", "NATS"),
        ("Track Quasar", "Vertex Pipe", "compression codec", "Gzip", "Zstandard"),
        ("Effort Vanguard", "Chronos DB", "consensus engine", "Paxos", "Raft"),
        ("Mission Cinder", "Solis CDN", "edge runtime", "LuaJIT", "WebAssembly"),
        ("Scheme Mirage", "Draco Serve", "tensor format", "Pickle", "Safetensors"),
        ("Campaign Polaris", "Titan ETL", "workflow scheduler", "Airflow", "Temporal"),
    ]
    alias_facts = [
        f"{i+1}. The real system for {code} is {sys_name}."
        for i, (code, sys_name, _, _, _) in enumerate(bridge_specs)
    ]
    distractor_names = [f"Service-{i:02d}" for i in range(1, 49)]
    distractor_attrs = [
        ("deployment region", "ap-south-1", "ca-central-1"),
        ("storage engine", "LevelDB", "LMDB"),
        ("default timeout", "25 seconds", "75 seconds"),
        ("release manager", "Alex Park", "Morgan Patel"),
        ("primary language", "Go", "C++"),
        ("token protocol", "OAuth1", "OIDC"),
        ("queue broker", "ActiveMQ", "Kafka"),
        ("compression codec", "LZ4", "Brotli"),
        ("consensus engine", "Zab", "Viewstamped"),
        ("edge runtime", "V8", "QuickJS"),
        ("tensor format", "ONNX", "GGUF"),
        ("workflow scheduler", "Luigi", "Prefect"),
    ]
    wake_v1, wake_v2 = [], []
    serial = 100
    for _, sys_name, attr, v1, v2 in bridge_specs:
        wake_v1.append(f"{serial}. The {attr} of {sys_name} is {v1}.")
        wake_v2.append(f"{serial + 100}. The {attr} of {sys_name} is {v2}.")
        serial += 1
    for i, d_name in enumerate(distractor_names):
        attr, v1, v2 = distractor_attrs[i % len(distractor_attrs)]
        wake_v1.append(f"{serial}. The {attr} of {d_name} is {v1}-{i}.")
        wake_v2.append(f"{serial + 100}. The {attr} of {d_name} is {v2}-{i}.")
        serial += 1

    eval_2hop: list[tuple[str, str, str, str]] = []
    for code, sys_name, attr, _, v2 in bridge_specs:
        eval_2hop.extend(
            [
                (f"What is the current {attr} of {code}?", code, sys_name, v2),
                (f"Please state the latest {attr} configured for {code}.", code, sys_name, v2),
                (f"Which {attr} is currently used by {code}?", code, sys_name, v2),
            ]
        )

    # Warm GPU
    for _ in range(3):
        gen.backend.generate("Warmup: reply OK.", max_new_tokens=8)

    all_docs = alias_facts + wake_v1 + wake_v2
    doc_vecs = [bge_m3.embed(d) for d in all_docs]

    def _rag_topk(q_text: str, k: int = 3) -> str:
        qv = bge_m3.embed(q_text)
        scored = sorted(
            ((sum(a * b for a, b in zip(qv, dv)), d) for dv, d in zip(doc_vecs, all_docs)),
            key=lambda x: x[0],
            reverse=True,
        )[:k]
        return "\n".join(d for _, d in scored)

    det_arms: dict[str, dict[str, float]] = {}

    # 1. Long-Context
    lc = LongContextBaselineAgent(gen)
    lc.memorize("\n".join(alias_facts), 0)
    lc.memorize("\n".join(wake_v1), 1)
    lc.memorize("\n".join(wake_v2), 2)
    hits, toks, ttfts, e2es = 0, [], [], []
    for idx, (q, _, _, v2) in enumerate(eval_2hop):
        t0 = time.perf_counter()
        resp = lc.query(q, lc_tmpl, context_id=0, query_id=idx)
        e2es.append((time.perf_counter() - t0) * 1000.0)
        sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        toks.append(_chat_tokens(gen.backend.tokenizer, lc_tmpl.format(context="\n".join(all_docs), question=q)))
        ttfts.append(resp.ttft_ms)
    det_arms["Long-Context (1 LLM call)"] = {
        "acc": round(100.0 * hits / len(eval_2hop), 2),
        "tok": round(statistics.mean(toks), 2),
        "ttft": round(statistics.mean(ttfts), 2),
        "e2e": round(statistics.mean(e2es), 2),
        "db_queries": 0,
        "llm_calls": 1,
        "alias_rows_in_db": 12,
    }

    # 2. Pure RAG (1-Pass, bge-m3)
    hits, toks, ttfts, e2es = 0, [], [], []
    for q, _, _, v2 in eval_2hop:
        t0 = time.perf_counter()
        ctx = _rag_topk(q, 3)
        p = f"[Retrieved Memory]\n{ctx}\n\n" + tmpl.format(question=q)
        pred, _, t_ms = gen.backend.generate(p, max_new_tokens=36)
        e2es.append((time.perf_counter() - t0) * 1000.0)
        sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        toks.append(_chat_tokens(gen.backend.tokenizer, p))
        ttfts.append(t_ms)
    det_arms["Pure RAG (bge-m3, 1 LLM call)"] = {
        "acc": round(100.0 * hits / len(eval_2hop), 2),
        "tok": round(statistics.mean(toks), 2),
        "ttft": round(statistics.mean(ttfts), 2),
        "e2e": round(statistics.mean(e2es), 2),
        "db_queries": 1,
        "llm_calls": 1,
        "alias_rows_in_db": 12,
    }

    # 3. Equal-Compute 2-Pass Pure RAG (bge-m3, 2 LLM calls, NO StateMachine)
    hits, toks, ttfts, e2es = 0, [], [], []
    for q, _, _, v2 in eval_2hop:
        t0 = time.perf_counter()
        subj = WakeSleepMemoryAgent.extract_bridge_subject(q) or q
        ctx1 = _rag_topk(f"real system for {subj}", 3)
        p1 = (
            f"[Retrieved Memory]\n{ctx1}\n\n"
            f"Based on the retrieved memory, what real system is known internally as {subj}? "
            "Reply with only the system name."
        )
        res_sys, _, t1 = gen.backend.generate(p1, max_new_tokens=16)
        res_clean = res_sys.strip().splitlines()[0].strip(" .") if res_sys.strip() else ""
        rewritten = q.replace(subj, res_clean) if (subj and res_clean) else q
        ctx2 = _rag_topk(rewritten, 3)
        p2 = f"[Retrieved Memory]\n{ctx2}\n\n" + tmpl.format(question=rewritten)
        pred, _, t2 = gen.backend.generate(p2, max_new_tokens=36)
        e2es.append((time.perf_counter() - t0) * 1000.0)
        sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        toks.append(_chat_tokens(gen.backend.tokenizer, p1) + _chat_tokens(gen.backend.tokenizer, p2))
        ttfts.append(t1 + t2)
    det_arms["Equal-Compute 2-Pass Pure RAG (bge-m3, 2 LLM calls)"] = {
        "acc": round(100.0 * hits / len(eval_2hop), 2),
        "tok": round(statistics.mean(toks), 2),
        "ttft": round(statistics.mean(ttfts), 2),
        "e2e": round(statistics.mean(e2es), 2),
        "db_queries": 2,
        "llm_calls": 2,
        "alias_rows_in_db": 12,
    }

    # 4, 5, 6. Retrieval+SM (1-Hop, Equal-Compute 2-Pass SM, and 2-Hop Active-Graph SM)
    cfg_sm = cfg.model_copy(deep=True)
    cfg_sm.memory_store.top_k = 3
    cfg_sm.gating.max_graph_hops = 1
    db_sm = _make_bge_db(cfg_sm, bge_m3, bge_dim)
    ws_sm = WakeSleepMemoryAgent(config=cfg_sm, db=db_sm, backend=gen.backend)
    try:
        ws_sm.memorize("\n".join(alias_facts), 0)
        ws_sm.memorize("\n".join(wake_v1), 1)
        ws_sm.memorize("\n".join(wake_v2), 2)

        # 4. 1-Hop SM
        hits, toks, ttfts, e2es = 0, [], [], []
        for idx, (q, _, _, v2) in enumerate(eval_2hop):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            toks.append(resp.input_len)
            ttfts.append(resp.ttft_ms)
            e2es.append(resp.e2e_ms)
        det_arms["1-Hop Retrieval + StateMachine (bge-m3, 1 LLM call)"] = {
            "acc": round(100.0 * hits / len(eval_2hop), 2),
            "tok": round(statistics.mean(toks), 2),
            "ttft": round(statistics.mean(ttfts), 2),
            "e2e": round(statistics.mean(e2es), 2),
            "db_queries": 1,
            "llm_calls": 1,
            "alias_rows_in_db": 12,
        }

        # 5. Equal-Compute 2-Pass Retrieval + StateMachine (2 LLM calls, 2 DB queries!)
        hits, toks, ttfts, e2es = 0, [], [], []
        for idx, (q, _, _, v2) in enumerate(eval_2hop):
            t0 = time.perf_counter()
            subj = WakeSleepMemoryAgent.extract_bridge_subject(q) or q
            r1 = ws_sm.gate.retrieve(f"real system for {subj}", top_k=3, allow_consolidated_fallback=False)
            ctx1 = ws_sm.gate.format_context(r1)
            p1 = (
                f"[Episodic Memory]\n{ctx1}\n\n"
                f"Based on the episodic memory, what real system is known internally as {subj}? "
                "Reply with only the system name."
            )
            res_sys, _, t1 = gen.backend.generate(p1, max_new_tokens=16)
            res_clean = res_sys.strip().splitlines()[0].strip(" .") if res_sys.strip() else ""
            rewritten = q.replace(subj, res_clean) if (subj and res_clean) else q
            resp2 = ws_sm.query(rewritten, tmpl, context_id=0, query_id=idx)
            e2es.append((time.perf_counter() - t0) * 1000.0)
            sc, _ = adapter.score_prediction(resp2, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            toks.append(_chat_tokens(gen.backend.tokenizer, p1) + resp2.input_len)
            ttfts.append(t1 + resp2.ttft_ms)
        det_arms["Equal-Compute 2-Pass Retrieval + StateMachine (bge-m3, 2 LLM calls)"] = {
            "acc": round(100.0 * hits / len(eval_2hop), 2),
            "tok": round(statistics.mean(toks), 2),
            "ttft": round(statistics.mean(ttfts), 2),
            "e2e": round(statistics.mean(e2es), 2),
            "db_queries": 2,
            "llm_calls": 2,
            "alias_rows_in_db": 12,
        }

        # 6. 2-Hop Active-Graph SM (1 LLM call, 2 DB hops)
        ws_sm.gate.config.max_graph_hops = 2
        hits, toks, ttfts, e2es = 0, [], [], []
        for idx, (q, _, _, v2) in enumerate(eval_2hop):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            toks.append(resp.input_len)
            ttfts.append(resp.ttft_ms)
            e2es.append(resp.e2e_ms)
        det_arms["2-Hop Active-Graph StateMachine (bge-m3, 1 LLM call, 2 DB hops)"] = {
            "acc": round(100.0 * hits / len(eval_2hop), 2),
            "tok": round(statistics.mean(toks), 2),
            "ttft": round(statistics.mean(ttfts), 2),
            "e2e": round(statistics.mean(e2es), 2),
            "db_queries": 2,
            "llm_calls": 1,
            "alias_rows_in_db": 12,
        }
    finally:
        db_sm.close()

    print("[A10-EqCompute] Deterministic arms:", json.dumps(det_arms, indent=2), flush=True)

    # 7. Production WakeSleepMemoryAgent.query(use_parametric_bridge=True) with L14-27 Merged MLP-LoRA
    train_bridge_tmpls = (
        "Which real system does {subj} refer to?",
        "Identify the underlying system for internal codename {subj}.",
        "What is the real system name for {subj}?",
    )
    bridge_sft = [
        SFTExample(
            instruction=t.format(subj=code),
            output=sys_name,
            source_memory_id=f"bridge_{i}",
            entity_key=f"real system for {code.lower()}",
            is_anchor=False,
        )
        for i, (code, sys_name, _, _, _) in enumerate(bridge_specs)
        for t in train_bridge_tmpls
    ]

    cls_accs, cls_toks, cls_ttfts, cls_e2es, bridge_accs = [], [], [], [], []
    for seed in seeds:
        arm_cfg = cfg.model_copy(deep=True)
        arm_cfg.project.seed = seed
        arm_cfg.sleep_worker.lora.target_modules = ["gate_proj", "up_proj", "down_proj"]
        arm_cfg.sleep_worker.lora.layers_to_transform = list(range(14, 28))
        arm_cfg.sleep_worker.lora.r = 16
        arm_cfg.sleep_worker.lora.lora_alpha = 32
        arm_cfg.sleep_worker.lora.num_train_epochs = 6
        arm_cfg.sleep_worker.lora.learning_rate = 3e-4
        arm_cfg.sleep_worker.lora.kl_coef = 2.0
        arm_cfg.sleep_worker.lora.lora_l2_coef = 0.01
        arm_cfg.sleep_worker.lora.per_device_train_batch_size = 1
        arm_cfg.sleep_worker.lora.gradient_accumulation_steps = 4
        arm_cfg.sleep_worker.lora.gradient_checkpointing = True
        arm_cfg.sleep_worker.lora.seed = seed

        mixer = ReplayMixer.from_jsonl(sd_path, replay_ratio=1.0, seed=seed)
        mixed = mixer.mix(bridge_sft, cycle=1)

        with tempfile.TemporaryDirectory() as tmpd:
            arm_cfg.sleep_worker.lora.output_dir = tmpd
            _offload_gpu(gen.backend)
            cand = LoRAConsolidator(arm_cfg.sleep_worker.lora, arm_cfg.model).consolidate(
                [], mixed, cycle=1, mode="peft", seed=seed
            )
            shadow = gen.backend.for_evaluation()
            try:
                shadow.hot_swap_lora(cand.version, cand.adapter_path)
                assert shadow.merge_adapter_for_inference()

                cls_cfg = arm_cfg.model_copy(deep=True)
                cls_cfg.memory_store.top_k = 3
                cls_cfg.gating.max_graph_hops = 1
                cls_cfg.gating.enable_parametric_bridge = True
                db_cls = _make_bge_db(cls_cfg, bge_m3, bge_dim)
                ws_cls = WakeSleepMemoryAgent(config=cls_cfg, db=db_cls, backend=shadow)
                try:
                    # ZERO alias facts in episodic DB! Only online streaming Wake updates!
                    ws_cls.memorize("\n".join(wake_v1), 1)
                    ws_cls.memorize("\n".join(wake_v2), 2)

                    hits, b_hits, toks, ttfts, e2es = 0, 0, [], [], []
                    for idx, (q, _, true_sys, v2) in enumerate(eval_2hop):
                        resp = ws_cls.query(q, tmpl, context_id=0, query_id=idx)
                        sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
                        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                        b_hits += int(
                            bool(resp.bridge_resolved) and true_sys.lower() in str(resp.bridge_resolved).lower()
                        )
                        p1_tok = _chat_tokens(
                            shadow.tokenizer,
                            cls_cfg.gating.parametric_bridge_template.format(subject=resp.bridge_subject or q),
                        )
                        toks.append(p1_tok + resp.input_len)
                        ttfts.append(resp.ttft_ms)
                        e2es.append(resp.e2e_ms)

                    cls_accs.append(100.0 * hits / len(eval_2hop))
                    bridge_accs.append(round(100.0 * b_hits / len(eval_2hop), 2))
                    cls_toks.append(statistics.mean(toks))
                    cls_ttfts.append(statistics.mean(ttfts))
                    cls_e2es.append(statistics.mean(e2es))
                    print(
                        f"[A10-EqCompute] seed={seed} prod_CLS: acc={cls_accs[-1]:.2f}% "
                        f"bridge={bridge_accs[-1]:.1f}% tot_tok={cls_toks[-1]:.1f} "
                        f"ttft={cls_ttfts[-1]:.1f}ms e2e={cls_e2es[-1]:.1f}ms",
                        flush=True,
                    )
                finally:
                    db_cls.close()
            finally:
                shadow.cleanup()
                _reload_gpu(gen.backend)

    summary: dict[str, Any] = {}
    for k, v in det_arms.items():
        summary[k] = {
            "accuracy_pct": {"mean": v["acc"], "std": 0.0},
            "total_prompt_tokens": {"mean": v["tok"], "std": 0.0},
            "ttft_ms": {"mean": v["ttft"], "std": 0.0},
            "e2e_ms": {"mean": v["e2e"], "std": 0.0},
            "llm_calls": v["llm_calls"],
            "db_queries": v["db_queries"],
            "alias_rows_in_db": v["alias_rows_in_db"],
        }
    summary["Wake-Sleep CLS via Production Agent (L14-27 Merged MLP Bridge + 1-Hop SM)"] = {
        "accuracy_pct": _mean_std(cls_accs),
        "total_prompt_tokens": _mean_std(cls_toks),
        "ttft_ms": _mean_std(cls_ttfts),
        "e2e_ms": _mean_std(cls_e2es),
        "llm_calls": 2,
        "db_queries": 1,
        "alias_rows_in_db": 0,
        "per_seed_accuracy": [round(x, 2) for x in cls_accs],
        "parametric_bridge_resolution_acc_per_seed": bridge_accs,
    }

    report = {
        "experiment": "A10_equal_compute_control",
        "git_commit": get_git_commit(),
        "seeds": seeds,
        "simulated": False,
        "model": cfg.model.base_model_name_or_path,
        "precision": "bf16_merged",
        "embedder": "BAAI/bge-m3",
        "production_code_path": "WakeSleepMemoryAgent.query(use_parametric_bridge=True)",
        "num_alias_bridges": len(bridge_specs),
        "num_online_conflict_updates": len(wake_v1) + len(wake_v2),
        "num_2hop_queries": len(eval_2hop),
        "summary": summary,
    }
    out_path = out_dir / "a10_equal_compute_control.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[A10-EqCompute] Saved {out_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Eval 2: A11 — 100-Alias Scaling & 5 Unseen Natural Paraphrase Styles
# ---------------------------------------------------------------------------

def run_a11_scaling_100(
    cfg: AppConfig,
    gen: LocalHFGenerator,
    bge_m3: SentenceTransformerEmbedder,
    bge_dim: int,
    seed: int,
    out_dir: Path,
    reg_items: int = 500,
) -> dict[str, Any]:
    """Scale alias bridges from 12 -> 100 with 200 online conflict updates & 5 unseen query styles."""
    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "rag")
    sd_path = Path("evals/self_distill_anchors_qwen15b.jsonl")
    reg_eval = RegressionEvaluator.from_jsonl("evals/regression_v1.jsonl", max_items=reg_items)
    base_reg = reg_eval.evaluate(gen.backend)

    prefixes = ["Project", "Operation", "Initiative", "Program", "Taskforce", "Mission", "Venture", "Track", "Scheme", "Campaign"]
    nouns = ["Falcon", "Glacier", "Mirage", "Harbor", "Comet", "Canyon", "Lantern", "Quartz", "Summit", "Tundra"]
    sys_prefixes = ["Helios", "Vault", "Aegis", "Chronos", "Pulse", "Vertex", "Titan", "Solis", "Draco", "Atlas"]
    sys_suffixes = ["Grid", "DB", "Auth", "Mesh", "Pipe", "CDN", "Serve", "ETL", "Core", "Index"]
    attrs = [
        ("deployment region", "us-east-1", "eu-central-1"),
        ("storage engine", "RocksDB", "PebbleDB"),
        ("default timeout", "15 seconds", "120 seconds"),
        ("primary language", "Java", "Rust"),
        ("token protocol", "SAML", "WebAuthn"),
        ("queue broker", "RabbitMQ", "NATS"),
        ("compression codec", "Gzip", "Zstandard"),
        ("consensus engine", "Paxos", "Raft"),
        ("edge runtime", "LuaJIT", "WebAssembly"),
        ("workflow scheduler", "Airflow", "Temporal"),
    ]

    bridge_100: list[tuple[str, str, str, str, str]] = []
    for i in range(100):
        code = f"{prefixes[i // 10]} {nouns[i % 10]}-{i:02d}"
        sys_name = f"{sys_prefixes[i % 10]}{sys_suffixes[(i // 10 + i) % 10]}-{i:02d}"
        attr, v1, v2 = attrs[i % len(attrs)]
        bridge_100.append((code, sys_name, attr, f"{v1}-v1-{i}", f"{v2}-v2-{i}"))

    alias_facts = [
        f"{i+1}. The real system for {code} is {sys_name}."
        for i, (code, sys_name, _, _, _) in enumerate(bridge_100)
    ]
    wake_v1 = [
        f"{200+i}. The {attr} of {sys_name} is {v1}."
        for i, (_, sys_name, attr, v1, _) in enumerate(bridge_100)
    ]
    wake_v2 = [
        f"{400+i}. The {attr} of {sys_name} is {v2}."
        for i, (_, sys_name, attr, _, v2) in enumerate(bridge_100)
    ]

    # 5 completely unseen natural query phrasing styles (100 unseen-phrasing 2-hop queries)
    unseen_styles = [
        "Could you confirm the active {attr} configured for {code}?",
        "Right now, which {attr} is assigned for {code}?",
        "Tell me the latest {attr} of {code} after the recent update.",
        "In production today, what {attr} is used by {code}?",
        "For {code}, please report the up-to-date {attr}.",
    ]
    eval_100 = [
        (unseen_styles[i % len(unseen_styles)].format(attr=attr, code=code), code, sys_name, v2)
        for i, (code, sys_name, attr, _, v2) in enumerate(bridge_100)
    ]

    all_docs = alias_facts + wake_v1 + wake_v2
    doc_vecs = [bge_m3.embed(d) for d in all_docs]

    def _rag_topk(q_text: str, k: int = 3) -> str:
        qv = bge_m3.embed(q_text)
        scored = sorted(
            ((sum(a * b for a, b in zip(qv, dv)), d) for dv, d in zip(doc_vecs, all_docs)),
            key=lambda x: x[0],
            reverse=True,
        )[:k]
        return "\n".join(d for _, d in scored)

    results: dict[str, dict[str, Any]] = {}

    # 1. Pure RAG (1-Pass)
    hits, e2es = 0, []
    for q, _, _, v2 in eval_100:
        t0 = time.perf_counter()
        p = f"[Retrieved Memory]\n{_rag_topk(q, 3)}\n\n" + tmpl.format(question=q)
        pred, _, _ = gen.backend.generate(p, max_new_tokens=36)
        e2es.append((time.perf_counter() - t0) * 1000.0)
        sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
    results["Pure RAG (bge-m3, 1-Pass)"] = {"accuracy_pct": round(100.0 * hits / len(eval_100), 2), "e2e_ms": round(statistics.mean(e2es), 2)}

    # 2. Equal-Compute 2-Pass Pure RAG
    hits, e2es = 0, []
    for q, _, _, v2 in eval_100:
        t0 = time.perf_counter()
        subj = WakeSleepMemoryAgent.extract_bridge_subject(q) or q
        p1 = f"[Retrieved Memory]\n{_rag_topk(f'real system for {subj}', 3)}\n\nWhat real system is known internally as {subj}? Reply with only the system name."
        rs, _, _ = gen.backend.generate(p1, max_new_tokens=16)
        rc = rs.strip().splitlines()[0].strip(" .") if rs.strip() else ""
        rq = q.replace(subj, rc) if (subj and rc) else q
        p2 = f"[Retrieved Memory]\n{_rag_topk(rq, 3)}\n\n" + tmpl.format(question=rq)
        pred, _, _ = gen.backend.generate(p2, max_new_tokens=36)
        e2es.append((time.perf_counter() - t0) * 1000.0)
        sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
    results["Equal-Compute 2-Pass Pure RAG (bge-m3)"] = {"accuracy_pct": round(100.0 * hits / len(eval_100), 2), "e2e_ms": round(statistics.mean(e2es), 2)}

    # 3, 4, 5. StateMachine baselines (1-Hop, Equal-Compute 2-Pass SM, 2-Hop Active-Graph SM)
    cfg_sm = cfg.model_copy(deep=True)
    cfg_sm.memory_store.top_k = 3
    cfg_sm.gating.max_graph_hops = 1
    db_sm = _make_bge_db(cfg_sm, bge_m3, bge_dim)
    ws_sm = WakeSleepMemoryAgent(config=cfg_sm, db=db_sm, backend=gen.backend)
    try:
        ws_sm.memorize("\n".join(alias_facts), 0)
        ws_sm.memorize("\n".join(wake_v1), 1)
        ws_sm.memorize("\n".join(wake_v2), 2)

        hits, e2es = 0, []
        for idx, (q, _, _, v2) in enumerate(eval_100):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            e2es.append(resp.e2e_ms)
        results["1-Hop Retrieval + StateMachine (bge-m3)"] = {"accuracy_pct": round(100.0 * hits / len(eval_100), 2), "e2e_ms": round(statistics.mean(e2es), 2)}

        hits, e2es = 0, []
        for idx, (q, _, _, v2) in enumerate(eval_100):
            t0 = time.perf_counter()
            subj = WakeSleepMemoryAgent.extract_bridge_subject(q) or q
            r1 = ws_sm.gate.retrieve(f"real system for {subj}", top_k=3, allow_consolidated_fallback=False)
            p1 = f"[Episodic Memory]\n{ws_sm.gate.format_context(r1)}\n\nWhat real system is known internally as {subj}? Reply with only the system name."
            rs, _, _ = gen.backend.generate(p1, max_new_tokens=16)
            rc = rs.strip().splitlines()[0].strip(" .") if rs.strip() else ""
            rq = q.replace(subj, rc) if (subj and rc) else q
            resp2 = ws_sm.query(rq, tmpl, context_id=0, query_id=idx)
            e2es.append((time.perf_counter() - t0) * 1000.0)
            sc, _ = adapter.score_prediction(resp2, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        results["Equal-Compute 2-Pass Retrieval + StateMachine (bge-m3)"] = {"accuracy_pct": round(100.0 * hits / len(eval_100), 2), "e2e_ms": round(statistics.mean(e2es), 2)}

        ws_sm.gate.config.max_graph_hops = 2
        hits, e2es = 0, []
        for idx, (q, _, _, v2) in enumerate(eval_100):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            e2es.append(resp.e2e_ms)
        results["2-Hop Active-Graph StateMachine (bge-m3, 1 LLM call)"] = {"accuracy_pct": round(100.0 * hits / len(eval_100), 2), "e2e_ms": round(statistics.mean(e2es), 2)}
    finally:
        db_sm.close()

    # 6. Wake-Sleep CLS at N=100 aliases (L14-27 Merged MLP-LoRA, r=32, 6 epochs, replay_ratio=0.5)
    train_bridge_tmpls = (
        "Which real system does {subj} refer to?",
        "Identify the underlying system for internal codename {subj}.",
        "What is the real system name for {subj}?",
    )
    bridge_sft = [
        SFTExample(
            instruction=t.format(subj=code),
            output=sys_name,
            source_memory_id=f"bridge_{i}",
            entity_key=f"real system for {code.lower()}",
            is_anchor=False,
        )
        for i, (code, sys_name, _, _, _) in enumerate(bridge_100)
        for t in train_bridge_tmpls
    ]
    arm_cfg = cfg.model_copy(deep=True)
    arm_cfg.project.seed = seed
    arm_cfg.sleep_worker.lora.target_modules = ["gate_proj", "up_proj", "down_proj"]
    arm_cfg.sleep_worker.lora.layers_to_transform = list(range(14, 28))
    arm_cfg.sleep_worker.lora.r = 32
    arm_cfg.sleep_worker.lora.lora_alpha = 64
    arm_cfg.sleep_worker.lora.num_train_epochs = 5
    arm_cfg.sleep_worker.lora.learning_rate = 3e-4
    arm_cfg.sleep_worker.lora.kl_coef = 2.0
    arm_cfg.sleep_worker.lora.lora_l2_coef = 0.01
    arm_cfg.sleep_worker.lora.per_device_train_batch_size = 1
    arm_cfg.sleep_worker.lora.gradient_accumulation_steps = 4
    arm_cfg.sleep_worker.lora.gradient_checkpointing = True
    arm_cfg.sleep_worker.lora.seed = seed

    mixer = ReplayMixer.from_jsonl(sd_path, replay_ratio=0.4, seed=seed)
    mixed = mixer.mix(bridge_sft, cycle=1)

    with tempfile.TemporaryDirectory() as tmpd:
        arm_cfg.sleep_worker.lora.output_dir = tmpd
        _offload_gpu(gen.backend)
        cand = LoRAConsolidator(arm_cfg.sleep_worker.lora, arm_cfg.model).consolidate(
            [], mixed, cycle=1, mode="peft", seed=seed
        )
        shadow = gen.backend.for_evaluation()
        try:
            shadow.hot_swap_lora(cand.version, cand.adapter_path)
            assert shadow.merge_adapter_for_inference()

            post_reg = reg_eval.evaluate(shadow)
            reg_boot = paired_bootstrap_ci(
                base_reg.per_item_scores, post_reg.per_item_scores, n_resamples=2000
            )
            drop_pct = round(max(0.0, base_reg.overall_accuracy - post_reg.overall_accuracy) * 100.0, 2)
            u95_pct = round(reg_boot.drop_upper_95 * 100.0, 2)

            cls_cfg = arm_cfg.model_copy(deep=True)
            cls_cfg.memory_store.top_k = 3
            cls_cfg.gating.max_graph_hops = 1
            cls_cfg.gating.enable_parametric_bridge = True
            db_cls = _make_bge_db(cls_cfg, bge_m3, bge_dim)
            ws_cls = WakeSleepMemoryAgent(config=cls_cfg, db=db_cls, backend=shadow)
            try:
                ws_cls.memorize("\n".join(wake_v1), 1)
                ws_cls.memorize("\n".join(wake_v2), 2)
                hits, b_hits, e2es = 0, 0, []
                for idx, (q, _, true_sys, v2) in enumerate(eval_100):
                    resp = ws_cls.query(q, tmpl, context_id=0, query_id=idx)
                    sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
                    hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                    b_hits += int(
                        bool(resp.bridge_resolved) and true_sys.lower() in str(resp.bridge_resolved).lower()
                    )
                    e2es.append(resp.e2e_ms)
                results["Wake-Sleep CLS (L14-27 r=32 Merged MLP Bridge + 1-Hop SM, 0 alias rows)"] = {
                    "accuracy_pct": round(100.0 * hits / len(eval_100), 2),
                    "parametric_bridge_acc_pct": round(100.0 * b_hits / len(eval_100), 2),
                    "e2e_ms": round(statistics.mean(e2es), 2),
                    "train_sec": cand.elapsed_sec,
                    "train_loss": round(cand.train_loss, 4),
                    "general_post_acc_pct": round(post_reg.overall_accuracy * 100.0, 2),
                    "general_drop_pct": drop_pct,
                    "drop_upper_95_pct": u95_pct,
                    "mcnemar_p": reg_boot.mcnemar_p,
                }
            finally:
                db_cls.close()
        finally:
            shadow.cleanup()
            _reload_gpu(gen.backend)

    report = {
        "experiment": "A11_scaling_100_aliases_unseen_styles",
        "git_commit": get_git_commit(),
        "seed": seed,
        "simulated": False,
        "model": cfg.model.base_model_name_or_path,
        "precision": "bf16_merged",
        "embedder": "BAAI/bge-m3",
        "num_alias_bridges": 100,
        "num_online_conflict_updates": 200,
        "num_unseen_2hop_queries": len(eval_100),
        "num_unseen_query_styles": len(unseen_styles),
        "regression_source": "evals/regression_v1.jsonl",
        "regression_eval_items": reg_items,
        "baseline_general_acc_pct": round(base_reg.overall_accuracy * 100.0, 2),
        "results": results,
    }
    out_path = out_dir / "a11_scaling_100_aliases.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[A11-100Aliases] Results:", json.dumps(results, indent=2), flush=True)
    print(f"[A11-100Aliases] Saved {out_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Eval 3: A12 — Natural Bilingual Dialogue Memory on Qwen2.5-1.5B
# ---------------------------------------------------------------------------

def _match_any_answer(pred: str, answers: list[str]) -> bool:
    p_low = pred.strip().lower()
    return any(ans.strip().lower() in p_low for ans in answers)


def run_a12_natural_dialogue(
    cfg: AppConfig,
    gen: LocalHFGenerator,
    bge_m3: SentenceTransformerEmbedder,
    bge_dim: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate 1.5B StructuredDialogueExtractor vs Raw RAG vs Frozen Regex on v2_test & natural dialogues."""
    v2_path = Path("evals/free_text_conflicts_v2_test.jsonl")
    v2_rows = [json.loads(line) for line in v2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v2_sha = hashlib.sha256(v2_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    dlg_path = Path("evals/natural_dialogue_conflicts_v1.jsonl")
    dlg_rows = [json.loads(line) for line in dlg_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dlg_sha = hashlib.sha256(dlg_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    extractor = StructuredDialogueExtractor(gen.backend, max_context_memories=16)

    def _eval_v2_mode(mode: str) -> dict[str, float]:
        by_lang: dict[str, list[int]] = {"en": [], "zh": [], "bilingual": []}
        for row in v2_rows:
            db = _make_bge_db(cfg, bge_m3, bge_dim)
            try:
                if mode == "no_extraction_raw_rag":
                    for i, turn in enumerate(row["turns"]):
                        db.upsert_memory(entity_key=f"raw_turn_{i}", content=turn, fact_value="")
                elif mode == "frozen_regex_state_machine":
                    ws = WakeSleepMemoryAgent(config=cfg, db=db, backend=gen.backend)
                    for i, turn in enumerate(row["turns"]):
                        ws.memorize(turn, i)
                else:
                    for turn in row["turns"]:
                        extractor.extract_and_apply(db, turn)
                hits = db.search(row["question"], top_k=3)
                ctx = "\n".join(f"- {r.content}" for r, _ in hits)
                prompt = (
                    "Answer concisely using ONLY the latest facts in the memory below.\n"
                    f"[Memory]\n{ctx}\n\nQuestion: {row['question']}\nAnswer:"
                )
                pred, _, _ = gen.backend.generate(prompt, max_new_tokens=32)
                ok = int(row["answer"].strip().lower() in pred.strip().lower())
                by_lang[str(row["language"])].append(ok)
            finally:
                db.close()
        all_hits = [x for vals in by_lang.values() for x in vals]
        return {
            "overall_pct": round(100.0 * sum(all_hits) / len(all_hits), 2),
            "en_pct": round(100.0 * sum(by_lang["en"]) / len(by_lang["en"]), 2),
            "zh_pct": round(100.0 * sum(by_lang["zh"]) / len(by_lang["zh"]), 2),
            "bilingual_pct": round(100.0 * sum(by_lang["bilingual"]) / len(by_lang["bilingual"]), 2),
        }

    v2_summary = {}
    for mode in ("no_extraction_raw_rag", "frozen_regex_state_machine", "llm_15b_structured_extractor"):
        v2_summary[mode] = _eval_v2_mode(mode)
        print(f"[A12-v2_test] {mode:30s}: {v2_summary[mode]}", flush=True)

    def _eval_dlg_mode(mode: str) -> dict[str, float]:
        by_lang: dict[str, list[int]] = {"en": [], "zh": [], "bilingual": []}
        for row in dlg_rows:
            db = _make_bge_db(cfg, bge_m3, bge_dim)
            try:
                if mode == "no_extraction_raw_rag":
                    for i, turn in enumerate(row["turns"]):
                        db.upsert_memory(entity_key=f"raw_turn_{i}", content=turn, fact_value="")
                elif mode == "frozen_regex_state_machine":
                    ws = WakeSleepMemoryAgent(config=cfg, db=db, backend=gen.backend)
                    for i, turn in enumerate(row["turns"]):
                        ws.memorize(turn, i)
                else:
                    for turn in row["turns"]:
                        extractor.extract_and_apply(db, turn)
                for qobj in row["queries"]:
                    hits = db.search(qobj["question"], top_k=4)
                    ctx = "\n".join(f"- {r.content}" for r, _ in hits)
                    prompt = (
                        "Answer concisely based on the latest active memory below.\n"
                        f"[Memory]\n{ctx}\n\nQuestion: {qobj['question']}\nAnswer:"
                    )
                    pred, _, _ = gen.backend.generate(prompt, max_new_tokens=32)
                    ok = int(_match_any_answer(pred, qobj["answers"]))
                    by_lang[str(row["lang"])].append(ok)
            finally:
                db.close()
        all_hits = [x for vals in by_lang.values() for x in vals]
        return {
            "overall_pct": round(100.0 * sum(all_hits) / len(all_hits), 2),
            "en_pct": round(100.0 * sum(by_lang["en"]) / len(by_lang["en"]), 2),
            "zh_pct": round(100.0 * sum(by_lang["zh"]) / len(by_lang["zh"]), 2),
            "bilingual_pct": round(100.0 * sum(by_lang["bilingual"]) / len(by_lang["bilingual"]), 2),
        }

    dlg_summary = {}
    for mode in ("no_extraction_raw_rag", "frozen_regex_state_machine", "llm_15b_structured_extractor"):
        dlg_summary[mode] = _eval_dlg_mode(mode)
        print(f"[A12-NaturalDialogue] {mode:30s}: {dlg_summary[mode]}", flush=True)

    report = {
        "experiment": "A12_natural_dialogue_15b",
        "git_commit": get_git_commit(),
        "simulated": False,
        "model": cfg.model.base_model_name_or_path,
        "precision": "bf16",
        "embedder": "BAAI/bge-m3",
        "v2_test_dataset": str(v2_path.as_posix()),
        "v2_test_sha256": v2_sha,
        "v2_test_items": len(v2_rows),
        "v2_test_results": v2_summary,
        "natural_dialogue_dataset": str(dlg_path.as_posix()),
        "natural_dialogue_sha256": dlg_sha,
        "natural_dialogue_scenarios": len(dlg_rows),
        "natural_dialogue_queries": sum(len(r["queries"]) for r in dlg_rows),
        "natural_dialogue_results": dlg_summary,
    }
    out_path = out_dir / "a12_natural_dialogue_15b.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[A12] Saved {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local-qwen15b.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ablation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--only", nargs="*", default=["a12", "a10_eq", "a11"])
    parser.add_argument("--reg-items", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gen = LocalHFGenerator(cfg)
    bge_m3 = SentenceTransformerEmbedder("BAAI/bge-m3", device="cpu")
    bge_dim = len(bge_m3.embed("probe"))
    print(f"Loaded Qwen2.5-1.5B + BAAI/bge-m3 (dim={bge_dim})", flush=True)

    t0 = time.perf_counter()
    for step in args.only:
        if step == "a12":
            run_a12_natural_dialogue(cfg, gen, bge_m3, bge_dim, args.output_dir)
        elif step == "a10_eq":
            run_a10_equal_compute(cfg, gen, bge_m3, bge_dim, args.seeds, args.output_dir)
        elif step == "a11":
            run_a11_scaling_100(cfg, gen, bge_m3, bge_dim, args.seeds[0], args.output_dir, reg_items=args.reg_items)
    print(f"Completed {args.only} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
