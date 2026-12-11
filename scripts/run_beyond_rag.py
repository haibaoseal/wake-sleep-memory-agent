"""Beyond-RAG Real-GPU Ablations (A9 & A10) on Qwen2.5-1.5B-Instruct (BF16, RTX 4080).

A9 (`reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json`):
  Head-to-head comparison of Attention LoRA (`q/k/v/o`) vs MLP Key-Value LoRA
  (`gate/up/down_proj`, Geva et al. / ROME) vs Upper-Mid MLP LoRA (`layers 14..27`)
  with on-policy self-distillation KL (`evals/self_distill_anchors_qwen15b.jsonl`) +
  `merge_and_unload()` zero-overhead serving against same-session `Retrieval + StateMachine`
  and full 500-item `evals/regression_v1.jsonl` statistical gate.

A10 (`reports/ablation/a10_parametric_bridge_2hop.json`):
  True Wake-Sleep CLS Synergy on 2-hop continual learning over 120+ dynamic conflicting
  updates indexed with real `BAAI/bge-m3` embeddings (`top_k=3`):
    - Hop 1 (12 novel codename -> system bridges) consolidated during Sleep into Merged MLP-LoRA.
    - Hop 2 (120 streaming v1 -> v2 attribute updates) arrive ONLINE during Wake after Sleep.
  Compares Long-Context, Pure RAG (bge-m3), 1-Hop Retrieval+SM (bge-m3), Merged MLP-LoRA Only,
  Wake-Sleep CLS (Merged MLP-LoRA Parametric Bridge + 1-Hop StateMachine), and honest
  2-Hop Active-Graph StateMachine reference.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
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
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer, SFTExample
from src.sleep_worker.lora_consolidator import LoRAConsolidator, get_git_commit
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent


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


# ---------------------------------------------------------------------------
# A9: MLP Key-Value LoRA vs Attention LoRA vs Same-Session Retrieval (Qwen2.5-1.5B)
# ---------------------------------------------------------------------------

def run_a9_mlp_vs_attn_lora(
    cfg: AppConfig,
    gen: LocalHFGenerator,
    seeds: list[int],
    out_dir: Path,
    reg_items: int = 500,
) -> dict[str, Any]:
    """Compare Attention LoRA vs MLP LoRA vs Upper-Mid MLP LoRA (merged) vs Retrieval+SM on 1.5B."""
    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    # Clean unified prompt template: non-empty retrieval prepends [Episodic Memory],
    # while zero-retrieval parametric LoRA receives the bare held-out question directly
    # without contradictory 150-token MAB "Knowledge Pool" instructions.
    clean_tmpl = "{question}"
    reg_eval = RegressionEvaluator.from_jsonl("evals/regression_v1.jsonl", max_items=reg_items)
    sd_path = Path("evals/self_distill_anchors_qwen15b.jsonl")
    sd_sha = hashlib.sha256(sd_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    base_reg = reg_eval.evaluate(gen.backend)
    print(
        f"[A9] 1.5B BASE (n={reg_items}): overall={base_reg.overall_accuracy*100:.2f}% "
        f"(gsm8k={base_reg.gsm8k_accuracy*100:.2f}%, mmlu={base_reg.mmlu_accuracy*100:.2f}%)",
        flush=True,
    )

    specs = [
        ("Orion Lab", "deployment region", "eu-central-1"),
        ("VaultDB", "storage engine", "PebbleDB"),
        ("Gateway Alpha", "default timeout", "120 seconds"),
        ("Nova OS", "release manager", "Daniel Cho"),
        ("Atlas Index", "primary language", "Rust"),
        ("Helios Grid", "caching layer", "Dragonfly"),
        ("Aegis Auth", "token protocol", "WebAuthn"),
        ("Pulse Mesh", "queue broker", "NATS"),
        ("Vertex Pipe", "compression codec", "Zstandard"),
        ("Kestrel Proxy", "load balancer", "Envoy"),
        ("Chronos DB", "consensus engine", "Raft"),
        ("Beacon Alert", "paging gateway", "PagerDuty"),
    ]
    facts = [f"{i+1}. The {attr} of {svc} is {val}." for i, (svc, attr, val) in enumerate(specs)]
    synth = DataSynthesizer(views_per_memory=3)

    # Warm GPU before same-session timing
    for _ in range(3):
        gen.backend.generate("Warmup: reply OK.", max_new_tokens=8)

    # Same-session Retrieval + StateMachine (No LoRA) baseline
    ret_accs, ret_ttfts, ret_toks = [], [], []
    base_cfg = cfg.model_copy(deep=True)
    base_cfg.memory_store.sqlite_path = ":memory:"
    base_cfg.memory_store.qdrant_mode = "memory"
    ws_base = WakeSleepMemoryAgent(config=base_cfg, backend=gen.backend)
    try:
        ws_base.memorize("\n".join(facts), 0)
        active_base = ws_base.db.list_memories(status=MemoryStatus.ACTIVE)
        held_out_ref = synth.synthesize_held_out_batch(active_base)
        for _ in seeds:
            hits, ttfts, toks = 0, [], []
            for idx, ex in enumerate(held_out_ref):
                resp = ws_base.query(ex.instruction, clean_tmpl, context_id=0, query_id=idx)
                sc, _ = adapter.score_prediction(resp, [ex.output], "factconsolidation_sh_6k")
                hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                ttfts.append(resp.ttft_ms)
                toks.append(resp.input_len)
            ret_accs.append(100.0 * hits / len(held_out_ref))
            ret_ttfts.append(statistics.mean(ttfts))
            ret_toks.append(statistics.mean(toks))
    finally:
        ws_base.db.close()

    arms = [
        ("attn_qvko_r16_merged", ["q_proj", "k_proj", "v_proj", "o_proj"], None, 16, 32, 6, 3e-4, 2.0, 0.01),
        ("mlp_all_r16_merged", ["gate_proj", "up_proj", "down_proj"], None, 16, 32, 6, 3e-4, 2.0, 0.01),
        (
            "mlp_upper14_r16_merged",
            ["gate_proj", "up_proj", "down_proj"],
            list(range(14, 28)),
            16,
            32,
            6,
            3e-4,
            2.0,
            0.01,
        ),
    ]

    per_arm: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arms}
    for seed in seeds:
        for arm_name, targets, layers, r, alpha, epochs, lr, kl_coef, l2_coef in arms:
            arm_cfg = cfg.model_copy(deep=True)
            arm_cfg.memory_store.sqlite_path = ":memory:"
            arm_cfg.memory_store.qdrant_mode = "memory"
            arm_cfg.project.seed = seed
            arm_cfg.sleep_worker.lora.target_modules = targets
            arm_cfg.sleep_worker.lora.layers_to_transform = layers
            arm_cfg.sleep_worker.lora.r = r
            arm_cfg.sleep_worker.lora.lora_alpha = alpha
            arm_cfg.sleep_worker.lora.num_train_epochs = epochs
            arm_cfg.sleep_worker.lora.learning_rate = lr
            arm_cfg.sleep_worker.lora.kl_coef = kl_coef
            arm_cfg.sleep_worker.lora.lora_l2_coef = l2_coef
            arm_cfg.sleep_worker.lora.per_device_train_batch_size = 1
            arm_cfg.sleep_worker.lora.gradient_accumulation_steps = 4
            arm_cfg.sleep_worker.lora.gradient_checkpointing = True
            arm_cfg.sleep_worker.lora.seed = seed
            train_model_cfg = arm_cfg.model.model_copy(deep=True)
            train_model_cfg.load_in_4bit = False

            ws = WakeSleepMemoryAgent(config=arm_cfg, backend=gen.backend)
            try:
                ws.memorize("\n".join(facts), 0)
                active_mems = ws.db.list_memories(status=MemoryStatus.ACTIVE)
                held_out = synth.synthesize_held_out_batch(active_mems)
                mixer = ReplayMixer.from_jsonl(sd_path, replay_ratio=1.0, seed=seed)
                mixed = mixer.mix(synth.synthesize_batch(active_mems), cycle=1)

                with tempfile.TemporaryDirectory() as tmpd:
                    arm_cfg.sleep_worker.lora.output_dir = tmpd
                    _offload_gpu(gen.backend)
                    consolidator = LoRAConsolidator(arm_cfg.sleep_worker.lora, train_model_cfg)
                    cand = consolidator.consolidate(active_mems, mixed, cycle=1, mode="peft", seed=seed)

                    shadow = gen.backend.for_evaluation()
                    try:
                        shadow.hot_swap_lora(cand.version, cand.adapter_path)
                        # Measure unmerged PEFT TTFT on held-out subset
                        unm_ttfts = []
                        for ex in held_out[:18]:
                            _, _, t_ms = shadow.generate(clean_tmpl.format(question=ex.instruction), max_new_tokens=36)
                            unm_ttfts.append(t_ms)

                        # Fuse LoRA into BF16 base weights via merge_and_unload()
                        assert shadow.merge_adapter_for_inference()
                        post_reg = reg_eval.evaluate(shadow)
                        reg_boot = paired_bootstrap_ci(
                            base_reg.per_item_scores, post_reg.per_item_scores, n_resamples=2000
                        )

                        ws_m = WakeSleepMemoryAgent(config=arm_cfg, db=ws.db, backend=shadow)
                        ws_m.db.mark_consolidated([m.memory_id for m in active_mems], cycle=1)
                        ws_m.gate.config.uncertainty_fallback_threshold = -1.0
                        m_hits, m_ttfts, m_toks = 0, [], []
                        for idx, ex in enumerate(held_out):
                            resp = ws_m.query(ex.instruction, clean_tmpl, context_id=0, query_id=idx)
                            sc, _ = adapter.score_prediction(resp, [ex.output], "factconsolidation_sh_6k")
                            m_hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                            m_ttfts.append(resp.ttft_ms)
                            m_toks.append(resp.input_len)

                        acc_pct = 100.0 * m_hits / len(held_out)
                        drop_pct = round(max(0.0, base_reg.overall_accuracy - post_reg.overall_accuracy) * 100.0, 2)
                        u95_pct = round(reg_boot.drop_upper_95 * 100.0, 2)
                        passed_15 = bool(reg_boot.drop_upper_95 < 0.015 and acc_pct > 5.0)
                        row = {
                            "seed": seed,
                            "train_sec": cand.elapsed_sec,
                            "train_loss": round(cand.train_loss, 4),
                            "zero_retrieval_acc_pct": round(acc_pct, 2),
                            "prompt_tokens": round(statistics.mean(m_toks), 2),
                            "unmerged_ttft_ms": round(statistics.mean(unm_ttfts), 2),
                            "merged_ttft_ms": round(statistics.mean(m_ttfts), 2),
                            "general_post_acc_pct": round(post_reg.overall_accuracy * 100.0, 2),
                            "gsm8k_post_acc_pct": round(post_reg.gsm8k_accuracy * 100.0, 2),
                            "mmlu_post_acc_pct": round(post_reg.mmlu_accuracy * 100.0, 2),
                            "general_drop_pct": drop_pct,
                            "drop_upper_95_pct": u95_pct,
                            "mcnemar_p": reg_boot.mcnemar_p,
                            "promoted_strict_1_5pct": passed_15,
                        }
                        per_arm[arm_name].append(row)
                        print(
                            f"[A9] seed={seed} {arm_name:22s}: acc={row['zero_retrieval_acc_pct']:5.1f}% "
                            f"toks={row['prompt_tokens']:.1f} ttft={row['unmerged_ttft_ms']:.1f}->{row['merged_ttft_ms']:.1f}ms "
                            f"gen={row['general_post_acc_pct']:.2f}% drop={drop_pct:.2f}% u95={u95_pct:.2f}% pass={passed_15}",
                            flush=True,
                        )
                    finally:
                        shadow.cleanup()
                        _reload_gpu(gen.backend)
            finally:
                ws.db.close()

    summary: dict[str, Any] = {
        "Retrieval + StateMachine (No LoRA)": {
            "zero_retrieval_acc_pct": _mean_std(ret_accs),
            "prompt_tokens": _mean_std(ret_toks),
            "merged_ttft_ms": _mean_std(ret_ttfts),
        }
    }
    for arm_name, runs in per_arm.items():
        summary[arm_name] = {
            "promoted_count": sum(1 for r in runs if r["promoted_strict_1_5pct"]),
            "total_seeds": len(runs),
            "zero_retrieval_acc_pct": _mean_std([r["zero_retrieval_acc_pct"] for r in runs]),
            "prompt_tokens": _mean_std([r["prompt_tokens"] for r in runs]),
            "unmerged_ttft_ms": _mean_std([r["unmerged_ttft_ms"] for r in runs]),
            "merged_ttft_ms": _mean_std([r["merged_ttft_ms"] for r in runs]),
            "general_post_acc_pct": _mean_std([r["general_post_acc_pct"] for r in runs]),
            "general_drop_pct": _mean_std([r["general_drop_pct"] for r in runs]),
            "drop_upper_95_pct": _mean_std([r["drop_upper_95_pct"] for r in runs]),
            "per_seed": runs,
        }

    report = {
        "experiment": "A9_mlp_vs_attn_lora_qwen15b",
        "git_commit": get_git_commit(),
        "seeds": seeds,
        "simulated": False,
        "model": cfg.model.base_model_name_or_path,
        "precision": "bf16_merged",
        "num_facts": len(facts),
        "num_held_out_queries": len(held_out_ref),
        "regression_source": "evals/regression_v1.jsonl",
        "regression_eval_items": reg_items,
        "baseline_general_acc_pct": round(base_reg.overall_accuracy * 100.0, 2),
        "baseline_gsm8k_acc_pct": round(base_reg.gsm8k_accuracy * 100.0, 2),
        "baseline_mmlu_acc_pct": round(base_reg.mmlu_accuracy * 100.0, 2),
        "self_distill_anchor_sha256": sd_sha,
        "summary": summary,
    }
    out_path = out_dir / "a9_mlp_vs_attn_lora_qwen15b.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[A9] Saved {out_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# A10: True CLS Synergy — Merged MLP-LoRA Parametric Bridge + BGE-M3 StateMachine
# ---------------------------------------------------------------------------

def run_a10_parametric_bridge_2hop(
    cfg: AppConfig,
    gen: LocalHFGenerator,
    seeds: list[int],
    out_dir: Path,
    reg_items: int = 500,
) -> dict[str, Any]:
    """2-Hop continual learning over 120 dynamic conflicting updates with real BAAI/bge-m3 embeddings.

    Hop 1 (12 codename -> system bridges) is consolidated in Sleep into Merged MLP-LoRA.
    Hop 2 (120 streaming v1 -> v2 updates) arrives ONLINE in Wake after Sleep (zero leakage).
    """
    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "rag")
    lc_tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "Long_context_agent")
    sd_path = Path("evals/self_distill_anchors_qwen15b.jsonl")
    sd_sha = hashlib.sha256(sd_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    reg_eval = RegressionEvaluator.from_jsonl("evals/regression_v1.jsonl", max_items=reg_items)
    base_reg = reg_eval.evaluate(gen.backend)
    print(
        f"[A10] 1.5B BASE (n={reg_items}): overall={base_reg.overall_accuracy*100:.2f}% "
        f"(gsm8k={base_reg.gsm8k_accuracy*100:.2f}%, mmlu={base_reg.mmlu_accuracy*100:.2f}%)",
        flush=True,
    )

    # Load real BAAI/bge-m3 embedder on CPU so GPU VRAM stays dedicated to Qwen2.5-1.5B
    bge_m3 = SentenceTransformerEmbedder("BAAI/bge-m3", device="cpu")
    bge_dim = len(bge_m3.embed("probe"))
    print(f"[A10] Loaded BAAI/bge-m3 embedder (dim={bge_dim})", flush=True)

    # 12 novel synthetic codename -> target system bridges (0% pretrained baseline)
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

    # 48 distractor systems (v1 -> v2 = 96 distractor facts) + 12 target systems (v1 -> v2 = 24 facts)
    # = 120 streaming online conflict updates arriving AFTER Sleep consolidation!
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

    wake_v1: list[str] = []
    wake_v2: list[str] = []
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

    # 36 strictly held-out 2-hop queries (3 distinct phrasings x 12 codenames)
    eval_2hop: list[tuple[str, str, str, str]] = []
    for code, sys_name, attr, _, v2 in bridge_specs:
        eval_2hop.extend(
            [
                (f"What is the current {attr} of {code}?", code, sys_name, v2),
                (f"Please state the latest {attr} configured for {code}.", code, sys_name, v2),
                (f"Which {attr} is currently used by {code}?", code, sys_name, v2),
            ]
        )

    # Train templates for codename bridges ONLY (strictly disjoint from held-out bridge query & 2-hop eval)
    train_bridge_tmpls = (
        "Which real system does {subj} refer to?",
        "Identify the underlying system for internal codename {subj}.",
        "What is the real system name for {subj}?",
    )
    held_out_bridge_tmpl = "What system is known internally as {subj}?"
    assert held_out_bridge_tmpl not in train_bridge_tmpls, "Leakage: held-out bridge template in train set!"
    entity_extract_re = re.compile(r"\b(?:of|for|by)\s+([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+)*)")

    def _build_bridge_sft() -> list[SFTExample]:
        out: list[SFTExample] = []
        for idx, (code, sys_name, _, _, _) in enumerate(bridge_specs):
            for t in train_bridge_tmpls:
                out.append(
                    SFTExample(
                        instruction=t.format(subj=code),
                        output=sys_name,
                        source_memory_id=f"bridge_{idx}",
                        entity_key=f"real system for {code.lower()}",
                        is_anchor=False,
                    )
                )
        return out

    arm_names = [
        "Long-Context (All 132 Facts + Conflicts)",
        "Pure RAG (BAAI/bge-m3, top_k=3)",
        "Retrieval + StateMachine (BAAI/bge-m3, 1-Hop, No LoRA)",
        "Merged MLP-LoRA Only (No Retrieval)",
        "Wake-Sleep CLS (Merged MLP-LoRA Bridge + 1-Hop BGE-M3 StateMachine)",
        "2-Hop Active-Graph StateMachine (BGE-M3, 2 DB Hops Reference)",
    ]
    arm_accs: dict[str, list[float]] = {k: [] for k in arm_names}
    arm_toks: dict[str, list[float]] = {k: [] for k in arm_names}
    arm_ttfts: dict[str, list[float]] = {k: [] for k in arm_names}
    bridge_acc_per_seed: list[float] = []
    bridge_reg_per_seed: list[dict[str, Any]] = []

    def _make_bge_db(c: AppConfig) -> EpisodicMemoryDB:
        c2 = c.model_copy(deep=True)
        c2.memory_store.sqlite_path = ":memory:"
        c2.memory_store.qdrant_mode = "memory"
        c2.memory_store.embedding_dim = bge_dim
        return EpisodicMemoryDB(c2.memory_store, embedder=bge_m3)

    # Evaluate deterministic non-LoRA baselines once cleanly (greedy decoding, do_sample=False)
    # 1. Long-Context
    lc = LongContextBaselineAgent(gen)
    lc.memorize("\n".join(alias_facts), 0)
    lc.memorize("\n".join(wake_v1), 1)
    lc.memorize("\n".join(wake_v2), 2)
    hits, toks, ttfts = 0, [], []
    for idx, (q, _, _, v2) in enumerate(eval_2hop):
        resp = lc.query(q, lc_tmpl, context_id=0, query_id=idx)
        sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        toks.append(resp.input_len)
        ttfts.append(resp.ttft_ms)
    lc_acc, lc_tok, lc_ttft = 100.0 * hits / len(eval_2hop), statistics.mean(toks), statistics.mean(ttfts)

    # 2. Pure RAG (BAAI/bge-m3, top_k=3, NO conflict deprecation)
    all_docs = alias_facts + wake_v1 + wake_v2
    doc_vecs = [bge_m3.embed(d) for d in all_docs]
    hits, toks, ttfts = 0, [], []
    for idx, (q, _, _, v2) in enumerate(eval_2hop):
        qv = bge_m3.embed(q)
        scored = sorted(
            ((sum(a * b for a, b in zip(qv, dv)), d) for dv, d in zip(doc_vecs, all_docs)),
            key=lambda x: x[0],
            reverse=True,
        )[:3]
        ctx = "\n".join(d for _, d in scored)
        prompt = f"[Retrieved Memory]\n{ctx}\n\n" + tmpl.format(question=q)
        pred, _, t_ms = gen.backend.generate(prompt, max_new_tokens=36)
        sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
        toks.append(len(gen.backend.tokenizer.encode(prompt)))
        ttfts.append(t_ms)
    rag_acc, rag_tok, rag_ttft = 100.0 * hits / len(eval_2hop), statistics.mean(toks), statistics.mean(ttfts)

    # 3 & 6. Retrieval + StateMachine (BAAI/bge-m3, 1-Hop vs 2-Hop Active-Graph Reference)
    cfg_sm = cfg.model_copy(deep=True)
    cfg_sm.memory_store.top_k = 3
    cfg_sm.gating.max_graph_hops = 1
    db_sm = _make_bge_db(cfg_sm)
    ws_sm = WakeSleepMemoryAgent(config=cfg_sm, db=db_sm, backend=gen.backend)
    try:
        ws_sm.memorize("\n".join(alias_facts), 0)
        ws_sm.memorize("\n".join(wake_v1), 1)
        ws_sm.memorize("\n".join(wake_v2), 2)

        hits, toks, ttfts = 0, [], []
        for idx, (q, _, _, v2) in enumerate(eval_2hop):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            toks.append(resp.input_len)
            ttfts.append(resp.ttft_ms)
        sm1_acc, sm1_tok, sm1_ttft = 100.0 * hits / len(eval_2hop), statistics.mean(toks), statistics.mean(ttfts)

        ws_sm.gate.config.max_graph_hops = 2
        hits, toks, ttfts = 0, [], []
        for idx, (q, _, _, v2) in enumerate(eval_2hop):
            resp = ws_sm.query(q, tmpl, context_id=0, query_id=idx)
            sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
            hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
            toks.append(resp.input_len)
            ttfts.append(resp.ttft_ms)
        sm2_acc, sm2_tok, sm2_ttft = 100.0 * hits / len(eval_2hop), statistics.mean(toks), statistics.mean(ttfts)
    finally:
        db_sm.close()

    print(
        f"[A10] Deterministic Baselines (36 2-hop q, BAAI/bge-m3): "
        f"LongCtx={lc_acc:.1f}% ({lc_tok:.0f} tok) | PureRAG={rag_acc:.1f}% | "
        f"1Hop_SM={sm1_acc:.1f}% | 2Hop_GraphSM={sm2_acc:.1f}%",
        flush=True,
    )

    for seed in seeds:
        arm_accs["Long-Context (All 132 Facts + Conflicts)"].append(lc_acc)
        arm_toks["Long-Context (All 132 Facts + Conflicts)"].append(lc_tok)
        arm_ttfts["Long-Context (All 132 Facts + Conflicts)"].append(lc_ttft)
        arm_accs["Pure RAG (BAAI/bge-m3, top_k=3)"].append(rag_acc)
        arm_toks["Pure RAG (BAAI/bge-m3, top_k=3)"].append(rag_tok)
        arm_ttfts["Pure RAG (BAAI/bge-m3, top_k=3)"].append(rag_ttft)
        arm_accs["Retrieval + StateMachine (BAAI/bge-m3, 1-Hop, No LoRA)"].append(sm1_acc)
        arm_toks["Retrieval + StateMachine (BAAI/bge-m3, 1-Hop, No LoRA)"].append(sm1_tok)
        arm_ttfts["Retrieval + StateMachine (BAAI/bge-m3, 1-Hop, No LoRA)"].append(sm1_ttft)
        arm_accs["2-Hop Active-Graph StateMachine (BGE-M3, 2 DB Hops Reference)"].append(sm2_acc)
        arm_toks["2-Hop Active-Graph StateMachine (BGE-M3, 2 DB Hops Reference)"].append(sm2_tok)
        arm_ttfts["2-Hop Active-Graph StateMachine (BGE-M3, 2 DB Hops Reference)"].append(sm2_ttft)

        # 4 & 5. Train Sleep BF16 MLP-LoRA (grad_ckpt, bs=1, accum=4) on Hop-1 bridges ONLY, serve merged!
        arm_cfg = cfg.model_copy(deep=True)
        arm_cfg.project.seed = seed
        arm_cfg.sleep_worker.lora.target_modules = ["gate_proj", "up_proj", "down_proj"]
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
        train_model_cfg = arm_cfg.model.model_copy(deep=True)
        train_model_cfg.load_in_4bit = False

        bridge_examples = _build_bridge_sft()
        mixer = ReplayMixer.from_jsonl(sd_path, replay_ratio=1.0, seed=seed)
        mixed = mixer.mix(bridge_examples, cycle=1)

        with tempfile.TemporaryDirectory() as tmpd:
            arm_cfg.sleep_worker.lora.output_dir = tmpd
            _offload_gpu(gen.backend)
            consolidator = LoRAConsolidator(arm_cfg.sleep_worker.lora, train_model_cfg)
            cand = consolidator.consolidate([], mixed, cycle=1, mode="peft", seed=seed)

            shadow = gen.backend.for_evaluation()
            try:
                shadow.hot_swap_lora(cand.version, cand.adapter_path)
                assert shadow.merge_adapter_for_inference()

                # Verify 500-item general capability preservation on the merged bridge MLP-LoRA
                post_reg = reg_eval.evaluate(shadow)
                reg_boot = paired_bootstrap_ci(
                    base_reg.per_item_scores, post_reg.per_item_scores, n_resamples=2000
                )
                drop_pct = round(max(0.0, base_reg.overall_accuracy - post_reg.overall_accuracy) * 100.0, 2)
                u95_pct = round(reg_boot.drop_upper_95 * 100.0, 2)
                passed_15 = bool(reg_boot.drop_upper_95 < 0.015)
                bridge_reg_per_seed.append(
                    {
                        "seed": seed,
                        "train_loss": round(cand.train_loss, 4),
                        "train_sec": cand.elapsed_sec,
                        "general_post_acc_pct": round(post_reg.overall_accuracy * 100.0, 2),
                        "gsm8k_post_acc_pct": round(post_reg.gsm8k_accuracy * 100.0, 2),
                        "mmlu_post_acc_pct": round(post_reg.mmlu_accuracy * 100.0, 2),
                        "general_drop_pct": drop_pct,
                        "drop_upper_95_pct": u95_pct,
                        "mcnemar_p": reg_boot.mcnemar_p,
                        "promoted_strict_1_5pct": passed_15,
                    }
                )

                # 4. Merged MLP-LoRA Only (No Retrieval) -> cannot know online Wake v2 updates!
                hits, toks, ttfts = 0, [], []
                for q, _, _, v2 in eval_2hop:
                    pred, _, t_ms = shadow.generate(q, max_new_tokens=36)
                    sc, _ = adapter.score_prediction({"output": pred, "input_len": 1, "output_len": 1}, [v2], "factconsolidation_sh_6k")
                    hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                    toks.append(len(shadow.tokenizer.encode(q)))
                    ttfts.append(t_ms)
                arm_accs["Merged MLP-LoRA Only (No Retrieval)"].append(100.0 * hits / len(eval_2hop))
                arm_toks["Merged MLP-LoRA Only (No Retrieval)"].append(statistics.mean(toks))
                arm_ttfts["Merged MLP-LoRA Only (No Retrieval)"].append(statistics.mean(ttfts))

                # 5. Wake-Sleep CLS: Merged MLP-LoRA Parametric Bridge + 1-Hop BGE-M3 StateMachine
                # Note: DB contains ONLY the 120 streaming Wake v1/v2 updates (ZERO alias entries in DB!)
                cfg_cls = arm_cfg.model_copy(deep=True)
                cfg_cls.memory_store.top_k = 3
                cfg_cls.gating.max_graph_hops = 1
                db_cls = _make_bge_db(cfg_cls)
                ws_cls = WakeSleepMemoryAgent(config=cfg_cls, db=db_cls, backend=shadow)
                try:
                    ws_cls.memorize("\n".join(wake_v1), 1)
                    ws_cls.memorize("\n".join(wake_v2), 2)
                    hits, bridge_hits, toks, ttfts = 0, 0, [], []
                    for idx, (q, _, true_sys, v2) in enumerate(eval_2hop):
                        # Zero-oracle subject extraction purely from raw user query `q`
                        m_ent = entity_extract_re.search(q)
                        subj = m_ent.group(1).strip(" ?.,") if m_ent else ""
                        # Parametric Hop 1: resolve alias from Merged MLP-LoRA via held-out template (0 DB lookups!)
                        b_prompt = held_out_bridge_tmpl.format(subj=subj) if subj else q
                        resolved_sys, _, t_b = shadow.generate(b_prompt, max_new_tokens=16)
                        resolved_clean = (
                            resolved_sys.strip().splitlines()[0].strip(" .")
                            if resolved_sys.strip()
                            else ""
                        )
                        bridge_hits += int(true_sys.lower() in resolved_clean.lower())

                        # Episodic Hop 2: 1-hop BGE-M3 Conflict StateMachine lookup using bridged entity (zero oracle)
                        bridged_q = q.replace(subj, resolved_clean) if (subj and resolved_clean) else q
                        resp = ws_cls.query(bridged_q, tmpl, context_id=0, query_id=idx)
                        sc, _ = adapter.score_prediction(resp, [v2], "factconsolidation_sh_6k")
                        hits += int(sc.get("substring_exact_match", 0.0) >= 1.0)
                        toks.append(resp.input_len)
                        ttfts.append(t_b + resp.ttft_ms)

                    bridge_acc = 100.0 * bridge_hits / len(eval_2hop)
                    bridge_acc_per_seed.append(round(bridge_acc, 2))
                    cls_acc = 100.0 * hits / len(eval_2hop)
                    arm_accs["Wake-Sleep CLS (Merged MLP-LoRA Bridge + 1-Hop BGE-M3 StateMachine)"].append(cls_acc)
                    arm_toks["Wake-Sleep CLS (Merged MLP-LoRA Bridge + 1-Hop BGE-M3 StateMachine)"].append(
                        statistics.mean(toks)
                    )
                    arm_ttfts["Wake-Sleep CLS (Merged MLP-LoRA Bridge + 1-Hop BGE-M3 StateMachine)"].append(
                        statistics.mean(ttfts)
                    )
                    print(
                        f"[A10] seed={seed}: ParametricBridge={bridge_acc:.1f}% | "
                        f"CLS_2Hop={cls_acc:.1f}% vs 1Hop_SM={arm_accs['Retrieval + StateMachine (BAAI/bge-m3, 1-Hop, No LoRA)'][-1]:.1f}% "
                        f"vs PureRAG={arm_accs['Pure RAG (BAAI/bge-m3, top_k=3)'][-1]:.1f}% "
                        f"vs LongCtx={arm_accs['Long-Context (All 132 Facts + Conflicts)'][-1]:.1f}% "
                        f"vs LoRAOnly={arm_accs['Merged MLP-LoRA Only (No Retrieval)'][-1]:.1f}% | "
                        f"gen={post_reg.overall_accuracy*100:.2f}% drop={drop_pct:.2f}% u95={u95_pct:.2f}% pass={passed_15}",
                        flush=True,
                    )
                finally:
                    db_cls.close()
            finally:
                shadow.cleanup()
                _reload_gpu(gen.backend)

    summary = {
        arm: {
            "accuracy_pct": _mean_std(arm_accs[arm]),
            "prompt_tokens": _mean_std(arm_toks[arm]),
            "ttft_ms": _mean_std(arm_ttfts[arm]),
            "per_seed_accuracy": [round(x, 2) for x in arm_accs[arm]],
        }
        for arm in arm_names
    }
    report = {
        "experiment": "A10_parametric_bridge_2hop",
        "git_commit": get_git_commit(),
        "seeds": seeds,
        "simulated": False,
        "model": cfg.model.base_model_name_or_path,
        "precision": "bf16_merged",
        "embedder": "BAAI/bge-m3",
        "num_alias_bridges": len(bridge_specs),
        "num_online_conflict_updates": len(wake_v1) + len(wake_v2),
        "num_2hop_queries": len(eval_2hop),
        "regression_source": "evals/regression_v1.jsonl",
        "regression_eval_items": reg_items,
        "baseline_general_acc_pct": round(base_reg.overall_accuracy * 100.0, 2),
        "baseline_gsm8k_acc_pct": round(base_reg.gsm8k_accuracy * 100.0, 2),
        "baseline_mmlu_acc_pct": round(base_reg.mmlu_accuracy * 100.0, 2),
        "self_distill_anchor_sha256": sd_sha,
        "parametric_bridge_resolution_acc_per_seed": bridge_acc_per_seed,
        "bridge_adapter_regression_per_seed": bridge_reg_per_seed,
        "bridge_adapter_promoted_count": sum(1 for r in bridge_reg_per_seed if r["promoted_strict_1_5pct"]),
        "summary": summary,
    }
    out_path = out_dir / "a10_parametric_bridge_2hop.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[A10] Saved {out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local-qwen15b.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ablation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--only", nargs="*", default=["a9", "a10"])
    parser.add_argument("--reg-items", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gen = LocalHFGenerator(cfg)
    t0 = time.perf_counter()

    for step in args.only:
        if step == "a9":
            run_a9_mlp_vs_attn_lora(cfg, gen, args.seeds, args.output_dir, reg_items=args.reg_items)
        elif step == "a10":
            run_a10_parametric_bridge_2hop(cfg, gen, args.seeds, args.output_dir, reg_items=args.reg_items)

    print(f"Completed A9/A10 in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
