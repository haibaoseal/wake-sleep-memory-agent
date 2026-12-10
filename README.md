# Wake-Sleep Memory Agent

[![CI](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Complementary Learning Systems (Wake-Sleep) continual-learning memory engine combining a Qdrant+SQLite conflict-override state machine, gated retrieval with selective per-memory consolidation, offline self-distillation + base-model KL + LoRA Frobenius trust-region fine-tuning (`merge_and_unload` serving option), and a statistical shadow-promotion gate.**

> **Architectural Verdict (from A1–A8 on `Qwen2.5-0.5B-Instruct`, BF16)**: Production single-hop conflict resolution is driven by the **retrieval-side conflict-override state machine** (`73.50%` MAB SH / `94.29%` on 105 facts); offline LoRA consolidation with self-distillation + KL + L2-SP + `merge_and_unload()` controls forgetting (`0.40%` single-cycle; `3.00% → -0.07%` unconfounded 5-cycle) and eliminates PEFT serving overhead (`-44.88 ms`), yet still trails retrieval-only accuracy at 0.5B scale and is therefore retained strictly as a **gate-protected research module**.

Every experimental number below is generated from committed JSON artifacts under `reports/` (see auto-generated [`docs/RESULTS.md`](docs/RESULTS.md)). Mock runs are explicitly labeled `"simulated": true` and `NOT an experimental result`.

---

## Ablation-Backed Core Findings (`Qwen2.5-0.5B-Instruct`, BF16, RTX 4080)

1. **Single-Hop Conflict Resolution (State Machine Attribution)**: On ICLR 2026 [`MemoryAgentBench`](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (`factconsolidation_sh_6k+32k`, **200 queries**), Wake-Sleep's conflict-override state machine achieves **73.50%** (`147/200`) `substring_exact_match` vs **43.00%** (`86/200`) for **Pure RAG** (**+30.50 pp**, same-session TTFT `23.94 ms` vs `24.26 ms`; [`reports/mab/conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json)).
2. **105-Fact Attribution & Selective Consolidation Bug Fix (A1, 3 Seeds)**: Across **105 conflict-updated facts** ([`reports/ablation/a1_memory_source.json`](reports/ablation/a1_memory_source.json)), `Retrieval + StateMachine (No LoRA)` reaches **94.29 ± 0.00%** (`225.86` tokens) vs **46.67%** Long-Context (`3373.60` tokens) and **0.00%** Pure RAG, while `LoRA-only (No Retrieval)` (`r=8`, 0.5B) retains only **25.40 ± 3.85%**. Replacing blind all-memory hiding (which previously dropped online accuracy to `33.65%`) with **selective per-memory verification + Top-1 consolidated suppression** recovers `Retrieval + LoRA` to **88.89 ± 7.02%** (`91.43% / 80.95% / 94.29%`) — still **5.40 pp below retrieval-only** (`219.66` vs `225.86` tokens, only `2.7%` saved), confirming retrieval-only as the stronger 0.5B production path.
3. **Anti-Forgetting Decomposition & Plasticity Trade-off (A7 & Unconfounded A2, Full 500 Items, 3 Seeds)**: On the full 500-item GSM8K CoT (`max_new_tokens=320`) + MMLU next-token logit benchmark ([`evals/regression_v1.jsonl`](evals/regression_v1.jsonl), `41.40%` baseline, verified 0 overlap with non-test self-distilled anchors [`evals/self_distill_anchors_qwen05b.jsonl`](evals/self_distill_anchors_qwen05b.jsonl)):
   - **A7 Single-Cycle Causal Isolation** ([`reports/ablation/a7_self_distill_kl.json`](reports/ablation/a7_self_distill_kl.json)): Off-policy `external_cot_replay` worsens forgetting (**8.53 ± 3.00%** drop) relative to `no_replay_sft` (**1.40 ± 0.87%**). Combining on-policy self-distillation (`self_distill_replay`, **1.20 ± 1.04%**) with in-place `disable_adapter()` forward KL (`kl_coef=5.0`) and exact LoRA Frobenius L2-SP (`lora_l2_coef=0.5`) lowers single-cycle forgetting to **0.40 ± 0.53%** (`41.33 ± 1.01%` general acc), with held-out internalization trading down from `+55.56%` to `+40.74 ± 6.41%`.
   - **A2 Unconfounded 5-Cycle Decomposition** ([`reports/ablation/a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json)): Adding the unconfounded **`0:1_kl_l2`** control (`kl=5.0, l2=0.5`, zero anchors) separates regularization from anchor replay across 5 cycles: unregularized `0:1` drops **4.33 ± 0.12%** → regularization alone (`0:1_kl_l2`) drops **3.00 ± 1.06%** (`-1.33 pp`) → adding on-policy self-distillation anchors under identical `kl=5.0, l2=0.5` further reduces forgetting to **0.73 ± 0.61%** (`1:1`), **0.67 ± 0.31%** (`1:3`), and **-0.07 ± 0.64%** (`1:5`, `-3.07 pp` marginal replay effect). Honest plasticity trade-off: 5-cycle 4-epoch zero-retrieval internalization on 0.5B remains only **1.85%–5.56%** (`0.00%` at `0:1`/`0:1_kl_l2`).
4. **Statistical Shadow Gate & Power Analysis (A6, Full 500 Items, 3 Seeds)**: Across 9 real-GPU 8-epoch candidates ([`reports/ablation/a6_gate_effectiveness.json`](reports/ablation/a6_gate_effectiveness.json)), the strict `1.50%` paired-bootstrap upper-bound gate blocks **6/6** unregularized (`0.80%–2.40%` drop, `u95 = 3.40%–5.20%`) and high-LR degrading (`25.40%–29.20%` drop, `McNemar p = 0.0000`) candidates, and promotes **1/3** `self_distill_kl_l2` seeds (`seed=1337`: `+55.56%` gain, `0.00%` drop, `u95 = 1.40%`; the other 2 seeds have `0.20%` drop and `u95 = 2.20%`). **Power note**: at `n=500`, paired CoT half-width is `~2.0 pp`, so `1.50%` sits inside the noise floor (requiring `n >= 1500` for >80% power); at a power-matched `3.00%` cut, `3/3` regularized candidates pass vs `0/6` controls.
5. **Merged-Weight Serving (`merge_and_unload`) & Retrieval-Budgeted Composite Queries (A8, Same-Session Warm GPU, 3 Seeds)**:
   - In same-session warm-GPU measurement ([`reports/ablation/a8_merged_lora_and_budget.json`](reports/ablation/a8_merged_lora_and_budget.json)), fusing LoRA weights via `merge_and_unload()` eliminates PEFT hook latency (**`102.76 ± 6.52 ms` → `57.88 ± 1.90 ms`**, **-44.88 ms / -43.7%**, matching base-model latency while reducing single-fact prompt tokens `218.61 → 162.83`).
   - However, under a strict `top_k=1` retrieval budget on 2-fact composite queries (1 consolidated core fact + 1 fresh active fact), `Merged LoRA + Retrieval (top_k=1)` achieves **`0.00%`** Both-Facts EM (`25.00%` per-fact recall) vs **`72.22%`** Both-Facts EM (`83.33%` recall) for `Retrieval + StateMachine (top_k=3)`, confirming parametric capacity limits on 0.5B even after eliminating hook overhead.
6. **Held-Out Free-Text Generalization, Retrieval & Honest Boundaries (A3–A5 & MAB)**:
   - **Free-Text (`v2_test`, frozen regex)**: `no_extraction_raw_rag` (**45.71%**) > frozen `regex_state_machine` (**42.86%**) > 0.5B JSON extraction (**19.05%**; [`reports/ablation/a3_fact_extraction.json`](reports/ablation/a3_fact_extraction.json)). Multilingual `bge_m3` achieves **99.05%** R@1 / **100.00%** R@3 vs **93.33%** `hash_384` ([`reports/ablation/a5_embedding.json`](reports/ablation/a5_embedding.json)).
   - **Multi-Hop Conflict Resolution (`factconsolidation_mh_6k+32k`, 200q)**: **5.00%** vs **2.00%** Pure RAG ([`reports/mab/conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json)).
   - **Test-Time Learning (`Banking77+Clinic150`, 200q)**: Official strict `exact_match` is **0.00%**; separate `label_normalized_exact_match` is **49.50%** vs **47.00%** Pure RAG ([`reports/mab/ttl_200q_qwen05b.json`](reports/mab/ttl_200q_qwen05b.json)).
   - **4-bit NF4 vs BF16**: 4-bit NF4 reduces peak VRAM (`6716.5` vs `8177.0 MiB`); unregularized short-answer SFT regresses in both precisions (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit; [`reports/ablation/precision_4bit_vs_bf16.json`](reports/ablation/precision_4bit_vs_bf16.json)).

---

## Deliberate Non-Claims

- **Not claiming LoRA beats retrieval at 0.5B**: Across both unconstrained (A1) and `top_k=1` composite (A8) benchmarks on `Qwen2.5-0.5B`, retrieval-side conflict state machine remains strictly superior in accuracy.
- **Not a multi-hop reasoning engine or multi-replica SaaS**: Scoped to single-hop conflict resolution and single-node SQLite + local Qdrant deployments; see [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md).
- **Cross-session TTFT is not directly comparable**: Laptop GPU power-state variance shifts baseline TTFT across days (`23 ms` vs `61 ms`); TTFT comparisons are valid only within the same session (e.g., A8).
- **Mock numbers are never experimental evidence**: Mock outputs carry `"simulated": true` and `NOT an experimental result` and are excluded from [`docs/RESULTS.md`](docs/RESULTS.md).

---

## 10-Minute Reproducible Quickstart

### 1. Local Setup & Full CI Gate (No GPU Required)

```bash
cp .env.example .env
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,service]" -c constraints.txt

# Runs: ruff + mypy src + pytest (183 passed, 1 skipped on CPU) + mock E2E smoke + report-consistency
python tasks.py ci
```

### 2. Service Mode (FastAPI `/v1` + Probes + Prometheus `/metrics`)

```bash
# Apply SQLite migrations via Alembic
python -m alembic upgrade head

# Start API (set WS_API_KEY=... to enforce Bearer auth on /v1/*)
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8080

# Probes & Metrics
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/readyz
curl http://127.0.0.1:8080/metrics

# Adapter Registry & Audit Chain CLI
python -m src.registry list
python -m src.registry verify-audit
python -m src.memory_store.reconcile
```

### 3. Docker (CPU Verified / Optional GPU)

```bash
docker build -t wake-sleep-agent:cpu .
docker run -p 8080:8080 wake-sleep-agent:cpu

# GPU flavor (requires NVIDIA Container Toolkit)
docker build --build-arg FLAVOR=gpu -t wake-sleep-agent:gpu .
```

### 4. Reproducing Real-GPU Experiments (RTX 4080 12GB)

```bash
# Regenerate auto-generated docs/RESULTS.md from reports/
python -m scripts.build_results

# Re-run 200-query official MemoryAgentBench evaluation
python -m scripts.run_phase1_mab --config configs/local-qwen.yaml \
  --parquet $WS_HOME/bench/Conflict_Resolution-00000-of-00001.parquet \
  --sub-datasets factconsolidation_sh_6k factconsolidation_sh_32k \
  --queries-per-sub 100 --output reports/mab/conflict_sh_200q_qwen05b.json

# Re-run A1-A8 3-seed ablations (full 500-item regression set)
python -m scripts.run_ablations --config configs/local-qwen.yaml \
  --output-dir reports/ablation --seeds 42 1337 2026 --reg-items 500
```

---

## Documentation Index

- [`docs/RESULTS.md`](docs/RESULTS.md) — **Auto-generated** experimental & ablation tables (`A1–A8` + `600q` official MAB).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — CLS design rationale, why Qdrant+SQLite+LoRA over MEMIT, and control plane.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Datasets, SHA-256 provenance, statistical power analysis, and threats to validity.
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Honest Done / Partial / Planned matrix with executable verification commands.
- [`docs/RESUME_CLAIMS.md`](docs/RESUME_CLAIMS.md) — Claim-to-JSON evidence map for resumes and interviews.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Phased engineering upgrade log (Phases 0–7).
