# Wake-Sleep Memory Agent

[![CI](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Complementary Learning Systems (Wake-Sleep) continual-learning memory engine combining an Active-Graph Qdrant+SQLite conflict-override state machine, gated retrieval with selective per-memory consolidation, layer-targeted upper-mid MLP LoRA consolidation (on-policy self-distillation + base-model KL + LoRA Frobenius L2-SP + `merge_and_unload()` serving), and a statistical shadow-promotion gate.**

> **Architectural Verdict (from `A1–A10` + `1,000q` Official `MemoryAgentBench` across `Qwen2.5-0.5B` & `1.5B`, BF16)**:
> 1. **Surpassing Pure RAG on Multi-Hop & Single-Hop Conflict Resolution**: Adding general English SPO parsing + `ACTIVE`-only 4-hop graph expansion to the retrieval state machine jumps untouched ICLR 2026 `MemoryAgentBench` Multi-Hop from **`2.00%` → `50.50%`** on 0.5B (**`+48.50 pp`, 25.3× Pure RAG**) and **`3.50%` → `50.00%`** on 1.5B (**`+46.50 pp`, 14.3× Pure RAG**), while Single-Hop reaches **`83.00%`** vs **`42.50%`** Pure RAG on 1.5B (**`+40.50 pp`**) and **`73.50%`** vs **`43.00%`** on 0.5B — all at **faster same-session TTFT** than Pure RAG.
> 2. **Where Wake-Sleep CLS Genuinely Beats Both Retrieval-Only and LoRA-Only (`A9–A10` on `Qwen2.5-1.5B`)**: On single-hop retrieval-available facts, the retrieval state machine remains strongest (`100.00%` vs `84.26%` zero-retrieval upper-mid MLP LoRA, though LoRA cuts prompt tokens by `-77.6%`). On **2-hop continual learning** where Hop-1 aliases are consolidated during Sleep and 120 `v1 → v2` conflict updates arrive online during Wake (`BAAI/bge-m3`, zero alias DB rows, zero oracle), **Wake-Sleep CLS achieves `100.00 ± 0.00%`** vs **`8.33%`** Pure RAG, **`47.22%`** 1-Hop StateMachine, **`0.00%`** LoRA-only, and **`80.56%`** 2-Hop Active-Graph StateMachine — with only **`0.40%`** mean 500-item forgetting (`McNemar p >= 0.70`, `1/3` passing the strict `1.50%` gate). At 0.5B scale (`A1`, `A8`), parametric capacity remains too small to beat retrieval-only, so single-hop production serving stays retrieval-first and LoRA consolidation remains gate-protected.

Every experimental number below is generated from committed JSON artifacts under `reports/` (see auto-generated [`docs/RESULTS.md`](docs/RESULTS.md)). Mock runs are explicitly labeled `"simulated": true` and `NOT an experimental result`.

---

## Ablation-Backed Core Findings (`Qwen2.5-0.5B` & `1.5B-Instruct`, BF16, RTX 4080)

1. **Official `MemoryAgentBench` Multi-Hop & Single-Hop Breakthrough (`1,000q`, Untouched Scorer)**:
   - **Multi-Hop Conflict Resolution (`factconsolidation_mh_6k+32k`, 200q each)**: General SPO predicate parsing + subject-first indexing + 4-hop `ACTIVE`-only Active-Graph traversal lifts Wake-Sleep to **50.50%** (`101/200`, `44.77 ms` TTFT) vs **2.00%** (`4/200`, `60.84 ms`) Pure RAG on `Qwen2.5-0.5B` (**+48.50 pp**, 25.3×; [`reports/mab/conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json)), and **50.00%** (`100/200`, `51.67 ms`) vs **3.50%** (`7/200`, `78.52 ms`) Pure RAG on `Qwen2.5-1.5B` (**+46.50 pp**, 14.3×; [`reports/mab/conflict_mh_200q_qwen15b.json`](reports/mab/conflict_mh_200q_qwen15b.json)).
   - **Single-Hop Conflict Resolution (`factconsolidation_sh_6k+32k`, 200q each)**: **83.00%** (`166/200`, `67.30 ms`) vs **42.50%** (`85/200`, `74.46 ms`) Pure RAG on `Qwen2.5-1.5B` (**+40.50 pp**; [`reports/mab/conflict_sh_200q_qwen15b.json`](reports/mab/conflict_sh_200q_qwen15b.json)), and **73.50%** (`147/200`, `23.94 ms`) vs **43.00%** (`86/200`, `24.26 ms`) Pure RAG on `Qwen2.5-0.5B` (**+30.50 pp**; [`reports/mab/conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json)).
2. **True Wake-Sleep CLS Synergy Beyond RAG (`A10`, `Qwen2.5-1.5B`, `BAAI/bge-m3`, 3 Seeds + Full 500-Item Gate)**:
   - On 36 held-out 2-hop queries over **12 Sleep-consolidated bridges + 120 streaming online `v1 → v2` conflict updates** ([`reports/ablation/a10_parametric_bridge_2hop.json`](reports/ablation/a10_parametric_bridge_2hop.json), zero alias entries in episodic DB, zero oracle): **Wake-Sleep CLS (Merged MLP-LoRA Bridge + 1-Hop `bge-m3` StateMachine)** achieves **100.00 ± 0.00%** (`100%/100%/100%` parametric bridge resolution) vs **2.78%** Long-Context (`2098.3` tok), **8.33%** Pure RAG (`bge-m3`), **47.22%** 1-Hop StateMachine, **0.00%** Merged MLP-LoRA Only, and **80.56%** 2-Hop Active-Graph StateMachine (`+19.44 pp` over 2-hop symbolic retrieval, trading `136.55 ms` 2-pass TTFT vs `66.08 ms`).
   - Across all 3 seeds on the full 500-item regression set (`61.00%` 1.5B baseline), the bridge adapter shows only **0.40%** mean drop (`McNemar p >= 0.70` on all 3 seeds; `seed=42` achieves `61.60%`, `0.00%` drop, `u95 = 1.00% < 1.50%`, promoted `1/3`).
3. **Upper-Mid MLP LoRA (`layers 14..27`) Pareto-Dominance (`A9`, `Qwen2.5-1.5B`, Merged Serving, 3 Seeds + 500-Item Gate)**:
   - Comparing Attention vs. MLP key-value targeting (`Geva et al. / ROME`) with `merge_and_unload()` ([`reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json`](reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json)): **`mlp_upper14_r16_merged` (layers 14..27)** reaches **84.26 ± 5.78%** zero-retrieval held-out accuracy (`16.50` prompt tokens, **-77.6%** vs `73.64` retrieval tokens) with the lowest 500-item forgetting (**0.60 ± 0.20%**, `u95 = 2.13 ± 0.23%`, `McNemar p >= 0.54`), Pareto-dominating both `attn_qvko_r16_merged` (**76.85 ± 3.21%**, `1.07%` drop, TTFT `109.46 → 63.66 ms`) and full-depth `mlp_all_r16_merged` (**75.93 ± 5.79%**, `0.93%` drop, TTFT `105.22 → 64.48 ms`). Honest boundary: single-hop `Retrieval + StateMachine` still scores **100.00%**, and `0/3` pass the strict `1.50%` gate at `n=500` due to the `~1.9 pp` paired-bootstrap noise floor (`3/3` `mlp_upper14` pass at power-matched `3.00%`).
4. **0.5B Memory Source Attribution & Selective Consolidation Fix (`A1`, 3 Seeds)**:
   - Across **105 conflict-updated facts** ([`reports/ablation/a1_memory_source.json`](reports/ablation/a1_memory_source.json)), `Retrieval + StateMachine (No LoRA)` reaches **94.29 ± 0.00%** (`225.86` tokens) vs **46.67%** Long-Context (`3373.60` tokens) and **0.00%** Pure RAG, while 0.5B `LoRA-only (No Retrieval)` (`r=8`) retains only **25.40 ± 3.85%**. Replacing blind all-memory hiding (`33.65%`) with **selective per-memory verification + Top-1 suppression** recovers `Retrieval + LoRA` to **88.89 ± 7.02%** (`-5.40 pp` vs retrieval-only).
5. **Anti-Forgetting Decomposition & Plasticity Trade-off (`A7` & Unconfounded `A2`, 0.5B, Full 500 Items, 3 Seeds)**:
   - On [`evals/regression_v1.jsonl`](evals/regression_v1.jsonl) (`41.40%` 0.5B baseline, verified 0 overlap with non-test self-distilled anchors [`evals/self_distill_anchors_qwen05b.jsonl`](evals/self_distill_anchors_qwen05b.jsonl) & [`evals/self_distill_anchors_qwen15b.jsonl`](evals/self_distill_anchors_qwen15b.jsonl)):
   - **A7 Single-Cycle Causal Isolation** ([`reports/ablation/a7_self_distill_kl.json`](reports/ablation/a7_self_distill_kl.json)): Off-policy `external_cot_replay` worsens forgetting (**8.53 ± 3.00%** drop) vs `no_replay_sft` (**1.40 ± 0.87%**). Adopting and combining on-policy self-distillation (`self_distill_replay`, **1.20 ± 1.04%**) with in-place `disable_adapter()` forward KL (`kl_coef=5.0`) and exact LoRA Frobenius L2-SP (`lora_l2_coef=0.5`) lowers single-cycle forgetting to **0.40 ± 0.53%** (`41.33 ± 1.01%` general acc), with held-out internalization trading down from `+55.56%` to `+40.74 ± 6.41%`.
   - **A2 Unconfounded 5-Cycle Decomposition** ([`reports/ablation/a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json)): Unconfounded **`0:1_kl_l2`** (`kl=5.0, l2=0.5`, zero anchors) separates regularization (`4.33 ± 0.12%` → **3.00 ± 1.06%**, `-1.33 pp`) from on-policy self-distillation replay (**0.73 ± 0.61%** at `1:1`, **0.67 ± 0.31%** at `1:3`, **-0.07 ± 0.64%** at `1:5`, `-3.07 pp` marginal replay gain), while honestly noting low 5-cycle 0.5B internalization (**1.85%–5.56%**).
6. **Statistical Shadow Gate, Merged Serving & Honest Boundaries (`A3–A6`, `A8`, `TTL`, `4-bit`)**:
   - **A6 Shadow Gate (Full 500 Items, 3 Seeds)** ([`reports/ablation/a6_gate_effectiveness.json`](reports/ablation/a6_gate_effectiveness.json)): Strict `1.50%` paired-bootstrap gate blocks **6/6** unregularized (`0.80%–2.40%` drop) and high-LR degrading (`25.40%–29.20%` drop, `McNemar p = 0.0000`) candidates, and passes **1/3** regularized seeds (`seed=1337`: `0.00%` drop, `u95 = 1.40%`; `3/3` vs `0/6` at power-matched `3.00%`).
   - **A8 Merged Serving & 0.5B Budgeted Composite Queries** ([`reports/ablation/a8_merged_lora_and_budget.json`](reports/ablation/a8_merged_lora_and_budget.json)): Same-session `merge_and_unload()` eliminates PEFT hook latency (**`102.76 ± 6.52 ms` → `57.88 ± 1.90 ms`**, **-44.88 ms / -43.7%**), while 0.5B `Merged LoRA + Retrieval (top_k=1)` still scores `0.00%` Both-EM vs `72.22%` for `Retrieval+SM (top_k=3)`.
   - **Free-Text (`v2_test`, frozen regex)** ([`reports/ablation/a3_fact_extraction.json`](reports/ablation/a3_fact_extraction.json), [`reports/ablation/a5_embedding.json`](reports/ablation/a5_embedding.json)): `no_extraction_raw_rag` (**45.71%**) > frozen `regex_state_machine` (**42.86%**) > 0.5B JSON extraction (**19.05%**); multilingual `bge_m3` hits **99.05%** R@1 / **100.00%** R@3 vs **93.33%** `hash_384`.
   - **Test-Time Learning (`Banking77+Clinic150`, 200q)** ([`reports/mab/ttl_200q_qwen05b.json`](reports/mab/ttl_200q_qwen05b.json)): Official strict `exact_match` is **0.00%**; separate `label_normalized_exact_match` is **49.50%** vs **47.00%** Pure RAG.
   - **4-bit NF4 vs BF16** ([`reports/ablation/precision_4bit_vs_bf16.json`](reports/ablation/precision_4bit_vs_bf16.json)): 4-bit NF4 cuts peak VRAM (`6716.5` vs `8177.0 MiB`); unregularized short-answer SFT regresses in both precisions (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit).

---

## Deliberate Non-Claims

- **Not claiming LoRA beats retrieval on single-hop facts**: On both 0.5B (`A1`, `A8`) and 1.5B (`A9`), retrieval-side conflict state machine remains strictly higher accuracy on single-hop retrieval-available facts (`100.00%` vs `84.26%` on 1.5B; `94.29%` vs `88.89%` on 0.5B). Wake-Sleep CLS beats retrieval-only specifically in **2-hop continual learning** where consolidated bridges meet streaming updates (`A10`: `100.00%` vs `47.22%` 1-Hop SM / `80.56%` 2-Hop SM).
- **Not a general open-domain unstructured parser or multi-replica SaaS**: Active-Graph multi-hop (`50.50%` / `50.00%`) relies on structured SPO fact clauses and still fails on unstructured free-text styles (`A3`: `42.86%` vs `45.71%` raw RAG); storage is scoped to single-node SQLite + local Qdrant (see [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md)).
- **Cross-session TTFT is not directly comparable**: Laptop GPU power-state variance shifts baseline TTFT across days (`23 ms` vs `61 ms`); TTFT comparisons are valid only within the same session (e.g., `A8`, `A9`, `A10`, and single-run MAB JSONs).
- **Mock numbers are never experimental evidence**: Mock outputs carry `"simulated": true` and `NOT an experimental result` and are excluded from [`docs/RESULTS.md`](docs/RESULTS.md).

---

## 10-Minute Reproducible Quickstart

### 1. Local Setup & Full CI Gate (No GPU Required)

```bash
cp .env.example .env
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,service]" -c constraints.txt

# Runs: ruff + mypy src + pytest (184 passed, 1 skipped on CPU) + mock E2E smoke + report-consistency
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

# Re-run 200-query official MemoryAgentBench Multi-Hop (Active-Graph, 0.5B or 1.5B)
python -m scripts.run_phase1_mab --config configs/local-qwen15b.yaml \
  --parquet $WS_HOME/bench/Conflict_Resolution-00000-of-00001.parquet \
  --sub-datasets factconsolidation_mh_6k factconsolidation_mh_32k \
  --queries-per-sub 100 --max-graph-hops 4 --output reports/mab/conflict_mh_200q_qwen15b.json

# Re-run A1-A8 3-seed ablations (0.5B) and A9-A10 beyond-RAG ablations (1.5B)
python -m scripts.run_ablations --config configs/local-qwen.yaml \
  --output-dir reports/ablation --seeds 42 1337 2026 --reg-items 500
python -m scripts.run_beyond_rag --config configs/local-qwen15b.yaml \
  --output-dir reports/ablation --seeds 42 1337 2026 --reg-items 500
```

---

## Documentation Index

- [`docs/RESULTS.md`](docs/RESULTS.md) — **Auto-generated** experimental & ablation tables (`A1–A10` + `1,000q` official MAB across 0.5B & 1.5B).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — CLS design rationale, why Qdrant+SQLite+LoRA over MEMIT, and control plane.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Datasets, SHA-256 provenance, statistical power analysis, and threats to validity.
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Honest Done / Partial / Planned matrix with executable verification commands.
- [`docs/RESUME_CLAIMS.md`](docs/RESUME_CLAIMS.md) — Claim-to-JSON evidence map for resumes and interviews.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Phased engineering upgrade log (Phases 0–8).
