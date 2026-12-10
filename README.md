# Wake-Sleep Memory Agent

[![CI](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Complementary Learning Systems (Wake-Sleep) continual-learning memory engine combining a Qdrant+SQLite conflict-override state machine, gated retrieval with selective per-memory consolidation, offline self-distillation + base-model KL + LoRA Frobenius trust-region fine-tuning, and a strict statistical shadow-promotion gate.**

Every experimental number below is generated from committed JSON artifacts under `reports/` (see auto-generated [`docs/RESULTS.md`](docs/RESULTS.md)). Mock runs are explicitly labeled `"simulated": true` and `NOT an experimental result`.

---

## Ablation-Backed Core Findings (`Qwen2.5-0.5B-Instruct`, BF16, RTX 4080)

1. **Single-Hop Conflict Resolution (State Machine Attribution)**: On ICLR 2026 [`MemoryAgentBench`](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (`factconsolidation_sh_6k+32k`, **200 queries**), Wake-Sleep's conflict-override state machine achieves **73.50%** (`147/200`) `substring_exact_match` vs **43.00%** (`86/200`) for **Pure RAG** (**+30.50 pp**, TTFT `23.94 ms` vs `24.26 ms`; [`reports/mab/conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json)).
2. **105-Fact Attribution & Selective Verified Consolidation (A1, 3 Seeds)**: Across **105 conflict-updated facts** ([`reports/ablation/a1_memory_source.json`](reports/ablation/a1_memory_source.json)), `Retrieval + StateMachine (No LoRA)` reaches **94.29 ± 0.00%** (`225.86` tokens) vs **46.67%** Long-Context (`3373.60` tokens) and **0.00%** Pure RAG, while `LoRA-only (No Retrieval)` (`r=8`, 0.5B) retains only **25.40 ± 3.85%**. Replacing blind all-memory consolidation (which previously crashed full-system accuracy to `33.65%`) with **selective per-memory zero-retrieval verification + Top-1 consolidated retrieval suppression** recovers full `Retrieval + LoRA (Full Wake-Sleep)` accuracy to **88.89 ± 7.02%** (`91.43% / 80.95% / 94.29%`, **+55.24 pp recovery**) while trimming prompt tokens below Retrieval-only (**`219.66 ± 6.35`** vs `225.86`; `6 / 20 / 2` verified facts slimmed per seed).
3. **Self-Distillation + In-Place Base-Model KL + Frobenius Trust Region (A7 & A2, Full 500 Items, 3 Seeds)**: On the full 500-item GSM8K CoT (`max_new_tokens=320`) + MMLU next-token logit benchmark ([`evals/regression_v1.jsonl`](evals/regression_v1.jsonl), `41.40%` baseline, verified 0 overlap with non-test on-policy self-distilled anchors [`evals/self_distill_anchors_qwen05b.jsonl`](evals/self_distill_anchors_qwen05b.jsonl)):
   - **A7 Causal Isolation** ([`reports/ablation/a7_self_distill_kl.json`](reports/ablation/a7_self_distill_kl.json)): Off-policy `external_cot_replay` worsens forgetting (**8.53 ± 3.00%** drop, `0/3` promoted) relative to `no_replay_sft` (**1.40 ± 0.87%** drop, `0/3`). Switching to on-policy `self_distill_replay` cuts forgetting to **1.20 ± 1.04%** (`0/3`), and adding in-place `disable_adapter()` forward KL (`kl_coef=5.0`) + exact LoRA Frobenius trust-region regularization (`lora_l2_coef=0.5`, L2-SP) drives forgetting to **0.40 ± 0.53%** (`41.33 ± 1.01%` general acc) — the **only** arm that passes the unchanged strict `1.50%` statistical gate (`1/3` promoted, `drop_upper_95 = 1.00%`).
   - **A2 5-Cycle Replay Scaling** ([`reports/ablation/a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json)): Under the unified self-distilled + KL + L2-SP regime, 5-cycle forgetting decreases strictly monotonically from **4.33 ± 0.12%** (`0:1`, `37.07%` final acc) → **0.73 ± 0.61%** (`1:1`, `40.67%`) → **0.67 ± 0.31%** (`1:3`, `40.73%`) → **-0.07 ± 0.64%** (`1:5`, `41.47%`). At 4 epochs/cycle on 0.5B, 5-cycle zero-retrieval retention remains low (`1.85%–5.56%`), motivating selective consolidation for uninternalized facts.
4. **Closed-Loop Statistical Shadow Gate (A6, Full 500 Items, 3 Seeds)**: Across 9 real-GPU 8-epoch candidates under the unchanged `1.50%` paired-bootstrap upper-bound gate ([`reports/ablation/a6_gate_effectiveness.json`](reports/ablation/a6_gate_effectiveness.json)), the gate **promotes** safe `self_distill_kl_l2_1to3_8ep` (`seed=1337`: `+55.56%` held-out gain, `42.20%` general acc, `0.00%` drop, `drop_upper_95 = 1.40% < 1.50%`), conservatively blocks borderline `0.20%`-drop seeds (`drop_upper_95 = 2.20%`), and rejects **6/6** unregularized `no_replay` (`0.80%–2.40%` drop) and high-LR degrading (`25.40%–29.20%` drop, `McNemar p = 0.0000`) candidates (`Accepted: 1/9`, `Rejected: 8/9`).
5. **Held-Out Free-Text Generalization & Retrieval (A3, A4, A5 on `v2_test`, Frozen Regex)**:
   - On the held-out 105-item bilingual test set across 7 natural conversational styles ([`evals/free_text_conflicts_v2_test.jsonl`](evals/free_text_conflicts_v2_test.jsonl), evaluated with `trajectory_logger.py` frozen prior to test creation), `no_extraction_raw_rag` scores **45.71%** vs **42.86%** frozen `regex_state_machine` and **19.05%** 0.5B JSON extraction ([`reports/ablation/a3_fact_extraction.json`](reports/ablation/a3_fact_extraction.json)).
   - On paraphrased v2 queries (A5), multilingual `bge_m3` achieves **99.05%** R@1 / **100.00%** R@3 vs **93.33%** `hash_384`, **77.14%** `bge_small_en_v1.5`, and **64.76%** `tfidf_sublinear_384` ([`reports/ablation/a5_embedding.json`](reports/ablation/a5_embedding.json)).
6. **Honest Boundaries & Negative Results**:
   - **Multi-Hop Conflict Resolution (`factconsolidation_mh_6k+32k`, 200q)**: **5.00%** vs **2.00%** Pure RAG ([`reports/mab/conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json)).
   - **Test-Time Learning (`Banking77+Clinic150`, 200q)**: Official strict `exact_match` is **0.00%**; separate `label_normalized_exact_match` is **49.50%** vs **47.00%** Pure RAG ([`reports/mab/ttl_200q_qwen05b.json`](reports/mab/ttl_200q_qwen05b.json)).
   - **Unmerged PEFT Latency & 4-bit Precision**: Unmerged PEFT hooks add inference overhead in A1 (`106.05 ms` vs `63.99 ms` TTFT); 4-bit NF4 reduces peak VRAM (`6716.5` vs `8177.0 MiB`) while unregularized short-answer SFT suffers real CoT regression (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit; [`reports/ablation/precision_4bit_vs_bf16.json`](reports/ablation/precision_4bit_vs_bf16.json)).

---

## Deliberate Non-Claims

- **Not a multi-hop reasoning engine**: Single-step vector retrieval + flat `entity_key` state machine is validated for single-hop conflict resolution, not multi-hop entity chaining.
- **Not a multi-replica SaaS**: SQLite + local Qdrant + single-flight `SleepJobQueue` are designed for single-node deployments; see [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md).
- **Mock numbers are never experimental evidence**: Mock outputs carry `"simulated": true` and `NOT an experimental result` and are excluded from [`docs/RESULTS.md`](docs/RESULTS.md).

---

## 10-Minute Reproducible Quickstart

### 1. Local Setup & Full CI Gate (No GPU Required)

```bash
cp .env.example .env
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,service]" -c constraints.txt

# Runs: ruff + mypy src + pytest (182 passed, 1 skipped on CPU) + mock E2E smoke + report-consistency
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

# Re-run A1-A7 3-seed ablations (full 500-item regression set)
python -m scripts.run_ablations --config configs/local-qwen.yaml \
  --output-dir reports/ablation --seeds 42 1337 2026 --reg-items 500
```

---

## Documentation Index

- [`docs/RESULTS.md`](docs/RESULTS.md) — **Auto-generated** experimental & ablation tables (`A1–A7` + `600q` official MAB).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — CLS design rationale, why Qdrant+SQLite+LoRA over MEMIT, and control plane.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Datasets, SHA-256 provenance, statistical gate math, and threats to validity.
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Honest Done / Partial / Planned matrix with executable verification commands.
- [`docs/RESUME_CLAIMS.md`](docs/RESUME_CLAIMS.md) — Claim-to-JSON evidence map for resumes and interviews.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Phased engineering upgrade log (Phases 0–6).
