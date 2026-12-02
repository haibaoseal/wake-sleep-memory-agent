# Wake-Sleep Memory Agent

[![CI](https://img.shields.io/badge/CI-ruff%20%7C%20mypy%20%7C%20pytest%20%7C%20report--consistency-brightgreen.svg)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Complementary Learning Systems (Wake-Sleep) continual-learning memory engine combining a Qdrant+SQLite conflict-override state machine, gated retrieval, offline replay-mixed PEFT LoRA consolidation, and a statistical shadow-promotion gate.**

Every experimental number below is generated from committed JSON artifacts under `reports/` (see auto-generated [`docs/RESULTS.md`](docs/RESULTS.md)). Mock runs are explicitly labeled `"simulated": true` and `NOT an experimental result`.

---

## Ablation-Backed Core Findings (`Qwen2.5-0.5B-Instruct`, BF16, RTX 4080)

1. **Single-Hop Conflict Resolution (State Machine Attribution)**: On ICLR 2026 [`MemoryAgentBench`](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (`factconsolidation_sh_6k+32k`, **200 queries**), Wake-Sleep's conflict-override state machine achieves **73.50%** `substring_exact_match` vs **43.00%** for **Pure RAG** (**+30.50 pp**, TTFT `23.94 ms` vs `24.26 ms`; [`reports/mab/conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json)).
2. **Memory Source Attribution at 105-Fact Scale (A1, 3 Seeds)**: In 3-seed attribution over **105 conflict-updated facts** ([`reports/ablation/a1_memory_source.json`](reports/ablation/a1_memory_source.json)), `Retrieval + StateMachine (No LoRA)` reaches **94.29 ± 0.00%** (`225.86` tokens, `23.62 ms` TTFT) vs **46.67%** Long-Context (`3373.60` tokens, `100.11 ms` TTFT) and **0.00%** Pure RAG (`212.07` tokens). By contrast, `LoRA-only (No Retrieval)` (`r=8`, 0.5B) retains only **33.65 ± 5.82%** at 105 facts (and unmerged PEFT hooks add ~18 ms overhead: `41.99 ms` vs `23.47 ms` Pure RAG), confirming that **the verified accuracy gain comes from the retrieval-side conflict state machine, not from LoRA**.
3. **Real CoT Regression & Statistical Gate (A2 & A6, Full 500 Items, 3 Seeds)**: On the full 500-item GSM8K (CoT, `max_new_tokens=320`) + MMLU (next-token logit) regression benchmark ([`evals/regression_v1.jsonl`](evals/regression_v1.jsonl), `41.40%` baseline = `40.00%` GSM8K + `42.80%` MMLU, 0 anchor overlap):
   - **Important Negative Result (A2)**: Mixing terse short-answer anchors (`BUILTIN_ANCHOR_POOL`) actually **worsens** CoT math forgetting across 5 cycles (`5.13%` drop at `0:1` vs `15.20%` at `1:1`, `17.00%` at `1:3`, `17.73%` at `1:5`; [`reports/ablation/a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json)), proving anchor replay must contain CoT reasoning traces rather than 1-line QA.
   - **Gate Protection (A6)**: Across 9 real-GPU candidates with CoT anchor replay (including `degrading_no_replay_8ep_lr3e3` which hits `+100.00%` held-out memorization while destroying `23.0%–28.8%` of general accuracy, `McNemar p = 0.0000`), CoT anchors cut `1:3` replay forgetting more than in half (`16.4%–18.2% → 6.4%–9.2%`), and the strict `1.5%` statistical shadow gate blocks **9/9** regressing adapters from live deployment ([`reports/ablation/a6_gate_effectiveness.json`](reports/ablation/a6_gate_effectiveness.json)).
4. **Held-Out Free-Text Generalization & Retrieval (A3, A4, A5 on `v2_test`, Frozen Regex)**:
   - On the held-out 105-item bilingual test set across 7 natural conversational styles ([`evals/free_text_conflicts_v2_test.jsonl`](evals/free_text_conflicts_v2_test.jsonl), evaluated with `trajectory_logger.py` frozen prior to test creation), `no_extraction_raw_rag` scores **45.71%** vs **42.86%** frozen `regex_state_machine` and **19.05%** 0.5B JSON extraction ([`reports/ablation/a3_fact_extraction.json`](reports/ablation/a3_fact_extraction.json)) — confirming unstructured free-text extraction remains an open boundary outside templated inputs.
   - On paraphrased v2 queries (A5), multilingual `bge_m3` achieves **99.05%** R@1 / **100.00%** R@3 vs **93.33%** `hash_384`, **77.14%** `bge_small_en_v1.5`, and **64.76%** `tfidf_sublinear_384` ([`reports/ablation/a5_embedding.json`](reports/ablation/a5_embedding.json)).
5. **Honest Boundaries & Negative Results**:
   - **Multi-Hop Conflict Resolution (`factconsolidation_mh_6k+32k`, 200q)**: **5.00%** vs **2.00%** Pure RAG ([`reports/mab/conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json)).
   - **Test-Time Learning (`Banking77+Clinic150`, 200q)**: Official strict `exact_match` is **0.00%**; separate `label_normalized_exact_match` is **49.50%** vs **47.00%** Pure RAG ([`reports/mab/ttl_200q_qwen05b.json`](reports/mab/ttl_200q_qwen05b.json)).
   - **4-bit NF4 vs BF16 Precision**: 4-bit NF4 reduces peak VRAM (`6716.5` vs `8177.0 MiB`), and both short-answer SFT candidates suffer real CoT regression (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit) and are rejected by the gate ([`reports/ablation/precision_4bit_vs_bf16.json`](reports/ablation/precision_4bit_vs_bf16.json)).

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

# Runs: ruff + mypy src + pytest (158+ tests) + mock E2E smoke + report-consistency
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

# Re-run A1-A6 3-seed ablations
python -m scripts.run_ablations --config configs/local-qwen.yaml \
  --output-dir reports/ablation --seeds 42 1337 2026
```

---

## Documentation Index

- [`docs/RESULTS.md`](docs/RESULTS.md) — **Auto-generated** experimental & ablation tables (`A1–A6` + `600q` official MAB).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — CLS design rationale, why Qdrant+SQLite+LoRA over MEMIT, and control plane.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Datasets, SHA-256 provenance, statistical gate math, and threats to validity.
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Honest Done / Partial / Planned matrix with executable verification commands.
- [`docs/RESUME_CLAIMS.md`](docs/RESUME_CLAIMS.md) — Claim-to-JSON evidence map for resumes and interviews.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Phased engineering upgrade log (Phases 0–5).
