# Wake-Sleep Memory Agent

[![CI](https://img.shields.io/badge/CI-ruff%20%7C%20mypy%20%7C%20pytest%20%7C%20report--consistency-brightgreen.svg)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Complementary Learning Systems (Wake-Sleep) continual-learning memory engine combining a Qdrant+SQLite conflict-override state machine, gated retrieval, offline replay-mixed PEFT LoRA consolidation, and a statistical shadow-promotion gate.**

Every experimental number below is generated from committed JSON artifacts under `reports/` (see auto-generated [`docs/RESULTS.md`](docs/RESULTS.md)). Mock runs are explicitly labeled `"simulated": true` and `NOT an experimental result`.

---

## Ablation-Backed Core Findings (`Qwen2.5-0.5B-Instruct`, BF16, RTX 4080)

1. **Single-Hop Conflict Resolution (State Machine Attribution)**: On ICLR 2026 [`MemoryAgentBench`](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (`factconsolidation_sh_6k+32k`, **200 queries**), Wake-Sleep's conflict-override state machine achieves **73.50%** `substring_exact_match` vs **43.00%** for **Pure RAG** (**+30.50 pp**, TTFT `23.94 ms` vs `24.26 ms`; [`reports/mab/conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json)).
2. **Memory Source Attribution (A1, 3 Seeds)**: In controlled 3-seed attribution ([`reports/ablation/a1_memory_source.json`](reports/ablation/a1_memory_source.json)), `Retrieval + StateMachine` reaches **83.33 ± 0.00%** vs **0.00%** Pure RAG and **33.33%** Long-Context; `LoRA-only (No Retrieval)` retains **77.78 ± 9.62%** while reducing prompt tokens by **21.0% vs Pure RAG** (`161.3` vs `204.3`) and **50.4% vs Long-Context** (`325.3`). *Honest latency note*: unmerged PEFT adapter hooks add ~18 ms overhead on 0.5B (`42.11 ms` vs `23.61 ms` Pure RAG); merging adapters or fused vLLM LoRA kernels is required for TTFT speedup.
3. **Anchor Replay & Anti-Leakage Gate (A2 & A6, 3 Seeds)**: On our 500-item real GSM8K+MMLU regression set ([`evals/regression_v1.jsonl`](evals/regression_v1.jsonl), 0 anchor overlap), `1:3` replay outperforms `0:1` by **+5.84 pp** on general accuracy across 5 cycles (`24.17%` vs `18.33%`; [`reports/ablation/a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json)). Under the full 500-item statistical paired-bootstrap gate (A6), 3/3 `1:3` replay candidates are promoted (**81.48 ± 12.83%** held-out gain, `drop_upper_95 = 0.00%`, `McNemar p < 0.0001`) while 3/3 zero-gain candidates are rejected (**0.00%**; [`reports/ablation/a6_gate_effectiveness.json`](reports/ablation/a6_gate_effectiveness.json)).
4. **Free-Text Bilingual Conflicts & Precision Trade-offs (A3, A4, 4-bit QLoRA)**:
   - **Free-Text Bilingual Conflicts (A3 & A4, 105 items)**: With multilingual update/negation extraction and discourse coreference tracking, `regex_state_machine` reaches **92.38%** overall (**94.29%** EN, **100.00%** ZH, **82.86%** Bilingual) vs **61.90%** raw retrieval and **56.19%** 0.5B few-shot JSON extraction ([`reports/ablation/a3_fact_extraction.json`](reports/ablation/a3_fact_extraction.json)).
   - **4-bit NF4 QLoRA vs BF16**: With cosine warmup + `paged_adamw_8bit` + double-quant parity, `4bit_nf4` cuts peak VRAM by **25.6%** (`2222.9` vs `2986.9 MiB`) and reaches **77.78%** held-out recall (`20.0% → 22.5%` general acc), while `bf16` reaches **88.89%** (`promoted: true`; [`reports/ablation/precision_4bit_vs_bf16.json`](reports/ablation/precision_4bit_vs_bf16.json)).
5. **Honest Boundaries & Negative Results**:
   - **Multi-Hop Conflict Resolution (`factconsolidation_mh_6k+32k`, 200q)**: **5.00%** vs **2.00%** Pure RAG ([`reports/mab/conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json)) — flat entity-key retrieval does not solve multi-hop chains on 0.5B.
   - **Test-Time Learning (`Banking77+Clinic150`, 200q)**: Official strict `exact_match` is **0.00%** (due to `label:` prefix); separate `label_normalized_exact_match` is **49.50%** vs **47.00%** Pure RAG ([`reports/mab/ttl_200q_qwen05b.json`](reports/mab/ttl_200q_qwen05b.json)).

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
