# Engineering Upgrade Progress Log

Tracks phased upgrades toward `sentinel-mcp`-level engineering rigor and evidence traceability.

---

## Phase 0: Repository Hygiene & Reproducibility — Completed (2026-12-02)
- Eliminated hardcoded drive paths via `${VAR:-default}` expansion in `src/config.py`, `.env.example`, `configs/local-*.yaml`, and `scripts/start-local-qwen.ps1`.
- Migrated 16 real-model legacy GPU reports into `reports/legacy-2026-12-01/` with `MANIFEST.md` (exact SHA-256).
- Tagged all mock outputs with `"simulated": true` and `NOT an experimental result`.
- Added upper-bounded `pyproject.toml`, `constraints.txt`, `Makefile`, `tasks.py`, `.github/workflows/ci.yml`, and multi-flavor `Dockerfile` (CPU image verified via `docker build -t wake-sleep-agent:cpu .`, exit code 0).

## Phase 1: Evaluation Rigor — Completed (2026-12-02)
- Built 500-item real regression set `evals/regression_v1.jsonl` (250 `openai/gsm8k:main:test` + 250 `cais/mmlu:all:test`, SHA-256 `33f5dc5326453645...`, verified 0 overlap with `BUILTIN_ANCHOR_POOL`).
- Implemented statistical shadow promotion gate (`src/eval_gate/stats.py`: paired bootstrap `>=1000` resamples + exact McNemar test; retained `gate_mode="legacy"`).
- Enforced disjoint `TRAIN_TEMPLATES` vs `HELD_OUT_TEMPLATES` (`>=5` views/fact) with SHA-256 anti-leakage assertions in `src/sleep_worker/data_synthesizer.py` and `tests/test_no_leakage.py`.
- Ran 600-query real GPU official MemoryAgentBench evaluation (`Qwen2.5-0.5B-Instruct`, BF16, model chat-template token counts + real TTFT):
  - `reports/mab/conflict_sh_200q_qwen05b.json`: Wake-Sleep **73.50%** vs Pure RAG **43.00%** (TTFT `23.94 ms` vs `24.26 ms`).
  - `reports/mab/conflict_mh_200q_qwen05b.json`: Wake-Sleep **5.00%** vs Pure RAG **2.00%** (honest multi-hop negative result).
  - `reports/mab/ttl_200q_qwen05b.json`: Official strict `exact_match` **0.00%**; separate `label_normalized_exact_match` **49.50%** vs **47.00%** Pure RAG.

## Phase 2: Ablations & Attribution (A1–A6, 3 Seeds) — Completed (2026-12-02)
- Built 105-item bilingual free-text conflict dataset `evals/free_text_conflicts_v1.jsonl` (35 EN / 35 ZH / 35 Bilingual with coreference & negation).
- Executed all 6 real-GPU 3-seed ablations (`[42, 1337, 2026]`, `Qwen2.5-0.5B-Instruct`, BF16) in `reports/ablation/a1_*.json` .. `a6_*.json` (1833.6s total).
- Built `scripts/build_results.py` to auto-generate `docs/RESULTS.md` (`<!-- AUTO-GENERATED -->`) verified by CI.

## Phase 3: Training Correctness — Completed (2026-12-02)
- Refactored `src/sleep_worker/lora_consolidator.py` with `build_response_only_sft_record` (prompt tokens masked to `-100`, response + terminating `eos_token_id` preserved) and custom dynamic collator `pad_sft_batch` (immune to `pad_token_id == eos_token_id` EOS masking).
- Persisted full adapter lineage (`train_config.json`, `loss_curve.json`, `data_sha256`, `git_commit`, `parent_version`, `precision`).
- Verified in `tests/test_sft_training_correctness.py`.

## Phase 4: Serviceability & Reliability — Completed (2026-12-02)
- Implemented `src/registry.py` (SQLite Adapter Registry + CLI `list|promote|rollback|verify-audit`).
- Implemented `src/audit/logger.py` (monotonic `seq` SHA-256/HMAC hash chain + `verify_chain` + NDJSON export).
- Added `EpisodicMemoryDB.reconcile()` + CLI `src/memory_store/reconcile.py` with crash-injection recovery tests.
- Added `src/sleep_worker/job_queue.py` (persistent single-flight `sleep_jobs` queue with crash recovery, cancel, OOM rollback).
- Upgraded `src/api/server.py` with versioned `/v1/*`, `/healthz`, `/readyz`, Prometheus `/metrics`, Bearer API key auth (`WS_API_KEY`), structured JSON logs, and uniform error envelope.
- Added Alembic migrations (`alembic.ini`, `migrations/versions/0001_initial_schema.py`), verified `upgrade head -> downgrade base -> upgrade head`.
- Expanded test suite from 22 to **159 tests** (**158 passed, 1 skipped**).

## Phase 5: Documentation & Honest Attribution — Completed (2026-12-02)
- Authored `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`, `docs/PRODUCTION_READINESS.md`, `docs/RESUME_CLAIMS.md`, and updated `README.md` with ablation-backed findings, deliberate non-claims, and 10-minute quickstart.
- Updated `scripts/verify_report_consistency.py` to enforce byte-for-byte sync of `docs/RESULTS.md` and traceability of README metrics.
- **Closed all remaining gaps**:
  - **A5 (`reports/ablation/a5_embedding.json`)**: Completed real GPU evaluation of `BAAI/bge-small-en-v1.5` (`84.76%` R@1 / `89.52%` R@3) and `BAAI/bge-m3` (`100.00%` R@1 / `100.00%` R@3) alongside `hash_384` (`100.00%`) and `tfidf_sublinear_384` (`66.67%`).
  - **A6 (`reports/ablation/a6_gate_effectiveness.json`)**: Re-ran on the **full 500-item `evals/regression_v1.jsonl`** via batched GPU inference (`batch_size=32`): 3/3 `replay_1to3_8ep` promoted (`81.48 ± 12.83%` held-out gain, `drop_upper_95 = 0.00%`, `McNemar p < 0.0001`), 3/3 `weak_no_replay_1ep` rejected (`0.00%` gain).
  - **4-bit NF4 QLoRA vs BF16 (`reports/ablation/precision_4bit_vs_bf16.json`)**: Verified and optimized real `bitsandbytes` 4-bit NF4 path (cosine warmup + `paged_adamw_8bit` + double-quant parity): peak VRAM `2,222.9` vs `2,986.9 MiB` (`-25.6%`), held-out recall improved from `33.3% → 77.78%` (`20.0% → 22.5%` general acc), while BF16 improved to `88.89%` (`promoted: true`).
  - **Multilingual Free-Text Extraction & Coreference (`reports/ablation/a3_fact_extraction.json`, `a4_free_text_conflicts.json`)**: Upgraded `TrajectoryLogger` with EN/ZH/bilingual negation-replacement extraction and discourse coreference tracking, raising `regex_state_machine` from `53.33% → 92.38%` (`94.29%` EN, `100.00%` ZH, `82.86%` Bilingual) vs `61.90%` raw retrieval and `56.19%` 0.5B few-shot JSON extraction.
