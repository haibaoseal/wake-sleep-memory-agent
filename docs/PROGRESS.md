# Engineering and experiment log

This log records implementation changes and measurements at the time of each run. Later experiments may supersede earlier results. See [the evidence map](EVIDENCE_MAP.md) for the current artifacts.

---

## Phase 0: Repository Hygiene & Reproducibility — Completed (2026-12-02)
- Eliminated hardcoded drive paths via `${VAR:-default}` expansion in `src/config.py`, `.env.example`, `configs/local-*.yaml`, and `scripts/start-local-qwen.ps1`.
- Migrated 16 real-model legacy GPU reports into `reports/legacy-2026-12-01/` with `MANIFEST.md` (exact SHA-256).
- Tagged all mock outputs with `"simulated": true` and `NOT an experimental result`.
- Added upper-bounded `pyproject.toml`, `constraints.txt`, `Makefile`, `tasks.py`, `.github/workflows/ci.yml`, and multi-flavor `Dockerfile` (CPU image verified via `docker build -t wake-sleep-agent:cpu .`, exit code 0).

## Phase 1: Evaluation protocol — Completed (2026-12-02)
- Built 500-item real regression set `evals/regression_v1.jsonl` (250 `openai/gsm8k:main:test` + 250 `cais/mmlu:all:test`, SHA-256 `33f5dc5326453645...`, verified 0 overlap with `BUILTIN_ANCHOR_POOL`).
- Implemented statistical shadow promotion gate (`src/eval_gate/stats.py`: paired bootstrap `>=1000` resamples + exact McNemar test; retained `gate_mode="legacy"`).
- Enforced disjoint `TRAIN_TEMPLATES` vs `HELD_OUT_TEMPLATES` (`>=5` views/fact) with SHA-256 anti-leakage assertions in `src/sleep_worker/data_synthesizer.py` and `tests/test_no_leakage.py`.
- Ran 600-query real GPU official MemoryAgentBench evaluation (`Qwen2.5-0.5B-Instruct`, BF16, model chat-template token counts + real TTFT):
  - `reports/mab/conflict_sh_200q_qwen05b.json`: Wake-Sleep **73.50%** vs Pure RAG **43.00%** (TTFT `23.94 ms` vs `24.26 ms`).
  - `reports/mab/conflict_mh_200q_qwen05b.json`: Wake-Sleep **5.00%** vs Pure RAG **2.00%** (initial multi-hop baseline before graph expansion).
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

## Phase 5: Experiment documentation and traceability — Completed (2026-12-02)
- Documented the architecture, evaluation protocol and deployment limits. The [evidence map](EVIDENCE_MAP.md) connects the results to their inputs.
- Updated `scripts/verify_report_consistency.py` to enforce byte-for-byte sync of `docs/RESULTS.md` and traceability of README metrics.
- **Additional experiments and protocol revisions**:
  - **A5 (`reports/ablation/a5_embedding.json`)**: Completed real GPU evaluation of `BAAI/bge-small-en-v1.5` (`84.76%` R@1 / `89.52%` R@3) and `BAAI/bge-m3` (`100.00%` R@1 / `100.00%` R@3) alongside `hash_384` (`100.00%`) and `tfidf_sublinear_384` (`66.67%`).
  - **A6 (`reports/ablation/a6_gate_effectiveness.json`)**: Re-ran on the **full 500-item `evals/regression_v1.jsonl`** via batched GPU inference (`batch_size=32`): 3/3 `replay_1to3_8ep` promoted (`81.48 ± 12.83%` held-out gain, `drop_upper_95 = 0.00%`, `McNemar p < 0.0001`), 3/3 `weak_no_replay_1ep` rejected (`0.00%` gain).
  - **Evaluation protocol corrections (commits `09fcb51`, `eaa5564`)**:
    - **Regression Eval Fix**: Restored GSM8K step-by-step CoT (`max_new_tokens=320`) + MMLU next-token logit scoring (`41.40%` baseline = `40.00%` GSM8K + `42.80%` MMLU on full 500 items).
    - **A1 Expanded to 105 Facts**: `Retrieval + StateMachine` reaches `94.29%` vs `46.67%` Long-Context and `0.00%` Pure RAG, while `LoRA-only (r=8)` drops to `33.65 ± 5.82%` (the earlier six-fact run measured `77.8%`).
    - **A2 Full 500-Item Negative Result**: Terse short-answer anchor replay worsens CoT math forgetting (`5.13%` at `0:1` → `17.00%` at `1:3`, `17.73%` at `1:5`). This motivated a separate comparison with CoT anchors.
    - **A6 Full 500-Item Gate Validation**: Statistical gate blocks 9/9 regressing adapters including high-LR `degrading_no_replay_8ep_lr3e3` (`+100%` memorization, `-26.6%` to `-28.8%` general drop, `McNemar p = 0.0000`).
    - **Held-Out Free-Text Test Set (`v2_test`, frozen regex SHA-256 `baa449d8...`)**: Reclassified `v1` as dev; on unseen 7-style `v2_test`, frozen regex (`42.86%`) trails raw RAG (`45.71%`), while `bge_m3` (`99.05%` R@1) had higher recall than `hash_384` (`93.33%` R@1).

## Phase 6: Continual learning & Selective Consolidation — Completed (2026-12-10)
- **Self-Distillation Anchor Corpus (`evals/self_distill_anchors_qwen05b.jsonl`, SHA-256 `92bc086580e7...`)**: Generated 128 on-policy anchors from frozen `Qwen2.5-0.5B-Instruct` on non-test splits (`openai/gsm8k:main:train` + `cais/mmlu:all:validation`); verified 0 overlap with `evals/regression_v1.jsonl` in `tests/test_no_leakage.py`.
- **In-Place Base-Model Forward KL + Exact LoRA Frobenius Trust Region (`src/sleep_worker/lora_consolidator.py`)**: Implemented chunked exact `KL(p_base || p_lora)` via `model.disable_adapter()` (zero extra base-model VRAM), exact `sum_l ||(alpha/r) B_l A_l||_F^2` (L2-SP) in `O(r^2 (d_in + d_out))`, valid-token sliced CE for Qwen2.5's 152k vocab, flat `index_select` CUDA stability, deterministic `set_seed(seed)`, and explicit Accelerator VRAM cleanup.
- **Selective Per-Memory Consolidation & Top-1 Consolidated Suppression (`src/eval_gate/promoter.py`, `src/memory_store/gating.py`, `src/wake_engine/agent.py`)**: Replaced blind all-memory consolidation with per-memory zero-retrieval verification (`selective_consolidation=True`), Top-1 consolidated retrieval suppression, and real geometric-mean token-logprob confidence fallback.
- **Real-GPU Ablation Results (RTX 4080 BF16, 3 seeds, full 500-item `regression_v1.jsonl`, unchanged strict `1.50%` gate)**:
  - **A1 (`reports/ablation/a1_memory_source.json`, commit `f6732c0`)**: Full `Retrieval + LoRA` recovered from `33.65%` (blind) to **`88.89 ± 7.02%`** (`+55.24 pp`, `91.43% / 80.95% / 94.29%`) while trimming prompt tokens (`219.66` vs `225.86` Retrieval-only).
  - **A6 (`reports/ablation/a6_gate_effectiveness.json`, commit `f6732c0`)**: Closed-loop gate validation (`Accepted: 1/9`, `Rejected: 8/9`) — promotes `self_distill_kl_l2_1to3_8ep` (`seed=1337`: `+55.56%` held-out gain, `42.20%` general acc, `0.00%` drop, `drop_upper_95 = 1.40% < 1.50%`) while rejecting 6/6 unregularized (`0.8%–2.4%` drop) and high-LR degrading (`25.4%–29.2%` drop, `McNemar p = 0.0000`) candidates.
  - **A7 (`reports/ablation/a7_self_distill_kl.json`, commit `f6732c0`)**: Forgetting across four training configurations — `external_cot_replay` (`8.53%` forgetting, `0/3`) → `no_replay_sft` (`1.40%`, `0/3`) → `self_distill_replay` (`1.20%`, `0/3`) → **`self_distill_kl_l2` (`0.40 ± 0.53%`, `41.33%` general acc, `1/3` promoted, `drop_upper_95 = 1.00%`)**.
  - **A2 (`reports/ablation/a2_replay_ratio.json`, commit `a36debe`)**: Mean accuracy drop after five cycles on 500 items by replay ratio — **`4.33 ± 0.12%`** (`0:1`) → **`0.73 ± 0.61%`** (`1:1`) → **`0.67 ± 0.31%`** (`1:3`) → **`-0.07 ± 0.64%`** (`1:5`).

## Phase 7: De-Confounding A2, Merged Serving (`merge_and_unload`) & Statistical Power Audit — Completed (2026-12-11)
- **A2 Unconfounded Regularization Control (`0:1_kl_l2`, commit `39f60fb`)**: Added `0:1_kl_l2` (`kl=5.0, l2=0.5`, zero anchors) to `reports/ablation/a2_replay_ratio.json`. Measured five-cycle forgetting by condition: unregularized `0:1` (`4.33%`) → reg-only `0:1_kl_l2` (`3.00%`, `-1.33 pp`) → self-distill replay `1:1 / 1:3 / 1:5` (`0.73% / 0.67% / -0.07%`, `-2.27` to `-3.07 pp` pure replay gain), while explicitly documenting low 5-cycle 0.5B internalization (`1.85%–5.56%`).
- **A8 Same-Session Merged Serving & Retrieval-Budgeted Composite Queries (`reports/ablation/a8_merged_lora_and_budget.json`, commit `39f60fb`)**: Implemented `HuggingFaceLoRABackend.merge_adapter_for_inference()` (`merge_and_unload()`). Same-session TTFT decreased by `44.88 ms` (`43.7%`) (`102.76 ms → 57.88 ms`). On 0.5B, `Merged LoRA + Retrieval (top_k=1)` (`0.00%` Both-EM / `25.00%` recall) still trails `Retrieval+SM (top_k=3)` (`72.22%` Both-EM / `83.33%` recall).
- **Gate sensitivity** — At `n=500`, the paired-bootstrap half-width was approximately 2.0 pp. One of three regularized seeds passed the 1.50% threshold. At 3.00%, three of three passed and none of the six controls passed. TTFT comparisons used measurements from the same hardware session.

## Phase 8 — Active-graph traversal and 1.5B LoRA placement (2026-12-11)

- **Official `MemoryAgentBench` Active-Graph Multi-Hop & 1.5B Single-Hop**: Implemented general English SPO predicate parsing (`src/wake_engine/trajectory_logger.py`), subject-first SQLite entity matching (`src/memory_store/episodic_db.py`), and `ACTIVE`-only 4-hop graph expansion (`src/memory_store/gating.py`, `tests/test_multihop_active_graph.py`). On untouched ICLR 2026 `MemoryAgentBench` (`200q` each):
  - Multi-Hop `factconsolidation_mh_6k+32k` (`Qwen2.5-0.5B`): **`50.50%`** (`101/200`, `44.77 ms`) vs **`2.00%`** (`4/200`, `60.84 ms`) Pure RAG (**`+48.50 pp`, 25.3×**; `reports/mab/conflict_mh_200q_qwen05b.json`).
  - Multi-Hop `factconsolidation_mh_6k+32k` (`Qwen2.5-1.5B`): **`50.00%`** (`100/200`, `51.67 ms`) vs **`3.50%`** (`7/200`, `78.52 ms`) Pure RAG (**`+46.50 pp`, 14.3×**; `reports/mab/conflict_mh_200q_qwen15b.json`).
  - Single-Hop `factconsolidation_sh_6k+32k` (`Qwen2.5-1.5B`): **`83.00%`** (`166/200`, `67.30 ms`) vs **`42.50%`** (`85/200`, `74.46 ms`) Pure RAG (**`+40.50 pp`**; `reports/mab/conflict_sh_200q_qwen15b.json`).
- **A10 Two-hop parametric bridge (`reports/ablation/a10_parametric_bridge_2hop.json`, `Qwen2.5-1.5B`, `BAAI/bge-m3`, 3 seeds + 500-item gate)**: On 36 held-out 2-hop queries over 12 Sleep-consolidated bridges + 120 online streaming `v1 → v2` conflict updates (zero alias DB rows, zero oracle), **Wake-Sleep CLS** achieves **`100.00 ± 0.00%`** vs **`2.78%`** Long-Context, **`8.33%`** Pure RAG (`bge-m3`), **`47.22%`** 1-Hop SM, **`0.00%`** LoRA-Only, and **`80.56%`** 2-Hop Active-Graph SM — with **`0.40%`** mean 500-item forgetting (`61.00%` 1.5B baseline, `McNemar p >= 0.70`, `1/3` promoted at strict `1.50%`).
- **A9 LoRA target layers (`reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json`, `Qwen2.5-1.5B`, 3 seeds + 500-item gate)**: `mlp_upper14_r16_merged` (`layers 14..27`, `merge_and_unload()`) achieves **`84.26 ± 5.78%`** zero-retrieval held-out accuracy (`16.50` tokens, `-77.6%`) and lowest forgetting (**`0.60 ± 0.20%`**, `u95 = 2.13%`, `McNemar p >= 0.54`), Pareto-dominating both `attn_qvko_r16_merged` (`76.85%`, `1.07%` drop) and `mlp_all_r16_merged` (`75.93%`, `0.93%` drop).
- **Verification**: `docs/RESULTS.md` auto-regenerated with Sections 10–11 and 1.5B MAB rows; `scripts/verify_report_consistency.py` expanded to cross-check all new MAB/A9/A10 metrics; `184 passed, 1 skipped` on CPU CI.

## Phase 9 — Online bridge, Async Sleep + Generation CAS, 100k Index Benchmark, Equal-Compute & Scaling Controls (2026-12-11)

- **Online Parametric Bridge & E2E Latency (`b2ed54c`)**: Integrated zero-oracle parametric bridge directly into `WakeSleepMemoryAgent.query()` and `POST /v1/wake/query` (`use_parametric_bridge`), exposing full wall-clock `e2e_ms` and `ws_e2e_ms` / `ws_parametric_bridge_hits_total` in Prometheus `/metrics`.
- **Async Sleep Jobs, Cancellation & Generation CAS Concurrency Control (`b2ed54c`)**: Added non-blocking `POST /v1/sleep/jobs` (`202 Accepted`), `GET /v1/sleep/jobs/{job_id}`, `POST /v1/sleep/jobs/{job_id}/cancel`, and a monotonic SQLite `serving_adapter.generation` column (`migrations/versions/0002_entity_index_and_serving_generation.py`) checked inside `ShadowPromoter.evaluate_and_promote()` so concurrent admin rollbacks or user edits cleanly abort stale Sleep publications (`tests/test_online_bridge_async_sleep_and_cas.py`).
- **1k / 10k / 100k Memory Scale Benchmark (`6692c79`)**: Replaced SQLite `LIKE '%...%'` scans with an inverted B-Tree index (`memory_entity_terms`); verified `reports/perf/memory_scale_latency.json` stays flat at **`0.213 ms` P50 / `0.378 ms` P95** at **100,000 rows** (vs `66.94 ms` P50 legacy scan; 2-hop lookup `0.431 ms` P50 / `0.686 ms` P95).
- **Equal-Compute 2-Pass Control (`a10_equal_compute_control.json`), 100-Alias Scaling (`a11_scaling_100_aliases.json`), and Natural Bilingual Dialogue (`a12_natural_dialogue_15b.json`)**:
  - With two model calls per query and 12 synthetic aliases, pure RAG reached `30.56%` accuracy, retrieval with the state machine reached `97.22%`, and the online bridge reached `100.00%`. The bridge used 22% fewer prompt tokens than the two-pass state machine.
  - At 100 aliases and five unseen query styles (A11), bridge recall was `23.0%` with a `0.80 pp` regression drop. Two-hop active-graph retrieval answered `92.0%` correctly in one model call (`439 ms` end to end). The two-pass state machine answered `100.0%` correctly.
  - Evaluating `StructuredDialogueExtractor` on `v2_test` (105q) and `natural_dialogue_conflicts_v1.jsonl` (30 multi-turn bilingual scenarios / 60q) shows `1.5B` write-time JSON extraction (`40.00%` / `56.67%`) still trails raw `BAAI/bge-m3` retrieval (`60.95%` / `81.67%`), bounding structured override to structured/explicitly keyed facts.

## Single-GPU inference and dialogue scoring (2026-12-12)

- Compared fixed batches, continuous decoding and paged KV storage with bounded prefill on Qwen2.5-0.5B and 1.5B. [Results](RESULTS.md) sections 16–18 separate the workloads and baseline configurations.
- Recorded A12 dialogue predictions for offline replay. The scorer checks polarity, numeric boundaries and duration units.
