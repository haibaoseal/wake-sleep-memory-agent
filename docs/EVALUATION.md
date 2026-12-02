# Evaluation Methodology & Validity Threats

> Every reported number in `docs/RESULTS.md` and `README.md` is generated directly from committed JSON files under `reports/`. Mock outputs are explicitly marked `"simulated": true` and `NOT an experimental result`. Official MemoryAgentBench scores are kept strictly separate from any label-normalized auxiliary metrics.

## 1. Benchmark Datasets & Provenance

| Benchmark | File / Source | Size | SHA-256 / Commit | Notes |
|---|---|---:|---|---|
| **General Regression Set** | `evals/regression_v1.jsonl` (`openai/gsm8k:main:test` + `cais/mmlu:all:test`, seed=42) | 500 (250 + 250) | `2d1919def884e4f8...` (`evals/regression_v1.meta.json`, LF-normalized) | GSM8K step-by-step CoT (`max_new_tokens=320`) + MMLU next-token logit scoring (`41.40%` baseline on Qwen2.5-0.5B); verified 0 overlap with `BUILTIN_ANCHOR_POOL` in `tests/test_no_leakage.py` |
| **MemoryAgentBench (CR SH & MH)** | `ai-hyz/MemoryAgentBench` (`Conflict_Resolution-00000-of-00001.parquet`) | 200 SH + 200 MH | `24d5c3f09ce0ce15...` | `factconsolidation_sh_6k+32k` and `factconsolidation_mh_6k+32k`; untouched official scorer |
| **MemoryAgentBench (TTL)** | `ai-hyz/MemoryAgentBench` (`Test_Time_Learning-00000-of-00001.parquet`) | 200 | Pinned in `reports/mab/ttl_200q_qwen05b.json` | Reports official strict `exact_match` (`0.00%`) alongside separate `label_normalized_exact_match` (`49.50%` vs `47.00%` Pure RAG) |
| **Free-Text Bilingual Conflicts — Dev** | `evals/free_text_conflicts_v1.jsonl` | 105 (35 EN / 35 ZH / 35 Mixed) | `c6059f082a19d70e...` (`evals/free_text_conflicts_v1.meta.json`) | Reclassified as development set; not used for final generalization claims |
| **Free-Text Bilingual Conflicts — Held-Out Test (A3/A4/A5)** | `evals/free_text_conflicts_v2_test.jsonl` | 105 (35 EN / 35 ZH / 35 Mixed) | `fcb877566a07d240...` (`evals/free_text_conflicts_v2_test.meta.json`) | 7 distinct natural conversational styles + paraphrased low-lexical-overlap queries; evaluated with `src/wake_engine/trajectory_logger.py` frozen beforehand (`baa449d8...`) |

## 2. Anti-Leakage & Statistical Promotion Gate

- **Template Bucket Isolation**: `DataSynthesizer` splits per-fact question templates into disjoint `TRAIN_TEMPLATES` and `HELD_OUT_TEMPLATES` (`>=5` total views per fact). Normalized SHA-256 overlap is asserted to be empty at import time and in `tests/test_no_leakage.py`.
- **Statistical Shadow Gate (`gate_mode="statistical"`)**:
  - Online Sleep service constructs `RegressionEvaluator` strictly from `eval_gate.regression_eval_path` and `eval_gate.regression_subset_size` (no silent fallback to the built-in 20-item unit-test benchmark) and persists `regression_dataset`, `regression_dataset_sha256`, `regression_eval_items`, thresholds, and rationale on every `PromotionDecision`.
  - Runs paired bootstrap resampling (`n_resamples >= 1000`, default `2000`) and exact two-sided McNemar test (`src/eval_gate/stats.py`) on identical pre/post item sets.
  - Promotes ONLY when: (1) internalization one-sided 95% lower bound `> 0.0` (and point gain `> min_internalization_gain`), AND (2) general regression drop one-sided 95% upper bound `< max_general_regression_drop` (default `1.5%`).
  - Legacy point-threshold mode remains available via `gate_mode="legacy"` for comparison.
- **Primary Latency / Token Baseline**: All latency (real GPU TTFT via `FirstGeneratedToken`) and token counts (target model tokenizer + `apply_chat_template`) use **Pure RAG** as the primary baseline; **Long-Context** is reported only as a reference column.

## 3. Distinguishing Early 20-Item Local Demos vs. Full 500-Item Experiments

- **Early local demos (`reports/legacy-2026-12-01/`)**: Used the 20-item built-in fallback / short-answer (`max_new_tokens=32`) scoring before CoT GSM8K and logit MMLU were implemented. Those artifacts are preserved for provenance only and are **not** used as headline regression claims.
- **Full 500-item CoT/logit experiments (`reports/ablation/`, commits `09fcb51` & `eaa5564`)**: Restored the true `Qwen2.5-0.5B-Instruct` general baseline to **`41.40%`** (`40.00%` GSM8K CoT + `42.80%` MMLU logit) and uncovered real CoT forgetting under short-answer SFT.

## 4. Threats to Validity & Known Limitations

1. **Model Scale & Single-GPU Hardware**: Real-GPU experiments were run on a single RTX 4080 Laptop GPU (12GB VRAM) with `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` (BF16). Scaling behavior on 7B–70B models is not claimed.
2. **LoRA Capacity at 105-Fact Scale (A1)**: At 105 conflict-updated facts (`reports/ablation/a1_memory_source.json`), `Retrieval + StateMachine (No LoRA)` reaches **`94.29 ± 0.00%`** vs **`46.67%`** Long-Context and **`0.00%`** Pure RAG, whereas `LoRA-only (No Retrieval)` (`r=8`, 0.5B) retains only **`33.65 ± 5.82%`** (and unmerged PEFT hooks add ~18 ms TTFT overhead). Verified accuracy gains are therefore attributed to the retrieval-side conflict state machine, not LoRA.
3. **Short-Answer Anchor Replay Negative Result (A2, `n=500`)**: Across 5 cycles on full 500-item `evals/regression_v1.jsonl` (`reports/ablation/a2_replay_ratio.json`), mixing terse 1-line answers from `BUILTIN_ANCHOR_POOL` **worsens** CoT math forgetting (`5.13 ± 1.17%` drop at `0:1` vs `15.20 ± 1.71%` at `1:1`, `17.00 ± 1.00%` at `1:3`, and `17.73 ± 1.72%` at `1:5`). Anchor pools for CoT-capable models must include step-by-step reasoning traces.
4. **Statistical Gate Rejections on Full 500 Items (A6, `n=500`, CoT Anchor Pool)**: Upgrading `BUILTIN_ANCHOR_POOL` from terse 1-line answers to step-by-step CoT + multiple-choice anchors cut `replay_1to3_8ep_lr2e4` forgetting more than in half (from `16.4%–18.2%` down to `6.4%–9.2%`), yet across all 9 real-GPU 8-epoch candidates (`reports/ablation/a6_gate_effectiveness.json`, commit `9b8f78d`), **`0/9` were promoted and `9/9` were rejected** — including 3/3 high-LR degrading candidates (`degrading_no_replay_8ep_lr3e3`, `+100.00%` held-out memorization, `23.0%–28.8%` general drop, `McNemar p = 0.0000`), 3/3 `replay_1to3_8ep_lr2e4` (`6.4%–9.2%` drop), and 3/3 `no_replay_8ep_lr2e4` (`2.2%–4.6%` drop, `drop_upper_95 = 5.0%–7.6% >= 1.50%`). Thresholds are intentionally kept strict (`max_general_regression_drop = 1.5%`) rather than relaxed to force promotions; reaching `<1.5%` forgetting on 0.5B requires a larger, non-repeating CoT replay corpus or KL-regularized SFT.
5. **Multi-Hop Conflict Resolution Ceiling**: On `factconsolidation_mh_6k+32k` (200 queries), single-step vector retrieval + 0.5B model scores only **`5.00%`** (vs `2.00%` Pure RAG).
6. **Unstructured Free-Text Extraction Boundary (A3/A4 on `v2_test`)**: On unseen conversational styles (`evals/free_text_conflicts_v2_test.jsonl`, frozen regex), `no_extraction_raw_rag` (**`45.71%`**) outperforms frozen `regex_state_machine` (**`42.86%`**) and 0.5B JSON extraction (**`19.05%`**).
7. **Embedding Trade-offs (A5 on `v2_test`)**: On paraphrased bilingual queries, multilingual `BAAI/bge-m3` (**`99.05%`** R@1 / **`100.00%`** R@3) clearly beats `hash_384` (**`93.33%`** R@1), `BAAI/bge-small-en-v1.5` (**`77.14%`** R@1), and `tfidf_sublinear_384` (**`64.76%`** R@1).
8. **4-bit NF4 vs BF16 Precision (`reports/ablation/precision_4bit_vs_bf16.json`, `n=200`)**: `4bit_nf4` lowers peak allocated VRAM (`6,716.5` vs `8,177.0 MiB`); under fixed CoT/logit evaluation both short-answer SFT candidates suffer general regression (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit) and are rejected (`promoted: false`).
