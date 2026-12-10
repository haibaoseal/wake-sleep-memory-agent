# Evaluation Methodology & Validity Threats

> Every reported number in `docs/RESULTS.md` and `README.md` is generated directly from committed JSON files under `reports/`. Mock outputs are explicitly marked `"simulated": true` and `NOT an experimental result`. Official MemoryAgentBench scores are kept strictly separate from any label-normalized auxiliary metrics.

## 1. Benchmark Datasets & Provenance

| Benchmark | File / Source | Size | SHA-256 / Commit | Notes |
|---|---|---:|---|---|
| **General Regression Set** | `evals/regression_v1.jsonl` (`openai/gsm8k:main:test` + `cais/mmlu:all:test`, seed=42) | 500 (250 + 250) | `2d1919def884e4f8...` (`evals/regression_v1.meta.json`, LF-normalized) | GSM8K step-by-step CoT (`max_new_tokens=320`) + MMLU next-token logit scoring (`41.40%` baseline on Qwen2.5-0.5B); verified 0 overlap with all anchor pools in `tests/test_no_leakage.py` |
| **On-Policy Self-Distillation Anchor Pool** | `evals/self_distill_anchors_qwen05b.jsonl` (frozen `Qwen2.5-0.5B-Instruct` on `openai/gsm8k:main:train` + `cais/mmlu:all:validation`) | 128 (64 + 64) | `92bc086580e7f2a1...` (`evals/self_distill_anchors_qwen05b.meta.json`) | Generated strictly from non-test splits; verified 0 exact/normalized overlap with `evals/regression_v1.jsonl` in `tests/test_no_leakage.py` |
| **MemoryAgentBench (CR SH & MH)** | `ai-hyz/MemoryAgentBench` (`Conflict_Resolution-00000-of-00001.parquet`) | 200 SH + 200 MH | `24d5c3f09ce0ce15...` | `factconsolidation_sh_6k+32k` and `factconsolidation_mh_6k+32k`; untouched official scorer |
| **MemoryAgentBench (TTL)** | `ai-hyz/MemoryAgentBench` (`Test_Time_Learning-00000-of-00001.parquet`) | 200 | Pinned in `reports/mab/ttl_200q_qwen05b.json` | Reports official strict `exact_match` (`0.00%`) alongside separate `label_normalized_exact_match` (`49.50%` vs `47.00%` Pure RAG) |
| **Free-Text Bilingual Conflicts — Dev** | `evals/free_text_conflicts_v1.jsonl` | 105 (35 EN / 35 ZH / 35 Mixed) | `c6059f082a19d70e...` (`evals/free_text_conflicts_v1.meta.json`) | Reclassified as development set; not used for final generalization claims |
| **Free-Text Bilingual Conflicts — Held-Out Test (A3/A4/A5)** | `evals/free_text_conflicts_v2_test.jsonl` | 105 (35 EN / 35 ZH / 35 Mixed) | `fcb877566a07d240...` (`evals/free_text_conflicts_v2_test.meta.json`) | 7 distinct natural conversational styles + paraphrased low-lexical-overlap queries; evaluated with `src/wake_engine/trajectory_logger.py` frozen beforehand (`baa449d8...`) |

## 2. Anti-Leakage, Selective Consolidation & Statistical Power

- **Template Bucket Isolation & Zero Leakage**: `DataSynthesizer` enforces disjoint `TRAIN_TEMPLATES` vs `HELD_OUT_TEMPLATES` (`>=5` views/fact) via SHA-256 assertions, and `tests/test_no_leakage.py` asserts 0 exact/normalized overlap between `evals/regression_v1.jsonl` and both `BUILTIN_ANCHOR_POOL` and `evals/self_distill_anchors_qwen05b.jsonl`.
- **Statistical Shadow Gate (`gate_mode="statistical"`) & Power Analysis**:
  - Online Sleep service constructs `RegressionEvaluator` strictly from `eval_gate.regression_eval_path` and `eval_gate.regression_subset_size` (no silent fallback) and persists dataset path, SHA-256, item count, thresholds, and rationale on every `PromotionDecision`.
  - Uses paired bootstrap (`>=1000` resamples, default `2000`) + exact two-sided McNemar test (`src/eval_gate/stats.py`). Promotes ONLY when `internalization_lower_95 > 0.0` (and point gain `> 5%`) AND `drop_upper_95 < 1.50%`.
  - **Statistical Power Limitation at `n=500`**: With observed paired CoT discordant flip rate $r = (b+c)/n \approx 0.07$ on `n=500`, the one-sided 95% bootstrap half-width is $1.645\sqrt{r/n} \approx 1.95\text{ pp}$. Consequently, a `1.50%` upper-bound threshold sits **inside the noise floor** (passing only `1/3` regularized seeds in A6/A7: `1.40%` vs `2.20%` despite `0.00%–0.20%` point drop). Achieving `>80%` statistical power at `1.50%` requires `n >= 1500` items, or a power-matched `3.00%` upper-bound margin (under which `3/3` `self_distill_kl_l2` candidates in A6 pass vs `0/6` unregularized/degrading controls).
- **Regularization & Merged-Weight Serving**:
  - Combines established continual-learning regularizers — on-policy self-distillation (LwF-style) with in-place `disable_adapter()` forward KL (`kl_coef=5.0`) + exact LoRA Frobenius L2-SP (`lora_l2_coef=0.5`, $\sum_\ell \|(\alpha/r) B_\ell A_\ell\|_F^2$) — plus optional BF16 `merge_and_unload()` serving (`HuggingFaceLoRABackend.merge_adapter_for_inference()`).
- **TTFT Measurement Hygiene**: Cross-session TTFT comparisons are invalid on laptop GPUs due to AC/battery power-state differences (e.g., Pure RAG baseline `23.5 ms` on Dec 2 vs `60.7 ms` on Dec 10). All latency claims must rely exclusively on **same-session warm-GPU comparisons** (e.g., A8 and single-run MAB JSONs).

## 3. Distinguishing Early 20-Item Local Demos vs. Full 500-Item Experiments

- **Early local demos (`reports/legacy-2026-12-01/`)**: Used the 20-item built-in fallback / short-answer (`max_new_tokens=32`) scoring before CoT GSM8K and logit MMLU were implemented. Preserved for provenance only; never cited as headline regression evidence.
- **Full 500-item CoT/logit experiments (`reports/ablation/`)**: Restored the true `Qwen2.5-0.5B-Instruct` general baseline to **`41.40%`** (`40.00%` GSM8K CoT + `42.80%` MMLU logit).

## 4. Threats to Validity & Known Limitations

1. **Model Scale & Single-GPU Hardware**: Real-GPU experiments were run on a single RTX 4080 Laptop GPU (12GB VRAM) with `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` (BF16). Scaling behavior on 7B–70B models is not claimed.
2. **Retrieval Remains Superior to LoRA at 0.5B Scale (A1 & A8)**:
   - On 105 unconstrained conflict-updated facts (`reports/ablation/a1_memory_source.json`), `Retrieval + StateMachine (No LoRA)` reaches **`94.29%`** vs **`88.89 ± 7.02%`** for `Retrieval + LoRA` (selective consolidation fixes the `33.65%` blind-hiding bug, yet still lags retrieval-only by `5.40 pp` with only `2.7%` token savings).
   - In A8 (`reports/ablation/a8_merged_lora_and_budget.json`), `merge_and_unload()` eliminates PEFT hook latency (`102.76 ms → 57.88 ms`, `-44.88 ms` same-session), but on `top_k=1` 2-fact composite queries `Merged LoRA + Retrieval` (`0.00%` Both-EM / `25.00%` recall) still cannot beat `Retrieval + StateMachine (top_k=3)` (`72.22%` Both-EM / `83.33%` recall). Therefore, **production serving is retrieval-first**, and LoRA consolidation is retained strictly as a gate-protected research module.
3. **Stability–Plasticity Trade-off in Unconfounded A2 (`n=500`, 5 Cycles)**:
   - Adding the unconfounded `0:1_kl_l2` arm (`reports/ablation/a2_replay_ratio.json`, commit `39f60fb`) proves that regularization alone cuts 5-cycle forgetting by `1.33 pp` (`4.33% → 3.00%`), while on-policy self-distillation anchor replay accounts for the remaining `2.27–3.07 pp` (`3.00% → 0.73%` at `1:1`, `0.67%` at `1:3`, `-0.07%` at `1:5`). Simultaneously, 5-cycle low-epoch zero-retrieval internalization stays at `1.85%–5.56%` (`0.00%` at `0:1`/`0:1_kl_l2`), illustrating the stability–plasticity ceiling on 0.5B.
4. **Underpowered 1.50% Gate at `n=500` (A6 & A7)**: As detailed in Section 2, `1/3` promotion under `1.50%` reflects sampling noise near the ~2.0 pp half-width floor rather than deterministic seed separation; scaling the regression set to `n >= 1500` is planned future work.
5. **Multi-Hop Conflict Resolution Ceiling**: On `factconsolidation_mh_6k+32k` (200 queries), single-step vector retrieval + 0.5B scores only **`5.00%`** (vs `2.00%` Pure RAG).
6. **Unstructured Free-Text Extraction Boundary (A3/A4 on `v2_test`)**: On unseen conversational styles (`evals/free_text_conflicts_v2_test.jsonl`, frozen regex), `no_extraction_raw_rag` (**`45.71%`**) outperforms frozen `regex_state_machine` (**`42.86%`**) and 0.5B JSON extraction (**`19.05%`**).
7. **Embedding Trade-offs (A5 on `v2_test`)**: Multilingual `BAAI/bge-m3` (**`99.05%`** R@1 / **`100.00%`** R@3) clearly beats `hash_384` (**`93.33%`** R@1), `BAAI/bge-small-en-v1.5` (**`77.14%`** R@1), and `tfidf_sublinear_384` (**`64.76%`** R@1).
8. **4-bit NF4 vs BF16 Precision (`reports/ablation/precision_4bit_vs_bf16.json`, `n=200`)**: `4bit_nf4` lowers peak allocated VRAM (`6,716.5` vs `8,177.0 MiB`); unregularized short-answer SFT regresses in both precisions (`41.0% → 25.0%` BF16, `35.0% → 23.0%` 4-bit).
