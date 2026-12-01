# Evaluation Methodology & Validity Threats

> Every reported number in `docs/RESULTS.md` and `README.md` is generated directly from committed JSON files under `reports/`. Mock outputs are explicitly marked `"simulated": true` and `NOT an experimental result`.

## 1. Benchmark Datasets & Provenance

| Benchmark | File / Source | Size | SHA-256 / Commit | Notes |
|---|---|---:|---|---|
| **General Regression Set** | `evals/regression_v1.jsonl` (`openai/gsm8k:main:test` + `cais/mmlu:all:test`, seed=42) | 500 (250 + 250) | `33f5dc5326453645...` (`evals/regression_v1.meta.json`) | Verified 0 overlap with `BUILTIN_ANCHOR_POOL` in `tests/test_no_leakage.py` |
| **MemoryAgentBench (CR SH & MH)** | `ai-hyz/MemoryAgentBench` (`Conflict_Resolution-00000-of-00001.parquet`) | 200 SH + 200 MH | `24d5c3f09ce0ce15...` | `factconsolidation_sh_6k+32k` and `factconsolidation_mh_6k+32k`; official untouched scorer |
| **MemoryAgentBench (TTL)** | `ai-hyz/MemoryAgentBench` (`Test_Time_Learning-00000-of-00001.parquet`) | 200 | Pinned in `reports/mab/ttl_200q_qwen05b.json` | Reports official strict `exact_match` alongside separate `label_normalized_exact_match` |
| **Free-Text Bilingual Conflicts (A4)** | `evals/free_text_conflicts_v1.jsonl` | 105 (35 EN / 35 ZH / 35 Mixed) | `c6059f082a19d70e...` (`evals/free_text_conflicts_v1.meta.json`) | Contains coreference (`it / 该服务`) and negation (`no longer / 不再使用`) |

## 2. Anti-Leakage & Statistical Promotion Gate

- **Template Bucket Isolation**: `DataSynthesizer` splits per-fact question templates into disjoint `TRAIN_TEMPLATES` and `HELD_OUT_TEMPLATES` (`>=5` total views per fact). Normalized SHA-256 overlap is asserted to be empty at import time and in `tests/test_no_leakage.py`.
- **Statistical Shadow Gate (`gate_mode="statistical"`)**:
  - Evaluates pre- vs. post-candidate binary accuracy on identical held-out internalization prompts and identical regression questions.
  - Runs paired bootstrap resampling (`n_resamples >= 1000`, default `2000`) and exact two-sided McNemar test (`src/eval_gate/stats.py`).
  - Promotes ONLY when: (1) internalization one-sided 95% lower bound `> 0.0` (and gain `> min_internalization_gain`), AND (2) general regression drop one-sided 95% upper bound `< max_general_regression_drop` (default `1.5%`).
  - Legacy point-threshold mode remains available via `gate_mode="legacy"` for regression comparison.
- **Primary Latency / Token Baseline**: All latency (real GPU TTFT via `FirstGeneratedToken`) and token counts (target model tokenizer + `apply_chat_template`) use **Pure RAG** as the primary baseline; **Long-Context** is reported only as a reference column.

## 3. Threats to Validity & Known Limitations

1. **Model Scale & Single-GPU Hardware**: Real-GPU experiments were run on a single RTX 4080 Laptop GPU (12GB VRAM) with `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` (BF16). Scaling behavior on 7B–70B models is not claimed.
2. **Multi-Hop Conflict Resolution Ceiling**: On `factconsolidation_mh_6k+32k` (200 queries), single-step vector retrieval + 0.5B model scores only ~5% (vs 2% Pure RAG), demonstrating that flat entity-key state machines do not solve multi-hop reasoning chains without graph/iterative retrieval.
3. **Regex Extraction Brittleness**: `TrajectoryLogger` excels on structured/serial-numbered rules (`Conflict_Resolution`), but degrades on free-text conversational updates with coreference and negation (quantified explicitly in Ablations A3 & A4).
4. **Embedding Trade-offs (A5)**: On 105 bilingual items (`evals/free_text_conflicts_v1.jsonl`), multilingual `BAAI/bge-m3` (`100.0%` R@1) and `hash_384` (`100.0%` R@1) outperform English-only `BAAI/bge-small-en-v1.5` (`84.76%` R@1) and `tfidf_sublinear_384` (`66.67%` R@1).
5. **Regression Sample Size & Statistical Power (A6)**: With the full 500-item `evals/regression_v1.jsonl` (batched `batch_size=32`), the statistical gate cleanly separates good vs. weak candidates: 3/3 `replay_1to3_8ep` candidates promoted (`81.48 ± 12.83%` held-out gain, `0.00%` drop upper bound, `McNemar p < 0.0001`), 3/3 `weak_no_replay_1ep` candidates rejected (`0.00%` gain). Multi-seed 5-cycle A2 still uses `n=40` per cycle to fit within the 2-hour budget.
6. **4-bit NF4 vs BF16 Precision Trade-off**: Real Windows CUDA `bitsandbytes` 4-bit NF4 saves 25.0% peak allocated VRAM (`2,238.6` vs `2,984.2 MiB`) on `Qwen2.5-0.5B`, but degrades held-out internalization (`33.3%` vs `77.8%`) and triggers a 4.0% general drop (rejected by the gate), confirming BF16 is preferable for ≤1.5B models.
