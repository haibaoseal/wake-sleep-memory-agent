# Metric-to-Artifact Verification & Reporting Standards

This index connects the tables in [Results](RESULTS.md) to their input files. The [evaluation protocol](EVALUATION.md) describes dataset splits, scoring and uncertainty. [Production readiness](PRODUCTION_READINESS.md) lists operational checks.

## Verification

Run these commands from the repository root.

```bash
python scripts/verify_report_consistency.py
python -m pytest -q tests/test_dialogue_scoring.py
python tasks.py ci
```

The first command checks artifact links, parses report JSON, compares the generated tables with the committed version and checks selected README metrics. The second replays the A12 dialogue scores from stored predictions. The CI task also runs lint, type checks, tests and simulated integration checks. None of these commands repeats GPU training or load tests.

To refresh the tables after a new measurement, record the configuration and raw results, update this index and run `python -m scripts.build_results`. Inspect the diff before running verification again.

## Experiments

| Results section | Measurement and interpretation | Input artifacts |
|---|---|---|
| 1 · MemoryAgentBench | Each report covers 200 queries. On multi-hop conflicts, active-graph retrieval and pure RAG scored 50.50% and 2.00% on 0.5B, and 50.00% and 3.50% on 1.5B. The 1.5B single-hop scores were 83.00% and 42.50%. Keep official exact match separate from normalized label matching. | [0.5B single-hop](../reports/mab/conflict_sh_200q_qwen05b.json), [1.5B single-hop](../reports/mab/conflict_sh_200q_qwen15b.json), [0.5B multi-hop](../reports/mab/conflict_mh_200q_qwen05b.json), [1.5B multi-hop](../reports/mab/conflict_mh_200q_qwen15b.json), [test-time learning](../reports/mab/ttl_200q_qwen05b.json) |
| 2, 4–5 · Retrieval | A1 compares memory sources. A3–A5 distinguish extraction, end-to-end answers and embedding recall. The development and held-out free-text sets have different roles. | [A1](../reports/ablation/a1_memory_source.json), [A3](../reports/ablation/a3_fact_extraction.json), [A4](../reports/ablation/a4_free_text_conflicts.json), [A5](../reports/ablation/a5_embedding.json) |
| 3, 8 · Retention | A7 measures one cycle on 0.5B. The mean general accuracy drop was 8.53 pp with external replay and 0.40 pp with self-distillation, KL and L2-SP. In A2, the five-cycle drop was 3.00 pp with regularization alone and 0.67 pp at a 1:3 replay ratio. Internalization remained low across replay settings. | [A2](../reports/ablation/a2_replay_ratio.json), [A7](../reports/ablation/a7_self_distill_kl.json) |
| 6–7 · Promotion and precision | At 500 regression items, the paired bootstrap half-width was about 2 pp. One of three regularized seeds passed the 1.50% gate. The 3.00% sensitivity analysis uses a separate threshold. Precision comparisons use matched training settings. | [A6](../reports/ablation/a6_gate_effectiveness.json), [NF4 and BF16](../reports/ablation/precision_4bit_vs_bf16.json) |
| 9–10 · Adapter placement | A8 measured 102.76 ms unmerged and 57.88 ms merged TTFT in the same session. A9 tested 12 facts with three seeds on 1.5B. MLP layers 14–27 yielded 84.26% mean held-out accuracy without retrieval and a 0.60 pp regression drop. | [A8](../reports/ablation/a8_merged_lora_and_budget.json), [A9](../reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json) |
| 11–13 · Two-hop queries | A10 used 12 synthetic aliases and 36 queries. The bridge scored 100.00%, compared with 97.22% for the two-pass state machine and 30.56% for two-pass RAG. With 100 aliases in A11, bridge resolution fell to 23.0%. Overall answer accuracy and bridge resolution are distinct metrics. | [A10](../reports/ablation/a10_parametric_bridge_2hop.json), [matched call budget](../reports/ablation/a10_equal_compute_control.json), [A11](../reports/ablation/a11_scaling_100_aliases.json) |
| 14 · Natural language | A12 separates 105 free-text questions from 60 dialogue questions. On dialogue, raw retrieval and frozen regex tied at 81.67%, and structured extraction scored 56.67%. The artifact includes 180 predictions and the scoring version. | [A12](../reports/ablation/a12_natural_dialogue_15b.json), [scorer](../src/eval_gate/dialogue_scoring.py) |
| 15 · Storage | At 100,000 rows the SQLite scan took 66.94 ms P50. Indexed one-hop lookup took 0.213 ms P50 and 0.378 ms P95. These timings exclude generation. | [Index benchmark](../reports/perf/memory_scale_latency.json) |
| 16–18 · Inference | Section 16 compares serial and fixed batches. Section 17 varies answer lengths. Section 18 varies prompt lengths and the KV allocation and prefill policies. Each comparison uses its own baseline. | [Fixed batches](../reports/perf/serving_concurrency.json), [continuous batches](../reports/perf/continuous_batching.json), [paged KV](../reports/perf/paged_kv.json), [HTTP harness](../scripts/benchmark_serving.py) |
| 19–21 · Triton & APC | Section 19 benchmarks cold-L2 GQA-grouped Triton FlashDecoding against per-head Triton and PyTorch gather+SDPA. Section 20 compares end-to-end Gather vs Triton HTTP serving. Section 21 evaluates block-level Automatic Prefix Caching on shared-system-prompt workloads. | [Triton kernel](../reports/perf/triton_paged_kernel.json), [Triton serving](../reports/perf/triton_serving.json), [Prefix caching](../reports/perf/prefix_caching.json), [Triton kernels](../src/wake_engine/triton_paged_attn.py), [Kernel harness](../scripts/benchmark_triton_kernel.py) |

## Reporting standards

- Record model, precision, dataset revision, sample count, seeds and comparison method. Express differences between percentages in percentage points (pp).
- Keep task accuracy, recall, forgetting and gate decisions separate. Include the confidence bound and threshold when interpreting a promotion decision.
- Report client concurrency, batch and token budgets, output changes and errors alongside throughput. Distinguish model TTFT, queue delay and end-to-end HTTP latency. Separate sampled whole-device memory from process allocations.
- Exclude `simulated: true` outputs from model measurements. Compare latency only under matched hardware and workload conditions.

## Service checks

The [HTTP service](../src/api/server.py) accepts asynchronous Sleep requests. The [promotion gate](../src/eval_gate/promoter.py) checks the serving generation before publishing a candidate. [Concurrency tests](../tests/test_online_bridge_async_sleep_and_cas.py) cover cancellation and stale publication after rollback or fact updates. [Decoder tests](../tests/test_continuous_batching.py) compare logits after page reuse and verify prefill limits. Test totals depend on the installed optional dependencies.
