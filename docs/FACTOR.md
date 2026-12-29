# Deterministic decoding under burst load

**Keep this configuration experimental.** The predeclared joint scheduler and risk policy beat both vLLM configurations on verified P95 and deadline-qualified throughput in one of six common windows. The target was at least five. Against standard vLLM its median P95 changed by -5.89% and median goodput by -5.18%. Against one-token drafting those changes were -18.86% and +9.38%. Acceptance reached 65.97% against a 70% floor.

**What is worth keeping.** Changing only the FIFO kernel preserved all 2,139 output sequences. Compared with the pinned worker it moved 89 qualifying answers inside their deadlines and one out. Goodput changed by +9.37%. Keep compact FIFO as an opt-in comparison path. Neither additional policy justified a default rollout. All throughput figures use an imperfect automatic rule. Read the scorer checks before interpreting them as answer quality.

[Offline dashboard](Factor-Review.html) · [Frozen plan](FACTOR_PLAN.txt) · [Local batch checks](BATCH_CANARY.md) · [Previous clocks](STABLE.md)

## Same GPU, same six windows

There were 14,973 timed generations, 2,139 per configuration. HTTP and both delivery latency columns are milliseconds. Verified P95 includes the resident semantic checks. All latency columns and goodput are medians across six minutes. Counts and acceptance are pooled. The last column counts identical token sequences over four layouts for 24 additional probes.

| Engine | HTTP P95 | Verified P95 | Short P95 | Pass | On time | Good/s | Exact / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM standard | 1752.3 | 1788.9 | 1158.5 | 66.34% | 1257 | 3.4305 | 4 |
| vLLM one-token draft | 2029.7 | 2074.9 | 1346.7 | 65.78% | 1145 | 2.9740 | 6 |
| Wake pinned FIFO | 1639.5 | 1685.7 | 1129.5 | 65.78% | 1161 | 3.0585 | 24 |
| Wake compact FIFO | 1598.1 | 1639.8 | 1070.5 | 65.78% | 1249 | 3.3452 | 24 |
| Order only | 1741.6 | 1790.0 | 1092.4 | 65.78% | 1146 | 3.0243 | 24 |
| Risk only | 1592.8 | 1630.3 | 1099.4 | 65.97% | 1193 | 3.2025 | 24 |
| Both (primary) | 1642.6 | 1683.5 | 1144.3 | 65.97% | 1192 | 3.2530 | 24 |

The compact FIFO row jointly led both references in 3/6 windows. It was a component control. It cannot replace the registered candidate. The default vLLM configurations here did not opt into its [batch invariance mode](https://docs.vllm.ai/en/stable/features/batch_invariance/). An output mismatch is not evidence of a wrong answer.

### Window-by-window comparison

Each cell shows verified P95 in ms and on-time eligible answers per second. The peak counts arrivals in a half-open 400 ms interval.

| Minute | Requests | Peak | Standard | One-token | Compact FIFO | Both |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 265 | 8 | 1651.7 / 2.862 | 1611.1 / 2.882 | 1453.7 / 2.939 | 1614.6 / 2.866 |
| 13 | 326 | 8 | 1592.2 / 3.529 | 1638.0 / 3.474 | 1626.4 / 3.473 | 1577.2 / 3.479 |
| 27 | 480 | 11 | 2361.7 / 4.317 | 2773.6 / 4.130 | 2314.5 / 4.372 | 4630.7 / 3.346 |
| 31 | 507 | 10 | 3503.4 / 3.923 | 5366.4 / 2.383 | 3831.3 / 3.713 | 3597.2 / 3.823 |
| 42 | 319 | 9 | 1926.0 / 3.333 | 2383.0 / 3.066 | 1653.2 / 3.218 | 1752.5 / 3.160 |
| 54 | 242 | 8 | 1608.9 / 2.525 | 1766.9 / 2.574 | 1391.6 / 2.642 | 1415.8 / 2.643 |

### Paired changes

Calculate every effect within each minute before taking the median. The kernel row is compact FIFO minus pinned FIFO. Order averages order minus compact and both minus risk. Risk averages risk minus compact and both minus order. Interaction is both minus order minus risk plus compact. Lower latency and higher goodput are favorable. Acceptance changes use percentage points.

| Component | Verified P95 Δ ms | Good/s Δ | Pass Δ pp |
|---|---:|---:|---:|
| kernel | -152.74 | +0.0332 | 0.000 |
| order | +152.43 | -0.0546 | 0.000 |
| risk | -25.34 | -0.0017 | 0.000 |
| interaction | -142.07 | +0.0359 | 0.000 |

| Left vs right | Same tokens | Pass gains / losses | On-time gains / losses |
|---|---:|---:|---:|
| compact/pinned | 2139 | 0 / 0 | 89 / 1 |
| order/compact | 2139 | 0 / 0 | 0 / 103 |
| risk/compact | 2105 | 5 / 1 | 5 / 61 |
| both/risk | 2139 | 0 / 0 | 36 / 37 |
| both/compact | 2105 | 5 / 1 | 6 / 63 |

Order-only changed 182 admissions. Its mean absolute length error was 31.02 tokens versus 32.64 for the rolling estimate at admission. The earlier policy repeatedly scores queue entries and changes the order of service. This design cannot separate CPU overhead from the changed queue itself. The risk-only arm took the fast path for 129372/194768 positions and performed 42 repetition edits. It reranked 0 primary choices in FP64. Improving the proxy count alone did not improve delivery.

### Where the time went

Minute 27 contains sustained overload for the combined worker. Outstanding HTTP counts below sample the original client clock. The three mean components use the same cohort of requests at or above each engine’s own P95. Worker duration includes waiting and execution. Residual time includes late sends and HTTP overhead. Audit includes the full interval from receipt to release. It would be incorrect to subtract two P95s to estimate any of these components.

| Arm | Outstanding 10 s | Outstanding 60 s | Worker ms | Residual ms | Audit ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| vLLM standard | 4 | 18 | 2678.6 | 2.3 | 35.8 | 2716.6 |
| vLLM one-token draft | 4 | 21 | 3109.1 | 2.5 | 33.5 | 3145.1 |
| Wake pinned FIFO | 4 | 22 | 2973.3 | 2.5 | 35.4 | 3011.2 |
| Wake compact FIFO | 4 | 17 | 2593.1 | 4.0 | 34.3 | 2631.4 |
| Order only | 4 | 27 | 3773.9 | 3.3 | 48.2 | 3825.4 |
| Risk only | 4 | 23 | 3132.9 | 2.9 | 44.5 | 3180.3 |
| Both (primary) | 4 | 39 | 5070.1 | 4.2 | 44.4 | 5118.7 |

### Numerical evidence

The target comparison freezes the same continuations at offsets 0, 1, 16 and 64 for 24 inputs. It compares 151,936 FP32 values per vector by their 32-bit representation. Short completions are padded for this diagnostic only. Every compact layout is compared to pinned serial execution. These are direct forced forwards. The separate stop-aware sequence probe compares ordinary timed execution, serial, reversed waves of eight and even/odd waves of five. EOS IDs are stripped by both serving interfaces.

| Compact layout | Bit-identical / 96 |
|---|---:|
| reverse8 | 96 |
| serial | 96 |
| serial_split | 96 |
| strided5 | 96 |
| verify5 | 96 |

An additional stress test uses actual compact CUDA graph replays and synthetic token IDs. It exercises 1–8 sequences with three positions each, including width 24, the 768-token stride transition, uneven page boundaries and a prefix that ends at token 2,048 after the step. 216/216 vectors matched token-at-a-time serial execution. Changing both future tokens preserved 72/72 first-position vectors. These extra checks are outside the original 480. No test compares vLLM logit bits, proves invariance for all inputs or transfers a GPU guarantee to a different stack.

For a separate local smoke test, the [canary](BATCH_CANARY.md) submits twelve original mixed-cap prompts in three orders. It checks the full completion and inferred termination without exporting any text.

### Isolated graph cost

CUDA-event medians in microseconds per graph on the same 120-token prefixes. Each round averages 32 replays. Nine rounds alternate which side runs first. The draft adds one position per row, the target verifies three. Pinned and compact choose the same leading IDs here. The timing excludes packet staging, host transfers, queueing, the verifier and the other model.

| Role | Batch | Pinned µs | Compact µs | Change | Compact faster / 9 |
|---|---:|---:|---:|---:|---:|
| draft | 1 | 3203.01 | 3176.90 | -0.81% | 7 |
| draft | 2 | 3227.90 | 3196.06 | -0.99% | 6 |
| draft | 4 | 3181.98 | 3158.27 | -0.74% | 6 |
| draft | 8 | 3259.49 | 3169.76 | -2.75% | 6 |
| target | 1 | 8536.22 | 8244.38 | -3.42% | 7 |
| target | 2 | 8723.74 | 8281.12 | -5.07% | 7 |
| target | 4 | 8711.84 | 8458.59 | -2.91% | 6 |
| target | 8 | 10674.72 | 10705.47 | +0.29% | 3 |

## How often the semantic rule was right

The 72 reviewed outputs covered all 24 topics and three length instructions. 25 met the full rubric and 36 contained unsupported assertions or contradictions. Among 45 automatically accepted answers, 35 passed the causal check and 13 met all three rubric requirements. These counts come from a stratified, model-reviewed sample. They are not production accuracy estimates.

| Semantic rule | TP | FP | FN | TN | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| legacy | 40 | 9 | 13 | 10 | 64.05% |
| calibrated | 36 | 10 | 17 | 9 | 57.65% |

The sample contains 72 distinct output digests. 0 also appeared in the calibration sample. Removing one topic at a time gives a balanced accuracy range of 55.56% to 60.12%. This is a sensitivity check, not a confidence interval.

In a separate authored challenge, 24 matched pairs share the same lead-in and topic, then give a valid explanation or a contradictory cause. This tests the fixed semantic predicate alone. The texts are controls, not engine outputs and not part of the timing or threshold fit. The calibrated rule accepted the valid cause and rejected the false one together in 17/24 pairs. It accepted 3 false explanations. The older rule got both decisions right in 12/24 pairs and accepted 5 false explanations.

## Post-run development

The final 48 prompt tokens collapse 2,139 requests to 8 signatures, all mixing length tiers. On the fixed compact FIFO trace we allow only replies received strictly before each new arrival. The rolling estimate, 48-token method and a bounded estimator of length deviations using hashed bigrams and trigrams scored 32.636, 31.146 and 25.39 tokens of mean absolute error. We explored several feature choices on these data. This is development evidence. No latency improvement follows from fitting these outputs. The live scheduler must be tested on new clocks.

## What changed in the worker

All five Wake variants use greedy BF16 Qwen2.5-1.5B-Instruct, a separate Qwen2.5-0.5B-Instruct assistant with two speculative positions, one readback per assisted step, private KV pages and frozen projection views. The target checks proposals in parallel and commits only an accepted prefix up to the first correction, stop or limit. Defaults of the memory service are unchanged. These paths require an isolated inference worker.

- **Pinned FIFO** is the [preceding precision path](STABLE.md). cuBLASLt is requested, reduced-precision BF16 reduction and Split-K are disabled, and the target output projection keeps FP32 accumulators through selection. The same tiled attention is used at one-token boundaries.
- **Compact FIFO** uses 8, 16 or 24 packed positions for short speculation, a graph key that distinguishes 48-page tables from the full 128-page tables, and a two-stage Triton draft argmax with the smallest index winning ties. Only draft IDs are needed. Above 768 tokens the table expands, preserving the 2,048-token context. Packed shapes change kernel selection, so the numerical checks are essential.
- **Order only** considers a bounded head of the live queue with an age penalty and displacement limit. Estimate length using up to seven neighbors with at least 55% overlap of hashed prompt-tail bigram sets among 96 recent completions. Shrink the median toward a rolling workload estimate using three prior observations. Adjust the cost by recent structural completion rates. No future arrivals, topic labels, judge references or validation scores reach the scheduler. The temporary signature history is single-tenant state, reset each window.
- **Risk only** tracks disjoint eight-token spans per request. A packet of at most four positions cannot finish a third copy unless two already exist. When no row needs alternatives, verification returns only its primary candidate and log probability. Otherwise the full path can rerank close pairs in FP64. A repetition escape may replace a token, invalidate the speculative suffix and roll back private KV, up to four times per response. This can change the actual answer. It is not a factuality check. A near-tie could depend on whether a neighboring row required the full path. Sampling tests bound the observed risk but do not prove equivalence.
- **Both** combines admission ordering with the risk controller. This was the only candidate eligible for the original claim. Other rows diagnose components.

## Measurement contract

The [fixed plan](FACTOR_PLAN.txt) records source, token bundle and calibration digests, eligibility rules and thresholds. The private launcher checked source and input hashes before every block. Three chronological windows ran per worker, with a fresh worker for each half. The first half ran default vLLM, both, order, pinned, risk, compact and one-token vLLM. The second reversed arm order and its three windows. There is one observation per arm per clock. Adjacent requests share queue state. Thousands of completions are not thousands of independent benchmark replicates.

The two vLLM 0.23.0 references used standard decoding and one-token Qwen2.5-0.5B-Instruct drafting. All arms used one RTX 4080 Laptop GPU, eight slots, no shared prefixes, BF16 weights, a 1,024-token forward budget, identical pretokenized prompts, greedy sampling and natural stops capped at 512 tokens. “Default” refers to standard decoding under these resource controls. Wake and vLLM ran in distinct processes with their own compatible Transformers versions. The attention implementation, precision policy and speculation depth vary. The conclusions apply to these configurations.

A non-streaming loopback HTTP client released each request at its original offset without waiting for earlier replies. The clock starts at the scheduled offset. It includes send lag, waiting, inference, transport, response handling, queueing for one resident same-GPU verifier, text decoding, multilingual E5 and two NLI contrasts, and the threshold decision. No response cache. Verification competes with generation for the GPU. Input tokenization, process startup, explicit warmups, subsequent rubric review and bit comparisons are outside the clock. Any lazy work after the clock starts is charged. HTTP time alone understates delivery cost.

- P95 uses nearest rank on every submitted request, including failed quality checks. Goodput counts only passing answers released within 1, 4 or 8 seconds according to the requested length tier. Divide by the longer of 60 seconds and the last verified completion offset in seconds. P95 and goodput use unweighted window medians. Pool counts for acceptance.
- Requested lengths derive from the original output-token tercile in each window. They change the instruction, not the cap. A short task can produce a long answer. Content was authored for this study from 24 bilingual field notes and varied instructions. These are new arrival windows with previously used topics. No production prompts or claimed customer outcomes.
- Promotion needs >5% lower median verified P95 and >5% higher median goodput against **each** reference, strict dual wins against both in at least five of the same windows, bounded short P95, absolute and relative quality, valid independent scoring, exact forced logits, batch reproduction and scheduling isolation. A median gain can coexist with a failed release gate.
- A pass requires natural termination with at least 32 tokens, nonempty text, no third disjoint copy of a 12-gram, and a strict same-language topic win. For each NLI contrast take the support score minus its false alternative. The mean of both margins, rounded to thousandths, must reach 0.300. The old rule checked only the first pair at 0.50. Its sensitivity column holds the measured timing fixed.

### Calibration and limits

The threshold search used only 48 reviewed answers from the prior study. Six topic-group holdouts returned cutoffs 0.20, 0.30, 0.30, 0.40, 0.20 and 0.30. Pooled held-out balanced accuracy was 52.52%, compared with 57.56% on all fit data and 47.27% for the older rule on that same development set. The final cutoff and two contrasts were fixed before this trial. This procedure tunes a decision threshold. It does not calibrate a probability of correctness.

The new set has one answer per topic and requested length tier. An outcome-independent digest picks the request and a rotation chooses the serving arm. A single Codex reviewer received the case and answer with engine identity, scores and timings hidden. The three bits mean coherent causal explanation, requested supplementary detail, and unsupported assertion or contradiction. Strict success requires `110`. Balanced accuracy averages sensitivity and specificity against the first bit. The semantic comparison excludes length and repetition filters. This is a model review with subjective edge cases. No human agreement study or accuracy guarantee is implied.

### Arrival source and attribution

[Microsoft Azure LLM inference trace 2023, conversation](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), released under [CC BY](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). Credit to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, [Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/). We partitioned complete minutes into six chronological regions and chose the fourth highest 400 ms arrival peak per region. Source fields are transformed to row indices, relative offsets and token counts. No synthetic arrival compression, drops or duplicated requests. New text and service measurements are separate from the original trace.

## Run or verify

Use Python 3.11+ in the repository root for the CPU checks. Scores, verifier intervals, completion digests, review bits and counters are public. Raw generations stay private. This supports recomputation and tamper detection against the committed files, not proof that an independent machine ran the study. The compact evidence files include transformed Azure rows. Add `--source "$SOURCE"` to check them against the original conversation CSV.

```bash
python -m scripts.factor_quality
python -m scripts.report_factor
python -m scripts.factor_tail --minute 27
python -m scripts.factor_micro
python -m scripts.packed_stress --require-exact
python -m scripts.factor_challenge
python -m scripts.length_replay
python -m scripts.review_factor --check
python -m scripts.report_factor --require-pass
```

The last command enforces the service decision, including negative outcomes. CI verifies that the measurements and report agree. It does not demand a favorable verdict. The [downloadable dashboard](Factor-Review.html) works offline and includes per-window views and a fixed-timing comparison with the older semantic rule.

To repeat the study, use the [two GPU environments](NATURAL.md#reproduction) and [same local model directories](STABLE.md#gpu-replay). Set `W`, `V`, `MODEL`, `DRAFT`, `E5`, `NLI`, `SOURCE`, and `RUN` to absolute paths. Use a new private run path per execution. Keep the GPU free of other work. A full replay takes substantially longer than the sum of the 42 one-minute clocks because of worker restarts, drain and independent checks.

```bash
bash scripts/run_stable.sh --factor --check
RUN="${RUN}-pilot" bash scripts/run_stable.sh --factor --pilot
bash scripts/run_stable.sh --factor --run
"$W" -m scripts.length_replay --folder "$RUN/evidence" --trace "$RUN/factor.json"
"$W" -m scripts.factor_micro --folder "$RUN" --role target --model "$MODEL"
"$W" -m scripts.factor_micro --folder "$RUN" --role draft --model "$DRAFT"
"$W" -m scripts.factor_micro --folder "$RUN" --combine --report "$RUN/evidence/micro.json"
"$W" -m scripts.packed_stress --model "$MODEL" --report "$RUN/evidence/boundaries.json"
"$W" -m scripts.factor_challenge --model "$MODEL" --e5 "$E5" --nli "$NLI" --folder "$RUN/evidence"
```

For a new review, give only the private `review.json` to the reviewer. Record the three bits in the `labels` map in `review.labels.json`, preserving every ID and output digest. Save that as `$RUN/evidence/labels.json`. Never reuse labels for changed answers. Run `python -m scripts.report_factor --folder "$RUN/evidence" --source "$SOURCE"`. For checking local requests without a full load test, use the [batch canary](BATCH_CANARY.md).
