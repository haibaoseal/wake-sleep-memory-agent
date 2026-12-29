# Can one GPU deliver reproducible answers before the deadline?

**The guarded decoder missed the release criteria.** Its six-window median delivery P95 fell 9.9% versus standard vLLM decoding and 5.6% versus one-step drafting. Median qualified throughput rose 8.3% and 3.2%, respectively. It beat both engines on both measures in **2 of 6** windows. Its automatic quality score was **64.17%**, below the required 70%. The same prompts were much more reproducible with the Wake workers.

[Open the offline review](Stable-Review.html) by downloading the HTML file. It can recompute deadline counts, select a request tier and inspect individual minutes. [Frozen protocol](STABLE_PLAN.txt) · [Evidence](../reports/perf/stable.json) · [Recomputation](../scripts/report_stable.py) · [Previous trial](CONTRACT.md)

## What was delivered

One RTX 4080 Laptop GPU, 1,987 requests per engine, 7,948 timed generations, zero failed requests in the complete run. Each answer went through an independent GPU evaluator before the client marked it delivered. No lookup tasks. An earlier run stopped on a memory guard and is documented separately below.

| Engine | HTTP P95 ms | Verified P95 ms ↓ | Short P95 ms | Pass / 1,987 | On time and passed | Qualified requests/s ↑ | Exact / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 1893.5 | 1943.5 | 1254.2 | 1266 (63.71%) | 1148 | 3.2237 | 3 |
| vLLM draft 1 | 1830.8 | 1854.8 | 1280.6 | 1291 (64.97%) | 1182 | 3.3832 | 2 |
| Wake pinned | 1656.7 | 1687.2 | 1165.3 | 1271 (63.97%) | 1195 | 3.5055 | 24 |
| Wake guarded | 1721.7 | 1751.2 | 1262.8 | 1275 (64.17%) | 1192 | 3.4922 | 24 |

P95 uses nearest rank over **all** responses, including those that fail quality. Each rate divides qualified on-time responses by the larger of 60 seconds and time to final verified delivery, including drain. Latencies and rates above use unweighted medians of six windows. Pass rates and counts pool all requests. Dividing pooled successes by summed durations gives 3.129, 3.212, 3.267, 3.256 requests/s in table order. Never interpret these rates as tokens/s.

**Decision.** Keep pinned FIFO as the cheaper experimental baseline. It had the best median delivery P95 and goodput in this comparison, but its pass rate also missed the floor. The primary arm was guarded throughout. No benchmark worker replaces the normal application path.

### Paired windows

Each cell gives delivery P95 in milliseconds / qualified requests per second. Peak counts use a sliding 400 ms interval. Minutes are offsets from the first record.

| Minute | Requests | Peak | vLLM default | vLLM draft 1 | Wake pinned | Wake guarded | Guarded beats both on both |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 191 | 8 | 2120.1 / 1.898 | 1733.4 / 1.996 | 1608.2 / 1.964 | 1679.9 / 1.947 | no |
| 12 | 345 | 8 | 2035.3 / 3.093 | 1722.0 / 3.503 | 1582.3 / 3.603 | 1652.2 / 3.565 | yes |
| 20 | 351 | 11 | 1784.0 / 3.354 | 1941.8 / 3.263 | 1756.2 / 3.408 | 1822.5 / 3.419 | no |
| 36 | 465 | 11 | 2402.8 / 3.938 | 2598.6 / 3.978 | 2074.5 / 4.231 | 2217.5 / 4.230 | yes |
| 41 | 355 | 9 | 1851.8 / 3.624 | 1955.6 / 3.605 | 1857.2 / 3.630 | 1896.0 / 3.575 | no |
| 51 | 280 | 8 | 1784.8 / 2.855 | 1767.7 / 2.914 | 1618.1 / 2.756 | 1613.8 / 2.788 | no |

The registered rule requires joint wins on the same five or more windows, plus more than 5% on each median against each reference. Guarded won 3/6 against each reference separately. Short P95 rose 0.7% relative to standard decoding and fell 1.4% relative to one-step drafting, within the 5% short-request allowance. Guarded passed the relative quality and exact sequence gates. It failed the pooled floor, simultaneous wins and median margin. Six selected windows from one trace do not establish population significance.

### Verification on the critical path

[Open-loop sender](../scripts/open_loop.py) → isolated HTTP worker → response read → [FIFO verifier](../scripts/stable_driver.py) → final client timestamp. The verifier runs in the sender process on one background thread, sharing the same GPU as the worker. Arrival times never wait for previous replies. Every response is decoded and scored independently, even if identical to an earlier answer. Static anchors are precomputed. No success cache or request reissue.

| Engine | Sender lag P95 ms | Verification queue P95 ms | Scoring P95 ms | Added P95 ms | Passed before deadline at HTTP | Missed deadline after HTTP |
|---|---:|---:|---:|---:|---:|---:|
| vLLM default | 2.08 | 23.63 | 41.78 | 60.69 | 1161 | 13 |
| vLLM draft 1 | 2.33 | 14.61 | 37.43 | 56.96 | 1191 | 9 |
| Wake pinned | 2.91 | 27.06 | 36.46 | 55.89 | 1204 | 9 |
| Wake guarded | 2.50 | 19.81 | 36.16 | 58.40 | 1199 | 7 |

Added time is measured per response from HTTP receipt to client release, including parsing, queuing, scoring and coroutine resumption. Each column takes its own quantile. The HTTP column still includes contention with ongoing GPU checks. It cannot estimate the speed of removing the judge. Prompts are pre-tokenized. Model loading, warmups, the independent review and post-run tensor diagnostics are outside the request clock.

## What changed and what failed

1. **Reproducibility.** [Worker setup](../scripts/isolated_wake.py) prefers cuBLASLt, disables reduced-precision BF16 reductions and Split-K, uses consistent tiled attention at single-token transitions and keeps the final projection in FP32. Settings are process-scoped, opt-in and specific to the tested PyTorch build. Greedy decoding still depends on execution kernels. No cross-device or arbitrary-batch guarantee.
2. **Risk review.** A [two-stage Triton reduction](../src/wake_engine/reliable.py) returns the top two logits, log-probabilities and an ambiguity flag. A margin ≤0.125 triggers two FP64 dot products over the original BF16 hidden state and weights. The smaller ID wins an exact tie. Of 182,353 inspected positions including stops, 10,703 were close and **zero** took a different winner. This does not correct upstream hidden-state drift. Keep the recheck as a diagnostic until it shows measurable benefit.
3. **Repetition escape.** On the third disjoint occurrence of an 8-token sequence the worker can take a non-stop runner-up, up to four times per request. It never overrides EOS. On a changed pick the worker trims target KV, rewinds the assistant cursor and discards any now-invalid suffix. **46 interventions discarded 47 speculative positions.** The guard intentionally changes greedy output.
4. **Scheduling.** [Queue policy](../src/api/remaining.py) estimates length from adjacent token pairs in the last 48 prompt tokens. It combines work with the last 32 structural outcomes per 64-token predicted length band, using five prior successes and one prior failure. Penalty multiplier is capped at 1.5. A request can be overtaken at most five times. No gold label, tier, deadline, verifier result or future request reaches the worker. The scheduler made 137 reorder decisions. Its length MAE was **35.84 tokens** versus **33.35** with the rolling baseline. This workload did not reward the added estimator.

Guarded and pinned produced identical full sequences on 1,960/1,987 requests. The 27 changes yielded four new quality passes and zero lost passes. With deadlines there were ten gains and thirteen losses across all requests. Guarded had **three fewer** qualified on-time deliveries and a 3.8% higher median P95 than pinned. The risk controls and scheduling changed together, so these results cannot isolate individual causes. The structural proxy flagged just 23 of the 712 rejected responses. It has little coverage of semantic failure.

### Same inputs, different batches

[Selection](../scripts/stable_traces.py) fixes one request per topic, eight per length tier, independently of outputs. After timing we replay the same requests serially, in reverse waves of up to eight and in even-then-odd waves of up to five. Each layout clears any prefix state. These are client wave sizes. The worker chooses actual batches dynamically. “All” compares three replays plus the corresponding timed result, using whole output ID sequences and validated termination.

| Engine | Serial vs 5 | Serial vs 8 | Serial vs timed | All / 24 |
|---|---:|---:|---:|---:|
| vLLM default | 6 | 6 | 9 | 3 |
| vLLM draft 1 | 7 | 8 | 9 | 2 |
| Wake pinned | 24 | 24 | 24 | 24 |
| Wake guarded | 24 | 24 | 24 | 24 |

This measures within-engine reproducibility. Across engines, guarded matched default vLLM on only 426/1,987 sequences and one-step drafting on 415/1,987. Different wording can still satisfy the task. No vLLM determinism-specific option was enabled. These data say nothing about the best achievable vLLM reproducibility with other options.

### Full-vocabulary diagnostic

[Numeric audit](../scripts/stable_logits.py) · [Per-prefix differences](../reports/perf/stable_logits.json)

We also ran two fresh Wake processes outside timing. Both used the same frozen weight views, tiled attention and FP32 head. Only the reduction settings differed. We teacher-forced the same prompt and prefixes at 0, 1, 16 and 64 continuation positions from the guarded outputs. Eight short answers needed padding with ID 42 to reach position 64. That position is a stress input and never contributes to generation or quality. Against serial reference we varied prompt chunking, batching and verification shapes. This bypasses sampling and CUDA graph replay to inspect all 151,936 FP32 logits at each checkpoint.

| Layout vs serial | Ordinary reductions, exact vectors / 96 | Ordinary, same argmax / 96 | Max absolute error | Pinned, exact vectors / 96 |
|---|---:|---:|---:|---:|
| Reversed groups of eight, prompt split at 64 | 0 | 95 | 0.542 | 96 |
| Interleaved groups of five | 0 | 93 | 0.473 | 96 |
| Serial, split prompt | 0 | 95 | 1.055 | 96 |
| Interleaved five with three-token verification | 0 | 93 | 0.494 | 96 |

Pinned matched every bit on **384/384** vectors, or 58,343,424 scalar comparisons. The ordinary setup kept the same argmax on 376/384 despite zero identical full vectors. This diagnostic measures Wake internals only. The vLLM comparisons use final token IDs. No claim of numerical equivalence across engines.

## Quality and error analysis

The fixed [references](../scripts/contract_references.py) stay in the verifier process. An eligible response must end naturally, contain at least 32 tokens of nonempty text and avoid three disjoint copies of a 12-gram. [Multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) must rank the designated topic strictly first among 12 in the same language. [Multilingual mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) must give the intended claim at least 0.50 entailment and the contradictory claim less than 0.50. Scores use BF16 encoders, FP32 reductions and six-decimal decisions. Checkpoints are verified by SHA-256. Reasons below are mutually exclusive in column order.

| Engine | Cap | Empty or short | Repetition | Topic | Claim | Foil | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 0 | 14 | 5 | 5 | 470 | 227 | 1266 |
| vLLM draft 1 | 1 | 14 | 4 | 5 | 451 | 221 | 1291 |
| Wake pinned | 1 | 20 | 6 | 2 | 451 | 236 | 1271 |
| Wake guarded | 1 | 20 | 2 | 2 | 452 | 235 | 1275 |

| Engine | Short / 664 | Medium / 662 | Long / 661 |
|---|---:|---:|---:|
| vLLM default | 422 | 423 | 421 |
| vLLM draft 1 | 428 | 439 | 424 |
| Wake pinned | 427 | 428 | 416 |
| Wake guarded | 428 | 428 | 419 |

**Calibration warning.** Automatic acceptance measures a reference-dependent proxy. It cannot certify correctness, protect arbitrary open-domain traffic or replace a domain evaluator. The scheduler's structural proxy is even narrower.

As a secondary check, Codex read 48 answers without the engine or judge labels, two per topic, 12 per arm. A single model review is subjective and lacks human inter-rater agreement. We marked three bits for a coherent causal explanation, the requested extra detail and any unsupported factual assertion or contradiction. Merely repeating the premise did not count as an extra example. Suggestions and explicitly hypothetical quantities could be valid. [Bound review labels](../reports/perf/stable_labels.json) · [Sampling and comparison](../scripts/stable_sample.py)

- The live judge accepted 27/48. The review found 34 coherent explanations, 23 adequate extra details and 24 answers with unsupported claims. Only 15 met all three review requirements.
- Eight automatic passes lacked a coherent explanation. Fifteen responses with a coherent explanation failed the semantic screen. For example, an answer can repeat the right water-balance terms and still claim that one rate exceeds the other. The review never changes a timed score. Its rubric is stricter on detail and grounding.
- The next quality experiment should calibrate claim/foil pairs on independently adjudicated examples and compare fixed FIFO, scheduling alone, repetition control alone and the combination on fresh clocks. Preserve the original thresholds for this study.

## Hardware, isolation and restart

Windows 11 with Ubuntu 24.04 on WSL2, Core i9-13900HX, NVIDIA driver 581.29, one RTX 4080 Laptop (12 GB). Separate warm workers run serially. Both environments use Torch 2.11.0, Triton 3.6.0, FastAPI 0.136.3 and Uvicorn 0.49.0. Transformers 4.49.0 on Wake and evaluator, 4.57.6 on vLLM 0.23.0. The operating system and desktop share the GPU. Clocks and thermals are uncontrolled.

All arms use Qwen2.5-1.5B-Instruct BF16, greedy generation, natural EOS, 512-token output cap, 2,048 context, eight slots, 16-token KV pages, prefix sharing off and a configured 1,024-token iteration budget. vLLM can reserve part of that budget for speculation. “Default” means its standard non-speculative decoding under these matched limits. Its draft arm uses Qwen2.5-0.5B-Instruct at depth one, Wake uses the same assistant at depth two. vLLM reported 74,553/108,923 accepted proposals. Guarded Wake reported 90,372/158,373. Implementation counters differ. These are descriptive figures.

**Failure retained.** During the first attempt the pinned worker crossed its 1.5 GiB free-memory reserve. The worker then repeatedly failed KV reallocation. 323/351 requests failed in minute 20. We stopped the campaign. [Aborted observations and restart comparison](../reports/perf/stable_restart.json) are excluded from all success metrics. No failed request was turned into a success.

[Packed projection storage](../src/wake_engine/packed_generation.py) now binds frozen Q/K/V and gate/up parameters to disjoint slices of the concatenated weights in the isolated Wake workers. This avoids 2,185,664,512 bytes of redundant weight storage across the two models. Every slice is checked for value equality at setup. The free-memory threshold is unchanged. Training, adapters and the application service do not enable this path. The figure counts avoided copies, not a measured change in peak RSS.

We restarted **every** arm with unchanged inputs and scoring. The first and second attempts gave identical sequences on 897/897 matching guarded requests and 420/897 matching default vLLM requests. Standard vLLM minute 0 P95 varied from 1,650.8 to 2,120.1 ms. That variability matters when interpreting small deltas.

## Provenance and reproduction

Arrival data adapted from Microsoft's [Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), conversation CSV, under the attribution license linked there. It contains timing and token counts. The prompts are original bilingual tasks. We preserve every arrival offset in the selected minutes. A request's source output-length tercile selects short, medium or long writing instructions with deadlines of 1, 4 and 8 seconds. No customer prompts, original token stream, forced output lengths or simulated network hops. The underlying topics are reused from the preceding study. Only the windows are fresh.

The six minutes each rank third by peak burst size in their chronological sixth. We ran minutes 0, 20 and 41 in engine order default, guarded, pinned, draft, then minutes 51, 36 and 12 with reversed engine order. The [local plan](STABLE_PLAN.txt) and code were hashed before the complete run. This is a local protocol lock, without external timestamp certification.

### CPU-only verification

From the project root with Python 3.11+ and the standard library, run the following commands. The last command intentionally exits 1 because the registered gates failed. CI checks evidence integrity independently of the performance decision.

```bash
python -m scripts.report_stable
python -m scripts.stable_logits
python -m scripts.stable_sample --labels reports/perf/stable_labels.json
python -m scripts.review_stable --check
python -m scripts.report_stable --require-pass
```

The public evidence has compact timings, pseudonymous sequence hashes, numeric scores and counters. It supports metric recomputation. Independent rescoring requires raw responses, which stay local, or a fresh replay. With the original CSV, add `--source "$SOURCE"` to validate exact source rows.

### GPU replay

Use the [two environments and exact checkpoints](NATURAL.md#reproduction). Set absolute paths for `W`, `V`, `MODEL`, `DRAFT`, `E5`, `NLI`, `SOURCE` and an unused private directory `RUN` outside this checkout. The Wake client also needs aiohttp 3.14.1 and the evaluator dependencies. The current scripts use only local models. Run on one visible GPU.

```bash
bash scripts/run_stable.sh --check
RUN="${RUN}-pilot" bash scripts/run_stable.sh --pilot
bash scripts/run_stable.sh --run
python -m scripts.report_stable --report "$RUN/results.json" --source "$SOURCE"
python -m scripts.stable_logits --report "$RUN/results.json" --numbers "$RUN/numbers.json"
"$W" -m scripts.stable_sample --model "$MODEL" --folder "$RUN" --sheet "$RUN/review.json"
```

Use a new review file for each run. The compiler, allocator, GPU model and scheduler can change results. Recheck invariance on the deployment system before relying on it.
