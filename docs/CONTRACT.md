# Single-GPU serving under a quality constraint

**Wake FIFO did not clear all predeclared thresholds.** On 1,663 generated answers per arm, FIFO changed median scheduled P95 by −16.9% and on-time qualified answers/s by +0.2% vs default vLLM. Against one-step drafting those differences were −19.1% and +0.7%.

[Interactive offline review](Contract-Review.html) · [Fixed decision rules](CONTRACT_PLAN.txt) · [Anonymous measurements](../reports/perf/contract.json) · [Reproduction](#reproduce)

## Generation only

Every generator received the same 512-token output allowance. The public clock, private KV pages and quality checks were common to all four arms. The short column covers real text generation. All latencies are milliseconds.

| Engine | P95 | P99 | Short P95 | Visible tok/s | Quality | Qualified on time | Good req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 2578.7 | 3092.1 | 875.3 | 521.8 | 1017/1663 (61.2%) | 1011 | 2.761 |
| vLLM draft 1 | 2651.4 | 3423.4 | 885.1 | 515.3 | 1014/1663 (61.0%) | 1000 | 2.746 |
| Wake FIFO | 2144.1 | 2594.8 | 722.9 | 508.2 | 1001/1663 (60.2%) | 1000 | 2.766 |
| Wake profile | 2169.1 | 2632.1 | 718.7 | 506.7 | 1001/1663 (60.2%) | 1001 | 2.697 |

A useful cross-check is total on-time qualified responses divided by the sum of the six elapsed times. This weights longer windows more heavily. On generation, FIFO delivered 1,000 / 367.12 s = 2.724/s, default vLLM 1,011 / 368.42 s = 2.744/s, one-step vLLM 1,000 / 370.31 s = 2.700/s, and profile 1,001 / 367.44 s = 2.724/s. The small median lead over default vLLM reverses under pooling. There is no robust throughput advantage.

## Full HTTP workload

The same arrival streams also contain 333 explicit inventory reads per arm. This table counts both routes. No token credit is given for the CPU work. The generation rate uses the same elapsed time in both tables.

| Engine | P95 | P99 | Short P95 | Visible tok/s | Quality | Qualified on time | Good req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 2486.8 | 3063.7 | 875.3 | 521.8 | 1350/1996 (67.6%) | 1344 | 3.624 |
| vLLM draft 1 | 2576.0 | 3356.5 | 885.1 | 515.3 | 1347/1996 (67.5%) | 1333 | 3.607 |
| Wake FIFO | 2044.9 | 2545.8 | 722.9 | 508.2 | 1334/1996 (66.8%) | 1333 | 3.669 |
| Wake profile | 2086.9 | 2546.4 | 718.7 | 506.7 | 1334/1996 (66.8%) | 1334 | 3.591 |

**Wake FIFO.** Missed `floor.all`, `joint.all`, `joint.generation`, `base.goodput.all`, `base.goodput.generation`, `v1.goodput.all`, `v1.goodput.generation`. Joint wins against both controls in 1/6 full windows and 1/6 generation-only windows.

**Wake profile.** Missed `floor.all`, `joint.all`, `joint.generation`, `base.goodput.all`, `base.goodput.generation`, `v1.goodput.all`, `v1.goodput.generation`. Joint wins against both controls in 2/6 full windows and 2/6 generation-only windows.

The CPU lookup P95s for default, one-step, FIFO and profile were 3.65, 3.49, 3.69, 3.79 ms respectively. The class was declared by the caller. Free-form extraction still needs its own tests.

The full-workload 70% floor requires 1,398 passes. FIFO reached 1,334, leaving a gap of 64. All 333 lookups passed and just one of the 1,001 qualified generations was late. Faster scheduling alone cannot close the quality gap on these same outputs.

### Paired clocks

Each cell shows generation-only P95 / good requests per second in that minute. The peak column counts all arrivals in the busiest 400 ms.

| Minute | HTTP | Peak | Default | Draft 1 | FIFO | Profile |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 322 | 9 | 2359 / 2.544 | 2274 / 2.441 | 1786 / 2.663 | 1880 / 2.571 |
| 11 | 302 | 8 | 2388 / 2.659 | 2561 / 2.528 | 2129 / 2.496 | 2112 / 2.516 |
| 19 | 351 | 11 | 2587 / 2.975 | 2580 / 3.033 | 1961 / 2.869 | 2052 / 2.864 |
| 34 | 423 | 11 | 2708 / 3.323 | 3173 / 2.979 | 2301 / 3.277 | 2395 / 3.378 |
| 40 | 333 | 9 | 2755 / 2.862 | 2723 / 2.964 | 2159 / 2.890 | 2406 / 2.824 |
| 50 | 265 | 8 | 2570 / 2.103 | 2787 / 2.249 | 2213 / 2.145 | 2226 / 2.189 |

### Loss accounting

| Passed quality, independent of deadline | Default | Draft 1 | FIFO | Profile |
|---|---:|---:|---:|---:|
| lookup | 333/333 | 333/333 | 333/333 | 333/333 |
| short | 164/334 | 168/334 | 171/334 | 170/334 |
| medium | 433/665 | 434/665 | 421/665 | 420/665 |
| long | 420/664 | 412/664 | 409/664 | 411/664 |

A generation contributes to exactly one column below, starting with the first failed test. The last two columns are the only quality passes. A missing entailment can be either a content omission or an evaluator error.

| Engine | Capped | Under 32 | Topic | Support | Opposite | Late | On time |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 1 | 38 | 4 | 418 | 185 | 6 | 1011 |
| vLLM draft 1 | 2 | 31 | 2 | 432 | 182 | 14 | 1000 |
| Wake FIFO | 3 | 36 | 3 | 433 | 187 | 1 | 1000 |
| Wake profile | 0 | 35 | 3 | 423 | 201 | 0 | 1001 |

Against vLLM default, 853 generations were good and on time on both systems. FIFO alone passed 147 pairs and the reference alone passed 158. These are pooled counts. The adoption gate uses the median of per-minute rates.

Against vLLM draft 1, 847 generations were good and on time on both systems. FIFO alone passed 153 pairs and the reference alone passed 153. These are pooled counts. The adoption gate uses the median of per-minute rates.

## Can a scheduler learn useful lengths without a cap hint?

The new [online estimator](../src/api/remaining.py) hashes adjacent token pairs from the last 48 prompt tokens into 4,096 shared coefficients. It starts at 96 tokens, clips prediction to the legal range and uses a normalized residual update after completion, with a 160-token error cap. It stores no completed text. Coefficients are shared in this isolated single-tenant experiment, never persisted, and cleared before every minute. They are not a privacy guarantee. The active-job estimator still conditions on tokens already emitted. The existing bounded reorder policy cannot skip an older job more than five times.

| Admission estimator | Mean absolute error in visible tokens |
|---|---:|
| Always 512 | 395.3 |
| Rolling estimate, last 64 jobs plus two initial observations | 59.1 |
| Online token-pair model | 49.5 |

These paired errors cover 1663 profile admissions, using completed work rather than hypothetical uncapped continuations. The model advanced 54 admissions across 92 positions. Compared with FIFO, generation P95 changed +1.2%, short-generation P95 −0.6% and generation-only goodput −2.5%. This forecast is workload-specific and the repeated prompt structure favors pattern learning.

## Numerical sensitivity

FIFO and profile shared target precision and the same draft path. 945 of 1663 generated token sequences matched exactly. Among the 718 differences, 4 diverged at token one. Ignoring deadlines, 57 pairs passed only on profile and 57 only on FIFO. Arrival jitter, changes in batch composition and autoregressive amplification can all affect results. There is no identical-scheduler repeat here to isolate their effects.

For a [post-timing probe](../scripts/contract_drift.py) we took up to eight non-stop divergences by hashed request ID per minute and generation tier. Replay both projections at the same prefix, holding the BF16 hidden state fixed. The old rounded head agreed with the local FP64 rerank 93/138 times and FP32 output agreed 138/138 times. That local check reranks the union of the two top-eight candidate sets and the rounded winner. A separate full-prefix FP32 forward pass found a gap below 0.25 on 138 cases. The served FIFO and profile tokens agreed with that pass 70 and 68 times. These are selected disagreements. FP32 is a numerical reference only. [Observations](../reports/perf/contract_drift.json).

## Separate answer audit

The [review sampler](../scripts/contract_sample.py) selects two distinct requests per topic by hashed input IDs. The 48 entries cover 12 answers per engine and 16 per generation tier. A single AI reviewer (Codex, also involved in designing the tasks) rated the prompt and answer with engine and score hidden. No human panel. Three bits mark a correct causal explanation, a relevant requested detail and an unsupported assertion presented as fact. A clearly conditional suggestion is allowed. This secondary rubric checks more than entailment of one statement.

The review found a supported cause in 39/48, a relevant detail in 28/48 and unsupported assertions in 24/48. 18 met all three requirements. The frozen judge accepted 25 responses, including 15 that missed the stricter three-bit rubric. It rejected 17 answers where the reviewer found a correct cause. Differences in these definitions do not by themselves demonstrate a judge mistake. The review does not change a single primary label. [Review codes](../reports/perf/contract_labels.json).

One example explains why the extra review matters. A case describes one admission ticket with two extra stubs. The answer recognized duplicate counting but claimed that 100 tickets would yield 200 records if every original and every stub was counted. The correct number is 300. A judge that tests only the presence of the duplication claim does not check that example.

## What was held fixed

The previous [minute study](MINUTES.md) mixed task identity with the maximum allowed output length. A predictor could learn a different typical duration for each public cap. This run hides that signal by setting **512 tokens for every generation**. The requested length still appears in ordinary language. The [model request](../scripts/open_loop.py) contains only the input IDs, constant cap and request ID. The scheduling policy has no access to the task index, reference answer, evaluation threshold, future arrivals or source token counts.

- Clock source is the [Azure public conversation trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) described by Patel et al. in [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/). [Dataset license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). Rank complete minutes by peak occupancy in any half-open 400 ms interval within each of six chronological partitions. Take the second in each, breaking ties by earliest minute. This avoids the [previous six clocks](MINUTES.md). Each operation retains its original offset. These are stress windows from one trace, with no claim of statistical independence.
- Within each minute, rank source output lengths as in [the earlier layout](../scripts/minute_traces.py). Split the shortest third alternately into a key lookup and a short explanation, reversing the starting type on alternating windows. The other thirds request medium and long explanations. Context length from the trace affects the number of inventory rows. All text, tables and case IDs are synthetic. Input lengths do not replicate the source context distribution.
- [Lookup](../src/api/lookup.py) is an explicitly requested operation. The HTTP server validates every submitted row and returns a unique pair as JSON on CPU. Every arm uses exactly the same handler. A table read uses no model tokens, has no EOS, and is excluded from every generation-only and short-generation statistic. No hidden fallback or parsing of free-form user intent is involved.
- [Twenty-four new cases](../scripts/contract_tasks.py) describe fictional field observations in English or Chinese. They request an explanation and one practical detail. The text asks for 42, 78 or 140 English words, or 65, 115 or 205 Chinese characters. Twelve subjects per language recur. This is grounded explanation from short given notes. It does not measure the same skill as the ungrounded questions in the earlier report. No change in the aggregate percentages across these studies can be ascribed to one algorithm.
- One RTX 4080 Laptop 12 GB, i9-13900HX, Windows and WSL2. Same Qwen2.5-1.5B-Instruct BF16 target and 0.5B-Instruct assistant, greedy decoding and cache isolation as [the previous study](MINUTES.md#what-was-held-constant). Eight active slots, 16,384 target KV tokens, 16-token pages, 1,024 prefill budget and 2,048 context. One engine on the GPU at a time. Local non-streaming HTTP, pretokenized text, no retrieval. The shared table endpoint runs inside the same HTTP process. Clocks and thermals were not pinned. CPU-side development continued during the run.
- `base` is default vLLM scheduling under those shared limits. `v1` uses the native one-step draft model. Both Wake arms verify up to two candidates and keep the BF16 target output projection result in FP32 through greedy selection. Wake `precise` uses FIFO. `profile` adds the online policy. The engines differ in draft depth, admission, CUDA graphs, compiler choices and Transformers versions. This is a system-level comparison.
- The 12-request profile pilot and each worker's warmup are excluded. Block A runs v1, FIFO, profile, base on minutes 8, 19 and 40 in that order. Block B reverses the arms and uses minutes 50, 34 and 11. Every block/arm starts a fresh worker, resets before each minute and drains every response. The 24 trials contain 7,984 HTTP requests.

## Evaluation and decision

[Decision record](CONTRACT_PLAN.txt) · [Clock builder](../scripts/contract_traces.py) · [Independent scoring](../scripts/audit_contract.py) · [Verifier](../scripts/report_contract.py)

The plan and input bundle were hashed locally before timed serving. This is a local check, without an external timestamp. The plan digest begins `f8a1bfc0` and the bundle digest begins `62024632`. The original result files stay outside the checkout. The repository contains [anonymous vectors and counters](../reports/perf/contract.json). Outputs are linked by hash. A reader can recompute all rates and gates but cannot authenticate the original text from those hashes alone.

1. A lookup needs one valid JSON object with exactly the two matching integers. A model reply must stop naturally after at least 32 visible tokens. [Multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) must rank the correct summary strictly first among 12 in the same language. [Multilingual NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) must assign at least 0.5 entailment to the [designated claim](../scripts/contract_references.py) and less than 0.5 to its opposite. Only the answer is scored. Matched topic/answer pairs share one offline evaluation. The model name, scheduling policy and timings never enter these judges. The references are outside the serving process. Template reuse and evaluator errors limit generalization.
2. Latency runs from the scheduled arrival to the last response byte. Compute nearest-rank P95 per window, then take its median over the six windows. Pool counts for quality. The deadline is 1 second for a lookup or short generation, 4 seconds for medium, 8 seconds for long. Each window's goodput is the count of on-time qualified answers divided by the larger of 60 seconds and elapsed time to the last response. Use the **same denominator** for both views. No verification cost is included. Effective throughput measures how many answers would have qualified, without claiming an inline quality guarantee.
3. Require at least 70% overall quality, 90% on tables, 50% in each generation tier, no empty replies or transport failures. Quality deficits against either control must stay within 3 percentage points overall and 5 points by task class, full window and generation pool. Allow no more than 5% higher median short-generation P95.
4. Require more than 5% lower median P95 and more than 5% higher median goodput against **each** control, plus simultaneous strict advantages on both measurements against both controls in at least five of six windows. Test these requirements twice, once on all traffic, once on generation alone. The previously strongest Wake FIFO is primary. The new profile cannot substitute for it after evaluation.

## Reproduce

With Python 3.11+ these checks use only the standard library, from the repository root. The normal commands validate integrity and calculations. Add `--require-pass` to the first command for a deployment gate, which also returns a failure when performance misses the target.

```bash
python -m scripts.report_contract
python -m scripts.contract_drift
python -m scripts.review_contract --check
python -m scripts.contract_sample --labels reports/perf/contract_labels.json
```

For a full replay use the [same two isolated Python environments and local checkpoints](NATURAL.md#reproduction). Set `W` and `V` to absolute Python executable paths. Set `MODEL`, `DRAFT`, `E5` and `NLI` to the local model directories. Use an idle GPU and one new private output path per run. The [runner](../scripts/run_contract.sh) packages the measured worker commands and mirrored order. It only binds a local port and does not fetch dependencies or model files.

```bash
# Download once to an existing private directory outside the repository.
export SOURCE="$HOME/bench-data/AzureLLMInferenceTrace_conv.csv"
curl -fLsS https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv -o "$SOURCE"
bash scripts/run_contract.sh --check
RUN="$HOME/bench-data/new-pilot" bash scripts/run_contract.sh --pilot
export RUN="$HOME/bench-data/new-study"
bash scripts/run_contract.sh --run
python -m scripts.report_contract --report "$RUN/results.json" --source "$SOURCE"
python -m scripts.review_contract --report "$RUN/results.json" --output "$RUN/view.html"
"$W" -m scripts.contract_drift --model "$MODEL" --trace "$RUN/contract.json" --raw "$RUN/raw" --data "$RUN/results.json" --report "$RUN/drift.json"
"$W" -m scripts.contract_sample --model "$MODEL" --trace "$RUN/contract.json" --raw "$RUN/raw" --sheet "$RUN/private.jsonl"
```

Fresh greedy completions may differ. Rate the new sheet separately. Fill the three-bit values in the generated `private.labels.json` and pass it to the sample tool with `--labels` and the new `--report` path. Historical review labels are tied to the recorded run. Keep private responses, credentials, logs and model weights out of the repository.
