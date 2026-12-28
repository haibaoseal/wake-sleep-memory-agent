# Natural stopping and burst traffic on a single GPU

The long-answer timings favored staged Wake against default vLLM on all six trials. On mixed jobs the timing margin narrowed when we restored the real arrival gaps. **Under Azure bursts, median P95 fell 5.3% and throughput rose 8.7% vs default vLLM, but both improved together on only four of six trials.** The threshold was five. Keep the neural path experimental.

[Primary data](../reports/perf/natural.json) · [Follow-up](#can-queue-order-help) · [Quality](#what-the-answers-contain) · [Protocol](#protocol) · [Reproduction](#reproduction)

## Paired measurements

One 12 GB RTX 4080 Laptop, a 1.5B target, a 0.5B assistant, five engines and six paired trials for each workload. A trial contains 24 scheduled HTTP requests. **The cells show median trial P95 in milliseconds / median visible tokens per second**. Times include waiting until the last response byte. Long answers have a 512-token cap. The other two columns replay the same mix of requests capped at 128, 256 and 512 tokens.

| Engine | Long answers, 8/s | Mixed, even spacing | Mixed, Azure bursts |
|---|---:|---:|---:|
| `staged` | 7,224.3 / 913.9 | 6,337.3 / 722.9 | 6,956.4 / 681.4 |
| `fixed2` | 7,112.3 / 902.5 | 7,560.7 / 612.7 | 7,918.2 / 598.3 |
| `base` | 9,186.1 / 780.0 | 7,385.1 / 630.6 | 7,348.8 / 626.8 |
| `v1` | 8,995.4 / 770.5 | 7,663.8 / 596.6 | 8,271.8 / 584.5 |
| `v2` | 14,273.1 / 546.3 | 9,334.1 / 511.4 | 9,252.2 / 508.3 |

- `staged` is the candidate. It verifies at most two proposals per cycle and stages long prefixes in bounded packets. `fixed2` uses the same EOS-aware verifier with the earlier all-or-skip policy. The assistant has no work to stage on the short prompts of the essay group, so small differences between these two arms on essays measure run variability.
- `base` is default non-speculative vLLM within the shared budget. `v1` and `v2` use native vLLM small-model drafting, one or two steps.
- The three delta columns below list **P95 reduction / throughput gain** vs the column reference, based on ratios of medians. Positive numbers favor Wake. A joint win requires both metrics ahead of all three vLLM variants on exactly the same schedule.

| Workload | vs base | vs v1 | vs v2 | Joint wins | Timing | All gates |
|---|---:|---:|---:|---:|---|---|
| Long | +21.4% / +17.2% | +19.7% / +18.6% | +49.4% / +67.3% | 6/6 | pass | pass |
| Paced | +14.2% / +14.6% | +17.3% / +21.2% | +32.1% / +41.3% | 5/6 | pass | miss |
| Azure | +5.3% / +8.7% | +15.9% / +16.6% | +24.8% / +34.1% | 4/6 | miss | miss |

![Azure arrival offsets and paired latency versus throughput gains](natural.png)

**Overall gate — miss.** Long answers cleared the primary engineering checks. The additional claim test found a gap even on that workload. Both mixed workloads failed quality checks across the engines. Treat the throughput measurements as the cost of generating text. They cannot establish how many useful answers a production service would deliver.

- **Long** — all conditions met.
- **Paced** — topic score below 75%, first-line accuracy below 60%.
- **Azure** — fewer than five simultaneous wins, topic score below 75%, first-line accuracy below 60%, cap rate rose by over 5 pp vs `v2`.

## Where the candidate helps

The [earlier study](ISOLATED.md) forced every open response to 64 tokens. This study enables both Qwen stop IDs (151643 and 151645) on target and baseline. [The GPU verifier](../src/wake_engine/neural_draft.py) computes the first disagreement per row, then checks for a target stop **only inside that committed prefix**. A draft stop can be rejected. A later target stop after a rejection is unreachable. Stopped rows are removed and their private pages released. Other rows advance independently, and the output excludes the stop ID. The client counts actual visible IDs rather than requested capacity.

After a large prefill, the assistant may be missing more than one 1,024-token packet across the live batch. The earlier fixed-depth policy skipped speculative decoding in that situation. More target steps could grow the missing prefix until a row finished. The new path packs up to 1,024 already known tokens from those rows into an extra assistant pass on the existing CUDA stream. It borrows only pages already assigned by the target. A separate staging buffer and the normal target readback protect in-flight copies. No extra host decision is needed. This can add GPU work, especially for short completions.

| Workload | Bypasses, old → new | Verification calls, old → new | Staged tokens | vs old P95 / throughput | Paired wins |
|---|---:|---:|---:|---:|---:|
| Long | 0 → 0 | 3,620 → 3,617 | 0 | -1.6% / +1.3% | 2/6 |
| Paced | 2,982 → 2 | 122 → 2,428 | 66,560 | +16.2% / +18.0% | 6/6 |
| Azure | 3,025 → 1 | 199 → 2,602 | 71,680 | +12.1% / +13.9% | 6/6 |

The first burst block illustrates the failure. Wake without staging bypassed drafting 556 times and verified one packet. With staging, the assistant processed 15,360 missing tokens in 15 packets, verified 442 times and had zero bypasses. At that same arrival pattern Wake reached 667 tokens/s and 7,531 ms P95 vs 605 tokens/s and 7,129 ms for default vLLM. More work done on the GPU did not ensure a shorter tail. Among other differences, the job at zero-based position 21 returned 433 tokens on Wake and 303 on base. The systems received the same caps and inputs but did not have to return equal lengths.

## What the answers contain

The independent encoders process the entire answer after timing. Below, cosine measures relevance to the intended description. Topic hits count strict top-1 retrieval over 12 descriptions in the requested language. The number column checks the exact stock calculation on the first line. The last column counts support for the designated essay claim with no foil support, using a separate entailment model. Each workload contains 144 responses per arm, including repeated topics.

| Workload | Arm | Mean cosine | Topic hits | Exact number | Claim supported | Natural stops |
|---|---|---:|---:|---:|---:|---:|
| Long | `staged` | 0.8875 | 144 | — | 75 | 125 |
| Long | `fixed2` | 0.8875 | 144 | — | 74 | 126 |
| Long | `base` | 0.8874 | 144 | — | 91 | 131 |
| Long | `v1` | 0.8885 | 144 | — | 72 | 126 |
| Long | `v2` | 0.8857 | 144 | — | 89 | 130 |
| Paced | `staged` | 0.8637 | 78 | 0 | — | 48 |
| Paced | `fixed2` | 0.8638 | 78 | 0 | — | 51 |
| Paced | `base` | 0.8629 | 79 | 0 | — | 49 |
| Paced | `v1` | 0.8625 | 82 | 0 | — | 49 |
| Paced | `v2` | 0.8630 | 78 | 0 | — | 52 |
| Azure | `staged` | 0.8637 | 79 | 0 | — | 44 |
| Azure | `fixed2` | 0.8632 | 82 | 0 | — | 50 |
| Azure | `base` | 0.8631 | 76 | 0 | — | 47 |
| Azure | `v1` | 0.8635 | 79 | 0 | — | 49 |
| Azure | `v2` | 0.8636 | 80 | 0 | — | 54 |

The NLI polarity control preferred the presented statement to its opposite on 48/48 probes. All five engines chose the intended topic on every long answer. Yet the designated claim had support on only 75/144 answers from staged Wake compared with 91/144 from default vLLM. On paired prompts the judge marked 60 as supported by both, 31 only by default vLLM, 15 only by Wake and 38 by neither. Default vLLM led in five rounds with one tie. The rounds reused 24 topics. This warrants human review before drawing any conclusion about equivalence.

**Is the zero a formatting problem?** No engine returned the requested bare number on the first line of any mixed answer. A separate [post-hoc inventory audit](../reports/perf/inventory.json) searched the first 384 characters for explicit availability labels or subtraction equations with the correct inputs. Conflicting or absent values stay unknown. Across 144 Azure responses, staged Wake had 37 correct extracted values, 12 equal to the reserved amount, 21 other errors and 74 unknowns. Default vLLM had 42, 9, 21 and 72 respectively. These patterns reveal errors beyond formatting, but the [extractor](../scripts/inventory_diagnostic.py) has limited coverage. The original scores stand.

### How many responses clear several checks at once?

These supplementary checks were added after timing started. The strict number column uses the requested first line. The next two look at the first run of digits or any run of digits in the text. They can count coincidental matches and never override the strict test. The combined column requires the exact first line, the correct semantic topic and a natural stop. The last column divides this count by each trial’s full duration and reports the median across the six trials. Each arm has 144 responses per load.

| Load | Arm | Exact first line | First integer | Anywhere | Combined | Combined/s |
|---|---|---:|---:|---:|---:|---:|
| Paced | `staged` | 0 | 0 | 51 | 0 | 0.000 |
| Paced | `fixed2` | 0 | 0 | 52 | 0 | 0.000 |
| Paced | `base` | 0 | 0 | 53 | 0 | 0.000 |
| Paced | `v1` | 0 | 0 | 56 | 0 | 0.000 |
| Paced | `v2` | 0 | 0 | 51 | 0 | 0.000 |
| Azure | `staged` | 0 | 0 | 49 | 0 | 0.000 |
| Azure | `fixed2` | 0 | 0 | 51 | 0 | 0.000 |
| Azure | `base` | 0 | 0 | 58 | 0 | 0.000 |
| Azure | `v1` | 0 | 0 | 54 | 0 | 0.000 |
| Azure | `v2` | 0 | 0 | 49 | 0 | 0.000 |

### Actual response lengths

| Candidate load | ≥128 tokens | ≥256 tokens | Exactly 512 | Median length | Cap reached | Max trial launch-lag P95 |
|---|---:|---:|---:|---:|---:|---:|
| Long | 144 | 141 | 19 | 373.0 | 19 | 1.60 ms |
| Paced | 129 | 81 | 23 | 256.0 | 96 | 1.44 ms |
| Azure | 131 | 83 | 23 | 256.0 | 100 | 6.17 ms |

| Azure requests by cap | Natural stops / 48 | Median length | Pooled P95 | Default vLLM pooled P95 |
|---|---:|---:|---:|---:|
| 128 | 11 | 128.0 | 5,115.0 ms | 5,111.5 ms |
| 256 | 8 | 256.0 | 6,033.0 ms | 6,185.4 ms |
| 512 | 25 | 499.0 | 7,881.1 ms | 8,585.5 ms |

This last table pools the six windows within each cap. It is diagnostic. The primary timing gate uses medians of the six trial P95s. A response that hits its cap can be incomplete even if its topic is correct.

## Can queue order help?

A second experiment began after inspecting three primary burst windows. The four slowest responses in each of those three windows all had a 512-token allowance. We tested an [optional refill policy](../src/api/bounded_refill.py) on the **second-ranked**, disjoint block from each of the same six partitions. These six blocks begin at rows 168, 6,168, 9,024, 12,768, 14,280 and 16,176. They reuse the task families with changed ledger values and shuffles. The follow-up bundle SHA-256 is `37900e076a2886aa368676ec086b53fd3f462c62cb55ab9530c629061ff5bf83`. The follow-up cannot change the primary verdict.

Only when refilling an active batch, `early` considers up to six already arrived requests within 1.2 seconds of the oldest one. It maximizes the declared output cap minus 192 tokens per second of arrival gap. At most three later jobs may pass any waiting request. Existing admission, cancellation and timeout checks still apply. There is no intentional delay. The other Wake arm uses staged inference with FIFO. Here the original gates apply against `base` and `v1`. For adoption we additionally require over 5% lower overall P95 vs FIFO, at most 3% lower token throughput and no more than 20% worse median P95 for the 128-token class.

| Follow-up arm | P95 ms | Tokens/s | P95 ms at cap 128 | Cosine | Topic hits / 144 | Exact number / 144 | Natural stops / 144 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `early` | 6,369.4 | 708.4 | 5,307.1 | 0.8620 | 71 | 0 | 47 |
| `staged` | 6,725.5 | 660.5 | 4,617.0 | 0.8620 | 69 | 0 | 54 |
| `base` | 7,708.9 | 603.4 | 4,694.2 | 0.8611 | 67 | 0 | 51 |
| `v1` | 8,426.6 | 572.9 | 5,651.0 | 0.8608 | 65 | 0 | 48 |

[Follow-up data](../reports/perf/burst_refill.json). The refill policy advanced 36 requests across 99 queue positions. Compared with FIFO, P95 fell 5.3% and throughput rose 7.3%. The 128-token class paid 14.9% more at P95. Both metrics beat both vLLM controls on 5/6 matched windows. The vLLM comparison recorded topic score below 75%, first-line accuracy below 60%. **Adoption gate — miss.** Against default vLLM, median P95 fell 17.4% and output throughput rose 17.4%. Against staged FIFO, both metrics improved together on just 3/6 schedules. The short-request slowdown stayed below the declared 20% ceiling, but it is large enough to matter for interactive tasks. Keep FIFO as the default.

**Follow-up data issue.** On decoding the frozen inputs we found two ledger records with the target job ID on 14/144 follow-up tasks. In the primary experiment all 144 inventory tasks had a single matching record. For the follow-up, the distractor range overlapped the new target IDs. All arms received identical inputs. We kept all requests in the timings and original gates. As a separate sensitivity check we removed the 14 ambiguous prompts from quality scoring only. Among the remaining 130, topic hits were 63 for `early`, 62 for `staged`, 61 for `base` and 59 for `v1`. Exact first-line numbers were **0/130 on every arm**. The [follow-up verifier](../scripts/report_burst_refill.py) records the position mask and recomputes these counts. The generator now avoids these collisions by default.

## Protocol

The [primary bundle](../scripts/natural_traces.py) is frozen at SHA-256 `7a476dc6001a6a9db71de6de206f31fb8cf52c905312b5085fd5e0f8b217c298`. It contains 18 open-loop trials, six per workload. Every engine received the same ordered token IDs, requested limits and arrival offsets. There was no feedback from completions into the arrival stream, and no cross-request prompt cache, retrieval, history matching or output reuse. Only the frozen, local benchmark worker uses the small model.

### Where the arrivals came from

We used [Microsoft Azure public LLM conversation traces](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), with attribution to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, [Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/). The original trace data are available under the [Azure dataset license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). The [CSV](https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv) has 19,366 rows with timestamp, context length and generated length. The public results include selected relative times and lengths. Private user text was unavailable.

- Group consecutive records into blocks of 24 from row zero. Split the 806 complete blocks into six chronological partitions. Take the first block with the most arrivals in any half-open 400 ms interval in each partition. This selects **stress windows**, so conclusions do not estimate a random hour of production traffic.
- **Azure timing** preserves all 24 arrival offsets in each block at their original scale, relative to the first arrival. The six blocks start at zero-based rows 2,304, 5,904, 6,768, 10,080, 13,008 and 18,744. The busiest 400 ms intervals contain 9, 11, 12, 11, 9 and 10 starts. **Paced** uses the identical tasks in the identical order over each block's original span, with even spacing. These two workloads separate burst timing from task mix.
- Privacy-safe [bilingual tasks](../scripts/natural_tasks.py) replace the unknown customer requests. In each block, output-length ranks determine eight limits each of 128, 256 and 512, with stable ties. Only the load generator sees source lengths. The scheduler sees a caller's declared cap, never that request's realized output length. Prompts embed a shuffled inventory ledger with one job, complete distractor records and an operations question. We target the source context up to 1,024 tokens, preserving the minimum complete task when a source context is shorter. Both sizes and content are proxies.
- **Long answers** uses 24 open explanatory questions in Chinese and English at 8 starts/s, with a 512-token cap. Each round changes the order. These are synthetic arrivals. Repeated prompts in all workloads provide controlled comparisons, and do not represent thousands of independent topics.

### Conditions and decision rule

One RTX 4080 Laptop (12 GB), WSL2 on Windows, i9-13900HX. BF16 Qwen2.5-1.5B-Instruct target, Qwen2.5-0.5B-Instruct draft, the [same weights and local stacks](ISOLATED.md#workload-and-fairness) as the short-output study. Temperature zero, repetition penalty one. Private KV capacity 16,384 tokens per model in 16-token pages, eight active slots, max context 2,048, configured packet budget 1,024. The application API remains unchanged. `base` uses vLLM 0.23.0's non-speculative scheduling within these common limits. `v1` and `v2` use its native draft model at the indicated maximum depths. vLLM disables asynchronous scheduling for this draft method and disables pinned host memory under WSL. The cap on simultaneous requests and KV capacity is matched. Total reserved memory and internal scheduling differ. These numbers do not generalize to unbounded vLLM configurations.

P95 is the nearest-rank end-to-end latency from **planned arrival** through the last byte of the loopback HTTP response. With 24 jobs this is the second-slowest request, making the estimate sensitive to individual long answers. It includes client launch lag, queueing, prefill and the full decode. The driver sends pretokenized inputs to a shared non-streaming shim. Output throughput counts emitted IDs excluding the two stop IDs divided by the interval from schedule origin to the final response. Completions/s count all valid HTTP responses, including those hitting the requested length. Neither metric is a sustained capacity or time-to-first-token measurement.

The primary candidate and gates were specified locally before timing. There is no external registration. For each workload independently:

1. Compare medians of six trial P95s and six trial throughputs. The candidate must improve **both by more than 5%** against **each** vLLM control. On at least five of the same six schedules it must beat every control on both metrics, even before considering quality.
2. No missing, empty, failed or over-limit responses. Against every control, median completed requests/s must stay at least 97%, visible token count within ±10%, and cap-hit rate no more than five percentage points higher. These checks guard against hiding a slow service behind different stopping behavior.
3. Against every control, allow at most 0.01 lower mean semantic cosine and 5 percentage points lower topic recovery and inventory accuracy. Require ≥75% topic recovery and ≥60% exact inventory accuracy from the candidate. Inventory applies only to mixed cases.
4. Every workload must pass every condition. Six window pairs are an engineering check with limited power. Paired wins and descriptive medians do not prove statistical superiority. Graph capture overhead for new shapes remains in timed runs. Blocks were reversed to reduce ordering effects. Clock speed, thermal state and desktop activity were not locked.

### Independent offline assessment

After the last timed worker exits, the [scorer](../scripts/audit_natural.py) strips engine labels, deduplicates identical task and answer combinations and evaluates them in hash order. Neither evaluator generates the completions or runs on the GPU during the benchmark. Per-request score vectors are linked to trace and output hashes. The scorer does not use vLLM's output as a gold answer.

- **Relevance.** [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) compares every decoded answer with 12 same-language, same-workload reference descriptions written separately from the prompts. Each side uses the symmetric `query: ` prefix and masked mean pooling. Long answers are split into successive non-overlapping chunks that fit the 512-token encoder, normalized, then combined by token count and normalized again. Top-1 requires the intended description to win strictly. A high score indicates topical similarity. Copying keywords can still score well.
- **Exact quantity.** The mixed tasks ask for a separate first line equal to stock minus reserved for a specific job. The check requires decimal digits exactly matching that integer after stripping surrounding whitespace. A misplaced but correct answer also fails. This tests retrieval, arithmetic and formatting jointly.
- **Claim support.** As an additional diagnostic decided after timing began, [multilingual mDeBERTa NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) tests whether each essay supports one [relevant claim versus a contrasting foil](../scripts/natural_claims.py). Each premise window covers 448 evaluator tokens, with 64-token overlap. Use the largest entailment probability per claim over all windows. Support means ≥0.5 for the intended claim and <0.5 for the foil. The sanity test compares each hypothesis and its opposite using the text of that hypothesis as the premise. This checks polarity on easy controls. A topic can admit a sound answer without the proposed claim. These diagnostics are neither a human rating nor a proof of factual correctness and cannot alter the gates.

## Reproduction

The [main trial data](../reports/perf/natural.json) and [held-window data](../reports/perf/burst_refill.json) include per-request timings, output lengths, stop categories, evaluator scores, scheduler counters and hashes. The prompts, task generator and references are public. The repository excludes generated text, model weights, user paths and raw worker logs. To recompute the tables and verdicts from the published vectors, use Python 3.11 or later. No inference dependencies are required for these three commands.

```bash
python -m scripts.report_natural
python -m scripts.report_burst_refill
python -m scripts.inventory_diagnostic
# Optional figure, with matplotlib and Pillow
python -m scripts.plot_natural --out /tmp/natural.png
```

For a fresh GPU run, start from the [two Python environments](ISOLATED.md#reproduce) and frozen local checkpoints. Set `W` to the Wake interpreter, `V` to the vLLM interpreter, `MODEL` and `DRAFT` to the BF16 model directories, and `RUN` to a fresh private workspace. Set `E5` and `NLI` to local folders with tokenizer/config files and safetensors from the following exact revisions. The scoring script checks the weight hashes.

| Evaluator | Hugging Face revision | SHA-256 of weights |
|---|---|---|
| [E5 small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477` |
| [NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c) | `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` | `65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e` |

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$RUN/raw" "$RUN/burst"
curl -fLsS https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv -o "$RUN/chat.csv"
echo "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8  $RUN/chat.csv" | sha256sum -c -
"$W" -m scripts.natural_traces --model "$MODEL" --source "$RUN/chat.csv" --trace "$RUN/natural.json"
"$W" -m scripts.natural_traces --model "$MODEL" --source "$RUN/chat.csv" --trace "$RUN/second.json" --second --reproduce-legacy-ids
```

The legacy ID option is only for reproducing the published second bundle. Omit it in new experiments. The generator now replaces a distractor that would duplicate the target ID with 999. This changes the follow-up hash, so a new study must define its own bundle, quality mask and reporting contract.

Use a fresh worker process for every entry in the table, on one GPU at a time. With both terminals in the repository root, run the worker in terminal one. Use the corresponding client in terminal two, then shut the worker down before proceeding. Every block warms a single request, a wave and a short priming trial. These are excluded. Each timed trial starts with private empty KV. Never put the benchmark endpoints on a public interface.

| Experiment | First block | Reverse block |
|---|---|---|
| Primary | `v1 fixed2 base staged v2` | `v2 staged base fixed2 v1` |
| Follow-up | `base early staged v1` | `v1 staged early base` |

```bash
# Terminal 1. Set ARM for each fresh process.
ARM=v1
PY="$W"
MODULE=scripts.isolated_worker
case "$ARM" in
    base|v1|v2) PY="$V" ;;
    early) MODULE=scripts.burst_worker ;;
esac
"$PY" -m "$MODULE" --engine "$ARM" --model "$MODEL" --draft "$DRAFT" --natural

# Terminal 2. Pick one matching line per worker. Bash brace expansion is required.
"$V" -m scripts.open_loop --trace "$RUN/natural.json" --output "$RUN/raw" --seeds 1100{1..3} 1120{1..3} 1140{1..3}
"$V" -m scripts.open_loop --trace "$RUN/natural.json" --output "$RUN/raw" --seeds 1110{1..3} 1130{1..3} 1150{1..3} --reverse
"$V" -m scripts.open_loop --trace "$RUN/second.json" --output "$RUN/burst" --seeds 12003 12203 12403
"$V" -m scripts.open_loop --trace "$RUN/second.json" --output "$RUN/burst" --seeds 12103 12303 12503 --reverse
```

After both blocks of each experiment, stop all workers and score only that experiment. The scorer creates a new directory and the exporter refuses to overwrite reports.

```bash
"$W" -m scripts.audit_natural --model "$MODEL" --e5 "$E5" --nli "$NLI" --trace "$RUN/natural.json" --raw "$RUN/raw" --scores "$RUN/scores"
python -m scripts.report_natural --source "$RUN/chat.csv" --trace "$RUN/natural.json" --raw "$RUN/raw" --scores "$RUN/scores" --report "$RUN/main-summary.json"
"$W" -m scripts.inventory_diagnostic --model "$MODEL" --raw "$RUN/raw" --input "$RUN/main-summary.json" --report "$RUN/inventory.json"

"$W" -m scripts.audit_natural --model "$MODEL" --e5 "$E5" --nli "$NLI" --trace "$RUN/second.json" --raw "$RUN/burst" --scores "$RUN/second-scores"
python -m scripts.report_burst_refill --source "$RUN/chat.csv" --trace "$RUN/second.json" --raw "$RUN/burst" --scores "$RUN/second-scores" --report "$RUN/second-summary.json"
```

Run either CPU report command with `--source "$RUN/chat.csv"` to independently recover the chosen windows from the original dataset. The public checks verify arithmetic, schedules, coverage, counter consistency and score pairings. Independently recreating the score vectors requires generated outputs. Kernel order, batch shapes and floating-point choices can change the winning token and subsequent sequence length, even with greedy decoding.
