# Minute-scale bursts and quality-qualified throughput

**The predicted scheduler did not clear the quality and throughput gates.** It beat both vLLM controls on scheduled P95 and deadline-qualified requests per second in five of six windows. Goodput improved 4.4% against default vLLM and 2.9% against one-step drafting. We required more than 5% against each. The best quality rate in any arm was 48.7%, below the 70% floor. Keep the new modes experimental.

[Offline viewer](Minute-Review.html) · [Full minute vectors](../reports/perf/minutes.json) · [Decision rule](#decision-rule) · [Reproduce](#reproduce-and-inspect)

## Six matched minutes

The main study covered 8,492 measured requests across four systems on one RTX 4080 Laptop. Each system served the same 2,123 prompts. Each latency and rate below is a median of six per-minute measurements. Quality and counts pool all six minutes. Only a natural, qualifying answer within its deadline counts toward goodput.

| Arm | P95 ms | Short P95 ms | P99 ms | Visible tok/s | Quality | On time & correct | Good req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM default | 2330.5 | 379.2 | 3080.2 | 481.4 | 46.3% | 983 | 2.660 |
| vLLM draft 1 | 2311.7 | 425.6 | 3041.0 | 473.9 | 46.6% | 987 | 2.699 |
| Wake FIFO | 1924.8 | 163.7 | 2484.9 | 471.0 | 48.7% | 1033 | 2.856 |
| Wake predicted | 1948.6 | 161.3 | 2440.7 | 471.6 | 47.9% | 1016 | 2.777 |

**All requirements met — no.** Unmet checks in the [verifier](../scripts/report_minutes.py) — `base.goodput`, `quality`, `quality_128`, `quality_256`, `v1.goodput`.

Compared to default vLLM, predicted Wake cut median P95 by 16.4% and short-request P95 by 57.5%. Its raw token rate was 2.0% lower. Every qualifying Wake answer already met its deadline. The main constraint on useful work was answer content. For example, the predicted worker returned 535 valid stock records but only 319 matched the requested rows.

Each cell below is the scheduled end-to-end P95 in milliseconds / good requests per second. A joint win compares the same arrival window against both vLLM variants. These windows share subject matter and a single test machine.

| Start minute | Requests | Peak / 400 ms | vLLM default | vLLM draft 1 | Wake FIFO | Wake predicted |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 329 | 9 | 2337 / 2.415 | 2231 / 2.477 | 1846 / 2.695 | 2063 / 2.623 |
| 9 | 298 | 8 | 2551 / 2.203 | 2422 / 2.158 | 2003 / 2.323 | 2042 / 2.297 |
| 22 | 408 | 12 | 2010 / 3.243 | 2281 / 3.188 | 2089 / 3.374 | 2013 / 3.226 |
| 29 | 453 | 11 | 2324 / 3.363 | 2343 / 3.342 | 1825 / 3.461 | 1757 / 3.433 |
| 45 | 375 | 10 | 2564 / 2.904 | 2349 / 2.921 | 2084 / 3.016 | 1884 / 2.931 |
| 55 | 260 | 10 | 1885 / 1.745 | 2004 / 1.843 | 1813 / 1.949 | 1813 / 1.958 |

## Does estimated length help?

The [scheduler](../src/api/remaining.py) stores at most 64 completed lengths per declared cap, clearing them each minute. For an active request at prefix length p, keep completed lengths n ≥ p. The estimate is the sum of (n − p) plus (cap − p), divided by the number of surviving samples plus two. Round to the nearest token, reserving at least one until completion. This adds two initial observations at half the remaining cap. The forecast uses no text or response identifiers.

When a slot opens, scan at most twelve pending requests. Prefer shorter estimated work with a prompt-length charge of one per 16 input tokens and an arrival-gap charge of 75 per second. Require an improvement of more than 12 cost units, rising to 40 if a live job has fewer than 16 predicted tokens left. Do not cross a cancellation, backend boundary, 1.5-second arrival gap or a job already passed five times. There is no deliberate batching delay or preemption.

| Measurement | Count | MAE at full cap | Forecast MAE |
|---|---:|---:|---:|
| Admission | 2123 | 217.2 | 30.6 |
| Still active after ≥32 tokens | 1352 | 270.0 | 44.0 |

Errors are tokens of visible work, including cap-censored completions. The second row uses the first still-live observation after at least 32 tokens. The comparator always forecasts the remaining allowance. The scheduler promoted 52 admissions over 79 queue positions. Compare to Wake FIFO for the incremental effect. Prediction reduced median short P95 by only 1.5% vs FIFO. Overall P95 rose 1.2% and goodput dropped 2.8%. Only 1/6 schedules improved on both measures versus FIFO. The other Wake arm had 7.4% and 5.8% higher median goodput than default and one-step vLLM, respectively, with 5/6 same-window double wins. FIFO was the control. Its aggregate advantage does not rescue the primary result, and the quality floor still fails.

## Answer quality

| Arm | Stock | Medium | Long | Total | Natural stops | Quality passes past deadline |
|---|---:|---:|---:|---:|---:|---:|
| vLLM default | 305/709 | 303/708 | 375/706 | 983/2123 | 2117 | 0 |
| vLLM draft 1 | 304/709 | 305/708 | 380/706 | 989/2123 | 2121 | 2 |
| Wake FIFO | 320/709 | 320/708 | 393/706 | 1033/2123 | 2121 | 0 |
| Wake predicted | 319/709 | 320/708 | 377/706 | 1016/2123 | 2123 | 0 |

Under this contract each stock task checks the two source fields instead of asking for arithmetic and a written plan together. It is not a direct continuation of the earlier stock score. The new deadlines, data mix and 60-second windows also preclude direct speed ratios against NATURAL.

### Was the right ledger row selected?

| Arm | Invalid record | Wrong pair | Matches a different row | Faithful & stopped |
|---|---:|---:|---:|---:|
| vLLM default | 175 | 229 | 6 | 305 |
| vLLM draft 1 | 172 | 233 | 6 | 304 |
| Wake FIFO | 172 | 217 | 4 | 320 |
| Wake predicted | 174 | 216 | 4 | 319 |

After inspecting the scores, we added a [typed lookup diagnostic](../scripts/ledger_control.py). It reads the actual prompt IDs and checks the supplied table against the [unique-key parser](../src/evidence.py). It recovered the expected fields on 709 distinct inputs. Another-row matches are a subset of wrong pairs. They suggest a selection error but cannot identify its cause. The parser requires an explicit schema and key. It is outside the benchmark and does not rescue a model response. [Counts](../reports/perf/ledger_control.json).

### Same-ledger follow-up

We kept the original [144 unambiguous ledgers](NATURAL.md#what-the-answers-contain) and target job IDs, removed the planning instructions, and ran two new untimed prompts on Wake FIFO with 128-token limits. The [direct subtraction prompt](../scripts/stock_probe.py) returned 143 integer-shaped answers and 2/144 correct, naturally stopped answers. Asking for the two operands yielded 110 valid records, with 37/144 correct after deterministic subtraction. The second method gained 37 cases and lost 2 on the same jobs. This comparison only concerns the isolated quantity subtask. Neither method creates or validates a full operating plan. [Paired results](../reports/perf/stock_probe.json).

### Prompt format investigation

This was triggered after we saw that 71/216 wrong pairs from predicted Wake matched the numeric illustration exactly. Only 4/216 matched another complete row. A copied pair is an observation, not proof of why the model returned it.

We isolated all 709 short requests on Wake FIFO, with one request every 40 ms. The first two prompts alternate block order by minute and run without intervening model changes. A third prompt uses a fresh worker and was designed **after** inspecting the names-only responses. All three preserve the ledger and target key. The third variant starts the assistant response with the fixed string `{"stock":` and joins that prefix to the generated suffix before strict parsing. No field value is supplied. These are post-hoc quality controls, not additional primary timing trials.

| Request and parsing contract | Correct / 709 | Invalid or capped | Other errors |
|---|---:|---:|---:|
| Numeric illustration, strict JSON | 317 | 177 | 215 |
| Field names only, strict JSON | 0 | 709 | 0 |
| Same field-name responses, one fenced block | 654 | 1 | 54 |
| Field names plus assistant prefix, strict JSON | 632 | 2 | 75 |

The [paired file](../reports/perf/prompt_ablation.json) also records a diagnostic that separately parses a single complete Markdown JSON block. No embedded snippets, extra prose, or trailing instructions are accepted. The separately declared prefix raised the strict count from 317 to 632 (44.7% to 89.1%) in this exploratory comparison. The fenced-block result (92.2%) reinterprets the names-only output with a different interface contract. It cannot replace the strict score of zero. For keyed structured tables, prefer deterministic selection when the schema is known. Other workloads, formats and serving stacks need independent tests.

## Numerical replay

Wake keeps the target weights and activations in BF16. Its [optional output projection](../src/wake_engine/packed_generation.py) returns the matrix product in FP32 before GPU argmax. It keeps the original weights, consumes no additional synchronization, and may increase temporary memory. The assistant stays unchanged. This prevents rounding at the head from turning nearby logit values into artificial ties. It cannot by itself remove earlier reductions or differences in batch shapes.

| vs default vLLM | First ID identical | Full sequence identical | Mean identical prefix on unequal pairs |
|---|---:|---:|---:|
| vLLM draft 1 | 2094 | 1319 | 64.2 |
| Wake FIFO | 1985 | 868 | 28.8 |
| Wake predicted | 1982 | 860 | 29.5 |

Each comparison has 2,123 pairs. For a [separate precision probe](../scripts/probe_precision.py) take the first twelve non-stop disagreements per cap per minute between predicted Wake and default vLLM, or fewer if unavailable. On 213 shared prefixes, recompute hidden states with Hugging Face SDPA in BF16. Using those identical states, 95 old heads had a tied maximum and 59 winners changed with FP32 output. The old and new winners matched a local FP64 dot-product check on 154 and 213 cases, respectively. This reference reranks only the union of both top-eight sets and the old winner.

Then promote the checkpoint to FP32 and rerun the entire prefix. The two diagnostic projections agree with that separate forward pass 128 and 155 times. The original served tokens from predicted Wake and default vLLM agree with it 126 and 82 times. On 204 cases the FP32 gap was below 0.25. This disagreement-enriched sample measures sensitivity, not an error rate on all positions. Full FP32 is not a correctness oracle. [Probe observations](../reports/perf/precision.json).

## Deadline sensitivity

Recounting the same completions in good requests/s at different deadline multipliers. The locked primary comparison is 1×. Timings and quality labels are unchanged.

| SLO × | vLLM default | vLLM draft 1 | Wake FIFO | Wake predicted | Joint wins |
|---|---:|---:|---:|---:|---:|
| 0.5 | 2.644 | 2.667 | 2.847 | 2.777 | 5/6 |
| 1 | 2.660 | 2.699 | 2.856 | 2.777 | 5/6 |
| 1.5 | 2.660 | 2.699 | 2.856 | 2.777 | 5/6 |
| 2 | 2.660 | 2.699 | 2.856 | 2.777 | 5/6 |

## What was held constant

[Microsoft Azure public conversation trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) provide timestamps and token counts. Credit to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, [Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/). See the [dataset license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE).

- Start minute 0 at the first record. Split the 58 complete minutes into six consecutive groups by integer index. In each group take the minute with the largest count in a sliding half-open 400 ms interval, breaking ties by earliest minute. Replay every offset from its minute boundary at original speed, including initial silence. These are stress periods, not a random sample of a day.
- Preserve arrival order. Within each minute rank the source generated lengths with stable ties and assign caps of 128, 256 and 512 by tercile. This is a **proxy for client declarations** correlated with source lengths. The scheduler never gets trace metadata, actual completion length, topic, expected record, or any future request. We deliberately bind task families to caps. A cap-only predictor can exploit that correlation. This experiment cannot predict how it would perform if every caller set the same large limit.
- [Workload generator](../scripts/minute_traces.py) supplies entirely new content. The short task asks for stock and reserved units for a given job from 3–10 rows. Medium and long tasks ask for bilingual explanations, reusing 24 themes with varied length and detail requests. Inputs are at most 211 tokens. We have no private conversation text. The input lengths do not reproduce the full production context distribution.
- RTX 4080 Laptop 12 GB, i9-13900HX, Windows / WSL2. BF16 Qwen2.5-1.5B-Instruct and 0.5B-Instruct assistant. [Same local stack](ISOLATED.md#workload-and-fairness) including PyTorch 2.11.0, Triton 3.6.0, vLLM 0.23.0. The Transformers versions differ (Wake 4.49.0, vLLM 4.57.6). One GPU worker at a time, same input token IDs and greedy decoding, both natural stops. No cross-request prompt KV or suffix reuse. Eight active slots, 2,048 context, 16,384 target KV tokens, 16-token pages and a 1,024 prefill budget. The draft KV allocation is separate. Reserved memory, queue implementation, graph shapes and internal scheduling differ. Wake caps in-flight service work at 128. Its first pilot rejected an out-of-range configuration before serving any requests. We restored the existing limit before the successful pilot.
- `base` runs vLLM default scheduling under these common limits. `v1` uses its native small-model one-step speculation. This was the stronger speculative control on the [earlier natural workload](NATURAL.md). Wake verifies up to two draft tokens and stages oversized prefixes. The FIFO arm `precise` and the candidate `predict` share all numerical changes. This isolates scheduling within Wake. Different drafting depths mean cross-engine timings compare systems, not an isolated kernel. Timed HTTP requests are pretokenized, non-streaming, localhost. There is no application retrieval or network transit. These results do not measure TTFT, latency across a WAN, or uncapped serving capacity.

## Decision rule

The local plan and bundle hashes were recorded before timed generation. This is a local engineering check with no external registration. The two models used for independent answer evaluation run **after** all timed jobs. Gold labels, verification costs and output parsing stay outside the HTTP path. The measured goodput is an offline count of qualifying answers, not an inline verification service.

1. Require natural stop on every qualifying answer. For short tasks, parse exactly one JSON object with the two correct integer fields. Reject duplicate keys, floats, booleans, extra text and incorrect pairs. Equal differences from incorrect operands do not qualify. For open questions require ≥32 tokens, a strict top-1 [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) match among 12 same-language descriptions, plus [multilingual NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) support ≥0.5 for the designated claim and <0.5 for its opposite. [Frozen evaluator details](NATURAL.md#independent-offline-assessment) cover long responses. Duplicate prompt-topic/answer combinations are scored once in hash order. No arm label enters the judge. This measures support for specific content, with both false positives and false negatives possible. It is not human factual review.
2. Measure latency from scheduled arrival to the last response byte, including launch lag and queueing. Use nearest-rank P95 per minute, then the median of six P95s. For each minute **goodput = count of quality-passing responses within 1 / 4 / 8 s, respectively, divided by max(60 s, time to final response from boundary)**. Include the drain once. No quality correction from secondary checks. Rates are per wall second. The same denominator applies to visible tokens/s.
3. Require >5% lower median P95 and >5% higher median goodput vs **each** vLLM control, and strict wins on both against both on at least five of six matched schedules. Also require median short P95 at most 5% worse than either. Workload-wide quality must reach 70%, with 90% on inventory and 50% on each open class. Allow at most a 3 percentage point deficit overall and 5 points per class and per window against each control. No empty, missing, failed or over-limit cases. All checks must pass. No significance claim from six pairs.
4. Mirrored blocks limit order effects. Warmup and a separate 24-job pilot are excluded. The desktop was in use for development and CPU tests. GPU clocks, thermals and system load were not locked. Long prompts, paid APIs, production user data and application-side verification latency were outside this study.

## Reproduce and inspect

[Download the offline viewer](Minute-Review.html) and open it locally with scripting enabled. Its deadline choices are **post-hoc sensitivity checks**, with no effect on the locked verdict. All three commands below work in a checkout with Python 3.11+ and the standard library. For an automated performance gate use `--require-pass` on the first command. A normal exit confirms the report arithmetic even when the performance goal was missed.

```bash
python -m scripts.report_minutes
python -m scripts.review_minutes --check
python -m scripts.stock_probe
```

[Published vectors](../reports/perf/minutes.json) include relative trace timing and length metadata, latencies, finish flags, scorer outputs and matching hashes. Use `--source chat.csv` for independent selection from the original CSV. Generated text, checkpoints, logs and local paths are excluded. Hashes link the score files to the raw responses on the measurement host. Published vectors can be recomputed into tables but cannot reconstruct or independently authenticate the hidden responses. For fresh generation use the [same checkpoints, evaluator revisions and two environments](NATURAL.md#reproduction). Start with empty private output directories. Set `W`, `V`, `MODEL`, `DRAFT`, `E5`, `NLI` and `RUN` as in that guide.

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$RUN/raw" "$RUN/stock"
curl -fLsS https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv -o "$RUN/chat.csv"
"$W" -m scripts.minute_traces --source "$RUN/chat.csv" --model "$MODEL" --trace "$RUN/minute.json"
echo "d640814ae74cef24094d0f3bb0bd14db6f09d9bb4e50a4301a71941bdd18597c  $RUN/minute.json" | sha256sum -c -
```

Each block starts a fresh local worker for each arm in order. The driver calls reset before each minute. On terminal 1 run one worker, run the block's driver command in terminal 2, then shut down the worker before switching arms. Use Bash for the commands below. Leave the HTTP worker bound to localhost.

| Block | Sequential workers | Minute indices |
|---|---|---|
| A | base, predict, precise, v1 | 2, 22, 45 |
| B | v1, precise, predict, base | 55, 29, 9 |

```bash
# Terminal 1. Change ARM for each fresh worker.
ARM=base
PY="$W"
case "$ARM" in base|v1) PY="$V" ;; esac
"$PY" -m scripts.isolated_worker --engine "$ARM" --model "$MODEL" --draft "$DRAFT" --natural

# Terminal 2. Choose A or B.
"$V" -m scripts.open_loop --trace "$RUN/minute.json" --output "$RUN/raw" --cases minute --seeds 27000 27002 27004
"$V" -m scripts.open_loop --trace "$RUN/minute.json" --output "$RUN/raw" --cases minute --seeds 27001 27003 27005 --reverse

# After the final worker exits.
"$W" -m scripts.audit_minutes --model "$MODEL" --e5 "$E5" --nli "$NLI" --trace "$RUN/minute.json" --raw "$RUN/raw" --scores "$RUN/scores.json"
python -m scripts.report_minutes --source "$RUN/chat.csv" --trace "$RUN/minute.json" --raw "$RUN/raw" --scores "$RUN/scores.json" --report "$RUN/results.json"
"$W" -m scripts.probe_precision --model "$MODEL" --trace "$RUN/minute.json" --raw "$RUN/raw" --report "$RUN/precision.json"
"$W" -m scripts.ledger_control --model "$MODEL" --trace "$RUN/minute.json" --raw "$RUN/raw" --report "$RUN/ledger_control.json"

# Untimed subtask on the previous NATURAL ledgers.
"$W" -m scripts.natural_traces --source "$RUN/chat.csv" --model "$MODEL" --trace "$RUN/natural.json"
"$W" -m scripts.stock_probe --model "$MODEL" --source "$RUN/natural.json" --trace "$RUN/ledger.json"
# Now start a fresh precise worker on terminal 1.
"$V" -m scripts.open_loop --trace "$RUN/ledger.json" --output "$RUN/stock" --cases minute
# Stop the precise worker again.
"$W" -m scripts.stock_probe --model "$MODEL" --source "$RUN/natural.json" --trace "$RUN/ledger.json" --raw "$RUN/stock" --report "$RUN/subtask.json"
```

Fresh runs can change greedy winners and timings. The code does not overwrite existing score files. The optional pilot uses `--pilot` at trace generation and a separate worker and output folder.


To repeat the [format investigation](../scripts/prompt_ablation.py), prepare the paired and prefix bundles. Run the paired client against one fresh `precise` worker and the prefix client against another. Run the last line after exiting both.

```bash
P=(--source "$RUN/minute.json" --model "$MODEL" --trace "$RUN/paired.json")
"$W" -m scripts.prompt_ablation "${P[@]}"
"$W" -m scripts.prompt_ablation "${P[@]}" --prefix-trace "$RUN/prefix.json"
"$V" -m scripts.open_loop --trace "$RUN/paired.json" --output "$RUN/paired" --cases minute
"$V" -m scripts.open_loop --trace "$RUN/prefix.json" --output "$RUN/prefix" --cases minute
"$W" -m scripts.prompt_ablation "${P[@]}" --prefix-trace "$RUN/prefix.json" --raw "$RUN/paired" --prefix-raw "$RUN/prefix" --report "$RUN/variants.json"
```
