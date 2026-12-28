# When should a single GPU speculate?

**Recurring output patterns made the difference.** On one RTX 4080 Laptop, Wake's adaptive suffix policy beat all three vLLM controls on both median metrics for 288 unique task/topic combinations and repeated tickets under overload. On varied bilingual prompts it gained only 0.06% throughput over non-speculative vLLM. It fell behind that control when the traffic changed. Restricting the index to one request removed almost all of the gain on tickets.

[Recompute the numbers](#reproduce) · [How the policy works](#how-a-row-receives-zero-to-seven-proposals) · [Service boundary](#service-boundary) · [Previous generation experiments](GENERATION.md)

## Paired results

Eight primary arms, six paired trials per workload, 9,984 scheduled requests and zero request failures. Each cell gives the **median trial P95 in ms / median trial output tokens per second**. The earlier scheduler called `adaptive` does no speculative decoding. The new policy is `dynamic`.

| Worker | Varied questions | New template pairs | Overload | Change of mix |
|---|---:|---:|---:|---:|
| `dynamic` | 2036.6 / 868.3 | 1794.6 / 942.7 | 401.4 / 1613.5 | 1505.8 / 768.0 |
| `vllm` | 2076.4 / 867.8 | 2080.7 / 867.7 | 1287.4 / 827.4 | 1478.1 / 779.4 |
| `suffix` | 2388.3 / 781.2 | 1943.9 / 888.8 | 560.8 / 1319.2 | 1655.8 / 729.2 |
| `suffix7` | 2434.0 / 774.3 | 2024.7 / 882.6 | 462.7 / 1488.6 | 1698.2 / 728.4 |
| `adaptive` | 2077.4 / 868.7 | 2086.8 / 865.6 | 1260.1 / 837.4 | 1480.9 / 778.1 |
| `verified` | 2051.7 / 875.6 | 1881.9 / 922.7 | 603.4 / 1268.4 | 1437.8 / 784.3 |
| `always7` | 2221.9 / 831.6 | 1772.6 / 946.7 | 381.0 / 1651.3 | 1500.5 / 773.0 |
| `private` | 2078.0 / 867.0 | 2046.8 / 870.4 | 1269.8 / 831.5 | 1478.6 / 780.7 |

**Comparison rule.** Score P95 and throughput separately. Each must win at least five of six paired trials and improve the ratio of medians by more than 5%. In the table below positive values favor `dynamic`. Each pair is P95 reduction (wins) / throughput gain (wins). The last column is a stricter descriptive check added during review. It counts trials where both metrics beat all three controls on the **same** trace.

| Workload | vs vLLM base | vs suffix 3 | vs suffix 7 | All at once |
|---|---:|---:|---:|---:|
| `varied` | +1.92% (4) / +0.06% (3) | +14.72% (6) / +11.15% (6) | +16.33% (6) / +12.14% (6) | 3/6 |
| `fresh` | +13.75% (6) / +8.65% (6) | +7.68% (5) / +6.06% (5) | +11.37% (5) / +6.81% (5) | 5/6 |
| `saturation` | +68.82% (6) / +95.00% (6) | +28.41% (6) / +22.31% (6) | +13.24% (5) / +8.39% (5) | 4/6 |
| `shift` | -1.87% (3) / -1.47% (2) | +9.06% (6) / +5.32% (6) | +11.33% (6) / +5.43% (6) | 2/6 |

- **Overload.** Relative to suffix 7, P95 and throughput each won five times. Only four wins coincided. Wake's worst trial P95 was 520.5 ms versus 490.8 ms for suffix 7. The shared index accepted 5,405 of 8,089 proposals. The private one accepted 1 of 32. Ordinary cached prompt tokens across all six trials were identical for base vLLM, Wake without drafts and dynamic Wake (157,920).
- **Template pairs.** All 288 prompts differ, yet repeated tasks and output structure permit reuse. Five trials beat every reference on both metrics. Removing the gate and taking up to seven candidates whenever available delivered slightly better medians on both this case and overload. Gains against vLLM cannot be attributed to the controller alone.
- **Varied questions.** Gating reduced proposals from 45,224 to 5,637 relative to `always7`. P95 improved 8.34% and throughput rose 4.42%. Against Wake without drafts, throughput changed by −0.05%. Avoiding wasted verification is the clearest benefit here.
- **Change of mix.** For the ticket phase the median phase P95 was 381.7 ms versus 926.7 ms for base vLLM. For the later questions it rose to 1,538.6 ms versus 1,481.4 ms. The later requests set the tail. The results motivate testing a short history reset on distribution change. They do not establish the cause of the slowdown.

### Inside the controller

Totals over six trials. An empty decision had no surviving candidate. A bypass had candidates but declined verification. Depth counts are row decisions, including rows inside partially speculative batches. Accepted / proposed includes positions made unreachable by earlier rejections. The final column is the mean measured ordinary step / verification call in ms, excluding cold graph captures.

| Workload | Decisions | Empty | Bypass | Verify | Depth 0 | Depth 7 | Accepted / proposed | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `varied` | 1207 | 117 | 476 | 614 | 6227 | 190 | 783 / 5637 | 8.50 / 8.82 |
| `fresh` | 1445 | 83 | 208 | 1154 | 5145 | 817 | 3266 / 16836 | 8.58 / 9.13 |
| `saturation` | 266 | 31 | 7 | 228 | 453 | 832 | 5405 / 8089 | 8.64 / 10.13 |
| `shift` | 1129 | 91 | 258 | 780 | 4639 | 1058 | 4006 / 12864 | 8.69 / 9.26 |

### Follow-up experiment with prefill padding

After inspecting the first block, we added `spare` as a separate experiment (1,248 further requests, zero failures). It places proposals in unused positions of a joint prefill/decode bucket up to 64 positions. It leaves the attention bucket unchanged but must score more positions at the vocabulary head. It keeps the original policy on decode-only steps.

| Workload | P95 ms / tokens per second | Accepted / added proposals | Both metrics ahead of all three controls in one trial |
|---|---:|---:|---:|
| `varied` | 2115.7 / 857.0 | 33 / 118 | 2/6 |
| `fresh` | 1769.1 / 948.1 | 145 / 366 | 6/6 |
| `saturation` | 407.5 / 1606.6 | 232 / 255 | 5/6 |
| `shift` | 1460.9 / 776.7 | 177 / 340 | 3/6 |

No case cleared both improvement gates against `dynamic`. Varied throughput fell 1.30%. The exploratory worker ran last, with more opportunity for time drift. It stays out of the application and primary comparison.

### Output checks

The export verified all 11,232 response lengths, ID ranges and trace pairings. The largest trial P95 dispatch lag was 3.159 ms. Of 1,248 matched requests, `dynamic` and base vLLM agreed on 1,244 first tokens and 698 whole sequences. Against Wake without drafts the corresponding counts were 1,247 and 715. An equal response length alone says nothing about equivalence.

[Full-prefix scoring](../scripts/audit_adaptive.py) independently evaluated the first eight responses of the first trial of each case for every worker, 288 responses total. It used the original Transformers BF16 model, no KV reuse and each response's own prefix. Ties count when the selected token's logit equals the maximum.

| Worker | Exact argmax / 1,536 | Including ties | Maximum logit gap |
|---|---:|---:|---:|
| Dynamic | 1,512 | 1,525 | 0.250 |
| Private | 1,512 | 1,524 | 0.250 |
| Wake without drafts | 1,515 | 1,528 | 0.125 |
| vLLM base | 1,504 | 1,522 | 0.125 |
| vLLM suffix 3 | 1,516 | 1,528 | 0.125 |
| vLLM suffix 7 | 1,512 | 1,526 | 0.125 |

An early change can alter all later prefixes. This subset checks local logit discrepancies only. Semantic quality, exact equivalence, TTFT and long-running mixed-tenant traffic remain untested here.

## How a row receives zero to seven proposals

[AdaptiveDraft](../src/wake_engine/adaptive_draft.py) indexes the last observed continuation for suffixes of length 1, 2, 3, 5 and 7. It stores at most 24,576 transitions per table. It reads only tokens the target has already emitted. There is no auxiliary model or answer cache. Each row reserves room for the correction or bonus token.

1. **Estimate acceptance.** Walk the longest available suffix. Maintain a hit probability by matched suffix length with EWMA weight 0.035. Update only through the first rejection. Later positions have no observable outcome on that path. The product of conditional probabilities estimates each additional position's chance of surviving. Drop the tail below 0.04.
2. **Measure cost.** Time the synchronized step through compact readback, including packet setup and excluding candidate search, output handling and graph captures. Compare a verification call in each 16/32/48/64-position bucket with the moving ordinary cost per step. The clipped EWMA weight is 0.20. The initial ratios are 1.07, 1.14, 1.24 and 1.34. The HTTP results include all of the overheads the estimator misses.
3. **Choose the batch.** For `b` active rows, sort marginal survival probabilities across rows. Because each path is non-increasing, taking the first `j` entries preserves prefixes. Let `G(j)` be their sum and `p = min(1, max(waiting / 8, oldest_ms / 150))`. Maximize `(1 + G(j)/b) / (cost_bucket(b+j) + 0.004·j·p/b)` under the token budget. Take zero unless the score clears `1.025 + 0.035·p`, plus 0.04 for fewer than four rows at low pressure. After 12 decisions without verification a plausible candidate can probe the smallest bucket. Queue pressure can also shorten the ordinary feedback window. These constants are heuristics. They provide no latency guarantee.
4. **Verify and commit.** A single causal [packed pass](../src/wake_engine/packed_generation.py) evaluates each position. [The decoder](../src/wake_engine/continuous.py) emits the matching prefix plus one target token and trims uncommitted KV positions independently per row. With repetition penalties each position sees its own preceding history. Proposed tokens after a mismatch never enter the output. Only the supplemental experiment speculates during a joint prefill.

### Service boundary

The application defaults to speculation **off**. The only opt-in mode indexes a request's own output on its live sequence. Rows share aggregate acceptance and cost estimates within the decoder. The existing prompt KV cache is a separate mechanism. The application does not expose the cross-request continuation index. Use the existing local Qwen profile with these options on compatible hardware.

```bash
export WAKE_SLEEP_CONFIG=configs/local-qwen15b.yaml
export WS_PREFIX_CACHING=true WS_PAGED_ATTN_BACKEND=triton WS_DECODE_CUDA_GRAPHS=true
export WS_GENERATION_PATH=adaptive WS_REQUEST_SPECULATION=true
```

The scheduler publishes `ws_inference_private_{draft_calls,proposed,accepted,skipped_drafts}_total` at the end of each continuous batch. Set `WS_REQUEST_SPECULATION=false` and restart to disable. The synthetic `private` control uses the same per-row table policy with measurements reset per trace. The application recreates the controller per batch, has its own queue limits and may stop on EOS.

Local application checks used an isolated store. All 12 bilingual queries matched a corrected memory, purge cleared 90 cached pages and the query after resume succeeded. The short answers triggered zero private draft calls. A separate scheduler check on eight intentionally repetitive prompts with repetition penalty 1.1 exercised 11 verification calls and accepted 575 of 575 proposed tokens. This is a positive control for wiring. It does not estimate acceptance on normal traffic. The [GPU tests](../tests/test_adaptive_draft.py) also cover token budgets, cache rollback, the request boundary and maintenance.

## Experimental design

One RTX 4080 Laptop (12 GB), i9-13900HX, Windows with WSL2 Ubuntu 24.04. Workers ran sequentially. The BF16 Qwen2.5-1.5B-Instruct weights, greedy sampling, prefix caching, 16-token blocks, 8 live sequences, 1,024-token batch budget and 16,384-token KV capacity (448 MiB) were common. vLLM had a 2,048-token context limit. All prompts plus outputs fit. Wake keeps about 1.6 GiB extra for packed projections. Memory usage and scheduler implementations differ.

- **Inputs.** [Generated traces](../scripts/adaptive_traces.py) use pretokenized prompts. `varied` shuffles 48 bilingual questions from the prior campaign (38–49 tokens). `fresh` covers 12 task templates × 24 topics exactly once across the six trials (39–48 tokens). These are distinct prompts with repeated structure. Both arrive evenly at 32 requests/s and produce 64 tokens each. `saturation` sends 48 unique, shared-prefix 598-token tickets at 80/s with 32 output tokens. `shift` starts with 32 such tickets and at 1,500 ms starts 32 varied questions at 32/s. The interval is part of throughput. Histories persist across the two phases.
- **Transport.** A separate [HTTP client](../scripts/open_loop.py) sends each arrival independently of completions. P95 is nearest rank from planned arrival to final non-streaming response including dispatch lag and queueing. Output tokens/s divides the prescribed output count by elapsed time from the schedule origin through the last response. It measures a finite burst including drain. It does not estimate steady-state capacity. Retrieval, tokenization and text quality are outside this timing comparison. All arms force the same length, ignore EOS and use temperature 0 and repetition penalty 1.
- **Controls.** In the [worker](../scripts/open_loop_worker.py), `adaptive` is the earlier adaptive readback scheduler without drafting. `verified` uses the earlier trigram table capped at three. `always7` fills all available proposals up to seven using the new index. `dynamic` applies the gate to that index. These shared-history experiments are synthetic and trace-local. `private` removes cross-request continuation lookup. `vllm` is the default non-speculative AsyncLLM path **within these resource constraints**. `suffix` and `suffix7` use its native suffix proposer with limits 3 and 7. Matching ceilings allow a direct check of the longer horizon.
- **Runtime.** Python 3.12.3, PyTorch 2.11.0, Triton 3.6.0 and matched FastAPI/Uvicorn. Transformers versions differ (4.49.0 for Wake, 4.57.6 for vLLM). vLLM 0.23.0 used V1 and FlashAttention. The non-speculative worker used async scheduling. vLLM disabled that option for suffix decoding and disabled pinned memory on WSL. The environment disabled the FlashInfer top-k/top-p sampler for these greedy runs. The comparison does not isolate the cost of the proposer from those scheduling differences.
- **Order.** Each fresh worker warms four small traces and two larger ones. Before each timed trace it clears KV, prediction history and learned costs while retaining graphs. The suffix extension checks for an empty cache on reset and one completed history per request afterward. Block A and the reversed block B use different seeds. Frequency and thermals were uncontrolled. Six short trials with mirrored block order are descriptive evidence only. No multiple-testing adjustment or production SLA is implied.

## Reproduce

Verify the [published timings, counts, pairings and probe summaries](../reports/perf/adaptive.json) with the standard library alone.

```bash
python -m scripts.report_adaptive
```

To repeat on GPU, use the [two environments and Arctic Inference 0.1.1 build](GENERATION.md) from the previous experiment. Set `W` and `V` to the Wake and vLLM Python executables, `MODEL` to the same local checkpoint, `ARCTIC` to the directory containing the built `arctic_inference` package and `RUN` to a fresh directory. Run from the repository root. Use one worker at a time and run the client in a separate shell. Keep the benchmark port on loopback.

```bash
export OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
mkdir -p "$RUN/raw"
"$W" -m scripts.adaptive_traces --model "$MODEL" --trace "$RUN/load.json"
# Start one worker. Change ARM for each block.
ARM=dynamic
case "$ARM" in
  vllm) "$V" -m scripts.open_loop_worker --model "$MODEL" --engine "$ARM" ;;
  suffix*) PYTHONPATH="$ARCTIC:$PYTHONPATH" "$V" -m scripts.open_loop_worker --model "$MODEL" --engine "$ARM" ;;
  *) "$W" -m scripts.open_loop_worker --model "$MODEL" --engine "$ARM" ;;
esac
```

- A in order — `vllm verified suffix adaptive suffix7 dynamic always7 private`.
- B in order — `private always7 dynamic suffix7 adaptive suffix verified vllm`.
- Additional runs — `spare` with A then a fresh worker with B.

```bash
# Execute only the matching command per worker. Stop that worker after the client exits.
"$V" -m scripts.open_loop --trace "$RUN/load.json" --output "$RUN/raw" --seeds 710{1..4} 730{1..4} 750{1..4}
"$V" -m scripts.open_loop --trace "$RUN/load.json" --output "$RUN/raw" --seeds 720{1..4} 740{1..4} 760{1..4} --reverse

# After the last worker has exited
"$W" -m scripts.audit_adaptive --model "$MODEL" --trace "$RUN/load.json" --raw "$RUN/raw" --output "$RUN/scores.json"
python -m scripts.report_adaptive --trace "$RUN/load.json" --raw "$RUN/raw" --scores "$RUN/scores.json" --report "$RUN/summary.json"
python -m scripts.report_adaptive --report "$RUN/summary.json"
```

Input bundle SHA-256 `71b3382d4b4343d8efd2eee655571a414366e99ae7392ad613329ec90995ccce`. Only timings, hashes, version strings and numerical summaries are published. The [exporter](../scripts/report_adaptive.py) compares raw outputs and checks request identity, limits, timing consistency, KV and launch accounting, draft depth totals, cache resets and links between probe and trial hashes. Reconstructing exact matches and probe scores requires the local generation outputs. Different batch shapes and timings can change BF16 decisions.
