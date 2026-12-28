# Isolated small-model speculation on one 12 GB GPU

The adaptive controller with change detection was faster on both metrics in all 18 paired workloads against all four vLLM controls. **The primary quality gate failed by one first token** (982 matches, 983 required). The isolated GPU verification test cut synchronization readbacks by 66.4% and reduced median decode time by 3.6%. A separate [matched-rate replication](#matched-rate-replication) passed for the controller without discrete resets on 48 fresh prompts. It beat both default and one-step vLLM on P95 and throughput in all 12 paired trials.

[Timing data](../reports/perf/isolated.json) · [Reproduce](#reproduce) · [GPU implementation](#what-runs-on-the-gpu) · [Prior shared-history comparison](ADAPTIVE.md)

## Paired open-arrival comparison

Eight arms × six trials × four cases. All 8,064 HTTP requests completed with the prescribed output length. Each cell is **median trial P95 in milliseconds / median trial output tokens per second**. The two open-ended sets use different prompts. All arms see identical token IDs and scheduled arrivals within each trial.

| Arm | Open, 32/s | Overload, 80/s | Repetition to open, 12→80/s |
|---|---:|---:|---:|
| `device` | 1,654.0 / 980.0 | 2,444.4 / 997.9 | 1,735.9 / 846.3 |
| `fixed2` | 1,587.7 / 989.2 | 2,390.4 / 1,017.4 | 1,645.9 / 860.9 |
| `steady` | 1,622.1 / 981.2 | 2,434.5 / 1,003.9 | 1,697.0 / 846.8 |
| `direct` | 2,147.2 / 849.5 | 2,910.9 / 884.7 | 2,037.2 / 755.1 |
| `base` | 2,304.8 / 816.4 | 3,094.6 / 842.2 | 2,127.5 / 741.4 |
| `v1` | 2,204.5 / 846.0 | 2,982.9 / 861.6 | 2,106.0 / 757.8 |
| `v2` | 2,528.9 / 757.5 | 3,345.3 / 774.9 | 2,436.9 / 699.9 |
| `v3` | 3,472.7 / 609.3 | 4,202.8 / 616.3 | 3,074.2 / 604.7 |

- `device` is the primary Wake candidate with adaptive depth 0–3, shift detection and GPU acceptance. `steady` disables discrete change detection. `fixed2` selects up to two when possible. All three use the same device path. `direct` is Wake with the target only.
- `base` is default non-speculative vLLM within the common resource limits. `v1`, `v2`, and `v3` are vLLM with native small-model speculative decoding at depths 1, 2 and 3.

### The primary comparison

Each pair gives the reduction in P95 and increase in output throughput for `device`, as a percentage of the corresponding reference median. A simultaneous win means lower P95 and higher throughput than all four vLLM configurations in one matched trial.

| Case | vs base | vs v1 | vs v2 | vs v3 | Simultaneous | Timing gate |
|---|---:|---:|---:|---:|---:|---|
| `open` | 28.2% / 20.0% | 25.0% / 15.8% | 34.6% / 29.4% | 52.4% / 60.8% | 6/6 | pass |
| `flood` | 21.0% / 18.5% | 18.1% / 15.8% | 26.9% / 28.8% | 41.8% / 61.9% | 6/6 | pass |
| `switch` | 18.4% / 14.1% | 17.6% / 11.7% | 28.8% / 20.9% | 43.5% / 39.9% | 6/6 | pass |

**Timing gates passed on 3/3 workloads. Quality gate — miss. Overall stability gate — miss.** The decision rule below was set before comparison. The largest client launch-lag P95 of any trial was 6.284 ms.

### Where the speed came from

Relative to Wake without a small model, the primary arm improved both metrics in all 18 timing pairs. The median P95 reductions were 23.0%, 16.0% and 14.8% for open, overload and switch. Throughput improvements were 15.4%, 12.8% and 12.1%. Fixed depth two posted better medians on both metrics than the adaptive candidate on all three loads. Its advantage is descriptive, with no post-hoc change to the primary comparison.

| Case | Skip | Depth 1 | Depth 2 | Depth 3 | Accepted / offered | Assistant passes | Verification readbacks | Pressure / hit-rate triggers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `open` | 4 | 574 | 558 | 13 | 8157 / 12261 | 1729 | 1145 | 6 / 0 |
| `flood` | 20 | 172 | 820 | 14 | 8664 / 13821 | 1854 | 1006 | 6 / 2 |
| `switch` | 9 | 288 | 781 | 163 | 9323 / 13383 | 2339 | 1232 | 6 / 1 |

These are totals from `device` over six trials. The last column separates pressure rises from cumulative acceptance residuals. In the switch case a pressure alert fired once per trial, with one acceptance alert in six trials combined. The primary arm's median phase P95 moved from 479.7 ms on the opening requests to 1,756.9 ms on the subsequent questions. Fixed two measured 498.0 and 1,666.7 ms. The predictor reacted to the queue, but the cooldown gave no consistent benefit over `steady`. The positive end-to-end result belongs to the combined system. These data do not show that the reset rule improved it.

## Output quality and reproducibility

[Independent scoring](../scripts/audit_isolated.py) fed **all 460,800 output positions** back through the original BF16 target, using each response's own preceding tokens, causal attention and no KV reuse. Right padding lies after every scored position. The counts include fixed-length output after EOS. A separate column ends at the first EOS inclusive. The logit gap compares the selected token with the maximum under that reference pass.

| Arm | Exact argmax / 57,600 | Including ties / 57,600 | Through first EOS, ties / positions | Responses reaching EOS | Max gap | Short answers | First / entire matches vs base (1,008) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `device` | 56851 | 57183 | 51725 / 52079 | 248 | 0.625 | 126 / 144 | 982 / 514 |
| `fixed2` | 56882 | 57206 | 51744 / 52079 | 250 | 0.625 | 126 / 144 | 982 / 514 |
| `steady` | 56851 | 57181 | 51776 / 52123 | 249 | 0.625 | 126 / 144 | 986 / 493 |
| `direct` | 56896 | 57210 | 51711 / 52040 | 252 | 0.625 | 126 / 144 | 989 / 543 |
| `base` | 56913 | 57209 | 51675 / 52008 | 259 | 0.375 | 126 / 144 | 1008 / 1008 |
| `v1` | 56899 | 57198 | 51659 / 52001 | 257 | 0.625 | 126 / 144 | 1002 / 646 |
| `v2` | 56899 | 57197 | 51858 / 52211 | 255 | 0.500 | 126 / 144 | 1001 / 576 |
| `v3` | 56892 | 57185 | 51494 / 51852 | 260 | 0.625 | 126 / 144 | 988 / 581 |

The adaptive arm reached the maximum at 99.276% of its own-prefix positions. Of 1,008 paired responses, **982 first tokens (97.421%) and 514 complete sequences** agreed with `base`. On the three timing workloads alone the first-token count was 838/864 (96.99%). All 144 probe requests matched on their first token. Even two vLLM configurations (one-step drafting vs base) produced identical full sequences only 646/1,008 times. The declared first-token criterion allows substantial later divergence.

The 24 short-answer questions each appeared in six orders. The scorer checks the first normalized answer against a single literal key. It does not search later explanations and may miss valid paraphrases.

A follow-up check rescored the 26 disputed initial tokens one prompt at a time without padding. Counts for both choices tied at the top, base alone on top, device alone on top, and neither were **2 / 8 / 16 / 0**, respectively. The largest gap for either choice was 0.250 logits. The initial position comes from target prefill, before any proposal for that request. This check does not change the agreement gate. Batch shapes and arithmetic can alter a greedy winner. Downstream sequence divergence, semantic quality, streaming behavior and live deployment remain separate questions.

## Isolating device-side verification

The [matched microbenchmark](../scripts/compare_readback.py) holds weights, graph shapes, depth (up to two) and page allocation constant. The synchronous control returns each proposal to Python, then compares target choices on the CPU. The GPU path chains proposal IDs and resolves the first rejection on device. Each of six batches of eight questions from trial 8202 ran twice with opposite ordering after warmup. Timing starts after target prefill and ends after the last decode step, with device synchronization on both sides. The assistant still has to catch up on its own prefix.

| Control path | Proposal and verification readbacks, total | Median decode per batch |
|---|---:|---:|
| Host | 1,112 | 521.08 ms |
| GPU | 374 | 502.17 ms |

Across all 12 pairs, output hashes, accepted and offered counts, verification calls and target passes matched. The GPU path cut these readbacks by **66.4%**, reduced median batch time by **3.6%** and finished earlier in **9/12** pairs. This measures the entire change in proposal transport and verification. It excludes HTTP, target prefill and ordinary non-speculative reads.

### Did we detect load changes?

To separate acceptance shifts from queue pressure, we also alternated six batches of digit copying with six batches of open questions, eight requests apiece. The fixed-depth worker recorded only first-proposal hits and attempts for this analysis. The [shadow replay](../scripts/shift_diagnostics.py) compares the original residual detector with a window of eight older and four recent calls, each with at least four proposals. The latter requires a rate difference of at least 20 percentage points and three estimated standard errors, then clears its window. This is a heuristic under correlated data.

| Detector | Correct direction within 8 calls | Median delay on hits | Other alerts in alternating run | Alerts on open only / copy only |
|---|---:|---:|---:|---:|
| Cumulative residual | 6/11 | 4.5 calls | 3 | 0 / 11 |
| Two windows | 9/11 | 5 calls | 0 | 0 / 5 |

The same-kind controls concatenate the respective groups from the same trace. Even the window detector produces five alarms under a single copying task family. This exploratory analysis changes no real-time decisions. Before enabling resets, test alert precision on fresh traces and show a reduction in end-to-end latency under live feedback.

## Matched-rate replication

After the primary result we fixed one follow-up candidate, `steady`. It retains adaptive depth, the cost model and queue-pressure feedback while suppressing discrete change resets. In the primary data this ablation won all 18 timing trials with 986/1,008 initial tokens matching base. We selected it for a new experiment against base and the strongest native draft configuration in the primary measurements, `v1`. The primary decision above stays fixed.

The [replication bundle](../scripts/replication_traces.py) uses 48 new bilingual questions in identical order at both rates in each round. We repeated the original 24 probes. Six matched rounds per rate and six probe rounds give 2,160 requests across three arms. The same numerical quality and timing thresholds apply, this time against two references, with at least 702 of 720 first tokens matching base. The switching workload and the slower two native configurations are outside this follow-up. The arrival bundle SHA-256 is `d3dd850cc49d9fa3368415f4c1dbe38a97224eb59d7f79b4d7683fbae14ad63f`.

**Replication gate — pass.** [Full replication data](../reports/perf/replication.json). As above, cells show median P95 in ms / output tokens per second.

| Arm | 32/s | 80/s | Top logit incl. ties / 39,168 | Max gap | Probe hits / 144 | First / entire matches vs base (720) |
|---|---:|---:|---:|---:|---:|---:|
| `steady` | 1,611.0 / 997.9 | 2,411.9 / 1,011.4 | 38907 | 0.250 | 126 | 712 / 330 |
| `base` | 2,109.3 / 860.9 | 2,851.0 / 894.7 | 38883 | 0.250 | 126 | 720 / 720 |
| `v1` | 2,300.5 / 825.8 | 3,040.5 / 843.6 | 38884 | 0.250 | 126 | 717 / 395 |

- **32/s** — 23.6% lower P95 and 15.9% more throughput vs `base`, 30.0% lower P95 and 20.8% more throughput vs `v1`. Both metrics beat both controls in 6/6 trials.
- **80/s** — 15.4% lower P95 and 13.0% more throughput vs `base`, 20.7% lower P95 and 19.9% more throughput vs `v1`. Both metrics beat both controls in 6/6 trials.

The follow-up quality gate passed. Against base, `steady` matched **712/720** first tokens (98.89%) and 330/720 full outputs. Looking only at the two 64-token workloads, initial agreement was 568/576 (98.61%). On unpadded, single-prompt rescoring of the eight initial disagreements, base was the sole top choice in all eight, with a maximum gap of 0.125 logits. Passing the gate permits these errors. The follow-up supports a joint win under these two matched, synthetic loads. This does not establish semantic equivalence, generalize to longer generations or validate discrete resets.

## What runs on the GPU

Each live request owns one target page table. The [assistant](../src/wake_engine/neural_draft.py) has separate BF16 KV storage using the **same private page numbers**. No response index, cross-request prefix match, persistent token dictionary or prompt coalescing runs on either engine. A retained allocation keeps CUDA Graph addresses stable across calls. Released slots are reused after overwriting and attention never sees past a row's logical length. This is logical isolation within one process. It does not guarantee physical erasure or eliminate timing channels from batching.

1. **Catch up the smaller model.** Each sequence tracks the end of the assistant's valid KV. After a bypass it consumes the actual missing prefix. After accepting every guess, it still needs the final guess and the target bonus on the next iteration. The scheduler caps the draft horizon at the remaining context, available pages and batch budget. Rows near their length limit may have extra padded work. The report counts these positions separately.
2. **Chain forwards on the device.** [Packed replay](../src/wake_engine/packed_generation.py) feeds each GPU winner into the next assistant input and scatters the candidates into the target verification packet. Separate pinned staging rows prevent an in-flight transfer from being overwritten. Both models use the same packed Qwen2 implementation. The target scores every proposed prefix in one causal pass.
3. **Commit with one readback.** A Triton program per row finds the first mismatch, respects the remaining token budget and returns the matching prefix plus one target correction or bonus. The host gets the compact winning IDs, log probabilities and lengths once per verification call. It then trims uncommitted KV and returns unused pages. The host still owns scheduling, page allocation, horizon selection and output processing.

Only uninterrupted decode waves speculate. A joint prefill/decode wave uses ordinary target execution. This is a local fixed-length greedy path, injected by the benchmark worker. The production memory API keeps its existing behavior. Sampling, adapter hot swaps, non-unit repetition penalties and natural EOS termination need separate support and tests.

### The online decision

[Horizon](../src/wake_engine/horizon.py) tracks the conditional hit rate at each depth. It updates only positions reachable before or at the first mismatch, and keeps no token IDs. For depth `k = 1, 2, 3` it estimates useful tokens as `1 + p1 + p1·p2 + … + p1·…·pk`. It compares this amount times the estimated ordinary step cost, divided by the measured cycle cost for that depth, against `1.02 + 0.02·pressure`. The highest qualifying ratio wins. Otherwise it takes an ordinary step or a bounded feedback window. A one-token probe can recover after three skips.

- Costs are clipped exponentially weighted moving averages with weight 0.125, initialized at 8.6, 12.1, 15.3 and 18.5 ms. The initial probabilities are 0.69, 0.68 and 0.66. Measurements cover planning through synchronized readback. Graph captures are excluded from learning. The HTTP timings retain all overhead, including first use of a shape.
- Pressure is `min(1, max(waiting/8, oldest_queue_ms/150))`. The detector fires on a rise to 0.75 and rearms below or at 0.2. Two cumulative residuals track first-position acceptance in either direction with a 0.09 allowance and a 0.79 threshold. A trigger partially resets the hit estimates and caps the next five decisions at one proposal. The ablation `steady` retains continuous cost, pressure and acceptance feedback while disabling these discrete changes.
- The controller learns from shared numeric summaries across active requests within one trial. Tables and tokens stay private. The gate approximates average progress and has no tail-latency guarantee.

## Workload and fairness

One RTX 4080 Laptop GPU (12 GB), i9-13900HX, Windows with WSL2 Ubuntu 24.04, driver 581.29. Sequential local workers used Python 3.12.3, PyTorch 2.11.0, Triton 3.6.0, FastAPI 0.136.3 and Uvicorn 0.49.0. Transformers differed (4.49.0 on Wake and 4.57.6 on vLLM). The same BF16 Qwen2.5-1.5B-Instruct target and Qwen2.5-0.5B-Instruct assistant were loaded from disk. Tokenizer JSON, vocabulary and merge files matched byte for byte.

| Input or weight file | SHA-256 |
|---|---|
| Target safetensors | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| Assistant safetensors | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Arrival bundle | `1d222e0f2fa9af043ace8422aa0a30ed5ab040dcba200fa6395eb055efc0e748` |

The common budget was 8 live sequences, 2,048 tokens per context, 16-token pages, a 1,024-token scheduling budget and 16,384 KV positions per model. The target KV capacity is 448 MiB, and the assistant adds 192 MiB. Wake retains packed projections. vLLM reserves lookahead slots internally and reported a reduced scheduled-token limit of 1,016 during native drafting. Total resident memory differs. vLLM 0.23.0 V1 used FlashAttention 2 and the native `draft_model` paths. The base uses the default non-speculative scheduler under these resource limits. Async scheduling was active for base and disabled by vLLM for model-assisted decoding. WSL disabled pinned memory in vLLM. The environment disabled FlashInfer top-k/top-p sampling for the greedy comparison. These are comparisons between configured systems.

[The workload generator](../scripts/isolated_traces.py) supplies pretokenized prompts to the same loopback HTTP shim. No retrieval, prompt rewriting, tokenizer latency or token streaming. All completions use temperature zero, repetition penalty one and identical forced lengths with EOS ignored. P95 uses nearest rank from planned arrival through the last response byte, including client lag and queueing. Throughput divides all output tokens by the time from schedule origin until the final response. This is finite-burst performance with drain time. It does not measure sustained service capacity or time to first token.

| Case | Per trial | Schedule | Output per request |
|---|---|---|---:|
| `open` | 48 earlier open-ended English and Chinese questions | 32/s | 64 |
| `flood` | 48 different, newly written bilingual questions | 80/s | 64 |
| `switch` | 16 word repetition tasks, then 32 open questions | 12/s, then 80/s starting at 1.5 s | 64 |
| `check` | 24 short factual, arithmetic and word probes | 32/s | 16 |

The first two sets have no prompt overlap. They change both rate and content, so differences between them cannot isolate the effect of arrival rate. The switch workload changes regularity and pressure together. Orders change across repetitions. These synthetic tasks reuse questions across trials and are not independent production samples. The probe case contributes to quality and request totals only.

### Decision rule

Before the timed runs, the primary arm was fixed as `device`. On each timing case, both medians must improve by more than 5% against **each** vLLM configuration, with both metrics ahead of **all four** controls on the same trace at least five times in six. Wins are paired by trace hash, not by completion order. A single failing case or quality gate rules out a stable overall win. The threshold is an engineering criterion. Six trials do not establish statistical significance.

The quality gate requires ≥98% tie-inclusive local agreement and a maximum logit gap ≤0.75 over all forced positions for `device` and each vLLM control, ≥97.5% first-token agreement between `device` and base, and at most six fewer correct short answers for `device` out of 144. No quality results influence generation. There is no automatic retry of unfavorable trials. Fixed-two and other ablations cannot replace the designated candidate.

## Reproduce

The [published timing report](../reports/perf/isolated.json) contains per-request timing vectors, numeric counters, input and output hashes, and reference-score summaries. Raw continuations and machine-specific logs are excluded. From the repository root, the first command needs only the Python standard library. The second checks the [supplemental data](../reports/perf/readback.json) in a project environment.

```bash
python -m scripts.report_isolated
python -m scripts.shift_diagnostics
```

For a GPU replay use the two local Python environments described in [Generation](GENERATION.md). Set `W` to the Wake interpreter, `V` to the vLLM interpreter, `MODEL` and `DRAFT` to the two checkpoint directories and `RUN` to a new output path. The native model proposer needs no Arctic extension. Both model directories must include compatible tokenizer files. Keep this test worker on loopback and run only one GPU process group at a time.

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$RUN/raw"
"$W" -m scripts.isolated_traces --model "$MODEL" --trace "$RUN/iso.json"

# Terminal 1. Choose ARM from the sequence below, starting a new process each time.
ARM=base
PY="$W"
case "$ARM" in base|v1|v2|v3) PY="$V" ;; esac
"$PY" -m scripts.isolated_worker --engine "$ARM" --model "$MODEL" --draft "$DRAFT"

# Terminal 2. Run the matching line only, then stop that worker.
"$V" -m scripts.open_loop --trace "$RUN/iso.json" --output "$RUN/raw" --seeds 810{1..4} 830{1..4} 850{1..4}
"$V" -m scripts.open_loop --trace "$RUN/iso.json" --output "$RUN/raw" --seeds 820{1..4} 840{1..4} 860{1..4} --reverse
```

- First block in order — `base v2 v1 v3 direct fixed2 steady device`, first client command.
- Reverse block — `device steady fixed2 direct v3 v1 v2 base`, second client command.
- Each worker warms with a single prompt, a wave and one switch trace. Predictions and estimates start fresh on each timed trace. Graphs remain warm and new graph shapes may be captured in a trial. Test and pilot runs were outside measurements. The order was mirrored, with no randomization or locked clock frequencies. The end workers can experience different thermal and desktop loads from the middle workers.

After every worker exits, run these in sequence.

```bash
"$W" -m scripts.audit_isolated --model "$MODEL" --trace "$RUN/iso.json" --raw "$RUN/raw" --scores "$RUN/scores" --engines device base direct fixed2 steady v1 v2 v3
python -m scripts.report_isolated --trace "$RUN/iso.json" --raw "$RUN/raw" --scores "$RUN/scores" --report "$RUN/summary.json"
"$W" -m scripts.compare_readback --model "$MODEL" --draft "$DRAFT" --trace "$RUN/iso.json" --out "$RUN/readback.json"
"$W" -m scripts.shift_diagnostics --report "$RUN/readback.json"
```

[Export checks](../scripts/report_isolated.py) bind the local score data to the output and input hashes, reject incomplete schedules and validate private KV, readback, acceptance and horizon counters. The CPU checks recover the medians and verdict from published data. A fresh inference run is needed to reconstruct exact token agreement and the numerical quality probes.


### Replay the matched-rate study

Use the same environments and worker commands. Generate a separate trace, start fresh workers in the order `v1 base steady` for the first client line, then `steady base v1` for the reverse line. Run the scorer only after all six workers have exited.

```bash
"$W" -m scripts.replication_traces --model "$MODEL" --trace "$RUN/held.json"
mkdir -p "$RUN/replication"

# One client command per worker, as above.
"$V" -m scripts.open_loop --trace "$RUN/held.json" --output "$RUN/replication" --seeds 910{1..3} 930{1..3} 950{1..3}
"$V" -m scripts.open_loop --trace "$RUN/held.json" --output "$RUN/replication" --seeds 920{1..3} 940{1..3} 960{1..3} --reverse

"$W" -m scripts.audit_isolated --model "$MODEL" --trace "$RUN/held.json" --raw "$RUN/replication" --scores "$RUN/recheck" --engines steady base v1 --candidate steady
python -m scripts.report_isolated --replication --trace "$RUN/held.json" --raw "$RUN/replication" --scores "$RUN/recheck" --report "$RUN/replication.json"

# CPU-only check of committed results.
python -m scripts.report_isolated --replication --report reports/perf/replication.json
```
