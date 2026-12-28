# Single-GPU generation under open arrivals

[Timing vectors and per-trial counters](../reports/perf/generation.json) · [Independent GPU probes](../reports/perf/generation_checks.json) · [Previous campaign](OPEN_LOOP.md) · [Implementation](../src/wake_engine/packed_generation.py)

**The regular path improved over our previous CUDA Graph implementation in all seven P95 medians. It cleared neither the P95 nor the throughput gate against vLLM on any workload.** The largest change was on variable-length requests. Median trial P95 fell 56.9% and output rate rose 50.5%. Under 80 requests/s, the two engines finished within 0.1% of each other on both medians and split the paired wins 3–3. Differences that small should be treated as a tie.

### Regular generation

The completed campaign contains **11,232 timed requests across 234 engine-trace runs**, including 6,048 primary requests, 1,728 ablations, 1,152 additional verified ticket requests, 864 varied-topic requests and 1,440 suffix controls. All completed with the requested token count and no transport errors. The first aborted attempt is documented below.

The three primary workers saw 2,016 requests each. Every cell gives **P95 milliseconds / output tokens per second**. Wins count the six paired rounds separately for the two metrics, with smaller latency and larger throughput preferred. The previous worker is `graph`, from the [earlier serving comparison](OPEN_LOOP.md), remeasured with fresh seeds. `adaptive` is the new non-speculative worker.

| Offered load | Input → output | Previous | Adaptive | vLLM 0.23.0 | Wins, P95 / rate | Exact vs vLLM |
|---|---|---:|---:|---:|---:|---:|
| Even 2/s | 64 → 16 | 185.1 / 32.5 | 154.0 / 32.5 | 149.3 / 32.5 | 2 / 2 | 216/288 |
| Shared context, Poisson 12/s | 598 → 16 | 254.4 / 203.2 | 171.0 / 204.8 | 166.2 / 205.2 | 2 / 2 | 234/288 |
| Mixed limits, Poisson 24/s | 598 → 4 or 28 | 436.2 / 314.7 | 286.9 / 322.4 | 266.2 / 324.2 | 1 / 1 | 241/288 |
| Burst of 8 every 250 ms | 64 → 16 | 201.9 / 535.5 | 174.4 / 543.1 | 175.4 / 543.3 | 4 / 4 | 243/288 |
| Overload, even 80/s | 598 → 32 | 1,874.9 / 634.1 | 1,302.1 / 820.8 | 1,301.1 / 820.5 | 3 / 3 | 171/288 |
| Longer output, even 32/s | 64 → 64 | 3,290.4 / 659.8 | 2,118.0 / 856.9 | 2,103.0 / 861.6 | 3 / 2 | 135/288 |
| Variable length, Poisson 32/s | 71–246 → 8–48 | 1,506.8 / 433.6 | 649.5 / 652.5 | 630.6 / 650.6 | 2 / 2 | 198/288 |

The largest primary client dispatch P95 was 11.292 ms. The burst median difference is just 1 ms. The four first-token differences all occurred in the variable-length case. In all, **2,012/2,016 first tokens and 1,438/2,016 full sequences** agreed between adaptive and vLLM. A divergence early in a greedy sequence changes every subsequent conditioning context. Token counts are controlled. Semantic equivalence was not evaluated.

### Which changes mattered?

These are **first-three-round** medians on matched traces. All five columns report P95 milliseconds. The `packed` stage includes projection and operator changes together with GPU sampling, so this column cannot isolate the sampler. Each additional stage changes the scheduling policy shown. All stages retain prefix caching, continuous admission and per-request caps.

| Workload | Previous | Packed, one step | + feedback window | + joint forward | + adaptive policy |
|---|---:|---:|---:|---:|---:|
| Mixed | 429.0 | 359.6 | 341.3 | 274.4 | 283.5 |
| Overload | 1,850.8 | 1,550.4 | 1,511.3 | 1,244.7 | 1,255.1 |
| Longer output | 3,177.9 | 2,816.1 | 2,544.0 | 2,075.7 | 2,092.0 |
| Variable length | 1,490.2 | 862.3 | 836.9 | 522.3 | 531.7 |

- In the longer-output runs, feedback reduced result reads from **1,350 to 562** while forwards changed from 1,350 to 1,351. Allowing a joint forward then cut P95 by another 468 ms.
- On variable lengths, joint execution reduced average queue wait from **211.0 to 96.2 ms** and lifted output rate from 556.5 to 661.6 tokens/s. The adaptive policy shortened average queue wait again to 88.8 ms, but the P95 moved in the wrong direction. In fact, fixed-window joint execution had lower P95 on all four three-round medians. It deserves a fresh six-pair test before choosing a deployment default.
- In adaptive's slowest variable-length trial (4407), P95 was 905.8 ms with **zero new graph captures**. Mean queue wait was 161.5 ms. The driver deliberately preserves bursts and backlogs. Capturing more shapes ahead of time alone cannot explain this tail.
- In a separate calibration on synthetic B8, 625-token grouped decode (12 query heads, 2 KV heads, head dimension 128), 2 vs 8 splits took 21.35 vs 9.48 µs per attention call, measured with CUDA events over 160 graph calls each. This single calibration guided the split choice. It is outside the paired trial results.

## Can a model-verified fast path help repetitive traffic?

This follow-up is exploratory. A separate pilot suggested repeated short continuations in synthetic incident tickets. We chose four compute-heavy workloads from the preceding experiment and added [48 varied questions](../scripts/varied_prompts.py) in English and Chinese. They span writing, explanation and programming. The varied control shuffles these same questions six times, uses the same 32/s schedule and 64-token output as the long ticket task, and has shorter inputs (38–49 tokens). It tests sensitivity to workload composition. It is neither an independent production sample nor a pure single-variable causal intervention.

- **Wake verified.** A bounded [index](../src/wake_engine/draft.py) stores at most 4,096 continuations keyed by the previous three output tokens, drawn only from the current synthetic trace. No future answers, warmup output or external data. An uninterrupted decode step can propose up to three tokens per row. One causal forward scores every candidate and a bonus position against the complete target vocabulary. A mismatch emits the model's correction and [rewinds uncommitted KV](../src/wake_engine/paged_kv.py). Accepted counts exclude the correction or bonus. The index is experimental and cross-request. Do not share it across users or tenants. It is never enabled on the memory service.
- **vLLM suffix.** The same vLLM build with its built-in suffix proposer, Arctic Inference suffix tree and up to three speculative tokens. Other suffix parameters remain at their defaults. vLLM automatically disabled asynchronous scheduling for suffix decoding on this build. The normal vLLM baseline kept asynchronous scheduling enabled. A [worker extension](../scripts/open_loop_worker.py) resets the suffix tree before each trace after the previous requests finish. The verifier checks for 48 distinct cached histories after the reset and trial. The proposals and candidate selection policies differ. Their comparison includes differences in the scheduling and proposal implementations. This last block ran separately after the initial comparison.

Each engine column lists **P95 ms / output tokens per second**. The last two columns count Wake verified wins over each vLLM configuration, in the same order as above. All metrics use six paired traces.

| Workload | Adaptive | vLLM | Wake verified | vLLM suffix | Accepted / proposed | vs vLLM | vs suffix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 286.9 / 322.4 | 266.2 / 324.2 | 237.7 / 345.8 | 199.8 / 344.3 | 1854/2374 (78.1%) | 6 / 6 | 0 / 5 |
| Overload | 1302.1 / 820.8 | 1301.1 / 820.5 | 659.5 / 1207.5 | 574.7 / 1325.4 | 3815/5224 (73.0%) | 6 / 6 | 1 / 1 |
| Long ticket | 2118.0 / 856.9 | 2103.0 / 861.6 | 905.5 / 1329.6 | 950.0 / 1362.8 | 7772/10311 (75.4%) | 6 / 6 | 5 / 3 |
| Variable length | 649.5 / 652.5 | 630.6 / 650.6 | 459.8 / 729.4 | 466.1 / 741.9 | 2259/3422 (66.0%) | 6 / 6 | 2 / 1 |
| Varied topics | 2088.6 / 865.5 | 2126.4 / 856.0 | 2028.2 / 870.7 | 2379.2 / 796.4 | 373/1089 (34.3%) | 6 / 5 | 6 / 6 |

Wake verified cleared both gates against ordinary vLLM on all four ticket workloads. On 64-token tickets, it accepted 75.4% of proposed tokens and raised output rate 54.3% relative to the non-speculative vLLM configuration. On varied questions, only 34.3% of far fewer proposals were accepted. The gain against ordinary vLLM dropped to 1.7% in rate and 4.6% in P95. The varied control also showed only a 1.8% P95 and 1.1% rate advantage for **regular** adaptive over ordinary vLLM.

The stronger baseline changes the conclusion. On the long ticket task Wake verified reduced median P95 by 4.7% vs vLLM suffix, winning five of six pairs, but lost 2.4% in median throughput. On the overload task the suffix control had both lower latency and higher throughput. **No ticket workload cleared both gates against the speculative vLLM control.** The useful signal is the opportunity to verify plausible repeated text in parallel. This experiment does not establish a general engine advantage.

On the varied set, Wake verified cleared both gates against vLLM suffix (14.8% lower P95 and 9.3% higher output rate). Here vLLM suffix regressed compared with ordinary vLLM. **None of the five exploratory workloads passed both gates against both vLLM configurations.** There is no basis for claiming a win over the best tested baseline on each workload.

## Independent checks

- **Sampler only.** A fixed, random BF16 logits buffer with 151,936 columns was scored on GPU. CUDA events covered 320 calls per timing (20 graph replays of 16 calls), alternating order over eight measurements. At batch sizes 1, 4 and 8 the median times for float conversion + PyTorch argmax and log-softmax/gather were 48.00, 48.05 and 47.97 µs. Triton took 2.92, 4.10 and 4.91 µs. IDs matched and the largest absolute log-probability difference was below 0.000001. This isolated, hot-buffer timing excludes projection, device-to-host transfer and model execution. Its ratio does not predict service speedup.
- **Numerical checks.** The [independent scorer](../scripts/check_generation.py) used a full Hugging Face BF16 forward on the prompt plus each actual continuation shifted by one token. It re-scored the first eight requests by input order on the first trace of each selected case, never feeding results back to workers. Adaptive agreed with reference argmax at 1,949/1,968 positions (1,960 including ties), vLLM at 1,953/1,968 (1,961 including ties). The experimental verified arm covered five workloads, matching 1,571/1,584 (1,575 including ties). Worst selected-logit deficit was 0.25 for both Wake variants and 0.125 for vLLM. This small subset detects large local discrepancies. It cannot certify identical outputs, factual correctness, or the later suffix arm.
- **Service smoke.** With adaptive selected and a separate isolated store, a real Qwen backend answered a fact, accepted a replacement, and matched expected substrings on 12/12 English and Chinese queries at up to six in flight. Drain and purge reduced retained pages from 90 to zero. A subsequent query passed after resume. These application checks were outside the latency measurements.
- **Tests.** The CUDA test run passed 50 cases across continuous batching, Triton and prefix caching, maintenance, open-loop controls and packed generation. Those include masked vocab tiles, tie-breaking, ragged causal attention against per-row FP32, an EOS inside a replay window, penalty 1.1, and an intentionally wrong draft at a page boundary.

## What changed in the serving path

1. **Sampling and readback.** [Triton operations](../src/wake_engine/packed_ops.py) use a two-stage reduction over the entire vocabulary. Each tile returns a maximum, the lowest winning index and exponential mass. The second pass rescales the masses in FP32 to return the log probability alongside the token ID. [The runner](../src/wake_engine/packed_generation.py) chains at most four graph replays with GPU-resident winner feedback, then copies a compact buffer to pinned host memory. One read waits on the current stream. The counter covers sampling readbacks only. Other synchronization can occur at capture, allocation and error handling. Repetition penalties use a separate GPU processor. An early EOS discards subsequent private positions. Known output caps truncate the window before launch.
2. **Joint work.** A packed batch combines one query from each decoding row with chunks from new prompts. Every causal tile carries its own row, offset, position and valid length. Padding receives a negative slot, with no KV writes. Projection pairs are packed once. Fused residual/RMSNorm, SiLU and RoPE/page writes reduce launches. Decode-only batches use grouped Split-KV. The trade-off is **1,717,682,176 additional bytes** of persistent projection copies on this checkpoint, plus graph buffers. The original parameters stay intact. Equal KV capacity does not imply equal total VRAM.
3. **Backlog.** [The scheduler](../src/wake_engine/continuous.py) keeps FIFO admission and a full per-request page reservation. A prompt can use up to 1,024 total batch tokens at an empty start. Once decode is active the adaptive setting limits incoming prefill to 256 tokens per turn. With one row the readback window is at most two, with a partially occupied batch it is one, and with all eight slots occupied it is at most four. Same-turn cold arrivals sharing the first 128 tokens can wait one iteration to reuse committed prefix pages. Admission does not drop slow work.
4. **Operational boundary.** With 16-token pages, eight decode sizes and thirteen packed token buckets the standard packed runner has at most 21 shapes. Only full prompt pages enter the prefix cache. The worker owns the page pool, packed matrices and graphs together. Drain and purge before replacing the model. No adapters, quantized layers, weight changes, shared mutable models, beam search or concurrent graph replays are supported on this fast path.

### Enable with care

Use `configs/local-qwen15b.yaml` on an isolated CUDA Qwen2 BF16 worker. The ordinary default remains `WS_GENERATION_PATH=standard`. For this opt-in path set these variables before starting the service.

```bash
export WS_PREFIX_CACHING=true WS_PAGED_ATTN_BACKEND=triton
export WS_DECODE_CUDA_GRAPHS=true WS_GENERATION_PATH=adaptive
```

The service enforces a 2,048-token context cap on packed paths. It has a separate default aggregate token budget and its own EOS and repetition settings. Monitor `ws_inference_{forwards,host_reads,joint_forwards,extra_steps,waiting_prefixes,discarded}_total`, page pressure, capture counts and actual traffic latency. Restore `standard` and restart for the previous path. The proposal index below has **no application setting**.

## Experimental contract

- One RTX 4080 Laptop GPU (12 GB, clocks unlocked), driver 581.29, WSL2 Ubuntu 24.04, Python 3.12, Qwen2.5-1.5B-Instruct BF16. Checkpoint SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. Both workers used Torch 2.11.0, Triton 3.6.0, Uvicorn 0.49.0 and FastAPI 0.136.3. Transformers was 4.49.0 on Wake and 4.57.6 on vLLM. vLLM V1 0.23.0 used its async engine, FlashAttention 2, chunked prefill, prefix caching and CUDA graphs. Both vLLM configurations reported disabling pinning on WSL, while Wake explicitly allocated its pinned staging buffers. Speculation disabled for the main comparison. The additional suffix control uses the same vLLM environment.
- Each process ran alone on the GPU. One client in a separate WSL process replayed identical chat-formatted token IDs against the same loopback HTTP wrapper. No retrieval, streaming, automatic retries or online tokenization. Greedy generation, repetition penalty 1, EOS ignored, fixed output counts, up to eight active sequences, 16,384 KV tokens (448 MiB payload), 16-token pages and a 1,024-token batch/prefill ceiling. The previous Wake path counted padded prefill separately. The new joint pass charges decode work to the same ceiling.
- Warm each worker using disjoint seeds. Clear the prefix cache and proposal index before every timed trace. Graphs stay resident. Warmup does not guarantee every later shape is captured. All 48 requests per trace are scheduled independently of completions. Latency includes client dispatch, transport, queue and generation through the full HTTP response. Output tokens/s divides all completed output tokens by elapsed time from the first planned start through the last completion. Idle gaps count. This finite-window rate is arrival-limited in light traffic. It cannot establish sustainable capacity.
- The first attempt stopped on a disconnected HTTP connection in the vLLM solo 4301 trace. The server idle timeout was shorter than the client connection lifetime, consistent with a stale pooled connection. We kept the aborted logs separately, set both servers to 180 seconds and the client to 10 seconds, and restarted the whole comparison. No failed or slow requests were removed from the restarted run.
- All main trials use six paired rounds of 48 prompts. P95 is nearest rank per trial, followed by the median across rounds. A comparison passes for a metric only if it wins at least five of six pairs and improves the ratio of medians by more than 5%. Both gates must pass on the same workload for a joint win. These are engineering thresholds. Six block-ordered repetitions with 48 requests per block do not establish statistical superiority. Mobile GPU power limits, background CPU activity, WSL jitter, captured shapes and order effects remain uncontrolled.

## Deployment decision

Keep the faster regular implementation behind its explicit configuration switch. Measure memory headroom and JIT cold starts on the target service first. Prefer the existing deployment when the extra VRAM or the 2,048-token cap would be unacceptable.

Treat proposals as an experiment for repetitive, isolated jobs. A practical next step is to test **request-local** proposals against the same workloads and a truly independent traffic sample. Measure the fraction of extra scored positions that are accepted, wall time spent verifying, and time lost to a rejected suffix. Disable drafting when saved decode work no longer pays for verification. For the regular path, repeat the fixed-window joint comparison with interleaved randomized worker order and longer runs, recording power limits, clock changes, queue-age percentiles and first-token latency.

## Reproduce

Use the [two environments and checkpoint](OPEN_LOOP.md) with the matched package versions above. Set `W` to the Wake interpreter, `V` to the vLLM interpreter with aiohttp, `MODEL` to a local checkpoint and `RUN` to a new private directory. Use the same thread count on both workers (`OMP_NUM_THREADS=4` here). We set `VLLM_USE_FLASHINFER_SAMPLER=0` in the WSL environment. This workload performs greedy selection. The timing service listens only on localhost.

```bash
mkdir -p "$RUN/raw"
"$W" -m scripts.open_loop --model "$MODEL" --generation --count 48 --rounds 6 --seed 4101 --trace "$RUN/generation.json"
"$W" -m scripts.open_loop --model "$MODEL" --varied --count 48 --rounds 6 --seed 5101 --trace "$RUN/varied.json"
early=$(for n in 41 42 43; do seq "${n}01" "${n}07"; done)
late=$(for n in 44 45 46; do seq "${n}01" "${n}07"; done)
# Start a fresh server for EACH block in the table. Stop it after its client exits.
# Replace "adaptive" with the selected engine. Use "$V" for the vllm server.
"$W" -m scripts.open_loop_worker --model "$MODEL" --engine adaptive
# In another shell with the same variables, run one client with the corresponding flags.
"$V" -m scripts.open_loop --trace "$RUN/generation.json" --output "$RUN/raw" --seeds $early
```

| Order | Fresh workers, in order | Client flags per worker |
|---|---|---|
| 1–2 | vllm, graph | `--seeds $early`, add `--reverse` only for graph |
| 3–4 | adaptive, adaptive | `--seeds $early`, then `--seeds $late --reverse` |
| 5–7 | packed, window, joint | `--cases mixed saturation long ragged --seeds $early` |
| 8–9 | graph, vllm | `--seeds $late`, add `--reverse` only for vllm |
| 10–11 | verified, verified | `--cases mixed saturation long ragged` with early, then late reversed |
| 12–14 | adaptive, vllm, verified | switch to `varied.json`, all seeds, reverse only vllm |
| 15 | suffix (vLLM interpreter) | `generation.json` with `--cases mixed saturation long ragged`, then `varied.json --reverse` in a second client on that same worker |

For the final control we built only the optional Arctic Inference 0.1.1 suffix extension from the [PyPI source distribution](https://pypi.org/project/arctic-inference/0.1.1/), leaving the existing vLLM and PyTorch packages intact. SHA-256 of the archive was `36857e2fbe3ead34821a04be98dfab95086050c1e38199c8fdfe308234fdcf63`. With the unpacked directory in `SRC`, CMake, Python development headers and nanobind 2.9.2 available to the build interpreter, this was the build layout.

```bash
dest="$RUN/runtime/arctic_inference"
mkdir -p "$dest/suffix_decoding"
cp "$SRC/arctic_inference/__init__.py" "$dest/"
cp "$SRC/arctic_inference/suffix_decoding/"{__init__,cache}.py "$dest/suffix_decoding/"
cmake -S "$SRC/csrc/suffix_decoding" -B "$RUN/build" -DPython_EXECUTABLE="$V" -DCMAKE_BUILD_TYPE=Release -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$dest/suffix_decoding"
cmake --build "$RUN/build" --parallel 2
PYTHONPATH="$RUN/runtime:$PYTHONPATH" "$V" -m scripts.open_loop_worker --model "$MODEL" --engine suffix
```

After all workers have exited, run the offline checks.

```bash
"$W" -m scripts.check_generation --model "$MODEL" --trace "$RUN/generation.json" --varied "$RUN/varied.json" --raw "$RUN/raw" --output "$RUN/generation_checks.json"
"$W" -m scripts.report_generation --trace "$RUN/generation.json" --varied "$RUN/varied.json" --raw "$RUN/raw" --report "$RUN/timing.json"
python -m scripts.report_generation --report "$RUN/timing.json"
# Recompute the checked-in report using the standard library alone
python -m scripts.report_generation
```

SHA-256 of the two generated input bundles on this tokenizer was `ffde6639a26a8883fbecaa04fac1164be1e471488f56b34ce863e20fcf5ad199` and `67b4fc65a471c5676a95182c198472abcc5b3e44b2a56bc556623239c11abead`, respectively. The [report verifier](../scripts/report_generation.py) checks trial and seed coverage, launch accounting, scheduled times, aggregate metrics, match-count bounds, and links the GPU probes to trace and output hashes. The public files contain timings, counts and hashes only. Exact token matches and teacher scores need a new local run to reconstruct, and bitwise reproducibility across different batch shapes is not assumed.
