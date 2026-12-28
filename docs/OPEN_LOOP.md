# Open-loop inference on a single 12 GB GPU

[Primary timings](../reports/perf/open_loop.json) · [Route sweep](../reports/perf/route_sweep.json) · [Step timings and replay checks](../reports/perf/paged_replay.json) · [Previous operator and closed-loop measurements](SERVING_AUDIT.md)

**The largest improvement was in admission control.** A request with a different output cap at the head of the FIFO could keep seven slots idle. On alternating 4/28-token continuations, changing only that rule cut median trial P95 from 14,793.8 to 2,011.1 ms. Graph replay with packed metadata reduced it to 478.4 ms. vLLM reached 268.8 ms. The original queue was especially vulnerable to this ordering.

**vLLM had lower P95 in all 18 paired primary trials.** Treat the one-token results as a separate, narrow decision task. Neither suite measures full memory-agent latency or free-form answer quality.

## Six workloads

Each row uses three paired 48-request traces. P50 and P95 are nearest-rank values per trace, then medians across traces, in milliseconds from **scheduled arrival to final HTTP response**. The client is a separate process. No arrival waits for a previous response. A slow engine must finish its backlog. All 2,736 timed primary requests, including one extra scheduling arm for the mixed case, completed without transport or engine errors. The largest primary per-trial P95 dispatch lag was 3.211 ms.

| Workload | Offered traffic | Input → output tokens | Original P95 | Optimized P50 / P95 | vLLM P50 / P95 | Exact optimized vs vLLM |
|---|---|---|---:|---:|---:|---:|
| Short | Regular 2/s | 64 → 16 | 375.8 | 158.8 / 168.2 | 135.6 / 143.9 | 124/144 |
| Shared manual | Poisson 12/s | 598 → 16 | 683.4 | 215.4 / 254.1 | 150.2 / 161.8 | 125/144 |
| Mixed limits | Poisson 24/s | 598 → 4 or 28 | 14,793.8 | 156.6 / 478.4 | 64.8 / 268.8 | 122/144 |
| Burst | 8 every 250 ms | 64 → 16 | 897.4 | 183.7 / 190.6 | 160.2 / 167.7 | 110/144 |
| Label routing | Poisson 40/s | 604 → 1 | 46.2 | 17.3 / 45.6 | 22.2 / 42.1 | 144/144 |
| Overload | Regular 80/s | 598 → 32 | 4,505.1 | 1,029.2 / 1,908.9 | 692.0 / 1,250.8 | 93/144 |

The completion rate divides successes by elapsed time from the first scheduled arrival through the last response, including idle time. These are **finite runs**, not sustainable capacity estimates. Input lengths include chat formatting. Short requests may share a 16-token block.

| Workload | Original req/s | Optimized req/s | vLLM req/s | Optimized vs vLLM output tokens/s | Completed ≤500 ms, original / optimized / vLLM |
|---|---:|---:|---:|---:|---:|
| Short | 2.01 | 2.03 | 2.03 | 32 / 32 | 144 / 144 / 144 |
| Shared | 11.58 | 12.36 | 12.47 | 198 / 199 | 57 / 144 / 144 |
| Mixed | 2.76 | 21.65 | 22.38 | 346 / 358 | 3 / 137 / 144 |
| Burst | 22.35 | 33.58 | 33.88 | 537 / 542 | 48 / 144 / 144 |
| Label routing | 45.61 | 46.77 | 46.42 | 46.8 / 46.4 | 144 / 144 / 144 |
| Overload | 9.50 | 19.45 | 26.31 | 622 / 842 | 0 / 24 / 41 |

## Where the time went

1. **Head-of-line blocking.** The original mixed case took 768 scheduler iterations in each trace and admitted zero refills. With per-row limits, 47/48 rows joined live work in each trace. Each row still reserves enough pages for its full prompt and maximum output. The fixed-batch fallback retains a common output limit. Average queue wait was 7,424.1 ms originally, 538.5 ms with the scheduling change and 17.0 ms with replay. The scheduler-only arm reached 12.36 req/s and 26/144 completions within 500 ms.
2. **Repeated forward launches.** The GPU worker captures a Qwen2 forward on a side stream. Positions, input IDs, page tables, physical write slots and lengths travel in a single int32 staging buffer. Only the current sequence lengths bound page reads. Buckets at 31, 63 and 128 pages preserve the Triton Split-KV choices. Sampling, stop conditions, prefix commits and scheduling remain outside capture. Graphs store no reusable answers.
3. **Limits.** The cache holds at most 32 shapes per model/pool, including at most 16 non-decode shapes. Graphs cover batches up to 8 and cached suffixes up to 64 tokens. Fresh prefill, unsupported shapes and quantized models stay eager. Purging the pool drops captured storage references. A capture exception fails its batch and discards the pool. A new shape incurs warmup and capture time. In the first routing trace there were four new captures and P95 was 152.8 ms. All 13 captures during timed traffic remain in the primary results.

Separate synchronized step measurements use three passes per shape. The first pass warms the model. Each median covers 32 decode iterations. The CPU submission interval can overlap GPU execution. It cannot identify pure CPU or device time. For short B1, forward-call return time fell from 19.13 to 0.23 ms, while the sampling and synchronization interval rose from 1.18 to 8.72 ms. Adding component medians will not generally reproduce a step median.

| Prompt tokens | Batch | Original step ms | Optimized step ms |
|---|---:|---:|---:|
| 63 | 1 | 21.0145 | 9.3871 |
| 63 | 8 | 20.9640 | 10.3682 |
| 597 | 1 | 21.8152 | 9.6832 |
| 597 | 8 | 22.8885 | 10.5451 |

The remaining gap grows under overload. Wake-Sleep still synchronizes chosen tokens to the host and runs decode and incoming prefill as separate forwards. vLLM used asynchronous scheduling and FlashAttention. The next useful test is a GPU timeline of host waits and the two forwards before assigning a causal share of the gap to either.

## Output checks

All 864 optimized first tokens matched vLLM. **718/864** full continuations matched vLLM, and **774/864** matched the original Wake-Sleep configuration under independent open arrivals. BF16 execution order and different batch composition can change greedy choices. Those mechanisms are plausible explanations, not a proof for any one divergence. All three primary arms returned the expected U/R label on 144/144 routing requests. The other prompts have no reference answer. Matching length is only a work control.

A separate control holds the refill schedule fixed. The same Qwen2.5-1.5B weights drive independent eager and replay pools for the first 48 prompts of each workload, with deterministic groups of 3, 1, 4 and 2 admissions up to capacity. The checker compares every sampled ID, completion index, live page list and length, then checks for pinned pages. **288/288 sequences, 4,656/4,656 positions and 288/288 rounded confidence scores matched**, with 695 graph replays. This rules out a mismatch for those tested execution plans. It does not prove equality across all schedules.

## Follow-up on label routing

The first routing result suggested lower P50 but included shape-capture stalls. A follow-up used six fresh seeds and four offered rates per seed. Each request contains a shared system manual, a unique ticket and an explicit urgent/routine field. The model emits a single label, U or R, by greedy decoding over the full vocabulary. There is no label lookup, answer cache or restricted output head. Each of the **768 distinct tickets** is reused at four rates, giving 3,072 decisions per engine. Both engines scored 3,072/3,072. No transport errors occurred. The largest trial P95 client launch delay was 2.058 ms.

Each new worker received a separate 512-request primer at 40, 80, 160 and 40 requests/s after the short warmups. Prefix KV was reset before each measured trial. There were no new Wake graph captures during timed trials. The two blocks swapped engine order and reversed workload order. The rule set before this follow-up requires perfect labels, a lower latency in at least five of six paired trials, and more than 5% improvement in the median of that percentile. It is a screening rule, not a significance test. Each rate has six pairs, and the four rates share tickets.

The original scheduler was replayed afterwards for attribution. Its four P50 / P95 pairs in ascending load order were 31.75 / 54.46, 31.50 / 52.50, 37.08 / 52.91 and 40.64 / 62.01 ms. It also scored 3,072/3,072. Its largest trial P95 dispatch lag was 4.289 ms. We checked that adding those controls left every original Wake and vLLM measurement, trace hash and gate decision unchanged. Including these controls, the primary and follow-up campaigns covered **11,952 timed requests**, with no failures. The following table compares the optimized worker to vLLM.

| Offered req/s | P50 ms, Wake / vLLM | P50 reduction | P50 wins | P95 ms, Wake / vLLM | P95 wins | Completed req/s, Wake / vLLM |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 21.12 / 25.04 | 15.6% | 5/6 | 39.93 / 42.75 | 4/6 | 10.09 / 10.08 |
| 40 | 16.24 / 18.59 | 12.6% | 6/6 | 34.66 / 36.59 | 4/6 | 40.26 / 40.21 |
| 80 | 17.84 / 22.46 | 20.6% | 6/6 | 27.71 / 33.11 | 4/6 | 79.96 / 80.01 |
| 160 | 21.72 / 30.07 | 27.8% | 6/6 | 32.00 / 45.20 | 4/6 | 157.88 / 158.12 |

Only P50 cleared the rule. The 160/s block contains an outlier at seed 2501 (vLLM P50 81.67 ms, P95 180.81 ms, Wake P50 29.73 ms, P95 88.35 ms). It remains in the report. At 80/s, the P50 advantage spans all six pairs, while both engines completed roughly the offered load. **There is no demonstrated throughput or reliable tail-latency lead.** This is a warmed, single-step task dominated by cached suffix prefill. It gives no evidence of superior long-form decoding or of real-world incident triage quality.

## Controls and limits

- One RTX 4080 Laptop GPU (12 GB, driver 581.29), i9-13900HX, Windows 11 and Ubuntu 24.04 via WSL2. Engines ran sequentially, one GPU, one replica, no competing benchmark model. Desktop activity, GPU clocks and thermals were not locked. The client also ran inside WSL. These are local observations.
- Same local Qwen2.5-1.5B-Instruct checkpoint at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, weight SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. The generator tokenizes once with Transformers 4.49.0. The client sends those IDs to both workers. Unique inputs, greedy BF16, repetition penalty 1, fixed-length generations with EOS stopping disabled. This can continue past a natural answer.
- Python 3.12.3, PyTorch 2.11.0 (CUDA 13), Triton 3.6.0, Uvicorn 0.49.0, asyncio, h11, 4 OpenMP threads. Wake-Sleep requires Transformers 4.49.0 for its Qwen2 attention hook. vLLM 0.23.0 used 4.57.6. Primary FastAPI versions were 0.138.2 and 0.136.3 respectively. The independent routing sweep matched both at 0.136.3.
- Both workers use the [same non-streaming FastAPI endpoint](../scripts/open_loop_worker.py). The Wake-Sleep scheduler and vLLM V1 AsyncLLM handle generation. No retrieval, chat API, network outside localhost, or client-side text tokenization during timing. Response contains token IDs. Worker timing is recorded separately. These are completion latencies, **not TTFT**. The comparison does not include the vLLM OpenAI server.
- 8 active sequences, 2,048-token context per request, nominal 16,384 KV tokens (448 MiB BF16), 16-token pages, prefix reuse enabled. Wake-Sleep has one extra masked padding page. 1,024-token chunk budget limits padded prefill work in Wake-Sleep and combined scheduled tokens in vLLM. No artificial batching delay. vLLM used FlashAttention 2, full decode and piecewise prefill CUDA graphs. FlashInfer top-k/top-p sampling was disabled after an NVCC/header mismatch. Greedy decoding uses neither top-k nor top-p. The two runtimes still have different scheduling and precision paths.
- Primary order was vLLM rounds 1–2, original in reverse order, mixed-only scheduling, optimized, vLLM round 3 reversed. Each new process received one single request and a staggered eight-request wave per workload. The client resets prefix KV before each trial. Code, CUDA graphs and allocator state survive a reset. Offered Poisson rates describe a distribution, not the exact rate of a finite sample.
- `stock` uses the same measurement hooks with both changes disabled. `mixed` allows independent caps only in supported paged decoding. `graph` adds packed replay. The generator and verifier reject incomplete runs for publication. If rerunning under overload, retain failed trial files and inspect errors before interpreting latency.

## Reproduce

Run from the repository root with an offline model. Keep the two environments separate. Use a new scratch directory per campaign. The example expects a CUDA-capable Linux installation with compatible runtime libraries. Set `MODEL` to the checkpoint directory and `RUN` to a fresh scratch directory. Use the service extras and `accelerate` in the Wake environment and `aiohttp` in the vLLM client environment.

```bash
mkdir -p "$RUN"
uv venv --python 3.12 "$RUN/wake"
uv venv --python 3.12 "$RUN/vllm"
W="$RUN/wake/bin/python"
V="$RUN/vllm/bin/python"
uv pip install --python "$W" -r pyproject.toml --extra service torch==2.11.0 transformers==4.49.0 'accelerate<2' fastapi==0.138.2 uvicorn==0.49.0 httpx
uv pip install --python "$V" vllm==0.23.0 transformers==4.57.6 fastapi==0.136.3 uvicorn==0.49.0 aiohttp==3.14.1
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=2
export WAKE_SLEEP_CONFIG="$RUN/isolated.yaml"
printf 'model:\n  backend: mock\nmemory_store:\n  sqlite_path: "%s/idle.sqlite"\n  qdrant_mode: memory\n' "$RUN" > "$WAKE_SLEEP_CONFIG"

"$W" -m scripts.open_loop --model "$MODEL" --trace "$RUN/load.json" --count 48 --rounds 3 --seed 1301
"$W" -m scripts.open_loop --model "$MODEL" --trace "$RUN/sweep.json" --route-sweep --count 128 --rounds 6 --seed 2101
```

Start **one** localhost worker at a time. In a second shell with the same variables, drive it and stop the worker after the client finishes. The original measurement used this mock configuration to isolate unrelated service startup. Importing the scheduler now defers the default application. The benchmark constructs and verifies its own GPU backend.

```bash
# Worker shell. Use W for stock, mixed or graph. Use V for vllm.
"$W" -m scripts.open_loop_worker --model "$MODEL" --engine graph
# Client shell
"$V" -m scripts.open_loop --trace "$RUN/load.json" --output "$RUN/raw"
```

For the primary campaign use the following client options per new worker. Omit extra options for the optimized run.

| Worker | Client options |
|---|---|
| vllm | `--seeds 1301 1302 1303 1304 1305 1306 1401 1402 1403 1404 1405 1406` |
| stock | `--reverse` |
| mixed | `--cases mixed` |
| graph | none |
| vllm | `--seeds 1501 1502 1503 1504 1505 1506 --reverse` |

For the sweep use FastAPI 0.136.3 in both environments, `--trace "$RUN/sweep.json" --output "$RUN/sweep-raw"` and two blocks. First run vllm then graph with `--seeds 2101 2201 2301`. Then restart graph and finish with vllm, both with `--seeds 2401 2501 2601 --reverse`. Identical priming and per-trial prefix resets are built into the driver.

Complete the sweep with the additional stock controls in the same output directory. Use a fresh stock worker for each block, first with `--cases route80` for both seed blocks in the order above, then with `--cases route10 route40 route160` for the same two blocks. Keep the reverse flag on the second block each time.

```bash
"$W" -m scripts.report_open_loop --trace "$RUN/load.json" --raw "$RUN/raw" --report "$RUN/primary.json"
"$W" -m scripts.report_open_loop --trace "$RUN/sweep.json" --raw "$RUN/sweep-raw" --report "$RUN/routing.json"
"$W" -m scripts.check_paged_replay --model "$MODEL" --trace "$RUN/load.json" --count 48 --output "$RUN/parity.json"
"$W" -m scripts.open_loop --model "$MODEL" --trace "$RUN/profile.json" --count 16 --rounds 1 --seed 101
"$W" -m scripts.profile_wake_step --model "$MODEL" --trace "$RUN/profile.json" --output "$RUN/eager.json"
"$W" -m scripts.profile_wake_step --model "$MODEL" --trace "$RUN/profile.json" --graph --output "$RUN/packed.json"
```

The public timing vectors contain no prompt or output IDs. The CPU verifier recomputes latency, completion rates and aggregate comparisons. Exact token agreement is counted during private export. Digests and counts alone cannot independently reconstruct the responses. Queue-time totals are combined using `math.fsum` to keep rounding stable across Python versions.

```bash
python -m scripts.report_open_loop
python -m scripts.report_open_loop --report reports/perf/route_sweep.json
```

### Using the optimization in the service

In an additional application smoke check, a local FastAPI test client inserted a fact, replaced it and issued 12 English/Chinese queries with up to six in flight against the real 1.5B backend. All returned the expected answer substring. Drain and purge reduced retained pages from 90 to zero and a query succeeded after resume. These checks used an isolated store and were excluded from all latency numbers.

For `configs/local-qwen15b.yaml`, mixed-limit admission is enabled by default for supported paged decoding. `WS_MIXED_OUTPUT_LIMITS=false` restores the old admission policy. Graphs are **opt-in**. Use `WS_PREFIX_CACHING=true`, `WS_PAGED_ATTN_BACKEND=triton` and `WS_DECODE_CUDA_GRAPHS=true` on a single serialized, unquantized Qwen2 inference worker. The ordinary service retains its own request limits and default sampling settings. Run a representative warmup, inspect `ws_inference_graph_captures_total` and `ws_inference_graph_replays_total`, and check the tail under the target concurrency. Drain and purge before replacing weights or reusing storage. Disable graphs and restart if the model or runtime does not support safe capture.
