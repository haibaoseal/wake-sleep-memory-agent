# What the serving speedups measure

[Decode measurements](../reports/perf/decode_audit.json) · [HTTP pairs](../reports/perf/prefix_audit.json) · [Verifier](../scripts/verify_serving_audit.py) · [Maintenance tests](../tests/test_inference_maintenance.py)

From the repository root, use `python scripts/verify_serving_audit.py` to recompute the comparisons with the standard library. The CPU tests also reject missing shapes, invalid errors, cache accounting drift, and changed outputs. Timings require the GPU run below.

## Single-layer decode

Hardware and runtime were RTX 4080 Laptop 12 GB, PyTorch 2.8.0+cu129 and Triton 3.4.0. Inputs are synthetic BF16 tensors with Qwen2.5-1.5B head dimensions (12 Q heads, 2 KV heads, width 128, page size 16). A trial writes the new K and V and attends to the resulting sequence. Page lookup arrays, physical layout initialization and model loading are outside timing. CUDA events bracket the timed work. A separate 96 MiB write precedes each measurement. This applies cache pressure without establishing hardware miss counts.

| Method | B1, T128 | B8, T2048 | B16, T2048 | Extra MiB at B16 |
|---|---:|---:|---:|---:|
| Gather and repeat KV before SDPA | 35.84 | 674.82 | 1,353.73 | 208.000 |
| Gather and PyTorch enable_gqa | 105.42 | 1,764.35 | 3,874.32 | 674.688 |
| Gather and fold query heads into rows | 31.74 | 229.38 | 324.75 | 32.250 |
| Per-head Triton on pages | 20.48 | 210.94 | 339.06 | 0.047 |
| Grouped Triton on pages | 15.36 | 66.66 | 120.83 | 0.237 |
| Contiguous KV and PyTorch enable_gqa | 96.26 | 1,707.01 | 3,727.87 | 642.688 |
| Contiguous KV and folded query rows | 19.46 | 107.33 | 124.93 | 0.094 |

Times are medians of seven P50 values in microseconds. Each round changes the random data and page permutation. The seven methods rotate through every measurement position, with 20 warmups and 80 measurements per method and round. Extra memory is peak additional PyTorch allocation above already resident inputs. A fresh write position is poisoned before each correctness check. Outputs must match explicit FP32 grouped attention with TF32 disabled and absolute tolerance 0.01. Across all seven B16 grouped runs the maximum absolute error was below 0.00055.

For a single query token, all six query heads in a group see exactly the same history. Viewing them as six independent query rows lets SDPA read a single KV head without explicit copies. This transformation only holds for the shared attention mask in this experiment. It is not a general causal prefill implementation.

At B16, compared to that **paged** control, grouped Triton is **2.69×** faster. Compared to **already contiguous** folded KV it is only **1.03×**, with more temporary memory. The latter reference charges no conversion from pages. PyTorch backend selection and the cost of enable_gqa are device and build dependent. No comparison with vLLM or FlashInfer is implied. The earlier 10.91× in [the original results](RESULTS.md) came from a different run against explicit repetition.

## HTTP service with an initially empty prefix cache

Four paired local runs (AB, BA, BA, AB) used the offline Qwen2.5-1.5B-Instruct checkpoint. A disables automatic prefix caching and B enables it. Each process warms the model on eight queries and purges the KV pool before measurement. Each arm runs 64 closed-loop requests with 16 clients, a shared handbook of approximately 512 words, 64 distinct request numbers, eight repeated retrieval facts, mixed output lengths, a 24-token cap, a batch cap of eight, and 1,024-token prefill chunks. Prompts share substantial context by design.

| Pair | A req/s | B req/s | A HTTP P95 ms | B HTTP P95 ms | B prefix hits |
|---|---:|---:|---:|---:|---:|
| AB | 6.66 | 9.44 | 3151.46 | 2158.84 | 62/64 |
| BA | 7.00 | 10.34 | 2626.31 | 1777.81 | 62/64 |
| BA | 6.91 | 10.05 | 2619.81 | 1888.02 | 62/64 |
| AB | 7.31 | 10.39 | 2549.04 | 1745.04 | 63/64 |

The ratio of median throughputs gives **+46.6%**. The median of run-level HTTP P95 values decreased **30.1%**. All 256 paired answers matched, all 512 requests completed, and each pair conserved the sum of computed and reused prompt tokens. A hit can reuse only part of a prompt. The first wave populates an empty cache, and later requests can reuse it. Earlier hot-cache measurements reused the same eight warmup questions. These workloads do not estimate open-loop capacity or general answer quality.

## Reproduce or maintain a local worker

Use an environment with the serving dependencies, Triton, CUDA, and a local Transformers checkpoint. Choose fresh destinations. Raw HTTP rows stay in the ignored outputs directory.

```bash
python -m scripts.benchmark_decode_audit --output outputs/decode-local.json
python -m scripts.benchmark_prefix_audit --model /path/to/Qwen2.5-1.5B-Instruct --output outputs/prefix-local
python -m pytest -q tests/test_inference_maintenance.py tests/test_serving_audit.py
```

Maintenance is disabled unless the batch scheduler exists and an operator supplies a separate `WS_MAINTENANCE_KEY`. Keep it distinct from the query credential. Use the value as a bearer token over a private, protected connection. The audit runner generates an ephemeral key for its child process. It binds to loopback.

1. POST `/v1/admin/inference/drain`. Readiness becomes 503. New query requests on both API paths get 503 with Retry-After. Liveness stays available. Previously admitted multi-pass queries can finish.
2. Poll POST `/v1/admin/inference/status` until idle. A cancelled HTTP waiter cannot release a live worker's slot. Decoder teardown counts as busy even after the last future resolves.
3. POST `/v1/admin/inference/purge` to discard the idle KV pool. It returns 409 unless the scheduler is both draining and idle. It does not release model weights or guarantee that the CUDA allocator returns memory to the OS.
4. POST `/v1/admin/inference/resume` and check `/readyz`. Monitor `ws_inference_draining`, `ws_inference_drain_rejections_total` and `ws_inference_pool_purges_total`.

This protocol targets one inference scheduler per process. It does not coordinate multiple replicas, stop LoRA jobs or change persistent memories. If an in-flight kernel hangs, leave the instance out of rotation and follow the operator's recovery procedure.
