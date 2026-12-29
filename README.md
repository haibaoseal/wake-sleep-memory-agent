# Wake-Sleep Memory Agent

[![CI](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haibaoseal/wake-sleep-memory-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Run locally](#local-setup-and-api-usage) · [Serving audit](docs/SERVING_AUDIT.md) · [Latest replay](docs/FACTOR.md) · [Earlier measurements](#earlier-serving-experiments)

Wake serves a memory-backed answer from an active snapshot. Sleep consolidates updates in the background, tests the candidate and checks the snapshot version before publishing it. A separate single-GPU lab measures how scheduling, draft decoding and numerical precision affect the answers returned under load.

| Goal | Start here |
|---|---|
| Try the service | Start the [local API and console](#2-run-the-api-and-submit-asynchronous-sleep-tasks) with the mock backend. No GPU or account required. |
| Check a release | Run `python -m scripts.report_factor` from a checkout with Python 3.11+. The standard library is sufficient. Add `--require-pass` to fail a missed serving goal. |
| Inspect a burst | Download the [offline report](docs/Factor-Review.html) to inspect the queue, short-task tails, component effects and score errors. |
| Reproduce on GPU | Read the [comparison rules](docs/FACTOR.md) and run `bash scripts/run_stable.sh --factor --check` in the two configured environments. |
| Test your local inputs | Use the [batch canary](docs/BATCH_CANARY.md) to find the first token affected by batch order. The report omits prompts, outputs and token IDs. |

**[What survived a seven-arm ablation](docs/FACTOR.md)** · In 14,973 timed generations on one RTX 4080 Laptop, the compact FIFO implementation matched the previous FIFO output on all 2,139 requests. Median deadline-qualified throughput rose from 3.059 to 3.345 answers/s, with 88 more eligible answers delivered on time. All 480 sampled full-vocabulary logit vectors matched bit for bit. The joint scheduling and risk policy won both metrics against both vLLM controls in just 1/6 windows. Its automated quality screen reached only 57.65% balanced accuracy on 72 blinded answers. **No release claim.**

**[Verified delivery on one GPU](docs/STABLE.md)** · With E5 and NLI checks inside the clock, Wake guarded delivered a median P95 of 1,751 ms and 3.492 qualified requests/s across six Azure arrival windows. That improved both medians over vLLM standard and one-token draft decoding. Only 2/6 windows beat both on both metrics, and automatic acceptance reached 64.17% against a 70% floor. **No stable win.** On the same GPU, controlling BF16 reductions yielded bitwise-identical full logits on 384/384 tested prefix and batch comparisons. The two Wake arms each reproduced all 24 sampled sequences across four layouts.

### Earlier serving experiments

**[Serving under a quality constraint](docs/CONTRACT.md)** · Wake FIFO did not clear all predeclared thresholds. On 1,663 generated answers per arm, FIFO changed median scheduled P95 by −16.9% and on-time qualified answers/s by +0.2% vs default vLLM. Against one-step drafting those differences were −19.1% and +0.7%. Pooling the full durations reverses the narrow throughput lead over default vLLM. FIFO had 1,000 on-time qualified answers against 1,011.

<details>
<summary>How the serving stack evolved, from short outputs to minute-long bursts</summary>

**[Minute-scale replay and answer quality](docs/MINUTES.md)** · What fits inside a one-second budget? On 8,492 timed requests, predicted Wake cut median short-task P95 from 379.2 to 161.3 ms against default vLLM. Its quality-qualified throughput rose 4.4% against default and 2.9% against native one-step drafting. The required gain was over 5% against each. **No arm reached 70% quality.** On the same precision path FIFO had higher goodput than predictive scheduling. These are synthetic requests at original Azure arrival times, with all three task families tied to declared caps.

Open [Minute-Review.html](docs/Minute-Review.html) locally to vary the deadlines, or run `python -m scripts.report_minutes` for the verdict. Add `--json` for automation and `--require-pass` to fail on an unmet performance or quality requirement. No model, credentials or GPU are required to inspect the published results.

**[Long generation and production arrival times](docs/NATURAL.md)** · Wake now handles natural EOS during draft verification and fills missing assistant KV in chunks. On one RTX 4080 Laptop, long-answer P95 fell 21.4% and throughput rose 17.2% vs default vLLM. With mixed 128–512-token caps and Azure arrival offsets, median gains narrowed to 5.3% and 8.7%. Both metrics won in only 4/6 burst windows. The [independent answer checks](docs/NATURAL.md#what-the-answers-contain) distinguish topical relevance from correct inventory answers. All five arms failed the first-line number check on every mixed request. The burst and paced workloads missed the quality gates. Run `python -m scripts.report_natural` and `python -m scripts.report_burst_refill` to verify both studies.

**[Request-isolated small-model decoding](docs/ISOLATED.md)** · The 0.5B assistant and 1.5B target keep separate KV and pass candidate IDs on GPU. In 18 paired open-arrival trials on a 12 GB RTX 4080 Laptop, adaptive Wake beat the P95 and output throughput of non-speculative vLLM and vLLM at depths 1, 2 and 3 in the same trial every time. On 80 requests/s, P95 fell 21.0% and throughput rose 18.5% against base vLLM. **The overall gate failed.** First tokens agreed on 982/1,008 requests, one short of the 97.5% threshold. Fixed depth two also beat adaptive Wake on both medians in all three workloads. Run `python -m scripts.report_isolated` for the primary verdict.

**[Matched-rate follow-up](docs/ISOLATED.md#matched-rate-replication)** · Disabling discrete resets while keeping adaptive depth passed the follow-up gates on 48 fresh bilingual prompts. At 32/s and 80/s, both metrics beat default and one-step vLLM in all 12 paired trials. Against default, median P95 fell 23.6% and 15.4%, with throughput up 15.9% and 13.0%. First tokens matched on 712/720 requests and complete outputs on 330/720. These synthetic bursts use greedy fixed-length generation with private KV. Semantic equivalence remains untested. The neural assistant is a benchmark path.

**[Adaptive speculative decoding](docs/ADAPTIVE.md)** · A 0–7 token controller uses observed acceptance, verification time and queue pressure. In 9,984 paired open-arrival requests on one RTX 4080 Laptop, Wake beat all three vLLM controls on both median metrics for new template pairs and overloaded repeated tickets. Against vLLM suffix 7 on tickets, P95 fell 13.2% and throughput rose 8.4%, with simultaneous wins in 4/6 trials. Varied questions gained just 0.06% throughput against non-speculative vLLM. The gains depend on sharing synthetic output patterns within a trial. The application only supports opt-in, request-local proposals. Check the numbers with `python -m scripts.report_adaptive`.

**[Generation on a single 12 GB GPU](docs/GENERATION.md)** · The packed Qwen2 path feeds GPU winners directly into subsequent decode steps and schedules prefill and decode together. On paired variable-length synthetic traces, P95 fell from 1,506.8 to 649.5 ms and throughput rose from 433.6 to 652.5 output tokens/s. vLLM reached 630.6 ms and 650.6 tokens/s. No regular workload cleared both comparison gates. The report also measures an isolated speculative variant, its sensitivity to repeated phrases and a vLLM suffix-decoding control. Run `python -m scripts.report_generation` to recompute the public data on CPU.

**[Earlier open-arrival campaign](docs/OPEN_LOOP.md)** · On Qwen2.5-1.5B-Instruct, independent per-row limits and CUDA graph replay reduced mixed-length P95 from 14,794 to 478 ms. vLLM 0.23.0 reached 269 ms and led P95 on all six primary workloads. In a separate warmed, single-token routing test at 80 requests/s, Wake-Sleep reached 17.84 ms P50 versus 22.46 ms for vLLM, winning 6/6 pairs with identical labels. P95 won only 4/6. [Recompute the metrics offline](scripts/report_open_loop.py) with `python -m scripts.report_open_loop`.

</details>

![Seven measured decode paths on the same inputs. The active service in this screenshot uses the mock backend.](docs/console.png)

**[Serving audit and operational guide](docs/SERVING_AUDIT.md)** · Verify the published comparisons with `python scripts/verify_serving_audit.py`. At B16/T2048, grouped Triton took 120.83 µs versus 324.75 µs for copy-avoiding GQA after a paged gather, and 124.93 µs with already-contiguous KV. In four paired HTTP trials with an initially empty prefix cache, caching raised median throughput 46.6% on repeated context. All 256 paired outputs matched. The new drain, purge and resume endpoints are opt-in.

A local continual-learning memory service for LLM agents built around two components:
1. **Wake (Online Serving)**: A SQLite + Qdrant conflict-override memory store with B-Tree indexed multi-hop graph traversal and an optional LoRA parametric bridge inside `POST /v1/wake/query`.
2. **Sleep (Offline Consolidation)**: An asynchronous background LoRA consolidation worker (`POST /v1/sleep/jobs`, `202 Accepted`, cancellable, generation-CAS guarded) with self-distillation + KL/L2-SP regularization, `merge_and_unload()` serving, and a paired-bootstrap regression gate.

```text
Online Wake (/v1/wake/query)                         Offline Sleep (/v1/sleep/jobs -> 202)
----------------------------                         --------------------------------------
User Question                                        ACTIVE Memories + Non-Test Anchors
  -> [Optional] Merged LoRA Parametric Bridge          -> Background LoRA Trainer (KL + L2-SP)
  -> SQLite B-Tree Entity Index + Qdrant Retrieval     -> Shadow Gate (Held-Out + 500-Item Reg)
  -> Active-Graph Multi-Hop Expansion                  -> Generation CAS Check (abort if rolled back)
  -> Answer + ttft_ms + e2e_ms + /metrics              -> Atomic Publish / Manual Rollback + Audit Chain
```

[Results](docs/RESULTS.md) is generated from the committed JSON reports. The [evidence map](docs/EVIDENCE_MAP.md) links each experiment to its inputs and reporting conventions. Simulated outputs carry `"simulated": true` and are excluded from benchmark results.

---

## Core Experimental Findings (RTX 4080 12GB, BF16, `simulated: false`)

| Area | Benchmark / Scope | Baseline | Wake-Sleep Result | Source JSON |
|---|---|---:|---:|---|
| **Single-Hop Conflicts** | Official `MemoryAgentBench` SH (`6k+32k`, 200q, `Qwen2.5-1.5B`) | Pure RAG `42.50%` | **`83.00%`** (`+40.50 pp`) | [`conflict_sh_200q_qwen15b.json`](reports/mab/conflict_sh_200q_qwen15b.json) |
| **Single-Hop Conflicts** | Official `MemoryAgentBench` SH (`6k+32k`, 200q, `Qwen2.5-0.5B`) | Pure RAG `43.00%` | **`73.50%`** (`+30.50 pp`) | [`conflict_sh_200q_qwen05b.json`](reports/mab/conflict_sh_200q_qwen05b.json) |
| **Multi-Hop Conflicts** | Official `MemoryAgentBench` MH (`6k+32k`, 200q, `Qwen2.5-0.5B`) | Pure RAG `2.00%` | **`50.50%`** (`+48.50 pp`, Active-Graph) | [`conflict_mh_200q_qwen05b.json`](reports/mab/conflict_mh_200q_qwen05b.json) |
| **Multi-Hop Conflicts** | Official `MemoryAgentBench` MH (`6k+32k`, 200q, `Qwen2.5-1.5B`) | Pure RAG `3.50%` | **`50.00%`** (`+46.50 pp`, Active-Graph) | [`conflict_mh_200q_qwen15b.json`](reports/mab/conflict_mh_200q_qwen15b.json) |
| **Layer-Targeted LoRA (A9)** | 12 facts / 36 held-out q, `Qwen2.5-1.5B` (3 seeds, 500-item reg) | Attn `76.85%` (`1.07%` drop) | **Upper MLP `L14–27`: `84.26%`** (`0.60%` drop, `16.5` tok) | [`a9_mlp_vs_attn_lora_qwen15b.json`](reports/ablation/a9_mlp_vs_attn_lora_qwen15b.json) |
| **2-Hop CLS vs Equal-Compute (A10)** | 12 synthetic aliases + 120 updates / 36q (`1.5B`, `bge-m3`, 3 seeds) | 1-Pass RAG `8.33%`; 2-Pass RAG `30.56%`; 1-Hop SM `47.22%`; 2-Hop Graph `80.56%`; **2-Pass SM `97.22%`** | **Online CLS `100.00%`** (`0` alias DB rows, `-22%` tokens vs 2-Pass SM) | [`a10_equal_compute_control.json`](reports/ablation/a10_equal_compute_control.json), [`a10_parametric_bridge_2hop.json`](reports/ablation/a10_parametric_bridge_2hop.json) |
| **100-Alias Scaling (A11)** | 100 aliases + 200 updates / 100 unseen-style q (`1.5B`, `bge-m3`) | 2-Hop Graph `92.0%` (`439 ms` e2e); 2-Pass SM `100.0%` | CLS bridge drops to **`23.0%`** (`86.0%` overall, `0.80%` drop) | [`a11_scaling_100_aliases.json`](reports/ablation/a11_scaling_100_aliases.json) |
| **Anti-Forgetting (A7 / A2)** | Full 500-item GSM8K CoT + MMLU (`0.5B`, `41.40%` base, 3 seeds) | Ext CoT replay `8.53%` drop; `0:1` `4.33%`; `0:1_kl_l2` `3.00%` | Self-distill + KL + L2-SP: **`0.40%`** (1-cyc), **`0.67%`** (`1:3`, 5-cyc) | [`a7_self_distill_kl.json`](reports/ablation/a7_self_distill_kl.json), [`a2_replay_ratio.json`](reports/ablation/a2_replay_ratio.json) |
| **0.5B Attribution & Merge (A1 / A8)** | 105 facts & warm-GPU `merge_and_unload()` (`0.5B`, 3 seeds) | Unmerged PEFT `102.76 ms`; LoRA-only `25.40%` | Merged **`57.88 ms`** (`-44.88 ms`); Selective Ret+LoRA `88.89%` (Ret-only `94.29%`) | [`a1_memory_source.json`](reports/ablation/a1_memory_source.json), [`a8_merged_lora_and_budget.json`](reports/ablation/a8_merged_lora_and_budget.json) |
| **Natural Dialogue & Free-Text (A12)** | Held-out `v2_test` (105q) & `natural_dialogue_v1` (60q, `1.5B`, `bge-m3`) | Raw RAG **`60.95%`** (`v2_test`) / **`81.67%`** (dialogue) | `1.5B` JSON extractor `40.00%` / **`56.67%`** (write-time loss) | [`a12_natural_dialogue_15b.json`](reports/ablation/a12_natural_dialogue_15b.json) |
| **Storage Latency (100k Rows)** | SQLite entity lookup across 100,000 rows (200 queries) | Legacy `LIKE` scan `66.94 ms` P50 | B-Tree index **`0.213 ms`** P50 (`0.378 ms` P95, 2-hop `0.431 ms`) | [`memory_scale_latency.json`](reports/perf/memory_scale_latency.json) |

---

## Interpretation and limitations

- **Retrieval and adapter capacity** — The system retrieves mutable facts from the active graph. With 100 aliases in A11, two-hop retrieval answered 92.0% of queries in one model call and the two-pass state machine answered 100.0%. The LoRA bridge resolved 23.0% of aliases. In A10, using the bridge for 12 stable aliases reduced prompt tokens by 22% relative to the two-pass state machine.
- **Natural dialogue (A12)** — Raw retrieval with `BAAI/bge-m3` ties frozen regex at `81.67%` on 60 dialogue questions and leads it on held-out free text (`60.95%` vs `58.10%`). The 1.5B JSON extractor scores `56.67%` and `40.00%` respectively. Keep raw turns available for free-form chat.
- **Anti-forgetting & statistical power limits (`A2`, `A6`, `A7`)**: On `n=500` regression items, paired CoT bootstrap half-width is `~1.9–2.0 pp`, so a strict `1.50%` upper-bound gate sits inside the sampling noise floor (`1/3` seeds promoted in `A6` and `A10`; `3/3` vs `0/6` controls at a power-matched `3.00%` cut; `n >= 1500` needed for >80% power at `1.5%`). Tight KL/L2 regularization also trades off 5-cycle 0.5B internalization (`1.85%–5.56%`).
- **Single-node scope & template-overlap isolation**: Storage uses single-node SQLite + local Qdrant (not a multi-replica cluster). Leakage controls enforce template bucket separation and exact/normalized dataset overlap checks (`tests/test_no_leakage.py`), which do not rule out latent pretraining overlap. Cross-session laptop GPU TTFT values are not directly comparable; use same-session numbers only.

---

## Local setup and API usage

### 1. Local Setup & CI Verification (No GPU Required)

Use a Git checkout. The service loads the reference prompt templates even with the mock backend. Initialize the tracked evaluator revision before the first start or container build. Run commands at the repository root. If using the wheel elsewhere, set `project.third_party_mab_dir` in the YAML selected by `WAKE_SLEEP_CONFIG` to the evaluator's absolute path and provide the regression dataset. Those third-party sources and evaluation fixtures are external to the wheel.

```bash
git submodule update --init --depth 1 -- third_party/MemoryAgentBench
python -m venv .venv
# On Windows PowerShell replace the next line with .\.venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install -e ".[dev,service]" -c constraints.txt

# Runs lint, type checks, tests, simulated integration checks and report verification.
python tasks.py ci
```

### 2. Run the API and submit asynchronous Sleep tasks

Open [the serving console](http://127.0.0.1:8080/console) after starting the API. No frontend build or CDN is required. **Performance** reads the checked RTX 4080 archive, even on a CPU host. **Monitoring** shows this process only, with 5 s samples while visible. Empty latencies and an absent scheduler stay unavailable. The query, memory and training tabs act on the configured service, including real writes. Use a throwaway database for evaluation.

Set `WS_API_KEY` before exposing the API to other users. Connect over loopback or HTTPS and enter that key in the console. Its lifetime is limited to the tab. Never enter the maintenance key. Rebuild the packaged archive with `python -m scripts.export_console` after updating both audited reports.

```bash
python -m alembic upgrade head
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8080

# 1) Ingest a fact or explicit entity_key update
curl -X POST http://127.0.0.1:8080/v1/wake/ingest -H "Content-Type: application/json" \
  -d '{"text":"1. The real system for Project Nightingale is Helios Grid.","entity_key":"real system for project nightingale","fact_value":"Helios Grid"}'

# 2) Launch non-blocking async Sleep job (HTTP 202 Accepted) + poll / cancel
curl -X POST http://127.0.0.1:8080/v1/sleep/jobs -H "Content-Type: application/json" -d '{"replay_ratio":3.0}'
curl http://127.0.0.1:8080/v1/sleep/jobs/<job_id>
curl -X POST http://127.0.0.1:8080/v1/sleep/jobs/<job_id>/cancel

# 3) Query online with parametric bridge + e2e_ms + TTFT + Prometheus metrics
curl -X POST http://127.0.0.1:8080/v1/wake/query -H "Content-Type: application/json" \
  -d '{"question":"What is the deployment region of Project Nightingale?","use_parametric_bridge":true}'
curl http://127.0.0.1:8080/metrics
```

### Typed inventory lookup

When the caller already knows the key and the table schema, it can request a checked projection through the same API authentication dependency as `/v1/wake/query`. The caller supplies its own rows. The service never reads the memory database or asks a model to infer a value. Free-form chat requests are never silently redirected.

```bash
# Local development. If authentication is enabled, use the configured bearer header.
curl -fsS http://127.0.0.1:8080/v1/lookup/inventory \
  -H 'Content-Type: application/json' \
  -d '{"key":"007","rows":["007 | 52 | 8","7 | 16 | 1"]}'
# {"stock":52,"reserved":8}
```

Each row has a job identifier, stock and reserved quantity. Keep identifiers as ASCII digit strings so leading zeroes survive. The endpoint accepts 1–128 rows up to 80 characters each. All cells are 1–16 ASCII digits after trimming spaces and tabs. Quantities must satisfy `0 <= reserved <= stock <= 2**53 - 1`. An unknown job, duplicate key or malformed row anywhere in the table yields HTTP 422. A failed lookup does not fall back to generation.

### 3. Single-GPU inference and concurrency

The two local Qwen profiles enable **continuous batching** for greedy base-model inference on Transformers 4.49.x. One FIFO worker starts up to 8 compatible requests with a 3 ms initial wait. At each decode iteration it returns completed answers, releases their KV pages and admits waiting requests. Live requests retain their KV pages. Decode runs before new prefill work in each iteration. The worker reserves capacity for the prompt and full output limit, rounded up to 16-token pages per request. A pool of 256 pages covers 4,096 tokens across the active batch.

Live rows must use the same backend. The paged decoder allows different output limits, reserving each row's maximum separately. Dense and fixed batches retain a common limit. PEFT adapters, sampling, unsupported model types and incompatible Transformers versions use fixed microbatches. Each query retains its backend across bridge and fallback passes. To restore the dense path, disable prefix caching and graphs and set both `WS_KV_PAGE_SIZE=0` and `WS_PREFILL_CHUNK_TOKENS=0`. Then set `api.continuous_batching: false` for fixed batches or `api.batch_size: 0` for serial generation.

The [Qwen2.5-1.5B profile](configs/local-qwen15b.yaml) supports opt-in CUDA graphs for decode and short cached suffixes. See [activation, warmup, memory bounds and rollback](docs/OPEN_LOOP.md#using-the-optimization-in-the-service). Capture overhead can hurt P95 when new shapes arrive.

**Paged KV, Triton fused kernels, chunked prefill, and Automatic Prefix Caching** — [The page pool](src/wake_engine/paged_kv.py) pre-allocates contiguous `(num_layers, 2, capacity + 1, num_kv_heads, page_size, head_dim)` physical blocks. When CUDA and OpenAI Triton are available (`WS_PAGED_ATTN_BACKEND=auto|triton`), [triton_paged_attn.py](src/wake_engine/triton_paged_attn.py) eliminates per-layer dense KV materialization (`index_select`) and `repeat_kv` copies via three fused GPU kernels: single-launch K+V scatter (`store_kv_to_pages`), **GQA-grouped Tensor Core FlashDecoding** (`paged_attention_decode`, with Split-KV parallelization for long contexts / small batches and FP32 online softmax), and tiled causal `paged_attention_prefill` for continuing chunks and prefix-cache hits (`past > 0`, while fresh first chunks use cuDNN FlashAttention SDPA with zero gather). CPU and non-Triton environments automatically fall back to gathered SDPA (`WS_PAGED_ATTN_BACKEND=gather`).

- **Cold-L2 kernel micro-benchmark ([Section 19](docs/RESULTS.md#19-triton-gqa-grouped-pagedattention-decode-micro-benchmark-cold-l2))**: With a 96 MiB L2 flush before every timed iteration on RTX 4080 Laptop (BF16, `page_size=16`), Qwen2.5-1.5B (`Hq=12, Hkv=2, D=128`) at `B=16, T=2048` improves from `1317.9 µs` (Gather+SDPA) and `339.1 µs` (per-head Triton) to **`120.8 µs`** (**`10.91×`** vs gather, **`2.81×`** vs per-head), reaching **`278.5 GB/s`** cold-L2 effective bandwidth while reducing per-layer extra activation VRAM from `224.05 MiB` to **`0.24 MiB`** (`max_abs_err = 0.000488`). At `B=8, T=2048`, latency drops from `663.6 µs` to **`67.6 µs`** (**`9.82×`**, `249.0 GB/s`).
- **End-to-end HTTP serving: Gather vs Triton ([Section 20](docs/RESULTS.md#20-end-to-end-http-serving--pytorch-gather-vs-triton-fused-pagedattention))**: On the mixed-prompt workload (25% 1,024-word long prompts, 64 reqs/level), Triton+Chunked raised same-session throughput by **`+8.3%–+9.3%`** on Qwen2.5-1.5B (`4.95 → 5.36` at c=8, `5.28 → 5.77 req/s` at c=16; long-prompt P95 `4566 → 4081 ms`) and **`+5.1%–+9.7%`** on Qwen2.5-0.5B (`4.42 → 4.85` at c=8) with **`0 / 512`** changed answers across all 8 paired comparisons.
- **Block-level Automatic Prefix Caching ([Section 21](docs/RESULTS.md#21-automatic-prefix-caching-apc-on-shared-system-prompt-serving))**: Enabling `WS_PREFIX_CACHING=true` indexes completed immutable prompt blocks via deterministic chained 64-bit `blake2b` hashes with ref-counted sharing, LRU eviction, and automatic invalidation on LoRA adapter switches. Across a 512-word shared system prompt workload (`64` requests/level), APC achieved **`64/64` (100%) post-warmup prefix hits**, skipped **`62,208 / 63,008` (`98.7%`)** prefill tokens per level, boosted Qwen2.5-1.5B throughput by **`+11.1%–+18.5%`** (`4.00 → 4.74 req/s` at c=16, HTTP P95 `4678 → 3948 ms`, **`64/64` exact and `0 / 192` changed answers**), and cut Qwen2.5-0.5B model TTFT P50 by **`50%–66%`** (`312.3 → 105.8 ms` at c=16, throughput **`+64.7%–+66.5%`**).

On the earlier [mixed prompt benchmark](docs/RESULTS.md#18-paged-kv-cache-and-chunked-prefill) at 16 clients, 0.5B with a 512-token budget reached 11.14–11.16 req/s versus 10.01 with dense KV. With a 1,024-token budget, 1.5B reached 10.38–10.59 versus 8.37. Both profiles improved normal-prompt P95. Long prompts took more model time to reach the first token. These are two runs per selected setting against one baseline, using eight repeated retrieval questions.

**Earlier dense KV results with mixed output lengths** — At 16 clients, continuous batching raised throughput over fixed microbatches by 15–17% on 0.5B and 10–12% on 1.5B across two runs. Short-response P95 improved in both. Extended responses can wait longer during refills. At 8 clients on 1.5B, overall P95 rose from 575 to 697 ms in the first run and fell from 843 to 716 ms in the second. [Both runs](docs/RESULTS.md#17-continuous-batching-under-mixed-output-lengths) cover 1,152 pairs. All 576 pairs on 1.5B matched. Two 0.5B pairs differed on the same question, in opposite directions.

**Limits and fixed-batch baseline**

- Up to 32 requests can be in flight. Saturation returns 429, an oversized prompt returns 413, and a 10 s queue timeout or insufficient GPU memory returns 503. The worker checks for 1.5 GiB of free CUDA memory before each continuous iteration or fixed batch. Fixed batches return together.
- Responses include cumulative `queue_ms` and `batch_size` at admission to the final generation pass. Model TTFT excludes queueing. Use client HTTP latency for end-to-end comparisons and `/metrics` for `ws_inference_*` counters and peak PyTorch allocations.
- At 32 clients, switching from serial generation to fixed batches took short-answer throughput from 13.13 to 46.67 req/s (0.5B) and 10.66 to 32.38 req/s (1.5B). Start with **16 clients** on this laptop. For longer 1.5B answers, 16 and 32 clients reached 14.16 and 14.18 req/s, while HTTP P95 rose from 1.49 to 2.56 s.
- [Full results](docs/RESULTS.md#16-local-http-inference-under-concurrency) cover one run per setting on eight repeated retrieval prompts, greedy decoding, up to 24 new tokens and in-memory storage. All 832 paired outputs matched between paths. The 0.5B short-answer run matched the expected string on 56/64 requests at each level. These figures measure local serving performance.

Run each checkpoint separately with CUDA and the service, train and dev extras installed. The harness starts a loopback service with isolated state and writes per-request data. The examples expect local checkpoints under ./models. Adjust that directory for your setup.

```powershell
$model = "./models/Qwen2.5-1.5B-Instruct"
python -m scripts.benchmark_serving --model $model --batch-size 0 --output outputs/serial.json
python -m scripts.benchmark_serving --model $model --batch-size 8 --baseline outputs/serial.json --output outputs/batched.json
# For longer answers append --long --requests 96 --concurrency 16 32 to both commands.
python -m scripts.benchmark_serving --model ./models/Qwen2.5-0.5B-Instruct --batch-size 8 --capacity 8 --long --concurrency 32 --overload --output outputs/overload.json
```

For the continuous comparison, install `transformers==4.49.0` in the CUDA environment. Run one model at a time. The harness checks for CUDA allocation and rejects silent fallback. The Prometheus counters `ws_inference_refilled_sequences_total` and `ws_inference_decode_iterations_total` separate mid-generation admissions from decode iterations.

```powershell
$model = "./models/Qwen2.5-1.5B-Instruct"
python -m scripts.benchmark_serving --model $model --mixed --requests 96 --concurrency 8 16 32 --output outputs/fixed.json
python -m scripts.benchmark_serving --model $model --mixed --requests 96 --concurrency 8 16 32 --continuous --baseline outputs/fixed.json --output outputs/continuous.json
```

To reproduce the paged comparison, run the commands below for each model in a separate output directory. Use 512 for 0.5B and 1,024 for 1.5B. To measure paging alone, repeat the second command with a zero prefill budget.

```powershell
$model = "./models/Qwen2.5-1.5B-Instruct"
$load = @("--model", $model, "--continuous", "--mixed", "--context-words", "1024", "--requests", "64", "--concurrency", "8", "16")
python -m scripts.benchmark_serving @load --output outputs/dense-kv.json
python -m scripts.benchmark_serving @load --page-size 16 --prefill-chunk 1024 --baseline outputs/dense-kv.json --output outputs/paged-kv.json
```

Monitor `ws_inference_kv_pages_used`, `ws_inference_kv_pages_peak`, `ws_inference_kv_pages_cached`, `ws_inference_kv_reuses_total`, `ws_inference_prefix_hits_total`, `ws_inference_prefix_cached_tokens_total`, `ws_inference_triton_decode_calls_total`, `ws_inference_partial_chunks_total` and `ws_inference_interleaved_steps_total` on `/metrics`. Used pages should return to zero after the last request.

```powershell
# Reproduce cold-L2 Triton kernel micro-benchmark and end-to-end Triton / APC HTTP suites
python -m scripts.benchmark_triton_kernel --output outputs/triton_paged_kernel.json
python -m scripts.run_triton_serving_suite --models-dir ./models --out-dir outputs/triton-suite --port 18779
```

### 4. Docker & Reproducing Real-GPU Benchmarks

```bash
# CPU container (optional GPU build: --build-arg FLAVOR=gpu)
docker build -t wake-sleep-agent:cpu .
docker run --rm -p 127.0.0.1:8080:8080 wake-sleep-agent:cpu

# Regenerate docs/RESULTS.md and verify report consistency
python -m scripts.build_results && python scripts/verify_report_consistency.py

# Real-GPU suites (RTX 4080 12GB)
python -m scripts.benchmark_memory_scale --scales 1000 10000 100000
python -m scripts.run_beyond_rag --config configs/local-qwen15b.yaml --seeds 42 1337 2026 --reg-items 500
python -m scripts.run_p0_p1_evals --config configs/local-qwen15b.yaml --seeds 42 1337 2026 --reg-items 500
```

---

## Documentation

- [`docs/RESULTS.md`](docs/RESULTS.md) — Generated tables for MemoryAgentBench, A1–A12, storage and inference benchmarks.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System architecture, state machine, concurrency control, and control plane.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Datasets, SHA-256 hashes, statistical power analysis, and threats to validity.
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Done / Partial / Planned checklist with runnable verification commands.
- [`docs/EVIDENCE_MAP.md`](docs/EVIDENCE_MAP.md) — Metric definitions, experiment artifacts and verification commands.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Engineering history and changes to evaluation protocols.
