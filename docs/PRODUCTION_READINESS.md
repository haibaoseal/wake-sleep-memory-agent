# Production Readiness

**Done** indicates an implemented capability with a verification procedure. **Partial** indicates limited coverage. **Planned** indicates work that has yet to start. The scope is a single service instance.

See [the evidence map](EVIDENCE_MAP.md) for the scope of each measurement.

## Capabilities and verification

| Dimension | State | Executable Verification Command | Remaining Gap |
|---|---|---|---|
| **Reproducible CI & Lint** | **Done** | `python tasks.py ci` (`ruff`, `mypy src`, `pytest`, `eval-mock`, `report`) | GPU real-model suite is not run on GitHub-hosted CPU runners |
| **Containerization** | **Done** | `docker build -t wake-sleep-agent:cpu .` (verified exit 0, non-root `app` user) | GPU image build requires NVIDIA Container Toolkit; not pushed to registry |
| **HTTP Contract (`/v1`)** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_v1_api` | No gRPC; no generated client SDK |
| **Authentication** | **Partial** | `WS_API_KEY=secret python -m pytest tests/test_phase4_reliability.py -k test_v1_api` | Single static Bearer key (`WS_API_KEY`); no multi-tenant RBAC or OIDC |
| **Database Evolution (Alembic)** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_alembic` | SQLite supports a single writer. The Postgres dialect is not yet exercised in CI |
| **Dual-Write Consistency & Reconcile** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_reconcile` | Hard crash between SQLite commit and Qdrant sync requires running `reconcile` |
| **Hash-Chained Audit Log** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_audit_chain` | Tail truncation requires external anchor; HMAC key is optional |
| **Adapter Registry & Rollback CLI** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_adapter_registry` | Local filesystem adapter storage only (no S3/artifact store) |
| **Online Parametric Bridge & E2E Latency** | **Done** | `python -m pytest tests/test_online_bridge_async_sleep_and_cas.py -k test_online_parametric_bridge` | Opt-in (`use_parametric_bridge` / `enable_parametric_bridge`); best suited for small hot-entity sets (`N <= ~12`) |
| **Async Sleep Queue, Cancel & Version CAS** | **Done** | `python -m pytest tests/test_online_bridge_async_sleep_and_cas.py` | Single-process daemon worker thread (`POST /v1/sleep/jobs` -> `202`, `cancel`, SQLite generation CAS); no distributed Celery/Redis pool |
| **B-Tree Entity Index & 100k Scale Latency** | **Done** | `python -m scripts.benchmark_memory_scale --scales 1000 10000 100000` (`reports/perf/memory_scale_latency.json`) | `0.213 ms` P50 / `0.378 ms` P95 at 100k rows (SQLite single-node); Qdrant remote sharding not tested |
| **Triton PagedAttention & Prefix Caching** | **Done** | `python -m pytest tests/test_continuous_batching.py tests/test_triton_and_prefix_cache.py` & `python -m scripts.benchmark_triton_kernel` | Single-GPU Qwen2 BF16 greedy path (`paged_attention_backend=auto|triton|gather`, `prefix_caching=true|false`); no ragged/packed prefill+decode single-forward, no CUDA Graph capture, no FP8 KV quantization or multi-GPU TP |
| **Observability (`/healthz`, `/readyz`, `/metrics`)** | **Done** | `python -m pytest tests/test_phase4_reliability.py tests/test_online_bridge_async_sleep_and_cas.py` | Exposes `ws_ttft_ms`, `ws_e2e_ms`, and `ws_parametric_bridge_hits_total`; no OpenTelemetry distributed tracing |
| **Anti-Leakage & Statistical Gate** | **Done** | `python -m pytest tests/test_no_leakage.py` | Enforces template isolation & exact/normalized overlap checks; `n=500` has ~2 pp bootstrap half-width (`n>=1500` needed for 1.5% gate power) |
| **SFT Training Correctness & Anti-Forgetting** | **Done** | `python -m pytest tests/test_sft_training_correctness.py tests/test_self_distillation_and_selective_consolidation.py tests/test_multihop_active_graph.py tests/test_dialogue_extractor.py` | Verified on `Qwen2.5-0.5B` & `1.5B` BF16/4-bit (`A1–A12`); LoRA bridge recall falls to `23%` at `N=100` in `A11` and 1.5B write-time dialogue JSON extraction trails raw RAG (`A12`) |
| **Report consistency** | **Done** | `python scripts/verify_report_consistency.py` | Checks artifact links, generated results and selected README metrics. GPU measurements require separate runs. |
| **Test coverage** | **Done** | `python -m pytest -q` | Optional model tests require PyTorch and Transformers. Multi-replica chaos and soak tests are outside the current suite. |

## Deployment and evaluation limits

The [single-worker maintenance protocol and performance audit](SERVING_AUDIT.md) cover queue admission, HTTP cancellation, decoder teardown, empty-cache measurement and recovery. Maintenance needs a separate operator key. A passing readiness check is local to this process.

- **Deployment** — SQLite, local Qdrant and the in-process Sleep worker run on one node. Tenant isolation and distributed coordination are outside this configuration.
- **Fact extraction** — Active-Graph multi-hop (`50.50%` 0.5B / `50.00%` 1.5B on MAB MH) relies on structured SPO fact clauses; on unstructured bilingual free-text (`evals/free_text_conflicts_v2_test.jsonl`), frozen regex extraction (`42.86%`) still trails raw RAG (`45.71%`).
- **Simulation** — Any JSON generated with `backend="mock"` carries `"simulated": true` and is excluded from `docs/RESULTS.md`.
