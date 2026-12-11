# Production Readiness

> Honest matrix modeled after `sentinel-mcp`. **Done** means a reviewer can run the listed command right now and verify the property. **Partial** means the mechanism exists with an explicit operational limit. **Planned** means not yet implemented.

Last reviewed: 2026-12-11 · version `0.5.0`

## Scorecard

| Dimension | State | Executable Verification Command | Remaining Gap |
|---|---|---|---|
| **Reproducible CI & Lint** | **Done** | `python tasks.py ci` (`ruff`, `mypy src`, `pytest`, `eval-mock`, `report`) | GPU real-model suite is not run on GitHub-hosted CPU runners |
| **Containerization** | **Done** | `docker build -t wake-sleep-agent:cpu .` (verified exit 0, non-root `app` user) | GPU image build requires NVIDIA Container Toolkit; not pushed to registry |
| **HTTP Contract (`/v1`)** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_v1_api` | No gRPC; no generated client SDK |
| **Authentication** | **Partial** | `WS_API_KEY=secret python -m pytest tests/test_phase4_reliability.py -k test_v1_api` | Single static Bearer key (`WS_API_KEY`); no multi-tenant RBAC or OIDC |
| **Database Evolution (Alembic)** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_alembic` | SQLite single-writer; Postgres dialect not yet exercised in CI |
| **Dual-Write Consistency & Reconcile** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_reconcile` | Hard crash between SQLite commit and Qdrant sync requires running `reconcile` |
| **Hash-Chained Audit Log** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_audit_chain` | Tail truncation requires external anchor; HMAC key is optional |
| **Adapter Registry & Rollback CLI** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_adapter_registry` | Local filesystem adapter storage only (no S3/artifact store) |
| **Online Parametric Bridge & E2E Latency** | **Done** | `python -m pytest tests/test_online_bridge_async_sleep_and_cas.py -k test_online_parametric_bridge` | Opt-in (`use_parametric_bridge` / `enable_parametric_bridge`); best suited for small hot-entity sets (`N <= ~12`) |
| **Async Sleep Queue, Cancel & Version CAS** | **Done** | `python -m pytest tests/test_online_bridge_async_sleep_and_cas.py` | Single-process daemon worker thread (`POST /v1/sleep/jobs` -> `202`, `cancel`, SQLite generation CAS); no distributed Celery/Redis pool |
| **B-Tree Entity Index & 100k Scale Latency** | **Done** | `python -m scripts.benchmark_memory_scale --scales 1000 10000 100000` (`reports/perf/memory_scale_latency.json`) | `0.213 ms` P50 / `0.378 ms` P95 at 100k rows (SQLite single-node); Qdrant remote sharding not tested |
| **Observability (`/healthz`, `/readyz`, `/metrics`)** | **Done** | `python -m pytest tests/test_phase4_reliability.py tests/test_online_bridge_async_sleep_and_cas.py` | Exposes `ws_ttft_ms`, `ws_e2e_ms`, and `ws_parametric_bridge_hits_total`; no OpenTelemetry distributed tracing |
| **Anti-Leakage & Statistical Gate** | **Done** | `python -m pytest tests/test_no_leakage.py` | Enforces template isolation & exact/normalized overlap checks; `n=500` has ~2 pp bootstrap half-width (`n>=1500` needed for 1.5% gate power) |
| **SFT Training Correctness & Anti-Forgetting** | **Done** | `python -m pytest tests/test_sft_training_correctness.py tests/test_self_distillation_and_selective_consolidation.py tests/test_multihop_active_graph.py tests/test_dialogue_extractor.py` | Verified on `Qwen2.5-0.5B` & `1.5B` BF16/4-bit (`A1–A12`); LoRA bridge saturates by `N=100` (`23%` recall in `A11`) and 1.5B write-time dialogue JSON extraction trails raw RAG (`A12`) |
| **Report-to-Code Consistency** | **Done** | `python scripts/verify_report_consistency.py` | Only checks committed JSONs under `reports/` |
| **Test Suite Scale** | **Done** | `python -m pytest -q` (191 passed, 1 skipped on CPU; HF isolation test verified on CUDA) | No multi-replica chaos or soak test |

## Deliberate Non-Claims

- **Not a multi-tenant production SaaS**: SQLite + local Qdrant + single-process Sleep queue are scoped to single-node deployments.
- **Not an unstructured open-domain parser**: Active-Graph multi-hop (`50.50%` 0.5B / `50.00%` 1.5B on MAB MH) relies on structured SPO fact clauses; on unstructured bilingual free-text (`evals/free_text_conflicts_v2_test.jsonl`), frozen regex extraction (`42.86%`) still trails raw RAG (`45.71%`).
- **Mock numbers are never experimental evidence**: Any JSON generated with `backend="mock"` carries `"simulated": true` and is excluded from `docs/RESULTS.md`.
