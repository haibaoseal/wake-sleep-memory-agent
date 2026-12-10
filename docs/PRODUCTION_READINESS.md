# Production Readiness

> Honest matrix modeled after `sentinel-mcp`. **Done** means a reviewer can run the listed command right now and verify the property. **Partial** means the mechanism exists with an explicit operational limit. **Planned** means not yet implemented.

Last reviewed: 2026-12-10 · version `0.3.0`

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
| **Persistent Sleep Job Queue** | **Partial** | `python -m pytest tests/test_phase4_reliability.py -k test_sleep_job_queue` | Single-process queue; no distributed Celery/Redis worker pool |
| **Observability (`/healthz`, `/readyz`, `/metrics`)** | **Done** | `python -m pytest tests/test_phase4_reliability.py -k test_v1_api` | No OpenTelemetry distributed tracing or pre-provisioned Grafana alerts |
| **Anti-Leakage & Statistical Gate** | **Done** | `python -m pytest tests/test_no_leakage.py` | Paired bootstrap on small held-out sets (`n<10`) has coarse granularity |
| **SFT Training Correctness & Anti-Forgetting** | **Done** | `python -m pytest tests/test_sft_training_correctness.py tests/test_self_distillation_and_selective_consolidation.py` & `reports/ablation/a2_replay_ratio.json` | 4-bit NF4 & BF16 verified on Windows CUDA; unconfounded A2/A7 verify self-distillation + KL + L2-SP anti-forgetting (`0.40%` single-cycle; `3.00% → -0.07%` 5-cycle) and A8 verifies `merge_and_unload()` (`-44.9 ms`), while 0.5B parametric plasticity remains limited so retrieval stays the production default |
| **Report-to-Code Consistency** | **Done** | `python scripts/verify_report_consistency.py` | Only checks committed JSONs under `reports/` |
| **Test Suite Scale** | **Done** | `python -m pytest -q` (183 passed, 1 skipped on CPU; HF isolation test verified on CUDA) | No multi-replica chaos or soak test |

## Deliberate Non-Claims

- **Not a multi-tenant production SaaS**: SQLite + local Qdrant + single-process Sleep queue are scoped to single-node deployments.
- **Not a multi-hop reasoning engine**: Official `factconsolidation_mh` 200-query score is ~5% on 0.5B; our verified gain is on **single-hop conflict resolution** via the state machine.
- **Mock numbers are never experimental evidence**: Any JSON generated with `backend="mock"` carries `"simulated": true` and is excluded from `docs/RESULTS.md`.
