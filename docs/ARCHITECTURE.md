# Architecture & Design Decisions

## Core Design Decision: Retrieval State Machine + Offline LoRA (Why Not MEMIT?)

`Wake-Sleep Memory Agent` draws conceptual inspiration from Complementary Learning Systems (CLS) and [`vbario/sleeping-llm`](https://github.com/vbario/sleeping-llm), but intentionally replaces direct weight editing (MEMIT) with a **Qdrant + SQLite Conflict State Machine** paired with **Offline Replay-Mixed LoRA Consolidation**:

1. **Predictable Capacity & Zero Interference Phase Transitions**: Unconstrained MEMIT edits exhibit sharp recall collapse (~13–14 edits on 8B models) and only target raw completion pathways rather than instruction-tuned chat templates. A SQLite+Qdrant episodic store scales linearly without corrupting model weights during online wake traffic.
2. **Explicit Conflict Resolution Before Prompting**: Small and medium LLMs struggle when contradictory historical facts co-exist in Long-Context or Pure RAG prompts. Deprecating superseded `entity_key` / `conflict_group` records in SQLite (`active | consolidated → deprecated`) removes stale facts *before* inference.
3. **Transactional Dual-Write + Reconcile**: Both `upsert_memory` and `mark_consolidated` wrap SQLite updates and Qdrant payload mutations inside a single transaction, restoring prior Qdrant payloads on error. `python -m src.memory_store.reconcile` repairs any residual drift after hard crashes.
4. **Isolated Shadow Evaluation & Single-GPU VRAM Safety**: Candidate LoRA checkpoints are evaluated on an isolated backend copy (`for_evaluation()`). On single-GPU 4-bit QLoRA, `HuggingFaceLoRABackend` shares the resident base weights via a lock-isolated PEFT adapter slot (`disable_adapter()` for base, `set_adapter(candidate)` for shadow) and unloads rejected candidates via `cleanup()`, preventing 12GB VRAM OOM.

## System Dataflow

```text
User Query / Update
       │
       ▼
 TrajectoryLogger ──► EpisodicMemoryDB (SQLite State Machine + Qdrant Vector Store)
       │                     │   (active / consolidated / deprecated + hash-chained audit)
       │                     ▼
       │              RetrievalGate (ACTIVE-only default; CONSOLIDATED fallback on low conf;
       │                     │       DEPRECATED strictly blocked)
       │                     ▼
       └─────────────► WakeSleepMemoryAgent (HF PEFT / vLLM / Mock)
                             ▲
                             │ Atomic hot-swap only if Statistical Shadow Gate passes
                             │
    ┌────────────────────────┴────────────────────────┐
    │         Offline Sleep Consolidation             │
    │  1. Persistent single-flight SleepJobQueue      │
    │  2. DataSynthesizer (disjoint TRAIN templates)  │
    │  3. ReplayMixer (configurable 1:N anchor set)   │
    │  4. LoRAConsolidator (response-only loss, EOS   │
    │     preserved, lineage JSON artifacts)          │
    │  5. ShadowPromoter (HELD-OUT templates +        │
    │     paired bootstrap / McNemar on GSM8K+MMLU)   │
    │  6. AdapterRegistry + HashChainAuditLogger      │
    └─────────────────────────────────────────────────┘
```

## Storage & Control Plane

- **SQLite** (managed by Alembic in `migrations/`): single source of truth for `memories`, `state_transitions`, `sleep_runs`, `serving_adapter`, `audit_events`, `adapter_registry`, and `sleep_jobs`.
- **Qdrant**: cosine similarity index synced with SQLite lifecycle payloads (`status`, `consolidation_cycle`).
- **Hash-Chained Audit (`src/audit/logger.py`)**: monotonic `seq`-ordered SHA-256 (or HMAC-SHA256) chain covering memory ingests, reconciliations, and adapter promotions/rollbacks.
- **Adapter Registry (`src/registry.py`)**: tracks full adapter lineage (`version`, `parent_version`, `precision`, `data_sha256`, `git_commit`, `gate_report`) with CLI `list / promote / rollback / verify-audit`.
