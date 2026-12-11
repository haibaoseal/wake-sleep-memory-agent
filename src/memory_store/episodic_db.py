"""Episodic Memory Store: Qdrant vector index + SQLite conflict state machine.

Key engineering guarantees:
1. Single source of truth for lifecycle state in SQLite (`active`, `consolidated`, `deprecated`).
2. Automatic conflict override: writing a new record with an existing `entity_key`
   (or `conflict_group`) immediately transitions ALL prior records in that group
   to `deprecated` — even if they were already `consolidated` — and syncs Qdrant payloads.
3. Race-safe consolidation: `mark_consolidated` only promotes records that are still
   `active`, preventing stale sleep jobs from resurrecting deprecated facts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from src.audit.logger import HashChainAuditLogger
from src.config import MemoryStoreConfig
from src.memory_store.schema import MemoryRecord, MemoryStatus, StateTransitionLog

# ---------------------------------------------------------------------------
# Pluggable Text Embedder
# ---------------------------------------------------------------------------

class BaseEmbedder:
    """Minimal embedding interface."""

    dim: int

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashTextEmbedder(BaseEmbedder):
    """Deterministic zero-dependency feature-hashing embedder (word + char 3-grams).

    Produces L2-normalized dense vectors in `dim` dimensions suitable for
    fast CPU tests, CI, and offline environments without model downloads.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def _extract_features(text: str) -> list[tuple[str, float]]:
        lower = text.lower()
        tokens = re.findall(r"[\u3400-\u9fff]|[a-z0-9\-_]+", lower)
        feats: list[tuple[str, float]] = [(f"w:{t}", 2.0) for t in tokens]
        # Bigrams for phrase matching
        for i in range(len(tokens) - 1):
            feats.append((f"bg:{tokens[i]}_{tokens[i + 1]}", 2.5))
        # Character 3-grams for morphological robustness
        compact = " ".join(tokens)
        for i in range(max(0, len(compact) - 2)):
            feats.append((f"c3:{compact[i:i + 3]}", 0.4))
        return feats

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat, weight in self._extract_features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        return vec


class SentenceTransformerEmbedder(BaseEmbedder):
    """Dense semantic embedder backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension() or 384)

    def embed(self, text: str) -> list[float]:
        emb = self.model.encode(text, normalize_embeddings=True)
        return [float(x) for x in emb.tolist()]


def build_embedder(cfg: MemoryStoreConfig) -> BaseEmbedder:
    if cfg.embedding_backend == "sentence_transformers":
        return SentenceTransformerEmbedder(cfg.embedding_model)
    return HashTextEmbedder(dim=cfg.embedding_dim)


# ---------------------------------------------------------------------------
# Episodic Memory DB (SQLite State Machine + Qdrant Vector Store)
# ---------------------------------------------------------------------------

def _memory_id_to_point_id(memory_id: str) -> int:
    """Convert hex/string memory_id into a deterministic positive 63-bit int for Qdrant."""
    digest = hashlib.sha256(memory_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


class EpisodicMemoryDB:
    """Hybrid Qdrant + SQLite episodic memory store with conflict override."""

    def __init__(
        self,
        config: MemoryStoreConfig | None = None,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self.config = config or MemoryStoreConfig()
        self.embedder = embedder or build_embedder(self.config)
        self.embedding_dim = self.embedder.dim

        # Initialize SQLite state machine
        self._sqlite_path = self.config.sqlite_path
        if self._sqlite_path != ":memory:":
            Path(self._sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.audit = HashChainAuditLogger(self._conn)
        self._init_sqlite_schema()

        # Initialize Qdrant client
        if self.config.qdrant_mode == "memory":
            self._qdrant = QdrantClient(":memory:")
        elif self.config.qdrant_mode == "local":
            Path(self.config.qdrant_path).mkdir(parents=True, exist_ok=True)
            self._qdrant = QdrantClient(path=self.config.qdrant_path)
        else:
            self._qdrant = QdrantClient(url=self.config.qdrant_url)

        self._collection = self.config.collection_name
        self._ensure_qdrant_collection()

    def _init_sqlite_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                entity_key TEXT NOT NULL,
                conflict_group TEXT NOT NULL,
                content TEXT NOT NULL,
                fact_value TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                consolidation_cycle INTEGER NOT NULL DEFAULT 0,
                timestamp REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'wake_interaction',
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_entity_key ON memories(entity_key)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS state_transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                old_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                reason TEXT NOT NULL,
                cycle INTEGER NOT NULL DEFAULT 0,
                timestamp REAL NOT NULL
            )
            """
        )
        cur.execute("CREATE TABLE IF NOT EXISTS sleep_runs (cycle INTEGER PRIMARY KEY, decision TEXT)")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS serving_adapter (
                slot INTEGER PRIMARY KEY,
                cycle INTEGER,
                version TEXT,
                path TEXT,
                base TEXT,
                generation INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        # Migrate pre-existing serving_adapter tables missing the `generation` column
        cols = {
            str(r[1])
            for r in cur.execute("PRAGMA table_info(serving_adapter)").fetchall()
        }
        if "generation" not in cols:
            cur.execute("ALTER TABLE serving_adapter ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_entity_terms (
                term TEXT NOT NULL,
                memory_id TEXT NOT NULL,
                is_entity_key INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (term, memory_id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_entity_terms_term "
            "ON memory_entity_terms(term, is_entity_key)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_entity_terms_mid "
            "ON memory_entity_terms(memory_id)"
        )
        self._conn.commit()
        self._backfill_entity_terms_if_needed()

    _INDEX_STOPWORDS = frozenset(
        {
            "the", "of", "is", "in", "to", "for", "by", "on", "at", "an", "as",
            "or", "be", "was", "were", "are", "has", "had", "have", "with", "from",
            "that", "this", "it", "and", "not", "no", "currently", "now",
        }
    )

    @classmethod
    def _extract_index_terms(cls, text: str) -> list[str]:
        """Extract normalized unigrams, adjacent bigrams, and CJK bigrams for B-Tree indexing."""
        cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-]", " ", text.lower())).strip()
        if not cleaned:
            return []
        terms: list[str] = []
        seen: set[str] = set()
        raw_tokens = [
            tok for tok in cleaned.split()
            if len(tok) >= 2 and tok not in cls._INDEX_STOPWORDS
        ]
        for tok in raw_tokens:
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)
            # CJK character bigrams for unspaced Chinese/Japanese phrases
            if any("\u4e00" <= ch <= "\u9fff" for ch in tok) and len(tok) >= 2:
                for i in range(len(tok) - 1):
                    bg = tok[i : i + 2]
                    if bg not in seen:
                        seen.add(bg)
                        terms.append(bg)
        for i in range(len(raw_tokens) - 1):
            bg = f"{raw_tokens[i]} {raw_tokens[i + 1]}"
            if bg not in seen:
                seen.add(bg)
                terms.append(bg)
        return terms

    def _index_memory_terms_cur(
        self,
        cur: sqlite3.Cursor,
        memory_id: str,
        entity_key: str,
        content: str,
    ) -> None:
        ek_terms = set(self._extract_index_terms(entity_key))
        content_terms = set(self._extract_index_terms(content)) - ek_terms
        rows = [(t, memory_id, 1) for t in ek_terms] + [(t, memory_id, 0) for t in content_terms]
        if rows:
            cur.executemany(
                "INSERT OR REPLACE INTO memory_entity_terms (term, memory_id, is_entity_key) "
                "VALUES (?, ?, ?)",
                rows,
            )

    def _backfill_entity_terms_if_needed(self) -> None:
        has_mem = self._conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
        if has_mem is None:
            return
        has_term = self._conn.execute("SELECT 1 FROM memory_entity_terms LIMIT 1").fetchone()
        if has_term is not None:
            return
        self.rebuild_entity_index()

    def rebuild_entity_index(self) -> int:
        """Rebuild the SQLite inverted entity-term index from the memories table."""
        rows = self._conn.execute("SELECT memory_id, entity_key, content FROM memories").fetchall()
        with self._conn:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM memory_entity_terms")
            for r in rows:
                self._index_memory_terms_cur(cur, str(r[0]), str(r[1]), str(r[2]))
        return len(rows)

    def reserve_cycle(self) -> int:
        with self._conn:
            row_id = self._conn.execute("INSERT INTO sleep_runs DEFAULT VALUES").lastrowid
            if row_id is None:
                raise RuntimeError("Failed to reserve sleep cycle id")
            return int(row_id)

    def record_decision(self, cycle: int, decision: str) -> None:
        with self._conn:
            self._conn.execute("UPDATE sleep_runs SET decision=? WHERE cycle=?", (decision, cycle))

    def decision_history(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT decision FROM sleep_runs WHERE decision IS NOT NULL ORDER BY cycle")
        return [json.loads(row[0]) for row in rows]

    def serving_adapter(self) -> sqlite3.Row | None:
        row = self._conn.execute("SELECT * FROM serving_adapter WHERE slot=1").fetchone()
        return row if isinstance(row, sqlite3.Row) else None

    def serving_generation(self) -> int:
        """Return the monotonic serving-version epoch (0 if no adapter has been published yet)."""
        row = self._conn.execute(
            "SELECT generation FROM serving_adapter WHERE slot=1"
        ).fetchone()
        if row is None or row[0] is None:
            return 0
        return int(row[0])

    def set_serving_adapter(
        self,
        cycle: int,
        version: str,
        path: str,
        base: str,
    ) -> int:
        """Persist the active serving adapter pointer (slot=1) and increment its generation atomically."""
        with self._conn:
            next_gen = self.serving_generation() + 1
            self._conn.execute(
                "INSERT OR REPLACE INTO serving_adapter (slot, cycle, version, path, base, generation) "
                "VALUES (1, ?, ?, ?, ?, ?)",
                (cycle, version, path, base, next_gen),
            )
            return next_gen

    def reactivate_consolidated_memories(
        self,
        memory_ids: list[str] | None = None,
        min_cycle_exclusive: int | None = None,
        reason: str = "adapter_rollback",
        cycle: int = 0,
    ) -> list[str]:
        """Re-activate CONSOLIDATED memories that depended on a rolled-back adapter.

        Safety invariants:
        - NEVER resurrects DEPRECATED records (e.g. facts later corrected by the user).
        - NEVER re-activates a consolidated record if its conflict_group already has an
          ACTIVE record (newer online correction takes precedence).
        """
        now = time.time()
        cur = self._conn.cursor()
        candidate_rows: list[sqlite3.Row] = []
        if memory_ids:
            placeholders = ",".join("?" for _ in memory_ids)
            candidate_rows = cur.execute(
                f"SELECT memory_id, entity_key, conflict_group, status, consolidation_cycle "
                f"FROM memories WHERE memory_id IN ({placeholders}) AND status = ?",
                (*memory_ids, MemoryStatus.CONSOLIDATED.value),
            ).fetchall()
        elif min_cycle_exclusive is not None:
            candidate_rows = cur.execute(
                "SELECT memory_id, entity_key, conflict_group, status, consolidation_cycle "
                "FROM memories WHERE status = ? AND consolidation_cycle > ?",
                (MemoryStatus.CONSOLIDATED.value, min_cycle_exclusive),
            ).fetchall()
        else:
            return []

        reactivated: list[str] = []
        with self._conn:
            for row in candidate_rows:
                mid = str(row["memory_id"])
                group = str(row["conflict_group"])
                # Guard: never resurrect if a newer ACTIVE memory already exists in this group
                has_active = cur.execute(
                    "SELECT 1 FROM memories WHERE conflict_group = ? AND status = ? LIMIT 1",
                    (group, MemoryStatus.ACTIVE.value),
                ).fetchone()
                if has_active is not None:
                    continue
                cur.execute(
                    "UPDATE memories SET status = ? WHERE memory_id = ? AND status = ?",
                    (MemoryStatus.ACTIVE.value, mid, MemoryStatus.CONSOLIDATED.value),
                )
                self._log_transition_cur(
                    cur,
                    memory_id=mid,
                    entity_key=str(row["entity_key"]),
                    old_status=MemoryStatus.CONSOLIDATED.value,
                    new_status=MemoryStatus.ACTIVE.value,
                    reason=reason,
                    cycle=cycle,
                    timestamp=now,
                )
                reactivated.append(mid)

            if reactivated:
                self._qdrant.set_payload(
                    collection_name=self._collection,
                    payload={"status": MemoryStatus.ACTIVE.value},
                    points=[_memory_id_to_point_id(mid) for mid in reactivated],
                )
        return reactivated

    def _ensure_qdrant_collection(self) -> None:
        existing = [c.name for c in self._qdrant.get_collections().collections]
        if self._collection not in existing:
            self._qdrant.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE,
                ),
            )

    def reset(self) -> None:
        """Clear all memories and transition logs (used between benchmark episodes)."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM memory_entity_terms")
        cur.execute("DELETE FROM memories")
        cur.execute("DELETE FROM state_transitions")
        cur.execute("DELETE FROM serving_adapter")
        cur.execute("DELETE FROM sleep_runs")
        self._conn.commit()

        existing = [c.name for c in self._qdrant.get_collections().collections]
        if self._collection in existing:
            self._qdrant.delete_collection(self._collection)
        self._ensure_qdrant_collection()

    def close(self) -> None:
        self._conn.close()
        self._qdrant.close()

    # --- Write & Conflict Override ---

    def upsert_memory(
        self,
        entity_key: str,
        content: str,
        fact_value: str = "",
        conflict_group: str | None = None,
        source: str = "wake_interaction",
        metadata: dict[str, Any] | None = None,
        consolidation_cycle: int = 0,
        timestamp: float | None = None,
    ) -> tuple[MemoryRecord, list[str]]:
        """Insert a new active memory and deprecate any prior records with the same entity_key.

        Returns:
            (inserted_record, deprecated_memory_ids)
        """
        norm_key = entity_key.strip().lower()
        group = (conflict_group or norm_key).strip().lower()
        now = timestamp if timestamp is not None else time.time()

        record = MemoryRecord(
            entity_key=norm_key,
            conflict_group=group,
            content=content.strip(),
            fact_value=fact_value.strip(),
            status=MemoryStatus.ACTIVE,
            consolidation_cycle=consolidation_cycle,
            timestamp=now,
            source=source,
            metadata=metadata or {},
        )

        deprecated_prev_status: list[tuple[str, str]] = []
        deprecated_ids: list[str] = []
        embed_text = f"{record.entity_key} | {record.content}"
        vector = self.embedder.embed(embed_text)

        # Wrap SQLite + Qdrant mutations in a single transaction so any Qdrant
        # failure automatically rolls back SQLite and restores prior payloads.
        with self._conn:
            cur = self._conn.cursor()
            rows = cur.execute(
                """
                SELECT memory_id, entity_key, status
                FROM memories
                WHERE (entity_key = ? OR conflict_group = ?)
                  AND status != ?
                """,
                (norm_key, group, MemoryStatus.DEPRECATED.value),
            ).fetchall()

            for row in rows:
                old_id = str(row["memory_id"])
                old_status = str(row["status"])
                cur.execute(
                    "UPDATE memories SET status = ? WHERE memory_id = ?",
                    (MemoryStatus.DEPRECATED.value, old_id),
                )
                self._log_transition_cur(
                    cur,
                    memory_id=old_id,
                    entity_key=str(row["entity_key"]),
                    old_status=old_status,
                    new_status=MemoryStatus.DEPRECATED.value,
                    reason=f"conflict_override_by:{record.memory_id}",
                    cycle=consolidation_cycle,
                    timestamp=now,
                )
                deprecated_ids.append(old_id)
                deprecated_prev_status.append((old_id, old_status))

            cur.execute(
                """
                INSERT INTO memories (
                    memory_id, entity_key, conflict_group, content, fact_value,
                    status, consolidation_cycle, timestamp, source, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.memory_id,
                    record.entity_key,
                    record.conflict_group,
                    record.content,
                    record.fact_value,
                    record.status.value,
                    record.consolidation_cycle,
                    record.timestamp,
                    record.source,
                    json.dumps(record.metadata, ensure_ascii=False),
                ),
            )
            self._index_memory_terms_cur(cur, record.memory_id, record.entity_key, record.content)
            self._log_transition_cur(
                cur,
                memory_id=record.memory_id,
                entity_key=record.entity_key,
                old_status="none",
                new_status=MemoryStatus.ACTIVE.value,
                reason="wake_ingest",
                cycle=consolidation_cycle,
                timestamp=now,
            )

            # Sync Qdrant before SQLite commits; roll back Qdrant payload if upsert fails
            if deprecated_ids:
                self._qdrant.set_payload(
                    collection_name=self._collection,
                    payload={"status": MemoryStatus.DEPRECATED.value},
                    points=[_memory_id_to_point_id(mid) for mid in deprecated_ids],
                )

            try:
                self._qdrant.upsert(
                    collection_name=self._collection,
                    points=[
                        PointStruct(
                            id=_memory_id_to_point_id(record.memory_id),
                            vector=vector,
                            payload={
                                "memory_id": record.memory_id,
                                "entity_key": record.entity_key,
                                "conflict_group": record.conflict_group,
                                "content": record.content,
                                "fact_value": record.fact_value,
                                "status": record.status.value,
                                "consolidation_cycle": record.consolidation_cycle,
                                "timestamp": record.timestamp,
                            },
                        )
                    ],
                )
            except Exception:
                for old_id, old_status in deprecated_prev_status:
                    try:
                        self._qdrant.set_payload(
                            collection_name=self._collection,
                            payload={"status": old_status},
                            points=[_memory_id_to_point_id(old_id)],
                        )
                    except Exception:
                        pass
                raise

        return record, deprecated_ids

    def deprecate_by_entity_key(
        self,
        entity_key: str,
        reason: str = "dialogue_negation",
        consolidation_cycle: int = 0,
    ) -> list[str]:
        """Explicitly mark ACTIVE/CONSOLIDATED records matching `entity_key` as DEPRECATED."""
        norm_key = entity_key.strip().lower()
        now = time.time()
        deprecated_ids: list[str] = []
        with self._conn:
            cur = self._conn.cursor()
            rows = cur.execute(
                """
                SELECT memory_id, entity_key, status
                FROM memories
                WHERE (entity_key = ? OR conflict_group = ?)
                  AND status != ?
                """,
                (norm_key, norm_key, MemoryStatus.DEPRECATED.value),
            ).fetchall()
            for row in rows:
                mid = str(row["memory_id"])
                old_status = str(row["status"])
                cur.execute(
                    "UPDATE memories SET status = ? WHERE memory_id = ?",
                    (MemoryStatus.DEPRECATED.value, mid),
                )
                self._log_transition_cur(
                    cur,
                    memory_id=mid,
                    entity_key=str(row["entity_key"]),
                    old_status=old_status,
                    new_status=MemoryStatus.DEPRECATED.value,
                    reason=reason,
                    cycle=consolidation_cycle,
                    timestamp=now,
                )
                deprecated_ids.append(mid)
            if deprecated_ids:
                self._qdrant.set_payload(
                    collection_name=self._collection,
                    payload={"status": MemoryStatus.DEPRECATED.value},
                    points=[_memory_id_to_point_id(mid) for mid in deprecated_ids],
                )
        return deprecated_ids

    def reconcile(self) -> dict[str, int]:
        """Reconcile Qdrant vector index against SQLite ground truth.

        Repairs missing points, drifted status/cycle payloads, and orphaned
        Qdrant points, recording a hash-chained audit event.
        """
        sql_rows = self._conn.execute("SELECT * FROM memories").fetchall()
        sql_by_pid: dict[int, MemoryRecord] = {}
        for row in sql_rows:
            rec = self._row_to_record(row)
            sql_by_pid[_memory_id_to_point_id(rec.memory_id)] = rec

        # Scroll all points currently in Qdrant
        qdrant_by_pid: dict[int, dict[str, Any]] = {}
        offset: Any = None
        while True:
            pts, offset = self._qdrant.scroll(
                collection_name=self._collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in pts:
                qdrant_by_pid[int(pt.id)] = dict(pt.payload or {})
            if offset is None:
                break

        repaired_missing = 0
        repaired_status = 0
        removed_orphans = 0

        for pid, rec in sql_by_pid.items():
            if pid not in qdrant_by_pid:
                vec = self.embedder.embed(f"{rec.entity_key} | {rec.content}")
                self._qdrant.upsert(
                    collection_name=self._collection,
                    points=[
                        PointStruct(
                            id=pid,
                            vector=vec,
                            payload={
                                "memory_id": rec.memory_id,
                                "entity_key": rec.entity_key,
                                "conflict_group": rec.conflict_group,
                                "content": rec.content,
                                "fact_value": rec.fact_value,
                                "status": rec.status.value,
                                "consolidation_cycle": rec.consolidation_cycle,
                                "timestamp": rec.timestamp,
                            },
                        )
                    ],
                )
                repaired_missing += 1
            else:
                q_payload = qdrant_by_pid[pid]
                if (
                    q_payload.get("status") != rec.status.value
                    or int(q_payload.get("consolidation_cycle", -1)) != rec.consolidation_cycle
                ):
                    self._qdrant.set_payload(
                        collection_name=self._collection,
                        payload={
                            "status": rec.status.value,
                            "consolidation_cycle": rec.consolidation_cycle,
                        },
                        points=[pid],
                    )
                    repaired_status += 1

        orphan_pids: list[int | str] = [pid for pid in qdrant_by_pid if pid not in sql_by_pid]
        if orphan_pids:
            self._qdrant.delete(
                collection_name=self._collection,
                points_selector=PointIdsList(points=orphan_pids),  # type: ignore[arg-type]
            )
            removed_orphans = len(orphan_pids)

        report = {
            "sqlite_total": len(sql_by_pid),
            "repaired_missing": repaired_missing,
            "repaired_status": repaired_status,
            "removed_orphans": removed_orphans,
        }
        self.audit.append(
            event_type="memory.reconciled",
            entity_id=self._collection,
            payload=report,
        )
        return report

    # --- Lifecycle State Transitions ---

    def mark_consolidated(
        self,
        memory_ids: list[str],
        cycle: int,
        reason: str = "sleep_gate_promoted",
        adapter: tuple[str, str, str] | None = None,
    ) -> list[str]:
        """Promote currently ACTIVE memories to CONSOLIDATED after shadow eval passes.

        Guards against race conditions: records that became DEPRECATED while
        offline sleep was training will NOT be overwritten.
        """
        if not memory_ids:
            if adapter is not None:
                with self._conn:
                    next_gen = self.serving_generation() + 1
                    self._conn.execute(
                        "INSERT OR REPLACE INTO serving_adapter (slot, cycle, version, path, base, generation) "
                        "VALUES (1, ?, ?, ?, ?, ?)",
                        (cycle, *adapter, next_gen),
                    )
            return []

        now = time.time()
        cur = self._conn.cursor()
        promoted: list[str] = []
        with self._conn:
            for mid in memory_ids:
                row = cur.execute(
                    "SELECT entity_key, status FROM memories WHERE memory_id = ?",
                    (mid,),
                ).fetchone()
                if row is None or str(row["status"]) != MemoryStatus.ACTIVE.value:
                    continue
                cur.execute(
                    """
                    UPDATE memories
                    SET status = ?, consolidation_cycle = ?
                    WHERE memory_id = ? AND status = ?
                    """,
                    (
                        MemoryStatus.CONSOLIDATED.value,
                        cycle,
                        mid,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                self._log_transition_cur(
                    cur,
                    memory_id=mid,
                    entity_key=str(row["entity_key"]),
                    old_status=MemoryStatus.ACTIVE.value,
                    new_status=MemoryStatus.CONSOLIDATED.value,
                    reason=reason,
                    cycle=cycle,
                    timestamp=now,
                )
                promoted.append(mid)

            if promoted:
                self._qdrant.set_payload(
                    collection_name=self._collection,
                    payload={
                        "status": MemoryStatus.CONSOLIDATED.value,
                        "consolidation_cycle": cycle,
                    },
                    points=[_memory_id_to_point_id(mid) for mid in promoted],
                )
            if adapter is not None:
                next_gen = self.serving_generation() + 1
                cur.execute(
                    "INSERT OR REPLACE INTO serving_adapter (slot, cycle, version, path, base, generation) "
                    "VALUES (1, ?, ?, ?, ?, ?)",
                    (cycle, *adapter, next_gen),
                )
        return promoted

    # --- Vector Search & Queries ---

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_statuses: list[MemoryStatus] | None = None,
    ) -> list[tuple[MemoryRecord, float]]:
        """Search Qdrant filtered by lifecycle status, hydrated from SQLite."""
        statuses = allowed_statuses or [MemoryStatus.ACTIVE]
        status_values = [s.value for s in statuses]

        query_vector = self.embedder.embed(query)
        q_filter = Filter(
            must=[
                FieldCondition(
                    key="status",
                    match=MatchAny(any=status_values),
                )
            ]
        )

        # Compatibility across qdrant-client >=1.10 (`query_points`)
        response = self._qdrant.query_points(
            collection_name=self._collection,
            query=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        hits = response.points

        results: list[tuple[MemoryRecord, float]] = []
        for hit in hits:
            payload = hit.payload or {}
            mid = str(payload.get("memory_id", ""))
            rec = self.get_memory(mid)
            if rec is not None and rec.status.value in status_values:
                results.append((rec, float(hit.score)))
        return results

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_entity_key(self, entity_key: str) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE entity_key = ? ORDER BY timestamp DESC",
            (entity_key.strip().lower(),),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def find_by_entity_mention(
        self,
        mention: str,
        allowed_statuses: list[MemoryStatus] | None = None,
        limit: int = 16,
    ) -> list[MemoryRecord]:
        """O(log N) B-Tree indexed SQLite lookup of non-deprecated memories mentioning `mention`."""
        cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-]", " ", mention.lower())).strip()
        if len(cleaned) < 2:
            return []
        statuses = allowed_statuses or [MemoryStatus.ACTIVE]
        status_vals = [s.value for s in statuses]
        placeholders = ",".join("?" for _ in status_vals)
        pat = f"%{cleaned}%"

        terms = self._extract_index_terms(cleaned)
        if not terms:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                WHERE status IN ({placeholders})
                  AND (entity_key LIKE ? OR LOWER(content) LIKE ?)
                ORDER BY CASE WHEN entity_key LIKE ? THEN 0 ELSE 1 END, timestamp DESC
                LIMIT ?
                """,
                (*status_vals, pat, pat, pat, limit),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

        # Choose the rarest indexed term (preferring bigrams) so SQLite seeks only tiny posting lists
        bigrams = [t for t in terms if " " in t]
        probe_terms = bigrams if bigrams else terms
        t_ph = ",".join("?" for _ in probe_terms)
        freq_rows = self._conn.execute(
            f"SELECT term, COUNT(*) AS cnt FROM memory_entity_terms WHERE term IN ({t_ph}) GROUP BY term ORDER BY cnt ASC LIMIT 1",
            tuple(probe_terms),
        ).fetchall()
        if not freq_rows:
            return []
        anchor_term = str(freq_rows[0][0])

        rows = self._conn.execute(
            f"""
            SELECT m.* FROM memory_entity_terms t
            JOIN memories m ON m.memory_id = t.memory_id
            WHERE t.term = ?
              AND m.status IN ({placeholders})
              AND (m.entity_key LIKE ? OR LOWER(m.content) LIKE ?)
            ORDER BY t.is_entity_key DESC, m.timestamp DESC
            LIMIT ?
            """,
            (anchor_term, *status_vals, pat, pat, limit),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_memories(
        self,
        status: MemoryStatus | None = None,
        limit: int = 500,
    ) -> list[MemoryRecord]:
        if status is not None:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status = ? ORDER BY timestamp DESC LIMIT ?",
                (status.value, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        counts = {s.value: 0 for s in MemoryStatus}
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM memories GROUP BY status"
        ).fetchall()
        for r in rows:
            counts[str(r["status"])] = int(r["cnt"])
        return counts

    def get_transition_logs(self, limit: int = 200) -> list[StateTransitionLog]:
        rows = self._conn.execute(
            "SELECT * FROM state_transitions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            StateTransitionLog(
                memory_id=str(r["memory_id"]),
                entity_key=str(r["entity_key"]),
                old_status=str(r["old_status"]),
                new_status=str(r["new_status"]),
                reason=str(r["reason"]),
                cycle=int(r["cycle"]),
                timestamp=float(r["timestamp"]),
            )
            for r in rows
        ]

    @staticmethod
    def _log_transition_cur(
        cur: sqlite3.Cursor,
        memory_id: str,
        entity_key: str,
        old_status: str,
        new_status: str,
        reason: str,
        cycle: int,
        timestamp: float,
    ) -> None:
        cur.execute(
            """
            INSERT INTO state_transitions (
                memory_id, entity_key, old_status, new_status, reason, cycle, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (memory_id, entity_key, old_status, new_status, reason, cycle, timestamp),
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=str(row["memory_id"]),
            entity_key=str(row["entity_key"]),
            conflict_group=str(row["conflict_group"]),
            content=str(row["content"]),
            fact_value=str(row["fact_value"]),
            status=MemoryStatus(str(row["status"])),
            consolidation_cycle=int(row["consolidation_cycle"]),
            timestamp=float(row["timestamp"]),
            source=str(row["source"]),
            metadata=json.loads(str(row["metadata_json"] or "{}")),
        )
