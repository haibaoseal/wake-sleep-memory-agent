"""Benchmark SQLite entity-mention and 2-hop graph lookup latency at 1k, 10k, and 100k memories.

Compares legacy `LIKE '%...%'` full-table scan against the B-Tree inverted index
(`memory_entity_terms` / `idx_memory_entity_terms_term`) introduced in migration 0002.
Outputs reproducible P50/P95/P99 latency metrics to `reports/perf/memory_scale_latency.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

from src.config import MemoryStoreConfig
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.lora_consolidator import get_git_commit


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def _stats(vals_ms: list[float]) -> dict[str, float]:
    s = sorted(vals_ms)
    return {
        "p50_ms": _percentile(s, 50.0),
        "p95_ms": _percentile(s, 95.0),
        "p99_ms": _percentile(s, 99.0),
        "mean_ms": round(sum(s) / len(s), 3) if s else 0.0,
    }


def _populate_bulk(db: EpisodicMemoryDB, n_rows: int) -> list[tuple[str, str]]:
    """Bulk-insert `n_rows` realistic memory rows (pairs of alias + attribute facts) into SQLite."""
    now = time.time()
    n_pairs = n_rows // 2
    mem_rows: list[tuple[Any, ...]] = []
    term_rows: list[tuple[str, str, int]] = []
    sample_pairs: list[tuple[str, str]] = []

    for i in range(n_pairs):
        code = f"Project Alpha-{i:05d}"
        sys_name = f"Cluster Node-{i:05d}"
        mid1 = f"m_alias_{i:06d}"
        ek1 = f"real system for {code.lower()}"
        c1 = f"{i*2+1}. The real system for {code} is {sys_name}."
        mem_rows.append((mid1, ek1, ek1, c1, sys_name, MemoryStatus.ACTIVE.value, 0, now + i, "bench", "{}"))
        ek1_t = set(db._extract_index_terms(ek1))
        for t in ek1_t:
            term_rows.append((t, mid1, 1))
        for t in set(db._extract_index_terms(c1)) - ek1_t:
            term_rows.append((t, mid1, 0))

        mid2 = f"m_attr_{i:06d}"
        ek2 = f"deployment region of {sys_name.lower()}"
        val2 = f"region-{(i % 20):02d}"
        c2 = f"{i*2+2}. The deployment region of {sys_name} is {val2}."
        mem_rows.append((mid2, ek2, ek2, c2, val2, MemoryStatus.ACTIVE.value, 0, now + i + 0.5, "bench", "{}"))
        ek2_t = set(db._extract_index_terms(ek2))
        for t in ek2_t:
            term_rows.append((t, mid2, 1))
        for t in set(db._extract_index_terms(c2)) - ek2_t:
            term_rows.append((t, mid2, 0))

        if i < 500 or i % max(1, n_pairs // 200) == 0:
            sample_pairs.append((code, sys_name))

    with db._conn:
        db._conn.executemany(
            """
            INSERT INTO memories (
                memory_id, entity_key, conflict_group, content, fact_value,
                status, consolidation_cycle, timestamp, source, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            mem_rows,
        )
        db._conn.executemany(
            "INSERT OR REPLACE INTO memory_entity_terms (term, memory_id, is_entity_key) VALUES (?, ?, ?)",
            term_rows,
        )
    return sample_pairs


def benchmark_scale(scales: list[int], num_queries: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []

    for n_rows in scales:
        with tempfile.TemporaryDirectory() as tmpd:
            cfg = MemoryStoreConfig(
                sqlite_path=str(Path(tmpd) / f"scale_{n_rows}.sqlite"),
                qdrant_mode="memory",
            )
            db = EpisodicMemoryDB(cfg)
            try:
                t_load0 = time.perf_counter()
                pairs = _populate_bulk(db, n_rows)
                load_sec = round(time.perf_counter() - t_load0, 2)
                queries = [rng.choice(pairs) for _ in range(num_queries)]

                # Warm SQLite page cache
                for code, _ in queries[:10]:
                    db.find_by_entity_mention(code, [MemoryStatus.ACTIVE], limit=8)

                # 1. Indexed B-Tree find_by_entity_mention (1-hop)
                idx_times: list[float] = []
                idx_hits = 0
                for code, sys_name in queries:
                    t0 = time.perf_counter()
                    recs = db.find_by_entity_mention(code, [MemoryStatus.ACTIVE], limit=8)
                    idx_times.append((time.perf_counter() - t0) * 1000.0)
                    if any(r.fact_value == sys_name for r in recs):
                        idx_hits += 1

                # 2. Indexed 2-hop graph lookup (Hop 1 -> Hop 2)
                hop2_times: list[float] = []
                hop2_hits = 0
                for code, _ in queries:
                    t0 = time.perf_counter()
                    h1 = db.find_by_entity_mention(code, [MemoryStatus.ACTIVE], limit=8)
                    h2_found = False
                    if h1:
                        h2 = db.find_by_entity_mention(h1[0].fact_value, [MemoryStatus.ACTIVE], limit=8)
                        h2_found = bool(h2)
                    hop2_times.append((time.perf_counter() - t0) * 1000.0)
                    if h2_found:
                        hop2_hits += 1

                # 3. Legacy full-table LIKE '%...%' scan baseline (for honest before/after speedup)
                legacy_n = min(num_queries, 50 if n_rows >= 100_000 else num_queries)
                legacy_times: list[float] = []
                for code, _ in queries[:legacy_n]:
                    pat = f"%{code.lower()}%"
                    t0 = time.perf_counter()
                    db._conn.execute(
                        """
                        SELECT * FROM memories
                        WHERE status IN ('active')
                          AND (entity_key LIKE ? OR LOWER(content) LIKE ?)
                        ORDER BY CASE WHEN entity_key LIKE ? THEN 0 ELSE 1 END, timestamp DESC
                        LIMIT 8
                        """,
                        (pat, pat, pat),
                    ).fetchall()
                    legacy_times.append((time.perf_counter() - t0) * 1000.0)

                idx_stats = _stats(idx_times)
                hop2_stats = _stats(hop2_times)
                leg_stats = _stats(legacy_times)
                speedup = round(leg_stats["p50_ms"] / max(idx_stats["p50_ms"], 0.001), 1)

                row = {
                    "num_memories": n_rows,
                    "bulk_load_sec": load_sec,
                    "num_queries": num_queries,
                    "legacy_like_scan_queries": legacy_n,
                    "indexed_1hop_recall_pct": round(100.0 * idx_hits / num_queries, 2),
                    "indexed_2hop_recall_pct": round(100.0 * hop2_hits / num_queries, 2),
                    "legacy_like_scan": leg_stats,
                    "indexed_btree_1hop": idx_stats,
                    "indexed_btree_2hop": hop2_stats,
                    "p50_speedup_x": speedup,
                }
                results.append(row)
                print(
                    f"[Scale N={n_rows:6d}] Legacy LIKE p50={leg_stats['p50_ms']:7.2f}ms (p95={leg_stats['p95_ms']:7.2f}ms) | "
                    f"Indexed 1-Hop p50={idx_stats['p50_ms']:5.3f}ms (p95={idx_stats['p95_ms']:5.3f}ms) | "
                    f"Indexed 2-Hop p50={hop2_stats['p50_ms']:5.3f}ms (p95={hop2_stats['p95_ms']:5.3f}ms) | "
                    f"speedup={speedup:.1f}x",
                    flush=True,
                )
            finally:
                db.close()

    return {
        "experiment": "memory_scale_latency",
        "git_commit": get_git_commit(),
        "seed": seed,
        "simulated": False,
        "scales": scales,
        "num_queries_per_scale": num_queries,
        "storage_engine": "SQLite3 + idx_memory_entity_terms_term (migration 0002)",
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/perf/memory_scale_latency.json"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = benchmark_scale(args.scales, args.queries, args.seed)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
