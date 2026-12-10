"""FastAPI service: versioned /v1 API, /healthz, /readyz, Prometheus /metrics, auth, and SleepJobQueue."""

from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.config import AppConfig, load_config
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.promoter import PromotionDecision, ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryStatus
from src.registry import AdapterRecord, AdapterRegistry
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.job_queue import SleepJobQueue
from src.sleep_worker.lora_consolidator import LoRAConsolidator
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent

logger = logging.getLogger("wake_sleep.api")


# ---------------------------------------------------------------------------
# Prometheus-compatible Lightweight In-Process Metrics Registry
# ---------------------------------------------------------------------------

class MetricsCollector:
    """Thread-safe Prometheus text-format metrics collector."""

    TTFT_BUCKETS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)

    def __init__(self) -> None:
        self._lock = Lock()
        self.requests_total: int = 0
        self.retrieved_memories_total: int = 0
        self.gate_promotions_total: int = 0
        self.gate_rejections_total: int = 0
        self.oom_rollbacks_total: int = 0
        self.ttft_count: int = 0
        self.ttft_sum: float = 0.0
        self.ttft_buckets: dict[float, int] = {b: 0 for b in self.TTFT_BUCKETS}

    def observe_query(self, retrieved_count: int, ttft_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.retrieved_memories_total += retrieved_count
            self.ttft_count += 1
            self.ttft_sum += ttft_ms
            for b in self.TTFT_BUCKETS:
                if ttft_ms <= b:
                    self.ttft_buckets[b] += 1

    def record_gate(self, promoted: bool) -> None:
        with self._lock:
            if promoted:
                self.gate_promotions_total += 1
            else:
                self.gate_rejections_total += 1

    def record_oom(self) -> None:
        with self._lock:
            self.oom_rollbacks_total += 1

    def render_prometheus(self, active_memories: int, consolidated_memories: int) -> str:
        gpu_vram_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                gpu_vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        except Exception:
            pass

        with self._lock:
            lines = [
                "# HELP ws_queries_total Total wake queries served",
                "# TYPE ws_queries_total counter",
                f"ws_queries_total {self.requests_total}",
                "# HELP ws_retrieved_memories_total Total episodic memories injected into prompts",
                "# TYPE ws_retrieved_memories_total counter",
                f"ws_retrieved_memories_total {self.retrieved_memories_total}",
                "# HELP ws_gate_promotions_total Total LoRA adapters promoted by shadow gate",
                "# TYPE ws_gate_promotions_total counter",
                f"ws_gate_promotions_total {self.gate_promotions_total}",
                "# HELP ws_gate_rejections_total Total LoRA adapters rejected by shadow gate",
                "# TYPE ws_gate_rejections_total counter",
                f"ws_gate_rejections_total {self.gate_rejections_total}",
                "# HELP ws_oom_rollbacks_total Total Sleep jobs rolled back due to OOM",
                "# TYPE ws_oom_rollbacks_total counter",
                f"ws_oom_rollbacks_total {self.oom_rollbacks_total}",
                "# HELP ws_memories_active Current count of ACTIVE episodic memories",
                "# TYPE ws_memories_active gauge",
                f"ws_memories_active {active_memories}",
                "# HELP ws_memories_consolidated Current count of CONSOLIDATED memories",
                "# TYPE ws_memories_consolidated gauge",
                f"ws_memories_consolidated {consolidated_memories}",
                "# HELP ws_gpu_vram_allocated_mb Allocated CUDA VRAM in MiB",
                "# TYPE ws_gpu_vram_allocated_mb gauge",
                f"ws_gpu_vram_allocated_mb {gpu_vram_mb}",
                "# HELP ws_ttft_ms First-token latency histogram in milliseconds",
                "# TYPE ws_ttft_ms histogram",
            ]
            for b in self.TTFT_BUCKETS:
                lines.append(f'ws_ttft_ms_bucket{{le="{b:g}"}} {self.ttft_buckets[b]}')
            lines.append(f'ws_ttft_ms_bucket{{le="+Inf"}} {self.ttft_count}')
            lines.append(f"ws_ttft_ms_sum {self.ttft_sum:.3f}")
            lines.append(f"ws_ttft_ms_count {self.ttft_count}")
            return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    text: str = Field(..., description="Raw fact chunk or user correction statement")
    entity_key: str | None = Field(default=None, description="Optional explicit entity key for override")
    fact_value: str = Field(default="", description="Optional explicit fact value")
    source: str = Field(default="api_wake")


class IngestResponse(BaseModel):
    inserted_ids: list[str]
    deprecated_ids: list[str]
    status_counts: dict[str, int]
    auto_sleep_recommended: bool


class QueryRequest(BaseModel):
    question: str
    sub_dataset: str = "factconsolidation_sh_6k"


class QueryResponse(BaseModel):
    answer: str
    input_len: int
    output_len: int
    ttft_ms: float
    retrieved_count: int
    active_lora_version: str


class SleepTriggerRequest(BaseModel):
    replay_ratio: float | None = Field(default=None, ge=0.0, description="Override configured replay_ratio")
    sub_dataset: str = "factconsolidation_sh_6k"
    bypass_gate: bool = False


class SleepTriggerResponse(BaseModel):
    job_id: str = ""
    decision: PromotionDecision
    episodic_samples: int
    anchor_samples: int
    train_loss: float
    status_counts: dict[str, int]
    active_lora_version: str


# ---------------------------------------------------------------------------
# Service Container
# ---------------------------------------------------------------------------

class WakeSleepService:
    """Coordinates online Wake agent, offline Sleep consolidation, Registry, and Audit."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.agent = WakeSleepMemoryAgent(config=config)
        self.adapter = MABAdapter(config.project.third_party_mab_dir)
        self.synthesizer = DataSynthesizer(
            views_per_memory=config.sleep_worker.synthesizer_views_per_memory,
            query_template=self.adapter.get_prompt_template(
                config.eval_gate.mab_default_sub_dataset, "query", "rag"
            ),
        )
        self.consolidator = LoRAConsolidator(config.sleep_worker.lora, config.model)
        self.promoter = ShadowPromoter(
            config.eval_gate,
            self.adapter,
            RegressionEvaluator(benchmark_items=[], dataset_path="uninitialized"),
        )
        self.metrics = MetricsCollector()
        self.job_queue = SleepJobQueue(self.agent.db._conn)
        self.job_queue.recover_stale_jobs()
        self.registry = AdapterRegistry(
            self.agent.db._sqlite_path,
            conn=self.agent.db._conn,
            audit=self.agent.db.audit,
        )
        self.serving_adapter_path: str | None = None
        self.sleep_cycle_counter: int = 0
        self._sleep_lock = Lock()
        self._restore_published_state()

    @staticmethod
    def _norm_model_id(val: str) -> str:
        return val.strip().replace("\\", "/").rstrip("/")

    def _restore_published_state(self) -> None:
        active_reg = self.registry.get_active()
        row = self.agent.db.serving_adapter()

        # The serving pointer is committed together with consolidated memories.
        # Registry bookkeeping can lag behind if the process exits during publication.
        if row is not None:
            version = str(row["version"])
            path = str(row["path"])
            base = str(row["base"])
            cycle = int(row["cycle"])
        elif active_reg is not None:
            version = active_reg.version
            path = active_reg.adapter_path
            base = active_reg.base_model
            cycle = (
                int(active_reg.gate_report.get("cycle", 0))
                if isinstance(active_reg.gate_report, dict)
                else 0
            )
        else:
            return

        if self._norm_model_id(base) != self._norm_model_id(
            self.config.model.base_model_name_or_path
        ):
            raise RuntimeError(
                f"Published adapter {version} belongs to {base}, "
                f"not {self.config.model.base_model_name_or_path}"
            )
        self.agent.hot_swap_lora(version, path)
        self._recover_memories_after_reload(version, cycle)
        self.agent.current_cycle = cycle
        self.serving_adapter_path = path
        self.agent.db.set_serving_adapter(cycle=cycle, version=version, path=path, base=base)

    def _recover_memories_after_reload(self, version: str, cycle: int) -> None:
        # A CLI rollback can happen while the service (and its Qdrant index) is offline.
        # Only memories consolidated after the loaded checkpoint need retrieval again.
        self.agent.db.reactivate_consolidated_memories(
            min_cycle_exclusive=cycle, reason=f"adapter_reload:{version}", cycle=cycle
        )

    def switch_adapter(
        self,
        version: str,
        action: str = "promote",
        actor: str = "api",
        reason: str = "manual_rollback",
    ) -> dict[str, Any]:
        """Atomically validate, load, and switch the live serving adapter (promote or rollback)."""
        with self.agent.state_lock:
            target = self.registry.get(version)
            if target is None:
                raise HTTPException(404, f"Adapter version not found: {version}")

            prev_backend = self.agent.backend
            prev_version = prev_backend.active_lora_version
            prev_rec = self.registry.get(prev_version) if prev_version != "base" else None

            if self._norm_model_id(target.base_model) != self._norm_model_id(
                self.config.model.base_model_name_or_path
            ):
                msg = (
                    f"Adapter {version} base_model '{target.base_model}' does not match "
                    f"serving base model '{self.config.model.base_model_name_or_path}'"
                )
                self.agent.db.audit.append(
                    event_type="adapter.switch_failed",
                    entity_id=version,
                    actor=actor,
                    payload={"action": action, "preserved_version": prev_version, "error": msg},
                )
                raise HTTPException(422, msg)

            if not target.adapter_path or not Path(target.adapter_path).exists():
                msg = f"Adapter weight path does not exist for {version}: {target.adapter_path}"
                self.agent.db.audit.append(
                    event_type="adapter.switch_failed",
                    entity_id=version,
                    actor=actor,
                    payload={"action": action, "preserved_version": prev_version, "error": msg},
                )
                raise HTTPException(422, msg)

            candidate_backend = prev_backend.for_evaluation()
            loaded_ok = False
            try:
                candidate_backend.hot_swap_lora(
                    version=target.version,
                    adapter_path=target.adapter_path,
                )
                loaded_ok = True
            except Exception as exc:
                msg = f"Failed to load adapter {version} from {target.adapter_path}: {exc}"
                self.agent.db.audit.append(
                    event_type="adapter.switch_failed",
                    entity_id=version,
                    actor=actor,
                    payload={"action": action, "preserved_version": prev_version, "error": msg},
                )
                raise HTTPException(422, msg) from exc
            finally:
                if not loaded_ok and hasattr(candidate_backend, "cleanup"):
                    candidate_backend.cleanup()

            target_cycle = (
                int(target.gate_report.get("cycle", 0))
                if isinstance(target.gate_report, dict)
                else 0
            )
            if action == "rollback":
                rec = self.registry.rollback(version, actor=actor, reason=reason)
            else:
                rec = self.registry.promote(version, actor=actor)

            self.agent.db.set_serving_adapter(
                cycle=target_cycle,
                version=target.version,
                path=target.adapter_path,
                base=target.base_model,
            )

            reactivated_ids: list[str] = []
            if action == "rollback" and prev_version != version:
                rolled_back_mids: list[str] = []
                if prev_rec is not None and isinstance(prev_rec.gate_report, dict):
                    raw_mids = prev_rec.gate_report.get("promoted_memory_ids", [])
                    if isinstance(raw_mids, list):
                        rolled_back_mids.extend(str(m) for m in raw_mids)
                if rolled_back_mids:
                    reactivated_ids.extend(
                        self.agent.db.reactivate_consolidated_memories(
                            memory_ids=rolled_back_mids,
                            reason=f"adapter_rollback:{prev_version}->{version}",
                            cycle=target_cycle,
                        )
                    )
                if target_cycle >= 0:
                    extra = self.agent.db.reactivate_consolidated_memories(
                        min_cycle_exclusive=target_cycle,
                        reason=f"adapter_rollback:{prev_version}->{version}",
                        cycle=target_cycle,
                    )
                    for mid in extra:
                        if mid not in reactivated_ids:
                            reactivated_ids.append(mid)
                if reactivated_ids:
                    self.agent.db.audit.append(
                        event_type="memory.reactivated_on_rollback",
                        entity_id=version,
                        actor=actor,
                        payload={
                            "from_version": prev_version,
                            "to_version": version,
                            "reactivated_memory_ids": reactivated_ids,
                        },
                    )

            self.agent.backend = candidate_backend
            self.serving_adapter_path = target.adapter_path
            self.agent.current_cycle = target_cycle

            # In-flight queries and shadow evaluations hold their own reference to the
            # previous backend. Its model must survive until the last reader finishes.

            return {
                **rec.model_dump(),
                "loaded_adapter": self.agent.backend.get_loaded_adapter_info(),
                "reactivated_memory_ids": reactivated_ids,
            }

    def ingest(self, req: IngestRequest) -> IngestResponse:
        with self.agent.state_lock:
            if req.entity_key:
                rec, dep_ids = self.agent.record_correction(
                    entity_key=req.entity_key,
                    new_content=req.text,
                    fact_value=req.fact_value,
                )
                inserted_ids = [rec.memory_id]
            else:
                recs, dep_ids = self.agent.trajectory_logger.ingest_chunk(
                    chunk=req.text,
                    source=req.source,
                    consolidation_cycle=self.agent.current_cycle,
                )
                inserted_ids = [r.memory_id for r in recs]

            counts = self.agent.db.count_by_status()
            self.agent.db.audit.append(
                event_type="memory.ingested",
                entity_id=",".join(inserted_ids),
                payload={"deprecated_ids": dep_ids, "source": req.source},
            )
        return IngestResponse(
            inserted_ids=inserted_ids,
            deprecated_ids=dep_ids,
            status_counts=counts,
            auto_sleep_recommended=counts["active"] >= self.config.api.auto_sleep_active_threshold,
        )

    def sync_serving_adapter_from_db(self) -> dict[str, Any]:
        """Detect out-of-band CLI registry/serving_adapter updates and hot-reload live backend."""
        with self.agent.state_lock:
            row = self.agent.db.serving_adapter()
            if row is None:
                return {
                    "reloaded": False,
                    "active_lora_version": self.agent.backend.active_lora_version,
                }
            persisted_ver = str(row["version"])
            persisted_path = str(row["path"])
            persisted_base = str(row["base"])
            persisted_cycle = int(row["cycle"])
            if persisted_ver == self.agent.backend.active_lora_version:
                return {"reloaded": False, "active_lora_version": persisted_ver}

            prev_backend = self.agent.backend
            prev_version = prev_backend.active_lora_version
            if self._norm_model_id(persisted_base) != self._norm_model_id(
                self.config.model.base_model_name_or_path
            ) or not Path(persisted_path).exists():
                self.agent.db.audit.append(
                    event_type="adapter.reload_failed",
                    entity_id=persisted_ver,
                    actor="db_sync",
                    payload={
                        "preserved_version": prev_version,
                        "persisted_path": persisted_path,
                        "persisted_base": persisted_base,
                    },
                )
                return {
                    "reloaded": False,
                    "active_lora_version": prev_version,
                    "error": "Persisted serving_adapter invalid or missing; kept current version",
                }

            candidate_backend = prev_backend.for_evaluation()
            loaded_ok = False
            try:
                candidate_backend.hot_swap_lora(version=persisted_ver, adapter_path=persisted_path)
                self._recover_memories_after_reload(persisted_ver, persisted_cycle)
                loaded_ok = True
            except Exception as exc:
                self.agent.db.audit.append(
                    event_type="adapter.reload_failed",
                    entity_id=persisted_ver,
                    actor="db_sync",
                    payload={"preserved_version": prev_version, "error": str(exc)},
                )
                return {
                    "reloaded": False,
                    "active_lora_version": prev_version,
                    "error": str(exc),
                }
            finally:
                if not loaded_ok and hasattr(candidate_backend, "cleanup"):
                    candidate_backend.cleanup()

            self.agent.backend = candidate_backend
            self.serving_adapter_path = persisted_path
            self.agent.current_cycle = persisted_cycle
            self.agent.db.audit.append(
                event_type="adapter.reloaded_from_db",
                entity_id=persisted_ver,
                actor="db_sync",
                payload={"from_version": prev_version, "to_version": persisted_ver},
            )
            return {
                "reloaded": True,
                "from_version": prev_version,
                "active_lora_version": persisted_ver,
                "loaded_adapter": self.agent.backend.get_loaded_adapter_info(),
            }

    def query(self, req: QueryRequest) -> QueryResponse:
        self.sync_serving_adapter_from_db()
        tmpl = self.adapter.get_prompt_template(req.sub_dataset, "query", "rag")
        resp = self.agent.query(req.question, tmpl)
        self.metrics.observe_query(resp.retrieved_count, resp.ttft_ms)
        return QueryResponse(
            answer=resp.output,
            input_len=resp.input_len,
            output_len=resp.output_len,
            ttft_ms=round(resp.ttft_ms, 2),
            retrieved_count=resp.retrieved_count,
            active_lora_version=resp.active_lora_version,
        )

    def trigger_sleep(self, req: SleepTriggerRequest) -> SleepTriggerResponse:
        if req.bypass_gate and self.config.model.backend != "mock":
            raise HTTPException(422, "Gate bypass is available only for mock ablations")
        if not self._sleep_lock.acquire(blocking=False):
            raise HTTPException(409, "A sleep cycle is already running")
        try:
            return self._run_sleep(req)
        finally:
            self._sleep_lock.release()

    def _run_sleep(self, req: SleepTriggerRequest) -> SleepTriggerResponse:
        with self.agent.state_lock:
            active_mems = self.agent.db.list_memories(status=MemoryStatus.ACTIVE)
        if not active_mems:
            raise HTTPException(409, "No active memories to consolidate")

        try:
            reg_eval = RegressionEvaluator.from_config(self.config.eval_gate)
        except (FileNotFoundError, ValueError) as exc:
            self.agent.db.audit.append(
                event_type="sleep.regression_config_error",
                entity_id=self.config.eval_gate.regression_eval_path,
                payload={
                    "error": str(exc),
                    "preserved_version": self.agent.backend.active_lora_version,
                },
            )
            raise HTTPException(
                422, f"Invalid regression evaluation configuration: {exc}"
            ) from exc

        ratio = (
            req.replay_ratio
            if req.replay_ratio is not None
            else self.config.sleep_worker.replay_ratio
        )
        try:
            job = self.job_queue.enqueue_and_start(replay_ratio=ratio)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

        cycle = self.agent.db.reserve_cycle()
        self.sleep_cycle_counter = cycle
        try:
            self.promoter.regression_evaluator = reg_eval
            sft_examples = self.synthesizer.synthesize_batch(active_mems)
            sd_path = self.config.sleep_worker.self_distill_anchor_path.strip()
            if sd_path:
                mixer = ReplayMixer.from_jsonl(
                    sd_path, replay_ratio=ratio, seed=self.config.project.seed
                )
            else:
                mixer = ReplayMixer(replay_ratio=ratio, seed=self.config.project.seed)
            mixed = mixer.mix(sft_examples, cycle=cycle)

            train_result = self.consolidator.consolidate(
                active_memories=active_mems,
                mixed_report=mixed,
                cycle=cycle,
                mode="mock" if self.config.model.backend == "mock" else "peft",
                previous_adapter=self.serving_adapter_path,
                seed=self.config.project.seed,
            )
            decision = self.promoter.evaluate_and_promote(
                agent=self.agent,
                candidate=train_result,
                target_memories=active_mems,
                sub_dataset=req.sub_dataset,
                bypass_gate=req.bypass_gate,
            )
            self.agent.db.record_decision(cycle, decision.model_dump_json())
            self.metrics.record_gate(decision.promoted)

            self.registry.register(
                AdapterRecord(
                    version=train_result.version,
                    parent_version=train_result.parent_version,
                    adapter_path=train_result.adapter_path,
                    base_model=self.config.model.base_model_name_or_path,
                    precision=train_result.precision,
                    data_sha256=train_result.data_sha256,
                    git_commit=train_result.git_commit,
                    gate_report=decision.model_dump(),
                    publisher="shadow_promoter",
                    is_active=decision.promoted,
                )
            )
            if decision.promoted:
                self.registry.promote(train_result.version, actor="shadow_promoter")
                self.agent.db.set_serving_adapter(
                    cycle=cycle,
                    version=train_result.version,
                    path=train_result.adapter_path,
                    base=self.config.model.base_model_name_or_path,
                )
                self.serving_adapter_path = train_result.adapter_path

            resp = SleepTriggerResponse(
                job_id=job.job_id,
                decision=decision,
                episodic_samples=mixed.episodic_count,
                anchor_samples=mixed.anchor_count,
                train_loss=train_result.train_loss,
                status_counts=self.agent.db.count_by_status(),
                active_lora_version=self.agent.backend.active_lora_version,
            )
            self.job_queue.complete(job.job_id, decision.model_dump())
            return resp
        except MemoryError as exc:
            self.metrics.record_oom()
            self.job_queue.fail(job.job_id, f"OOM: {exc}", oom=True)
            self.agent.db.audit.append(
                event_type="sleep.oom_rolled_back",
                entity_id=job.job_id,
                payload={"error": str(exc)},
            )
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            raise HTTPException(503, f"Sleep training OOM rolled back: {exc}") from exc
        except Exception as exc:
            is_cuda_oom = "out of memory" in str(exc).lower()
            if is_cuda_oom:
                self.metrics.record_oom()
            self.job_queue.fail(job.job_id, str(exc), oom=is_cuda_oom)
            raise

    def readiness(self) -> tuple[bool, dict[str, Any]]:
        checks: dict[str, Any] = {}
        ok = True
        try:
            counts = self.agent.db.count_by_status()
            checks["sqlite"] = {"ok": True, "counts": counts}
        except Exception as exc:
            ok = False
            checks["sqlite"] = {"ok": False, "error": str(exc)}
        try:
            cols = [c.name for c in self.agent.db._qdrant.get_collections().collections]
            checks["qdrant"] = {"ok": self.agent.db._collection in cols}
            if not checks["qdrant"]["ok"]:
                ok = False
        except Exception as exc:
            ok = False
            checks["qdrant"] = {"ok": False, "error": str(exc)}
        checks["backend"] = {
            "ok": self.agent.backend is not None,
            "type": self.config.model.backend,
            "active_lora_version": self.agent.backend.active_lora_version,
            "loaded_adapter": self.agent.backend.get_loaded_adapter_info(),
        }
        return ok, checks


# ---------------------------------------------------------------------------
# FastAPI App Factory (Versioned /v1 + Legacy Routes + Auth + Structured Logs)
# ---------------------------------------------------------------------------

def _verify_api_key(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("WS_API_KEY", "").strip()
    if not expected:
        return  # Local dev mode: auth disabled unless WS_API_KEY is configured
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing or malformed Bearer token")
    token = authorization[7:].strip()
    if not hmac.compare_digest(token, expected):
        raise HTTPException(401, "Invalid API key")


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config(os.environ.get("WAKE_SLEEP_CONFIG", "configs/default.yaml"))
    service = WakeSleepService(cfg)

    app = FastAPI(
        title="Wake-Sleep Memory Agent API",
        version="0.2.0",
        description="Online gated episodic memory inference + offline replay-mixed LoRA consolidation.",
    )
    app.state.service = service

    @app.middleware("http")
    async def structured_logging_middleware(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            json.dumps(
                {
                    "request_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": dur_ms,
                }
            )
        )
        return response

    @app.exception_handler(HTTPException)
    async def uniform_http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", "")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.status_code,
                    "message": str(exc.detail),
                    "request_id": req_id,
                },
                "detail": exc.detail,
            },
        )

    # --- Probes & Metrics (unauthenticated) ---

    @app.get("/healthz")
    @app.get("/health")
    def health() -> dict[str, Any]:
        with service.agent.state_lock:
            return {
                "status": "ok",
                "backend": service.config.model.backend,
                "model": service.config.model.base_model_name_or_path,
                "active_lora_version": service.agent.backend.active_lora_version,
                "current_cycle": service.agent.current_cycle,
                "memory_status_counts": service.agent.db.count_by_status(),
                "fallback_triggers": service.agent.fallback_triggers,
            }

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        ok, checks = service.readiness()
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"ready": ok, "checks": checks},
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        counts = service.agent.db.count_by_status()
        text = service.metrics.render_prometheus(
            active_memories=counts.get("active", 0),
            consolidated_memories=counts.get("consolidated", 0),
        )
        return PlainTextResponse(content=text, media_type="text/plain; version=0.0.4")

    # --- Wake & Memory Routes (/v1 + legacy aliases) ---

    @app.post("/v1/wake/ingest", response_model=IngestResponse, dependencies=[Depends(_verify_api_key)])
    @app.post("/wake/ingest", response_model=IngestResponse, dependencies=[Depends(_verify_api_key)])
    def wake_ingest(req: IngestRequest) -> IngestResponse:
        return service.ingest(req)

    @app.post("/v1/wake/query", response_model=QueryResponse, dependencies=[Depends(_verify_api_key)])
    @app.post("/wake/query", response_model=QueryResponse, dependencies=[Depends(_verify_api_key)])
    def wake_query(req: QueryRequest) -> QueryResponse:
        return service.query(req)

    @app.get("/v1/memories", dependencies=[Depends(_verify_api_key)])
    @app.get("/memories", dependencies=[Depends(_verify_api_key)])
    def list_memories(
        status: MemoryStatus | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        with service.agent.state_lock:
            recs = service.agent.db.list_memories(status=status, limit=limit)
            transitions = service.agent.db.get_transition_logs(limit=50)
            return {
                "counts": service.agent.db.count_by_status(),
                "memories": [r.model_dump() for r in recs],
                "recent_transitions": [t.model_dump() for t in transitions],
            }

    @app.post("/v1/memories/reconcile", dependencies=[Depends(_verify_api_key)])
    def reconcile_memories() -> dict[str, int]:
        with service.agent.state_lock:
            return service.agent.db.reconcile()

    # --- Sleep & Registry & Audit Routes ---

    @app.post("/v1/sleep/trigger", response_model=SleepTriggerResponse, dependencies=[Depends(_verify_api_key)])
    @app.post("/sleep/trigger", response_model=SleepTriggerResponse, dependencies=[Depends(_verify_api_key)])
    def sleep_trigger(req: SleepTriggerRequest) -> SleepTriggerResponse:
        return service.trigger_sleep(req)

    @app.get("/v1/sleep/history", dependencies=[Depends(_verify_api_key)])
    @app.get("/sleep/history", dependencies=[Depends(_verify_api_key)])
    def sleep_history() -> list[dict[str, Any]]:
        return service.agent.db.decision_history()

    @app.get("/v1/sleep/jobs", dependencies=[Depends(_verify_api_key)])
    def sleep_jobs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        return [j.model_dump() for j in service.job_queue.list_jobs(limit=limit)]

    @app.get("/v1/adapters", dependencies=[Depends(_verify_api_key)])
    def list_adapters() -> list[dict[str, Any]]:
        return [a.model_dump() for a in service.registry.list_adapters()]

    @app.post("/v1/adapters/reload", dependencies=[Depends(_verify_api_key)])
    def reload_adapter() -> dict[str, Any]:
        return service.sync_serving_adapter_from_db()

    @app.post("/v1/adapters/{version}/promote", dependencies=[Depends(_verify_api_key)])
    def promote_adapter(version: str) -> dict[str, Any]:
        return service.switch_adapter(version, action="promote", actor="api")

    @app.post("/v1/adapters/{version}/rollback", dependencies=[Depends(_verify_api_key)])
    def rollback_adapter(version: str) -> dict[str, Any]:
        return service.switch_adapter(
            version, action="rollback", actor="api", reason="manual_rollback"
        )

    @app.get("/v1/audit/events", dependencies=[Depends(_verify_api_key)])
    def audit_events(limit: int = Query(default=100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return [e.model_dump() for e in service.agent.db.audit.list_events(limit=limit)]

    @app.get("/v1/audit/verify", dependencies=[Depends(_verify_api_key)])
    def audit_verify() -> dict[str, Any]:
        return service.agent.db.audit.verify_chain().model_dump()

    return app


app = create_app()
