"""Local-only, identical non-streaming HTTP shim for comparing two token engines.

This process has no retrieval, persistence, live connectors or prompt rewriting.
It is not the application API. Use only on an isolated benchmark host.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BATCH, CONTEXT, PREFILL, BLOCK = 8, 2048, 1024, 16
POOL = BATCH * CONTEXT
# Qwen2.5-1.5B: 28 layers, two KV heads, 128 scalars per head, BF16.
KV_BYTES = POOL * 28 * 2 * 2 * 128 * 2


class Request(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=CONTEXT)
    limit: int = Field(ge=1, le=512)
    rid: int = Field(ge=0)


class Wake:
    def __init__(self, model, variant):
        from src.api.inference import InferenceScheduler
        from src.config import APIConfig
        from src.wake_engine.adaptive_draft import AdaptiveDraft, SpareDraft
        from src.wake_engine.agent import HuggingFaceLoRABackend
        from src.wake_engine.continuous import ContinuousDecoder
        from src.wake_engine.draft import DraftIndex

        self.controller = (
            AdaptiveDraft(fixed=variant == "always7", private=variant == "private")
            if variant in ("always7", "dynamic", "private")
            else None
        )
        if variant == "spare":
            self.controller = SpareDraft()
        self.drafts = self.controller or (DraftIndex() if variant == "verified" else None)
        if self.drafts is not None:
            variant = "adaptive"
        self.backend = HuggingFaceLoRABackend(model, load_in_4bit=False, temperature=0.0)
        cfg = self.backend.model.generation_config
        cfg.eos_token_id = []
        cfg.repetition_penalty = 1.0
        assert ContinuousDecoder.supported(self.backend)
        assert str(self.backend.model.dtype) == "torch.bfloat16"
        assert self.backend.model.device.type == "cuda"
        settings = APIConfig(
            continuous_batching=True,
            kv_page_size=BLOCK,
            batch_size=BATCH,
            batch_token_budget=POOL,
            batch_wait_ms=0,
            max_inflight=128,
            prefix_caching=True,
            prefill_chunk_tokens=PREFILL,
            mixed_output_limits=variant != "stock",
            decode_cuda_graphs=variant not in ("stock", "mixed"),
            generation_path=variant if variant in ("packed", "window", "joint", "adaptive") else "standard",
            paged_attention_backend="triton",
            queue_timeout_ms=120000,
        )
        self.queue = InferenceScheduler(self.backend, settings, benchmark_drafts=self.drafts)

    async def generate(self, req):
        self.queue.admit()
        try:
            item = self.queue.submit_tokens(self.backend, req.ids, req.limit)
        except BaseException:
            self.queue.release()
            raise
        item.result.add_done_callback(lambda _: self.queue.release())
        await asyncio.shield(asyncio.wrap_future(item.result))
        if item.output_ids is None:
            raise RuntimeError("Wrong decoder path")
        return item.output_ids

    def stats(self):
        counters = {
            line.split()[0]: float(line.split()[1])
            for line in self.queue.metrics().splitlines()
            if line.startswith("ws_")
        }
        if self.drafts is not None:
            counters.update(
                draft_calls=self.drafts.calls, proposed=self.drafts.proposed, accepted=self.drafts.accepted
            )
        if self.controller is not None:
            counters.update(self.controller.stats())
        return counters

    async def reset(self):
        for _ in range(500):
            if self.queue.maintenance()["idle"]:
                break
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("Worker busy")
        pool = self.queue._pool
        if pool is not None:
            assert not pool.used
            pool.clear_cache()
        if self.controller is not None:
            self.controller.reset()
        elif self.drafts is not None:
            self.drafts.edges.clear()

    def shutdown(self):
        self.queue.maintenance("drain")


class SuffixReset:
    """Worker extension for isolated traces, outside the timed request path."""

    def benchmark_suffix_size(self, clear=False):
        from arctic_inference.suffix_decoding import SuffixDecodingCache
        from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer

        proposer = self.model_runner.drafter
        if not isinstance(proposer, SuffixDecodingProposer):
            raise RuntimeError("Suffix proposer unavailable")
        if clear:
            old = proposer.suffix_cache
            proposer.suffix_cache = SuffixDecodingCache(
                max_tree_depth=old.max_tree_depth, max_cached_requests=old.max_cached_requests
            )
            if proposer.suffix_cache.active_requests or proposer.suffix_cache.cached_requests:
                raise RuntimeError("Suffix reset failed")
        return len(proposer.suffix_cache.cached_requests)


class Vllm:
    def __init__(self, model, suffix=0, *, isolated=False, assistant=None, depth=0, natural=False):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.suffix = suffix
        self.isolated = isolated
        self.depth = depth
        self.natural = natural
        opts = {}
        if depth:
            if not assistant or suffix or not isolated:
                raise ValueError("Invalid model-assisted benchmark")
            opts["speculative_config"] = {
                "model": assistant,
                "method": "draft_model",
                "num_speculative_tokens": depth,
            }
        if suffix:
            opts.update(
                speculative_config={"method": "suffix", "num_speculative_tokens": suffix},
                worker_extension_cls="scripts.open_loop_worker.SuffixReset",
            )
        self.engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=model,
                dtype="bfloat16",
                max_model_len=CONTEXT,
                max_num_seqs=BATCH,
                max_num_batched_tokens=PREFILL,
                block_size=BLOCK,
                enable_chunked_prefill=True,
                enable_prefix_caching=not isolated,
                generation_config="vllm",
                enforce_eager=False,
                seed=0,
                kv_cache_memory_bytes=KV_BYTES + (POOL * 24 * 2 * 2 * 64 * 2 if depth else 0),
                gpu_memory_utilization=0.65,
                disable_log_stats=not isolated,
                trust_remote_code=False,
                **opts,
            )
        )
        self.hits = 0

    async def generate(self, req):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0.0,
            repetition_penalty=1.0,
            max_tokens=req.limit,
            ignore_eos=not self.natural,
            stop_token_ids=[151645, 151643] if self.natural else None,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        result = None
        async for result in self.engine.generate({"prompt_token_ids": req.ids}, params, str(req.rid)):
            pass
        if result is None or not result.finished:
            raise RuntimeError("Incomplete engine result")
        self.hits += result.num_cached_tokens or 0
        choice = result.outputs[0]
        ids = list(choice.token_ids)
        if self.natural:
            if choice.finish_reason not in ("length", "stop"):
                raise RuntimeError("Unexpected finish")
            if ids and ids[-1] in (151643, 151645):
                ids.pop()
            if (choice.finish_reason == "stop") != (len(ids) < req.limit):
                raise RuntimeError("Length and EOS disagree")
        return ids

    async def reset(self):
        ok = await self.engine.reset_prefix_cache()
        if ok is False:
            raise RuntimeError("Cache reset refused")
        if self.suffix:
            sizes = await self.engine.collective_rpc("benchmark_suffix_size", kwargs={"clear": True})
            if list(sizes) != [0]:
                raise RuntimeError("Expected exactly one cleared suffix cache")

    def stats(self):
        counts = {"cached_tokens": self.hits}
        if self.depth:
            from prometheus_client import REGISTRY

            for name, key in (
                ("drafts", "calls"),
                ("draft_tokens", "proposed"),
                ("accepted_tokens", "accepted"),
            ):
                counter = f"vllm:spec_decode_num_{name}_total"
                counts[key] = sum(s.value for m in REGISTRY.collect() for s in m.samples if s.name == counter)
        return counts

    def shutdown(self):
        self.engine.shutdown()


def service(model, variant, *, factory=None, reference=False, natural=False):
    @asynccontextmanager
    async def lifespan(app):
        engine = (
            factory()
            if factory is not None
            else (
                Vllm(model, suffix={"vllm": 0, "suffix": 3, "suffix7": 7}[variant])
                if variant in ("vllm", "suffix", "suffix7")
                else Wake(model, variant)
            )
        )
        app.state.engine = engine
        try:
            yield
        finally:
            engine.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    if natural:
        from src.api.lookup import router as lookups

        app.include_router(lookups)

    @app.get("/stats")
    async def stats():
        counters = app.state.engine.stats()
        if variant in ("suffix", "suffix7"):
            sizes = await app.state.engine.engine.collective_rpc("benchmark_suffix_size")
            counters["suffix_histories"] = sizes[0]
        return {
            "variant": variant,
            "counters": counters,
            "versions": {
                p: version(p)
                for p in ("torch", "triton", "transformers", "uvicorn", "fastapi")
                + (("vllm",) if reference or variant in ("vllm", "suffix", "suffix7") else ())
            },
        }

    @app.post("/reset")
    async def reset():
        await app.state.engine.reset()
        return await stats()

    @app.post("/generate")
    async def generate(req: Request):
        if not natural and req.limit > 128:
            raise HTTPException(422, "Legacy cap is 128")
        if len(req.ids) + req.limit > CONTEXT or min(req.ids) < 0 or max(req.ids) >= 151936:
            raise HTTPException(422, "Invalid token input")
        start = time.monotonic()
        ids = await app.state.engine.generate(req)
        if natural:
            if len(ids) > req.limit or any(v in (151643, 151645) for v in ids):
                raise HTTPException(500, "Untrimmed stop or length overrun")
            return {
                "ids": ids,
                "finish": "stop" if len(ids) < req.limit else "length",
                "worker_ms": round((time.monotonic() - start) * 1000, 3),
            }
        if len(ids) != req.limit:
            raise HTTPException(500, "Unexpected output length")
        return {"ids": ids, "worker_ms": round((time.monotonic() - start) * 1000, 3)}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--port", type=int, default=19085)
    ap.add_argument(
        "--engine",
        choices=[
            "suffix",
            "suffix7",
            "vllm",
            "stock",
            "mixed",
            "graph",
            "packed",
            "window",
            "joint",
            "adaptive",
            "verified",
            "always7",
            "spare",
            "dynamic",
            "private",
        ],
        required=True,
    )
    args = ap.parse_args()
    if not (args.model / "model.safetensors").is_file():
        ap.error("Pass a local Qwen2.5-1.5B-Instruct checkpoint")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_HOST_IP="127.0.0.1",
    )
    uvicorn.run(
        service(str(args.model.resolve()), args.engine),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        loop="asyncio",
        http="h11",
        # Keep Uvicorn above the client pool's idle lifetime across workload changes.
        timeout_keep_alive=180,
        ws="none",
    )


if __name__ == "__main__":
    main()
