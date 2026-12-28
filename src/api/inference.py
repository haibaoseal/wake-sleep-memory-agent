"""Bounded FIFO microbatching for the local Hugging Face serving path."""

from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Future, TimeoutError
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Condition, Thread

from fastapi import HTTPException

from src.config import APIConfig
from src.wake_engine.adaptive_draft import AdaptiveDraft
from src.wake_engine.agent import BaseInferenceBackend, HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.draft import DraftIndex
from src.wake_engine.neural_draft import NeuralDraft
from src.wake_engine.paged_kv import PagePool

Generation = tuple[str, float, float]


@dataclass(eq=False)
class _Pending:
    backend: HuggingFaceLoRABackend
    tokens: list[int]
    limit: int
    arrival: float = field(default_factory=time.perf_counter)
    result: Future[Generation] = field(default_factory=Future)
    batch_size: int = 1
    wait_ms: float = 0.0
    output_ids: tuple[int, ...] | None = None


class InferenceScheduler:
    """One GPU worker per service, including across live LoRA version changes."""

    def __init__(
        self,
        backend: HuggingFaceLoRABackend,
        config: APIConfig,
        *,
        benchmark_drafts: DraftIndex | None = None,
        assistant: NeuralDraft | None = None,
    ) -> None:
        if assistant is not None and (
            not config.isolated_graphs or config.request_speculation or benchmark_drafts is not None
        ):
            raise ValueError("Neural assistance requires isolated graphs without other proposers")
        self._assistant = assistant
        if config.request_speculation and benchmark_drafts is not None:
            raise ValueError("Request-local speculation cannot share a benchmark index")
        self._benchmark_drafts = benchmark_drafts
        self._private_counts = dict.fromkeys(("draft_calls", "proposed", "accepted", "skipped_drafts"), 0)
        if not config.batch_size:
            raise ValueError("Inference scheduler requires a positive batch size")
        self.config = config
        # Offline regression can temporarily change the serving tokenizer's padding side.
        self.tokenizer = deepcopy(backend.tokenizer)
        self._condition = Condition()
        self._queue: deque[_Pending] = deque()
        self._worker: Thread | None = None
        self._inflight = 0
        self._draining = self._dispatching = False
        self._drain_rejections = self._purges = 0
        self._batches = self._scheduled = self._rejected = self._expired = self._failed = 0
        self._wait_ms = 0.0
        self._pages = self._peak_pages = self._cached_pages = self._allocated = self._reused = 0
        self._chunks = self._partial = self._interleaved = self._prefill_tokens = self._max_prefill = 0
        self._prefix_queries = self._prefix_hits = self._prefix_cached_tokens = self._prefix_evictions = 0
        self._triton_decode_calls = self._triton_prefill_calls = 0
        self._graph_captures = self._graph_replays = 0
        self._step_counts = dict.fromkeys(
            ("host_reads", "forwards", "joint_forwards", "extra_steps", "waiting_prefixes", "discarded"), 0
        )
        self._iterations = self._refills = self._active = self._fallbacks = 0
        self._pool: PagePool | None = None
        self._pool_backend: HuggingFaceLoRABackend | None = None

    def admit(self) -> None:
        with self._condition:
            if self._draining:
                self._drain_rejections += 1
                raise HTTPException(503, "Inference is draining", headers={"Retry-After": "1"})
            if self._inflight >= self.config.max_inflight:
                self._rejected += 1
                raise HTTPException(429, "Inference capacity exhausted", headers={"Retry-After": "1"})
            self._inflight += 1

    def release(self) -> None:
        with self._condition:
            self._inflight -= 1

    def maintenance(self, action: str = "status") -> dict[str, int | bool]:
        """Quiesce a single worker. Admitted multi-pass requests may still submit."""
        with self._condition:
            if action == "drain":
                self._draining = True
            elif action == "resume":
                self._draining = False
            elif action == "purge":
                # Futures can resolve before decoder.close() has released its pages.
                if not self._draining or self._inflight or self._queue or self._dispatching:
                    raise HTTPException(409, "Drain and wait for all inference work before purge")
                self._reset_pool()
                self._purges += 1
            elif action != "status":
                raise ValueError("Unknown maintenance action")
            return {
                "draining": self._draining,
                "idle": not (self._inflight or self._queue or self._dispatching),
                "inflight": self._inflight,
                "queued": len(self._queue),
                "cached_pages": self._cached_pages,
                "purges": self._purges,
            }

    def snapshot(self) -> dict[str, int | bool]:
        with self._condition:
            return {
                **self.maintenance(),
                "active": self._active,
                "pages": self._pages,
                "peak_pages": self._peak_pages,
                "prefix_hits": self._prefix_hits,
                "prefix_queries": self._prefix_queries,
                "rejected": self._rejected,
                "expired": self._expired,
                "failed_batches": self._failed,
                "fallbacks": self._fallbacks,
            }

    def metrics(self) -> str:
        with self._condition:
            return (
                f"ws_inference_kv_pages_used {self._pages}\n"
                f"ws_inference_kv_pages_peak {self._peak_pages}\n"
                f"ws_inference_kv_pages_cached {self._cached_pages}\n"
                f"ws_inference_kv_allocations_total {self._allocated}\n"
                f"ws_inference_kv_reuses_total {self._reused}\n"
                f"ws_inference_prefix_queries_total {self._prefix_queries}\n"
                f"ws_inference_prefix_hits_total {self._prefix_hits}\n"
                f"ws_inference_prefix_cached_tokens_total {self._prefix_cached_tokens}\n"
                f"ws_inference_prefix_evictions_total {self._prefix_evictions}\n"
                f"ws_inference_triton_decode_calls_total {self._triton_decode_calls}\n"
                f"ws_inference_graph_captures_total {self._graph_captures}\n"
                f"ws_inference_graph_replays_total {self._graph_replays}\n"
                f"ws_inference_triton_prefill_calls_total {self._triton_prefill_calls}\n"
                f"ws_inference_prefill_steps_total {self._chunks}\n"
                f"ws_inference_prefill_tokens_total {self._prefill_tokens}\n"
                f"ws_inference_prefill_padded_peak {self._max_prefill}\n"
                f"ws_inference_partial_chunks_total {self._partial}\n"
                f"ws_inference_interleaved_steps_total {self._interleaved}\n"
                f"ws_inference_decode_iterations_total {self._iterations}\n"
                f"ws_inference_refilled_sequences_total {self._refills}\n"
                f"ws_inference_continuous_active {self._active}\n"
                f"ws_inference_static_fallbacks_total {self._fallbacks}\n"
                f"ws_inference_inflight {self._inflight}\n"
                f"ws_inference_draining {int(self._draining)}\n"
                f"ws_inference_drain_rejections_total {self._drain_rejections}\n"
                f"ws_inference_pool_purges_total {self._purges}\n"
                f"ws_inference_queued {len(self._queue)}\n"
                f"ws_inference_batches_total {self._batches}\n"
                f"ws_inference_sequences_total {self._scheduled}\n"
                f"ws_inference_queue_ms_total {self._wait_ms:.3f}\n"
                f"ws_inference_rejected_total {self._rejected}\n"
                f"ws_inference_expired_total {self._expired}\n"
                f"ws_inference_failed_batches_total {self._failed}\n"
                + "".join(f"ws_inference_{k}_total {v}\n" for k, v in self._step_counts.items())
                + "".join(f"ws_inference_private_{k}_total {v}\n" for k, v in self._private_counts.items())
            )

    def _reset_pool(self) -> None:
        if self._assistant is not None:
            self._assistant.purge()
        if self._pool is not None:
            self._pool.clear_cache()
            self._pool.graphs.clear()
            self._pool.packed_model = None
            self._pool.storage = None
            self._pool = None
            self._pool_backend = None
        with self._condition:
            self._pages = 0
            self._cached_pages = 0

    def submit(self, backend: HuggingFaceLoRABackend, prompt: str, limit: int) -> _Pending:
        if self.tokenizer.chat_template:
            messages = []
            if self.config.system_prompt:
                messages.append({"role": "system", "content": self.config.system_prompt})
            messages.append({"role": "user", "content": prompt})
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        elif self.config.system_prompt:
            prompt = f"{self.config.system_prompt}\n\n{prompt}"
        return self.submit_tokens(backend, self.tokenizer.encode(prompt), limit)

    def submit_tokens(self, backend: HuggingFaceLoRABackend, tokens: list[int], limit: int) -> _Pending:
        """Queue trusted tokenizer output. Callers still own admission and release."""
        if not tokens or limit < 1:
            raise ValueError("Empty prompt or invalid output limit")
        window = getattr(backend.model.config, "max_position_embeddings", None)
        budget = self.config.batch_token_budget
        if self.config.generation_path != "standard":
            window = min(window or budget, 2048)
        if len(tokens) + limit > min(window or budget, budget):
            raise HTTPException(413, "Prompt plus generation exceeds the serving token budget")
        item = _Pending(backend, tokens.copy(), limit)
        with self._condition:
            self._queue.append(item)
            if self._worker is None:
                self._worker = Thread(target=self._run, name="hf-inference", daemon=True)
                self._worker.start()
            self._condition.notify()
        return item

    def _take_batch(self, active: list[_Pending]) -> list[_Pending]:
        if not self._queue or len(active) >= self.config.batch_size:
            return []
        first = active[0] if active else self._queue[0]
        deadline = first.arrival + min(self.config.batch_wait_ms, self.config.queue_timeout_ms) / 1000
        batch: list[_Pending] = []
        page = self.config.kv_page_size
        # Fallback backends still allocate dense tensors and need padded admission.
        if page and not ContinuousDecoder.supported(first.backend):
            page = 0
        # The paged decoder advances and terminates each sequence independently.
        # generate_online still has a single limit for its entire static batch.
        mixed = bool(page and self.config.mixed_output_limits)
        reserved = sum((len(q.tokens) + q.limit + page - 1) // page for q in active) if page else 0
        longest = max((len(q.tokens) + q.limit for q in active), default=0)
        while len(batch) + len(active) < self.config.batch_size:
            if not self._queue:
                # With no other HTTP request in flight, waiting only adds latency.
                if active or len(batch) >= self._inflight:
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
                continue
            item = self._queue[0]
            longest = max(longest, len(item.tokens) + item.limit)
            if page:
                reserved += (len(item.tokens) + item.limit + page - 1) // page
                cost = reserved * page
            else:
                cost = longest * (len(batch) + len(active) + 1)
            if (
                item.backend is not first.backend
                or (not mixed and item.limit != first.limit)
                or cost > self.config.batch_token_budget
            ):
                break
            batch.append(self._queue.popleft())

        # Coalescing time counts against the deadline. A waiting caller may have
        # cancelled its future while this worker released the condition.
        ready = []
        now = time.perf_counter()
        for item in batch:
            if not item.result.set_running_or_notify_cancel():
                continue
            if (now - item.arrival) * 1000 >= self.config.queue_timeout_ms:
                self._expired += 1
                item.result.set_exception(self._timeout())
            else:
                ready.append(item)
        if ready:
            self._batches += 1
            self._scheduled += len(ready)
            if active:
                self._refills += len(ready)
            for item in ready:
                item.batch_size = len(ready) + len(active)
                item.wait_ms = (now - item.arrival) * 1000
                self._wait_ms += item.wait_ms
        return ready

    def _acquire_pool(self, backend: HuggingFaceLoRABackend) -> PagePool | None:
        size = self.config.kv_page_size
        if not size:
            return None
        if not (self.config.prefix_caching or self.config.isolated_graphs):
            return PagePool(self.config.batch_token_budget, size, prefix_caching=False)
        if self._pool is None or self._pool_backend is not backend:
            self._reset_pool()
            self._pool = PagePool(
                self.config.batch_token_budget, size, prefix_caching=self.config.prefix_caching
            )
            self._pool_backend = backend
        return self._pool

    def _continuous(self, batch: list[_Pending]) -> None:
        # Keep the list in sync with the decoder. If a step fails the caller
        # releases only the still-live futures, including any new arrivals.
        pool = self._acquire_pool(batch[0].backend)
        private = AdaptiveDraft(private=True) if self.config.request_speculation else None
        decoder = ContinuousDecoder(
            batch[0].backend,
            pool,
            self.config.prefill_chunk_tokens,
            paged_attention_backend=self.config.paged_attention_backend,
            decode_cuda_graphs=self.config.decode_cuda_graphs,
            generation_path=self.config.generation_path,
            batch_size=self.config.batch_size,
            drafts=private or self._benchmark_drafts,
            assistant=self._assistant,
        )
        failed = False
        try:
            self._drive(batch, decoder)
        except Exception:
            failed = True
            raise
        finally:
            keep_cached = bool(
                pool is not None and (pool.prefix_caching or self.config.isolated_graphs) and not failed
            )
            if failed and self._assistant is not None:
                self._assistant.purge()
            decoder.close(drop_pool=not keep_cached)
            if not keep_cached and pool is self._pool:
                self._pool = None
                self._pool_backend = None
            with self._condition:
                self._pages = 0
                self._cached_pages = pool.cached_pages if keep_cached and pool is not None else 0
                if private is not None:
                    self._private_counts["draft_calls"] += private.calls
                    self._private_counts["proposed"] += private.proposed
                    self._private_counts["accepted"] += private.accepted
                    self._private_counts["skipped_drafts"] += (
                        private.counts["empty"] + private.counts["bypass"]
                    )

    def _progress(
        self, active: list[_Pending], decoder: ContinuousDecoder, completed: list[_Pending]
    ) -> None:
        """Scheduler hook after decoding, before refilling slots. Runs on the worker."""

    def _drive(self, batch: list[_Pending], decoder: ContinuousDecoder) -> None:
        new = batch.copy()
        pool = decoder.pool
        allocated = pool.allocations if pool else 0
        reused = pool.reuses if pool else 0
        p_queries = pool.prefix_queries if pool else 0
        p_hits = pool.prefix_hits if pool else 0
        p_tokens = pool.prefix_cached_tokens if pool else 0
        p_evictions = pool.prefix_evictions if pool else 0
        steps = partial = interleaved = tokens = 0
        t_dec = t_pre = 0
        captures = replays = 0
        previous = dict.fromkeys(self._step_counts, 0)
        while batch:
            with self._condition:
                self._active = len(batch)
                self._iterations += 1
                if decoder.controller is not None or decoder.assistant is not None:
                    age = 1000 * (time.perf_counter() - self._queue[0].arrival) if self._queue else 0.0
                    if decoder.controller is not None:
                        decoder.controller.backlog(len(self._queue), age)
                    elif decoder.assistant is not None:
                        decoder.assistant.policy.backlog(len(self._queue), age)
            done = decoder.step([(q.tokens, q.limit) for q in new])
            if pool:
                with self._condition:
                    self._pages = pool.used
                    self._peak_pages = max(self._peak_pages, pool.peak)
                    self._cached_pages = pool.cached_pages
                    self._max_prefill = max(self._max_prefill, decoder.max_prefill_width)
                    self._allocated += pool.allocations - allocated
                    self._reused += pool.reuses - reused
                    self._prefix_queries += pool.prefix_queries - p_queries
                    self._prefix_hits += pool.prefix_hits - p_hits
                    self._prefix_cached_tokens += pool.prefix_cached_tokens - p_tokens
                    self._prefix_evictions += pool.prefix_evictions - p_evictions
                    self._triton_decode_calls += decoder.triton_decode_calls - t_dec
                    self._graph_captures += decoder.graph_captures - captures
                    self._graph_replays += decoder.graph_replays - replays
                    captures, replays = decoder.graph_captures, decoder.graph_replays
                    for name, old in previous.items():
                        value = getattr(decoder, name)
                        self._step_counts[name] += value - old
                        previous[name] = value
                    self._triton_prefill_calls += decoder.triton_prefill_calls - t_pre
                    self._chunks += decoder.prefill_steps - steps
                    self._partial += decoder.partial_chunks - partial
                    self._interleaved += decoder.interleaved - interleaved
                    self._prefill_tokens += decoder.prefill_tokens - tokens
                    allocated, reused = pool.allocations, pool.reuses
                    p_queries, p_hits = pool.prefix_queries, pool.prefix_hits
                    p_tokens, p_evictions = pool.prefix_cached_tokens, pool.prefix_evictions
                    t_dec, t_pre = decoder.triton_decode_calls, decoder.triton_prefill_calls
                    steps, partial = decoder.prefill_steps, decoder.partial_chunks
                    interleaved, tokens = decoder.interleaved, decoder.prefill_tokens
            completed = []
            for i in sorted(done, reverse=True):
                request = batch.pop(i)
                request.output_ids = decoder.completed_ids.get(i)
                completed.append(request)
                request.result.set_result(done[i])
            self._progress(batch, decoder, completed)
            with self._condition:
                self._active = len(batch)
                if not batch:
                    return
                new = self._take_batch(batch)
                batch.extend(new)

    def _run(self) -> None:
        while True:
            with self._condition:
                if not self._queue and not self._condition.wait_for(lambda: bool(self._queue), timeout=2):
                    self._worker = None
                    return
                batch = self._take_batch([])
                if not batch:
                    continue
                self._dispatching = True
            try:
                self._dispatch(batch)
            finally:
                with self._condition:
                    self._dispatching = False
            del batch

    def _dispatch(self, batch: list[_Pending]) -> None:
        try:
            if self.config.continuous_batching:
                if ContinuousDecoder.supported(batch[0].backend):
                    self._continuous(batch)
                    return
                self._reset_pool()
                with self._condition:
                    self._fallbacks += 1
            outputs = batch[0].backend.generate_online([q.tokens for q in batch], batch[0].limit)
            if len(outputs) != len(batch):
                raise RuntimeError("Incomplete inference batch")
        except Exception as exc:
            with self._condition:
                self._active = 0
                self._failed += 1
            for item in batch:
                item.result.set_exception(exc.with_traceback(None))
        else:
            for item, output in zip(batch, outputs, strict=True):
                item.result.set_result(output)

    @staticmethod
    def _timeout() -> HTTPException:
        return HTTPException(503, "Inference queue timeout", headers={"Retry-After": "1"})

    def wait(self, item: _Pending) -> Generation:
        try:
            return item.result.result(timeout=self.config.queue_timeout_ms / 1000)
        except TimeoutError:
            # A running batch cannot be interrupted without affecting its other requests.
            with self._condition:
                if item.result.cancel():
                    self._expired += 1
                    if item in self._queue:
                        self._queue.remove(item)
                    raise self._timeout() from None
            return item.result.result()


@dataclass
class QueryInference:
    """Accumulate queue waits across bridge, answer and optional fallback passes."""

    scheduler: InferenceScheduler
    queue_ms: float = 0.0
    batch_size: int = 1

    def __call__(self, backend: BaseInferenceBackend, prompt: str, max_new_tokens: int) -> Generation:
        if not isinstance(backend, HuggingFaceLoRABackend):
            return backend.generate(prompt, max_new_tokens)
        item = self.scheduler.submit(backend, prompt, max_new_tokens)
        result = self.scheduler.wait(item)
        self.queue_ms += item.wait_ms
        self.batch_size = item.batch_size
        return result
