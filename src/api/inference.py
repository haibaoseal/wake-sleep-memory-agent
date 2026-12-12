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
from src.wake_engine.agent import BaseInferenceBackend, HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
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


class InferenceScheduler:
    """One GPU worker per service, including across live LoRA version changes."""

    def __init__(self, backend: HuggingFaceLoRABackend, config: APIConfig) -> None:
        if not config.batch_size:
            raise ValueError("Inference scheduler requires a positive batch size")
        self.config = config
        # Offline regression can temporarily change the serving tokenizer's padding side.
        self.tokenizer = deepcopy(backend.tokenizer)
        self._condition = Condition()
        self._queue: deque[_Pending] = deque()
        self._worker: Thread | None = None
        self._inflight = 0
        self._batches = self._scheduled = self._rejected = self._expired = self._failed = 0
        self._wait_ms = 0.0
        self._pages = self._peak_pages = self._allocated = self._reused = 0
        self._chunks = self._partial = self._interleaved = self._prefill_tokens = self._max_prefill = 0
        self._iterations = self._refills = self._active = self._fallbacks = 0

    def admit(self) -> None:
        with self._condition:
            if self._inflight >= self.config.max_inflight:
                self._rejected += 1
                raise HTTPException(429, "Inference capacity exhausted", headers={"Retry-After": "1"})
            self._inflight += 1

    def release(self) -> None:
        with self._condition:
            self._inflight -= 1

    def metrics(self) -> str:
        with self._condition:
            return (
                f"ws_inference_kv_pages_used {self._pages}\n"
                f"ws_inference_kv_pages_peak {self._peak_pages}\n"
                f"ws_inference_kv_allocations_total {self._allocated}\n"
                f"ws_inference_kv_reuses_total {self._reused}\n"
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
                f"ws_inference_queued {len(self._queue)}\n"
                f"ws_inference_batches_total {self._batches}\n"
                f"ws_inference_sequences_total {self._scheduled}\n"
                f"ws_inference_queue_ms_total {self._wait_ms:.3f}\n"
                f"ws_inference_rejected_total {self._rejected}\n"
                f"ws_inference_expired_total {self._expired}\n"
                f"ws_inference_failed_batches_total {self._failed}\n"
            )

    def submit(self, backend: HuggingFaceLoRABackend, prompt: str, limit: int) -> _Pending:
        if self.tokenizer.chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        tokens = self.tokenizer.encode(prompt)
        window = getattr(backend.model.config, "max_position_embeddings", None)
        budget = self.config.batch_token_budget
        if len(tokens) + limit > min(window or budget, budget):
            raise HTTPException(413, "Prompt plus generation exceeds the serving token budget")
        item = _Pending(backend, tokens, limit)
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
                or item.limit != first.limit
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

    def _continuous(self, batch: list[_Pending]) -> None:
        # Keep the list in sync with the decoder. If a step fails the caller
        # releases only the still-live futures, including any new arrivals.
        size = self.config.kv_page_size
        pool = PagePool(self.config.batch_token_budget, size) if size else None
        decoder = ContinuousDecoder(batch[0].backend, pool, self.config.prefill_chunk_tokens)
        try:
            self._drive(batch, decoder)
        finally:
            decoder.close()
            with self._condition:
                self._pages = 0

    def _drive(self, batch: list[_Pending], decoder: ContinuousDecoder) -> None:
        new = batch.copy()
        allocated = reused = steps = partial = interleaved = tokens = 0
        while batch:
            with self._condition:
                self._active = len(batch)
                self._iterations += 1
            done = decoder.step([(q.tokens, q.limit) for q in new])
            pool = decoder.pool
            if pool:
                with self._condition:
                    self._pages = pool.used
                    self._peak_pages = max(self._peak_pages, pool.peak)
                    self._max_prefill = max(self._max_prefill, decoder.max_prefill_width)
                    self._allocated += pool.allocations - allocated
                    self._reused += pool.reuses - reused
                    self._chunks += decoder.prefill_steps - steps
                    self._partial += decoder.partial_chunks - partial
                    self._interleaved += decoder.interleaved - interleaved
                    self._prefill_tokens += decoder.prefill_tokens - tokens
                    allocated, reused, steps = pool.allocations, pool.reuses, decoder.prefill_steps
                    partial, interleaved, tokens = (
                        decoder.partial_chunks,
                        decoder.interleaved,
                        decoder.prefill_tokens,
                    )
            for i in sorted(done, reverse=True):
                batch.pop(i).result.set_result(done[i])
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
            self._dispatch(batch)
            del batch

    def _dispatch(self, batch: list[_Pending]) -> None:
        try:
            if self.config.continuous_batching:
                if ContinuousDecoder.supported(batch[0].backend):
                    self._continuous(batch)
                    return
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
