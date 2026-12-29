"""Greedy Qwen2 decoding with dense or paged KV storage per worker."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from src.wake_engine.adaptive_draft import AdaptiveDraft, SpareDraft
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.draft import DraftIndex
from src.wake_engine.neural_draft import NeuralDraft
from src.wake_engine.packed_generation import PackedModel, plan
from src.wake_engine.paged_kv import BlockTable, PagedStep, PagePool
from src.wake_engine.reliable import OutputGuard
from src.wake_engine.triton_paged_attn import register_triton_paged_attention, triton_available


@dataclass
class _Sequence:
    prompt: list[int]
    limit: int
    output: list[int] = field(default_factory=list)
    logprob: float = 0.0
    ttft_ms: float = 0.0
    started: float = field(default_factory=time.perf_counter)
    table: BlockTable = field(default_factory=BlockTable)
    deferred: bool = False
    transitions: dict[tuple[int, ...], int] | None = None
    indexed: int = 0
    draft_upto: int = 0
    guard: OutputGuard = field(default_factory=OutputGuard)

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.output)


def _compact(groups: list[tuple[Any, list[int], int]], width: int) -> Any:
    """Keep surviving rows, aligning each layer's newest KV at the right edge."""
    import torch
    from transformers import DynamicCache

    parts = []
    for cache, keep, count in groups:
        if not keep:
            continue
        if len(keep) != count:
            index = torch.tensor(keep, device=cache[0][0].device)
            cache.batch_select_indices(index)
        parts.append(cache)
    if not parts:
        return None
    if len(parts) == 1 and parts[0].get_seq_length() == width:
        return parts[0]

    merged = DynamicCache()
    for layer in range(len(parts[0])):
        tensors = []
        for kind in (0, 1):
            rows = []
            for part in parts:
                t = part[layer][kind]
                if t.size(-2) < width:
                    t = torch.nn.functional.pad(t, (0, 0, width - t.size(-2), 0))
                rows.append(t[..., -width:, :])
            tensors.append(torch.cat(rows, dim=0) if len(rows) > 1 else rows[0])
        merged.update(tensors[0], tensors[1], layer)
    return merged


class ContinuousDecoder:
    """One iteration advances every live row and prefills only new arrivals."""

    def __init__(
        self,
        backend: HuggingFaceLoRABackend,
        pool: PagePool | None = None,
        prefill_budget: int = 0,
        paged_attention_backend: str = "auto",
        decode_cuda_graphs: bool = False,
        generation_path: str = "standard",
        batch_size: int = 8,
        drafts: DraftIndex | None = None,
        assistant: NeuralDraft | None = None,
    ) -> None:
        self.assistant = assistant
        self.drafts = drafts
        self.controller = drafts if isinstance(drafts, AdaptiveDraft) else None
        self.generation_path = generation_path
        self.batch_size = batch_size
        self.host_reads = self.forwards = self.joint_forwards = self.extra_steps = 0
        self.waiting_prefixes = self.discarded = 0
        self.decode_cuda_graphs = decode_cuda_graphs
        self.graph_captures = self.graph_replays = 0
        self.pool = pool
        self.prefill_budget = prefill_budget
        self.paged_attention_backend = paged_attention_backend
        self.prefill_steps = self.partial_chunks = self.interleaved = self.prefill_tokens = 0
        self.triton_decode_calls = self.triton_prefill_calls = 0
        self.max_prefill_width = 0
        self.backend = backend
        self.rows: list[_Sequence] = []
        self.completed_ids: dict[int, tuple[int, ...]] = {}
        self.cache: Any = None
        cfg = backend.model.generation_config
        eos = cfg.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad = backend.tokenizer.pad_token_id
        self.penalty = cfg.repetition_penalty or 1.0

    def _should_use_triton(self) -> bool:
        if self.paged_attention_backend == "gather":
            return False
        if self.backend.model.device.type != "cuda":
            if self.paged_attention_backend == "triton":
                raise RuntimeError("paged_attention_backend='triton' requires a CUDA device")
            return False
        if not triton_available():
            if self.paged_attention_backend == "triton":
                raise RuntimeError(
                    "paged_attention_backend='triton' requested, but OpenAI Triton is unavailable"
                )
            return False
        return True

    @staticmethod
    def supported(backend: HuggingFaceLoRABackend) -> bool:
        # A manually driven forward loop cannot safely approximate arbitrary
        # generate() processors, sampling, or mutations of a shared PEFT slot.
        import transformers

        cfg = backend.model.generation_config
        return (
            backend.model.config.model_type == "qwen2"
            and transformers.__version__.startswith("4.49.")
            and not backend._peft_loaded
            and backend._shared_holder is None
            and backend.temperature == 0
            and backend.tokenizer.pad_token_id is not None
            and cfg.num_beams == 1
            and not cfg.no_repeat_ngram_size
            and not cfg.bad_words_ids
            and not cfg.min_length
            and not cfg.min_new_tokens
            and not cfg.forced_eos_token_id
            and not cfg.forced_bos_token_id
        )

    def _forward(self, rows: list[_Sequence], cache: Any) -> tuple[Any, Any]:
        import torch
        from transformers import DynamicCache

        model = self.backend.model
        width = max(r.length for r in rows)
        lengths = torch.tensor([r.length for r in rows], device=model.device)
        mask = torch.arange(width, device=model.device)[None, :] >= width - lengths[:, None]
        if cache is None:
            cache = DynamicCache()
            ids = [[self.pad] * (width - r.length) + r.prompt for r in rows]
            positions = mask.long().cumsum(-1).sub_(1).masked_fill_(~mask, 1)
        else:
            ids = [[r.output[-1]] for r in rows]
            positions = lengths[:, None] - 1
        output = model(
            input_ids=torch.tensor(ids, device=model.device),
            attention_mask=mask.long(),
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        return output.logits[:, -1].float(), output.past_key_values

    def step(self, arrivals: list[tuple[list[int], int]]) -> dict[int, tuple[str, float, float]]:
        import torch

        self.completed_ids.clear()
        try:
            with self.backend._model_lock, torch.inference_mode():
                device = self.backend.model.device
                if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < 1536 * 1024**2:
                    raise MemoryError("Insufficient GPU headroom for continuous inference")
                if self.pool is not None:
                    return self._paged_advance(arrivals, self.pool)
                return self._advance(arrivals)
        except torch.cuda.OutOfMemoryError:
            pass
        self.close(drop_pool=True)
        torch.cuda.empty_cache()
        raise MemoryError("CUDA allocation failed in continuous decoding")

    def _advance(self, arrivals: list[tuple[list[int], int]]) -> dict[int, tuple[str, float, float]]:
        import torch

        new = [_Sequence(prompt, limit) for prompt, limit in arrivals]
        logits, groups = [], []
        rows = self.rows + new
        for group, cache in ((self.rows, self.cache), (new, None)):
            if group:
                scores, kv = self._forward(group, cache)
                logits.append(scores)
                groups.append((kv, len(group)))
        scores = torch.cat(logits) if len(logits) > 1 else logits[0]
        finished = self._sample(rows, scores)
        self.rows = [row for i, row in enumerate(rows) if i not in finished]
        # The output token from this step enters KV on the next iteration.
        width = max((row.length - 1 for row in self.rows), default=0)
        offset = 0
        parts = []
        for kv, count in groups:
            keep = [j for j in range(count) if offset + j not in finished]
            parts.append((kv, keep, count))
            offset += count
        self.cache = _compact(parts, width)
        return finished

    def _sample(self, rows: list[_Sequence], scores: Any) -> dict[int, tuple[str, float, float]]:
        import torch
        from transformers import RepetitionPenaltyLogitsProcessor

        if self.penalty != 1.0:
            width = max(r.length for r in rows)
            history = [[self.pad] * (width - r.length) + r.prompt + r.output for r in rows]
            ids = torch.tensor(history, device=scores.device)
            scores = RepetitionPenaltyLogitsProcessor(self.penalty)(ids, scores)
        tokens = scores.argmax(dim=1, keepdim=True)
        logprobs = scores.log_softmax(dim=1).gather(1, tokens)
        chosen = torch.cat((tokens.float(), logprobs), dim=1).tolist()
        self.host_reads += 1
        return self._consume(rows, chosen)

    def _consume(self, rows: list[_Sequence], chosen: list[Any]) -> dict[int, tuple[str, float, float]]:
        now = time.perf_counter()

        finished = {}
        for i, (row, (token, lp)) in enumerate(zip(rows, chosen, strict=True)):
            if not row.output:
                row.ttft_ms = (now - row.started) * 1000
            if int(token) not in self.eos:
                row.output.append(int(token))
                row.logprob += lp
                if len(row.output) < row.limit:
                    continue
            text = self.backend.tokenizer.decode(row.output, skip_special_tokens=True).strip()
            self.completed_ids[i] = tuple(row.output)
            score = math.exp(row.logprob / len(row.output)) if row.output else 0.35
            if not text or text.lower() in {"unknown", "n/a"}:
                score = 0.25
            finished[i] = (text, round(score, 4), row.ttft_ms)

        return finished

    def close(self, drop_pool: bool = True) -> None:
        if self.pool is not None:
            for row in self.rows:
                self.pool.release(row.table)
            if drop_pool:
                self.pool.clear_cache()
                self.pool.graphs.clear()
                self.pool.packed_model = None
                self.pool.storage = None
        self.cache = None
        self.rows.clear()

    def _run_paged_forward(self, model: Any, view: PagedStep, need_logits: bool) -> Any:
        self.forwards += 1
        if self.decode_cuda_graphs and need_logits and view.use_triton and view.past:
            replay = view.pool.graphs.run(model, view, self._eager_forward)
            if replay is not None:
                scores, captured = replay
                self.graph_captures += int(captured)
                self.graph_replays += 1
                return scores
        return self._eager_forward(model, view, need_logits)

    def _eager_forward(self, model: Any, view: PagedStep, need_logits: bool) -> Any:
        kwargs: dict[str, Any] = dict(
            input_ids=view.input_ids,
            attention_mask=view.mask,
            position_ids=view.position_ids,
            past_key_values=view,
            use_cache=True,
            return_dict=True,
        )
        if not view.use_triton:
            if not need_logits:
                model.model(**kwargs)
                return None
            return model(**kwargs, logits_to_keep=1).logits[:, -1].float()

        attn_name = register_triton_paged_attention()
        prev_impl = model.config._attn_implementation
        model.config._attn_implementation = attn_name
        kwargs["paged_step"] = view
        try:
            if not need_logits:
                model.model(**kwargs)
                return None
            return model(**kwargs, logits_to_keep=1).logits[:, -1].float()
        finally:
            model.config._attn_implementation = prev_impl

    def _verify_drafts(
        self,
        pool: PagePool,
        runner: PackedModel,
        drafts: DraftIndex,
        guesses: list[list[int]],
        prompt_chunks: dict[int, list[int]] | None = None,
    ) -> dict[int, tuple[str, float, float]]:
        """Consume up to the first mismatch. Private drafts exclude EOS by construction."""
        prompts = prompt_chunks or {}
        chunks = [
            prompts[i] if i in prompts else [r.output[-1], *g]
            for i, (r, g) in enumerate(zip(self.rows, guesses, strict=True))
        ]
        if prompts and (not isinstance(drafts, SpareDraft) or self.eos or self.penalty != 1):
            raise ValueError("Joint verification is restricted to synthetic greedy trials")
        positions = sum(map(len, chunks))
        start = time.perf_counter_ns()
        histories = None
        if self.penalty != 1:
            histories = [
                r.prompt + r.output + guess[:j]
                for r, guess in zip(self.rows, guesses, strict=True)
                for j in range(1 + len(guess))
            ]
        scores, captured = runner.verify(plan(pool, self.rows, chunks, False), positions, histories)
        if prompts and isinstance(drafts, SpareDraft):
            drafts.counts["spare_calls"] += 1
            drafts.counts["spare_us"] += (time.perf_counter_ns() - start) // 1000
        elif self.controller is not None:
            self.controller.update_clock(
                positions, 1, (time.perf_counter_ns() - start) // 1000, bool(captured)
            )
        self.forwards += 1
        self.host_reads += 1
        self.graph_replays += 1
        self.graph_captures += captured
        self.triton_prefill_calls += self.backend.model.config.num_hidden_layers
        drafts.calls += 1
        finished = {}
        ids = {}
        offset = 0
        for i, (row, guess) in enumerate(zip(self.rows, guesses, strict=True)):
            if i in prompts:
                offset += len(chunks[i])
                if pool.prefix_caching:
                    pool.commit_prefix_pages(row.table, row.prompt)
                if row.table.length < len(row.prompt):
                    self.partial_chunks += 1
                    continue
                done = self._consume([row], [scores[offset - 1]])
                if done:
                    finished[i] = done[0]
                    ids[i] = self.completed_ids[0]
                continue
            width = len(guess) + 1
            picks = scores[offset : offset + width]
            offset += width
            take = drafts.confirmed(guess, picks)
            if prompts and isinstance(drafts, SpareDraft):
                drafts.counts["spare_accepted"] += take - 1
            if self.controller is not None:
                self.controller.learn(i, guess, take)
            pool.trim_uncommitted(row.table, row.table.length - width + take)
            for pick in picks[:take]:
                done = self._consume([row], [pick])
                drafts.observe(row.output)
                if done:
                    finished[i] = done[0]
                    ids[i] = self.completed_ids[0]
                    break
        self.completed_ids = ids
        for i in sorted(finished, reverse=True):
            pool.release(self.rows.pop(i).table)
        return finished

    def _assisted(
        self, pool: PagePool, runner: PackedModel, assistant: NeuralDraft, depth: int
    ) -> dict[int, tuple[str, float, float]]:
        winners, cold = assistant.run(self.rows, pool, runner, depth)
        self.graph_captures += cold
        self.graph_replays += 1
        self.forwards += 1
        self.host_reads += 1
        self.triton_prefill_calls += self.backend.model.config.num_hidden_layers
        finished = {}
        ids = {}
        for i, (row, picks) in enumerate(zip(self.rows, winners, strict=True)):
            for j, pick in enumerate(picks):
                changed = False
                if assistant.guard:
                    pick, changed = row.guard.decide(row.output, pick, self.eos, assistant.risks)
                    if changed:
                        end = row.table.length - (len(picks) - 1 - j)
                        pool.trim_uncommitted(row.table, end)
                        row.draft_upto = min(row.draft_upto, end)
                        assistant.risks["discarded_suffix"] += len(picks) - 1 - j
                done = self._consume([row], [pick])
                if done:
                    finished[i] = done[0]
                    ids[i] = self.completed_ids[0]
                    break
                if changed:
                    break
        self.completed_ids = ids
        for i in sorted(finished, reverse=True):
            pool.release(self.rows.pop(i).table)
        return finished

    def _packed_advance(self, pool: PagePool, runner: PackedModel) -> dict[int, tuple[str, float, float]]:
        """Use one token budget, including decode work. Never reorder the FIFO."""
        active = [i for i, r in enumerate(self.rows) if r.output]
        pending = [i for i, r in enumerate(self.rows) if not r.output]
        adaptive = self.generation_path == "adaptive"
        drafts = self.drafts
        if self.assistant is not None:
            if not adaptive or drafts is not None or self.penalty != 1:
                raise ValueError("Neural benchmark requires isolated greedy generation")
            self.assistant.reserve(pool, runner)
            self.assistant.configure_stops(self.eos)
            if active and not pending:
                horizon = self.assistant.depth(self.rows, self.prefill_budget, pool)
                if horizon:
                    return self._assisted(pool, runner, self.assistant, horizon)
        if drafts is not None:
            private = self.controller is not None and self.controller.private
            if not adaptive or (not private and (self.eos or self.penalty != 1)):
                raise ValueError("Draft experiments require fixed-length greedy generation")
            if active and not pending:
                guesses = (
                    self.controller.select(self.rows, self.prefill_budget)
                    if self.controller is not None
                    else [drafts.propose(r.output, r.limit - len(r.output)) for r in self.rows]
                )
                count = sum(map(len, guesses))
                if count and count + len(active) <= self.prefill_budget:
                    return self._verify_drafts(pool, runner, drafts, guesses)
        if adaptive and pending and pool.prefix_caching:
            # Wait at most one turn behind a cold row with the same first
            # 128 tokens. Only committed complete KV pages may be reused.
            leaders = set()
            selected = []
            for i in pending:
                row = self.rows[i]
                if row.deferred:
                    row.deferred = False
                    pool.match_prefix(row.table, row.prompt)
                elif row.table.length == 0 and len(row.prompt) >= 128:
                    prefix = tuple(row.prompt[:128])
                    if prefix in leaders:
                        row.deferred = True
                        self.waiting_prefixes += 1
                        continue
                    leaders.add(prefix)
                selected.append(i)
            pending = selected
        chunks = {i: [self.rows[i].output[-1]] for i in active}
        budget = self.prefill_budget - len(active)
        if adaptive and active:
            budget = min(budget, 256)
        if pending:
            # Reuse the budget saved by earlier short rows. Each waiting
            # row gets at least one token under the validated configuration.
            for j, i in enumerate(pending):
                row = self.rows[i]
                start = row.table.length
                take = budget // (len(pending) - j)
                chunks[i] = row.prompt[start : start + take]
                budget -= len(chunks[i])
            used = sum(len(chunks[i]) for i in pending)
            self.prefill_steps += 1
            self.prefill_tokens += used
            self.max_prefill_width = max(self.max_prefill_width, used)
            self.interleaved += int(bool(active))

        depth = 1
        if active and not pending and self.generation_path != "packed":
            # Never delay a known length boundary. Process an EOS immediately
            # on readback and discard later private, uncommitted positions.
            cap = self.controller.window if self.controller is not None else 4
            if adaptive and len(active) < self.batch_size:
                cap = 2 if len(active) == 1 else 1
            depth = min(cap, min(r.limit - len(r.output) for r in self.rows))
        joint = bool(active and pending and self.generation_path in ("joint", "adaptive"))
        self.joint_forwards += int(joint)
        if joint and isinstance(drafts, SpareDraft) and len(chunks) == len(self.rows):
            occupied = sum(map(len, chunks.values()))
            slots = min(((occupied + 15) // 16) * 16, 64, self.prefill_budget) - occupied
            if slots > 0:
                proposals = drafts.spare(self.rows, slots)
                if any(proposals):
                    return self._verify_drafts(
                        pool, runner, drafts, proposals, {i: chunks[i] for i in pending}
                    )
        groups = [active + pending] if joint else [active, pending]
        finished: dict[int, tuple[str, float, float]] = {}
        ids: dict[int, tuple[int, ...]] = {}
        for indices in groups:
            if not indices:
                continue
            decode = not joint and indices is active
            if self.assistant is not None and self.assistant.stable:
                # Use the same tiled attention reduction even at a one-token boundary.
                depth = 1
                decode = False
            rows = [self.rows[i] for i in indices]
            tick = time.perf_counter_ns() if self.controller is not None or self.assistant is not None else 0
            packets = [
                plan(
                    pool,
                    rows,
                    [chunks[i] for i in indices],
                    decode,
                    compact=self.assistant is not None and self.assistant.compact,
                )
            ]
            if self.assistant is not None:
                self.assistant.stage_backlog(rows, pool, self.prefill_budget)
            for _ in range(1, depth):
                # IDs are overwritten by the previous GPU winner before replay.
                packets.append(plan(pool, rows, [[0] for _ in rows], True))
            sampled, captures = runner.execute(packets, rows, self.pad)
            if decode and self.assistant is not None:
                self.assistant.policy.clock(0, (time.perf_counter_ns() - tick) // 1000, depth, bool(captures))
            if decode and self.controller is not None:
                self.controller.update_clock(
                    0, depth, (time.perf_counter_ns() - tick) // 1000, bool(captures)
                )
            self.graph_captures += captures
            self.graph_replays += depth
            self.forwards += depth
            self.extra_steps += depth - 1
            self.host_reads += 1
            layers = self.backend.model.config.num_hidden_layers
            if decode:
                self.triton_decode_calls += layers * depth
            else:
                self.triton_prefill_calls += layers
                if pool.prefix_caching:
                    for i in indices:
                        if i in pending:
                            r = self.rows[i]
                            pool.commit_prefix_pages(r.table, r.prompt)
            ready = [j for j, r in enumerate(rows) if r.table.length >= len(r.prompt)]
            self.partial_chunks += len(rows) - len(ready)
            for step, picks in enumerate(sampled):
                live = [j for j in ready if indices[j] not in finished]
                self.completed_ids.clear()
                if self.assistant is not None and self.assistant.guard:
                    for j in live:
                        picks[j], _ = rows[j].guard.decide(
                            rows[j].output, picks[j], self.eos, self.assistant.risks
                        )
                done = self._consume([rows[j] for j in live], [picks[j] for j in live])
                if drafts is not None:
                    for j in live:
                        drafts.observe(rows[j].output)
                for local, result in done.items():
                    idx = indices[live[local]]
                    finished[idx] = result
                    ids[idx] = self.completed_ids[local]
                    self.discarded += depth - step - 1
        self.completed_ids = ids
        for i in sorted(finished, reverse=True):
            pool.release(self.rows.pop(i).table)
        return finished

    def _paged_advance(
        self, arrivals: list[tuple[list[int], int]], pool: PagePool
    ) -> dict[int, tuple[str, float, float]]:
        import torch

        pool.allocate(self.backend.model)
        for prompt, limit in arrivals:
            seq = _Sequence(prompt, limit)
            if pool.prefix_caching:
                pool.match_prefix(seq.table, seq.prompt)
            self.rows.append(seq)

        use_triton = self._should_use_triton()
        if self.generation_path != "standard" and use_triton and self.decode_cuda_graphs:
            model = self.backend.model
            if pool.packed_model is None and PackedModel.supports(model):
                pool.packed_model = PackedModel(
                    model,
                    pool.storage,
                    self.penalty,
                    precise_head=self.assistant is not None and self.assistant.precise_head,
                    guard=self.assistant is not None and self.assistant.guard,
                )
            if pool.packed_model is not None:
                return self._packed_advance(pool, pool.packed_model)
        decode = [i for i, row in enumerate(self.rows) if row.output]
        pending = [i for i, row in enumerate(self.rows) if not row.output]
        # Bound *padded* prefill work across the whole iteration. Oldest rows
        # progress first even when the budget is smaller than the batch size.
        if self.prefill_budget:
            pending = pending[: self.prefill_budget]
        ready: list[int] = []
        logits = []
        for indices, is_prefill in ((decode, False), (pending, True)):
            if not indices:
                continue
            group = [self.rows[i] for i in indices]
            if is_prefill:
                span = (self.prefill_budget // len(group)) if self.prefill_budget else None
                chunks = [r.prompt[r.table.length : r.table.length + span if span else None] for r in group]
                self.prefill_steps += 1
                self.prefill_tokens += sum(map(len, chunks))
                self.interleaved += int(bool(decode))
                self.max_prefill_width = max(self.max_prefill_width, len(group) * max(map(len, chunks)))
            else:
                chunks = [[r.output[-1]] for r in group]
            view = PagedStep(
                pool,
                [r.table for r in group],
                chunks,
                self.pad,
                use_triton=use_triton,
                pack_metadata=self.decode_cuda_graphs,
            )
            complete = [j for j, r in enumerate(group) if r.table.length >= len(r.prompt)]
            self.partial_chunks += len(group) - len(complete)
            scores = self._run_paged_forward(self.backend.model, view, need_logits=bool(complete))
            self.triton_decode_calls += view.triton_decode_calls
            self.triton_prefill_calls += view.triton_prefill_calls
            if is_prefill and pool.prefix_caching:
                for row in group:
                    pool.commit_prefix_pages(row.table, row.prompt)
            if not complete:
                continue
            if len(complete) < len(group):
                scores = scores.index_select(0, torch.tensor(complete, device=scores.device))
            logits.append(scores)
            ready.extend(indices[j] for j in complete)

        if not ready:
            return {}
        scores = torch.cat(logits) if len(logits) > 1 else logits[0]
        sampled = self._sample([self.rows[i] for i in ready], scores)
        self.completed_ids = {ready[i]: ids for i, ids in self.completed_ids.items()}
        finished = {ready[i]: result for i, result in sampled.items()}
        for i in sorted(finished, reverse=True):
            pool.release(self.rows.pop(i).table)
        return finished
