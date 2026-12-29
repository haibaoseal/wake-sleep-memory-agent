"""Benchmark-only injection of a frozen assistant into the real scheduler."""

from scripts.open_loop_worker import BATCH, BLOCK, POOL, PREFILL, Wake
from src.api.inference import InferenceScheduler
from src.api.remaining import ForecastScheduler, NeighborhoodScheduler, ProfileScheduler, QualityScheduler
from src.config import APIConfig
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.horizon import Horizon
from src.wake_engine.neural_draft import NeuralDraft
from src.wake_engine.packed_generation import PackedModel


class IsolatedWake(Wake):
    def __init__(self, model, draft, arm, *, natural=False):
        compact = arm in ("compact", "order", "risk", "both")
        consistent = compact or arm in ("pinned", "guarded")
        if consistent:
            from src.wake_engine.reliable import pin_reductions

            pin_reductions()
        self.drafts = self.controller = self.assistant = None
        self.backend = HuggingFaceLoRABackend(model, load_in_4bit=False, temperature=0.0)
        cfg = self.backend.model.generation_config
        if not natural:
            cfg.eos_token_id = []
        elif set(cfg.eos_token_id) != {151643, 151645}:
            raise ValueError("Unexpected EOS")
        cfg.repetition_penalty = 1.0
        if not ContinuousDecoder.supported(self.backend) or not PackedModel.supports(self.backend.model):
            raise RuntimeError("Need unmodified local BF16 Qwen2 on GPU")
        minute = consistent or arm in ("precise", "predict", "profile")
        if arm != "direct":
            aux = HuggingFaceLoRABackend(draft, load_in_4bit=False, temperature=0.0)
            if aux.tokenizer.get_vocab() != self.backend.tokenizer.get_vocab():
                raise ValueError("Token ID mismatch")
            if consistent:
                from src.wake_engine.packed_generation import pack_frozen_worker

                self.shared_bytes = pack_frozen_worker(self.backend.model) + pack_frozen_worker(aux.model)
                print(f"Frozen projection bytes reused {self.shared_bytes}", flush=True)
            self.assistant = NeuralDraft(
                aux.model,
                Horizon(fixed=minute or arm in ("fixed2", "staged"), detect=arm == "device"),
                staged=minute or arm == "staged",
                precise_head=minute,
                stable=consistent,
                guard=arm in ("guarded", "risk", "both"),
                compact=compact,
            )
        settings = APIConfig(
            continuous_batching=True,
            kv_page_size=BLOCK,
            batch_size=BATCH,
            batch_token_budget=POOL,
            batch_wait_ms=0,
            max_inflight=128,
            prefix_caching=False,
            isolated_graphs=True,
            prefill_chunk_tokens=PREFILL,
            mixed_output_limits=True,
            decode_cuda_graphs=True,
            generation_path="adaptive",
            paged_attention_backend="triton",
            queue_timeout_ms=120000,
        )
        scheduler = {
            "predict": ForecastScheduler,
            "profile": ProfileScheduler,
            "guarded": QualityScheduler,
            "both": NeighborhoodScheduler,
            "order": NeighborhoodScheduler,
        }.get(arm, InferenceScheduler)
        self.queue = scheduler(self.backend, settings, assistant=self.assistant)

    def stats(self):
        values = super().stats()
        if self.assistant:
            if self.assistant.guard:
                for k in (
                    "checked_positions",
                    "close_positions",
                    "reranked",
                    "cycle_breaks",
                    "discarded_suffix",
                ):
                    values[k] = self.assistant.risks[k]
                if self.assistant.compact:
                    values["fast_positions"] = self.assistant.risks["fast_positions"]
            if isinstance(self.queue, QualityScheduler):
                for k in ("weighted_scores", "proxy_misses"):
                    values[k] = self.queue.observations[k]
            values.update(self.assistant.policy.stats())
            for key in ("staged_calls", "staged_tokens", "staged_captures"):
                values[key] = self.assistant.policy.counts[key]
        if isinstance(self.queue, ForecastScheduler):
            if isinstance(self.queue, ProfileScheduler):
                values["rolling_abs"] = self.queue.observations["rolling_abs"]
            for k in (
                "est_n",
                "est_abs",
                "cap_abs",
                "live_n",
                "live_abs",
                "live_cap_abs",
                "moves",
                "crossings",
            ):
                values[k] = self.queue.observations[k]
        return values

    async def reset(self):
        await super().reset()
        if isinstance(self.queue, ForecastScheduler):
            self.queue.reset_forecast()
        if self.queue.snapshot()["cached_pages"]:
            raise RuntimeError("Unexpected KV prefix reuse")
        if self.assistant:
            self.assistant.policy.reset()
            self.assistant.risks.clear()
