"""Online Wake Engine: inference with gated episodic memory and hot-swappable LoRA."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from copy import copy, deepcopy
from functools import partial
from pathlib import Path
from threading import RLock
from typing import Any, Callable

from src.config import AppConfig
from src.eval_gate.mab_adapter import AgentResponse, BaseMemoryAgent, count_tokens_fast
from src.inference_timing import FirstGeneratedToken, stream_completion
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.gating import RetrievalGate
from src.memory_store.schema import RetrievedMemory
from src.wake_engine.trajectory_logger import TrajectoryLogger

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inference Backends with Multi-LoRA Hot-Swap Support
# ---------------------------------------------------------------------------

class BaseInferenceBackend(ABC):
    """Abstract LLM inference backend supporting LoRA hot-swapping."""

    active_lora_version: str = "base"
    active_adapter_path: str | None = None

    def get_loaded_adapter_info(self) -> dict[str, Any]:
        """Inspect the adapter actually loaded in the inference backend (independent of registry)."""
        return {
            "active_lora_version": self.active_lora_version,
            "active_adapter_path": self.active_adapter_path,
        }

    def for_evaluation(self) -> BaseInferenceBackend:
        """Create an independent adapter target before evaluating a candidate."""
        raise NotImplementedError("This backend does not support isolated adapter evaluation")

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> tuple[str, float, float]:
        """Return (generated_text, confidence_0_to_1, ttft_ms)."""

    @abstractmethod
    def hot_swap_lora(
        self,
        version: str,
        adapter_path: str | Path | None = None,
        learned_knowledge: dict[str, str] | None = None,
    ) -> None:
        """Atomically mount a newly promoted LoRA adapter."""


class MockLoRABackend(BaseInferenceBackend):
    """Deterministic local backend simulating base + hot-swappable LoRA weights.

    - Context-first priority: if an `[ACTIVE]` or `[FALLBACK-CONSOLIDATED]` memory
      in the prompt answers the query, it overrides stale parametric weights (CLS rule).
    - Parametric recall: if no context is injected (because memories are consolidated
      and gated out), checks the mounted LoRA weights.
    - Returns low confidence (0.25) when neither context nor LoRA has an answer,
      allowing `WakeSleepMemoryAgent` to trigger Pass-2 consolidated fallback.
    """

    _FACT_LINE_RE = re.compile(
        r"^(?:\[(?:ACTIVE|FALLBACK-CONSOLIDATED)\]\s*)?(?:(\d+)\.\s*)?(.+?)\s+is\s+(?:hosted\s+in\s+)?(?:now\s+)?(.+?)\.?\s*$",
        re.IGNORECASE,
    )
    _ICL_PAIR_RE = re.compile(r"Context:\s*(.+?)\s*\n\s*label:\s*(\S+)", re.IGNORECASE)

    def __init__(self) -> None:
        self.active_lora_version = "base"
        self.active_adapter_path: str | None = None
        self._lora_weights: dict[str, str] = {}
        self._adapter_history: list[str] = ["base"]

    def get_loaded_adapter_info(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "active_lora_version": self.active_lora_version,
            "active_adapter_path": self.active_adapter_path,
            "parametric_keys": sorted(self._lora_weights.keys()),
            "adapter_history": list(self._adapter_history),
        }

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        stop = {
            "the", "of", "for", "is", "a", "an", "in", "on", "to", "what", "who",
            "where", "based", "provided", "knowledge", "pool", "archival", "memory",
            "context", "now", "answer", "question", "active", "fallback", "consolidated",
        }
        return set(re.findall(r"[a-z0-9\-]+", text.lower())) - stop

    def hot_swap_lora(
        self,
        version: str,
        adapter_path: str | Path | None = None,
        learned_knowledge: dict[str, str] | None = None,
    ) -> None:
        loaded_from_manifest: dict[str, str] | None = None
        if adapter_path is not None:
            p = Path(adapter_path)
            if not p.exists():
                raise FileNotFoundError(f"Mock adapter path does not exist: {adapter_path}")
            manifest_file = p / "adapter_manifest.json"
            if manifest_file.exists():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                raw_lk = manifest.get("learned_knowledge")
                if isinstance(raw_lk, dict):
                    loaded_from_manifest = {
                        str(k).strip().lower(): str(v).strip() for k, v in raw_lk.items()
                    }
        self.active_lora_version = version
        self.active_adapter_path = str(adapter_path) if adapter_path is not None else None
        if learned_knowledge is not None:
            for k, v in learned_knowledge.items():
                self._lora_weights[k.strip().lower()] = v.strip()
        elif loaded_from_manifest is not None:
            # Switching/rolling back to a persisted adapter replaces active mock weights
            self._lora_weights = dict(loaded_from_manifest)
        self._adapter_history.append(version)
        logger.info(
            "Hot-swapped MockLoRA -> %s (%d parametric entries)",
            version,
            len(self._lora_weights),
        )

    def for_evaluation(self) -> MockLoRABackend:
        return deepcopy(self)

    def reset_lora(self) -> None:
        self.active_lora_version = "base"
        self._lora_weights.clear()
        self._adapter_history = ["base"]

    def get_parametric_knowledge(self) -> dict[str, str]:
        return dict(self._lora_weights)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> tuple[str, float, float]:
        prompt_tokens = count_tokens_fast(prompt)
        ttft_ms = 12.0 + 0.08 * prompt_tokens

        # Extract question
        q_match = re.search(
            r"Now Answer the Question:.*?(?:Knowledge Pool,|Archival Memory,)\s*(.+?)\s*Answer:",
            prompt,
            re.IGNORECASE | re.DOTALL,
        )
        if q_match:
            question = q_match.group(1).strip()
        else:
            icl_q = re.search(
                r"(?:Question:)?\s*Context:\s*(.+?)\s*label:\s*$",
                prompt,
                re.IGNORECASE | re.DOTALL,
            )
            if icl_q:
                ans, conf = self._answer_icl(prompt, icl_q.group(1).strip())
                return ans, conf, ttft_ms
            question = prompt[-240:]

        q_tokens = self._tokenize(question)

        # 1) Prefer episodic context lines present in prompt (online override beats old LoRA!)
        best_overlap = 0
        best_serial = -1
        best_ans = ""
        for line in prompt.splitlines():
            if not (line.startswith("[ACTIVE]") or line.startswith("[FALLBACK-CONSOLIDATED]")):
                continue
            m = self._FACT_LINE_RE.match(line)
            if not m:
                continue
            serial = int(m.group(1)) if m.group(1) else 0
            subj = m.group(2).strip()
            obj = m.group(3).strip().rstrip(".")
            ov = len(q_tokens & self._tokenize(subj))
            if ov >= 2 and (ov > best_overlap or (ov == best_overlap and serial > best_serial)):
                best_overlap = ov
                best_serial = serial
                best_ans = obj

        if best_ans:
            return best_ans, 0.95, ttft_ms

        # 2) Parametric LoRA recall (zero episodic context tokens needed!)
        best_param_ov = 0
        best_param_ans = ""
        for ekey, val in self._lora_weights.items():
            if ekey.startswith("icl:"):
                continue
            ov = len(q_tokens & self._tokenize(ekey))
            if ov > best_param_ov:
                best_param_ov = ov
                best_param_ans = val

        if best_param_ov >= 2:
            return best_param_ans, 0.90, ttft_ms

        return "Unknown", 0.25, ttft_ms

    def _answer_icl(self, prompt: str, question: str) -> tuple[str, float]:
        q_tokens = self._tokenize(question)
        best_score = 0
        best_label = ""
        for ctx, lbl in self._ICL_PAIR_RE.findall(prompt):
            if ctx.strip() == question.strip():
                continue
            score = len(q_tokens & self._tokenize(ctx))
            if score > best_score:
                best_score = score
                best_label = lbl.strip()
        if best_score > 0:
            return best_label, 0.92

        # Check consolidated ICL LoRA weights
        for ekey, lbl in self._lora_weights.items():
            if not ekey.startswith("icl:"):
                continue
            score = len(q_tokens & self._tokenize(ekey[4:]))
            if score > best_score:
                best_score = score
                best_label = lbl
        if best_score > 0:
            return best_label, 0.88
        return "0", 0.30


class OpenAIVLLMBackend(BaseInferenceBackend):
    """OpenAI-compatible / vLLM backend supporting dynamic LoRA routing by model name."""

    def __init__(
        self,
        base_model: str,
        api_base_url: str = "http://localhost:8000/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
    ) -> None:
        from openai import OpenAI

        self.base_model = base_model
        self.current_model_name = base_model
        self.active_lora_version = "base"
        self.temperature = temperature
        self.client = OpenAI(
            api_key=os.environ.get(api_key_env, "EMPTY"),
            base_url=api_base_url,
        )

    def for_evaluation(self) -> OpenAIVLLMBackend:
        # Requests carry their model name. Only the HTTP client is shared.
        return copy(self)

    def hot_swap_lora(
        self,
        version: str,
        adapter_path: str | Path | None = None,
        learned_knowledge: dict[str, str] | None = None,
    ) -> None:
        self.active_lora_version = version
        # vLLM serves LoRA adapters under their registered adapter name
        self.current_model_name = version if version != "base" else self.base_model

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> tuple[str, float, float]:
        text, ttft_ms = stream_completion(
            self.client, self.current_model_name, prompt, max_new_tokens, self.temperature
        )
        conf = 0.35 if (not text or text.lower() in {"unknown", "n/a"}) else 0.90
        return text, conf, ttft_ms


class HuggingFaceLoRABackend(BaseInferenceBackend):
    """Local HuggingFace + PEFT backend with 4-bit QLoRA and adapter hot-swapping.

    On single-GPU 4-bit QLoRA (`load_in_4bit=True` with CUDA available), shadow
    evaluation shares the resident 4-bit base weights in VRAM via a locked
    multi-adapter `PeftModel` slot instead of loading a second base model copy
    (preventing OOM on 12GB GPUs while keeping live routing strictly isolated).
    """

    def __init__(
        self,
        base_model_name_or_path: str,
        load_in_4bit: bool = True,
        temperature: float = 0.0,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.base_model_name_or_path = base_model_name_or_path
        self.load_in_4bit = load_in_4bit
        self.temperature = temperature
        self.active_lora_version = "base"
        self.active_adapter_path = None
        self._model_lock = RLock()
        self._shared_holder: list[Any] | None = None
        self._owned_adapter_name: str | None = None

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path)
        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            if load_in_4bit and torch.cuda.is_available()
            else None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path,
            torch_dtype="auto",
            quantization_config=quant_cfg,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._peft_loaded = False
        self._merged = False

    def for_evaluation(self) -> HuggingFaceLoRABackend:
        import torch

        # On single-GPU 4-bit QLoRA, share base weights in VRAM with strict
        # lock-isolated adapter slots so shadow evaluation never OOMs.
        if self.load_in_4bit and torch.cuda.is_available():
            if self._shared_holder is None:
                self._shared_holder = [self.model, self._peft_loaded]
            shadow = HuggingFaceLoRABackend.__new__(HuggingFaceLoRABackend)
            shadow.base_model_name_or_path = self.base_model_name_or_path
            shadow.load_in_4bit = self.load_in_4bit
            shadow.temperature = self.temperature
            shadow.active_lora_version = self.active_lora_version
            shadow.active_adapter_path = self.active_adapter_path
            shadow.tokenizer = self.tokenizer
            shadow._model_lock = self._model_lock
            shadow._shared_holder = self._shared_holder
            shadow._owned_adapter_name = None
            shadow.model = self._shared_holder[0]
            shadow._peft_loaded = bool(self._shared_holder[1])
            shadow._merged = False
            return shadow

        # On CPU / non-quantized small models, construct an independent instance.
        return HuggingFaceLoRABackend(
            self.base_model_name_or_path, self.load_in_4bit, self.temperature
        )

    def cleanup(self) -> None:
        """Unload a rejected shadow adapter slot or independent shadow model from VRAM."""
        import gc

        import torch

        if self._shared_holder is None:
            if hasattr(self, "model") and self.model is not None:
                if not self.load_in_4bit:
                    try:
                        self.model.to("cpu")
                    except Exception:
                        pass
                del self.model
                self.model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return
        if not self._owned_adapter_name:
            return
        with self._model_lock:
            model = self._shared_holder[0]
            if hasattr(model, "delete_adapter"):
                try:
                    model.delete_adapter(self._owned_adapter_name)
                except Exception:
                    pass
            self._owned_adapter_name = None

    def get_loaded_adapter_info(self) -> dict[str, Any]:
        """Inspect active PEFT adapter directly from the live PyTorch model."""
        with self._model_lock:
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft_loaded = (
                bool(self._shared_holder[1])
                if self._shared_holder is not None
                else self._peft_loaded
            )
            peft_active = getattr(model, "active_adapter", None) if peft_loaded else None
            peft_adapters = (
                sorted(str(k) for k in getattr(model, "peft_config", {}).keys())
                if peft_loaded
                else []
            )
            return {
                "backend": "hf",
                "base_model": self.base_model_name_or_path,
                "active_lora_version": self.active_lora_version,
                "active_adapter_path": self.active_adapter_path,
                "peft_loaded": peft_loaded,
                "peft_merged": bool(getattr(self, "_merged", False)),
                "peft_active_adapter": peft_active,
                "peft_loaded_adapters": peft_adapters,
            }

    def merge_adapter_for_inference(self) -> bool:
        """Fuse active PEFT LoRA weights into base linear layers via `merge_and_unload()`.

        Eliminates per-layer PEFT forward hook latency (~20-40 ms TTFT overhead on 0.5B).
        Only runs on non-quantized, non-shared serving instances so 4-bit shared weights
        are never mutated in place.
        """
        with self._model_lock:
            if (
                self._shared_holder is not None
                or self.load_in_4bit
                or not self._peft_loaded
                or not hasattr(self.model, "merge_and_unload")
            ):
                return False
            self.model = self.model.merge_and_unload()
            self._peft_loaded = False
            self._merged = True
            return True

    def hot_swap_lora(
        self,
        version: str,
        adapter_path: str | Path | None = None,
        learned_knowledge: dict[str, str] | None = None,
    ) -> None:
        if adapter_path is None or not Path(adapter_path).exists():
            raise FileNotFoundError(f"LoRA adapter path does not exist: {adapter_path}")
        adapter_dir = Path(adapter_path)
        cfg_file = adapter_dir / "adapter_config.json"
        if cfg_file.exists():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg_base = str(raw_cfg.get("base_model_name_or_path", "")).strip()
            if cfg_base:
                norm_cfg_base = cfg_base.replace("\\", "/").rstrip("/")
                norm_self_base = self.base_model_name_or_path.replace("\\", "/").rstrip("/")
                if norm_cfg_base != norm_self_base:
                    raise ValueError(
                        f"Adapter {version} base_model_name_or_path '{cfg_base}' "
                        f"does not match serving base model '{self.base_model_name_or_path}'"
                    )
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        with self._model_lock:
            if self._shared_holder is None and getattr(self, "_merged", False):
                # Reload clean base weights before attaching a different adapter
                import torch

                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name_or_path,
                    torch_dtype="auto",
                    device_map="auto" if torch.cuda.is_available() else None,
                )
                self._peft_loaded = False
                self._merged = False
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft_loaded = (
                bool(self._shared_holder[1])
                if self._shared_holder is not None
                else self._peft_loaded
            )
            if not peft_loaded:
                model = PeftModel.from_pretrained(
                    model, str(adapter_path), adapter_name=version
                )
                peft_loaded = True
            else:
                existing_adapters = getattr(model, "peft_config", {})
                if version not in existing_adapters:
                    model.load_adapter(str(adapter_path), adapter_name=version)
                model.set_adapter(version)

            self.model = model
            self._peft_loaded = peft_loaded
            if self._shared_holder is not None:
                self._shared_holder[0] = model
                self._shared_holder[1] = peft_loaded
                self._owned_adapter_name = version
            self.active_lora_version = version
            self.active_adapter_path = str(adapter_path)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> tuple[str, float, float]:
        import torch

        with self._model_lock:
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft_loaded = (
                bool(self._shared_holder[1])
                if self._shared_holder is not None
                else self._peft_loaded
            )
            t0 = time.perf_counter()
            first_token = FirstGeneratedToken(t0)
            if self.tokenizer.chat_template:
                prompt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                if peft_loaded and self.active_lora_version == "base" and hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        gen_out = model.generate(
                            **inputs,
                            streamer=first_token,
                            max_new_tokens=max_new_tokens,
                            do_sample=self.temperature > 0.0,
                            temperature=self.temperature if self.temperature > 0.0 else None,
                            pad_token_id=self.tokenizer.eos_token_id,
                            output_scores=True,
                            return_dict_in_generate=True,
                        )
                else:
                    if peft_loaded and self.active_lora_version != "base" and hasattr(model, "set_adapter"):
                        model.set_adapter(self.active_lora_version)
                    gen_out = model.generate(
                        **inputs,
                        streamer=first_token,
                        max_new_tokens=max_new_tokens,
                        do_sample=self.temperature > 0.0,
                        temperature=self.temperature if self.temperature > 0.0 else None,
                        pad_token_id=self.tokenizer.eos_token_id,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
            ttft_ms = first_token.elapsed_ms()
            in_len = int(inputs["input_ids"].shape[1])
            gen_tokens = gen_out.sequences[0][in_len:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            # Real sequence confidence: geometric mean token probability from generation scores
            conf = 0.0
            scores = getattr(gen_out, "scores", None)
            if text and text.lower() not in {"unknown", "n/a"} and scores:
                logprobs: list[Any] = []
                for step_logits, tok_id in zip(scores, gen_tokens):
                    if int(tok_id.item()) == int(self.tokenizer.eos_token_id):
                        break
                    step_lp = torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id]
                    logprobs.append(step_lp)
                if logprobs:
                    conf = float(torch.exp(torch.stack(logprobs).mean()).clamp(0.0, 1.0).item())
                else:
                    conf = 0.35
            else:
                conf = 0.25
        return text, round(conf, 4), ttft_ms

    def generate_online(
        self, encoded: list[list[int]], max_new_tokens: int
    ) -> list[tuple[str, float, float]]:
        """Keep CUDA exhaustion local to the affected batch."""
        import torch

        try:
            return self._generate_online(encoded, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            pass
        # Release the exception frame and its tensor references before clearing the cache.
        torch.cuda.empty_cache()
        raise MemoryError("CUDA allocation failed")

    def _generate_online(
        self, encoded: list[list[int]], max_new_tokens: int
    ) -> list[tuple[str, float, float]]:
        """Left-pad a serving batch and preserve per-sequence confidence for fallback."""
        import torch

        with self._model_lock, torch.inference_mode():
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft = bool(self._shared_holder[1]) if self._shared_holder is not None else self._peft_loaded
            if model.device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(model.device)
                if free < 1536 * 1024**2:
                    raise MemoryError("Insufficient GPU headroom for inference")
            first = FirstGeneratedToken(time.perf_counter())
            width = max(map(len, encoded))
            pad = self.tokenizer.pad_token_id
            if pad is None:
                pad = self.tokenizer.eos_token_id
            ids = [[pad] * (width - len(row)) + row for row in encoded]
            mask = [[0] * (width - len(row)) + [1] * len(row) for row in encoded]
            context = nullcontext()
            if peft:
                if self.active_lora_version == "base":
                    context = model.disable_adapter()
                else:
                    model.set_adapter(self.active_lora_version)
            inputs = {
                "input_ids": torch.tensor(ids, device=model.device),
                "attention_mask": torch.tensor(mask, device=model.device),
            }
            # Match the tokenizer's single-sequence inputs on models using segment embeddings.
            if "token_type_ids" in self.tokenizer.model_input_names:
                inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])
            with context:
                output = model.generate(
                    **inputs,
                    streamer=first,
                    max_new_tokens=max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=self.temperature if self.temperature > 0 else None,
                    pad_token_id=pad,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            generated = output.sequences[:, width:]
            # Gather only the chosen tokens' scores. Never concatenate the vocabulary logits.
            log_probs = torch.stack([
                torch.log_softmax(scores.float(), dim=-1).gather(1, token[:, None]).squeeze(1)
                for scores, token in zip(output.scores, generated.T)
            ], dim=1)
            valid = generated.eq(self.tokenizer.eos_token_id).cumsum(dim=1).eq(0)
            lengths = valid.sum(dim=1)
            means = log_probs.masked_fill(~valid, 0).sum(dim=1) / lengths.clamp_min(1)
            confidence = torch.where(lengths > 0, means.exp(), 0.35).tolist()
            texts = self.tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True)
            results = []
            for text, score in zip(texts, confidence):
                text = text.strip()
                if not text or text.lower() in {"unknown", "n/a"}:
                    score = 0.25
                results.append((text, round(score, 4), first.elapsed_ms()))
            return results

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 32,
        batch_size: int = 32,
    ) -> list[str]:
        """Batched greedy generation for fast 500-item regression evaluation."""
        import torch

        results: list[str] = []
        with self._model_lock:
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft_loaded = (
                bool(self._shared_holder[1])
                if self._shared_holder is not None
                else self._peft_loaded
            )
            orig_padding_side = self.tokenizer.padding_side
            orig_pad_token = self.tokenizer.pad_token
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            try:
                formatted: list[str] = []
                for p in prompts:
                    if self.tokenizer.chat_template:
                        formatted.append(
                            self.tokenizer.apply_chat_template(
                                [{"role": "user", "content": p}],
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                    else:
                        formatted.append(p)

                max_pos = getattr(model.config, "max_position_embeddings", None) or getattr(
                    model.config, "n_positions", None
                )
                trunc_len = min(1024, max(16, int(max_pos) - 8)) if max_pos else 1024
                for i in range(0, len(formatted), batch_size):
                    chunk = formatted[i : i + batch_size]
                    inputs = self.tokenizer(
                        chunk, return_tensors="pt", padding=True, truncation=True, max_length=trunc_len
                    ).to(model.device)
                    in_len = inputs["input_ids"].shape[1]
                    eff_new = (
                        max(1, min(max_new_tokens, int(max_pos) - in_len))
                        if max_pos
                        else max_new_tokens
                    )
                    with torch.no_grad():
                        if (
                            peft_loaded
                            and self.active_lora_version == "base"
                            and hasattr(model, "disable_adapter")
                        ):
                            with model.disable_adapter():
                                outputs = model.generate(
                                    **inputs,
                                    max_new_tokens=eff_new,
                                    do_sample=False,
                                    pad_token_id=self.tokenizer.pad_token_id,
                                )
                        else:
                            if (
                                peft_loaded
                                and self.active_lora_version != "base"
                                and hasattr(model, "set_adapter")
                            ):
                                model.set_adapter(self.active_lora_version)
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=eff_new,
                                do_sample=False,
                                pad_token_id=self.tokenizer.pad_token_id,
                            )
                    for row in outputs:
                        gen_tokens = row[in_len:]
                        results.append(self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip())
            finally:
                self.tokenizer.padding_side = orig_padding_side
                self.tokenizer.pad_token = orig_pad_token
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return results

    def score_multiple_choice_batch(
        self,
        prompts: list[str],
        options: tuple[str, ...] = ("A", "B", "C", "D"),
        batch_size: int = 32,
    ) -> list[str]:
        """Standard next-token logit scoring over option letters (lm-eval-harness MMLU protocol)."""
        import torch

        results: list[str] = []
        with self._model_lock:
            model = self._shared_holder[0] if self._shared_holder is not None else self.model
            peft_loaded = (
                bool(self._shared_holder[1])
                if self._shared_holder is not None
                else self._peft_loaded
            )
            orig_padding_side = self.tokenizer.padding_side
            orig_pad_token = self.tokenizer.pad_token
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            opt_ids = [self.tokenizer.encode(opt, add_special_tokens=False)[-1] for opt in options]
            try:
                for i in range(0, len(prompts), batch_size):
                    chunk = prompts[i : i + batch_size]
                    inputs = self.tokenizer(
                        chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024
                    ).to(model.device)
                    with torch.no_grad():
                        if (
                            peft_loaded
                            and self.active_lora_version == "base"
                            and hasattr(model, "disable_adapter")
                        ):
                            with model.disable_adapter():
                                logits = model(**inputs).logits[:, -1, opt_ids]
                        else:
                            if (
                                peft_loaded
                                and self.active_lora_version != "base"
                                and hasattr(model, "set_adapter")
                            ):
                                model.set_adapter(self.active_lora_version)
                            logits = model(**inputs).logits[:, -1, opt_ids]
                    for idx in logits.argmax(dim=-1).tolist():
                        results.append(options[int(idx)])
            finally:
                self.tokenizer.padding_side = orig_padding_side
                self.tokenizer.pad_token = orig_pad_token
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return results


def build_inference_backend(cfg: AppConfig) -> BaseInferenceBackend:
    if cfg.model.backend == "mock":
        return MockLoRABackend()
    if cfg.model.backend in ("vllm", "openai"):
        return OpenAIVLLMBackend(
            base_model=cfg.model.base_model_name_or_path,
            api_base_url=cfg.model.api_base_url,
            api_key_env=cfg.model.api_key_env,
            temperature=cfg.model.temperature,
        )
    if cfg.model.backend == "hf":
        return HuggingFaceLoRABackend(
            base_model_name_or_path=cfg.model.base_model_name_or_path,
            load_in_4bit=cfg.model.load_in_4bit,
            temperature=cfg.model.temperature,
        )
    raise ValueError(f"Unknown backend: {cfg.model.backend}")


# ---------------------------------------------------------------------------
# Wake-Sleep Memory Agent (Online Wake Engine)
# ---------------------------------------------------------------------------

class WakeSleepMemoryAgent(BaseMemoryAgent):
    """Complementary Learning Systems agent with gated episodic DB + hot-swappable LoRA."""

    agent_name = "Wake-Sleep Memory Agent"
    mab_agent_type = "rag_agent"

    def __init__(
        self,
        config: AppConfig | None = None,
        db: EpisodicMemoryDB | None = None,
        gate: RetrievalGate | None = None,
        backend: BaseInferenceBackend | None = None,
    ) -> None:
        self.state_lock = RLock()
        self.config = config or AppConfig()
        self.db = db or EpisodicMemoryDB(self.config.memory_store)
        self.gate = gate or RetrievalGate(self.db, self.config.gating)
        self.backend = backend or build_inference_backend(self.config)
        self.trajectory_logger = TrajectoryLogger(self.db)
        self.current_cycle: int = 0
        self.fallback_triggers: int = 0

    def reset(self) -> None:
        self.db.reset()
        if isinstance(self.backend, MockLoRABackend):
            self.backend.reset_lora()
        self.current_cycle = 0
        self.fallback_triggers = 0

    def memorize(
        self,
        chunk: str,
        chunk_idx: int,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        t0 = time.perf_counter()
        self.trajectory_logger.ingest_chunk(
            chunk=chunk,
            source=f"mab_chunk_{chunk_idx}",
            consolidation_cycle=self.current_cycle,
            extra_metadata=metadata,
        )
        return time.perf_counter() - t0

    def record_correction(
        self,
        entity_key: str,
        new_content: str,
        fact_value: str = "",
    ) -> tuple[Any, list[str]]:
        """Record an online user rule correction with automatic conflict deprecation."""
        return self.trajectory_logger.record_correction(
            entity_key=entity_key,
            new_content=new_content,
            fact_value=fact_value,
            consolidation_cycle=self.current_cycle,
        )

    def hot_swap_lora(
        self,
        version: str,
        adapter_path: str | Path | None = None,
        learned_knowledge: dict[str, str] | None = None,
    ) -> None:
        self.backend.hot_swap_lora(
            version=version,
            adapter_path=adapter_path,
            learned_knowledge=learned_knowledge,
        )

    _BRIDGE_PREP_ENTITY_RE = re.compile(
        r"\b(?:of|for|by|about|regarding|in)\s+([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+)*)"
    )
    _BRIDGE_CAP_PHRASE_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+)+)\b")
    _BRIDGE_CJK_QUOTED_RE = re.compile(r"[《「“\"]([^《》「」“”\"]{2,32})[》」”\"]")
    _BRIDGE_REFUSAL_MARKERS = (
        "unknown",
        "not provided",
        "no information",
        "i cannot",
        "i don't know",
        "sorry",
        "n/a",
        "none",
        "无法",
        "未知",
        "不确定",
    )

    @classmethod
    def extract_bridge_subject(cls, question: str) -> str | None:
        """Zero-oracle extraction of the candidate subject entity from a raw user query."""
        m = cls._BRIDGE_PREP_ENTITY_RE.search(question)
        if m:
            cand = m.group(1).strip(" ?.,;:")
            if len(cand) >= 2:
                return cand
        cjk = cls._BRIDGE_CJK_QUOTED_RE.search(question)
        if cjk:
            cand = cjk.group(1).strip()
            if len(cand) >= 2:
                return cand
        for cap in cls._BRIDGE_CAP_PHRASE_RE.findall(question):
            cand = str(cap).strip(" ?.,;:")
            first = cand.split()[0].lower()
            if first not in {"what", "which", "who", "where", "when", "please", "based", "tell"}:
                return cand
        return None

    def _resolve_parametric_bridge(
        self,
        generate: Callable[[str, int], tuple[str, float, float]],
        question: str,
    ) -> tuple[str | None, str | None, str, float]:
        """Resolve a consolidated Hop-1 entity alias via the active LoRA adapter (zero DB lookups)."""
        subject = self.extract_bridge_subject(question)
        if not subject:
            return None, None, question, 0.0
        bridge_prompt = self.config.gating.parametric_bridge_template.format(subject=subject)
        raw_resolved, _, bridge_ttft_ms = generate(
            bridge_prompt,
            self.config.gating.parametric_bridge_max_new_tokens,
        )
        cleaned = (
            raw_resolved.strip().splitlines()[0].strip(" .,:;\"'“”`")
            if raw_resolved.strip()
            else ""
        )
        lowered = cleaned.lower()
        if (
            not cleaned
            or len(cleaned) > 64
            or lowered == subject.lower()
            or any(marker in lowered for marker in self._BRIDGE_REFUSAL_MARKERS)
        ):
            return subject, None, question, bridge_ttft_ms
        rewritten = question.replace(subject, cleaned)
        return subject, cleaned, rewritten, bridge_ttft_ms

    def _build_prompt(
        self,
        question: str,
        prompt_template: str,
        retrieved: list[RetrievedMemory],
    ) -> str:
        ctx_block = self.gate.format_context(retrieved)
        formatted_q = prompt_template.format(question=question)
        if ctx_block:
            return f"[Episodic Memory]\n{ctx_block}\n\n{formatted_q}"
        return formatted_q

    def query(
        self,
        question: str,
        prompt_template: str,
        context_id: int = 0,
        query_id: int = 0,
        use_parametric_bridge: bool | None = None,
        inference: Callable[[BaseInferenceBackend, str, int], tuple[str, float, float]] | None = None,
    ) -> AgentResponse:
        """Gated CLS inference: optional parametric bridge -> active-only retrieval -> consolidated fallback."""
        t0 = time.perf_counter()

        with self.state_lock:
            backend = self.backend
        generate = backend.generate if inference is None else partial(inference, backend)
        bridge_enabled = (
            self.config.gating.enable_parametric_bridge
            if use_parametric_bridge is None
            else bool(use_parametric_bridge)
        )
        bridge_used = False
        bridge_subject: str | None = None
        bridge_resolved: str | None = None
        bridge_ttft_ms = 0.0
        effective_question = question
        if bridge_enabled and backend.active_lora_version != "base":
            bridge_subject, bridge_resolved, effective_question, bridge_ttft_ms = (
                self._resolve_parametric_bridge(generate, question)
            )
            bridge_used = bridge_resolved is not None

        # Pass 1: Active-only retrieval (consolidated memories filtered out -> slim prompt!)
        with self.state_lock:
            retrieved = self.gate.retrieve(
                query=effective_question,
                top_k=self.config.memory_store.top_k,
                model_confidence=1.0,
                allow_consolidated_fallback=False,
            )
        prompt = self._build_prompt(effective_question, prompt_template, retrieved)
        output, confidence, answer_ttft_ms = generate(prompt, self.config.model.max_new_tokens)

        # Pass 2: Uncertainty fallback -> recall consolidated memories if Pass 1 was uncertain
        if confidence < self.config.gating.uncertainty_fallback_threshold:
            with self.state_lock:
                fallback_retrieved = self.gate.retrieve(
                    query=effective_question,
                    top_k=self.config.memory_store.top_k,
                    model_confidence=confidence,
                    allow_consolidated_fallback=True,
                )
            if fallback_retrieved != retrieved and any(item.is_fallback for item in fallback_retrieved):
                self.fallback_triggers += 1
                retrieved = fallback_retrieved
                prompt = self._build_prompt(effective_question, prompt_template, retrieved)
                output, confidence, answer_ttft_ms = generate(prompt, self.config.model.max_new_tokens)

        elapsed_sec = time.perf_counter() - t0
        total_ttft_ms = bridge_ttft_ms + answer_ttft_ms if bridge_used else answer_ttft_ms
        return AgentResponse(
            output=output,
            input_len=count_tokens_fast(prompt),
            output_len=count_tokens_fast(output),
            query_time_len=elapsed_sec,
            ttft_ms=total_ttft_ms,
            e2e_ms=round(elapsed_sec * 1000.0, 2),
            retrieved_count=len(retrieved),
            active_lora_version=backend.active_lora_version,
            bridge_used=bridge_used,
            bridge_subject=bridge_subject,
            bridge_resolved=bridge_resolved,
            bridge_ttft_ms=round(bridge_ttft_ms, 2),
            rewritten_query=effective_question if bridge_used else None,
        )
