"""Sleep-phase LoRA Consolidator: incremental PEFT/QLoRA fine-tuning & mock simulator."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import LoRAConfig, ModelConfig
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer, SFTExample
from src.sleep_worker.replay_mixer import MixedDatasetReport

logger = logging.getLogger(__name__)


def get_git_commit() -> str:
    """Return current short git commit SHA or 'unknown' if outside a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def build_response_only_sft_record(
    tokenizer: Any,
    ex: SFTExample,
    max_length: int = 512,
) -> dict[str, Any]:
    """Tokenize one SFTExample with prompt tokens masked to -100 and EOS preserved in labels."""
    question = "\n".join(part for part in (ex.instruction, ex.input) if part)
    if getattr(tokenizer, "chat_template", None):
        prefix = list(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
    else:
        prefix = list(tokenizer.encode(question + "\nAnswer:", add_special_tokens=True))

    eos_id = int(tokenizer.eos_token_id)
    target = list(tokenizer.encode(ex.output, add_special_tokens=False))[: max_length // 2] + [eos_id]
    prefix = prefix[-(max_length - len(target)) :]
    input_ids = prefix + target
    labels = [-100] * len(prefix) + list(target)
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "is_anchor": bool(ex.is_anchor),
    }


def pad_sft_batch(
    features: list[dict[str, Any]],
    pad_token_id: int,
    pad_to_multiple_of: int = 8,
) -> dict[str, Any]:
    """Dynamic batch collator that pads ONLY padding positions to -100, preserving EOS labels."""
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of

    batch_input_ids: list[list[int]] = []
    batch_labels: list[list[int]] = []
    batch_attn: list[list[int]] = []
    has_anchor_flag = any("is_anchor" in f for f in features)
    batch_is_anchor: list[bool] = []
    for f in features:
        pad_len = max_len - len(f["input_ids"])
        batch_input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
        batch_labels.append(f["labels"] + [-100] * pad_len)
        batch_attn.append(f["attention_mask"] + [0] * pad_len)
        if has_anchor_flag:
            batch_is_anchor.append(bool(f.get("is_anchor", False)))

    out: dict[str, Any] = {
        "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
        "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
    }
    if has_anchor_flag:
        out["is_anchor"] = torch.tensor(batch_is_anchor, dtype=torch.bool)
    return out


class LoRATrainingResult(BaseModel):
    """Metadata and artifacts produced by one Sleep consolidation training run."""

    version: str
    cycle: int
    adapter_path: str
    backend_mode: Literal["mock", "peft"]
    precision: str = "mock"  # mock | bf16 | 4bit_nf4 | fp32
    parent_version: str = "base"
    data_sha256: str = ""
    git_commit: str = "unknown"
    trained_memory_ids: list[str] = Field(default_factory=list)
    episodic_samples: int
    anchor_samples: int
    total_samples: int
    replay_ratio: float
    train_loss: float
    elapsed_sec: float
    learned_knowledge: dict[str, str] = Field(default_factory=dict)
    estimated_forgetting_drift: float = 0.0


class LoRAConsolidator:
    """Executes incremental LoRA consolidation on replay-mixed episodic datasets."""

    def __init__(
        self,
        lora_config: LoRAConfig | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        self.lora_config = lora_config or LoRAConfig()
        self.model_config = model_config or ModelConfig()

    def consolidate(
        self,
        active_memories: list[MemoryRecord],
        mixed_report: MixedDatasetReport,
        cycle: int,
        mode: Literal["mock", "peft"] | None = None,
        previous_adapter: str | None = None,
        seed: int | None = None,
    ) -> LoRATrainingResult:
        """Train a candidate LoRA adapter for `cycle` and persist artifacts to disk."""
        run_mode: Literal["mock", "peft"] = mode or (
            "peft" if self.model_config.backend == "hf" else "mock"
        )
        ratio_tag = f"{mixed_report.configured_replay_ratio:g}".replace(".", "p")
        version = f"lora_cycle_{cycle}_r{ratio_tag}"
        adapter_dir = Path(self.lora_config.output_dir) / version
        adapter_dir.mkdir(parents=True, exist_ok=True)

        # Persist LLaMA-Factory / PEFT compatible training JSONL
        train_jsonl = DataSynthesizer.save_jsonl(
            mixed_report.examples, adapter_dir / "train_mixed.jsonl"
        )
        data_sha256 = hashlib.sha256(train_jsonl.read_bytes()).hexdigest()
        git_commit = get_git_commit()
        parent_version = Path(previous_adapter).name if previous_adapter else "base"
        # Write LLaMA-Factory dataset_info.json for direct CLI interoperability
        dataset_info = {
            f"wake_sleep_cycle_{cycle}": {
                "file_name": str(train_jsonl.name),
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                },
            }
        }
        (adapter_dir / "dataset_info.json").write_text(
            json.dumps(dataset_info, indent=2), encoding="utf-8"
        )

        learned_map: dict[str, str] = {}
        active_ids: list[str] = []
        for rec in active_memories:
            if rec.status == MemoryStatus.ACTIVE:
                active_ids.append(rec.memory_id)
                learned_map[rec.entity_key.strip().lower()] = rec.fact_value or rec.content

        if run_mode == "peft":
            return self._train_peft_qlora(
                previous_adapter=previous_adapter,
                parent_version=parent_version,
                data_sha256=data_sha256,
                git_commit=git_commit,
                version=version,
                cycle=cycle,
                adapter_dir=adapter_dir,
                active_ids=active_ids,
                learned_map=learned_map,
                mixed_report=mixed_report,
                seed=seed,
            )

        return self._train_mock_lora(
            parent_version=parent_version,
            data_sha256=data_sha256,
            git_commit=git_commit,
            version=version,
            cycle=cycle,
            adapter_dir=adapter_dir,
            active_ids=active_ids,
            learned_map=learned_map,
            mixed_report=mixed_report,
        )

    def _train_mock_lora(
        self,
        parent_version: str,
        data_sha256: str,
        git_commit: str,
        version: str,
        cycle: int,
        adapter_dir: Path,
        active_ids: list[str],
        learned_map: dict[str, str],
        mixed_report: MixedDatasetReport,
    ) -> LoRATrainingResult:
        """Fast deterministic LoRA consolidation for CPU/CI 5-cycle verification.

        Models catastrophic forgetting drift realistically as a function of replay_ratio:
        - replay_ratio = 0.0 (no replay): ~2.8% drift per cycle (exceeds 1.5% gate!)
        - replay_ratio = 1.0: ~1.1% drift per cycle
        - replay_ratio >= 3.0 (1:3 anchor replay): ~0.25% drift per cycle (well within <1.5% gate)
        """
        t0 = time.perf_counter()
        ratio = mixed_report.configured_replay_ratio
        if ratio <= 0.0:
            drift = 0.030
        else:
            drift = max(0.0015, 0.012 / (1.0 + ratio * 1.4))

        train_loss = round(max(0.08, 0.45 / (1.0 + 0.35 * cycle) + 0.02 * ratio), 4)

        adapter_manifest = {
            "version": version,
            "cycle": cycle,
            "base_model": self.model_config.base_model_name_or_path,
            "lora_r": self.lora_config.r,
            "lora_alpha": self.lora_config.lora_alpha,
            "target_modules": self.lora_config.target_modules,
            "replay_ratio": ratio,
            "episodic_samples": mixed_report.episodic_count,
            "anchor_samples": mixed_report.anchor_count,
            "train_loss": train_loss,
            "learned_knowledge": learned_map,
        }
        (adapter_dir / "adapter_manifest.json").write_text(
            json.dumps(adapter_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (adapter_dir / "train_config.json").write_text(
            json.dumps(
                {
                    "version": version,
                    "parent_version": parent_version,
                    "cycle": cycle,
                    "base_model": self.model_config.base_model_name_or_path,
                    "precision": "mock",
                    "simulated": True,
                    "data_sha256": data_sha256,
                    "git_commit": git_commit,
                    "lora": self.lora_config.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (adapter_dir / "loss_curve.json").write_text(
            json.dumps([{"step": 1, "loss": train_loss, "simulated": True}], indent=2),
            encoding="utf-8",
        )

        return LoRATrainingResult(
            version=version,
            cycle=cycle,
            adapter_path=str(adapter_dir),
            backend_mode="mock",
            precision="mock",
            parent_version=parent_version,
            data_sha256=data_sha256,
            git_commit=git_commit,
            trained_memory_ids=active_ids,
            episodic_samples=mixed_report.episodic_count,
            anchor_samples=mixed_report.anchor_count,
            total_samples=mixed_report.total_count,
            replay_ratio=ratio,
            train_loss=train_loss,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            learned_knowledge=learned_map,
            estimated_forgetting_drift=round(drift, 5),
        )

    def _train_peft_qlora(
        self,
        previous_adapter: str | None,
        parent_version: str,
        data_sha256: str,
        git_commit: str,
        version: str,
        cycle: int,
        adapter_dir: Path,
        active_ids: list[str],
        learned_map: dict[str, str],
        mixed_report: MixedDatasetReport,
        seed: int | None = None,
    ) -> LoRATrainingResult:
        """Real PEFT LoRA / 4-bit QLoRA incremental fine-tuning with response-only loss."""
        import torch
        from peft import LoraConfig as PeftLoraConfig
        from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
            set_seed,
        )

        t0 = time.perf_counter()
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        effective_seed = int(seed if seed is not None else self.lora_config.seed)
        set_seed(effective_seed)
        model_id = self.model_config.base_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        pad_id = (
            int(tokenizer.pad_token_id)
            if tokenizer.pad_token_id is not None
            else int(tokenizer.eos_token_id)
        )

        use_4bit = bool(self.model_config.load_in_4bit and torch.cuda.is_available())
        use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        precision = "4bit_nf4" if use_4bit else ("bf16" if use_bf16 else "fp32")

        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            if use_4bit
            else None
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            quantization_config=quant_cfg,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if quant_cfg is not None:
            base_model = prepare_model_for_kbit_training(
                base_model, use_gradient_checkpointing=self.lora_config.gradient_checkpointing
            )
        elif self.lora_config.gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = False

        peft_cfg = PeftLoraConfig(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
            target_modules=self.lora_config.target_modules,
            layers_to_transform=self.lora_config.layers_to_transform,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = (
            PeftModel.from_pretrained(base_model, previous_adapter, is_trainable=True)
            if previous_adapter
            else get_peft_model(base_model, peft_cfg)
        )

        tok_ds = [build_response_only_sft_record(tokenizer, ex) for ex in mixed_report.examples]
        kl_coef = float(self.lora_config.kl_coef)
        kl_temp = max(0.1, float(self.lora_config.kl_temperature))
        lora_l2_coef = float(self.lora_config.lora_l2_coef)

        train_args = TrainingArguments(
            output_dir=str(adapter_dir / "checkpoints"),
            num_train_epochs=self.lora_config.num_train_epochs,
            per_device_train_batch_size=self.lora_config.per_device_train_batch_size,
            gradient_accumulation_steps=self.lora_config.gradient_accumulation_steps,
            learning_rate=self.lora_config.learning_rate,
            weight_decay=self.lora_config.weight_decay,
            seed=effective_seed,
            data_seed=effective_seed,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            max_grad_norm=1.0,
            optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
            bf16=use_bf16,
            gradient_checkpointing=self.lora_config.gradient_checkpointing,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
        )

        import torch.nn.functional as F

        def _select_valid_logits(logits_3d: Any, valid_2d: Any) -> Any:
            """Gather valid token rows via flat index_select to avoid CUDA 3D bool-mask limits."""
            flat_idx = valid_2d.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            return logits_3d.contiguous().reshape(-1, logits_3d.shape[-1]).index_select(0, flat_idx)

        def _chunked_forward_kl(
            stud_sel: Any,
            base_sel: Any,
            temp: float,
            chunk_tokens: int = 256,
        ) -> Any:
            """Exact mean forward KL(p_base || p_stud) computed in token chunks to cap FP32 VRAM."""
            n_tok = int(stud_sel.shape[0])
            if n_tok == 0:
                return stud_sel.new_tensor(0.0, dtype=torch.float32)
            acc = stud_sel.new_tensor(0.0, dtype=torch.float32)
            for start in range(0, n_tok, chunk_tokens):
                end = min(start + chunk_tokens, n_tok)
                s_logp = F.log_softmax(stud_sel[start:end].float() / temp, dim=-1)
                b_prob = F.softmax(base_sel[start:end].float() / temp, dim=-1)
                acc = acc + F.kl_div(s_logp, b_prob, reduction="sum")
            return (acc / float(n_tok)) * (temp * temp)

        if kl_coef > 0.0 or lora_l2_coef > 0.0:
            class _KLRegularizedSFTTrainer(Trainer):
                """In-place base-model KL + exact Frobenius trust-region LoRA trainer.

                - Episodic rows (`is_anchor == False`): response-only CE loss drives fact memorization.
                - Anchor rows (`is_anchor == True`): forward KL(p_base || p_lora) via in-place
                  `disable_adapter()` locks general CoT & MMLU logit trajectories to the base model.
                - Parameter trust region (`lora_l2_coef > 0`): exact squared Frobenius norm
                  `sum_l ||(alpha/r) B_l A_l||_F^2 = sum_l s^2 tr((B^T B)(A A^T))` bounds nullspace
                  perturbations on unseen test prompts in O(r^2 (d_in + d_out)) with zero extra VRAM.
                """

                def compute_loss(
                    self,
                    mdl: Any,
                    inputs: dict[str, Any],
                    return_outputs: bool = False,
                    **kwargs: Any,
                ) -> Any:
                    _ = kwargs
                    is_anchor = inputs.pop("is_anchor", None)
                    labels = inputs["labels"]
                    attn = inputs["attention_mask"]
                    input_ids = inputs["input_ids"]
                    outputs = mdl(input_ids=input_ids, attention_mask=attn)
                    student_logits = outputs.logits
                    shift_labels = labels[:, 1:]
                    shift_attn = attn[:, 1:].bool()

                    if is_anchor is not None:
                        anchor_mask = is_anchor.to(student_logits.device).bool()
                    else:
                        anchor_mask = torch.zeros(
                            student_logits.shape[0], dtype=torch.bool, device=student_logits.device
                        )
                    ep_mask = ~anchor_mask

                    # 1. Response-only CE on episodic rows (slice valid tokens before float cast)
                    ep_loss = student_logits.new_tensor(0.0, dtype=torch.float32)
                    if ep_mask.any():
                        ep_rows = ep_mask.nonzero(as_tuple=False).squeeze(-1)
                        ep_labels = shift_labels.index_select(0, ep_rows)
                        valid_ep = ep_labels != -100
                        if valid_ep.any():
                            ep_logits_sel = _select_valid_logits(
                                student_logits.index_select(0, ep_rows)[:, :-1, :], valid_ep
                            ).float()
                            ep_targets = ep_labels.reshape(-1).index_select(
                                0, valid_ep.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                            )
                            ep_loss = F.cross_entropy(ep_logits_sel, ep_targets)

                    # 2. Exact chunked forward KL(p_base || p_lora) using in-place disable_adapter()
                    kl_loss = student_logits.new_tensor(0.0, dtype=torch.float32)
                    if kl_coef > 0.0 and hasattr(mdl, "disable_adapter"):
                        if anchor_mask.any():
                            a_rows = anchor_mask.nonzero(as_tuple=False).squeeze(-1)
                            a_valid = shift_attn.index_select(0, a_rows)
                            if a_valid.any():
                                with torch.no_grad(), mdl.disable_adapter():
                                    base_a_raw = mdl(
                                        input_ids=input_ids.index_select(0, a_rows),
                                        attention_mask=attn.index_select(0, a_rows),
                                    ).logits[:, :-1, :]
                                    base_a_logits = _select_valid_logits(base_a_raw, a_valid)
                                stud_a_logits = _select_valid_logits(
                                    student_logits.index_select(0, a_rows)[:, :-1, :], a_valid
                                )
                                kl_loss = _chunked_forward_kl(stud_a_logits, base_a_logits, kl_temp)
                        elif ep_mask.any():
                            ep_rows = ep_mask.nonzero(as_tuple=False).squeeze(-1)
                            p_valid = (shift_labels.index_select(0, ep_rows) == -100) & (
                                shift_attn.index_select(0, ep_rows)
                            )
                            if p_valid.any():
                                with torch.no_grad(), mdl.disable_adapter():
                                    base_p_raw = mdl(
                                        input_ids=input_ids.index_select(0, ep_rows),
                                        attention_mask=attn.index_select(0, ep_rows),
                                    ).logits[:, :-1, :]
                                    base_p_logits = _select_valid_logits(base_p_raw, p_valid)
                                stud_p_logits = _select_valid_logits(
                                    student_logits.index_select(0, ep_rows)[:, :-1, :], p_valid
                                )
                                kl_loss = 0.25 * _chunked_forward_kl(
                                    stud_p_logits, base_p_logits, kl_temp
                                )

                    # 3. Exact LoRA Frobenius trust-region penalty sum ||scale * B @ A||_F^2
                    l2_loss = student_logits.new_tensor(0.0, dtype=torch.float32)
                    if lora_l2_coef > 0.0:
                        for mod in mdl.modules():
                            lora_a = getattr(mod, "lora_A", None)
                            lora_b = getattr(mod, "lora_B", None)
                            scaling = getattr(mod, "scaling", None)
                            if lora_a is None or lora_b is None or not isinstance(scaling, dict):
                                continue
                            for aname in lora_a.keys():
                                if aname not in lora_b:
                                    continue
                                a_w = lora_a[aname].weight
                                b_w = lora_b[aname].weight
                                if not (a_w.requires_grad or b_w.requires_grad):
                                    continue
                                s_val = float(scaling.get(aname, 1.0))
                                a_f = a_w.float()
                                b_f = b_w.float()
                                gram_a = a_f @ a_f.T
                                gram_b = b_f.T @ b_f
                                l2_loss = l2_loss + (s_val * s_val) * (gram_a * gram_b).sum()

                    total_loss = ep_loss + kl_coef * kl_loss + lora_l2_coef * l2_loss
                    return (total_loss, outputs) if return_outputs else total_loss

            trainer: Any = _KLRegularizedSFTTrainer(
                model=model,
                args=train_args,
                train_dataset=tok_ds,
                data_collator=lambda feats: pad_sft_batch(feats, pad_token_id=pad_id),
            )
        else:
            # Slice valid (label != -100) tokens BEFORE FP32 CE cast so large-vocab models
            # (e.g. Qwen2.5 152k vocab) never allocate multi-GB full-sequence FP32 logits.
            class _MemoryEfficientSFTTrainer(Trainer):
                def compute_loss(
                    self,
                    mdl: Any,
                    inputs: dict[str, Any],
                    return_outputs: bool = False,
                    **kwargs: Any,
                ) -> Any:
                    _ = kwargs
                    inputs.pop("is_anchor", None)
                    labels = inputs["labels"]
                    outputs = mdl(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                    )
                    shift_logits = outputs.logits[:, :-1, :]
                    shift_labels = labels[:, 1:]
                    valid = shift_labels != -100
                    if valid.any():
                        flat_idx = valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                        sel_logits = _select_valid_logits(shift_logits, valid).float()
                        sel_labels = shift_labels.reshape(-1).index_select(0, flat_idx)
                        loss = F.cross_entropy(sel_logits, sel_labels)
                    else:
                        loss = outputs.logits.new_tensor(0.0, dtype=torch.float32)
                    return (loss, outputs) if return_outputs else loss

            trainer = _MemoryEfficientSFTTrainer(
                model=model,
                args=train_args,
                train_dataset=tok_ds,
                data_collator=lambda feats: pad_sft_batch(feats, pad_token_id=pad_id),
            )
        train_out = trainer.train()
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        loss_curve = [
            {"step": int(h["step"]), "loss": float(h["loss"])}
            for h in trainer.state.log_history
            if "loss" in h and "step" in h
        ]
        (adapter_dir / "loss_curve.json").write_text(
            json.dumps(loss_curve, indent=2), encoding="utf-8"
        )
        (adapter_dir / "train_config.json").write_text(
            json.dumps(
                {
                    "version": version,
                    "parent_version": parent_version,
                    "cycle": cycle,
                    "base_model": model_id,
                    "precision": precision,
                    "seed": effective_seed,
                    "simulated": False,
                    "data_sha256": data_sha256,
                    "git_commit": git_commit,
                    "lora": self.lora_config.model_dump(),
                    "episodic_samples": mixed_report.episodic_count,
                    "anchor_samples": mixed_report.anchor_count,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        train_loss = float(train_out.training_loss)
        elapsed_sec = round(time.perf_counter() - t0, 2)

        # Explicitly release Accelerator/optimizer/model GPU memory so multi-seed runs never leak VRAM
        if hasattr(trainer, "accelerator"):
            try:
                trainer.accelerator.free_memory()
            except Exception:
                pass
        try:
            model.to("cpu")
        except Exception:
            pass
        del trainer, model, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return LoRATrainingResult(
            version=version,
            cycle=cycle,
            adapter_path=str(adapter_dir),
            backend_mode="peft",
            precision=precision,
            parent_version=parent_version,
            data_sha256=data_sha256,
            git_commit=git_commit,
            trained_memory_ids=active_ids,
            episodic_samples=mixed_report.episodic_count,
            anchor_samples=mixed_report.anchor_count,
            total_samples=mixed_report.total_count,
            replay_ratio=mixed_report.configured_replay_ratio,
            train_loss=train_loss,
            elapsed_sec=elapsed_sec,
            learned_knowledge=learned_map,
            estimated_forgetting_drift=0.0,
        )
