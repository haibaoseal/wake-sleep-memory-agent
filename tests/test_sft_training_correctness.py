"""Phase 3 tests: response-only SFT loss masking, EOS preservation, and adapter lineage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import LoRAConfig, ModelConfig
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer, SFTExample
from src.sleep_worker.lora_consolidator import (
    LoRAConsolidator,
    build_response_only_sft_record,
)
from src.sleep_worker.replay_mixer import ReplayMixer


class _DummyChatTokenizer:
    """Minimal tokenizer stub with chat_template and pad_token_id == eos_token_id."""

    eos_token_id = 2
    pad_token_id = 2  # Deliberately equals eos_token_id to test EOS preservation!
    chat_template = "dummy"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        text = messages[0]["content"]
        return [101] + [10 + (ord(c) % 50) for c in text[:8]] + [102]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [60 + (ord(c) % 30) for c in text]
        return ([101] + toks) if add_special_tokens else toks


def test_response_only_loss_masks_prompt_and_preserves_eos() -> None:
    tok = _DummyChatTokenizer()
    ex = SFTExample(instruction="What is the timeout?", output="90s")
    rec = build_response_only_sft_record(tok, ex, max_length=64)

    input_ids = rec["input_ids"]
    labels = rec["labels"]
    attn = rec["attention_mask"]

    assert len(input_ids) == len(labels) == len(attn)
    assert all(m == 1 for m in attn)

    # Prompt prefix must be masked to -100
    prefix_len = len(tok.apply_chat_template([{"role": "user", "content": "What is the timeout?"}]))
    assert labels[:prefix_len] == [-100] * prefix_len

    # Response tokens + terminating EOS must NOT be masked
    resp_labels = labels[prefix_len:]
    assert resp_labels[-1] == tok.eos_token_id
    assert all(lbl != -100 for lbl in resp_labels)


def test_lora_consolidator_writes_lineage_artifacts(tmp_path: Path) -> None:
    lora_cfg = LoRAConfig(output_dir=str(tmp_path / "adapters"))
    model_cfg = ModelConfig(backend="mock")
    consolidator = LoRAConsolidator(lora_cfg, model_cfg)

    mems = [
        MemoryRecord(
            entity_key="gateway timeout",
            content="1. The gateway timeout is 90s.",
            fact_value="90s",
            status=MemoryStatus.ACTIVE,
        )
    ]
    synth = DataSynthesizer(views_per_memory=3)
    mixed = ReplayMixer(replay_ratio=3.0, seed=42).mix(synth.synthesize_batch(mems), cycle=1)
    res = consolidator.consolidate(mems, mixed, cycle=1, mode="mock")

    adapter_dir = Path(res.adapter_path)
    cfg_path = adapter_dir / "train_config.json"
    loss_path = adapter_dir / "loss_curve.json"
    assert cfg_path.exists()
    assert loss_path.exists()

    cfg_data: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg_data["version"] == res.version
    assert cfg_data["parent_version"] == "base"
    assert cfg_data["precision"] == "mock"
    assert cfg_data["simulated"] is True
    assert len(cfg_data["data_sha256"]) == 64
    assert res.data_sha256 == cfg_data["data_sha256"]
