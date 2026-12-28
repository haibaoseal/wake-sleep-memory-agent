"""Typed configuration loader for Wake-Sleep Memory Agent."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env(value: Any) -> Any:
    """Recursively expand `${VAR}` and `${VAR:-default}` placeholders in loaded YAML."""
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None and env_val != "":
                return env_val
            return default_val if default_val is not None else match.group(0)

        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


class ProjectConfig(BaseModel):
    name: str = "wake-sleep-memory-agent"
    seed: int = 42
    output_dir: str = "outputs"
    data_dir: str = "data"
    third_party_mab_dir: str = "third_party/MemoryAgentBench"


class ModelConfig(BaseModel):
    backend: Literal["mock", "hf", "vllm", "openai"] = "mock"
    base_model_name_or_path: str = "Qwen/Qwen2.5-3B-Instruct"
    api_base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    load_in_4bit: bool = True
    merge_adapter_for_inference: bool = False
    max_new_tokens: int = 64
    temperature: float = 0.0
    context_window_limit: int = 8192


class MemoryStoreConfig(BaseModel):
    sqlite_path: str = "data/memory_state.db"
    qdrant_mode: Literal["memory", "local", "remote"] = "memory"
    qdrant_path: str = "data/qdrant_storage"
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "episodic_memories"
    embedding_backend: Literal["hash", "sentence_transformers"] = "hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    top_k: int = 5


class GatingConfig(BaseModel):
    filter_consolidated: bool = True
    consolidated_score_penalty: float = 0.15
    uncertainty_fallback_threshold: float = 0.65
    min_retrieval_score: float = 0.0
    max_graph_hops: int = 1
    max_context_tokens: int = 2048
    enable_parametric_bridge: bool = False
    parametric_bridge_template: str = "What system is known internally as {subject}?"
    parametric_bridge_max_new_tokens: int = 16


class LoRAConfig(BaseModel):
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    layers_to_transform: list[int] | None = None
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.01
    kl_coef: float = 0.0
    kl_temperature: float = 1.0
    lora_l2_coef: float = 0.0
    seed: int = 42
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = False
    output_dir: str = "outputs/lora_adapters"


class SleepWorkerConfig(BaseModel):
    synthesizer_views_per_memory: int = 3
    replay_ratio: float = 3.0
    anchor_dataset_name: str = "gsm8k_mmlu_anchor"
    self_distill_anchor_path: str = ""
    lora: LoRAConfig = Field(default_factory=LoRAConfig)


class EvalGateConfig(BaseModel):
    mab_default_split: str = "Conflict_Resolution"
    mab_default_sub_dataset: str = "factconsolidation_sh_6k"
    mab_ttl_split: str = "Test_Time_Learning"
    mab_ttl_sub_dataset: str = "icl_banking77_5900shot_balance"
    max_test_queries: int = 100
    gate_mode: Literal["statistical", "legacy"] = "statistical"
    bootstrap_resamples: int = 2000
    min_internalization_gain: float = 0.05
    max_general_regression_drop: float = 0.015
    selective_consolidation: bool = True
    min_per_memory_consolidation_acc: float = 1.0
    regression_subset_size: int = 500
    regression_eval_path: str = "evals/regression_v1.jsonl"


class APIConfig(BaseModel):
    continuous_batching: bool = False
    kv_page_size: int = Field(default=0, ge=0, le=256)
    prefill_chunk_tokens: int = Field(default=0, ge=0)
    paged_attention_backend: Literal["auto", "triton", "gather"] = "auto"
    prefix_caching: bool = False
    mixed_output_limits: bool = True
    decode_cuda_graphs: bool = False
    isolated_graphs: bool = False
    request_speculation: bool = False
    generation_path: Literal["standard", "packed", "window", "joint", "adaptive"] = "standard"
    system_prompt: str = ""
    batch_size: int = Field(default=0, ge=0, le=32)
    batch_token_budget: int = Field(default=4096, ge=1)
    batch_wait_ms: float = Field(default=3.0, ge=0, le=100)
    max_inflight: int = Field(default=32, ge=1, le=128)
    queue_timeout_ms: int = Field(default=10000, ge=1)
    host: str = "0.0.0.0"
    port: int = 8080
    auto_sleep_active_threshold: int = 20

    @model_validator(mode="after")
    def validate_paging(self) -> APIConfig:
        if self.kv_page_size:
            if not self.continuous_batching or not self.batch_size:
                raise ValueError("KV pages require continuous batching and a positive batch size")
            if self.batch_token_budget % self.kv_page_size:
                raise ValueError("batch_token_budget must be a multiple of kv_page_size")
        elif self.prefill_chunk_tokens:
            raise ValueError("Chunked prefill requires kv_page_size")
        elif self.prefix_caching:
            raise ValueError("Prefix caching requires kv_page_size")
        if self.isolated_graphs and (
            self.prefix_caching or not self.decode_cuda_graphs or self.generation_path != "adaptive"
        ):
            raise ValueError("Isolated graphs require adaptive generation without prefix caching")
        if self.decode_cuda_graphs and (
            not (self.prefix_caching or self.isolated_graphs) or self.paged_attention_backend != "triton"
        ):
            raise ValueError("CUDA graphs require a retained KV pool and the explicit Triton backend")
        if self.request_speculation and self.generation_path != "adaptive":
            raise ValueError("Request-local speculation requires the adaptive packed path")
        if self.generation_path != "standard" and (
            not self.decode_cuda_graphs
            or self.kv_page_size != 16
            or self.batch_size > 8
            or not self.batch_size <= self.prefill_chunk_tokens <= 1024
        ):
            raise ValueError(
                "Packed generation requires CUDA graphs, 16-token pages, up to 8 rows and a bounded prefill budget"
            )
        return self


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    memory_store: MemoryStoreConfig = Field(default_factory=MemoryStoreConfig)
    gating: GatingConfig = Field(default_factory=GatingConfig)
    sleep_worker: SleepWorkerConfig = Field(default_factory=SleepWorkerConfig)
    eval_gate: EvalGateConfig = Field(default_factory=EvalGateConfig)
    api: APIConfig = Field(default_factory=APIConfig)


def load_config(config_path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load YAML configuration into a validated AppConfig instance."""
    path = Path(config_path)
    if not path.exists():
        return AppConfig()
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = _expand_env(yaml.safe_load(f) or {})
    return AppConfig.model_validate(raw)
