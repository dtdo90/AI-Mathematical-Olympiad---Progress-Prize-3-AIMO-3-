from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import OmegaConf


@dataclass
class DatasetConfig:
    name: str
    config_name: Optional[str]
    split: str
    problem_key: str
    answer_key: str
    validation_fraction: float
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    seed: int = 42
    total_code_executions: int = 4
    take_modulo: int = 99999
    debug_local_samples_file: Optional[str] = None


@dataclass
class PromptConfig:
    prompt_config: str
    examples_type: Optional[str] = None


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class PolicyConfig:
    model_name: str
    device: str
    dtype: str
    max_input_seq_length: int
    max_total_sequence_length: int
    train_batch_size: int
    micro_batch_size: int
    lr: float
    weight_decay: float
    max_grad_norm: float
    lora: LoRAConfig


@dataclass
class GenerationConfig:
    backend: str
    host: str
    port: int
    cuda_visible_devices: Optional[str]
    startup_timeout: int
    max_new_tokens: int
    temperature: float
    top_p: float
    stop_strings: list[str]
    gpu_memory_utilization: float
    max_model_len: int
    dtype: str
    enable_lora: bool = True
    max_lora_rank: int = 32
    max_loras: int = 1
    trust_remote_code: bool = True
    enforce_eager: bool = False
    stream_to_stdout: bool = False


@dataclass
class SandboxConfig:
    host: str = "127.0.0.1"
    port: int = 6000
    launch_local_sandbox: bool = True
    code_execution_timeout: float = 5.0
    max_code_executions: int = 4
    max_code_output_characters: int = 400
    code_begin: str = "<tool_call>"
    code_end: str = "</tool_call>"
    code_output_begin: str = "\n```output\n"
    code_output_end: str = "```\n"
    code_output_format: str = "qwen"
    add_remaining_code_executions: bool = True


@dataclass
class TrainConfig:
    dataset: DatasetConfig
    prompt: PromptConfig
    policy: PolicyConfig
    generation: GenerationConfig
    sandbox: SandboxConfig
    num_prompts_per_step: int
    num_generations_per_prompt: int
    max_rollout_turns: int
    max_steps: int
    val_period: int
    val_batch_size: int
    val_at_start: bool
    kl_coef: float
    clip_ratio: float
    seed: int
    log_dir: Path
    checkpoint_dir: Path
    print_initial_prompt: bool = False
    print_debug_rollouts: bool = False
    debug_stop_after_first_tool_call: bool = False


def _normalize_overrides(overrides: list[str]) -> list[str]:
    normalized = []
    for override in overrides:
        if override.startswith("++"):
            normalized.append(override[2:])
        elif override.startswith("+"):
            normalized.append(override[1:])
        else:
            normalized.append(override)
    return normalized


def _build_train_config(cfg: dict[str, Any]) -> TrainConfig:
    return TrainConfig(
        dataset=DatasetConfig(**cfg["dataset"]),
        prompt=PromptConfig(**cfg["prompt"]),
        policy=PolicyConfig(
            **{
                **cfg["policy"],
                "lora": LoRAConfig(**cfg["policy"]["lora"]),
            }
        ),
        generation=GenerationConfig(**cfg["generation"]),
        sandbox=SandboxConfig(**cfg["sandbox"]),
        num_prompts_per_step=int(cfg["num_prompts_per_step"]),
        num_generations_per_prompt=int(cfg["num_generations_per_prompt"]),
        max_rollout_turns=int(cfg["max_rollout_turns"]),
        max_steps=int(cfg["max_steps"]),
        val_period=int(cfg["val_period"]),
        val_batch_size=int(cfg["val_batch_size"]),
        val_at_start=bool(cfg["val_at_start"]),
        kl_coef=float(cfg["kl_coef"]),
        clip_ratio=float(cfg["clip_ratio"]),
        seed=int(cfg["seed"]),
        log_dir=Path(cfg["log_dir"]),
        checkpoint_dir=Path(cfg["checkpoint_dir"]),
        print_initial_prompt=bool(cfg.get("print_initial_prompt", False)),
        print_debug_rollouts=bool(cfg.get("print_debug_rollouts", False)),
        debug_stop_after_first_tool_call=bool(
            cfg.get("debug_stop_after_first_tool_call", False)
        ),
    )


def load_config(path: str, overrides: list[str] | None = None) -> TrainConfig:
    config_path = Path(path).resolve()
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(_normalize_overrides(overrides)))
    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    prompt_path = Path(container["prompt"]["prompt_config"])
    if not prompt_path.is_absolute():
        container["prompt"]["prompt_config"] = str((config_path.parent / prompt_path).resolve())
    debug_path = container["dataset"].get("debug_local_samples_file")
    if debug_path:
        debug_path = Path(debug_path)
        if not debug_path.is_absolute():
            container["dataset"]["debug_local_samples_file"] = str(
                (config_path.parent / debug_path).resolve()
            )
    log_dir = Path(container["log_dir"])
    if not log_dir.is_absolute():
        container["log_dir"] = str(log_dir)
    checkpoint_dir = Path(container["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        container["checkpoint_dir"] = str(checkpoint_dir)
    return _build_train_config(container)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
