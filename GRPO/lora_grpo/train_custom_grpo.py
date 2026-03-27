from __future__ import annotations

import argparse
import atexit
from pathlib import Path

if __package__ in {None, ""}:
    import sys

    _PACKAGE_ROOT = Path(__file__).resolve().parent
    _PARENT_DIR = _PACKAGE_ROOT.parent
    if str(_PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(_PARENT_DIR))
    __package__ = _PACKAGE_ROOT.name

from .config import TrainConfig, load_config, seed_everything
from .dataset import build_dataset_bundle
from .policy import LoraPolicy
from .prompts import load_prompt_template
from .sandbox_runtime import SandboxRuntime
from .trainer import GRPOTrainer
from .vllm_engine import HFLocalBackend, VLLMBackend


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Standalone custom GRPO trainer")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "custom_grpo.yaml"),
        help="Path to the custom GRPO YAML config",
    )
    args, overrides = parser.parse_known_args()
    return args, overrides


def print_summary(cfg: TrainConfig) -> None:
    print("Run summary:")
    print(
        f"  model={cfg.policy.model_name} | policy_device={cfg.policy.device} | "
        f"generation_backend={cfg.generation.backend}"
    )
    print(
        f"  dataset={cfg.dataset.name}:{cfg.dataset.config_name or '-'} | split={cfg.dataset.split} | "
        f"validation_fraction={cfg.dataset.validation_fraction}"
    )
    print(
        f"  train_batch={cfg.policy.train_batch_size} | prompts_per_step={cfg.num_prompts_per_step} | "
        f"gens_per_prompt={cfg.num_generations_per_prompt} | max_steps={cfg.max_steps}"
    )
    print(
        f"  log_dir={cfg.log_dir} | checkpoint_dir={cfg.checkpoint_dir} | "
        f"vllm_port={cfg.generation.port} | generation_cuda_visible_devices={cfg.generation.cuda_visible_devices}"
    )


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    seed_everything(cfg.seed)
    print_summary(cfg)

    dataset_bundle = build_dataset_bundle(cfg.dataset)
    prompt_template = load_prompt_template(
        cfg.prompt.prompt_config,
        examples_type=cfg.prompt.examples_type,
    )

    sandbox = SandboxRuntime(cfg.sandbox)
    print("Starting local sandbox...")
    sandbox.start()
    atexit.register(sandbox.stop)

    if (
        cfg.generation.backend == "vllm"
        and cfg.generation.cuda_visible_devices is None
        and str(cfg.policy.device).startswith("cuda")
    ):
        print(
            "Warning: generation.cuda_visible_devices is not set, so vLLM will likely use "
            f"the same GPU as the policy ({cfg.policy.device}). For a 14B model this is usually not viable. "
            "If you have 2 GPUs, set ++generation.cuda_visible_devices=1. "
            "If you have 1 GPU, use ++generation.backend=hf_local."
        )

    policy = LoraPolicy(cfg.policy)
    print("Loading HF policy model...")
    policy.setup()
    print("HF policy model ready.")

    if cfg.generation.backend == "hf_local":
        print("Using local HF generation backend on the same model.")
        debug_stream = bool(
            cfg.print_debug_rollouts and cfg.dataset.debug_local_samples_file
        )
        generator = HFLocalBackend(
            policy,
            stream_to_stdout=cfg.generation.stream_to_stdout or debug_stream,
        )
    elif cfg.generation.backend == "vllm":
        generator = VLLMBackend(cfg.generation, model_name=cfg.policy.model_name)
        print("Starting vLLM server...")
        generator.start()
        atexit.register(generator.stop)
        print("vLLM server ready.")
    else:
        raise ValueError(f"Unsupported generation backend: {cfg.generation.backend}")

    trainer = GRPOTrainer(
        cfg=cfg,
        policy=policy,
        generator=generator,
        sandbox=sandbox,
        prompt_template=prompt_template,
    )
    trainer.train(dataset_bundle.train, dataset_bundle.validation)


if __name__ == "__main__":
    main()
