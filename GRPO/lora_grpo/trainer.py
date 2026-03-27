from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .checkpointing import save_training_state
from .config import TrainConfig
from .dataset import MathSample
from .grpo_loss import compute_group_advantages
from .policy import LoraPolicy, PreparedBatch, TurnTrainingExample, slice_prepared_batch
from .prompts import PromptTemplate, build_initial_messages
from .rollout_env import RolloutSpec, RolloutTrace, ToolRolloutEnv
from .sandbox_runtime import SandboxRuntime
from .vllm_engine import HFLocalBackend, VLLMBackend


@dataclass
class StepMetrics:
    step: int
    mean_reward: float
    mean_advantage: float
    policy_loss: float
    kl_loss: float
    total_loss: float
    grad_norm: float
    num_traces: int
    num_turn_examples: int
    tool_calls_total: int
    traces_with_tool_calls: int


class GRPOTrainer:
    def __init__(
        self,
        cfg: TrainConfig,
        policy: LoraPolicy,
        generator: VLLMBackend,
        sandbox: SandboxRuntime,
        prompt_template: PromptTemplate,
    ):
        self.cfg = cfg
        self.policy = policy
        self.generator = generator
        self.sandbox = sandbox
        self.prompt_template = prompt_template
        self.rollout_env = ToolRolloutEnv(
            sandbox=sandbox,
            cfg=cfg.sandbox,
            max_rollout_turns=cfg.max_rollout_turns,
            debug_stop_after_first_tool_call=getattr(
                cfg, "debug_stop_after_first_tool_call", False
            ),
        )

    def print_initial_user_prompt_once(self, samples: list[MathSample]) -> None:
        if not self.cfg.print_initial_prompt:
            return
        if not samples:
            return
        messages = build_initial_messages(
            problem=samples[0].problem,
            template=self.prompt_template,
            total_code_executions=samples[0].total_code_executions,
        )
        user_message = next(
            (message["content"] for message in messages if message["role"] == "user"),
            None,
        )
        if user_message is None:
            return
        print("\nInitial user prompt:")
        print(user_message)

    def print_debug_rollouts(self, traces: list[RolloutTrace], *, phase: str, step: int) -> None:
        if not self.cfg.print_debug_rollouts:
            return
        if not self.cfg.dataset.debug_local_samples_file:
            return
        if not traces:
            return
        print(f"\nDebug rollouts [{phase} step={step}]:")
        for trace in traces:
            print(f"\n--- trace={trace.sample_id} group={trace.group_id} ---")
            print("question:")
            print(trace.problem)
            print("\nresponse:")
            print(trace.final_text or "<empty>")
            tool_outputs = [turn.tool_output for turn in trace.turns if turn.tool_output]
            if tool_outputs:
                print("\ntool output:")
                print(tool_outputs[-1])
            print(
                f"\nreward={trace.reward:.4f} predicted={trace.predicted_answer!r} "
                f"tool_calls={int(trace.metadata.get('tool_calls_used', 0))} "
                f"terminated_reason={trace.metadata.get('terminated_reason')!r} "
                f"finish_reason={trace.metadata.get('last_finish_reason')!r}"
            )

    def build_rollout_requests(self, samples: list[MathSample]) -> list[list[dict[str, str]]]:
        return [
            build_initial_messages(
                problem=sample.problem,
                template=self.prompt_template,
                total_code_executions=sample.total_code_executions,
            )
            for sample in samples
        ]

    def run_rollouts(self, samples: list[MathSample]) -> list[RolloutTrace]:
        initial_messages = self.build_rollout_requests(samples)
        specs: list[RolloutSpec] = []
        trace_id = 0
        for group_id, (sample, messages) in enumerate(zip(samples, initial_messages)):
            for _ in range(self.cfg.num_generations_per_prompt):
                specs.append(
                    RolloutSpec(
                        sample_id=trace_id,
                        group_id=group_id,
                        problem=sample.problem,
                        expected_answer=sample.answer,
                        initial_messages=messages,
                    )
                )
                trace_id += 1
        return self.rollout_env.run_episodes(
            specs,
            generator=self.generator,
            max_code_executions=self.cfg.sandbox.max_code_executions,
            max_new_tokens=self.cfg.generation.max_new_tokens,
            temperature=self.cfg.generation.temperature,
            top_p=self.cfg.generation.top_p,
            stop_strings=self.cfg.generation.stop_strings,
            take_modulo=self.cfg.dataset.take_modulo,
        )

    def build_training_examples(self, traces: list[RolloutTrace]) -> list[TurnTrainingExample]:
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        group_ids = torch.tensor([trace.group_id for trace in traces], dtype=torch.long)
        advantages = compute_group_advantages(rewards, group_ids)

        examples: list[TurnTrainingExample] = []
        for trace, advantage in zip(traces, advantages.tolist()):
            for turn in trace.turns:
                examples.append(
                    TurnTrainingExample(
                        prompt_messages=turn.prompt_messages,
                        assistant_text=turn.assistant_text,
                        reward=trace.reward,
                        advantage=float(advantage),
                        group_id=trace.group_id,
                        trace_id=trace.sample_id,
                    )
                )
        return examples

    def build_training_batch(self, traces: list[RolloutTrace]) -> PreparedBatch:
        examples = self.build_training_examples(traces)
        return self.policy.prepare_batch(examples)

    def validate(self, val_samples: list[MathSample], step: int) -> dict[str, float]:
        limit = min(len(val_samples), self.cfg.val_batch_size)
        traces = self.run_rollouts(val_samples[:limit])
        self.print_debug_rollouts(traces, phase="validation", step=step)
        rewards = [trace.reward for trace in traces]
        tool_calls_total = sum(int(trace.metadata.get("tool_calls_used", 0)) for trace in traces)
        traces_with_tool_calls = sum(
            1 for trace in traces if int(trace.metadata.get("tool_calls_used", 0)) > 0
        )
        accuracy = sum(rewards) / max(len(rewards), 1)
        print(
            f"validation step={step} accuracy={accuracy:.4f} num_rollouts={len(rewards)} "
            f"tool_traces={traces_with_tool_calls} tool_calls={tool_calls_total}"
        )
        return {
            "val_accuracy": accuracy,
            "val_num_rollouts": float(len(rewards)),
            "val_tool_calls": float(tool_calls_total),
            "val_tool_traces": float(traces_with_tool_calls),
        }

    def train_step(self, samples: list[MathSample], step: int) -> StepMetrics:
        self.policy.eval_mode()
        traces = self.run_rollouts(samples)
        self.print_debug_rollouts(traces, phase="train", step=step)
        batch = self.build_training_batch(traces)
        micro_batch_size = max(int(self.cfg.policy.micro_batch_size), 1)
        old_logprobs = self.policy.compute_logprobs_chunked(
            batch,
            chunk_size=micro_batch_size,
            disable_adapters=False,
        ).detach()
        ref_logprobs = self.policy.compute_logprobs_chunked(
            batch,
            chunk_size=micro_batch_size,
            disable_adapters=True,
        ).detach()

        self.policy.train_mode()
        self.policy.zero_grad()
        total_token_weight = batch.completion_mask.sum().clamp_min(1.0)
        policy_numerator = torch.zeros((), device=batch.input_ids.device, dtype=torch.float32)
        kl_numerator = torch.zeros((), device=batch.input_ids.device, dtype=torch.float32)

        for start in range(0, int(batch.input_ids.shape[0]), micro_batch_size):
            end = min(start + micro_batch_size, int(batch.input_ids.shape[0]))
            micro_batch = slice_prepared_batch(batch, start, end)
            micro_old_logprobs = old_logprobs[start:end]
            micro_ref_logprobs = ref_logprobs[start:end]
            micro_new_logprobs = self.policy.compute_logprobs(micro_batch, require_grad=True)

            ratio = torch.exp(micro_new_logprobs - micro_old_logprobs)
            clipped_ratio = torch.clamp(
                ratio,
                1.0 - self.cfg.clip_ratio,
                1.0 + self.cfg.clip_ratio,
            )
            advantages = micro_batch.advantages.unsqueeze(-1)
            objective = torch.minimum(ratio * advantages, clipped_ratio * advantages)
            micro_policy_numerator = -(objective * micro_batch.completion_mask).sum()
            micro_kl_numerator = (
                (micro_new_logprobs - micro_ref_logprobs) * micro_batch.completion_mask
            ).sum()
            micro_loss = (
                micro_policy_numerator + self.cfg.kl_coef * micro_kl_numerator
            ) / total_token_weight
            micro_loss.backward()

            policy_numerator = policy_numerator + micro_policy_numerator.detach()
            kl_numerator = kl_numerator + micro_kl_numerator.detach()

        backward_metrics = self.policy.finish_optimizer_step()
        policy_loss = policy_numerator / total_token_weight
        kl_loss = kl_numerator / total_token_weight
        total_loss = policy_loss + self.cfg.kl_coef * kl_loss

        if getattr(self.generator, "requires_external_adapter_reload", False):
            adapter_dir = self.cfg.log_dir / "adapters" / f"step_{step:06d}"
            self.policy.save_adapter(str(adapter_dir))
            self.generator.load_adapter("policy-lora", str(adapter_dir))

        mean_reward = sum(trace.reward for trace in traces) / max(len(traces), 1)
        mean_advantage = float(batch.advantages.mean().detach().cpu())
        tool_calls_total = sum(int(trace.metadata.get("tool_calls_used", 0)) for trace in traces)
        traces_with_tool_calls = sum(
            1 for trace in traces if int(trace.metadata.get("tool_calls_used", 0)) > 0
        )
        metrics = StepMetrics(
            step=step,
            mean_reward=mean_reward,
            mean_advantage=mean_advantage,
            policy_loss=float(policy_loss.detach().cpu()),
            kl_loss=float(kl_loss.detach().cpu()),
            total_loss=float(total_loss.detach().cpu()),
            grad_norm=backward_metrics["grad_norm"],
            num_traces=len(traces),
            num_turn_examples=int(batch.trace_ids.numel()),
            tool_calls_total=tool_calls_total,
            traces_with_tool_calls=traces_with_tool_calls,
        )
        print(
            f"step={step} reward={metrics.mean_reward:.4f} adv={metrics.mean_advantage:.4f} "
            f"policy_loss={metrics.policy_loss:.4f} kl={metrics.kl_loss:.4f} total={metrics.total_loss:.4f} "
            f"tool_traces={metrics.traces_with_tool_calls}/{metrics.num_traces} "
            f"tool_calls={metrics.tool_calls_total}"
        )
        return metrics

    def train(self, train_samples: list[MathSample], val_samples: list[MathSample]) -> None:
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.print_initial_user_prompt_once(train_samples)

        if getattr(self.generator, "requires_external_adapter_reload", False):
            initial_adapter_dir = self.cfg.log_dir / "adapters" / "initial"
            self.policy.save_adapter(str(initial_adapter_dir))
            self.generator.load_adapter("policy-lora", str(initial_adapter_dir))

        if self.cfg.val_at_start and val_samples:
            print("\n🔍 Running initial validation...")
            self.validate(val_samples, step=0)

        train_pool = list(train_samples)
        for step in range(1, self.cfg.max_steps + 1):
            sampled = random.sample(
                train_pool,
                k=min(len(train_pool), self.cfg.num_prompts_per_step),
            )
            metrics = self.train_step(sampled, step)
            if step % self.cfg.val_period == 0 and val_samples:
                self.validate(val_samples, step=step)
            save_training_state(
                step=step,
                policy=self.policy,
                checkpoint_dir=self.cfg.checkpoint_dir,
                extra_state={
                    "mean_reward": metrics.mean_reward,
                    "policy_loss": metrics.policy_loss,
                    "kl_loss": metrics.kl_loss,
                },
            )
