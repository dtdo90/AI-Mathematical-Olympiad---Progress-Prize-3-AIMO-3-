from __future__ import annotations

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    advantages = torch.zeros_like(rewards)
    for group_id in torch.unique(group_ids):
        mask = group_ids == group_id
        group_rewards = rewards[mask]
        mean = group_rewards.mean()
        std = group_rewards.std(unbiased=False)
        advantages[mask] = (group_rewards - mean) / (std + eps)
    return advantages


def grpo_policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_ratio: float = 0.2,
) -> torch.Tensor:
    ratio = torch.exp(new_logprobs - old_logprobs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    advantages = advantages.unsqueeze(-1)
    obj = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    return -(obj * mask).sum() / mask.sum().clamp_min(1.0)


def kl_penalty(
    new_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return ((new_logprobs - ref_logprobs) * mask).sum() / mask.sum().clamp_min(1.0)


def total_grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_ratio: float,
    kl_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    policy = grpo_policy_loss(
        new_logprobs=new_logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        mask=mask,
        clip_ratio=clip_ratio,
    )
    kl = kl_penalty(new_logprobs=new_logprobs, ref_logprobs=ref_logprobs, mask=mask)
    total = policy + kl_coef * kl
    return total, {
        "policy_loss": float(policy.detach().cpu()),
        "kl_loss": float(kl.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
    }
