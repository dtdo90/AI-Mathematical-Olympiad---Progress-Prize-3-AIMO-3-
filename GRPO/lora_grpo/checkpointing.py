from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def save_training_state(
    step: int,
    policy: "LoraPolicy",
    checkpoint_dir: Path,
    extra_state: dict[str, Any],
) -> Path:
    checkpoint_path = checkpoint_dir / f"step_{step:06d}"
    adapter_dir = checkpoint_path / "adapter"
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(str(adapter_dir))
    torch.save(
        {
            "optimizer": policy.optimizer.state_dict(),
            "scheduler": policy.scheduler.state_dict() if policy.scheduler is not None else None,
            "step": step,
            "extra_state": extra_state,
        },
        checkpoint_path / "trainer.pt",
    )
    with open(checkpoint_path / "metadata.json", "wt", encoding="utf-8") as fout:
        json.dump({"step": step, **extra_state}, fout, indent=2)
    return checkpoint_path


def load_training_state(
    policy: "LoraPolicy",
    checkpoint_dir: Path,
) -> tuple[int, dict[str, Any]]:
    if not checkpoint_dir.exists():
        return 0, {}
    checkpoints = sorted([path for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.startswith("step_")])
    if not checkpoints:
        return 0, {}
    latest = checkpoints[-1]
    policy.load_adapter(str(latest / "adapter"))
    trainer_state = torch.load(latest / "trainer.pt", map_location="cpu")
    policy.optimizer.load_state_dict(trainer_state["optimizer"])
    if policy.scheduler is not None and trainer_state.get("scheduler") is not None:
        policy.scheduler.load_state_dict(trainer_state["scheduler"])
    return int(trainer_state["step"]), dict(trainer_state.get("extra_state", {}))
