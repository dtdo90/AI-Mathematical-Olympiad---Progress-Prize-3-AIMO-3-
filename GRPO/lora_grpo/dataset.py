from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import Dataset, load_dataset

from .config import DatasetConfig


@dataclass
class MathSample:
    problem: str
    answer: str
    task_name: str = "math"
    total_code_executions: int = 4


@dataclass
class DatasetBundle:
    train: list[MathSample]
    validation: list[MathSample]


def load_hf_split(dataset_name: str, config_name: str | None, split: str) -> Dataset:
    if config_name:
        return load_dataset(dataset_name, config_name, split=split)
    return load_dataset(dataset_name, split=split)


def format_math_example(
    example: dict,
    *,
    problem_key: str,
    answer_key: str,
    total_code_executions: int,
) -> MathSample:
    return MathSample(
        problem=str(example[problem_key]).strip(),
        answer=str(example[answer_key]).strip(),
        total_code_executions=total_code_executions,
    )


def _load_local_debug_samples(
    path: str | Path,
    *,
    total_code_executions: int,
) -> DatasetBundle:
    sample_path = Path(path)
    with open(sample_path, "rt", encoding="utf-8") as fin:
        payload = json.load(fin)

    def _to_samples(items: list[dict]) -> list[MathSample]:
        return [
            MathSample(
                problem=str(item["problem"]).strip(),
                answer=str(item["answer"]).strip(),
                total_code_executions=int(item.get("total_code_executions", total_code_executions)),
            )
            for item in items
        ]

    if isinstance(payload, dict):
        train_items = payload.get("train", [])
        val_items = payload.get("validation", train_items)
    elif isinstance(payload, list):
        train_items = payload
        val_items = payload
    else:
        raise ValueError(f"Unsupported debug sample file format: {sample_path}")

    train_samples = _to_samples(train_items)
    val_samples = _to_samples(val_items)
    if not train_samples:
        raise ValueError(f"No train samples found in debug sample file: {sample_path}")
    if not val_samples:
        val_samples = list(train_samples)
    print(f"Using local debug samples from {sample_path}")
    return DatasetBundle(train=train_samples, validation=val_samples)


def build_dataset_bundle(cfg: DatasetConfig) -> DatasetBundle:
    if cfg.debug_local_samples_file:
        bundle = _load_local_debug_samples(
            cfg.debug_local_samples_file,
            total_code_executions=cfg.total_code_executions,
        )
        train_samples = bundle.train
        val_samples = bundle.validation
        if cfg.max_train_samples is not None:
            train_samples = train_samples[: cfg.max_train_samples]
        if cfg.max_val_samples is not None:
            val_samples = val_samples[: cfg.max_val_samples]
        return DatasetBundle(train=train_samples, validation=val_samples)

    raw_train = load_hf_split(cfg.name, cfg.config_name, cfg.split)
    shuffled = raw_train.shuffle(seed=cfg.seed)
    split = shuffled.train_test_split(test_size=cfg.validation_fraction, seed=cfg.seed)
    train_split = split["train"]
    val_split = split["test"]

    if cfg.max_train_samples is not None:
        train_split = train_split.select(range(min(len(train_split), cfg.max_train_samples)))
    if cfg.max_val_samples is not None:
        val_split = val_split.select(range(min(len(val_split), cfg.max_val_samples)))

    train_samples = [
        format_math_example(
            item,
            problem_key=cfg.problem_key,
            answer_key=cfg.answer_key,
            total_code_executions=cfg.total_code_executions,
        )
        for item in train_split
    ]
    val_samples = [
        format_math_example(
            item,
            problem_key=cfg.problem_key,
            answer_key=cfg.answer_key,
            total_code_executions=cfg.total_code_executions,
        )
        for item in val_split
    ]
    return DatasetBundle(train=train_samples, validation=val_samples)
