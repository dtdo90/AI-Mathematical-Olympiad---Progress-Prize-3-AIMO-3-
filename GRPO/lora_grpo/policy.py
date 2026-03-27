from __future__ import annotations

import contextlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Optional

import torch
from peft import LoraConfig, TaskType, PeftModel, get_peft_model
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from .answer_utils import extract_answer, truncate_after_answer
from .config import PolicyConfig


@dataclass
class TurnTrainingExample:
    prompt_messages: list[dict[str, str]]
    assistant_text: str
    reward: float
    advantage: float
    group_id: int
    trace_id: int


@dataclass
class PreparedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor
    advantages: torch.Tensor
    rewards: torch.Tensor
    group_ids: torch.Tensor
    trace_ids: torch.Tensor
    prompt_lengths: list[int]
    full_lengths: list[int]


def slice_prepared_batch(batch: PreparedBatch, start: int, end: int) -> PreparedBatch:
    return PreparedBatch(
        input_ids=batch.input_ids[start:end],
        attention_mask=batch.attention_mask[start:end],
        completion_mask=batch.completion_mask[start:end],
        advantages=batch.advantages[start:end],
        rewards=batch.rewards[start:end],
        group_ids=batch.group_ids[start:end],
        trace_ids=batch.trace_ids[start:end],
        prompt_lengths=batch.prompt_lengths[start:end],
        full_lengths=batch.full_lengths[start:end],
    )


class _AnswerOrStopStringCriteria(StoppingCriteria):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        prompt_length: int,
        stop_strings: list[str],
    ):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.stop_strings = [s for s in stop_strings if s]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        generated_ids = input_ids[0, self.prompt_length :]
        if generated_ids.numel() == 0:
            return False
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if any(stop_string in text for stop_string in self.stop_strings):
            return True
        return extract_answer(text) is not None


class _BatchAnswerOrStopLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        prompt_lengths: list[int],
        stop_strings_per_sample: list[list[str]],
        eos_token_id: int,
    ):
        self.tokenizer = tokenizer
        self.prompt_lengths = prompt_lengths
        self.stop_strings_per_sample = [
            [stop_string for stop_string in stop_strings if stop_string]
            for stop_strings in stop_strings_per_sample
        ]
        self.eos_token_id = eos_token_id
        self.done_flags = [False] * len(prompt_lengths)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = int(input_ids.shape[0])
        for row_idx in range(batch_size):
            if self.done_flags[row_idx]:
                scores[row_idx].fill_(-float("inf"))
                scores[row_idx, self.eos_token_id] = 0.0
                continue

            prompt_length = self.prompt_lengths[row_idx]
            generated_ids = input_ids[row_idx, prompt_length:]
            if generated_ids.numel() == 0:
                continue

            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if any(
                stop_string in text
                for stop_string in self.stop_strings_per_sample[row_idx]
            ) or extract_answer(text) is not None:
                self.done_flags[row_idx] = True
                scores[row_idx].fill_(-float("inf"))
                scores[row_idx, self.eos_token_id] = 0.0

        return scores


class LoraPolicy:
    def __init__(self, cfg: PolicyConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = self._resolve_dtype(cfg.dtype)
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[PreTrainedTokenizerBase] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
        self.trainable_params: list[nn.Parameter] = []

    def _resolve_dtype(self, name: str) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if name not in mapping:
            raise ValueError(f"Unsupported dtype: {name}")
        return mapping[name]

    def setup(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
        )
        if self.cfg.lora.enabled:
            task_type = getattr(TaskType, self.cfg.lora.task_type)
            lora_cfg = LoraConfig(
                r=self.cfg.lora.r,
                lora_alpha=self.cfg.lora.lora_alpha,
                lora_dropout=self.cfg.lora.lora_dropout,
                bias=self.cfg.lora.bias,
                task_type=task_type,
                target_modules=self.cfg.lora.target_modules,
            )
            model = get_peft_model(model, lora_cfg)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.to(self.device)
        self.model = model
        self.tokenizer = tokenizer
        self.trainable_params = [
            param for param in self.model.parameters() if param.requires_grad
        ]
        if not self.trainable_params:
            raise RuntimeError("No trainable parameters found in policy setup.")
        self.optimizer = torch.optim.AdamW(
            self.trainable_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=1_000,
        )
        trainable_count = sum(param.numel() for param in self.trainable_params)
        total_count = sum(param.numel() for param in self.model.parameters())
        print(
            f"LoRA policy ready: trainable={trainable_count:,} / total={total_count:,} "
            f"({100.0 * trainable_count / max(total_count, 1):.2f}%)"
        )

    def train_mode(self) -> None:
        assert self.model is not None
        self.model.train()

    def eval_mode(self) -> None:
        assert self.model is not None
        self.model.eval()

    @contextlib.contextmanager
    def disable_adapter(self):
        assert self.model is not None
        if hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                yield
            return
        yield

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        assert self.tokenizer is not None
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def render_prompt_inputs(self, messages: list[dict[str, str]]) -> torch.Tensor:
        assert self.tokenizer is not None
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return rendered.to(self.device)

    def prepare_batch(self, examples: list[TurnTrainingExample]) -> PreparedBatch:
        assert self.tokenizer is not None
        filtered_examples: list[TurnTrainingExample] = []
        sequences: list[list[int]] = []
        prompt_lengths: list[int] = []
        completion_masks: list[list[float]] = []

        for example in examples:
            prompt_text = self._render_prompt(example.prompt_messages)
            full_text = prompt_text + example.assistant_text
            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]
            completion_len = len(full_ids) - len(prompt_ids)
            if completion_len <= 0:
                continue
            if len(full_ids) > self.cfg.max_total_sequence_length:
                overflow = len(full_ids) - self.cfg.max_total_sequence_length
                if overflow >= len(prompt_ids) - 1:
                    continue
                prompt_ids = prompt_ids[overflow:]
                full_ids = full_ids[overflow:]
                completion_len = len(full_ids) - len(prompt_ids)
                if completion_len <= 0:
                    continue
            sequence = full_ids
            token_mask = [0.0] * (len(sequence) - 1)
            completion_start = len(prompt_ids) - 1
            for idx in range(max(completion_start, 0), len(sequence) - 1):
                token_mask[idx] = 1.0
            filtered_examples.append(example)
            sequences.append(sequence)
            prompt_lengths.append(len(prompt_ids))
            completion_masks.append(token_mask)

        if not filtered_examples:
            raise ValueError("No valid training examples survived tokenization/truncation.")

        max_len = max(len(seq) for seq in sequences)
        pad_id = self.tokenizer.pad_token_id
        input_ids = []
        attention_mask = []
        padded_completion_masks = []
        full_lengths: list[int] = []
        for seq, comp_mask in zip(sequences, completion_masks):
            padding = max_len - len(seq)
            input_ids.append(seq + [pad_id] * padding)
            attention_mask.append([1] * len(seq) + [0] * padding)
            padded_completion_masks.append(comp_mask + [0.0] * (max_len - 1 - len(comp_mask)))
            full_lengths.append(len(seq))

        return PreparedBatch(
            input_ids=torch.tensor(input_ids, dtype=torch.long, device=self.device),
            attention_mask=torch.tensor(attention_mask, dtype=torch.long, device=self.device),
            completion_mask=torch.tensor(padded_completion_masks, dtype=torch.float32, device=self.device),
            advantages=torch.tensor([ex.advantage for ex in filtered_examples], dtype=torch.float32, device=self.device),
            rewards=torch.tensor([ex.reward for ex in filtered_examples], dtype=torch.float32, device=self.device),
            group_ids=torch.tensor([ex.group_id for ex in filtered_examples], dtype=torch.long, device=self.device),
            trace_ids=torch.tensor([ex.trace_id for ex in filtered_examples], dtype=torch.long, device=self.device),
            prompt_lengths=prompt_lengths,
            full_lengths=full_lengths,
        )

    def compute_logprobs(
        self,
        batch: PreparedBatch,
        *,
        require_grad: bool = False,
        disable_adapters: bool = False,
    ) -> torch.Tensor:
        assert self.model is not None
        context = self.disable_adapter() if disable_adapters else contextlib.nullcontext()
        grad_context = contextlib.nullcontext() if require_grad else torch.no_grad()
        with context, grad_context:
            outputs = self.model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
            )
            logits = outputs.logits[:, :-1, :]
            targets = batch.input_ids[:, 1:]
            logprobs = torch.log_softmax(logits, dim=-1)
            gathered = torch.gather(logprobs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return gathered

    def compute_reference_logprobs(self, batch: PreparedBatch) -> torch.Tensor:
        return self.compute_logprobs(batch, require_grad=False, disable_adapters=True)

    def compute_logprobs_chunked(
        self,
        batch: PreparedBatch,
        *,
        chunk_size: int,
        disable_adapters: bool = False,
    ) -> torch.Tensor:
        batch_size = int(batch.input_ids.shape[0])
        if chunk_size <= 0 or batch_size <= chunk_size:
            return self.compute_logprobs(
                batch,
                require_grad=False,
                disable_adapters=disable_adapters,
            )

        chunks: list[torch.Tensor] = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            chunk = slice_prepared_batch(batch, start, end)
            chunks.append(
                self.compute_logprobs(
                    chunk,
                    require_grad=False,
                    disable_adapters=disable_adapters,
                )
            )
        return torch.cat(chunks, dim=0)

    def zero_grad(self) -> None:
        assert self.optimizer is not None
        self.optimizer.zero_grad(set_to_none=True)

    def finish_optimizer_step(self) -> dict[str, float]:
        assert self.optimizer is not None
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.trainable_params,
            self.cfg.max_grad_norm,
        )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return {"grad_norm": float(grad_norm.detach().cpu())}

    def backward_step(self, loss: torch.Tensor) -> dict[str, float]:
        self.zero_grad()
        loss.backward()
        return self.finish_optimizer_step()

    def save_adapter(self, path: str) -> None:
        assert self.model is not None
        adapter_path = Path(path)
        if adapter_path.exists():
            shutil.rmtree(adapter_path)
        adapter_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(adapter_path), safe_serialization=False)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(adapter_path))

    def load_adapter(self, path: str) -> None:
        assert self.model is not None
        adapter_path = Path(path)
        if not adapter_path.exists():
            raise FileNotFoundError(adapter_path)
        if not isinstance(self.model, PeftModel):
            raise RuntimeError("Cannot load a LoRA adapter into a non-PEFT model.")
        self.model.load_adapter(str(adapter_path), adapter_name="resume", is_trainable=True)
        self.model.set_adapter("resume")

    @torch.no_grad()
    def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings: list[str],
        stream_to_stdout: bool = False,
    ) -> tuple[str, str, int]:
        assert self.model is not None
        assert self.tokenizer is not None
        self.eval_mode()
        input_ids = self.render_prompt_inputs(messages)
        original_use_cache = getattr(self.model.config, "use_cache", None)
        if original_use_cache is not None:
            self.model.config.use_cache = True
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        stopping_criteria = StoppingCriteriaList(
            [
                _AnswerOrStopStringCriteria(
                    self.tokenizer,
                    prompt_length=input_ids.shape[1],
                    stop_strings=stop_strings,
                )
            ]
        )
        generation_error: dict[str, BaseException] = {}

        def _run_generate() -> None:
            try:
                with torch.no_grad():
                    self.model.generate(
                        input_ids=input_ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0,
                        temperature=max(temperature, 1e-5),
                        top_p=top_p,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        stopping_criteria=stopping_criteria,
                        streamer=streamer,
                    )
            except BaseException as exc:  # pragma: no cover - generation failure path
                generation_error["error"] = exc

        worker = Thread(target=_run_generate, daemon=True)
        worker.start()
        chunks: list[str] = []
        if stream_to_stdout:
            print("assistant> ", end="", flush=True)
        for chunk in streamer:
            chunks.append(chunk)
            if stream_to_stdout:
                print(chunk, end="", flush=True)
        worker.join()
        if stream_to_stdout:
            print("", flush=True)
        if generation_error:
            raise RuntimeError("HF local generation failed.") from generation_error["error"]
        if original_use_cache is not None:
            self.model.config.use_cache = original_use_cache
        text = "".join(chunks)
        raw_text = text
        for stop_string in stop_strings:
            if stop_string in text:
                text = text.split(stop_string, 1)[0] + stop_string
                break
        text = truncate_after_answer(text)
        generated_tokens = len(
            self.tokenizer(raw_text, add_special_tokens=False)["input_ids"]
        )
        finish_reason = "stop"
        if not any(stop_string in raw_text for stop_string in stop_strings):
            if generated_tokens >= max_new_tokens:
                finish_reason = "length"
            elif self.tokenizer.eos_token and raw_text.rstrip().endswith(self.tokenizer.eos_token):
                finish_reason = "eos"
        return text, finish_reason, generated_tokens

    @torch.no_grad()
    def generate_batch_text(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings_per_sample: list[list[str]],
    ) -> list[tuple[str, str, int]]:
        assert self.model is not None
        assert self.tokenizer is not None

        if len(messages_batch) == 1:
            text, finish_reason, generated_tokens = self.generate_text(
                messages_batch[0],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_strings=stop_strings_per_sample[0],
                stream_to_stdout=False,
            )
            return [(text, finish_reason, generated_tokens)]

        self.eval_mode()
        prompt_texts = [self._render_prompt(messages) for messages in messages_batch]
        tokenized = self.tokenizer(
            prompt_texts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)
        prompt_lengths = attention_mask.sum(dim=1).tolist()
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            raise RuntimeError("Tokenizer must define eos_token_id for batched generation.")

        original_use_cache = getattr(self.model.config, "use_cache", None)
        if original_use_cache is not None:
            self.model.config.use_cache = True

        logits_processor = LogitsProcessorList(
            [
                _BatchAnswerOrStopLogitsProcessor(
                    self.tokenizer,
                    prompt_lengths=prompt_lengths,
                    stop_strings_per_sample=stop_strings_per_sample,
                    eos_token_id=eos_token_id,
                )
            ]
        )

        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
            logits_processor=logits_processor,
        )

        if original_use_cache is not None:
            self.model.config.use_cache = original_use_cache

        results: list[tuple[str, str, int]] = []
        for row_idx, prompt_length in enumerate(prompt_lengths):
            generated_ids = outputs[row_idx, prompt_length:]
            raw_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            text = raw_text
            for stop_string in stop_strings_per_sample[row_idx]:
                if stop_string in text:
                    text = text.split(stop_string, 1)[0] + stop_string
                    break
            text = truncate_after_answer(text)
            generated_tokens = len(
                self.tokenizer(raw_text, add_special_tokens=False)["input_ids"]
            )
            finish_reason = "stop"
            if not any(stop_string in raw_text for stop_string in stop_strings_per_sample[row_idx]) and extract_answer(raw_text) is None:
                if generated_tokens >= max_new_tokens:
                    finish_reason = "length"
                elif eos_token_id in generated_ids.tolist():
                    finish_reason = "eos"
            results.append((text, finish_reason, generated_tokens))
        return results
