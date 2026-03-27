from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

from .config import GenerationConfig
from .policy import LoraPolicy
from .rollout_env import GenerationBackend, GenerationRequest, GenerationResponse


class HFLocalBackend(GenerationBackend):
    """Use the training policy itself for local generation on a single GPU."""

    requires_external_adapter_reload = False

    def __init__(self, policy: LoraPolicy, *, stream_to_stdout: bool = False):
        self.policy = policy
        self.stream_to_stdout = stream_to_stdout

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def load_adapter(self, adapter_name: str, adapter_path: str) -> None:
        return None

    def generate_one(self, request: GenerationRequest) -> GenerationResponse:
        text, finish_reason, generated_tokens = self.policy.generate_text(
            request.messages,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_strings=request.stop_strings,
            stream_to_stdout=self.stream_to_stdout,
        )
        return GenerationResponse(
            text=text,
            token_ids=[],
            finish_reason=finish_reason,
            generated_tokens=generated_tokens,
        )

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResponse]:
        if not requests:
            return []
        if self.stream_to_stdout or len(requests) == 1:
            return [self.generate_one(request) for request in requests]

        first = requests[0]
        same_sampling_params = all(
            request.max_new_tokens == first.max_new_tokens
            and request.temperature == first.temperature
            and request.top_p == first.top_p
            for request in requests
        )
        if not same_sampling_params:
            return [self.generate_one(request) for request in requests]

        outputs = self.policy.generate_batch_text(
            [request.messages for request in requests],
            max_new_tokens=first.max_new_tokens,
            temperature=first.temperature,
            top_p=first.top_p,
            stop_strings_per_sample=[request.stop_strings for request in requests],
        )
        return [
            GenerationResponse(
                text=text,
                token_ids=[],
                finish_reason=finish_reason,
                generated_tokens=generated_tokens,
            )
            for text, finish_reason, generated_tokens in outputs
        ]


class VLLMBackend(GenerationBackend):
    """Minimal vLLM OpenAI-server manager.

    This backend favors simplicity over fast adapter refresh. `load_adapter` restarts
    the local vLLM server with the latest adapter mounted via `--lora-modules`.
    """

    def __init__(self, cfg: GenerationConfig, model_name: str):
        self.cfg = cfg
        self.model_name = model_name
        self.proc: Optional[subprocess.Popen] = None
        self.current_adapter_name: Optional[str] = None
        self.current_adapter_path: Optional[str] = None
        self.client = httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))
        self.requires_external_adapter_reload = True

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.host}:{self.cfg.port}/v1"

    def _active_model_name(self) -> str:
        return self.current_adapter_name or self.model_name

    def _server_cmd(self) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model_name,
            "--host",
            self.cfg.host,
            "--port",
            str(self.cfg.port),
            "--dtype",
            self.cfg.dtype,
            "--gpu-memory-utilization",
            str(self.cfg.gpu_memory_utilization),
            "--max-model-len",
            str(self.cfg.max_model_len),
            "--trust-remote-code",
        ]
        if self.cfg.enforce_eager:
            cmd.append("--enforce-eager")
        if self.cfg.enable_lora:
            cmd.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    str(self.cfg.max_lora_rank),
                    "--max-loras",
                    str(self.cfg.max_loras),
                ]
            )
            if self.current_adapter_name and self.current_adapter_path:
                cmd.extend(
                    [
                        "--lora-modules",
                        f"{self.current_adapter_name}={self.current_adapter_path}",
                    ]
                )
        return cmd

    def _server_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.cfg.cuda_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = self.cfg.cuda_visible_devices
        return env

    def _wait_until_ready(self) -> None:
        deadline = time.time() + self.cfg.startup_timeout
        last_error: Optional[Exception] = None
        last_log_time = 0.0
        while time.time() < deadline:
            try:
                response = self.client.get(f"{self.base_url}/models")
                if response.status_code == 200:
                    return
            except Exception as exc:  # pragma: no cover - network race
                last_error = exc
            now = time.time()
            if now - last_log_time >= 15.0:
                print(
                    f"Waiting for vLLM server at {self.base_url} to become ready... "
                    f"(model={self.model_name}, adapter={self.current_adapter_name or 'base'})"
                )
                last_log_time = now
            time.sleep(1)
        raise RuntimeError(f"vLLM server failed to start before timeout: {last_error}")

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        selected_devices = self.cfg.cuda_visible_devices or os.environ.get("CUDA_VISIBLE_DEVICES", "all-visible")
        print(
            f"Launching vLLM server on {self.cfg.host}:{self.cfg.port} "
            f"with CUDA_VISIBLE_DEVICES={selected_devices} "
            f"(adapter={self.current_adapter_name or 'base'})."
        )
        self.proc = subprocess.Popen(
            self._server_cmd(),
            env=self._server_env(),
            stdout=None,
            stderr=None,
        )
        self._wait_until_ready()

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def restart(self) -> None:
        self.stop()
        self.start()

    def load_adapter(self, adapter_name: str, adapter_path: str) -> None:
        self.current_adapter_name = adapter_name
        self.current_adapter_path = str(Path(adapter_path).resolve())
        self.restart()

    def generate_one(self, request: GenerationRequest) -> GenerationResponse:
        payload = {
            "model": self._active_model_name(),
            "messages": request.messages,
            "max_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stop": request.stop_strings,
        }
        response = self.client.post(f"{self.base_url}/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        content = choice["message"]["content"]
        if isinstance(content, list):
            text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        else:
            text = str(content)
        return GenerationResponse(
            text=text,
            token_ids=[],
            finish_reason=str(choice.get("finish_reason") or "stop"),
            generated_tokens=int(body.get("usage", {}).get("completion_tokens", 0)),
        )

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResponse]:
        return [self.generate_one(request) for request in requests]
