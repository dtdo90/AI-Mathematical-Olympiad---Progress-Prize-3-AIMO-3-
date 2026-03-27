from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .answer_utils import extract_answer, math_equal
from .code_utils import extract_code_to_execute, format_code_output
from .config import SandboxConfig
from .sandbox_runtime import SandboxRuntime


@dataclass
class ToolCall:
    code: str


@dataclass
class RolloutTurn:
    prompt_messages: list[dict[str, str]]
    assistant_text: str
    tool_call: Optional[ToolCall]
    tool_output: Optional[str]
    stop_reason: str


@dataclass
class RolloutTrace:
    sample_id: int
    group_id: int
    problem: str
    expected_answer: str
    messages: list[dict[str, str]]
    turns: list[RolloutTurn] = field(default_factory=list)
    final_text: str = ""
    predicted_answer: Optional[str] = None
    reward: float = 0.0
    done: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass
class RolloutSpec:
    sample_id: int
    group_id: int
    problem: str
    expected_answer: str
    initial_messages: list[dict[str, str]]


@dataclass
class GenerationRequest:
    messages: list[dict[str, str]]
    max_new_tokens: int
    temperature: float
    top_p: float
    stop_strings: list[str]


@dataclass
class GenerationResponse:
    text: str
    token_ids: list[int]
    finish_reason: str
    generated_tokens: int = 0


class GenerationBackend(Protocol):
    def generate_one(self, request: GenerationRequest) -> GenerationResponse: ...
    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResponse]: ...


def extract_tool_call(text: str, code_begin: str, code_end: str) -> Optional[ToolCall]:
    if code_begin not in text or code_end not in text:
        return None
    if text.rfind(code_begin) > text.rfind(code_end):
        return None
    code = extract_code_to_execute(text, code_begin, code_end)
    code = str(code).strip()
    if not code:
        return None
    return ToolCall(code=code)


def extract_final_answer(text: str) -> Optional[str]:
    return extract_answer(text)


def compute_reward(predicted: Optional[str], expected: str, take_modulo: int) -> float:
    return float(math_equal(expected, predicted, take_modulo=take_modulo))


class ToolRolloutEnv:
    def __init__(
        self,
        sandbox: SandboxRuntime,
        cfg: SandboxConfig,
        max_rollout_turns: int,
        *,
        debug_stop_after_first_tool_call: bool = False,
    ):
        self.sandbox = sandbox
        self.cfg = cfg
        self.max_rollout_turns = max_rollout_turns
        self.debug_stop_after_first_tool_call = debug_stop_after_first_tool_call

    def _combined_assistant_text(self, turns: list[RolloutTurn]) -> str:
        return "\n".join(turn.assistant_text for turn in turns)

    def _has_incomplete_tool_call(self, text: str) -> bool:
        if self.cfg.code_begin not in text:
            return False
        if self.cfg.code_end not in text:
            return True
        return text.rfind(self.cfg.code_begin) > text.rfind(self.cfg.code_end)

    def _tool_result_message(self, tool_output: str) -> dict[str, str]:
        return {
            "role": "user",
            "content": tool_output,
        }

    def _finalize_trace(
        self,
        trace: RolloutTrace,
        *,
        terminated_reason: str,
        stop_reason: Optional[str] = None,
        generated_tokens: Optional[int] = None,
        take_modulo: int,
    ) -> None:
        trace.final_text = self._combined_assistant_text(trace.turns)
        trace.predicted_answer = extract_final_answer(trace.final_text)
        trace.reward = compute_reward(trace.predicted_answer, trace.expected_answer, take_modulo)
        trace.done = True
        if terminated_reason:
            trace.metadata["terminated_reason"] = terminated_reason
        if stop_reason is not None:
            trace.metadata["last_finish_reason"] = stop_reason
        if generated_tokens is not None:
            trace.metadata["last_generated_tokens"] = generated_tokens

    def run_episodes(
        self,
        specs: list[RolloutSpec],
        generator: GenerationBackend,
        max_code_executions: int,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings: list[str],
        take_modulo: int,
    ) -> list[RolloutTrace]:
        traces: list[RolloutTrace] = []
        states: list[dict[str, object]] = []
        for spec in specs:
            messages = copy.deepcopy(spec.initial_messages)
            trace = RolloutTrace(
                sample_id=spec.sample_id,
                group_id=spec.group_id,
                problem=spec.problem,
                expected_answer=spec.expected_answer,
                messages=copy.deepcopy(messages),
            )
            traces.append(trace)
            states.append(
                {
                    "messages": messages,
                    "tool_calls_used": 0,
                    "session_id": None,
                    "turn_idx": 0,
                }
            )

        active_indices = list(range(len(specs)))
        while active_indices:
            requests = [
                GenerationRequest(
                    messages=copy.deepcopy(states[state_idx]["messages"]),
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_strings=stop_strings,
                )
                for state_idx in active_indices
            ]
            responses = (
                generator.generate_batch(requests)
                if len(requests) > 1
                else [generator.generate_one(requests[0])]
            )

            next_active_indices: list[int] = []
            for state_idx, response in zip(active_indices, responses):
                trace = traces[state_idx]
                state = states[state_idx]
                messages = state["messages"]
                turn_idx = int(state["turn_idx"]) + 1
                state["turn_idx"] = turn_idx

                assistant_text = response.text.strip()
                tool_call = extract_tool_call(assistant_text, self.cfg.code_begin, self.cfg.code_end)
                stop_reason = response.finish_reason or "stop"

                turn = RolloutTurn(
                    prompt_messages=copy.deepcopy(messages),
                    assistant_text=assistant_text,
                    tool_call=tool_call,
                    tool_output=None,
                    stop_reason=stop_reason,
                )
                trace.turns.append(turn)
                messages.append({"role": "assistant", "content": assistant_text})

                if tool_call is not None:
                    tool_calls_used = int(state["tool_calls_used"])
                    session_id = state["session_id"]
                    if tool_calls_used < max_code_executions:
                        result = self.sandbox.execute_python(tool_call.code, session_id=session_id)
                        state["session_id"] = result.session_id
                        state["tool_calls_used"] = tool_calls_used + 1
                        remaining = max(max_code_executions - int(state["tool_calls_used"]), 0)
                        execution_dict = {
                            "process_status": "completed" if result.success else "error",
                            "stdout": result.stdout if result.success else "",
                            "stderr": "" if result.success else (result.error or result.stdout),
                        }
                    else:
                        remaining = 0
                        execution_dict = {
                            "process_status": "error",
                            "stdout": "",
                            "stderr": "Code execution limit reached.\n",
                        }

                    tool_output = format_code_output(
                        execution_dict=execution_dict,
                        code_output_begin=self.cfg.code_output_begin,
                        code_output_end=self.cfg.code_output_end,
                        code_output_format=self.cfg.code_output_format,
                        remaining_code_executions=remaining if self.cfg.add_remaining_code_executions else None,
                    )
                    trace.turns[-1].tool_output = tool_output
                    messages.append(self._tool_result_message(tool_output))
                    if self.debug_stop_after_first_tool_call:
                        self._finalize_trace(
                            trace,
                            terminated_reason="debug_stop_after_first_tool_call",
                            stop_reason=stop_reason,
                            generated_tokens=response.generated_tokens,
                            take_modulo=take_modulo,
                        )
                        continue
                    if turn_idx < self.max_rollout_turns:
                        next_active_indices.append(state_idx)
                    else:
                        self._finalize_trace(
                            trace,
                            terminated_reason="max_rollout_turns",
                            stop_reason=stop_reason,
                            generated_tokens=response.generated_tokens,
                            take_modulo=take_modulo,
                        )
                    continue

                predicted = extract_final_answer(self._combined_assistant_text(trace.turns))
                if predicted is not None:
                    self._finalize_trace(
                        trace,
                        terminated_reason="final_answer",
                        stop_reason=stop_reason,
                        generated_tokens=response.generated_tokens,
                        take_modulo=take_modulo,
                    )
                    continue

                terminated_reason = "incomplete_response"
                if self._has_incomplete_tool_call(assistant_text):
                    terminated_reason = "incomplete_tool_call"
                elif stop_reason == "length":
                    terminated_reason = "length_cap_without_tool_or_answer"

                self._finalize_trace(
                    trace,
                    terminated_reason=terminated_reason,
                    stop_reason=stop_reason,
                    generated_tokens=response.generated_tokens,
                    take_modulo=take_modulo,
                )
                if stop_reason == "length":
                    print(
                        f"rollout warning: sample={trace.sample_id} turn={turn_idx} "
                        f"hit max_new_tokens without a valid tool call or boxed answer"
                    )

            active_indices = next_active_indices

        for trace, state in zip(traces, states):
            if not trace.done:
                self._finalize_trace(
                    trace,
                    terminated_reason="max_rollout_turns",
                    take_modulo=take_modulo,
                )
            trace.messages = state["messages"]
            trace.metadata.update(
                {
                    "tool_calls_used": int(state["tool_calls_used"]),
                    "sandbox_session_id": state["session_id"],
                }
            )
            session_id = state["session_id"]
            if session_id is not None:
                try:
                    self.sandbox.delete_session(session_id)
                except Exception:
                    pass

        return traces

    def run_episode(
        self,
        sample_id: int,
        group_id: int,
        problem: str,
        expected_answer: str,
        initial_messages: list[dict[str, str]],
        generator: GenerationBackend,
        max_code_executions: int,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings: list[str],
        take_modulo: int,
    ) -> RolloutTrace:
        return self.run_episodes(
            [
                RolloutSpec(
                    sample_id=sample_id,
                    group_id=group_id,
                    problem=problem,
                    expected_answer=expected_answer,
                    initial_messages=initial_messages,
                )
            ],
            generator=generator,
            max_code_executions=max_code_executions,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            take_modulo=take_modulo,
        )[0]
