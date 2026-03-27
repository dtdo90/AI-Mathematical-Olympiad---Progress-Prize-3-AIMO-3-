from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class PromptTemplate:
    system_prompt: str
    user_template: str
    rendered_examples: str = ""

    def fill(self, problem: str, total_code_executions: int) -> str:
        return self.user_template.format(
            examples=self.rendered_examples,
            problem=problem,
            total_code_executions=total_code_executions,
        )


def _render_examples(config: dict[str, Any], examples_type: Optional[str]) -> str:
    if not examples_type:
        return ""
    few_shot = config.get("few_shot_examples") or {}
    example_sets = few_shot.get("sets") or {}
    selected_examples = example_sets.get(examples_type)
    if not selected_examples:
        return ""

    prefix = str(few_shot.get("prefix", ""))
    template = str(few_shot.get("template", "{problem}\n{solution}\n"))
    suffix = str(few_shot.get("suffix", ""))
    rendered = [
        template.format(
            problem=str(example["problem"]).strip(),
            solution=str(example["solution"]).strip(),
        )
        for example in selected_examples
    ]
    return prefix + "".join(rendered) + suffix


def load_prompt_template(
    prompt_config_path: str | Path,
    *,
    examples_type: Optional[str] = None,
) -> PromptTemplate:
    path = Path(prompt_config_path)
    with open(path, "rt", encoding="utf-8") as fin:
        config = yaml.safe_load(fin)
    return PromptTemplate(
        system_prompt=str(config.get("system", "")).strip(),
        user_template=str(config["user"]),
        rendered_examples=_render_examples(config, examples_type),
    )


def build_initial_messages(
    problem: str,
    template: PromptTemplate,
    *,
    total_code_executions: int,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if template.system_prompt:
        messages.append({"role": "system", "content": template.system_prompt})
    messages.append(
        {
            "role": "user",
            "content": template.fill(
                problem=problem,
                total_code_executions=total_code_executions,
            ),
        }
    )
    return messages
