from __future__ import annotations

import re
from typing import Tuple


def format_code_output(
    execution_dict,
    code_output_begin: str,
    code_output_end: str,
    code_output_format: str = "qwen",
    remaining_code_executions: int | None = None,
):
    remaining_ce_string = ""
    if remaining_code_executions is not None:
        if remaining_code_executions > 0:
            remaining_ce_string = (
                "```system\n"
                f"Remaining code executions: {remaining_code_executions}. "
                "Use them carefully.\n"
                "```\n"
            )
        else:
            remaining_ce_string = (
                "```system\n"
                "You have run out of code executions.\n"
                "```\n"
            )

    if code_output_format == "qwen":
        output = ""
        if execution_dict["stdout"]:
            output += execution_dict["stdout"]
        if execution_dict["stderr"]:
            output += execution_dict["stderr"]
        return f"{code_output_begin}{output}{code_output_end}{remaining_ce_string}"

    output = execution_dict["process_status"]
    if execution_dict["stdout"]:
        output += f"\n[stdout]\n{execution_dict['stdout']}[/stdout]"
    if execution_dict["stderr"]:
        output += f"\n[stderr]\n{execution_dict['stderr']}[/stderr]"
    return f"{code_output_begin}\n\n{output}{remaining_ce_string}{code_output_end}\n\n"


def _extract_between_separators(
    generation: str, separators: Tuple[str, str], extract_all: bool = False
):
    if extract_all:
        escaped = [re.escape(separator) for separator in separators]
        pattern = f"{escaped[0]}(.*?){escaped[1]}"
        return re.findall(pattern, generation, re.DOTALL)
    return generation.split(separators[0])[-1].split(separators[1])[0]


def extract_code_to_execute(
    generation: str, code_begin: str, code_end: str, extract_all: bool = False
):
    return _extract_between_separators(generation, (code_begin, code_end), extract_all)
