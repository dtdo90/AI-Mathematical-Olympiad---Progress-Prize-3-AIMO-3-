from __future__ import annotations

import re


def _find_braced_end(text: str, start: int) -> int | None:
    depth = 1
    for idx, char in enumerate(text[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
    return None


def _extract_braced(text: str, start: int) -> str | None:
    end = _find_braced_end(text, start)
    if end is None:
        return None
    return text[start : end - 1].strip()


def truncate_after_answer(text: str) -> str:
    boxed_match = text.rfind("\\boxed{")
    if boxed_match != -1:
        end = _find_braced_end(text, boxed_match + len("\\boxed{"))
        if end is not None:
            return text[:end]

    regex_matches = list(re.finditer(r"The final answer is (.+)$", text, re.MULTILINE))
    if regex_matches:
        return text[: regex_matches[-1].end()].rstrip()

    return text


def extract_answer(text: str) -> str | None:
    boxed_match = text.rfind("\\boxed{")
    if boxed_match != -1:
        extracted = _extract_braced(text, boxed_match + len("\\boxed{"))
        if extracted:
            return extracted

    regex_matches = re.findall(r"The final answer is (.+)$", text, re.MULTILINE)
    if regex_matches:
        return regex_matches[-1].strip()
    return None


def math_equal(gt_answer, predicted_answer, take_modulo: int | None = None) -> bool:
    if predicted_answer is None:
        return False

    if take_modulo is not None:
        try:
            return int(str(gt_answer).strip()) % take_modulo == int(str(predicted_answer).strip()) % take_modulo
        except Exception:
            return False

    return str(gt_answer).strip() == str(predicted_answer).strip()
