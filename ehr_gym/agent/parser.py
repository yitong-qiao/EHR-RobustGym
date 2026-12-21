"""Parse one tool action or final-answer submission from a model response."""

from __future__ import annotations

import json
import re
from typing import Any, Tuple


ACTION_PARAMETERS = {"execute_code": {"code": str}}


def parse_llm_response(response: str) -> Tuple[str, Any]:
    text = str(response or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    final_text = text

    tagged = re.search(
        r"<(?:final_answer|answer)>\s*(.*?)\s*</(?:final_answer|answer)>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if tagged:
        if re.search(r'"action"\s*:', text):
            raise ValueError("A tool action and final answer cannot appear together")
        # Retain substantive text outside the first tag for semantic judgment.
        if text[:tagged.start()].strip() or text[tagged.end():].strip():
            return "submit", {"answer": text}
        return "submit", {"answer": tagged.group(1).strip()}

    if text.startswith("```"):
        if "\n" not in text:
            raise ValueError("Incomplete fenced response")
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    start = text.find("{")
    if start >= 0:
        try:
            value, end = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            if re.search(r'"action"\s*:', text):
                raise ValueError("Malformed tool-call JSON")
            value = None
        if isinstance(value, dict) and "action" in value:
            remainder = text[:start] + text[start + end:]
            if re.search(r'"action"\s*:', remainder):
                raise ValueError("Only one tool action is allowed per response")
            if re.search(r'<(?:final_answer|answer)>|(?im:^\s*(?:Answer|Reasoning)\s*:)', remainder, re.IGNORECASE):
                raise ValueError("A tool action and final answer cannot appear together")
            action = value.get("action")
            if action not in ACTION_PARAMETERS:
                raise ValueError(f"Unknown action: {action}")
            params = value.get("params")
            if not isinstance(params, dict):
                raise ValueError(f"{action} requires a params object")
            if {"action", "self"}.intersection(params):
                raise ValueError("Tool params cannot contain action or self")
            for name, expected_type in ACTION_PARAMETERS[action].items():
                if not isinstance(params.get(name), expected_type):
                    raise ValueError(f"{action} requires {name} as {expected_type.__name__}")
            return action, params
    # Final answers are deliberately format-agnostic. Tool actions remain structured
    # because the environment must know which function to execute.
    answer = re.sub(r"\s*<DONE>\s*$", "", final_text, flags=re.IGNORECASE).strip()
    if answer:
        return "submit", {"answer": answer}
    raise ValueError("The response is empty")
