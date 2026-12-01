"""LoCoMo LLM-as-judge (the paper's Figure 5 prompt) and answer parsing helpers."""
from __future__ import annotations

import re
from typing import Any

from opensomem.agent import extract_json

from .config import PROMPTS_DIR

JUDGE_TEMPLATE = (PROMPTS_DIR / "locomo_judge.txt").read_text(encoding="utf-8")
ANSWER_SYSTEM = (PROMPTS_DIR / "answer_v1.md").read_text(encoding="utf-8").strip() + "\n"
CITATION_SYSTEM = (PROMPTS_DIR / "citation_judge_v1.md").read_text(encoding="utf-8").strip() + "\n"

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    text = _THINK.sub("", text)
    # An unterminated <think> (truncated reasoning) has no answer after it.
    return re.sub(r"<think>.*", "", text, flags=re.S | re.I).strip()


def judge_prompt(question: str, gold: str, generated: str) -> str:
    return (JUDGE_TEMPLATE.replace("{question}", question).replace("{gold_answer}", gold)
            .replace("{generated_answer}", generated))


def parse_label(reply: str) -> str:
    """CORRECT | WRONG | UNPARSED. JSON ``label`` first; else exactly one bare label word in the text."""
    text = strip_think(reply)
    obj = extract_json(text)
    if obj and isinstance(obj.get("label"), str):
        lab = obj["label"].strip().strip("'\"‘’“”").upper()
        if lab in ("CORRECT", "WRONG"):
            return lab
    has_c = re.search(r"\bCORRECT\b", text) is not None
    has_w = re.search(r"\bWRONG\b", text) is not None
    if has_c != has_w:
        return "CORRECT" if has_c else "WRONG"
    return "UNPARSED"


def parse_answer(reply: str) -> str:
    """Baseline answers: the JSON ``answer`` field, or the raw text when the model ignored the format."""
    text = strip_think(reply)
    obj = extract_json(text)
    if obj and "answer" in obj:
        return str(obj["answer"]).strip()
    return text.strip()


def parse_supported(reply: str) -> bool | None:
    obj = extract_json(strip_think(reply))
    if obj is None:
        return None
    v: Any = obj.get("supported")
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None
