"""Agents package. Small helpers shared by all agents live here."""

from __future__ import annotations

import json
import re

HISTORY_MESSAGES = 6      # how many recent chat messages agents see
HISTORY_CHARS = 500       # trim each old message to save tokens


def format_history(history: list[dict]) -> str:
    """Turn the last few chat messages into plain text for a prompt."""
    recent = history[-HISTORY_MESSAGES:]
    if not recent:
        return "(no earlier messages)"
    lines = [f"{m['role'].capitalize()}: {m['content'][:HISTORY_CHARS]}" for m in recent]
    return "\n".join(lines)


def user_block(question: str, history: list[dict], extra: str = "") -> str:
    """Standard user message: history, then the question, then extra context."""
    text = f"CHAT HISTORY (oldest first):\n{format_history(history)}\n\nQUESTION: {question}\n"
    return text + (f"\n{extra}\n" if extra else "")


def parse_json(text: str) -> dict:
    """Extract the first JSON object from an LLM reply (handles ```json fences)."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


def no_op(event: str, **data) -> None:
    """Default event handler (the UI and terminal pass their own)."""
