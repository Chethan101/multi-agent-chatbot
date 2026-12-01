"""Planner agent: answers simple messages itself, or plans a team of 1-3 experts.

Output protocol (streamed):
- "DIRECT\n<reply>"  -> the reply is streamed straight to the user (1 LLM call).
- {"mode": "team", "experts": [...]}  -> JSON, validated with Pydantic.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from agents import parse_json, user_block
from agents.prompts import PLANNER_SYSTEM

ToolName = Literal["web", "docs"]
TOOL_HELP = {"docs": '"docs" (search the uploaded documents)',
             "web": '"web" (search the internet for current facts)'}
DIRECT_RE = re.compile(r"^\s*\**DIRECT\**\s*:?\s*", re.IGNORECASE)


class ExpertSpec(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    instruction: str = Field(min_length=1)
    tools: list[ToolName] = []

    @field_validator("tools", mode="before")
    @classmethod
    def keep_known_tools(cls, value):
        # LLMs sometimes invent tool names; silently drop unknown ones.
        return [t for t in (value or []) if t in TOOL_HELP]

    @field_validator("name", mode="before")
    @classmethod
    def readable_name(cls, value):
        # "finance_expert" -> "Finance Expert"
        text = str(value or "").replace("_", " ").strip()
        return text.title() if text.islower() else text


class Plan(BaseModel):
    mode: Literal["direct", "team"]
    answer: str = ""     # direct mode: the Planner's own reply (saves LLM calls)
    experts: list[ExpertSpec] = []

    @model_validator(mode="after")
    def check_team_size(self):
        if self.mode == "team":
            if not self.experts:
                raise ValueError("team mode needs at least one expert")
            self.experts = self.experts[:3]  # hard cap: max 3 experts
        return self


def fallback_plan(tools: list[str]) -> Plan:
    """Used when the Planner's JSON is broken: one general expert."""
    return Plan(mode="team", experts=[ExpertSpec(
        name="General Expert", instruction="Answer the question fully and accurately.",
        tools=tools)])


class _DirectStreamer:
    """Watches the Planner's stream; if it starts with DIRECT, forwards the rest."""

    def __init__(self, on_answer_token, on_plan_token):
        self.buffer = ""
        self.mode = ""            # "", "direct" or "team"
        self.on_answer_token = on_answer_token
        self.on_plan_token = on_plan_token

    def __call__(self, piece: str) -> None:
        if self.mode == "direct":
            self.on_answer_token(piece)
        elif self.mode == "team":
            self.on_plan_token(piece)
        else:
            self.buffer += piece
            head = self.buffer.lstrip("` \n*")
            if len(head) < 6 and "\n" not in head:
                return  # not enough text yet to decide
            if head.upper().startswith("DIRECT"):
                self.mode = "direct"
                rest = DIRECT_RE.sub("", self.buffer.lstrip("` \n"), count=1)
                if rest:
                    self.on_answer_token(rest)
            else:
                self.mode = "team"
                self.on_plan_token(self.buffer)


def parse_plan(raw: str, tools: list[str]) -> tuple[Plan, bool]:
    """Turn the Planner's full reply into a Plan. Returns (plan, used_fallback)."""
    if DIRECT_RE.match(raw.lstrip("` \n")):
        answer = DIRECT_RE.sub("", raw.lstrip("` \n"), count=1).strip()
        if answer:
            return Plan(mode="direct", answer=answer), False
    try:
        plan = Plan.model_validate(parse_json(raw))
    except (ValueError, ValidationError):
        return fallback_plan(tools), True
    seen: set[str] = set()
    for i, expert in enumerate(plan.experts, start=1):
        expert.tools = [t for t in expert.tools if t in tools]  # only real tools
        if expert.name.lower() in seen:                         # names must be unique
            expert.name = f"{expert.name} {i}"
        seen.add(expert.name.lower())
    return plan, False


async def make_plan(client, question: str, history: list[dict], tools: list[str],
                    on_answer_token=None, on_plan_token=None, doc_excerpts: str = ""):
    """Ask the SMART model for a plan (streamed). Returns (Plan, raw_reply, used_fallback)."""
    hint = ", ".join(TOOL_HELP[t] for t in tools) or "none available, always use []"
    streamer = _DirectStreamer(on_answer_token or (lambda _: None), on_plan_token or (lambda _: None))
    extra = f"DOCUMENT EXCERPTS (from the user's uploaded files):\n{doc_excerpts}" if doc_excerpts else ""
    raw = await client.stream("smart", PLANNER_SYSTEM.format(tools_hint=hint),
                              user_block(question, history, extra), streamer)
    if streamer.mode == "" and streamer.buffer and on_answer_token and DIRECT_RE.match(streamer.buffer.lstrip("` \n")):
        on_answer_token(DIRECT_RE.sub("", streamer.buffer.lstrip("` \n"), count=1))  # very short reply
    plan, fell_back = parse_plan(raw, tools)
    return plan, raw, fell_back
