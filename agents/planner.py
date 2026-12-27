"""Planner agent: answers simple messages itself, or plans a team of 1-3 experts.

Output protocol (streamed):
- "DIRECT\n<reply>"  -> the reply is streamed straight to the user (1 LLM call).
- {"mode": "team", "search": "...", "experts": [...]}  -> JSON, validated with Pydantic.
  The web search uses "search" as soon as it has arrived, before the plan is complete.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from agents import parse_json, user_block
from agents.prompts import PLANNER_SYSTEM

ToolName = Literal["web", "docs"]
TOOL_HELP = {"docs": '"docs" (search the uploaded documents)',
             "web": '"web" (search the internet for current facts)'}
DIRECT_RE = re.compile(r"^\s*\**DIRECT\**\s*:?\s*", re.IGNORECASE)
SEARCH_RE = re.compile(r'"search"\s*:\s*("(?:[^"\\]|\\.)*")')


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
    search: str = ""     # team mode: what to type into a search engine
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


# A "direct" reply that isn't an answer: the model deferring or refusing.
# Such replies are never shown; the question goes to a research expert instead.
DEFERRAL_RE = re.compile(
    r"\b(i will|i'll|let me|i need to|i would need to|i'd need to)\s+(first\s+)?"
    r"(check|look|search|find|retrieve|verify|delegate|get back|research|browse)"
    r"|\bi\s+(do not|don't|cannot|can't|am unable to|am not able to|have no)\s+"
    r"(have\s+)?(access|browse|search|look|retrieve|provide real|real-time|internet)"
    r"|\bas an ai\b|\bknowledge cut-?off\b|\breal-time (data|information|access)\b"
    r"|\bdelegat(e|ing)\b|\{\s*\"mode\"",
    re.IGNORECASE)
HOLD_CHARS = 80   # look at this much of a direct reply before showing it


class _DirectStreamer:
    """Watches the Planner's stream. If it starts with DIRECT, forwards the
    reply - but first holds ~80 characters to catch non-answers ("I'll check").
    If it is a plan, reports the search words as soon as they are complete."""

    def __init__(self, on_answer_token, on_plan_token, on_search):
        self.buffer = ""
        self.held = ""
        self.mode = ""            # "", "holding", "direct", "deferred" or "team"
        self.on_answer_token = on_answer_token
        self.on_plan_token = on_plan_token
        self.on_search = on_search

    def _plan(self, piece: str) -> None:
        self.on_plan_token(piece)
        if self.on_search and (match := SEARCH_RE.search(self.buffer)):
            on_search, self.on_search = self.on_search, None
            try:
                on_search(json.loads(match[1], strict=False).strip())
            except ValueError:
                pass                # unreadable: the experts then search for the question itself

    def _release_or_defer(self, final: bool = False) -> None:
        if DEFERRAL_RE.search(self.held):
            self.mode = "deferred"          # never shown; pipeline switches to a team
        elif final or len(self.held) >= HOLD_CHARS:
            self.mode = "direct"
            if self.held:
                self.on_answer_token(self.held)
            self.held = ""

    def __call__(self, piece: str) -> None:
        if self.mode == "direct":
            self.on_answer_token(piece)
        elif self.mode == "team":
            self.buffer += piece
            self._plan(piece)
        elif self.mode == "holding":
            self.held += piece
            self._release_or_defer()
        elif self.mode == "":
            self.buffer += piece
            head = self.buffer.lstrip("` \n*")
            if len(head) < 6 and "\n" not in head:
                return  # not enough text yet to decide
            if head.upper().startswith("DIRECT"):
                self.mode = "holding"
                self.held = DIRECT_RE.sub("", self.buffer.lstrip("` \n"), count=1)
                self._release_or_defer()
            else:
                self.mode = "team"
                self._plan(self.buffer)

    def finish(self) -> None:
        """Stream ended: a short direct reply may still be held back."""
        if self.mode == "holding":
            self._release_or_defer(final=True)
        elif self.mode == "" and DIRECT_RE.match(self.buffer.lstrip("` \n")):
            self.mode, self.held = "holding", DIRECT_RE.sub("", self.buffer.lstrip("` \n"), count=1)
            self._release_or_defer(final=True)


TEAM_JSON_RE = re.compile(r'\{\s*"mode"\s*:\s*"team"')


def parse_plan(raw: str, tools: list[str]) -> tuple[Plan, bool]:
    """Turn the Planner's full reply into a Plan. Returns (plan, used_fallback)."""
    # Small models sometimes write "DIRECT ... I'll delegate ... {"mode": "team"...}":
    # a team plan hidden in a direct reply means the Planner wants a team.
    if DIRECT_RE.match(raw.lstrip("` \n")) and not TEAM_JSON_RE.search(raw):
        answer = DIRECT_RE.sub("", raw.lstrip("` \n"), count=1).strip()
        if answer and not DEFERRAL_RE.search(answer[:HOLD_CHARS]):
            return Plan(mode="direct", answer=answer), False
        if answer:                       # a non-answer: research it instead
            return research_plan(tools), False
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
                    on_answer_token=None, on_plan_token=None, on_search=None, doc_excerpts: str = ""):
    """Ask the SMART model for a plan (streamed). Returns (Plan, raw_reply, used_fallback)."""
    hint = ", ".join(TOOL_HELP[t] for t in tools) or "none available, always use []"
    streamer = _DirectStreamer(on_answer_token or (lambda _: None), on_plan_token or (lambda _: None), on_search)
    extra = f"DOCUMENT EXCERPTS (from the user's uploaded files):\n{doc_excerpts}" if doc_excerpts else ""
    raw = await client.stream("smart", PLANNER_SYSTEM.format(tools_hint=hint),
                              user_block(question, history, extra), streamer)
    streamer.finish()
    if streamer.mode == "deferred":   # "I'll check..." / "I can't access...": research it instead
        return research_plan(tools), raw + "\n\n(non-answer caught -> Research Analyst)", False
    plan, fell_back = parse_plan(raw, tools)
    return plan, raw, fell_back


def research_plan(tools: list[str]) -> Plan:
    """One expert that researches and answers anything (web + docs + own knowledge)."""
    return Plan(mode="team", experts=[ExpertSpec(
        name="Research Analyst",
        instruction="Research the question and answer it completely, using the web results "
                    "and your own knowledge.", tools=tools)])
