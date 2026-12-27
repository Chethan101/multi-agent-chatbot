"""Answer agent: writes the final reply (streamed) with sources and confidence.

Also contains the reply of an expert who works alone, the 'direct' answer
(fallback for simple questions) and the 'single-agent' baseline used for the
comparison toggle and the evaluation.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from agents import user_block
from agents.checker import experts_block
from agents.prompts import ANSWER_SYSTEM, DATA_RULE, DIRECT_SYSTEM, SINGLE_SYSTEM, SOLO_SYSTEM
from tools import SourceBook, doc_search

CONFIDENCE_RE = re.compile(r"^\W*confidence\W*\s*(high|medium|low)\W*$", re.IGNORECASE | re.MULTILINE)
LOWER = {"High": "Medium", "Medium": "Low", "Low": "Low"}


@dataclass
class FinalAnswer:
    text: str                    # answer body (no confidence line)
    confidence: str              # High / Medium / Low ("" for the Planner's quick replies)
    sources: str = ""            # markdown list of sources
    source_list: list[dict] = field(default_factory=list)  # [{title, location}]
    verified: bool | None = None # Checker verdict (None = not checked)
    notes: list[str] = field(default_factory=list)          # Checker notes (fast mode)

    def to_markdown(self) -> str:
        """Everything in one markdown string (terminal, trace and evaluation)."""
        md = self.text + (f"\n\n**Confidence:** {self.confidence}" if self.confidence else "")
        return md + (f"\n\n**Sources**\n{self.sources}" if self.sources else "")


def split_confidence(reply: str, default: str) -> tuple[str, str]:
    """Pull the 'Confidence: X' line out of a reply (fallback to default)."""
    matches = CONFIDENCE_RE.findall(reply)
    confidence = matches[-1].capitalize() if matches else default
    return CONFIDENCE_RE.sub("", reply).strip(), confidence


def finish(reply: str, book: SourceBook, default_confidence: str) -> FinalAnswer:
    text, confidence = split_confidence(reply, default_confidence)
    return FinalAnswer(text=text, confidence=confidence, sources=book.as_markdown(),
                       source_list=list(book.sources))


async def compose(client, question: str, history: list[dict], results, book: SourceBook,
                  approved: bool, evidence: str = "", on_token=None) -> FinalAnswer:
    """Merge expert answers into one final reply (SMART model, streamed)."""
    extra = experts_block(results) + (f"\n\n{evidence}" if evidence else "")
    if book.sources:
        extra += "\n\nSOURCE LIST (cite by number):\n" + book.as_markdown()
    reply = await client.stream("smart", ANSWER_SYSTEM.format(data_rule=DATA_RULE),
                                user_block(question, history, extra), on_token)
    return finish(reply, book, "High" if approved else "Medium")


async def answer_as(client, expert, question: str, history: list[dict], context: str,
                    book: SourceBook, on_token=None) -> FinalAnswer:
    """The only expert of a question writes the final reply (one call instead of three)."""
    system = SOLO_SYSTEM.format(name=expert.name, instruction=expert.instruction, data_rule=DATA_RULE)
    extra = f"CONTEXT FROM TOOLS (fetched today):\n{context}" if context else ""
    reply = await client.stream("smart", system, user_block(question, history, extra), on_token)
    return finish(reply, book, "Medium")


async def answer_alone(client, question: str, history: list[dict], ctx, single: bool = False,
                       on_token=None) -> FinalAnswer:
    """One call answers everything: 'direct' fallback, or the single-agent baseline.

    Documents (and, if enabled, the web) are still searched - no LLM call -
    so single and multi-agent modes are compared on the same information.
    """
    parts = [await asyncio.to_thread(doc_search, question, ctx.doc_index, ctx.book)] \
        if ctx.doc_index is not None else []
    if single and ctx.web_enabled:
        parts.append(await ctx.web_results(question))
    context = "\n".join(p for p in parts if p)
    system = (SINGLE_SYSTEM if single else DIRECT_SYSTEM).format(data_rule=DATA_RULE)
    extra = f"CONTEXT FROM TOOLS (fetched today):\n{context}" if context else ""
    reply = await client.stream("smart", system, user_block(question, history, extra), on_token)
    return finish(reply, ctx.book, "Medium")
