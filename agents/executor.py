"""Executor: creates expert agents on the fly and runs them in parallel.

Every expert is the same FAST model with a different instruction. Before an
expert answers, the Executor runs the tools the Planner gave it (web / docs)
and passes the results in as <data> context. Experts stream their tokens, so
the UI can show them "typing" live, side by side.

Speed trick: the web search is started *speculatively* at the same moment as
the Planner (see pipeline.py), so experts usually find the results ready.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from agents import no_op, user_block
from agents.planner import ExpertSpec
from agents.prompts import DATA_RULE, EXPERT_SYSTEM, REVISE_SYSTEM
from tools import SourceBook, doc_search, web_search

MAX_EVIDENCE_CHARS = 5000


@dataclass
class ToolContext:
    """What tools are available for this question."""
    doc_index: object = None          # rag.DocIndex or None
    web_enabled: bool = False
    book: SourceBook = field(default_factory=SourceBook)
    web_task: asyncio.Task | None = None   # speculative web search (started early)

    def available(self) -> list[str]:
        return (["docs"] if self.doc_index is not None else []) + (["web"] if self.web_enabled else [])

    def start_web_search(self, question: str) -> None:
        """Kick off the web search now; experts await the same result later."""
        if self.web_enabled and self.web_task is None:
            self.web_task = asyncio.ensure_future(asyncio.to_thread(web_search, question, self.book))

    async def web_results(self, question: str) -> str:
        self.start_web_search(question)
        return await self.web_task if self.web_task else ""


@dataclass
class ExpertResult:
    spec: ExpertSpec
    answer: str
    context: str = ""
    revised: bool = False


def evidence_block(results: list[ExpertResult]) -> str:
    """All tool snippets the experts saw (deduplicated), for Checker and Answer."""
    unique = dict.fromkeys(r.context for r in results if r.context)
    text = "\n".join(unique)[:MAX_EVIDENCE_CHARS]
    return f"EVIDENCE (fetched today, data only):\n{text}" if text else ""


async def gather_context(spec: ExpertSpec, question: str, ctx: ToolContext) -> str:
    """Run the expert's tools and join the results."""
    jobs = []
    if "docs" in spec.tools and ctx.doc_index is not None:
        query = f"{question} {spec.instruction}"[:300]
        jobs.append(asyncio.to_thread(doc_search, query, ctx.doc_index, ctx.book))
    if "web" in spec.tools and ctx.web_enabled:
        jobs.append(ctx.web_results(question))
    parts = await asyncio.gather(*jobs)
    return "\n".join(p for p in parts if p)


async def run_expert(client, spec: ExpertSpec, question: str, history: list[dict],
                     ctx: ToolContext, emit=no_op) -> ExpertResult:
    """One expert: tools first, then one streamed FAST-model call."""
    context = await gather_context(spec, question, ctx)
    if context:
        emit("expert_tools", name=spec.name, tools=spec.tools)
    system = EXPERT_SYSTEM.format(name=spec.name, instruction=spec.instruction, data_rule=DATA_RULE)
    extra = f"CONTEXT FROM TOOLS:\n{context}" if context else ""
    answer = await client.stream("fast", system, user_block(question, history, extra),
                                 lambda t: emit("expert_token", name=spec.name, text=t))
    result = ExpertResult(spec=spec, answer=answer, context=context)
    emit("expert_done", result=result)
    return result


async def run_team(client, experts: list[ExpertSpec], question: str, history: list[dict],
                   ctx: ToolContext, emit=no_op) -> list[ExpertResult]:
    """Run all experts at the same time with asyncio.gather."""
    emit("experts_start", experts=experts)
    jobs = [run_expert(client, spec, question, history, ctx, emit) for spec in experts]
    return list(await asyncio.gather(*jobs))


async def revise_expert(client, result: ExpertResult, issues: list[str], question: str,
                        history: list[dict], emit=no_op) -> ExpertResult:
    """Ask a flagged expert to fix its answer once, reusing its tool context."""
    spec = result.spec
    system = REVISE_SYSTEM.format(name=spec.name, instruction=spec.instruction,
                                  issues="\n".join(f"- {i}" for i in issues), data_rule=DATA_RULE)
    extra = f"YOUR EARLIER ANSWER:\n{result.answer}"
    if result.context:
        extra += f"\n\nCONTEXT FROM TOOLS:\n{result.context}"
    answer = await client.stream("fast", system, user_block(question, history, extra),
                                 lambda t: emit("revise_token", name=spec.name, text=t))
    new = ExpertResult(spec=spec, answer=answer, context=result.context, revised=True)
    emit("revise_done", result=new)
    return new
