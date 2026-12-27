"""Executor: creates expert agents on the fly and runs them in parallel.

Every expert is the same FAST model with a different instruction. Before an
expert answers, the Executor runs the tools the Planner gave it (web / docs)
and passes the results in as <data> context. Experts stream their tokens, so
the UI can show them "typing" live, side by side.

Speed trick: the web search starts at the same moment as the Planner (see
pipeline.py), and the pages are opened while the Planner is still writing, so
experts usually find the results ready.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from agents import no_op, user_block
from agents.planner import ExpertSpec
from agents.prompts import DATA_RULE, EXPERT_SYSTEM, REVISE_SYSTEM
from pages import share_of
from tools import Search, SourceBook, as_data, doc_search, read_pages

MAX_EVIDENCE_CHARS = 14_000


@dataclass
class ToolContext:
    """What tools are available for this question."""
    doc_index: object = None          # rag.DocIndex or None
    web_enabled: bool = False
    region: str = "US"                # "IN": news and search results for India
    book: SourceBook = field(default_factory=SourceBook)
    search: Search | None = None      # runs in the background
    pages: asyncio.Task | None = None # what the pages say, as <data> blocks

    def available(self) -> list[str]:
        return (["docs"] if self.doc_index is not None else []) + (["web"] if self.web_enabled else [])

    def start_search(self, query: str) -> None:
        """Look for pages now; experts await the same result later."""
        if self.web_enabled and self.search is None:
            self.search = Search(query, self.region)

    def start_reading(self, words: str) -> None:
        """Open the pages, because experts will need them. words: what the Planner would type
        into a search engine. If no search is running yet, it starts with these words."""
        if self.web_enabled and self.pages is None and words:
            self.start_search(words)
            self.pages = asyncio.ensure_future(self._read(words))

    async def _read(self, words: str) -> str:
        found = await asyncio.to_thread(self.search.results)
        previews = " ".join(f"{r['title']} {r['body']}" for r in found)
        if words != self.search.query and share_of(words, previews) < 0.5:   # the question itself did not find much
            found = await asyncio.to_thread(Search(words, self.region).results) or found
        return as_data(await asyncio.to_thread(read_pages, found, f"{self.search.query} {words}"), self.book)

    async def web_results(self, question: str) -> str:
        self.start_reading(self.search.query if self.search else question)
        return await self.pages if self.pages else ""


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
