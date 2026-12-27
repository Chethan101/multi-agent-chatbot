"""Orchestrator: Planner -> Executor (parallel experts) -> Checker -> Answer.

A question that only needs facts gets one expert, and this expert answers the user
directly: Planner -> Expert. There is nothing to merge, and the fact check follows anyway.

Two modes for two or three experts:
- FAST (default): the Answer agent starts streaming as soon as the experts are
  done, while the Checker verifies the same expert answers IN PARALLEL. Its
  verdict arrives as a "Verified" badge or as "Checker notes" (and lowers the
  confidence) - no extra waiting for the user.
- DEEP: Checker first; flagged experts revise once; then the Answer streams.

Speed tricks used in both modes: token streaming everywhere, simple messages
answered by the Planner itself, and a web search that starts at the same time
as the Planner. A follow-up ("and who is the captain?") means nothing to a search
engine, so it is searched with the words the Planner writes first in its plan.

Run from the terminal (demo mode needs no key):
    python -m agents.pipeline "How should I plan a budget for a small startup?"
    python -m agents.pipeline "What is RAG?" --single
    python -m agents.pipeline "Compare solar vs wind" --deep --web
"""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass, field

from agents import no_op
from agents.answer import LOWER, FinalAnswer, answer_alone, answer_as, compose
from agents.checker import check
from agents.executor import ExpertResult, ToolContext, evidence_block, gather_context, revise_expert, run_team
from agents.planner import make_plan
from llm import LLMClient, Stats, load_config
from tools import doc_search

MIN_WORDS_FOR_EARLY_SEARCH = 4   # don't search the web for "hi"


@dataclass
class PipelineResult:
    answer: FinalAnswer
    mode: str                                   # "direct", "team" or "single"
    stats: Stats
    trace: list[dict] = field(default_factory=list)   # [{"agent", "output"}]
    warnings: list[str] = field(default_factory=list)
    llm_label: str = ""                         # provider actually used (or "demo")


def _result(client: LLMClient, answer, mode, trace) -> PipelineResult:
    return PipelineResult(answer=answer, mode=mode, stats=client.stats, trace=trace,
                          warnings=client.warnings, llm_label=client.mode_label)


def _answer_tokens(emit):
    return lambda text: emit("answer_token", text=text)


async def run_multi_agent(client: LLMClient, question: str, history: list[dict],
                          ctx: ToolContext, emit=no_op, fast: bool = True) -> PipelineResult:
    trace: list[dict] = []
    # Documents attached? Give the Planner the best excerpts first (no LLM call),
    # so even a one-call direct answer can use - and cite - the user's files.
    doc_excerpts = ""
    if ctx.doc_index is not None:
        doc_excerpts = await asyncio.to_thread(doc_search, question, ctx.doc_index, ctx.book)
    doc_sources = list(ctx.book.sources)          # numbered [1..k] before any web results
    if not history and len(question.split()) >= MIN_WORDS_FOR_EARLY_SEARCH:
        ctx.start_search(question)  # runs while the Planner thinks

    # 1) Planner (streams its own reply for simple messages)
    emit("planner_start")
    streamed = {"direct": False}

    def planner_answer_token(text: str) -> None:
        streamed["direct"] = True
        emit("answer_token", text=text)

    plan, raw, fell_back = await make_plan(client, question, history, ctx.available(),
                                           on_answer_token=planner_answer_token,
                                           on_plan_token=lambda t: emit("planner_token", text=t),
                                           on_search=ctx.start_reading,
                                           doc_excerpts=doc_excerpts)
    if streamed["direct"] and plan.mode == "team":
        emit("answer_reset")  # the Planner changed its mind: clear the text already shown
    note = "\n\n(JSON invalid -> fallback: one General Expert)" if fell_back else ""
    trace.append({"agent": "Planner", "output": raw + note})
    if ctx.doc_index is not None and not any("docs" in e.tools for e in plan.experts):
        for expert in plan.experts:  # the user attached files: experts must read them
            expert.tools.append("docs")
    emit("planner_done", plan=plan, fallback=fell_back)

    if plan.mode == "direct" and plan.answer.strip():   # answered by the Planner: 1 call
        used = doc_sources if re.search(r"\[\d", plan.answer) else []  # cited the excerpts?
        final = FinalAnswer(text=plan.answer.strip(), confidence="", source_list=used,
                            sources="\n".join(f"- [{i}] {s['title']} - {s['location']}"
                                              for i, s in enumerate(used, 1)))
        emit("answer_done", answer=final)
        return _result(client, final, "direct", trace)

    if plan.mode == "direct":                           # Planner forgot the reply text
        emit("answer_start")
        final = await answer_alone(client, question, history, ctx, on_token=_answer_tokens(emit))
        trace.append({"agent": "Answer (direct)", "output": final.to_markdown()})
        emit("answer_done", answer=final)
        return _result(client, final, "direct", trace)

    if fast and len(plan.experts) == 1:                 # nothing to merge: the expert answers the user
        expert = plan.experts[0]
        emit("experts_start", experts=plan.experts)
        context = await gather_context(expert, question, ctx)
        if context:
            emit("expert_tools", name=expert.name, tools=expert.tools)
        emit("answer_start")
        final = await answer_as(client, expert, question, history, context, ctx.book, _answer_tokens(emit))
        emit("expert_done", result=ExpertResult(spec=expert, answer="", context=context))
        trace.append({"agent": f"Expert: {expert.name}", "output": final.to_markdown()})
        emit("answer_done", answer=final)
        return _result(client, final, "team", trace)

    # 2) Executor: experts in parallel (each streams its tokens)
    results = await run_team(client, plan.experts, question, history, ctx, emit)
    trace += [{"agent": f"Expert: {r.spec.name}", "output": r.answer} for r in results]
    evidence = evidence_block(results)  # Checker & Answer see the same fresh data
    names = [r.spec.name for r in results]

    if fast:
        # 3+4) Checker and Answer at the same time
        emit("checker_start")
        emit("answer_start")

        async def checked():
            review, raw_review = await check(client, question, history, results, evidence)
            emit("checker_done", review=review, flagged=review.issues_by_expert(names))
            return review, raw_review

        (review, raw_review), final = await asyncio.gather(
            checked(),
            compose(client, question, history, results, ctx.book, True, evidence,
                    on_token=_answer_tokens(emit)))
        trace.append({"agent": "Checker (in parallel)", "output": raw_review})
        final.verified = review.approved
        if not review.approved:
            final.notes = [f"{i.expert}: {i.issue}" for i in review.issues]
            final.confidence = LOWER.get(final.confidence, final.confidence)
    else:
        # 3) Checker, then at most ONE revision round
        emit("checker_start")
        review, raw_review = await check(client, question, history, results, evidence)
        trace.append({"agent": "Checker", "output": raw_review})
        flagged = review.issues_by_expert(names)
        emit("checker_done", review=review, flagged=flagged)
        if flagged:
            emit("revise_start", names=list(flagged))
            jobs = [revise_expert(client, r, flagged[r.spec.name], question, history, emit)
                    if r.spec.name in flagged else asyncio.sleep(0, result=r) for r in results]
            results = list(await asyncio.gather(*jobs))
            trace += [{"agent": f"Expert (revised): {r.spec.name}", "output": r.answer}
                      for r in results if r.revised]
        # 4) Answer
        emit("answer_start")
        final = await compose(client, question, history, results, ctx.book,
                              review.approved, evidence, on_token=_answer_tokens(emit))
        final.verified = True  # checked, and flagged parts were revised
        final.notes = [f"Fixed after review - {name}: {'; '.join(issues)}"
                       for name, issues in flagged.items()]

    trace.append({"agent": "Answer", "output": final.to_markdown()})
    emit("answer_done", answer=final)
    return _result(client, final, "team", trace)


async def run_single_agent(client: LLMClient, question: str, history: list[dict],
                           ctx: ToolContext, emit=no_op, fast: bool = True) -> PipelineResult:
    """Baseline: one LLM call, no planner/team/checker (same tools)."""
    emit("answer_start")
    final = await answer_alone(client, question, history, ctx, single=True,
                               on_token=_answer_tokens(emit))
    emit("answer_done", answer=final)
    return _result(client, final, "single", [{"agent": "Single agent", "output": final.to_markdown()}])


# ---------------------------------------------------------------- terminal --
def print_event(event: str, **data) -> None:
    """Simple live log for the terminal (the answer streams word by word)."""
    if event == "answer_token":
        print(data["text"], end="", flush=True)
    elif event == "planner_done":
        plan = data["plan"]
        names = ", ".join(e.name for e in plan.experts) or "-"
        print(f"[Planner] mode={plan.mode} experts={names}" + (" (fallback)" if data["fallback"] else ""))
        if plan.mode == "direct":
            print()
    elif event == "expert_done":
        print(f"[Expert done] {data['result'].spec.name}")
    elif event == "checker_done":
        r = data["review"]
        print(f"\n[Checker] approved={r.approved} issues={len(r.issues)}")
    elif event == "revise_done":
        print(f"[Revised] {data['result'].spec.name}")
    elif event == "answer_start":
        print("[Answer] streaming...\n")
    elif event.endswith("_start"):
        print(f"[{event.replace('_start', '').capitalize()}] working...")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = " ".join(args) or "Compare renting vs buying a home: what should I consider?"
    client = LLMClient(load_config())
    ctx = ToolContext(web_enabled="--web" in sys.argv)
    runner = run_single_agent if "--single" in sys.argv else run_multi_agent

    async def go():
        return await runner(client, question, [], ctx, print_event, fast="--deep" not in sys.argv)

    result = asyncio.run(go())
    a = result.answer
    print("\n\n" + "-" * 60)
    if a.confidence:
        print(f"Confidence: {a.confidence}" + ("  | verified by Checker" if a.verified else ""))
    for n in a.notes:
        print(f"Checker note: {n}")
    if a.sources:
        print(a.sources)
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    s = result.stats
    print(f"[{result.llm_label}] mode={result.mode} calls={s.llm_calls} "
          f"time={s.seconds}s tokens~{s.approx_tokens}")


if __name__ == "__main__":
    main()
