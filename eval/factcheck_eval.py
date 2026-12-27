"""How good is the fact check? Two questions, measured on real answers of Nexus:

1. Does it leave right answers alone?     The answers are checked as they are.
2. Does it catch wrong facts?             The same answers are checked again after
                                          changing years, numbers, names and places.

eval/factcheck_answers.json holds the questions, the answers Nexus gave, and
the changes ("errors": lists of [right, wrong] that are planted together).

Usage (from the project root):
    python eval/factcheck_eval.py                 # all answers
    python eval/factcheck_eval.py --limit 3
    python eval/factcheck_eval.py --details       # also print every verdict

It needs an AI key (about 4 calls per question) and the internet. It is slow on
purpose: Wikipedia allows 10 requests a minute without WIKI_CONTACT.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import factcheck as fc  # noqa: E402
import tools  # noqa: E402
from llm import LLMClient, load_config  # noqa: E402

DATA = ROOT / "eval" / "factcheck_answers.json"
OUT = ROOT / "eval" / "factcheck_results.json"
_articles: dict[str, dict | None] = {}
_last = 0.0


def patient_article(query: str) -> dict | None:
    """wiki_article() for a test: waits for its turn instead of giving up."""
    global _last
    pause = 0.5 if os.getenv("WIKI_CONTACT") else 6.5
    for _ in range(4):
        if query in _articles:
            break
        time.sleep(max(0.0, _last + pause - time.time(), tools._wiki_pause + 1 - time.time()))
        _last = time.time()
        try:
            _articles[query] = tools._wiki_text(query)
        except Exception as error:  # noqa: BLE001
            print(f"   Wikipedia: {error}, trying again")
    return _articles.get(query)


def check(text: str, pages: tools.SourceBook, judge: fc.Judge) -> tuple[list[fc.Verdict], int]:
    """The same steps as factcheck.check_answer(). Returns verdicts and AI calls."""
    async def steps():
        client = LLMClient(load_config())
        library = fc.Library()
        for source, body in zip(pages.sources, pages.texts):
            library.add(source["title"], source["location"], body)
        facts = await fc.split_facts(client, text)
        if facts is None:
            facts = fc.find_statements(text)
        verdicts = await fc.run_check(client, text, library, judge, True, facts)
        if client.demo:
            raise SystemExit("The AI provider is busy or the free quota is used up. Try again later.")
        return verdicts, client.stats.llm_calls
    return asyncio.run(steps())


def words(text: str) -> set[str]:
    return set(re.findall(r"[\w.,]*\w", text))


def outcome(verdicts: list[fc.Verdict], right: str, wrong: str) -> str:
    """What happened to the facts that contain the planted words."""
    planted = words(wrong) - words(right)
    results = {v.result for v in verdicts if planted & words(v.statement.text)}
    return next((r for r in ("conflict", "found", "missing") if r in results), "skipped")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--details", action="store_true", help="print every verdict")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    judge = fc.load_judge()
    if judge is None:
        raise SystemExit("The model is missing: see models/convert.py")
    fc.wiki_article, fc.MAX_SECONDS = patient_article, 3600
    cases = json.loads(DATA.read_text(encoding="utf-8"))[: args.limit or None]
    as_is: list[dict] = []
    planted: list[dict] = []
    calls = 0

    for case in cases:
        pages = tools.SourceBook()
        tools.web_search(case["question"], pages)          # what the experts would have read
        print(f"\n{case['question']}")
        for errors in [[], *case["errors"]]:
            text = case["answer"]
            for right, wrong in errors:
                if right not in text:
                    raise SystemExit(f"Not in the answer: {right}")
                text = text.replace(right, wrong, 1)
            verdicts, used = check(text, pages, judge)
            calls += used
            if not errors:
                as_is += [{"question": case["question"], **v.as_dict()} for v in verdicts]
                print("   as it is:", ", ".join(v.result for v in verdicts))
            for right, wrong in errors:
                result = outcome(verdicts, right, wrong)
                planted.append({"question": case["question"], "right": right, "wrong": wrong, "result": result})
                print(f"   {right} -> {wrong}: {result}")
            if args.details:
                for v in verdicts:
                    d = v.as_dict()
                    print(f"      [{v.result}] {d['text']}" + (f"\n         {d['source']['title']}: {d['quote']}" if d["source"] else ""))
        OUT.write_text(json.dumps({"as_is": as_is, "planted": planted}, ensure_ascii=False, indent=1), encoding="utf-8")

    def share(rows: list[dict], key: str, *values: str) -> str:
        n = sum(r[key] in values for r in rows)
        return f"{n} of {len(rows)} ({100 * n / max(1, len(rows)):.0f}%)"

    print(f"\n{len(cases)} answers, {calls} AI calls")
    print("Facts in the answers as they are")
    for label, value in (("match a source", "found"), ("not found", "missing"), ("called wrong", "conflict")):
        print(f"   {label:<22}{share(as_is, 'verdict', value)}")
    print("Planted errors")
    for label, values in (("caught", ("conflict",)), ("not found", ("missing", "skipped")), ("wrongly confirmed", ("found",))):
        print(f"   {label:<22}{share(planted, 'result', *values)}")


if __name__ == "__main__":
    main()
