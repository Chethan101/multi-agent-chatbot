"""Small, free-tier friendly evaluation: single-agent vs multi-agent.

For every question in eval/questions.json it runs both modes, asks an
LLM judge (SMART model) for a 1-5 score, and saves eval/results.csv.

Usage (from the project root):
    python eval/run_eval.py                    # provider from .env / secrets
    python eval/run_eval.py --limit 5 --delay 4
    python eval/run_eval.py --provider demo    # offline smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "import agents" works when run as a script

from agents import parse_json  # noqa: E402
from agents.executor import ToolContext  # noqa: E402
from agents.pipeline import run_multi_agent, run_single_agent  # noqa: E402
from agents.prompts import JUDGE_SYSTEM  # noqa: E402
from llm import LLMClient, load_config  # noqa: E402

RUNNERS = {"single": run_single_agent, "multi": run_multi_agent}
FIELDS = ["id", "domain", "mode", "pipeline", "score", "llm_calls", "seconds",
          "approx_tokens", "llm", "judge_reason", "question"]


def judge(config, question: str, answer: str) -> tuple[int, str]:
    """LLM-as-judge: returns (score 1-5, reason). Score 0 = judge failed."""
    client = LLMClient(config)  # separate client so judge calls are not counted
    raw = asyncio.run(client.ask("smart", JUDGE_SYSTEM, f"QUESTION: {question}\nANSWER: {answer}"))
    try:
        data = parse_json(raw)
        return max(1, min(5, int(data["score"]))), str(data.get("reason", ""))[:200]
    except (ValueError, KeyError, TypeError):
        return 0, "judge reply was not valid JSON"


def run_one(config, item: dict, mode: str, web: bool, deep: bool = False) -> dict:
    client = LLMClient(config)

    async def go():  # ToolContext must be created inside the event loop
        return await RUNNERS[mode](client, item["question"], [], ToolContext(web_enabled=web), fast=not deep)

    result = asyncio.run(go())
    score, reason = judge(config, item["question"], result.answer.to_markdown())
    return {"id": item["id"], "domain": item["domain"], "mode": mode, "pipeline": result.mode,
            "score": score, "llm_calls": result.stats.llm_calls, "seconds": result.stats.seconds,
            "approx_tokens": result.stats.approx_tokens, "llm": result.llm_label,
            "judge_reason": reason, "question": item["question"]}


def summary(rows: list[dict]) -> str:
    """Markdown table: averages per mode (also handy for the README)."""
    lines = ["| Mode | Questions | Avg score (1-5) | Avg LLM calls | Avg time (s) | Avg tokens |",
             "|---|---|---|---|---|---|"]
    for mode in RUNNERS:
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        scored = [r["score"] for r in group if r["score"] > 0]
        avg = lambda key: sum(r[key] for r in group) / len(group)  # noqa: E731
        score = f"{sum(scored) / len(scored):.2f}" if scored else "n/a"
        lines.append(f"| {mode} | {len(group)} | {score} | {avg('llm_calls'):.1f} | "
                     f"{avg('seconds'):.1f} | {avg('approx_tokens'):.0f} |")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Single vs multi-agent evaluation")
    parser.add_argument("--provider", default="", help="demo, google_genai or groq")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between runs (rate limits)")
    parser.add_argument("--web", action="store_true", help="allow web search (both modes)")
    parser.add_argument("--deep", action="store_true", help="multi-agent: checker -> revise -> answer")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.csv"))
    args = parser.parse_args()

    config = load_config(provider=args.provider)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    questions = questions[: args.limit] if args.limit else questions
    print(f"Evaluating {len(questions)} questions with {config}")

    rows: list[dict] = []
    try:
        for item in questions:
            for mode in RUNNERS:
                row = run_one(config, item, mode, args.web, args.deep)
                rows.append(row)
                print(f"#{row['id']:>2} {mode:<6} score={row['score']} calls={row['llm_calls']} "
                      f"time={row['seconds']}s llm={row['llm']}")
                time.sleep(args.delay)  # be gentle with free-tier rate limits
    except KeyboardInterrupt:
        print("\nStopped early - saving partial results.")
    finally:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {args.out}\n")
        print(summary(rows))
        if any(r["llm"] == "demo" for r in rows):
            print("\nNote: some/all runs used DEMO mode - scores are placeholders, not real quality.")


if __name__ == "__main__":
    main()
