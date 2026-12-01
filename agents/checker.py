"""Checker agent: reviews expert answers and returns {approved, issues}."""

from __future__ import annotations

from pydantic import BaseModel, ValidationError

from agents import parse_json, user_block
from agents.prompts import CHECKER_SYSTEM


class Issue(BaseModel):
    expert: str
    issue: str


class Review(BaseModel):
    approved: bool
    issues: list[Issue] = []

    def issues_by_expert(self, names: list[str]) -> dict[str, list[str]]:
        """Group issues by expert name (case-insensitive); unknown names are dropped."""
        lookup = {n.lower().strip(): n for n in names}
        grouped: dict[str, list[str]] = {}
        for item in self.issues:
            name = lookup.get(item.expert.lower().strip())
            if name:
                grouped.setdefault(name, []).append(item.issue)
        return grouped


def experts_block(results) -> str:
    """Format expert answers so the Checker / Answer agent can read them."""
    return "\n\n".join(f"### Expert: {r.spec.name}\n{r.answer}" for r in results)


async def check(client, question: str, history: list[dict], results,
                evidence: str = "") -> tuple[Review, str]:
    """Ask the SMART model to review. If its JSON is broken, approve (fail open)."""
    extra = experts_block(results) + (f"\n\n{evidence}" if evidence else "")
    raw = await client.ask("smart", CHECKER_SYSTEM, user_block(question, history, extra))
    try:
        review = Review.model_validate(parse_json(raw))
    except (ValueError, ValidationError):
        review = Review(approved=True, issues=[])
    if review.issues:  # issues present means not fully approved
        review.approved = False
    return review, raw
