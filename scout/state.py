"""Typed graph state. Every field is written by exactly the nodes noted beside it."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- input ---
    request: str                      # raw hiring request, e.g. "Engineer, Texas"
    review_plan: bool                 # True = pause so the user can approve/edit the search plan

    # --- intake + clarify (Steps 1-2) ---
    parsed: dict                      # intake: ParsedRequest (role, location, country, seniority, ...)
    pending_questions: list[str]      # intake: questions to ask at the next pause
    clarifications: list[dict]        # clarify: [{"question", "answer"}] accumulated across rounds
    clarify_rounds: int               # clarify: how many times we paused to ask (max 2)
    assumptions: list[str]            # intake/plan/broaden: gaps we filled ourselves

    # --- plan + fetch (Step 3) ---
    plan: dict                        # plan_search / review_plan / broaden: SearchPlan
    fetch_attempts: int               # fetch_postings: 1 = first fetch, 2-3 = after broadening
    queries: list[str]                # fetch_postings: every tool call made, for run notes
    market_total: int                 # fetch_postings: largest "count" Adzuna reported for a query
    postings: list[dict]              # fetch_postings: all postings, deduplicated
    candidates: list[dict]            # fetch_postings: postings whose title matches the plan keywords

    # --- analyse (Step 4; written in parallel by Send branches, merged by reducers) ---
    extractions: Annotated[list[dict], operator.add]     # analyse_batch: PostingFacts per posting
    analysis_errors: Annotated[list[str], operator.add]  # analyse_batch: batches that failed

    # --- output (Step 5) ---
    stats: dict                       # aggregate: demand, salary and skill numbers
    brief: dict                       # write_brief: MarketBrief as JSON
    brief_markdown: str               # write_brief: same brief rendered for humans
    warnings: list[str]               # any node: non-fatal problems to surface in run notes


def merged(state: dict, key: str, *items: Any) -> list:
    """Return state[key] + items without mutating state (for plain list fields)."""
    return list(state.get(key) or []) + list(items)
