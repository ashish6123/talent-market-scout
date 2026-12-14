"""The LangGraph StateGraph: nodes, edges and the two routing decisions."""
from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (
    aggregate, analyse_batch, broaden, clarify, fetch_postings, intake, plan_search,
    review_plan, route_after_fetch, route_after_intake, write_brief,
)
from .state import ScoutState


def build_graph(store=None, checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("clarify", clarify)            # pause 1: interrupt() with 1-3 questions
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)    # pause 2 (optional): approve/edit the plan
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden", broaden)
    g.add_node("analyse_batch", analyse_batch)  # runs once per batch, in parallel via Send
    g.add_node("aggregate", aggregate)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["clarify", "plan_search"])   # decision 1: clear?
    g.add_edge("clarify", "intake")           # re-parse with the answers
    g.add_edge("plan_search", "review_plan")
    g.add_edge("review_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch,                        # decision 2: enough?
                            ["broaden", "analyse_batch", "aggregate"])
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)


def default_store(path: str = ".store/prefs.db"):
    """Long-term memory that survives across runs (SQLite file, git-ignored)."""
    from langgraph.store.sqlite import SqliteStore
    import sqlite3

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    store.setup()
    return store
