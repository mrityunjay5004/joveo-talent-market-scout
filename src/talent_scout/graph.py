"""LangGraph StateGraph construction, routing functions, and checkpointer wiring."""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from talent_scout.config import get_settings
from talent_scout.nodes import (
    analyze_batch_node,
    ask_user_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    plan_search_node,
    prepare_batches_node,
    synthesize_brief_node,
)
from talent_scout.state import AgentState


def route_after_clarify(state: AgentState) -> Literal["ask_user", "plan_search"]:
    """Route to HITL pause if ambiguous, otherwise skip straight to search planning."""
    if state.get("is_ambiguous"):
        return "ask_user"
    return "plan_search"


def route_after_fetch(state: AgentState) -> Literal["broaden_search", "prepare_batches"]:
    """Retry with a broadened search at most twice if too few postings were retrieved."""
    settings = get_settings()
    postings = state.get("postings") or []
    attempts = state.get("fetch_attempts", 1)

    # Initial fetch is attempt 1; allow up to max_fetch_retries (2) additional retries -> max 3 total.
    if len(postings) < settings.min_postings_threshold and attempts <= settings.max_fetch_retries:
        return "broaden_search"
    return "prepare_batches"


def route_batches(state: AgentState) -> list[Send] | Literal["synthesize_brief"]:
    """Fan out each batch of <=200 postings to parallel analyze_batch workers via Send."""
    batches = state.get("batches") or []
    if not batches:
        return "synthesize_brief"

    return [
        Send("analyze_batch", {"batch_index": idx, "batch_postings": batch})
        for idx, batch in enumerate(batches)
    ]


def build_graph(
    checkpointer: MemorySaver | None = None,
    store: InMemoryStore | None = None,
):
    """Build and compile the Talent Market Scout LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("prepare_batches", prepare_batches_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("synthesize_brief", synthesize_brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "clarify")

    builder.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {
            "ask_user": "ask_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("ask_user", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")

    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "prepare_batches": "prepare_batches",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")

    builder.add_conditional_edges(
        "prepare_batches",
        route_batches,
        ["analyze_batch", "synthesize_brief"],
    )
    builder.add_edge("analyze_batch", "synthesize_brief")
    builder.add_edge("synthesize_brief", END)

    effective_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    effective_store = store if store is not None else InMemoryStore()

    return builder.compile(
        checkpointer=effective_checkpointer,
        store=effective_store,
    )
