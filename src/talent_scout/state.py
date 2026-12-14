"""Typed LangGraph state definitions for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from talent_scout.schemas import (
    BatchAnalysis,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


class AgentState(TypedDict, total=False):
    """Primary typed state passed through the LangGraph StateGraph.

    Fields are grouped by lifecycle stage:
    1. Intake: user-provided hiring request parameters.
    2. Clarification (HITL): ambiguity detection, questions, and resumed answers.
    3. Search & Fetch: structured SearchPlan, retry counter, raw & deduplicated postings.
    4. Batched Analysis: batch chunks, parallel Send outputs, aggregated metrics.
    5. Output & Audit: final MarketBrief, Markdown string, run notes, and error log.
    """

    # 1. Intake
    role: str
    location: str
    seniority: str | None
    work_mode: Literal["remote", "hybrid", "on-site", "any"] | None
    target_currency: str | None
    additional_context: str | None

    # 2. Clarification (Human-in-the-Loop)
    is_ambiguous: bool
    ambiguity_reason: str | None
    clarifying_questions: list[str]
    clarification_answers: str | None
    clarified_role: str | None
    clarified_location: str | None

    # 3. Search & Fetch
    search_plan: SearchPlan | None
    fetch_attempts: int
    raw_postings: list[dict[str, Any]]
    postings: list[JobPosting]
    raw_count: int
    duplicates_removed: int
    deduped_count: int
    excluded_count: int
    excluded_reasons: list[str]

    # 4. Batched Analysis (Send API accumulates into batch_analyses)
    batches: list[list[dict[str, Any]]]
    batch_analyses: Annotated[list[BatchAnalysis], operator.add]
    aggregated_metrics: dict[str, Any]

    # 5. Output & Audit
    market_brief: MarketBrief | None
    markdown_brief: str | None
    run_notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


class BatchWorkerState(TypedDict):
    """State payload dispatched to each parallel analyze_batch node via Send."""

    batch_index: int
    batch_postings: list[dict[str, Any]]
