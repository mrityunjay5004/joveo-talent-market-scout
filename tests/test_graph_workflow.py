"""End-to-end LangGraph tests for routing, HITL interrupt/resume, retries, and >200 batching."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.graph import build_graph
from talent_scout.schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarificationCheck,
    HiringOutlook,
    InsightItem,
    PostingSkills,
    Recommendations,
    SearchPlan,
)


def _make_fake_postings(count: int, prefix: str = "job") -> list[dict[str, Any]]:
    return [
        {
            "id": f"{prefix}_{i}",
            "title": f"Data Analyst {prefix} #{i}",
            "company": {"display_name": f"Company {i % 10}"},
            "location": {"display_name": "Bangalore"},
            "description": "Requires SQL, Python, PostgreSQL, and Tableau.",
            "created": "2026-12-10T10:00:00Z",
            "salary_min": 800000 + (i * 1000),
            "salary_max": 1200000 + (i * 1000),
            "redirect_url": f"https://example.com/jobs/{prefix}_{i}",
        }
        for i in range(count)
    ]


class _BoundFakeLLM:
    def __init__(self, parent: FakeStructuredLLM, schema: type[Any] | None = None, tools: list[Any] | None = None) -> None:
        self.parent = parent
        self.schema = schema
        self.tools = tools

    def invoke(self, messages: list[Any]) -> Any:
        return self.parent._invoke_with(messages, schema=self.schema, tools=self.tools)


class FakeStructuredLLM:
    """Deterministic fake LLM supporting with_structured_output and bind_tools."""

    def __init__(self, ambiguous: bool = False, fail_draft: bool = False) -> None:
        self.ambiguous = ambiguous
        self.fail_draft = fail_draft

    def with_structured_output(self, schema: type[Any]) -> _BoundFakeLLM:
        return _BoundFakeLLM(self, schema=schema)

    def bind_tools(self, tools: list[Any]) -> _BoundFakeLLM:
        return _BoundFakeLLM(self, tools=tools)

    def _invoke_with(
        self,
        messages: list[Any],
        schema: type[Any] | None = None,
        tools: list[Any] | None = None,
    ) -> Any:
        if schema is ClarificationCheck:
            if self.ambiguous:
                return ClarificationCheck(
                    is_ambiguous=True,
                    reason="Role 'Engineer' and location 'Texas' are too broad.",
                    questions=[
                        "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                        "Are you targeting a specific Texas city (e.g., Austin, Dallas) or statewide?",
                    ],
                )
            return ClarificationCheck(
                is_ambiguous=False,
                reason="Role and city are specific.",
                questions=[],
            )

        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Analyst"],
                location="Bangalore",
                country_code="in",
                date_range_days=30,
                target_postings=50,
                rationale="Targeted city-level search.",
            )

        if schema is BatchAnalysis:
            # Parse batch postings from the human message JSON
            raw_text = messages[-1].content
            json_part = raw_text.split(":\n", 1)[1]
            items = json.loads(json_part)
            return BatchAnalysis(
                batch_index=0,
                posting_count=len(items),
                posting_skills=[
                    PostingSkills(posting_id=item["id"], skills=["SQL", "Python", "Postgres"])
                    for item in items
                ],
                notable_themes=["Strong demand for SQL + Python"],
            )

        if schema is BriefDraft:
            if self.fail_draft:
                raise ValueError("Simulated malformed LLM output")
            return BriefDraft(
                summary="Healthy demand for Data Analysts in Bangalore with competitive pay.",
                insights=[
                    InsightItem(
                        category="Demand & Volume",
                        finding="Active hiring across multiple employers.",
                        confidence="Medium",
                        posting_count=15,
                    ),
                    InsightItem(
                        category="Compensation",
                        finding="Competitive annual compensation.",
                        confidence="Medium",
                        posting_count=15,
                    ),
                    InsightItem(
                        category="Skills",
                        finding="SQL, Python, and PostgreSQL lead requirements.",
                        confidence="Medium",
                        posting_count=15,
                    ),
                ],
                recommendations=Recommendations(
                    suggested_title="Data Analyst",
                    salary_band="INR 800,000 - 1,200,000",
                    top_skills=["SQL", "Python", "PostgreSQL"],
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="Multiple employers competing for SQL and Python talent.",
                ),
            )

        # Tool-calling branch in fetch_postings_node
        has_tool_msg = any(getattr(m, "type", "") == "tool" for m in messages)
        if not has_tool_msg:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Bangalore",
                            "country": "in",
                            "max_days_old": 30,
                            "results_per_page": 50,
                            "page": 1,
                        },
                        "id": "call_1",
                    }
                ],
            )
        return AIMessage(content="Fetched postings successfully.")


def test_clear_request_end_to_end(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=False)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 15,
            "results": _make_fake_postings(15),
        },
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    result = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore"},
        config={"configurable": {"thread_id": "clear-run-1"}},
    )

    assert "__interrupt__" not in result
    brief = result["market_brief"]
    assert brief.role == "Data Analyst"
    assert brief.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")
    assert brief.run_notes.postings_analysed == 15
    assert brief.run_notes.questions_asked == []
    assert "# Talent Market Brief: Data Analyst" in result["markdown_brief"]


def test_ambiguous_request_hitl_interrupt_and_resume(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=True)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 12,
            "results": _make_fake_postings(12, prefix="tx"),
        },
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "hitl-run-1"}}

    paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert len(interrupt_payload["questions"]) == 2

    resumed = graph.invoke(
        Command(resume="Software Engineer in Austin, TX"),
        config=config,
    )
    assert "__interrupt__" not in resumed
    brief = resumed["market_brief"]
    assert brief.run_notes.answers_given == "Software Engineer in Austin, TX"
    assert len(brief.run_notes.questions_asked) == 2
    assert brief.run_notes.postings_analysed == 12


def test_insufficient_postings_retries_at_most_twice(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=False)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)

    call_counter = {"count": 0}

    def low_volume_adzuna(**kwargs) -> dict[str, Any]:
        call_counter["count"] += 1
        # Return only 2 unique postings per attempt -> total 6 < min_postings_threshold (10)
        return {
            "ok": True,
            "error": None,
            "count": 2,
            "results": _make_fake_postings(2, prefix=f"attempt{call_counter['count']}"),
        }

    monkeypatch.setattr("talent_scout.tools.adzuna.fetch_adzuna_page", low_volume_adzuna)

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    result = graph.invoke(
        {"role": "Quantum Compiler Architect", "location": "Boise"},
        config={"configurable": {"thread_id": "retry-run-1"}},
    )

    # 1 initial fetch + max 2 retries = 3 total fetch attempts
    assert call_counter["count"] == 3
    assert result["fetch_attempts"] == 3
    assert result["market_brief"].run_notes.postings_analysed == 6


def test_batching_over_200_postings_with_send(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=False)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 250,
            "results": _make_fake_postings(250, prefix="big"),
        },
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    result = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore"},
        config={"configurable": {"thread_id": "batch-run-1"}},
    )

    assert len(result["batches"]) == 2
    assert len(result["batches"][0]) == 200
    assert len(result["batches"][1]) == 50
    assert len(result["batch_analyses"]) == 2
    assert result["market_brief"].run_notes.postings_analysed == 250


def test_malformed_llm_brief_falls_back_gracefully(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=False, fail_draft=True)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 12,
            "results": _make_fake_postings(12, prefix="fb"),
        },
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    result = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore"},
        config={"configurable": {"thread_id": "fallback-run-1"}},
    )

    assert result["market_brief"] is not None
    assert result["market_brief"].hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")


def test_long_term_store_remembers_currency_across_threads(monkeypatch) -> None:
    fake_llm = FakeStructuredLLM(ambiguous=False)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 10,
            "results": _make_fake_postings(10, prefix="mem"),
        },
    )

    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)

    # Run 1 sets target_currency="GBP"
    graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "target_currency": "GBP"},
        config={"configurable": {"thread_id": "mem-1"}},
    )

    # Run 2 omits target_currency on a new thread -> should load GBP from InMemoryStore
    res2 = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore"},
        config={"configurable": {"thread_id": "mem-2"}},
    )
    assert res2["target_currency"] == "GBP"
    assert res2["aggregated_metrics"]["salary"]["currency"] == "GBP"


def test_llm_overconfidence_is_calibrated_and_traced(monkeypatch) -> None:
    """Even if the LLM claims High confidence on thin evidence, Python calibrates and traces IDs."""

    class OverconfidentLLM(FakeStructuredLLM):
        def _invoke_with(self, messages, schema=None, tools=None):
            if schema is BatchAnalysis:
                raw_text = messages[-1].content
                items = json.loads(raw_text.split(":\n", 1)[1])
                return BatchAnalysis(
                    batch_index=0,
                    posting_count=len(items),
                    posting_skills=[
                        PostingSkills(
                            posting_id=item["id"],
                            skills=["Rust", "SQL"] if idx < 3 else ["SQL"],
                        )
                        for idx, item in enumerate(items)
                    ],
                )
            if schema is BriefDraft:
                return BriefDraft(
                    summary="Test summary.",
                    insights=[
                        InsightItem(
                            category="Demand & Volume",
                            finding="30 postings found.",
                            confidence="High",
                            posting_count=30,
                        ),
                        InsightItem(
                            category="Compensation",
                            finding="Salary disclosed in 4 postings.",
                            confidence="High",  # LLM hallucinated High for 4/30!
                            posting_count=4,
                        ),
                        InsightItem(
                            category="Skills",
                            finding="Rust is requested in 3 postings.",
                            confidence="High",  # LLM hallucinated High for 3/30!
                            posting_count=3,
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_title="Backend Engineer",
                        salary_band="USD 120,000 - 150,000",
                        top_skills=["SQL", "Rust"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        reason="Active demand.",
                    ),
                )
            return super()._invoke_with(messages, schema=schema, tools=tools)

    postings = _make_fake_postings(30, prefix="cal")
    for idx, p in enumerate(postings):
        if idx < 3:
            p["description"] = "Requires Rust, SQL, and Backend systems."
        if idx >= 4:
            p["salary_min"] = None
            p["salary_max"] = None

    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: OverconfidentLLM())
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": 30, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": "Backend Engineer", "location": "Austin", "target_currency": "USD"},
        config={"configurable": {"thread_id": "cal-1"}},
    )
    brief = res["market_brief"]
    by_cat = {i.category: i for i in brief.insights}

    assert by_cat["Demand & Volume"].confidence == "High"
    assert len(by_cat["Demand & Volume"].supporting_posting_ids) == 30
    assert len(by_cat["Demand & Volume"].evidence_refs) == 5

    # Compensation had 4/30 (13.3%) -> calibrated down from High to Medium
    assert by_cat["Compensation"].confidence == "Medium"
    assert by_cat["Compensation"].posting_count == 4
    assert len(by_cat["Compensation"].supporting_posting_ids) == 4

    # Rust had 3/30 -> calibrated down from High to Low
    assert by_cat["Skills"].confidence == "Low"
    assert by_cat["Skills"].posting_count == 3
    assert by_cat["Skills"].supporting_posting_ids == ["cal_0", "cal_1", "cal_2"]
    assert "Low-sample caveat" in brief.recommendations.observed_salary_summary
    assert brief.recommendations.evidence_rationale != ""


import pytest


@pytest.mark.parametrize(
    "role,location,currency,total_count,disclosed_count",
    [
        ("Data Analyst", "Bangalore", "INR", 30, 5),
        ("Machine Learning Engineer", "Hyderabad", "INR", 18, 12),
        ("Backend Engineer", "Austin", "USD", 25, 20),
        ("Data Scientist", "London", "GBP", 15, 10),
        ("Niche FPGA Architect", "Boise", "USD", 4, 2),
        ("Cloud Architect", "Pune", "INR", 14, 0),
    ],
)
def test_diverse_global_scenarios(
    monkeypatch,
    role: str,
    location: str,
    currency: str,
    total_count: int,
    disclosed_count: int,
) -> None:
    postings = _make_fake_postings(total_count, prefix=role[:3].lower())
    for idx, p in enumerate(postings):
        p["title"] = f"{role} #{idx}"
        p["location"] = {"display_name": location}
        if idx >= disclosed_count:
            p["salary_min"] = None
            p["salary_max"] = None

    monkeypatch.setattr(
        "talent_scout.nodes.get_chat_model",
        lambda temperature=0.0: FakeStructuredLLM(ambiguous=False),
    )
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": total_count, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": role, "location": location, "target_currency": currency},
        config={"configurable": {"thread_id": f"scen-{role}-{location}"}},
    )
    brief = res["market_brief"]
    assert brief.role == role
    assert brief.location == location
    assert brief.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")
    assert res["aggregated_metrics"]["salary"]["currency"] == currency
    assert res["aggregated_metrics"]["salary"]["disclosed_count"] == disclosed_count

    if disclosed_count == 0:
        assert "Insufficient disclosed salary data" in brief.recommendations.salary_band
    if total_count < 10:
        assert res["fetch_attempts"] == 3  # 1 initial + 2 retries
        assert res["aggregated_metrics"]["confidence"]["demand"] == "Low"


def test_clarified_title_relevance_exclusion_and_evidence_integrity(monkeypatch) -> None:
    """Clarified role/location appears in brief title, irrelevant roles are excluded, and evidence IDs match."""
    fake_llm = FakeStructuredLLM(ambiguous=True)
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: fake_llm)

    # Mix 12 relevant postings with 3 clearly unrelated postings
    mixed_postings = _make_fake_postings(12, prefix="rel")
    for p in mixed_postings:
        p["title"] = f"Data Analyst {p['id']}"
        p["description"] = "SQL, Python, BI dashboards, and analytics."
    mixed_postings.extend(
        [
            {
                "id": "irr_nurse",
                "title": "Registered Nurse",
                "company": {"display_name": "Hospital"},
                "location": {"display_name": "Bangalore"},
                "description": "ICU patient care and clinical charting.",
                "salary_min": 500000,
                "salary_max": 600000,
                "redirect_url": "https://example.com/jobs/irr_nurse",
            },
            {
                "id": "irr_civil",
                "title": "Civil Site Supervisor",
                "company": {"display_name": "InfraCo"},
                "location": {"display_name": "Bangalore"},
                "description": "Concrete pouring and construction site supervision.",
                "salary_min": 400000,
                "salary_max": 500000,
                "redirect_url": "https://example.com/jobs/irr_civil",
            },
        ]
    )

    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": len(mixed_postings), "results": mixed_postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "clarified-relevance-1"}}

    paused = graph.invoke({"role": "Analyst", "location": "India"}, config=config)
    assert "__interrupt__" in paused

    res = graph.invoke(Command(resume="Data Analyst in Bangalore"), config=config)
    brief = res["market_brief"]

    # Clarified role & location in final brief title, original preserved in RunNotes
    assert brief.role == "Data Analyst"
    assert brief.location == "Bangalore"
    assert brief.run_notes.original_role == "Analyst"
    assert brief.run_notes.original_location == "India"
    assert brief.run_notes.postings_deduplicated == 14
    assert brief.run_notes.postings_relevant == 12
    assert brief.run_notes.postings_excluded == 2
    assert brief.run_notes.postings_analysed == 12

    # Every supporting posting ID must belong to the relevant dataset (never irr_nurse / irr_civil)
    relevant_ids = {p.id for p in res["postings"]}
    assert "irr_nurse" not in relevant_ids
    assert "irr_civil" not in relevant_ids
    for insight in brief.insights:
        assert set(insight.supporting_posting_ids).issubset(relevant_ids)
    assert "$" not in res["markdown_brief"]


def test_skill_count_description_sync_top_skills_and_outlook_consistency(monkeypatch) -> None:
    """Verify count-description sync, Low confidence for 4/49 SQL, evidence labeling, and outlook."""

    class MismatchedLLM(FakeStructuredLLM):
        def _invoke_with(self, messages, schema=None, tools=None):
            if schema is BatchAnalysis:
                raw_text = messages[-1].content
                items = json.loads(raw_text.split(":\n", 1)[1])
                return BatchAnalysis(
                    batch_index=0,
                    posting_count=len(items),
                    posting_skills=[
                        PostingSkills(
                            posting_id=item["id"],
                            skills=(
                                ["SQL", "Postgres"]
                                if idx < 4
                                else (["AI"] if idx < 10 else ["Excel"])
                            ),
                        )
                        for idx, item in enumerate(items)
                    ],
                )
            if schema is BriefDraft:
                return BriefDraft(
                    summary="Market summary.",
                    insights=[
                        InsightItem(
                            category="Demand & Volume",
                            finding="49 postings found.",
                            confidence="High",
                            posting_count=49,
                        ),
                        InsightItem(
                            category="Skills",
                            # Intentional count mismatch + multi-skill mention
                            finding="SQL is requested in 10 postings while AI is also emerging.",
                            confidence="High",
                            posting_count=10,
                        ),
                        InsightItem(
                            category="Compensation",
                            finding="5 postings disclosed salary.",
                            confidence="Medium",
                            posting_count=5,
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_title="Data Analyst",
                        salary_band="INR 1,100,000 - INR 1,950,000 annual",
                        # Include hallucinated skill 'COBOL' and variant 'Postgres'
                        top_skills=["Postgres", "SQL", "COBOL"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        # Intentional fallacy inferring Competitive from low salary disclosure
                        reason="Low salary transparency forces employers to offer competitive pay.",
                    ),
                )
            return super()._invoke_with(messages, schema=schema, tools=tools)

    postings = _make_fake_postings(49, prefix="ban")
    for idx, p in enumerate(postings):
        if 4 <= idx < 10:
            p["description"] = "Requires AI and Machine Learning."
        if idx >= 5:
            p["salary_min"] = None
            p["salary_max"] = None

    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: MismatchedLLM())
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": 49, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "target_currency": "INR"},
        config={"configurable": {"thread_id": "consistency-audit-1"}},
    )

    brief = res["market_brief"]
    md = res["markdown_brief"]

    skill_insights = [i for i in brief.insights if i.category == "Skills"]
    # Combined "SQL ... while AI ..." insight is split into 2 independent skill insights!
    assert len(skill_insights) == 2
    sql_insight = next(i for i in skill_insights if "SQL" in i.finding)
    ai_insight = next(i for i in skill_insights if "AI" in i.finding)

    assert sql_insight.posting_count == 4
    assert sql_insight.confidence == "Low"
    assert sql_insight.supporting_posting_ids == ["ban_0", "ban_1", "ban_2", "ban_3"]

    assert ai_insight.posting_count == 6
    assert ai_insight.confidence == "Medium"
    assert ai_insight.supporting_posting_ids == ["ban_4", "ban_5", "ban_6", "ban_7", "ban_8", "ban_9"]
    assert set(sql_insight.supporting_posting_ids).isdisjoint(set(ai_insight.supporting_posting_ids))

    assert "All 4 supporting postings:" in md
    assert "Showing 5 of 6 examples:" in md

    demand_insight = next(i for i in brief.insights if i.category == "Demand & Volume")
    assert len(demand_insight.supporting_posting_ids) == 49
    assert "Showing 5 of 49 examples:" in md

    # Top skills must render as separate bullets with counts + %, merge Postgres -> PostgreSQL, drop COBOL
    assert "  - PostgreSQL (4/49, 8.2%)" in md
    assert "  - SQL (4/49, 8.2%)" in md
    assert "COBOL" not in md
    assert "Observed Salary Statistics (P25–P75):" in md
    assert "Suggested Campaign Salary Band:" in md

    # Outlook must NOT rely on low salary disclosure fallacy and must include observed signals
    assert "transparency" not in brief.hiring_outlook.reason.lower()
    assert "49 relevant postings" in brief.hiring_outlook.observed_signals
    assert "Hiring Outlook (Evidence-Based Interpretation):" in md
    assert "Classification Criteria:" in md


def test_date_window_consistency_across_summary_demand_and_run_notes(monkeypatch) -> None:
    """Ensure 7-day and 30-day counts match identically across summary, demand insight, and run notes."""

    class DateDriftLLM(FakeStructuredLLM):
        def _invoke_with(self, messages, schema=None, tools=None):
            if schema is BriefDraft:
                return BriefDraft(
                    summary="Market has 99 postings in the last 30 days and 88 postings in the last 7 days.",
                    insights=[
                        InsightItem(
                            category="Demand & Volume",
                            finding="Found 99 postings in the last 30 days and 88 postings in the last 7 days.",
                            confidence="High",
                            posting_count=99,
                        ),
                        InsightItem(
                            category="Compensation",
                            finding="Disclosed in 15 postings.",
                            confidence="High",
                            posting_count=15,
                        ),
                        InsightItem(
                            category="Skills",
                            finding="SQL in 15 postings.",
                            confidence="High",
                            posting_count=15,
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_title="Data Analyst",
                        salary_band="INR 11,00,000 - INR 19,50,000",
                        top_skills=["SQL"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        reason="15 relevant postings across multiple employers.",
                    ),
                )
            return super()._invoke_with(messages, schema=schema, tools=tools)

    postings = _make_fake_postings(15, prefix="dw")
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: DateDriftLLM())
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": 15, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "target_currency": "INR"},
        config={"configurable": {"thread_id": "date-window-1"}},
    )

    brief = res["market_brief"]
    demand_insight = next(i for i in brief.insights if i.category == "Demand & Volume")
    assert "15 postings in the last 30 days" in brief.summary
    assert "15 postings in the last 7 days" in brief.summary
    assert "15 postings in the last 30 days" in demand_insight.finding
    assert "15 postings in the last 7 days" in demand_insight.finding
    assert "99 postings" not in demand_insight.finding
    assert any("last_7d=15, last_30d=15" in a for a in brief.run_notes.assumptions)


def test_recency_insight_uses_only_matching_window_posting_ids(monkeypatch) -> None:
    """7-day recency insight must report 20 postings, Medium confidence, and only the 20 recent IDs."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    recent_ts = (now - timedelta(days=2)).isoformat()
    older_ts = (now - timedelta(days=15)).isoformat()

    class RecencyInsightLLM(FakeStructuredLLM):
        def _invoke_with(self, messages, schema=None, tools=None):
            if schema is BriefDraft:
                return BriefDraft(
                    summary="49 total postings, with 20 postings in the last 7 days.",
                    insights=[
                        InsightItem(
                            category="Demand & Volume",
                            finding="49 total postings found.",
                            confidence="High",
                            posting_count=49,
                        ),
                        InsightItem(
                            category="Demand & Volume",
                            finding="20 postings in the last 7 days.",
                            confidence="High",
                            posting_count=49,
                        ),
                        InsightItem(
                            category="Compensation",
                            finding="Disclosed in 4 postings.",
                            confidence="Medium",
                            posting_count=4,
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_title="Data Analyst",
                        salary_band="INR 11,00,000 - INR 19,50,000",
                        top_skills=["SQL"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        reason="49 relevant postings across employers.",
                    ),
                )
            return super()._invoke_with(messages, schema=schema, tools=tools)

    postings = _make_fake_postings(49, prefix="rec")
    for idx, p in enumerate(postings):
        p["created"] = recent_ts if idx < 20 else older_ts

    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: RecencyInsightLLM())
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": 49, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "target_currency": "INR"},
        config={"configurable": {"thread_id": "recency-ids-1"}},
    )

    brief = res["market_brief"]
    demand_insights = [i for i in brief.insights if i.category == "Demand & Volume"]
    total_ins, rec_7d_ins = demand_insights[0], demand_insights[1]

    assert total_ins.posting_count == 49
    assert total_ins.confidence == "High"
    assert len(total_ins.supporting_posting_ids) == 49

    assert rec_7d_ins.posting_count == 20
    assert rec_7d_ins.confidence == "Medium"
    assert rec_7d_ins.supporting_posting_ids == [f"rec_{i}" for i in range(20)]


def test_outlook_distinguishes_employer_activity_from_unobserved_scarcity(monkeypatch) -> None:
    """Outlook must reject unqualified candidate-competition/scarcity claims and preserve rating."""

    class ScarcityClaimLLM(FakeStructuredLLM):
        def _invoke_with(self, messages, schema=None, tools=None):
            if schema is BriefDraft:
                return BriefDraft(
                    summary="Market summary.",
                    insights=[
                        InsightItem(
                            category="Demand & Volume",
                            finding="30 postings found.",
                            confidence="High",
                            posting_count=30,
                        ),
                        InsightItem(
                            category="Compensation",
                            finding="Disclosed in 10 postings.",
                            confidence="High",
                            posting_count=10,
                        ),
                        InsightItem(
                            category="Skills",
                            finding="SQL in 30 postings.",
                            confidence="High",
                            posting_count=30,
                        ),
                    ],
                    recommendations=Recommendations(
                        suggested_title="Data Analyst",
                        salary_band="INR 11,00,000 - INR 19,50,000",
                        top_skills=["SQL"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Hard to fill",
                        reason="Extreme talent scarcity and high candidate competition across the city.",
                    ),
                )
            return super()._invoke_with(messages, schema=schema, tools=tools)

    postings = _make_fake_postings(30, prefix="out")
    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: ScarcityClaimLLM())
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {"ok": True, "error": None, "count": 30, "results": postings},
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    res = graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "target_currency": "INR"},
        config={"configurable": {"thread_id": "outlook-activity-1"}},
    )

    outlook = res["market_brief"].hiring_outlook
    # 30 postings across 10 employers -> deterministic rating is Competitive (not Hard to fill)
    assert outlook.rating == "Competitive"
    assert "observed employer posting activity" in outlook.reason.lower()
    assert "not directly observable from postings" in outlook.reason.lower()
