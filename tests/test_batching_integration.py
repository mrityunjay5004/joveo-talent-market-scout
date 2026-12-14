"""End-to-end integration test for >200 posting batching via LangGraph Send."""

from __future__ import annotations

import json
import statistics
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from talent_scout.graph import build_graph
from talent_scout.schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarificationCheck,
    HiringOutlook,
    InsightItem,
    MarketBrief,
    PostingSkills,
    Recommendations,
    SearchPlan,
)


def generate_250_synthetic_postings() -> list[dict[str, Any]]:
    """Generate 250 unique, realistic synthetic job postings with varied salaries and skills."""
    employers = ["Acme Data", "Northstar AI", "Vertex Analytics", "Cascade Tech", "Orion Labs"]
    postings: list[dict[str, Any]] = []

    for i in range(250):
        # 200 postings disclose salary (100,000 + i*500 USD annual); 50 omit salary (80% disclosure)
        has_salary = i < 200
        sal_min = float(100_000 + i * 500) if has_salary else None
        sal_max = float(120_000 + i * 500) if has_salary else None

        # Skills:
        # - Every posting mentions SQL
        # - First 150 mention Postgres / PostgreSQL (variants)
        # - First 100 mention Python
        # - Postings 200..249 (in batch 1) also mention dbt
        skills_text = ["SQL"]
        if i < 150:
            skills_text.append("Postgres" if i % 2 == 0 else "PostgreSQL")
        if i < 100:
            skills_text.append("Python")
        if i >= 200:
            skills_text.append("dbt")

        postings.append(
            {
                "id": f"syn_{i:03d}",
                "title": f"Senior Data Engineer #{i:03d}",
                "company": {"display_name": employers[i % len(employers)]},
                "location": {"display_name": "Austin, TX"},
                "description": f"Role requires {', '.join(skills_text)}.",
                "created": "2026-12-10T12:00:00Z",
                "salary_min": sal_min,
                "salary_max": sal_max,
                "redirect_url": f"https://synthetic.local/jobs/syn_{i:03d}",
            }
        )

    return postings


class _BoundIntegrationLLM:
    def __init__(self, parent: BatchingIntegrationLLM, schema: type[Any] | None = None) -> None:
        self.parent = parent
        self.schema = schema

    def invoke(self, messages: list[Any]) -> Any:
        return self.parent._invoke(messages, schema=self.schema)


class BatchingIntegrationLLM:
    """Deterministic LLM stub that parses real batch payloads without mocking graph/Send."""

    def __init__(self) -> None:
        self.batch_calls: list[tuple[int, int]] = []

    def with_structured_output(self, schema: type[Any]) -> _BoundIntegrationLLM:
        return _BoundIntegrationLLM(self, schema=schema)

    def bind_tools(self, tools: list[Any]) -> _BoundIntegrationLLM:
        return _BoundIntegrationLLM(self, schema=None)

    def _invoke(self, messages: list[Any], schema: type[Any] | None = None) -> Any:
        if schema is ClarificationCheck:
            return ClarificationCheck(
                is_ambiguous=False,
                reason="Role and city are specific.",
                questions=[],
            )

        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Senior Data Engineer"],
                location="Austin, TX",
                country_code="us",
                date_range_days=30,
                target_postings=250,
                rationale="Fetch 250 postings for batching integration test.",
            )

        if schema is BatchAnalysis:
            header, raw_json = messages[-1].content.split(":\n", 1)
            batch_idx = int(header.split("#")[1].split(" ")[0])
            items = json.loads(raw_json)
            self.batch_calls.append((batch_idx, len(items)))

            posting_skills: list[PostingSkills] = []
            for item in items:
                desc = item["description"]
                extracted: list[str] = ["SQL"]
                if "Postgres" in desc or "PostgreSQL" in desc:
                    # Intentionally include variant to test canonicalization across batches
                    extracted.append("Postgres" if "Postgres," in desc or "Postgres." in desc else "PostgreSQL")
                if "Python" in desc:
                    extracted.append("Python")
                if "dbt" in desc:
                    extracted.append("dbt")
                posting_skills.append(PostingSkills(posting_id=item["id"], skills=extracted))

            return BatchAnalysis(
                batch_index=batch_idx,
                posting_count=len(items),
                posting_skills=posting_skills,
                notable_themes=[f"Batch {batch_idx} processed {len(items)} postings"],
            )

        if schema is BriefDraft:
            return BriefDraft(
                summary="High-volume Senior Data Engineer market in Austin, TX with 250 active postings.",
                insights=[
                    InsightItem(
                        category="Demand & Volume",
                        finding="250 active postings across 5 major employers.",
                        confidence="High",
                        posting_count=250,
                    ),
                    InsightItem(
                        category="Compensation",
                        finding="200 of 250 postings disclose annual USD salaries.",
                        confidence="High",
                        posting_count=200,
                    ),
                    InsightItem(
                        category="Skills",
                        finding="SQL, PostgreSQL, Python, and dbt are the most requested skills.",
                        confidence="High",
                        posting_count=250,
                    ),
                ],
                recommendations=Recommendations(
                    suggested_title="Senior Data Engineer",
                    salary_band="USD 134,875 - 184,625 annual",
                    top_skills=["SQL", "PostgreSQL", "Python", "dbt"],
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="250 open roles across multiple employers competing for data engineering talent.",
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
                            "what": "Senior Data Engineer",
                            "where": "Austin, TX",
                            "country": "us",
                            "max_days_old": 30,
                            "results_per_page": 50,
                            "page": 1,
                        },
                        "id": "call_batch_test",
                    }
                ],
            )
        return AIMessage(content="Fetched 250 synthetic postings.")


def test_250_posting_batching_end_to_end_via_send(monkeypatch) -> None:
    """Verify full LangGraph execution with 250 postings: 2 batches (200+50), Send fan-out, and merge."""
    synthetic_postings = generate_250_synthetic_postings()
    llm_stub = BatchingIntegrationLLM()

    monkeypatch.setattr("talent_scout.nodes.get_chat_model", lambda temperature=0.0: llm_stub)
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 250,
            "results": synthetic_postings,
        },
    )

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    result = graph.invoke(
        {"role": "Senior Data Engineer", "location": "Austin, TX", "target_currency": "USD"},
        config={"configurable": {"thread_id": "integration-batch-250"}},
    )

    # 1. Verify prepare_batches created exactly 2 batches: 200 + 50
    batches = result["batches"]
    assert len(batches) == 2
    assert [len(b) for b in batches] == [200, 50]

    # 2. Verify LangGraph Send executed both analyze_batch workers
    batch_analyses = result["batch_analyses"]
    assert len(batch_analyses) == 2
    assert sorted((b.batch_index, b.posting_count) for b in batch_analyses) == [(0, 200), (1, 50)]
    assert sorted(llm_stub.batch_calls) == [(0, 200), (1, 50)]

    # 3. Verify all 250 unique postings are accounted for without loss or duplication
    brief = result["market_brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.run_notes.postings_fetched_raw == 250
    assert brief.run_notes.postings_deduplicated == 250
    assert brief.run_notes.postings_analysed == 250

    # 4. Verify merged metrics: employers, salary percentiles, and deduplicated skill counts
    metrics = result["aggregated_metrics"]
    assert metrics["total_postings"] == 250
    assert len(metrics["top_employers"]) == 5
    assert sum(e["count"] for e in metrics["top_employers"]) == 250
    assert all(e["count"] == 50 for e in metrics["top_employers"])

    expected_midpoints = [110_000.0 + i * 500.0 for i in range(200)]
    sal = metrics["salary"]
    assert sal["currency"] == "USD"
    assert sal["period"] == "annual"
    assert sal["disclosed_count"] == 200
    assert sal["disclosure_pct"] == 80.0
    assert sal["median"] == round(statistics.median(expected_midpoints), 0)
    assert sal["p25"] is not None and sal["p75"] is not None
    assert sal["p25"] < sal["median"] < sal["p75"]
    assert sal["low_sample_caveat"] is None

    skill_counts = {s["skill"]: s["count"] for s in metrics["top_skills"]}
    assert skill_counts["SQL"] == 250
    assert skill_counts["PostgreSQL"] == 150
    assert skill_counts["Python"] == 100
    assert skill_counts["dbt"] == 50

    # 5. Verify final MarketBrief & Markdown output
    assert brief.hiring_outlook.rating == "Competitive"
    assert "Senior Data Engineer" in result["markdown_brief"]
    assert "250" in result["markdown_brief"]
