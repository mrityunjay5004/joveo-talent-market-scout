# 200+ Posting Batching Integration Test Report

## Test Objective
Verify the complete >200 posting batching workflow end-to-end through the real LangGraph `StateGraph` (`intake` → `clarify` → `plan_search` → `fetch_postings` → `prepare_batches` → parallel `Send` `analyze_batch` workers → `synthesize_brief`) without calling the live Adzuna API or consuming LLM API quota.

## Test Implementation
- **Permanent Regression Test:** `tests/test_batching_integration.py::test_250_posting_batching_end_to_end_via_send`
- **Synthetic Input:** `generate_250_synthetic_postings()` creates 250 unique `Senior Data Engineer` postings in `Austin, TX` across 5 employers (`50` postings each), with `200` disclosed annual USD salaries (`80.0%` disclosure) and `50` undisclosed salaries, plus controlled skill distributions (`SQL`: 250, `Postgres`/`PostgreSQL`: 150, `Python`: 100, `dbt`: 50 in postings 200–249).
- **Boundary Stubs Only:** Only `fetch_adzuna_page` (HTTP boundary) and `get_chat_model` (LLM boundary) are stubbed. The real `StateGraph`, `MemorySaver`, `InMemoryStore`, `prepare_batches_node`, `route_batches` (`Send`), `analyze_batch_node`, `compute_market_metrics`, and `synthesize_brief_node` execute unmodified.

## Verified Assertions
1. **Batch Splitting (`prepare_batches_node`):** Created exactly **2 batches** of lengths **`[200, 50]`**.
2. **Parallel `Send` Execution (`analyze_batch_node`):** Executed both workers (`(0, 200)` and `(1, 50)`) and merged both `BatchAnalysis` results into `state["batch_analyses"]` via the `operator.add` reducer.
3. **Zero Data Loss or Duplication:** `postings_fetched_raw == 250`, `postings_deduplicated == 250`, `postings_analysed == 250`.
4. **Merged Metrics Accuracy:**
   - **Demand & Employers:** `total_postings == 250`; 5 top employers with `50` postings each (`sum == 250`).
   - **Compensation:** `disclosed_count == 200`, `disclosure_pct == 80.0%`, `currency == "USD"`, `period == "annual"`, `p25 < median < p75`, and `median` matches `statistics.median` of all 200 midpoints.
   - **Skills (Cross-Batch Deduplication & Variant Merging):** `SQL == 250`, `PostgreSQL == 150` (merged `Postgres` + `PostgreSQL`), `Python == 100`, `dbt == 50` (from batch 1).
5. **Final Deliverable:** Validated `MarketBrief` Pydantic model (`hiring_outlook.rating == "Competitive"`) and rendered Markdown brief.

## Execution Result
- **Command:** `python -m pytest -v`
- **Outcome:** `24 passed in 1.17s` (including `test_250_posting_batching_end_to_end_via_send`).
