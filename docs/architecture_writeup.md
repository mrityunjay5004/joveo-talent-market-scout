# Architecture & Design Write-Up — Talent Market Scout Agent

## 1. Architecture: Graph & Typed State

The agent is implemented as an explicit LangGraph `StateGraph` (`src/talent_scout/graph.py`) backed by a typed `AgentState` (`src/talent_scout/state.py`).

```text
START ─▶ intake ─▶ clarify ─┬─(ambiguous)─▶ ask_user [interrupt] ─┐
                            └─(clear)─────────────────────────────┴─▶ plan_search ─▶ fetch_postings
                                                                                        │    ▲
                                          ┌──(too few & attempts <= 2)── broaden_search ┘    │
                                          ▼
                                   prepare_batches ─▶ [Send: analyze_batch x N] ─▶ synthesize_brief ─▶ END
```

**Why this structure:**
- **Separation of LLM reasoning vs. deterministic math**: LLMs excel at ambiguity detection, search planning, tool calling, and skill extraction, while Python (`src/talent_scout/analytics.py`) guarantees exact deduplication, salary period/currency normalization, median/IQR percentiles, and per-posting skill deduplication. Every number in the final `MarketBrief` traces directly to `metrics_snapshot`.
- **Typed `AgentState`**: Separates lifecycle stages (Intake, Clarification, Search/Fetch, Batched Analysis, Output/Audit) so every node has narrow, explicit inputs and outputs. `batch_analyses`, `run_notes`, and `errors` use `Annotated[list[...], operator.add]` reducers so parallel `Send` workers merge cleanly.
- **Parallel Batching (`Send` API)**: When >200 postings are fetched, `prepare_batches` chunks them into ≤200-posting slices and `route_batches` fans out `Send("analyze_batch", ...)` workers to stay within context limits.

## 2. Human-in-the-Loop (HITL)

- **Where it pauses**: `clarify_node` uses `ClarificationCheck` structured output to detect broad roles (e.g., `"Engineer"`) or broad locations (e.g., `"Texas"`). If `is_ambiguous=True`, `route_after_clarify` routes to `ask_user_node`, which calls `interrupt({"reason": ..., "questions": ...})`.
- **How resuming works**: The graph is compiled with `MemorySaver`. Both the Streamlit UI (`app.py`) and CLI (`cli.py`) preserve the `thread_id`, display the 1–3 questions, and resume via `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": thread_id}})`. State resumes at `ask_user_node` without re-running `intake` or `clarify`.

## 3. Failure Modes & Mitigations

- **Malformed LLM Output**: `invoke_structured_with_retry()` wraps `with_structured_output()` with up to 2 validation-repair retries; `synthesize_brief_node` also includes a deterministic fallback brief if the LLM fails.
- **Adzuna Rate Limits / Timeouts / Missing Keys**: `fetch_adzuna_page()` handles HTTP 429, network timeouts, and missing credentials by returning structured `{ok: false, error: ...}` payloads instead of raising unhandled exceptions.
- **Zero or Niche Results**: `route_after_fetch` broadens the `SearchPlan` at most twice (3 total fetch attempts). If 0 postings remain, `synthesize_brief_node` outputs a `Low`-confidence brief stating the gap rather than fabricating statistics.
- **What the agent can still get wrong**: Static FX rates (`FX_TO_USD`) drift over time; Adzuna `salary_is_predicted` estimates can skew medians if employers don't disclose real pay; heuristic pay-period inference can misclassify unusual stipends.

## 4. What's Next

1. Replace `MemorySaver` / `InMemoryStore` with `PostgresSaver` for durable multi-user sessions.
2. Add a live FX rate cache and separate disclosed vs. predicted salary bands in the brief.
3. Add a second optional HITL gate (`approve_plan`) before fetching so CSMs can edit title variants upfront.
