# Demo Walkthrough Script (2–3 Minutes)

1. **0:00–0:30 — Problem & Architecture Overview**
   - Show `src/talent_scout/graph.py` and `src/talent_scout/state.py`.
   - Explain the `StateGraph` flow: `intake` → `clarify` → conditional `ask_user` (`interrupt()`) → `plan_search` → `fetch_postings` (`@tool`) → bounded `broaden_search` (max 2 retries) → `prepare_batches` (`Send` for >200 postings) → `synthesize_brief` (Pydantic JSON + Markdown).

2. **0:30–1:30 — Live Demo: Ambiguous Request with HITL (`Engineer`, `Texas`)**
   - Run `streamlit run app.py`.
   - Enter Role: `Engineer`, Location: `Texas`, click **Run Market Scout**.
   - Point out the `interrupt()` pause showing 1–3 targeted clarifying questions.
   - Answer (e.g., `Software Engineer in Austin, TX`) and click **Resume Market Scout** (`Command(resume=...)` on the same `thread_id`).
   - Show the generated Market Brief, confidence tags, single hiring outlook, and `RunNotes` audit trail.

3. **1:30–2:15 — Code Highlights: Tool Calling, Normalization & Tests**
   - Briefly show `src/talent_scout/tools/adzuna.py` (`@tool` + 429/timeout handling) and `src/talent_scout/analytics.py` (deduplication, hourly/monthly → annual salary normalization, `Postgres`/`PostgreSQL` merging).
   - Run `pytest -v` in terminal to show all 14 automated tests passing.

4. **2:15–2:45 — Trade-offs & Honest Limitations**
   - Mention static FX rates, Adzuna predicted vs. disclosed salaries, and `MemorySaver` vs. Postgres for production.
