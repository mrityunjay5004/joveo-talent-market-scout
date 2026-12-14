# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Pydantic**, **Adzuna Jobs API**, and **Streamlit** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown).

## What It Does

1. **Typed Hiring Intake (`intake`)**: Captures `role`, `location`, `seniority`, `work_mode`, `target_currency`, and `additional_context` in a typed `AgentState`, persisting currency preferences across runs via LangGraph `InMemoryStore`.
2. **Ambiguity Detection & HITL Pause (`clarify` → `ask_user`)**: Detects vague roles (e.g., `"Engineer"`) or broad locations (e.g., `"Texas"`), pauses execution via LangGraph `interrupt()` with 1–3 targeted questions, and resumes on the same `thread_id` using `Command(resume=...)` backed by `MemorySaver`.
3. **Search Planning & LLM Tool Calling (`plan_search` → `fetch_postings`)**: Generates a structured `SearchPlan` (title variants, normalized location, Adzuna country code, date range, target count) and binds the `search_adzuna_jobs` `@tool` to the LLM so the model decides how to query the Adzuna API.
4. **Deduplication & Bounded Retry Loop (`broaden_search`)**: Normalizes postings, removes duplicates by ID, canonical URL, and `(title, company, location)` signature, and broadens + retries **at most twice** if fewer than `MIN_POSTINGS_THRESHOLD` postings are found.
5. **Batched Analysis with `Send` (`prepare_batches` → `analyze_batch`)**: Splits >200 postings into batches of ≤200 and fans out parallel `analyze_batch` workers using LangGraph's `Send` API.
6. **Traceable Brief Generation (`synthesize_brief`)**: Computes exact salary medians, middle 50% (IQR) ranges, disclosure percentages, currency/period normalization, and per-posting deduplicated skill counts in Python (`analytics.py`), then produces a structured `MarketBrief` (JSON + Markdown) with `High`/`Medium`/`Low` confidence tags and one hiring outlook (`Favourable`, `Competitive`, or `Hard to fill`).

## Project Structure

```text
├── app.py                          # Streamlit UI with HITL pause & resume
├── pyproject.toml                  # Package & pytest configuration
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template (no secrets)
├── docs/
│   ├── architecture_writeup.md     # 1-page architecture & design write-up
│   └── demo_script.md              # 2–3 minute demo walkthrough script
├── scripts/
│   └── generate_samples.py         # Generates live sample runs in samples/
├── samples/                        # Sample run outputs (clear & ambiguous)
├── src/talent_scout/
│   ├── __init__.py
│   ├── config.py                   # Pydantic settings (.env)
│   ├── schemas.py                  # Pydantic structured output models
│   ├── state.py                    # Typed AgentState & BatchWorkerState
│   ├── analytics.py                # Normalization, dedupe, salary math, Markdown
│   ├── llm.py                      # Gemini/OpenAI/Groq factory & retry helper
│   ├── nodes.py                    # LangGraph node implementations
│   ├── graph.py                    # StateGraph, conditional edges, MemorySaver
│   ├── cli.py                      # Interactive CLI runner
│   └── tools/
│       ├── __init__.py
│       └── adzuna.py               # Adzuna API @tool + HTTP error handling
└── tests/
    ├── test_adzuna_tool.py
    ├── test_analytics.py
    └── test_graph_workflow.py
```

## Setup

1. **Create and activate a virtual environment** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your keys:
   - `GEMINI_API_KEY` (from Google AI Studio)
   - `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (free developer key from https://developer.adzuna.com/)

## How to Run

### Streamlit UI (Recommended for HITL Demo)
```bash
streamlit run app.py
```

### Interactive CLI
```bash
# Clear request
python -m talent_scout.cli --role "Data Analyst" --location "Bangalore"

# Ambiguous request (triggers terminal HITL prompt)
python -m talent_scout.cli --role "Engineer" --location "Texas"
```

### Generate Sample Runs
```bash
python scripts/generate_samples.py
```

### Run Automated Tests
```bash
pytest -v
```

## Known Limitations

- **FX Rates**: Cross-currency normalization uses a static FX table in `src/talent_scout/analytics.py` (`FX_TO_USD`) rather than a live FX API.
- **Pay Period Inference**: When Adzuna omits explicit pay period metadata, `infer_pay_period()` uses text regex cues and magnitude heuristics, which may misclassify edge-case part-time salaries.
- **Checkpointer Persistence**: `MemorySaver` and `InMemoryStore` are in-memory for local/assessment use; production deployments should swap in `SqliteSaver` or `PostgresSaver`.
- **Adzuna Coverage**: Posting volume and salary disclosure depend on Adzuna's regional index for the selected country code.
