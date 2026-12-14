# Sample Runs

This directory stores the two required sample runs generated against live Gemini + Adzuna APIs:

1. `clear_data_analyst_bangalore/` — Clear request (`Data Analyst`, `Bangalore`) that skips clarification.
2. `ambiguous_engineer_texas/` — Ambiguous request (`Engineer`, `Texas`) that triggers the LangGraph `interrupt()` pause and resumes via `Command(resume=...)`.

To generate fresh, real-data sample outputs with your `.env` credentials:

```bash
python scripts/generate_samples.py
```
