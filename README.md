# Talent Market Scout Agent

**Evidence-Backed Talent Market Intelligence | Human-in-the-Loop AI Agent**

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?logo=streamlit)](https://talent-market-scout-mt.streamlit.app/)

🚀 **Live Application:** https://talent-market-scout-mt.streamlit.app/

An intelligent, human-in-the-loop talent market research agent built with LangGraph, LangChain, Gemini, and Streamlit. It transforms hiring requirements into structured market intelligence reports using real job-posting data.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-green)](https://www.langchain.com/langgraph)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-blue)](https://www.langchain.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-36%20Passed-success)]()

---

## Overview

Hiring teams often need to understand the talent market before launching a recruitment campaign. This involves researching job availability, identifying frequently requested skills, understanding salary benchmarks, and evaluating employer activity across locations.

**Talent Market Scout Agent** automates this research through an AI-powered workflow.

Users provide a job role, location, seniority, work mode, and target currency. The agent interprets the request, identifies missing or ambiguous information, and asks for human clarification when necessary.

Once the requirements are clear, it retrieves job postings through the Adzuna Jobs API, processes the collected data, and generates an evidence-backed talent market brief.

The system combines LLM-based reasoning with deterministic analytics, structured outputs, evidence traceability, and human-in-the-loop execution.

## Key Features

- **Human-in-the-Loop Workflow:** Uses LangGraph `interrupt()` and `Command(resume=...)` to pause execution and request clarification.
- **Persistent Checkpointing:** Uses LangGraph MemorySaver to preserve workflow state across interruptions.
- **Real Job Data:** Retrieves job postings through the Adzuna Jobs API.
- **Intelligent Search Planning:** Converts hiring requirements into structured search plans.
- **Duplicate Detection:** Removes duplicate job postings before analysis.
- **Relevance Filtering:** Filters postings based on role and domain relevance.
- **Adaptive Search:** Broadens search queries when the initial result set is insufficient, with bounded retries.
- **Parallel Processing:** Uses LangGraph `Send` for batch-based processing of large datasets.
- **Market Analytics:** Calculates posting volume, recent hiring activity, employer distribution, and salary statistics.
- **Skills Intelligence:** Identifies frequently requested skills with posting-level counts and evidence.
- **Salary Validation:** Handles pay-period inference, annualization, currency normalization, and low-sample caveats.
- **Evidence Traceability:** Connects market insights to supporting job-posting IDs.
- **Structured Outputs:** Uses Pydantic schemas for validated market briefs.
- **Interactive Dashboard:** Provides a Streamlit interface with downloadable Markdown and JSON reports.

## How It Works

```mermaid
flowchart TD
    A[Hiring Requirements] --> B[Input Validation]
    B --> C[Ambiguity Detection]
    C -->|Clarification Required| D[Human Interrupt]
    D -->|User Response| E[Resume Workflow]
    C -->|Requirements Clear| F[Search Planning]
    E --> F
    F --> G[Adzuna Jobs API]
    G --> H[Deduplication]
    H --> I[Relevance Filtering]
    I --> J[Batch Preparation]
    J --> K[Parallel Analysis with Send]
    K --> L[Market Metrics]
    L --> M[Evidence Calibration]
    M --> N[Structured Market Brief]
    N --> O[Markdown and JSON Output]
```

## Architecture

The application follows a modular architecture:

| Component | Responsibility |
|---|---|
| `graph.py` | Defines and compiles the LangGraph workflow |
| `state.py` | Maintains typed workflow state |
| `nodes.py` | Implements workflow nodes, clarification, analysis, and synthesis |
| `analytics.py` | Performs deterministic market calculations and report formatting |
| `schemas.py` | Defines structured Pydantic output models |
| `llm.py` | Configures the language model |
| `config.py` | Manages application configuration |
| `tools/adzuna.py` | Integrates the Adzuna Jobs API |
| `app.py` | Provides the Streamlit dashboard |
| `cli.py` | Provides command-line execution support |

## Market Intelligence Generated

Each generated market brief includes:

### 1. Market Overview
- Relevant job postings
- Distinct hiring employers
- Recent 7-day posting activity
- Salary disclosure rate

### 2. Hiring Outlook
A rule-based interpretation of observed employer posting activity, supported by explicit classification criteria.

The classification does not claim to directly measure candidate availability or talent scarcity.

### 3. Compensation Analysis
- Median annual salary
- 25th percentile (P25)
- 75th percentile (P75)
- Salary disclosure percentage
- Low-sample transparency caveats

Salary statistics are calculated using valid disclosed compensation records. Suggested campaign salary bands are presented separately from observed statistics.

### 4. Skills Intelligence
- Frequently requested technical skills
- Posting-level frequency counts
- Coverage percentages
- Confidence calibration
- Supporting posting IDs

### 5. Campaign Recommendations
- Suggested job title
- Suggested salary band
- Priority skills
- Evidence-based rationale

### 6. Run Notes and Traceability
- Original hiring request
- Search plan and execution notes
- Posting counts at each processing stage
- Assumptions and clarification history
- Supporting evidence references

## Technology Stack

| Technology | Usage |
|---|---|
| Python | Core application |
| LangGraph | Stateful agent orchestration |
| LangChain | LLM integration and tools |
| Gemini | Language model |
| Adzuna Jobs API | Job-posting retrieval |
| Streamlit | Interactive dashboard |
| Pydantic | Structured data validation |
| Pandas | Data processing |
| Pytest | Automated testing |

## Project Structure

```text
joveo-talent-market-scout/
│
├── app.py
├── src/
│   └── talent_scout/
│       ├── config.py
│       ├── schemas.py
│       ├── state.py
│       ├── analytics.py
│       ├── llm.py
│       ├── nodes.py
│       ├── graph.py
│       ├── cli.py
│       └── tools/
│           └── adzuna.py
│
├── tests/
├── samples/
│   ├── clear_data_analyst_bangalore/
│   └── ambiguous_engineer_texas/
│
├── scripts/
│   └── generate_samples.py
│
├── docs/
│   ├── architecture_writeup.md
│   └── demo_script.md
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```


## Getting Started

### Prerequisites

- Python 3.10 or a compatible supported version
- Gemini API key
- Adzuna API credentials

### 1. Clone the Repository

```bash
git clone https://github.com/mrityunjay5004/joveo-talent-market-scout.git

cd joveo-talent-market-scout
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using `.env.example` as the reference.

Add your own Gemini and Adzuna API credentials using the exact variable names defined in `.env.example`.

**Never commit your `.env` file or expose API credentials.**

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit, typically:

```text
http://localhost:8501
```

## Example Use Cases

### Clear Hiring Request

| Input | Example |
|---|---|
| Role | Data Analyst |
| Location | Bangalore, India |
| Seniority | Mid |
| Currency | INR |
| Work Mode | Any |

The agent proceeds with market research and generates a structured talent market brief.

### Ambiguous Hiring Request

| Input | Example |
|---|---|
| Role | Engineer |
| Location | Texas |
| Seniority | Not specified |
| Currency | USD |
| Work Mode | Any |

The agent detects ambiguity, pauses execution, requests clarification, and resumes the same workflow using the preserved checkpoint.

Sample outputs for both scenarios are available in the `samples/` directory.

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

The reported latest test run completed with **36 passing tests**.

The test coverage includes:
- Workflow and graph execution
- Human-in-the-loop interruption and resumption
- Evidence integrity
- Skill verification and confidence calibration
- Salary annualization and formatting
- Date-window consistency
- Large-dataset parallel batching
- Structured output validation

To regenerate the sample reports:

```bash
python scripts/generate_samples.py
```

Live sample generation requires valid API credentials and access to the configured external services.

## Design Principles

- **Evidence over assumptions:** Insights must be traceable to retrieved job postings.
- **Deterministic analytics:** Numeric market metrics are calculated programmatically rather than invented by the LLM.
- **Human control:** Ambiguous hiring requirements are clarified before execution continues.
- **Transparent uncertainty:** Confidence levels and low-sample caveats communicate limitations.
- **Reproducibility:** Structured outputs, checkpointing, and test coverage support reliable execution.

## Limitations

- Job-market insights depend on the coverage, freshness, and quality of the external job-posting API.
- Salary analysis is limited to postings that disclose compensation.
- Job descriptions may be incomplete or truncated, affecting skill extraction and verification.
- Hiring Outlook represents observed employer posting activity, not direct measurement of candidate supply or scarcity.
- Currency conversion and pay-period inference depend on the availability and quality of source data.

## Future Improvements

Potential extensions include additional job-data providers, historical market trend analysis, richer regional comparisons, and improved validation of incomplete job descriptions.

## Author

**Mrityunjay Tiwari**

B.Tech, Electronics and Communication Engineering  
Indian Institute of Information Technology, Bhopal

GitHub: [mrityunjay5004](https://github.com/mrityunjay5004)

---


