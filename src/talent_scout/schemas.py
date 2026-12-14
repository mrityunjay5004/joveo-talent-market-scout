"""Pydantic schemas for structured LLM outputs and normalized job data."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]


class ClarificationCheck(BaseModel):
    """Structured decision on whether the hiring request needs user clarification."""

    is_ambiguous: bool = Field(
        description="True if role or location is too broad or ambiguous to search accurately."
    )
    reason: str = Field(
        description="Short explanation of why the request is clear or ambiguous."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if ambiguous; empty list if clear.",
    )

    @field_validator("questions")
    @classmethod
    def limit_questions(cls, v: list[str]) -> list[str]:
        cleaned = [q.strip() for q in v if q and q.strip()]
        return cleaned[:3]


class SearchPlan(BaseModel):
    """Structured search plan for fetching job postings."""

    title_variants: list[str] = Field(
        min_length=1,
        description="1 to 5 job title search variants to query.",
    )
    location: str = Field(
        description="Normalized city, state, or country location string for job search."
    )
    country_code: str = Field(
        default="us",
        description="2-letter ISO country code supported by Adzuna (e.g., us, in, gb, ca, au).",
    )
    date_range_days: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Maximum age of postings in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=300,
        description="Target number of postings to gather.",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation of the search plan choices.",
    )

    @field_validator("country_code")
    @classmethod
    def normalize_country_code(cls, v: str) -> str:
        code = v.strip().lower()
        supported = {"gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in", "it", "mx", "nl", "nz", "pl", "ru", "sg", "za"}
        return code if code in supported else "us"


class JobPosting(BaseModel):
    """Normalized representation of a single real job posting."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    description: str = ""
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = "USD"
    salary_period: PayPeriod = "annual"
    salary_is_predicted: bool = False
    url: str = ""
    source_query: str = ""


class PostingSkills(BaseModel):
    """Skills extracted from a single posting (used inside batch extraction)."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchAnalysis(BaseModel):
    """LLM analysis output for a single batch of up to 200 postings."""

    batch_index: int
    posting_count: int
    posting_skills: list[PostingSkills] = Field(
        default_factory=list,
        description="Skills extracted per posting ID.",
    )
    notable_themes: list[str] = Field(
        default_factory=list,
        description="Key hiring patterns observed in this batch.",
    )


class InsightItem(BaseModel):
    """Single evidence-backed insight with confidence tag, posting count, and traceability."""

    category: Literal["Demand & Volume", "Compensation", "Skills", "Market Dynamics"]
    finding: str = Field(description="Specific, evidence-backed finding.")
    confidence: ConfidenceTag
    posting_count: int = Field(
        ge=0,
        description="Number of postings backing this specific insight.",
    )
    supporting_posting_ids: list[str] = Field(
        default_factory=list,
        description="Representative real posting IDs supporting this insight.",
    )
    evidence_refs: list[str] = Field(
        default_factory=list,
        description="Human-readable references (posting ID, employer, title) for traceability.",
    )


class Recommendations(BaseModel):
    """Actionable, evidence-backed recommendations for the hiring campaign."""

    suggested_title: str
    observed_salary_summary: str = Field(
        default="Not disclosed in fetched postings",
        description="Exact observed salary statistics (median, P25-P75, sample size, disclosure %).",
    )
    salary_band: str = Field(
        description="Suggested campaign salary band, clearly distinguished from raw observed stats."
    )
    top_skills: list[str] = Field(min_length=1, max_length=10)
    evidence_rationale: str = Field(
        default="",
        description="Explanation of the posting evidence behind each recommendation.",
    )


class HiringOutlook(BaseModel):
    """Overall hiring difficulty assessment."""

    rating: HiringOutlookRating
    reason: str = Field(description="Concise one-line evidence-based reason for the rating.")
    observed_signals: str = Field(
        default="",
        description="Deterministic observed market signals (volume, recency, employer spread).",
    )


class RunNotes(BaseModel):
    """Audit trail of the agent run."""

    original_role: str | None = None
    original_location: str | None = None
    clarified_role: str | None = None
    clarified_location: str | None = None
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: str | None = None
    postings_fetched_raw: int = 0
    postings_deduplicated: int = 0
    postings_relevant: int = 0
    postings_excluded: int = 0
    excluded_sample_reasons: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    fetch_attempts: int = 1
    assumptions: list[str] = Field(default_factory=list)
    confidence_thresholds: str = (
        "Demand: High >=25 postings, Medium 10-24, Low <10; "
        "Compensation: High >=10 disclosed & >=25% coverage, Medium >=4 disclosed, Low <4; "
        "Skills/Market: High >=15 supporting & >=20% coverage, Medium >=6 supporting (or >=4 & >=25%), Low <6."
    )


class BriefDraft(BaseModel):
    """LLM-generated narrative sections of the market brief."""

    summary: str = Field(description="2-3 sentences summarizing the market for this role and location.")
    insights: list[InsightItem] = Field(min_length=3, max_length=8)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    """Complete structured Market Brief deliverable (JSON + Markdown)."""

    role: str
    location: str
    summary: str
    insights: list[InsightItem]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)
