"""Unit tests for normalization, deduplication, salary math, and skill merging."""

from __future__ import annotations

from talent_scout.analytics import (
    assign_confidence,
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
    normalize_adzuna_posting,
    normalize_salary_to_annual,
)
from talent_scout.schemas import BatchAnalysis, JobPosting, PostingSkills


def test_deduplicate_postings_by_id_url_and_signature() -> None:
    p1 = JobPosting(
        id="101",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/jobs/101?utm_source=adzuna",
    )
    p2_dup_id = JobPosting(
        id="101",
        title="Data Analyst II",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/jobs/999",
    )
    p3_dup_url = JobPosting(
        id="102",
        title="Senior Data Analyst",
        company="Other Co",
        location="Bangalore",
        url="https://example.com/jobs/101?ref=partner",
    )
    p4_dup_sig = JobPosting(
        id="103",
        title="  data analyst ",
        company="Acme Corp.",
        location="Bangalore",
        url="https://example.com/jobs/103",
    )
    p5_unique = JobPosting(
        id="104",
        title="BI Analyst",
        company="Beta Ltd",
        location="Bangalore",
        url="https://example.com/jobs/104",
    )

    unique, removed = deduplicate_postings([p1, p2_dup_id, p3_dup_url, p4_dup_sig, p5_unique])
    assert len(unique) == 2
    assert removed == 3
    assert [p.id for p in unique] == ["101", "104"]


def test_salary_normalization_periods_and_currencies() -> None:
    # Hourly USD -> annual USD (50 * 2080 = 104,000)
    assert normalize_salary_to_annual(50, 50, "USD", "hourly", "USD") == 104000.0

    # Monthly USD -> annual USD (5000 * 12 = 60,000)
    assert normalize_salary_to_annual(5000, 5000, "USD", "monthly", "USD") == 60000.0

    # Missing salary -> None
    assert normalize_salary_to_annual(None, None, "USD", "annual", "USD") is None

    # Cross-currency INR -> USD (840,000 INR / 84 = 10,000 USD)
    assert normalize_salary_to_annual(840000, 840000, "INR", "annual", "USD") == 10000.0

    # Annual INR salary whose description mentions "monthly reporting" must NOT be multiplied by 12
    from talent_scout.analytics import infer_pay_period

    assert (
        infer_pay_period(
            1200000,
            2000000,
            "INR",
            "Sr. Data Analyst responsible for monthly reporting and KPI dashboards.",
        )
        == "annual"
    )


def test_normalize_adzuna_posting_infers_hourly_and_currency() -> None:
    raw = {
        "id": "555",
        "title": "Contract Data Analyst ($45/hr)",
        "company": {"display_name": "Staffing Inc"},
        "location": {"display_name": "Austin, TX"},
        "description": "Looking for SQL and Python skills, $45 per hour.",
        "salary_min": 40,
        "salary_max": 50,
        "redirect_url": "https://adzuna.com/555",
    }
    posting = normalize_adzuna_posting(raw, source_query="Data Analyst", country_code="us")
    assert posting.salary_currency == "USD"
    assert posting.salary_period == "hourly"
    assert posting.company == "Staffing Inc"


def test_compute_market_metrics_skills_counted_once_per_posting() -> None:
    postings = [
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Alpha",
            location="Bangalore",
            salary_min=1000000,
            salary_max=1400000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            id="2",
            title="Data Analyst",
            company="Alpha",
            location="Bangalore",
            salary_min=800000,
            salary_max=1000000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            id="3",
            title="BI Analyst",
            company="Beta",
            location="Bangalore",
            salary_min=None,
            salary_max=None,
            salary_currency="INR",
            salary_period="annual",
        ),
    ]
    batches = [
        BatchAnalysis(
            batch_index=0,
            posting_count=3,
            posting_skills=[
                # Postgres and PostgreSQL in the SAME posting must count only ONCE for posting 1
                PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "SQL"]),
                PostingSkills(posting_id="2", skills=["postgresql", "Python"]),
                PostingSkills(posting_id="3", skills=["SQL", "PowerBI"]),
            ],
        )
    ]

    metrics = compute_market_metrics(postings, batches, target_currency="INR")
    assert metrics["total_postings"] == 3
    assert metrics["salary"]["disclosed_count"] == 2
    assert metrics["salary"]["disclosure_pct"] == 66.7
    assert metrics["salary"]["median"] == 1050000.0
    assert metrics["top_employers"][0] == {"company": "Alpha", "count": 2, "posting_ids": ["1", "2"]}

    skill_map = {item["skill"]: item["count"] for item in metrics["top_skills"]}
    assert skill_map["PostgreSQL"] == 2  # Once for posting 1, once for posting 2
    assert skill_map["SQL"] == 2
    assert skill_map["Power BI"] == 1


def test_canonicalize_skill_and_confidence_thresholds() -> None:
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("k8s") == "Kubernetes"
    assert assign_confidence(25, total_postings=30, category="Demand & Volume") == "High"
    assert assign_confidence(12, total_postings=30, category="Demand & Volume") == "Medium"
    assert assign_confidence(5, total_postings=30, category="Demand & Volume") == "Low"

    # Compensation considers both sample size and coverage
    assert assign_confidence(10, is_salary=True, total_postings=20) == "High"
    assert assign_confidence(10, is_salary=True, total_postings=100) == "Medium"  # 10% coverage < 25%
    assert assign_confidence(5, is_salary=True, total_postings=49) == "Medium"
    assert assign_confidence(3, is_salary=True, total_postings=49) == "Low"

    # Skills supported by very few postings must NEVER get High confidence
    assert assign_confidence(6, total_postings=49, category="Skills") == "Medium"
    assert assign_confidence(2, total_postings=49, category="Skills") == "Low"
    assert assign_confidence(15, total_postings=50, category="Skills") == "High"


def test_low_salary_disclosure_and_low_skill_support_calibration() -> None:
    postings = [
        JobPosting(
            id=f"p_{i}",
            title="Analyst",
            company=f"Firm {i % 5}",
            location="City",
            salary_min=1000000 if i < 5 else None,
            salary_max=1500000 if i < 5 else None,
            salary_currency="INR",
            salary_period="annual",
        )
        for i in range(49)
    ]
    batches = [
        BatchAnalysis(
            batch_index=0,
            posting_count=49,
            posting_skills=[
                PostingSkills(posting_id=f"p_{i}", skills=["AI", "SQL"] if i < 6 else ["Excel"])
                for i in range(49)
            ],
        )
    ]
    metrics = compute_market_metrics(postings, batches, target_currency="INR")
    assert metrics["salary"]["disclosed_count"] == 5
    assert metrics["salary"]["disclosure_pct"] == 10.2
    assert metrics["salary"]["low_sample_caveat"] is not None
    assert metrics["confidence"]["demand"] == "High"
    assert metrics["confidence"]["compensation"] == "Medium"
    # Top skill ("Excel" = 43) is High, whereas "AI" (6 postings) is Medium if checked individually
    assert assign_confidence(6, total_postings=49, category="Skills") == "Medium"
    assert len(metrics["evidence_ids"]["compensation"]) == 5


def test_zero_salary_disclosure_metrics() -> None:
    postings = [
        JobPosting(id=f"z_{i}", title="ML Engineer", company="Lab", location="Hyderabad")
        for i in range(12)
    ]
    metrics = compute_market_metrics(postings, [], target_currency="INR")
    assert metrics["salary"]["disclosed_count"] == 0
    assert metrics["salary"]["disclosure_pct"] == 0.0
    assert metrics["salary"]["median"] is None
    assert metrics["confidence"]["compensation"] == "Low"
    assert "No salary data disclosed" in metrics["salary"]["low_sample_caveat"]


def test_salary_formatting_avoids_latex_math_collisions() -> None:
    from talent_scout.analytics import format_salary_band, sanitize_markdown_currency

    band = format_salary_band(127620.0, 169106.0, "USD", "annual")
    assert band == "USD 127,620 – USD 169,106 (annual)"
    assert "$" not in band

    sanitized = sanitize_markdown_currency("Median is $145,353.0 and P25-P75 is $127,620 - $169,106.")
    assert "$" not in sanitized
    assert "USD 145,353" in sanitized
    assert "USD 127,620" in sanitized
    assert "USD 169,106" in sanitized


def test_inr_indian_numbering_formatting_and_raw_json_preserved() -> None:
    from talent_scout.analytics import format_currency_amount, format_salary_band, sanitize_markdown_currency

    assert format_currency_amount(1450000.0, "INR") == "INR 14,50,000"
    assert format_currency_amount(1100000.0, "INR") == "INR 11,00,000"
    assert format_currency_amount(1950000.0, "INR") == "INR 19,50,000"
    assert format_salary_band(1100000.0, 1950000.0, "INR", "annual") == "INR 11,00,000 – INR 19,50,000 (annual)"

    cleaned = sanitize_markdown_currency("Median 1450000.0 INR, band 1100000.0 INR - 1950000.0 INR")
    assert "INR 14,50,000" in cleaned
    assert "INR 11,00,000" in cleaned
    assert "INR 19,50,000" in cleaned

    # Raw numeric values in compute_market_metrics remain numeric (not strings)
    postings = [
        JobPosting(
            id="inr_1",
            title="Data Analyst",
            company="Corp",
            location="Bangalore",
            salary_min=1100000,
            salary_max=1800000,
            salary_currency="INR",
            salary_period="annual",
        )
    ]
    metrics = compute_market_metrics(postings, [], target_currency="INR")
    assert metrics["salary"]["median"] == 1450000.0


def test_salary_validation_rejects_invalid_and_outlier_values() -> None:
    assert normalize_salary_to_annual(float("nan"), 100000, "USD", "annual", "USD") is None
    assert normalize_salary_to_annual(-50000, -40000, "USD", "annual", "USD") is None
    assert normalize_salary_to_annual(100000, 120000, "USD", "unknown", "USD") is None
    assert normalize_salary_to_annual(100000, 120000, "XYZ", "annual", "USD") is None
    assert normalize_salary_to_annual(50.0, 60.0, "USD", "annual", "USD") is None  # Implausible annual outlier
    assert normalize_salary_to_annual(10_000_000, 12_000_000, "USD", "annual", "USD") is None


def test_filter_relevant_postings_keeps_adjacent_and_excludes_unrelated() -> None:
    from talent_scout.analytics import filter_relevant_postings

    postings = [
        JobPosting(
            id="rel_1",
            title="Senior Backend Python Engineer",
            company="TechCo",
            location="Austin, TX",
            description="Build REST APIs in Python and FastAPI.",
        ),
        JobPosting(
            id="adj_1",
            title="Software Engineer",
            company="CloudCo",
            location="Austin, TX",
            description="Work on distributed backend microservices using Python and PostgreSQL.",
        ),
        JobPosting(
            id="irr_1",
            title="Civil Structural Engineer",
            company="BuildCo",
            location="Austin, TX",
            description="Design bridges and highway foundations using AutoCAD.",
        ),
        JobPosting(
            id="irr_2",
            title="Registered Nurse",
            company="CareCo",
            location="Austin, TX",
            description="Provide patient care in ICU.",
        ),
    ]

    relevant, excluded = filter_relevant_postings(
        postings,
        target_role="Backend Python Software Engineer",
        target_location="Austin, TX",
    )
    assert [p.id for p in relevant] == ["rel_1", "adj_1"]
    assert len(excluded) == 2
    assert any("Civil Structural Engineer" in r for r in excluded)
    assert any("Registered Nurse" in r for r in excluded)


def test_skill_evidence_verifies_description_and_separates_skills() -> None:
    postings = [
        JobPosting(
            id="s1",
            title="Data Analyst",
            company="Co1",
            location="Bangalore",
            description="Requires SQL and Postgres.",
        ),
        JobPosting(
            id="s2",
            title="AI Analyst",
            company="Co2",
            location="Bangalore",
            description="Build Generative AI workflows.",
        ),
        JobPosting(
            id="s3",
            title="Hybrid Analyst",
            company="Co3",
            location="Bangalore",
            description="Uses SQL and Gen AI.",
        ),
    ]
    batches = [
        BatchAnalysis(
            batch_index=0,
            posting_count=3,
            posting_skills=[
                # LLM mistakenly attributed AI to s1 and SQL to s2 -> must be filtered out!
                PostingSkills(posting_id="s1", skills=["SQL", "Postgres", "PostgreSQL", "AI"]),
                PostingSkills(posting_id="s2", skills=["Generative AI", "SQL"]),
                PostingSkills(posting_id="s3", skills=["SQL", "Gen AI"]),
            ],
        )
    ]
    metrics = compute_market_metrics(postings, batches, target_currency="INR")
    skill_ids = metrics["evidence_ids"]["skills"]
    assert sorted(skill_ids["SQL"]) == ["s1", "s3"]
    assert sorted(skill_ids["PostgreSQL"]) == ["s1"]
    assert sorted(skill_ids["Generative AI"]) == ["s2", "s3"]


def test_business_intelligence_sql_and_ai_verification_no_false_positives() -> None:
    postings = [
        JobPosting(
            id="bi_1",
            title="BI/Data Analyst - Power Platform",
            company="Eurofins",
            location="Bangalore",
            description="Build dashboards and reporting pipelines.",
        ),
        JobPosting(
            id="bi_2",
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            description="Strong Business Intelligence, SQL, and AI experience.",
        ),
        JobPosting(
            id="fp_1",
            title="Email Marketing Analyst",
            company="MailCo",
            location="Bangalore",
            description="Maintain detail-oriented email campaigns and NoSQL logs.",
        ),
    ]
    batches = [
        BatchAnalysis(
            batch_index=0,
            posting_count=3,
            posting_skills=[
                PostingSkills(posting_id="bi_1", skills=["Business Intelligence"]),
                PostingSkills(posting_id="bi_2", skills=["BI", "SQL", "AI"]),
                # False positives: 'AI' in 'email'/'detail' and 'SQL' in 'NoSQL' must NOT match!
                PostingSkills(posting_id="fp_1", skills=["AI", "SQL"]),
            ],
        )
    ]
    metrics = compute_market_metrics(postings, batches, target_currency="INR")
    skill_ids = metrics["evidence_ids"]["skills"]
    assert sorted(skill_ids["Business Intelligence"]) == ["bi_1", "bi_2"]
    assert skill_ids["SQL"] == ["bi_2"]
    assert skill_ids["AI"] == ["bi_2"]


def test_salary_outlier_flagging_retains_valid_high_salary_and_caveat() -> None:
    postings = [
        JobPosting(
            id="sal_1",
            title="Data Analyst",
            company="A",
            location="Bangalore",
            salary_min=1200000,
            salary_max=1600000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            id="sal_2",
            title="Data Analyst",
            company="B",
            location="Bangalore",
            salary_min=1500000,
            salary_max=1900000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            id="sal_3",
            title="Senior Data Analyst",
            company="C",
            location="Bangalore",
            salary_min=1700000,
            salary_max=1900000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            id="sal_4",
            title="Principal Data Analyst",
            company="D",
            location="Bangalore",
            salary_min=15000000,
            salary_max=15000000,
            salary_currency="INR",
            salary_period="annual",
        ),
    ] + [
        JobPosting(id=f"nosal_{i}", title="Data Analyst", company="E", location="Bangalore")
        for i in range(16)
    ]

    metrics = compute_market_metrics(postings, [], target_currency="INR")
    sal = metrics["salary"]
    # High salary is retained (4 disclosed, not 3) and flagged as outlier
    assert sal["disclosed_count"] == 4
    assert len(sal["outlier_flags"]) == 1
    assert sal["outlier_flags"][0]["posting_id"] == "sal_4"
    assert "Low-sample caveat" in sal["low_sample_caveat"]
    assert "Outlier flag" in sal["low_sample_caveat"]
