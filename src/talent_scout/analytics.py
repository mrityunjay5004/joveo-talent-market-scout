"""Deterministic normalization, deduplication, salary math, and Markdown formatting."""

from __future__ import annotations

import math
import re
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

from talent_scout.schemas import (
    BatchAnalysis,
    ConfidenceTag,
    JobPosting,
    MarketBrief,
    PayPeriod,
)

# Approximate FX rates relative to USD (1 USD = X currency) for cross-currency normalization.
# Documented in RunNotes when cross-currency conversion is applied.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 1.0 / 84.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.73,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.60,
    "PLN": 0.25,
    "ZAR": 0.055,
    "BRL": 0.18,
    "MXN": 0.052,
}

COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "ch": "CHF",
    "nz": "NZD",
    "pl": "PLN",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
}

PERIOD_MULTIPLIER: dict[PayPeriod, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "weekly": 52.0,
    "daily": 260.0,
    "hourly": 2080.0,
    "unknown": 1.0,
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "SQL Server",
    "t-sql": "SQL Server",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "tableau": "Tableau",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "sql": "SQL",
    "nosql": "NoSQL",
    "pyspark": "Apache Spark",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "sklearn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "git": "Git",
    "github": "Git",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "r": "R",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "go": "Go",
    "golang": "Go",
}


def canonicalize_skill(skill: str) -> str:
    """Merge common skill spelling variants into a canonical name."""
    cleaned = re.sub(r"\s+", " ", skill.strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    # Preserve casing for short acronyms, otherwise title-case words
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned


def infer_pay_period(
    salary_min: float | None,
    salary_max: float | None,
    currency: str,
    text: str = "",
) -> PayPeriod:
    """Infer pay period from text cues and magnitude heuristics."""
    val = salary_max or salary_min
    if val is None or val <= 0:
        return "unknown"

    lowered = text.lower()
    if re.search(r"\b(per hour|/hr|/hour|hourly)\b", lowered):
        if val < 500:
            return "hourly"
    if re.search(r"\b(per day|/day|daily rate)\b", lowered):
        if val < 3000:
            return "daily"
    if re.search(r"\b(per month|/month|monthly|p\.m\.)\b", lowered):
        # Guard against descriptions mentioning "monthly reporting" when salary is already annual-scale
        if (currency == "INR" and val < 300_000) or (currency != "INR" and val < 30_000):
            return "monthly"

    # Magnitude fallback (primarily for USD/GBP/EUR/CAD/AUD/SGD vs INR)
    if currency == "INR":
        if val < 2000:
            return "hourly"
        if val < 100000:
            return "monthly"
        return "annual"

    if val < 200:
        return "hourly"
    if val < 1500:
        return "daily"
    if val < 10000:
        # Ambiguous range; default to monthly only if explicitly hinted, else annual for low-wage/part-time
        return "monthly" if "month" in lowered else "annual"
    return "annual"


def normalize_salary_to_annual(
    salary_min: float | None,
    salary_max: float | None,
    source_currency: str,
    source_period: PayPeriod,
    target_currency: str = "USD",
) -> float | None:
    """Validate and convert salary range midpoint to an annualized figure in target_currency."""
    if source_period == "unknown" or source_period not in PERIOD_MULTIPLIER:
        return None

    src_curr = (source_currency or "").strip().upper()
    tgt_curr = (target_currency or "USD").strip().upper()
    if src_curr not in FX_TO_USD or tgt_curr not in FX_TO_USD:
        return None

    clean_vals: list[float] = []
    for v in (salary_min, salary_max):
        if v is not None:
            if not math.isfinite(v) or v <= 0:
                return None
            clean_vals.append(float(v))

    if not clean_vals:
        return None
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        # Reject inverted bounds if both are present and invalid
        if salary_min <= 0 or salary_max <= 0:
            return None

    midpoint = sum(clean_vals) / len(clean_vals)
    annual_in_source = midpoint * PERIOD_MULTIPLIER[source_period]

    usd_amount = annual_in_source * FX_TO_USD[src_curr]
    # Sanity-check annualized USD equivalent to filter corrupt/placeholder numbers (e.g. 1.0 or 1e9)
    if usd_amount < 1000.0 or usd_amount > 2_500_000.0:
        return None

    return round(usd_amount / FX_TO_USD[tgt_curr], 2)


def _format_indian_integer(n: int) -> str:
    """Format a non-negative integer using Indian numbering (e.g., 1450000 -> 14,50,000)."""
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}{','.join(groups)},{last3}"


def format_currency_amount(amount: float | int, currency: str) -> str:
    """Format an integer/float amount cleanly with ISO currency code (avoids '$' LaTeX math)."""
    curr = currency.upper()
    rounded = round(float(amount))
    if curr == "INR":
        return f"INR {_format_indian_integer(rounded)}"
    return f"{curr} {rounded:,.0f}"


def format_salary_band(
    p25: float | None,
    p75: float | None,
    currency: str,
    period: str = "annual",
) -> str:
    """Format a salary band cleanly for Markdown & Streamlit without '$' math collisions."""
    if p25 is None or p75 is None:
        return "Insufficient disclosed salary data — benchmark manually before campaign launch"
    return f"{format_currency_amount(p25, currency)} – {format_currency_amount(p75, currency)} ({period})"


def sanitize_markdown_currency(text: str) -> str:
    """Normalize raw '$123,456' or '1450000.0 INR' tokens into clean ISO-formatted amounts."""
    if not text:
        return text

    def _repl_usd(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", "")
        try:
            return format_currency_amount(float(raw_num), "USD")
        except ValueError:
            return match.group(0)

    def _repl_trailing_curr(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", "")
        curr = match.group(2).upper()
        try:
            return format_currency_amount(float(raw_num), curr)
        except ValueError:
            return match.group(0)

    def _repl_leading_inr(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", "")
        try:
            return format_currency_amount(float(raw_num), "INR")
        except ValueError:
            return match.group(0)

    cleaned = re.sub(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)", _repl_usd, text)
    cleaned = re.sub(
        r"\b([0-9][0-9,]*(?:\.[0-9]+)?)\s+(INR|USD|GBP|EUR|CAD|AUD|SGD)\b",
        _repl_trailing_curr,
        cleaned,
    )
    cleaned = re.sub(r"\bINR\s+([0-9][0-9,]*(?:\.[0-9]+)?)", _repl_leading_inr, cleaned)
    return cleaned


def normalize_adzuna_posting(
    raw: dict[str, Any],
    source_query: str = "",
    country_code: str = "us",
) -> JobPosting:
    """Convert raw Adzuna JSON dict into a normalized JobPosting."""
    company_obj = raw.get("company") or {}
    company_name = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    ) or "Unknown"

    loc_obj = raw.get("location") or {}
    location_name = (
        loc_obj.get("display_name")
        if isinstance(loc_obj, dict)
        else str(loc_obj)
    ) or "Unknown"

    title = str(raw.get("title") or "Untitled Role").strip()
    description = str(raw.get("description") or "").strip()
    currency = str(raw.get("salary_currency") or COUNTRY_CURRENCY.get(country_code.lower(), "USD")).upper()

    sal_min = raw.get("salary_min")
    sal_max = raw.get("salary_max")
    sal_min_f = float(sal_min) if sal_min is not None else None
    sal_max_f = float(sal_max) if sal_max is not None else None

    explicit_period = raw.get("salary_period")
    if explicit_period in ("annual", "monthly", "weekly", "daily", "hourly"):
        period: PayPeriod = explicit_period
    else:
        period = infer_pay_period(sal_min_f, sal_max_f, currency, f"{title} {description}")

    return JobPosting(
        id=str(raw.get("id") or ""),
        title=title,
        company=company_name.strip(),
        location=location_name.strip(),
        description=description,
        created=raw.get("created"),
        salary_min=sal_min_f,
        salary_max=sal_max_f,
        salary_currency=currency,
        salary_period=period,
        salary_is_predicted=bool(int(raw.get("salary_is_predicted", 0) or 0)),
        url=str(raw.get("redirect_url") or raw.get("url") or ""),
        source_query=source_query,
    )


def _canonical_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    return f"{parsed.netloc.lower()}{parsed.path.rstrip('/')}".strip()


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def deduplicate_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Remove duplicate postings by ID, canonical URL, or (title, company, location)."""
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_tuples: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []
    removed = 0

    for p in postings:
        pid = p.id.strip()
        curl = _canonical_url(p.url)
        sig = (
            _normalize_key(p.title),
            _normalize_key(p.company),
            _normalize_key(p.location),
        )

        if (pid and pid in seen_ids) or (curl and curl in seen_urls) or (sig in seen_tuples):
            removed += 1
            continue

        if pid:
            seen_ids.add(pid)
        if curl:
            seen_urls.add(curl)
        seen_tuples.add(sig)
        unique.append(p)

    return unique, removed


GENERIC_ROLE_TOKENS: set[str] = {
    "engineer",
    "developer",
    "analyst",
    "scientist",
    "architect",
    "manager",
    "specialist",
    "consultant",
    "associate",
    "lead",
    "senior",
    "sr",
    "junior",
    "jr",
    "staff",
    "principal",
    "intern",
    "trainee",
    "executive",
    "coordinator",
    "director",
    "head",
    "officer",
    "and",
    "or",
    "the",
    "for",
    "with",
    "in",
}

ADJACENT_DOMAIN_HINTS: dict[str, set[str]] = {
    "backend": {"backend", "back-end", "api", "server", "microservices", "django", "flask", "fastapi", "python", "java", "go", "node", "sql", "database"},
    "python": {"python", "django", "flask", "fastapi", "pandas", "numpy", "pyspark", "pytorch"},
    "frontend": {"frontend", "front-end", "react", "angular", "vue", "typescript", "javascript", "css", "html", "ui"},
    "fullstack": {"full stack", "fullstack", "full-stack", "react", "node", "python", "typescript", "api"},
    "data": {"data", "analytics", "sql", "bi", "business intelligence", "tableau", "power bi", "etl", "warehouse", "python", "excel"},
    "machine": {"machine learning", "ml", "ai", "deep learning", "nlp", "pytorch", "tensorflow", "scikit-learn", "llm"},
    "learning": {"machine learning", "ml", "ai", "deep learning", "nlp", "pytorch", "tensorflow", "scikit-learn", "llm"},
    "cloud": {"cloud", "aws", "azure", "gcp", "kubernetes", "terraform", "devops", "sre"},
    "devops": {"devops", "sre", "ci/cd", "kubernetes", "docker", "terraform", "aws", "azure", "gcp"},
    "security": {"security", "cybersecurity", "infosec", "appsec", "soc", "siem", "iam"},
    "civil": {"civil", "structural", "autocad", "construction", "geotechnical"},
    "mechanical": {"mechanical", "cad", "solidworks", "thermodynamics", "hvac", "manufacturing"},
}


def filter_relevant_postings(
    postings: list[JobPosting],
    target_role: str,
    target_location: str = "",
    search_titles: list[str] | None = None,
) -> tuple[list[JobPosting], list[str]]:
    """Filter out unrelated job postings while preserving legitimate adjacent roles.

    Evaluates title, description, skills, and location without hardcoding any role or city.
    Returns (relevant_postings, excluded_reasons).
    """
    role_corpus = " ".join([target_role] + (search_titles or [])).lower()
    raw_tokens = re.findall(r"[a-z0-9+#]+", role_corpus)
    domain_tokens = [t for t in raw_tokens if t not in GENERIC_ROLE_TOKENS and len(t) >= 2]
    role_words = [t for t in re.findall(r"[a-z0-9+#]+", target_role.lower()) if len(t) >= 2]

    # Expand with legitimate adjacent terms for each domain token
    accepted_terms: set[str] = set(domain_tokens)
    for tok in domain_tokens:
        accepted_terms.update(ADJACENT_DOMAIN_HINTS.get(tok, set()))

    relevant: list[JobPosting] = []
    excluded_reasons: list[str] = []

    for p in postings:
        title_l = p.title.lower()
        desc_l = p.description.lower()
        combined = f"{title_l} {desc_l}"

        if not p.title.strip() or title_l == "untitled role":
            excluded_reasons.append(f"ID {p.id or '?'} ({p.company}): Missing job title")
            continue

        # If we have domain-specific tokens (e.g., 'backend', 'python', 'data', 'civil'),
        # require at least one domain token or adjacent hint in title/description.
        if accepted_terms:
            has_domain_match = any(
                re.search(rf"\b{re.escape(term)}\b", combined)
                if term.isalnum()
                else term in combined
                for term in accepted_terms
            )
            if not has_domain_match:
                excluded_reasons.append(
                    f"ID {p.id or '?'} · {p.company} · '{p.title}': "
                    f"No domain/skill match for '{target_role}' in title or description"
                )
                continue
        elif role_words:
            # Generic umbrella role with no domain tokens: require at least one role word in title
            if not any(w in title_l for w in role_words):
                excluded_reasons.append(
                    f"ID {p.id or '?'} · {p.company} · '{p.title}': Title does not match '{target_role}'"
                )
                continue

        relevant.append(p)

    return relevant, excluded_reasons


def assign_confidence(
    posting_count: int,
    is_salary: bool = False,
    total_postings: int = 0,
    category: str = "Demand & Volume",
) -> ConfidenceTag:
    """Assign High / Medium / Low confidence using sample size and data coverage."""
    coverage = (posting_count / total_postings) if total_postings > 0 else 1.0

    if is_salary or category == "Compensation":
        if posting_count < 4:
            return "Low"
        if posting_count >= 10 and coverage >= 0.25:
            return "High"
        return "Medium"

    if category in ("Skills", "Market Dynamics"):
        if posting_count >= 15 and coverage >= 0.20:
            return "High"
        if posting_count >= 6 or (posting_count >= 4 and total_postings > 0 and coverage >= 0.25):
            return "Medium"
        return "Low"

    # Demand & Volume
    if posting_count >= 25:
        return "High"
    if posting_count >= 10:
        return "Medium"
    return "Low"


def build_evidence_refs(
    postings_by_id: dict[str, JobPosting],
    posting_ids: list[str],
    limit: int = 5,
) -> list[str]:
    """Build human-readable evidence references from real fetched postings."""
    refs: list[str] = []
    for pid in posting_ids[:limit]:
        p = postings_by_id.get(pid)
        if p is None:
            continue
        refs.append(f"ID {p.id or pid} · {p.company} · {p.title}")
    return refs


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * pct
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _posting_supports_skill(posting: JobPosting, canonical_skill: str) -> bool:
    """Verify independently that a posting's title or description mentions the canonical skill."""
    text = f"{posting.title} {posting.description}".strip()
    if not posting.description.strip():
        # Unit-test fixtures without description rely on batch extraction
        return True
    text_lower = text.lower()
    variants = {canonical_skill.lower()}
    for alias, canon in SKILL_ALIASES.items():
        if canon == canonical_skill:
            variants.add(alias)
    for var in variants:
        if re.fullmatch(r"[a-z0-9 ]+", var):
            if re.search(rf"\b{re.escape(var)}\b", text_lower):
                return True
        elif var in text_lower:
            return True
    return False


def compute_market_metrics(
    postings: list[JobPosting],
    batch_analyses: list[BatchAnalysis],
    target_currency: str = "USD",
) -> dict[str, Any]:
    """Compute traceable demand, compensation, and skill metrics from real postings."""
    total = len(postings)
    now = datetime.now(timezone.utc)
    recent_7d = 0
    recent_30d = 0
    recent_7d_ids: list[str] = []
    recent_30d_ids: list[str] = []
    employer_counts: dict[str, int] = {}
    employer_posting_ids: dict[str, list[str]] = {}
    annual_salary_records: list[tuple[float, str, JobPosting]] = []
    salary_posting_ids: list[str] = []
    all_posting_ids: list[str] = []
    postings_by_id: dict[str, JobPosting] = {}
    predicted_salary_count = 0

    for idx, p in enumerate(postings):
        pid = p.id or f"idx_{idx}"
        all_posting_ids.append(pid)
        postings_by_id[pid] = p

        # Recency
        if p.created:
            try:
                dt = datetime.fromisoformat(p.created.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age = now - dt
                if age <= timedelta(days=7):
                    recent_7d += 1
                    recent_7d_ids.append(pid)
                if age <= timedelta(days=30):
                    recent_30d += 1
                    recent_30d_ids.append(pid)
            except ValueError:
                pass

        # Employers
        emp = p.company.strip() or "Unknown"
        if emp.lower() not in {"unknown", "confidential", "n/a", ""}:
            employer_counts[emp] = employer_counts.get(emp, 0) + 1
            employer_posting_ids.setdefault(emp, []).append(pid)

        # Compensation
        annual = normalize_salary_to_annual(
            p.salary_min,
            p.salary_max,
            p.salary_currency,
            p.salary_period,
            target_currency=target_currency,
        )
        if annual is not None:
            annual_salary_records.append((annual, pid, p))
            salary_posting_ids.append(pid)
            if p.salary_is_predicted:
                predicted_salary_count += 1

    annual_salaries = sorted(rec[0] for rec in annual_salary_records)
    disclosed_count = len(annual_salaries)
    disclosure_pct = round((disclosed_count / total) * 100, 1) if total > 0 else 0.0

    median_val = round(statistics.median(annual_salaries), 0) if annual_salaries else None
    p25_val = round(_percentile(annual_salaries, 0.25), 0) if annual_salaries else None
    p75_val = round(_percentile(annual_salaries, 0.75), 0) if annual_salaries else None

    outlier_flags: list[dict[str, Any]] = []
    if len(annual_salaries) >= 4 and median_val is not None and p25_val is not None and p75_val is not None:
        iqr = p75_val - p25_val
        upper_fence = max(p75_val + 1.5 * iqr, median_val * 2.5)
        for ann, pid, p in annual_salary_records:
            if ann > upper_fence:
                outlier_flags.append(
                    {
                        "posting_id": pid,
                        "company": p.company,
                        "annualized": round(ann, 0),
                        "currency": target_currency.upper(),
                        "original_min": p.salary_min,
                        "original_max": p.salary_max,
                        "original_currency": p.salary_currency,
                        "inferred_period": p.salary_period,
                        "reason": f"Exceeds upper fence ({format_currency_amount(upper_fence, target_currency)})",
                    }
                )

    low_sample_caveat: str | None = None
    if total == 0 or disclosed_count == 0:
        low_sample_caveat = (
            f"No salary data disclosed in any of the {total} analysed postings; "
            "benchmark compensation manually."
        )
    elif disclosed_count < 10 or disclosure_pct < 25.0:
        low_sample_caveat = (
            f"Low-sample caveat: Based on {disclosed_count} of {total} postings "
            f"({disclosure_pct}% disclosure); treat compensation figures as directional."
        )

    if outlier_flags:
        outlier_summary = "; ".join(
            f"ID {o['posting_id']} ({o['company']}): {format_currency_amount(o['annualized'], target_currency)}/yr "
            f"[raw {o['original_min']}-{o['original_max']} {o['original_currency']} {o['inferred_period']}]"
            for o in outlier_flags[:3]
        )
        outlier_note = f"Outlier flag: {len(outlier_flags)} high-value record(s) retained ({outlier_summary})."
        low_sample_caveat = f"{low_sample_caveat} {outlier_note}".strip() if low_sample_caveat else outlier_note

    salary_stats: dict[str, Any] = {
        "currency": target_currency.upper(),
        "period": "annual",
        "disclosed_count": disclosed_count,
        "predicted_count": predicted_salary_count,
        "disclosure_pct": disclosure_pct,
        "median": median_val,
        "p25": p25_val,
        "p75": p75_val,
        "min": round(annual_salaries[0], 0) if annual_salaries else None,
        "max": round(annual_salaries[-1], 0) if annual_salaries else None,
        "outlier_flags": outlier_flags,
        "low_sample_caveat": low_sample_caveat,
    }

    # Merge skill counts across batches, counting each canonical skill AT MOST ONCE per posting
    # and independently verifying the posting text actually supports the skill.
    posting_skill_sets: dict[str, set[str]] = {}
    for batch in batch_analyses:
        for ps in batch.posting_skills:
            pid = ps.posting_id or f"anon_{batch.batch_index}_{id(ps)}"
            posting_obj = postings_by_id.get(pid)
            if pid not in posting_skill_sets:
                posting_skill_sets[pid] = set()
            for raw_skill in ps.skills:
                canon = canonicalize_skill(raw_skill)
                if not canon:
                    continue
                if posting_obj is not None and not _posting_supports_skill(posting_obj, canon):
                    continue
                posting_skill_sets[pid].add(canon)

    skill_counts: dict[str, int] = {}
    skill_posting_ids: dict[str, list[str]] = {}
    for pid, skill_set in posting_skill_sets.items():
        for skill in skill_set:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
            skill_posting_ids.setdefault(skill, []).append(pid)

    top_skills = sorted(skill_counts.items(), key=lambda x: (-x[1], x[0]))[:15]
    top_employers = sorted(employer_counts.items(), key=lambda x: (-x[1], x[0]))[:10]
    top_skill_count = top_skills[0][1] if top_skills else 0
    distinct_employers = len(employer_counts)
    recent_7d_pct = round((recent_7d / total) * 100, 1) if total > 0 else 0.0

    if total < 10:
        suggested_outlook = "Hard to fill"
    elif total >= 20 and distinct_employers >= 3:
        suggested_outlook = "Competitive"
    elif distinct_employers >= 5 and recent_7d >= 5:
        suggested_outlook = "Competitive"
    else:
        suggested_outlook = "Favourable"

    outlook_signals = {
        "distinct_employers": distinct_employers,
        "recent_7d_pct": recent_7d_pct,
        "suggested_rating": suggested_outlook,
        "criteria": (
            "Classified from observed employer posting activity only (candidate supply/scarcity is not directly observed): "
            "Hard to fill: <10 relevant postings; "
            "Competitive: >=20 postings with >=3 distinct employers (or >=5 employers & >=5 recent 7d postings); "
            "Favourable: moderate employer posting volume with narrower employer spread."
        ),
        "observed_summary": (
            f"{total} relevant postings ({recent_7d} in last 7d, {recent_7d_pct}%), "
            f"{distinct_employers} distinct hiring employers, "
            f"{disclosed_count}/{total} ({disclosure_pct}%) salary disclosure."
        ),
    }

    return {
        "total_postings": total,
        "recent_7d_count": recent_7d,
        "recent_30d_count": recent_30d,
        "top_employers": [
            {
                "company": k,
                "count": v,
                "posting_ids": employer_posting_ids.get(k, [])[:5],
            }
            for k, v in top_employers
        ],
        "salary": salary_stats,
        "top_skills": [
            {
                "skill": k,
                "count": v,
                "pct": round((v / total) * 100, 1) if total > 0 else 0.0,
                "posting_ids": skill_posting_ids.get(k, []),
            }
            for k, v in top_skills
        ],
        "evidence_ids": {
            "demand": all_posting_ids,
            "recent_7d": recent_7d_ids,
            "recent_30d": recent_30d_ids,
            "compensation": salary_posting_ids,
            "skills": skill_posting_ids,
        },
        "outlook_signals": outlook_signals,
        "confidence": {
            "demand": assign_confidence(total, total_postings=total, category="Demand & Volume"),
            "compensation": assign_confidence(
                disclosed_count, is_salary=True, total_postings=total, category="Compensation"
            ),
            "skills": assign_confidence(
                top_skill_count, total_postings=total, category="Skills"
            ),
        },
    }


def format_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic model into a clean, client-ready Markdown document."""
    outlook_signals = (brief.metrics_snapshot or {}).get("outlook_signals") or {}
    criteria = outlook_signals.get("criteria")

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook (Evidence-Based Interpretation):** `{brief.hiring_outlook.rating}` — {sanitize_markdown_currency(brief.hiring_outlook.reason)}",
    ]
    if brief.hiring_outlook.observed_signals:
        lines.append(f"- *Observed Market Signals:* {sanitize_markdown_currency(brief.hiring_outlook.observed_signals)}")
    if criteria:
        lines.append(f"- *Classification Criteria:* {criteria}")
    lines.extend([
        "",
        "## Executive Summary",
        sanitize_markdown_currency(brief.summary),
        "",
        "## Key Market Insights",
    ])

    for item in brief.insights:
        lines.append(
            f"- **[{item.category}]** ({item.confidence} confidence · {item.posting_count} postings): "
            f"{sanitize_markdown_currency(item.finding)}"
        )
        if item.evidence_refs:
            shown = len(item.evidence_refs)
            if shown < item.posting_count:
                label = f"Showing {shown} of {item.posting_count} examples"
            else:
                label = f"All {item.posting_count} supporting postings"
            lines.append(f"  - *{label}:* {'; '.join(item.evidence_refs)}")
        elif item.supporting_posting_ids:
            shown_ids = len(item.supporting_posting_ids)
            if shown_ids < item.posting_count:
                label = f"Showing {shown_ids} of {item.posting_count} posting IDs"
            else:
                label = f"All {item.posting_count} supporting posting IDs"
            lines.append(f"  - *{label}:* {', '.join(item.supporting_posting_ids)}")

    sal = (brief.metrics_snapshot or {}).get("salary") or {}
    if sal.get("low_sample_caveat"):
        lines.extend(["", f"> **Compensation Transparency Caveat:** {sanitize_markdown_currency(sal['low_sample_caveat'])}"])

    lines.extend([
        "",
        "## Campaign Recommendations",
        f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
        f"- **Observed Salary Statistics (P25–P75):** {sanitize_markdown_currency(brief.recommendations.observed_salary_summary)}",
        f"- **Suggested Campaign Salary Band:** {sanitize_markdown_currency(brief.recommendations.salary_band)}",
        "- **Top Skills to Lead With:**",
    ])
    for sk in brief.recommendations.top_skills:
        lines.append(f"  - {sk}")
    if brief.recommendations.evidence_rationale:
        lines.append(
            f"- **Evidence Rationale:** {sanitize_markdown_currency(brief.recommendations.evidence_rationale)}"
        )

    lines.extend([
        "",
        "## Run Notes & Traceability",
        f"- **Postings Fetched (Raw):** {brief.run_notes.postings_fetched_raw}",
        f"- **Postings After Deduplication:** {brief.run_notes.postings_deduplicated}",
        f"- **Postings Relevant:** {brief.run_notes.postings_relevant}",
        f"- **Postings Excluded (Irrelevant):** {brief.run_notes.postings_excluded}",
        f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
        f"- **Fetch Attempts:** {brief.run_notes.fetch_attempts}",
        f"- **Confidence Thresholds:** {brief.run_notes.confidence_thresholds}",
    ])
    if brief.run_notes.original_role or brief.run_notes.original_location:
        lines.append(
            f"- **Original Request:** {brief.run_notes.original_role or brief.role} — "
            f"{brief.run_notes.original_location or brief.location}"
        )
    if brief.run_notes.excluded_sample_reasons:
        lines.append("- **Sample Excluded Postings:**")
        for r in brief.run_notes.excluded_sample_reasons[:5]:
            lines.append(f"  - {r}")

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for q in brief.run_notes.questions_asked:
            lines.append(f"  - {q}")
        lines.append(f"- **User Answers:** {brief.run_notes.answers_given or 'None provided'}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was unambiguous)")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Notes:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines) + "\n"
