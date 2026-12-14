"""Adzuna Jobs API integration exposed as a LangChain @tool."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from talent_scout.config import get_settings


class AdzunaSearchInput(BaseModel):
    """Input schema for the Adzuna job search tool."""

    what: str = Field(description="Job title or keywords to search for (e.g. 'Data Analyst').")
    where: str = Field(default="", description="City, state, or region (e.g. 'Bangalore', 'Austin, Texas').")
    country: str = Field(
        default="us",
        description="2-letter Adzuna country code (e.g., 'us', 'in', 'gb', 'ca', 'au').",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Only return postings created within this many days.",
    )
    results_per_page: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Number of postings per page (Adzuna max is 50).",
    )
    page: int = Field(default=1, ge=1, le=20, description="1-based page number.")


def fetch_adzuna_page(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute a single Adzuna API request with rate-limit/timeout handling."""
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            "results": [],
            "count": 0,
        }

    country_clean = country.strip().lower() or "us"
    url = f"{settings.adzuna_base_url}/{country_clean}/search/{page}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what,
        "max_days_old": max_days_old,
        "results_per_page": min(max(results_per_page, 1), 50),
        "content-type": "application/json",
    }
    if where.strip():
        params["where"] = where.strip()

    owns_client = client is None
    http_client = client or httpx.Client(timeout=settings.request_timeout_seconds)

    try:
        last_error = ""
        for attempt in range(2):
            try:
                resp = http_client.get(url, params=params)
                if resp.status_code == 429:
                    last_error = "Adzuna API rate limit (HTTP 429) exceeded."
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    return {
                        "ok": False,
                        "error": f"Adzuna API HTTP {resp.status_code}: {resp.text[:300]}",
                        "results": [],
                        "count": 0,
                    }
                payload = resp.json()
                results = payload.get("results", [])
                return {
                    "ok": True,
                    "error": None,
                    "count": payload.get("count", len(results)),
                    "results": results,
                    "query": {"what": what, "where": where, "country": country_clean, "page": page},
                }
            except httpx.TimeoutException:
                last_error = f"Adzuna API request timed out after {settings.request_timeout_seconds}s."
            except httpx.RequestError as exc:
                last_error = f"Adzuna API network error: {exc}"
            except ValueError as exc:
                last_error = f"Adzuna API returned invalid JSON: {exc}"

        return {"ok": False, "error": last_error or "Unknown Adzuna API error.", "results": [], "count": 0}
    finally:
        if owns_client:
            http_client.close()


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> str:
    """Search real job postings on Adzuna by title/keywords, location, country, and recency.

    Returns a JSON string containing 'ok', 'count', 'results' (list of job postings), and 'error'.
    """
    data = fetch_adzuna_page(
        what=what,
        where=where,
        country=country,
        max_days_old=max_days_old,
        results_per_page=results_per_page,
        page=page,
    )
    return json.dumps(data)
