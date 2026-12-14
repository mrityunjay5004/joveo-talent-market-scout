"""Unit tests for the Adzuna LangChain tool and error handling."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from talent_scout.tools.adzuna import fetch_adzuna_page, search_adzuna_jobs


def test_fetch_adzuna_missing_credentials(monkeypatch) -> None:
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.get_settings",
        lambda: SimpleNamespace(
            adzuna_app_id=None,
            adzuna_app_key=None,
            adzuna_base_url="https://api.adzuna.com/v1/api/jobs",
            request_timeout_seconds=5.0,
        ),
    )
    res = fetch_adzuna_page(what="Data Analyst", where="Bangalore", country="in")
    assert res["ok"] is False
    assert "Missing ADZUNA_APP_ID" in res["error"]


def test_fetch_adzuna_rate_limit_and_timeout(monkeypatch) -> None:
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.get_settings",
        lambda: SimpleNamespace(
            adzuna_app_id="id",
            adzuna_app_key="key",
            adzuna_base_url="https://api.adzuna.com/v1/api/jobs",
            request_timeout_seconds=1.0,
        ),
    )
    monkeypatch.setattr("talent_scout.tools.adzuna.time.sleep", lambda _: None)

    def handler_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit")

    client_429 = httpx.Client(transport=httpx.MockTransport(handler_429))
    res_429 = fetch_adzuna_page(what="Engineer", client=client_429)
    assert res_429["ok"] is False
    assert "429" in res_429["error"]

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client_to = httpx.Client(transport=httpx.MockTransport(handler_timeout))
    res_to = fetch_adzuna_page(what="Engineer", client=client_to)
    assert res_to["ok"] is False
    assert "timed out" in res_to["error"].lower()


def test_search_adzuna_jobs_tool_returns_json(monkeypatch) -> None:
    monkeypatch.setattr(
        "talent_scout.tools.adzuna.fetch_adzuna_page",
        lambda **kwargs: {
            "ok": True,
            "error": None,
            "count": 1,
            "results": [{"id": "1", "title": "Data Analyst"}],
        },
    )
    output = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    parsed = json.loads(output)
    assert parsed["ok"] is True
    assert len(parsed["results"]) == 1
