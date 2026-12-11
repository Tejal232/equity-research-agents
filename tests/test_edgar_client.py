"""EDGAR client over a mocked transport: headers, parsing, cache, retries."""

from __future__ import annotations

import httpx
import pytest

from equity_agents.tools.edgar import TICKERS_URL, EdgarClient, register_edgar_tools
from equity_agents.tools.registry import ToolArgumentError, ToolRegistry, TransientToolError

FACTS = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {"end": "2023-09-30", "start": "2022-09-25", "val": 383285000000.0,
                         "fy": 2023, "fp": "FY", "form": "10-K"},
                        {"end": "2023-09-30", "start": "2022-09-25", "val": 383285000000.0,
                         "fy": 2023, "fp": "FY", "form": "10-K"},  # exact duplicate
                        {"end": "2024-09-28", "start": "2023-10-01", "val": 391035000000.0,
                         "fy": 2024, "fp": "FY", "form": "10-K"},
                    ]
                }
            }
        }
    }
}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-K", "8-K", "10-Q"],
            "filingDate": ["2024-11-01", "2024-12-05", "2025-02-01"],
            "accessionNumber": ["0000320193-24-000123", "0000320193-24-000200",
                                "0000320193-25-000045"],
            "primaryDocument": ["aapl-20240928.htm", "x.htm", "aapl-20241228.htm"],
        }
    }
}


def make_client(settings, tmp_path, extra_routes=None):
    routes = {
        "/files/company_tickers.json": (
            200, {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
        ),
        "/api/xbrl/companyfacts/CIK0000320193.json": (200, FACTS),
        "/submissions/CIK0000320193.json": (200, SUBMISSIONS),
        "/api/xbrl/companyfacts/CIK0000000001.json": (429, {"message": "rate limited"}),
    }
    routes.update(extra_routes or {})
    seen: list[httpx.Request] = []
    stop = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if stop["fail"]:
            raise AssertionError(f"unexpected HTTP call: {request.url}")
        seen.append(request)
        status, payload = routes.get(request.url.path, (404, {"error": "not found"}))
        return httpx.Response(status, json=payload)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = EdgarClient(settings, http=http, cache_dir=tmp_path / "edgar_cache")
    return client, seen, stop


def test_client_declares_fair_access_user_agent_on_every_request(settings, tmp_path):
    client, seen, _ = make_client(settings, tmp_path)
    assert client.ticker_to_cik("aapl") == 320193
    assert seen[0].headers["user-agent"] == settings.sec_user_agent
    assert seen[0].url == TICKERS_URL


def test_user_agent_without_contact_is_rejected_locally(settings, tmp_path):
    alt = settings.model_copy(update={"sec_user_agent": "generic-bot"})
    client, _, _ = make_client(alt, tmp_path / "c3")
    with pytest.raises(ValueError, match="contact"):
        client.ticker_to_cik("AAPL")


def test_disk_cache_serves_repeat_lookups_without_network(settings, tmp_path):
    client, seen, stop = make_client(settings, tmp_path)
    assert client.ticker_to_cik("AAPL") == 320193
    before = len(seen)
    stop["fail"] = True  # any further real request would explode
    assert client.ticker_to_cik("AAPL") == 320193
    assert len(seen) == before


def test_rate_limited_responses_surface_as_retryable_transient_error(settings, tmp_path):
    client, _, _ = make_client(settings, tmp_path)
    with pytest.raises(TransientToolError, match="429"):
        client.company_facts(1)  # retryable by the orchestrator's policy


def test_extract_metric_deduplicates_and_coerces_points(settings, tmp_path):
    client, _, _ = make_client(settings, tmp_path)
    points = client.extract_metric(FACTS, "Revenues")
    assert [p.fy for p in points] == [2023, 2024]
    assert points[1].val == 391035000000.0
    assert client.extract_metric(FACTS, "NoSuchTag") == []


def test_recent_filings_build_archives_urls(settings, tmp_path):
    client, _, _ = make_client(settings, tmp_path)
    filings = client.recent_filings(320193)
    assert [f["form"] for f in filings] == ["10-K", "10-Q"]  # 8-K filtered out
    assert filings[0]["url"] == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/"
        "aapl-20240928.htm"
    )


def test_registered_edgar_tools_validate_arguments(settings, tmp_path):
    registry = ToolRegistry()
    client, _, _ = make_client(settings, tmp_path)
    register_edgar_tools(registry, client)
    out = registry.call("edgar.metric", {"ticker": "AAPL", "tag": "Revenues"})
    assert len(out["points"]) == 2
    with pytest.raises(ToolArgumentError):
        registry.call("edgar.metric", {"ticker": "AAPL"})  # tag is required
