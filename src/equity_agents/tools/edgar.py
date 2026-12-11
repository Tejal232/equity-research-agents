"""SEC EDGAR data access (public domain, no API key).

Canonical endpoints (verified at implementation time, 2026-12):
- ticker -> CIK:  https://www.sec.gov/files/company_tickers.json
- XBRL facts:     https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json
- submissions:    https://data.sec.gov/submissions/CIK{cik:010d}.json
Docs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces

SEC fair-access rules implemented here: a declared User-Agent with developer
contact (settings.sec_user_agent), client-side throttle below 10 req/s, 403/429
mapped to TransientToolError (retryable), and a disk cache so repeated eval runs
stay gentle and offline-capable.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from equity_agents.config import Settings, get_settings
from equity_agents.tools.registry import (
    ToolDefinition,
    ToolRegistry,
    TransientToolError,
)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


@dataclass(frozen=True)
class FactPoint:
    end: str
    val: float
    fy: int | None = None
    fp: str | None = None
    form: str | None = None
    start: str | None = None


class EdgarClient:
    def __init__(
        self,
        settings: Settings | None = None,
        http: httpx.Client | None = None,
        cache_dir: Path | None = None,
        cache_ttl_s: float = 24 * 3600,
    ) -> None:
        self.settings = settings or get_settings()
        self._http = http or httpx.Client(timeout=30.0)
        self._cache_dir = cache_dir or (self.settings.data_dir / "edgar_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl = cache_ttl_s
        self._last_request = 0.0

    # -- plumbing ------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        agent = self.settings.sec_user_agent
        if "contact:" not in agent.lower():
            raise ValueError(
                "SEC_USER_AGENT must declare contact info, e.g. "
                "'my-app (contact: me@example.com)' (SEC fair-access rule)"
            )
        return {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}

    def _throttle(self) -> None:
        min_gap = 1.0 / max(self.settings.sec_rate_per_second, 1.0)
        wait = self._last_request + min_gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _get_json(self, url: str) -> Any:
        key = hashlib.sha1(url.encode()).hexdigest()
        cache_file = self._cache_dir / f"{key}.json"
        if cache_file.exists() and time.time() - cache_file.stat().st_mtime < self._ttl:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        self._throttle()
        try:
            resp = self._http.get(url, headers=self._headers())
            if resp.status_code in (403, 429, 500, 502, 503):
                raise TransientToolError(f"EDGAR {resp.status_code} for {url}")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise TransientToolError(f"EDGAR transport error: {exc}") from exc
        data = resp.json()
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    # -- API surface -----------------------------------------------------------
    def ticker_to_cik(self, ticker: str) -> int:
        entries = self._get_json(TICKERS_URL)
        want = ticker.strip().upper()
        for row in entries.values():
            if row["ticker"].upper() == want:
                return int(row["cik_str"])
        raise LookupError(f"ticker not in SEC company_tickers.json: {ticker}")

    def company_facts(self, cik: int) -> dict:
        return self._get_json(
            f"{self.settings.sec_data_base_url}/api/xbrl/companyfacts/CIK{cik:010d}.json"
        )

    def submissions(self, cik: int) -> dict:
        return self._get_json(
            f"{self.settings.sec_data_base_url}/submissions/CIK{cik:010d}.json"
        )

    def extract_metric(
        self, facts: dict, tag: str, unit: str = "USD", fy: int | None = None
    ) -> list[FactPoint]:
        """Pull one us-gaap tag's observations, deduplicated, newest last."""
        try:
            units = facts["facts"]["us-gaap"][tag]["units"]
        except KeyError:
            return []
        rows = units.get(unit, [])
        seen: set[tuple] = set()
        out: list[FactPoint] = []
        for r in rows:
            if fy is not None and r.get("fy") != fy:
                continue
            point = FactPoint(
                end=str(r.get("end", "")),
                val=float(r.get("val", 0.0)),
                fy=r.get("fy"),
                fp=r.get("fp"),
                form=r.get("form"),
                start=r.get("start"),
            )
            key = (point.start, point.end, point.val, point.form)
            if key not in seen and point.end:
                seen.add(key)
                out.append(point)
        return out

    def recent_filings(self, cik: int, forms: tuple[str, ...] = ("10-K", "10-Q"), limit: int = 8) -> list[dict]:
        data = self.submissions(cik)
        recent = data.get("filings", {}).get("recent", {})
        out = []
        for form, date, accn, doc in zip(
            recent.get("form", []),
            recent.get("filingDate", []),
            recent.get("accessionNumber", []),
            recent.get("primaryDocument", []),
        ):
            if form in forms:
                out.append(
                    {
                        "form": form,
                        "filing_date": date,
                        "accession": accn.replace("-", ""),
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{doc}",
                    }
                )
            if len(out) >= limit:
                break
        return out


def register_edgar_tools(registry: ToolRegistry, client: EdgarClient) -> None:
    """Expose EDGAR access as agent-callable, schema-checked tools."""

    def company_facts_tool(ticker: str) -> dict:
        cik = client.ticker_to_cik(ticker)
        facts = client.company_facts(cik)
        return {"cik": cik, "facts": facts}

    def metric_tool(ticker: str, tag: str, unit: str = "USD") -> dict:
        cik = client.ticker_to_cik(ticker)
        points = client.extract_metric(client.company_facts(cik), tag, unit=unit)
        return {"tag": tag, "points": [asdict(p) for p in points]}

    def filings_tool(ticker: str, limit: int = 8) -> dict:
        cik = client.ticker_to_cik(ticker)
        return {"cik": cik, "filings": client.recent_filings(cik, limit=limit)}

    registry.register(
        ToolDefinition(
            name="edgar.company_facts",
            description="Full XBRL company facts JSON for a ticker (large; prefer edgar.metric).",
            parameters={
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
            fn=company_facts_tool,
        )
    )
    registry.register(
        ToolDefinition(
            name="edgar.metric",
            description="One us-gaap XBRL tag as time series points, e.g. Revenues.",
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "tag": {"type": "string"},
                    "unit": {"type": "string"},
                },
                "required": ["ticker", "tag"],
            },
            fn=metric_tool,
        )
    )
    registry.register(
        ToolDefinition(
            name="edgar.filings",
            description="Recent 10-K/10-Q filing URLs for citation links.",
            parameters={
                "type": "object",
                "properties": {"ticker": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["ticker"],
            },
            fn=filings_tool,
        )
    )
