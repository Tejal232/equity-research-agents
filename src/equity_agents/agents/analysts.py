"""Analyst agents: distinct roles over the same evidence bundle.

Each agent sees the tool-produced facts (never raw guesses), stays inside its
charter, and must emit strict JSON: findings carry a value and a source so the
fact-checker can audit them and the writer can cite them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from equity_agents.agents.base import Agent, json_block

if TYPE_CHECKING:
    from equity_agents.orchestrator import RunContext

_JSON_CONTRACT = (
    'Return ONLY a JSON object: {"findings": [{"claim": str, "value": number|null, '
    '"unit": str, "fiscal_year": int|null, "source": str}], "narrative": str, '
    '"confidence": number (0..1), "data_gaps": [str]}'
)

_EVIDENCE_RULES = (
    "Evidence rules: use ONLY numbers present in the provided JSON payload or in "
    "tool outputs quoted in it. Every finding with a number must set 'source' to "
    "the EDGAR URL or tool name it came from. Never invent or extrapolate figures; "
    "if a metric is missing, list it under data_gaps instead. Keep claims short "
    "and checkable."
)


class FundamentalsAgent(Agent):
    """Revenue trend, margins, growth, cash generation from XBRL facts/ratios."""

    name = "fundamentals"
    system_prompt = (
        "You are the fundamentals analyst on an equity research desk. Analyse the "
        "company's financial trajectory: revenue growth, margin trend, leverage "
        "direction and free cash flow. Be specific and quantitative. "
        + _EVIDENCE_RULES + " " + _JSON_CONTRACT
    )

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"Ticker: {inputs['ticker']}\n"
            f"XBRL fact series: {json_block(inputs.get('facts', {}))}\n"
            f"Derived ratios (computed by tools, authoritative): "
            f"{json_block(inputs.get('metrics', {}))}\n"
            f"Filing URLs for citation: {json_block(inputs.get('filings', []))}\n"
            "Produce your fundamentals note."
        )
        note = self.chat_json(ctx, prompt)
        note["role"] = self.name
        return note


class RiskAgent(Agent):
    """Risk inventory: leverage, liquidity, concentration, disclosed risk factors."""

    name = "risk"
    system_prompt = (
        "You are the risk analyst. Build the bear-case risk inventory from the "
        "provided financial evidence and filing references: leverage, liquidity, "
        "margin deterioration, customer concentration, and disclosed risk factors. "
        "Rank by severity and justify each with a number or a filing reference. "
        + _EVIDENCE_RULES + " " + _JSON_CONTRACT
    )

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"Ticker: {inputs['ticker']}\n"
            f"Derived ratios: {json_block(inputs.get('metrics', {}))}\n"
            f"Fact series: {json_block(inputs.get('facts', {}))}\n"
            f"Filings (cite by URL): {json_block(inputs.get('filings', []))}\n"
            "Produce your risk note."
        )
        note = self.chat_json(ctx, prompt)
        note["role"] = self.name
        return note


class MarketAgent(Agent):
    """Peer/valuation context; explicitly marks gaps when peer data is absent."""

    name = "market"
    system_prompt = (
        "You are the market analyst. Interpret the financial evidence relative to "
        "sector norms and (when peer data is provided) named peers. Distinguish "
        "clearly between observed facts and sector heuristics; mark heuristics "
        "with source='heuristic' and never assign price targets. "
        + _EVIDENCE_RULES + " " + _JSON_CONTRACT
    )

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"Ticker: {inputs['ticker']}\n"
            f"Derived ratios: {json_block(inputs.get('metrics', {}))}\n"
            f"Peer metrics (may be empty): {json_block(inputs.get('peers', {}))}\n"
            f"Earnings-call excerpts (may be empty): "
            f"{json_block(inputs.get('call_excerpts', []))}\n"
            "Produce your market-context note."
        )
        note = self.chat_json(ctx, prompt)
        note["role"] = self.name
        return note
