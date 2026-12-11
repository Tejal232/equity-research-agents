"""CLI: run, resume, and demo the diligence pipeline without the API.

    python -m equity_agents run  --ticker AAPL       # live EDGAR + local Ollama
    python -m equity_agents demo                     # fully offline smoke run
    python -m equity_agents decide --approval-id X --approve|--reject --note ...
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from equity_agents.approval import ApprovalGate
from equity_agents.config import get_settings
from equity_agents.llm import ScriptedLlm
from equity_agents.memory.store import MemoryStore
from equity_agents.orchestrator import AwaitApproval
from equity_agents.pipeline import ResearchPipeline
from equity_agents.tools.registry import ToolDefinition, ToolRegistry

# A universal JSON reply that satisfies every agent's contract at once:
# consensus ends the debate in one round, empty verdicts keep the
# fact-checker's deterministic pass authoritative, and report_markdown gives
# the writer its final text.
_UNIVERSAL_REPLY = json.dumps(
    {
        "findings": [
            {"claim": "Revenue grew 10.0% year over year", "value": 0.10,
             "unit": "ratio", "fiscal_year": 2024, "source": "financial_math.derive"}
        ],
        "narrative": "Offline demo note: growth steady, margins expanding.",
        "confidence": 0.6,
        "data_gaps": [],
        "arguments": ["Growth is durable; cash generation supports it"],
        "concessions": [],
        "attacks": [],
        "consensus": True,
        "verdicts": [],
        "report_markdown": "# DEMO diligence note\n\nRevenue grew 10.0% YoY "
        "(source: financial_math.derive). Offline smoke report; run with a "
        "live model for a real note.\n",
    }
)

_DEMO_FACTS = {
    "ticker": "DEMO",
    "cik": 320193,
    "facts": {
        "revenue": {2022: 100.0e9, 2023: 110.0e9, 2024: 121.0e9},
        "gross_profit": {2022: 42.0e9, 2023: 47.3e9, 2024: 53.24e9},
        "operating_income": {2022: 28.0e9, 2023: 31.9e9, 2024: 36.3e9},
        "net_income": {2022: 24.0e9, 2023: 27.4e9, 2024: 31.0e9},
        "assets_current": {2023: 55.0e9, 2024: 60.0e9},
        "liabilities_current": {2023: 65.0e9, 2024: 68.0e9},
        "debt": {2023: 30.0e9, 2024: 28.0e9},
        "equity": {2023: 70.0e9, 2024: 85.0e9},
        "cfo": {2024: 38.0e9},
        "capex": {2024: 10.0e9},
    },
    "filings": [
        {"form": "10-K", "filing_date": "2024-11-01",
         "url": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"}
    ],
}


def _offline_components(settings) -> tuple[ToolRegistry, MemoryStore]:
    registry = ToolRegistry()

    def facts_tool(ticker: str) -> dict:
        return {"ticker": ticker.upper(), "cik": _DEMO_FACTS["cik"],
                "facts": _DEMO_FACTS["facts"], "filings": _DEMO_FACTS["filings"]}

    registry.register(
        ToolDefinition(
            name="edgar.company_facts",
            description="Canned demo facts (offline mode).",
            parameters={"type": "object", "properties": {"ticker": {"type": "string"}},
                        "required": ["ticker"]},
            fn=facts_tool,
        )
    )
    from equity_agents.pipeline import register_math_tool

    register_math_tool(registry)
    store = MemoryStore(settings.db_path)
    return registry, store


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="equity_agents")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="start a diligence run (live EDGAR + Ollama)")
    p_run.add_argument("--ticker", required=True)
    p_run.add_argument("--mandate", default="")

    sub.add_parser("demo", help="offline smoke run with canned data + scripted model")

    p_dec = sub.add_parser("decide", help="approve or reject a pending gate")
    p_dec.add_argument("--approval-id", required=True)
    group = p_dec.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    p_dec.add_argument("--note", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "decide":
        store = MemoryStore(settings.db_path)
        gate = ApprovalGate(store, timeout_s=settings.approval_timeout_s)
        decision = "approve" if args.approve else "reject"
        if decision == "reject" and not (args.note or "").strip():
            print("rejection requires --note", file=sys.stderr)
            return 2
        row = gate.decide(args.approval_id, decision, note=args.note, decided_by="cli")
        print(json.dumps(row, default=str, indent=2))
        print("now re-run: python -m equity_agents run --ticker "
              f"{store.get_run(row['run_id'])['ticker']}")
        return 0

    if args.cmd == "demo":
        run_id = uuid.uuid4().hex[:12]
        registry, store = _offline_components(settings)
        pipeline = ResearchPipeline(
            settings, store, registry,
            llm_factory=lambda: ScriptedLlm([_UNIVERSAL_REPLY]),
            facts_loader=lambda ctx: dict(_DEMO_FACTS, ticker=ctx.inputs["ticker"]),
        )
        pipeline.store.start_run(run_id, "DEMO", "offline smoke")
        try:
            pipeline.execute(run_id, ticker="DEMO")
        except AwaitApproval as exc:
            print(f"paused: {exc}")
            print(f"approve with: python -m equity_agents decide "
                  f"--approval-id {exc.approval_id} --approve")
            return 0
        report = pipeline.store.get_step(run_id, "publish")
        print((report or {}).get("output", {}).get("report", "no report"))
        print(f"run record: {json.dumps(pipeline.store.get_run(run_id), default=str)}")
        return 0

    # live run
    pipeline = ResearchPipeline.create(settings)
    run_id = uuid.uuid4().hex[:12]
    pipeline.store.start_run(run_id, args.ticker.upper(), args.mandate)
    try:
        outputs = pipeline.execute(run_id, ticker=args.ticker.upper(), mandate=args.mandate)
    except AwaitApproval as exc:
        print(f"run {run_id} paused at gate; approval id: {exc.approval_id}")
        print("review the report at GET /api/runs/%s/report or approve via CLI" % run_id)
        return 0
    print(
        json.dumps(
            {
                "run_id": run_id,
                "published": "publish" in outputs,
                "run": pipeline.store.get_run(run_id),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
