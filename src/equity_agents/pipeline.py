"""Default diligence pipeline: wiring agents + tools into a Step graph.

DAG shape (see docs/architecture.md):

    fetch_data -> compute_ratios -> {fundamentals, risk, market}
               -> debate -> factcheck -> draft(APPROVAL GATE) -> publish

`registry` is injectable so tests run the full DAG offline with canned EDGAR
payloads; production uses :func:`build_default_registry`.
"""

from __future__ import annotations

from typing import Any, Callable

from equity_agents.agents.analysts import FundamentalsAgent, MarketAgent, RiskAgent
from equity_agents.agents.debate import DebateModerator
from equity_agents.agents.factcheck import FactCheckerAgent
from equity_agents.agents.writer import ReportWriterAgent
from equity_agents.approval import ApprovalGate
from equity_agents.config import Settings, get_settings
from equity_agents.llm import LlmClient, OllamaChatClient
from equity_agents.memory.store import MemoryStore, RunStatus
from equity_agents.orchestrator import (
    Orchestrator,
    RetryPolicy,
    Step,
    budget_from_settings,
    make_run_context,
)
from equity_agents.tools.edgar import EdgarClient, register_edgar_tools
from equity_agents.tools.financial_math import derive_metrics
from equity_agents.tools.registry import ToolDefinition, ToolRegistry
from equity_agents.tracing import Tracer

# us-gaap tag candidates, first hit wins; all are standard XBRL elements.
TAG_CANDIDATES: dict[str, list[str]] = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "assets": ["Assets"],
    "assets_current": ["AssetsCurrent"],
    "liabilities_current": ["LiabilitiesCurrent"],
    "debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "equity": ["StockholdersEquity", "ShareholdersEquity"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
}


def build_default_registry(settings: Settings | None = None) -> ToolRegistry:
    """Live tool registry: SEC EDGAR HTTP access + deterministic math."""
    settings = settings or get_settings()
    client = EdgarClient(settings)
    registry = ToolRegistry()
    register_edgar_tools(registry, client)
    register_math_tool(registry)
    return registry


def register_math_tool(registry: ToolRegistry) -> None:
    def derive_tool(facts: dict) -> dict:
        annual = {
            name: {int(y): float(v) for y, v in (series or {}).items()}
            for name, series in facts.items()
            if series
        }
        return {
            "metrics": derive_metrics(
                revenue=annual.get("revenue", {}),
                gross_profit=annual.get("gross_profit"),
                operating_income=annual.get("operating_income"),
                net_income=annual.get("net_income"),
                current_assets=annual.get("assets_current"),
                current_liabilities=annual.get("liabilities_current"),
                total_debt=annual.get("debt"),
                equity=annual.get("equity"),
                cfo=annual.get("cfo"),
                capex=annual.get("capex"),
            )
        }

    registry.register(
        ToolDefinition(
            name="financial_math.derive",
            description="Derive growth/margin/leverage/FCF metrics from annual facts.",
            parameters={
                "type": "object",
                "properties": {"facts": {"type": "object"}},
                "required": ["facts"],
            },
            fn=derive_tool,
        )
    )


def _annual_series(client: EdgarClient, cik: int, candidates: list[str]) -> dict[int, float]:
    facts = client.company_facts(cik)
    for tag in candidates:
        series: dict[int, float] = {}
        for p in client.extract_metric(facts, tag):
            if p.fy is not None and p.form == "10-K":
                series[int(p.fy)] = p.val
        if series:
            return dict(sorted(series.items()))
    return {}


class ResearchPipeline:
    """Bundles the default DAG with its dependencies for API/CLI reuse.

    ``facts_loader(ctx) -> dict`` replaces the live EDGAR fetch; tests and the
    offline demo inject canned payloads so the entire DAG runs with no network
    and no model (same code path, same budgets, same gate).
    """

    def __init__(
        self,
        settings: Settings,
        store: MemoryStore,
        registry: ToolRegistry,
        llm_factory: Callable[[], LlmClient],
        facts_loader: Callable[[Any], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.gate = ApprovalGate(store, timeout_s=settings.approval_timeout_s)
        self._llm_factory = llm_factory
        self._facts_loader = facts_loader
        self.steps = self._build_steps()
        # sleep is injectable in Orchestrator for tests; default real sleep.
        self.orchestrator = Orchestrator(self.steps, store, gate=self.gate)

    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        *,
        store: MemoryStore | None = None,
        registry: ToolRegistry | None = None,
        llm: LlmClient | None = None,
        facts_loader: Callable[[Any], dict[str, Any]] | None = None,
    ) -> "ResearchPipeline":
        settings = settings or get_settings()
        store = store or MemoryStore(settings.db_path)
        registry = registry or build_default_registry(settings)
        llm_factory: Callable[[], LlmClient] = (
            (lambda: llm) if llm is not None else OllamaChatClient
        )
        return cls(settings, store, registry, llm_factory, facts_loader)

    # -- steps ---------------------------------------------------------------
    def _build_steps(self) -> list[Step]:
        settings = self.settings

        def fetch_data(ctx) -> dict[str, Any]:
            if self._facts_loader is not None:
                return self._facts_loader(ctx)
            client = EdgarClient(settings)
            ticker = str(ctx.inputs["ticker"]).upper()
            cik = client.ticker_to_cik(ticker)
            facts = {
                name: _annual_series(client, cik, candidates)
                for name, candidates in TAG_CANDIDATES.items()
            }
            return {
                "ticker": ticker,
                "cik": cik,
                "facts": facts,
                "filings": client.recent_filings(cik),
            }

        def compute_ratios(ctx) -> dict[str, Any]:
            return ctx.tool(
                "financial_math.derive", facts=ctx.artifact("fetch_data")["facts"]
            )

        def analyst_inputs(ctx) -> dict[str, Any]:
            fetched = ctx.artifact("fetch_data")
            return {
                "ticker": fetched["ticker"],
                "facts": fetched["facts"],
                "metrics": ctx.artifact("compute_ratios")["metrics"],
                "filings": fetched["filings"],
                "peers": ctx.inputs.get("peers", {}),
                "call_excerpts": ctx.inputs.get("call_excerpts", []),
            }

        def debate(ctx) -> dict[str, Any]:
            notes = [ctx.artifact("fundamentals"), ctx.artifact("risk"),
                     ctx.artifact("market")]
            moderator = DebateModerator(rounds=settings.max_debate_rounds)
            return moderator.run(
                ctx, {"notes": notes, "reviewer_note": ctx.inputs.get("reviewer_note", "")}
            )

        def factcheck(ctx) -> dict[str, Any]:
            notes = [ctx.artifact("fundamentals"), ctx.artifact("risk"),
                     ctx.artifact("market")]
            claims = [f for n in notes for f in n.get("findings", []) if isinstance(f, dict)]
            return FactCheckerAgent().run(
                ctx,
                {
                    "claims": claims,
                    "observed_payloads": [
                        ctx.artifact("fetch_data"),
                        ctx.artifact("compute_ratios"),
                    ],
                    "evidence_excerpts": [n.get("narrative", "") for n in notes],
                },
            )

        def draft(ctx) -> dict[str, Any]:
            return ReportWriterAgent().run(
                ctx,
                {
                    "ticker": ctx.artifact("fetch_data")["ticker"],
                    "notes": [ctx.artifact("fundamentals"), ctx.artifact("risk"),
                              ctx.artifact("market")],
                    "debate": ctx.artifact("debate"),
                    "factcheck": ctx.artifact("factcheck"),
                    "metrics": ctx.artifact("compute_ratios")["metrics"],
                    "filings": ctx.artifact("fetch_data")["filings"],
                    "reviewer_note": ctx.inputs.get("reviewer_note", ""),
                },
            )

        def publish(ctx) -> dict[str, Any]:
            return {
                "published": True,
                "report": ctx.artifact("draft")["report_markdown"],
                "sources": ctx.artifact("draft").get("sources", []),
            }

        retry = RetryPolicy(
            attempts=settings.retry_max_attempts,
            base_delay_s=settings.retry_base_delay_s,
        )
        from equity_agents.approval import ApprovalPolicy

        return [
            Step(id="fetch_data", run=fetch_data, retry=retry),
            Step(id="compute_ratios", run=compute_ratios, depends_on=("fetch_data",),
                 retry=retry),
            Step(id="fundamentals",
                 run=lambda ctx: FundamentalsAgent().run(ctx, analyst_inputs(ctx)),
                 depends_on=("compute_ratios",), retry=retry),
            Step(id="risk", run=lambda ctx: RiskAgent().run(ctx, analyst_inputs(ctx)),
                 depends_on=("compute_ratios",), retry=retry),
            Step(id="market", run=lambda ctx: MarketAgent().run(ctx, analyst_inputs(ctx)),
                 depends_on=("compute_ratios",), retry=retry),
            Step(id="debate", run=debate,
                 depends_on=("fundamentals", "risk", "market"), retry=retry),
            Step(id="factcheck", run=factcheck, depends_on=("debate",), retry=retry),
            Step(id="draft", run=draft, depends_on=("factcheck",), retry=retry,
                 approval=ApprovalPolicy(kind="report_publish", rerun_from="debate")),
            Step(id="publish", run=publish, depends_on=("draft",), retry=retry),
        ]

    # -- execution -----------------------------------------------------------
    def execute(self, run_id: str, ticker: str | None = None, mandate: str = "") -> dict:
        """Run/resume the DAG for one diligence run.

        Raises AwaitApproval when paused at the gate, BudgetExceededError when
        a ceiling trips, StepFailure when retries are exhausted; the run status
        in MemoryStore is always consistent before these propagate.
        """
        run = self.store.get_run(run_id)
        if run is None:
            self.store.start_run(run_id, ticker or "UNKNOWN", mandate)
        elif ticker:
            self.store.set_run_status(run_id, RunStatus.RUNNING)
        ctx = make_run_context(
            run_id,
            settings=self.settings,
            store=self.store,
            tracer=Tracer.for_run(self.settings.trace_dir, run_id),
            budget=budget_from_settings(self.settings),
            llm=self._llm_factory(),
            tools=self.registry,
            inputs={"ticker": ticker or (run or {}).get("ticker", "UNKNOWN"),
                    "mandate": mandate},
        )
        self.store.set_run_status(run_id, RunStatus.RUNNING)
        try:
            outputs = self.orchestrator.execute(ctx)
        except BaseException:
            # Persist token spend even when the run pauses at the gate or is
            # aborted, so run-level usage stays truthful across resumes.
            self._record_usage(run_id, ctx)
            raise
        self._record_usage(run_id, ctx)
        self.store.set_run_status(run_id, RunStatus.PUBLISHED)
        return outputs

    def _record_usage(self, run_id: str, ctx) -> None:
        # Usage is cumulative across resumes: each execute() gets a fresh
        # BudgetGuard, so add this segment to what earlier segments recorded.
        snap = ctx.budget.snapshot()
        prev = self.store.get_run(run_id) or {}
        self.store.record_run_usage(
            run_id,
            int(prev.get("total_tokens", 0)) + snap["run_used"],
            round(float(prev.get("shadow_cost_usd", 0.0)) + snap["shadow_cost_usd"], 6),
        )
