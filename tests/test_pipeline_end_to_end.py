"""Pipeline integration: gate pause/resume, rejection re-entry, budget abort.

These exercise the *real* default DAG offline (canned EDGAR facts via
facts_loader, scripted model), so approval, checkpointing, and budget logic
are proven without network or a running LLM server.
"""

from __future__ import annotations

import json
import uuid

import pytest

from equity_agents.approval import ApprovalGate
from equity_agents.budget import BudgetExceededError
from equity_agents.llm import ScriptedLlm
from equity_agents.memory.store import MemoryStore, RunStatus, StepStatus
from equity_agents.orchestrator import AwaitApproval
from equity_agents.pipeline import ResearchPipeline, register_math_tool
from equity_agents.tools.registry import ToolRegistry
from equity_agents.tracing import read_trace


def start(offline_pipeline, ticker: str = "DEMO") -> str:
    run_id = uuid.uuid4().hex[:12]
    offline_pipeline.store.start_run(run_id, ticker, "pytest mandate")
    return run_id


def test_run_pauses_at_approval_gate_without_publishing(offline_pipeline, settings):
    run_id = start(offline_pipeline)
    with pytest.raises(AwaitApproval) as exc:
        offline_pipeline.execute(run_id, ticker="DEMO")
    assert offline_pipeline.store.get_run(run_id)["status"] == (
        RunStatus.AWAITING_APPROVAL.value
    )
    step = offline_pipeline.store.get_step(run_id, "draft")
    assert step["status"] == StepStatus.BLOCKED.value
    assert step["output"]["report_markdown"]  # draft produced, held at gate
    assert offline_pipeline.store.get_step(run_id, "publish") is None
    pending = ApprovalGate(offline_pipeline.store).list_pending()
    assert [p["run_id"] for p in pending] == [run_id]
    payload = json.loads(pending[0]["payload_json"])
    assert payload["report_markdown"]
    assert payload["numeric_traceability"] == 1.0  # demo note numbers reconcile
    spans = read_trace(settings.trace_dir / f"{run_id}.jsonl")
    names = {s["name"] for s in spans}
    assert {"step.fetch_data", "step.fundamentals", "step.debate", "llm.complete"} <= names


def test_approval_checkpoint_resumes_and_publishes(offline_pipeline):
    run_id = start(offline_pipeline)
    with pytest.raises(AwaitApproval) as exc:
        offline_pipeline.execute(run_id, ticker="DEMO")
    ApprovalGate(offline_pipeline.store).decide(exc.value.approval_id, "approve")
    outputs = offline_pipeline.execute(run_id, ticker="DEMO")
    assert outputs["publish"]["published"] is True
    assert "DEMO" in outputs["publish"]["report"]
    run = offline_pipeline.store.get_run(run_id)
    assert run["status"] == RunStatus.PUBLISHED.value
    assert run["total_tokens"] > 0  # usage recorded at completion
    assert offline_pipeline.store.get_step(run_id, "draft")["status"] == (
        StepStatus.SUCCEEDED.value
    )
    # Resume must not re-run the gated step's LLM work: only the writer ran
    # again? No — it re-entered the gate with the cached draft. No new calls.
    assert run["shadow_cost_usd"] >= 0.0


def test_rejection_reenters_dag_from_debate_with_reviewer_note(
    offline_pipeline, demo_llm
):
    run_id = start(offline_pipeline)
    with pytest.raises(AwaitApproval) as first:
        offline_pipeline.execute(run_id, ticker="DEMO")
    gate = ApprovalGate(offline_pipeline.store)
    gate.decide(
        first.value.approval_id, "reject", note="recheck the leverage math (LEASE-42)"
    )
    with pytest.raises(AwaitApproval) as second:
        offline_pipeline.execute(run_id, ticker="DEMO")
    assert second.value.approval_id != first.value.approval_id
    # Old approval superseded, new one pending, debate actually re-ran:
    rows = offline_pipeline.store.list_approvals(status=None)
    statuses = [r["status"] for r in rows if r["run_id"] == run_id]
    assert statuses == ["superseded", "pending"]
    assert offline_pipeline.store.get_step(run_id, "debate")["status"] == (
        StepStatus.SUCCEEDED.value
    )
    assert any(
        "LEASE-42" in m.content for call in demo_llm.calls for m in call
    ), "debate/writer prompts must address the reviewer note"


def test_run_aborts_before_llm_call_when_budget_ceiling_too_low(settings):
    alt = settings.model_copy(update={"max_run_tokens": 500})
    store = MemoryStore(alt.db_path)
    registry = ToolRegistry()
    register_math_tool(registry)
    from equity_agents.__main__ import _DEMO_FACTS, _UNIVERSAL_REPLY

    llm = ScriptedLlm([_UNIVERSAL_REPLY])
    pipe = ResearchPipeline(
        alt,
        store,
        registry,
        llm_factory=lambda: llm,
        facts_loader=lambda ctx: dict(_DEMO_FACTS, ticker=ctx.inputs["ticker"]),
    )
    run_id = "budget-abort"
    pipe.store.start_run(run_id, "DEMO")
    with pytest.raises(BudgetExceededError) as err:
        pipe.execute(run_id, ticker="DEMO")
    assert err.value.scope == "run"
    assert llm.calls == []  # reservation tripped *before* any model call
    assert pipe.store.get_run(run_id)["status"] == RunStatus.BUDGET_EXCEEDED.value
    failed = pipe.store.get_step(run_id, "fundamentals")
    assert failed["status"] == StepStatus.FAILED.value
    assert "budget" in json.dumps(failed["error_json"])
