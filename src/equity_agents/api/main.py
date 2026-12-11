"""FastAPI control plane: runs, approval queue, reports, traces.

Endpoint contract: docs/architecture.md section 8. ``create_app`` is the
dependency-injection seam — tests pass a ScriptedLlm-backed pipeline, so the
full approval loop is exercised offline. Runs execute as synchronous
BackgroundTasks (threadpool), keeping control-plane responses fast; for AWS,
the same app fronts API Gateway inside the always-free Lambda ceilings (README
deployment table) — the LLM itself stays local.
"""

from __future__ import annotations

import os
import uuid
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from equity_agents import __version__
from equity_agents.budget import BudgetExceededError
from equity_agents.config import Settings, get_settings
from equity_agents.memory.store import RunStatus
from equity_agents.orchestrator import AwaitApproval
from equity_agents.pipeline import ResearchPipeline
from equity_agents.tracing import read_trace, span_tree


class RunRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=12)
    mandate: str = Field(default="", max_length=2000)


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = None
    decided_by: str = "reviewer"


def create_app(settings: Settings | None = None, *, pipeline: ResearchPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Equity Research Agents", version=__version__)
    pipe = pipeline or ResearchPipeline.create(settings)

    def _execute(run_id: str, ticker: str) -> None:
        """Background worker: drive (or resume) one DAG; persist terminal states."""
        try:
            pipe.execute(run_id, ticker=ticker)
        except AwaitApproval:
            pass  # run status already awaiting_approval / rejected_revision
        except BudgetExceededError:
            pass  # pipeline/orchestrator already recorded budget_exceeded
        except Exception:
            run = pipe.store.get_run(run_id)
            if run and run["status"] not in (
                RunStatus.AWAITING_APPROVAL.value,
                RunStatus.BUDGET_EXCEEDED.value,
                RunStatus.PUBLISHED.value,
            ):
                pipe.store.set_run_status(run_id, RunStatus.FAILED)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.post("/api/runs", status_code=202)
    def start_run(request: RunRequest, background: BackgroundTasks) -> dict:
        run_id = uuid.uuid4().hex[:12]
        pipe.store.start_run(run_id, request.ticker.upper(), request.mandate)
        background.add_task(_execute, run_id, request.ticker.upper())
        return {"run_id": run_id, "status": RunStatus.QUEUED.value}

    @app.get("/api/runs")
    def list_runs(limit: int = 50) -> dict:
        return {"runs": pipe.store.list_runs(limit)}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = pipe.store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "no such run")
        return {**run, "budget": None, "pending_approval": _pending_for(run_id)}

    def _pending_for(run_id: str) -> dict | None:
        for row in pipe.gate.list_pending():
            if row["run_id"] == run_id:
                return row
        return None

    @app.get("/api/runs/{run_id}/report")
    def get_report(run_id: str) -> dict:
        step = pipe.store.get_step(run_id, "publish") or pipe.store.get_step(run_id, "draft")
        if not step or not step.get("output"):
            raise HTTPException(404, "no report yet")
        return {"run_id": run_id, **step["output"]}

    @app.get("/api/runs/{run_id}/trace")
    def get_trace(run_id: str) -> dict:
        path = settings.trace_dir / f"{run_id}.jsonl"
        if not path.exists():
            raise HTTPException(404, "no trace for run")
        return span_tree(read_trace(path))

    @app.get("/api/approvals")
    def approvals(status: str = "pending") -> dict:
        rows = pipe.store.list_approvals(status=None if status == "all" else status)
        return {"approvals": rows}

    @app.post("/api/approvals/{approval_id}")
    def decide(approval_id: str, request: DecisionRequest, background: BackgroundTasks) -> dict:
        row = pipe.store.get_approval(approval_id)
        if row is None:
            raise HTTPException(404, "no such approval")
        if request.decision == "reject" and not (request.note or "").strip():
            raise HTTPException(422, "rejection requires a note (fed back to the DAG)")
        updated = pipe.gate.decide(
            approval_id, request.decision, note=request.note,
            decided_by=request.decided_by,
        )
        run = pipe.store.get_run(row["run_id"])
        ticker = run["ticker"] if run else ""
        background.add_task(_execute, row["run_id"], ticker)
        return updated

    return app


# Module-level app for `uvicorn equity_agents.api.main:app`. Set
# EQUITY_AGENTS_MODULE_APP=0 (done in tests/conftest.py) to avoid touching
# the default data directory at import time.
app = None if os.getenv("EQUITY_AGENTS_MODULE_APP", "1") == "0" else create_app()
