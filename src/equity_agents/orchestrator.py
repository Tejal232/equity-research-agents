"""Hand-rolled DAG orchestrator: checkpointing, retries, budgets, approval gates.

This module is deliberately framework-free so every control-flow decision is
auditable (README "Why this is L4-level"). Responsibilities:

1. topologically order registered steps (deterministic Kahn sort),
2. execute steps exactly once per success — a step whose checkpoint exists in
   MemoryStore is skipped, which gives resume-after-crash for free,
3. retry transient failures with capped exponential backoff (injectable sleep
   so tests are instant),
4. pause runs at approval gates and support DAG re-entry on rejection,
5. record every step, retry, and LLM call as trace spans; check the budget
   guard before any agent step starts.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from equity_agents.agents.base import MalformedAgentOutput
from equity_agents.approval import ApprovalGate, ApprovalPolicy
from equity_agents.budget import BudgetConfig, BudgetExceededError, BudgetGuard
from equity_agents.config import Settings, get_settings
from equity_agents.llm import LlmClient
from equity_agents.memory.store import MemoryStore, RunStatus, StepStatus
from equity_agents.tools.registry import ToolRegistry, TransientToolError
from equity_agents.tracing import Tracer


@dataclass
class RunContext:
    """Everything a step may need; owned by the orchestrator, handed to steps."""

    run_id: str
    settings: Settings
    store: MemoryStore
    tracer: Tracer
    budget: BudgetGuard
    llm: LlmClient
    tools: ToolRegistry
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    current_step_id: str | None = None

    def tool(self, name: str, **arguments: Any) -> dict[str, Any]:
        with self.tracer.span(f"tool.{name}", step=self.current_step_id or "-"):
            try:
                return self.tools.call(name, arguments)
            except TransientToolError:
                raise
            except Exception as exc:
                # Tool failures are recorded; retryability is the caller's call.
                self.tracer.event("tool.error", tool=name, error=str(exc))
                raise

    def artifact(self, step_id: str) -> dict[str, Any]:
        """Output of an earlier step (guaranteed present after topo order)."""
        if step_id not in self.outputs:
            raise KeyError(f"step {step_id} has no output in run {self.run_id}")
        return self.outputs[step_id]


class StepFailure(RuntimeError):
    def __init__(self, step_id: str, last_error: BaseException) -> None:
        self.step_id = step_id
        self.last_error = last_error
        super().__init__(f"step {step_id!r} failed: {last_error!r}")


class AwaitApproval(RuntimeError):
    def __init__(self, run_id: str, approval_id: str, state: str) -> None:
        self.run_id, self.approval_id, self.state = run_id, approval_id, state
        super().__init__(f"run {run_id} awaiting approval ({state}) {approval_id}")


class CycleError(ValueError):
    pass


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    base_delay_s: float = 2.0
    factor: float = 2.0
    max_delay_s: float = 30.0
    retry_on: tuple[type[BaseException], ...] = (
        TransientToolError,
        MalformedAgentOutput,
        TimeoutError,
        ConnectionError,
    )

    def should_retry(self, exc: BaseException) -> bool:
        return isinstance(exc, self.retry_on) and not isinstance(exc, BudgetExceededError)

    def delay(self, attempt: int) -> float:
        return min(self.max_delay_s, self.base_delay_s * self.factor ** (attempt - 1))


@dataclass
class Step:
    id: str
    run: Callable[[RunContext], dict[str, Any]]
    depends_on: tuple[str, ...] = ()
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    approval: ApprovalPolicy | None = None
    # Budget check happens before this many estimated tokens are spent; steps
    # below the floor still run their deterministic work.
    min_run_tokens: int = 0


class Orchestrator:
    def __init__(
        self,
        steps: Sequence[Step],
        store: MemoryStore,
        gate: ApprovalGate | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._steps = {s.id: s for s in steps}
        if len(self._steps) != len(steps):
            raise ValueError("duplicate step ids")
        for s in steps:
            for dep in s.depends_on:
                if dep not in self._steps:
                    raise ValueError(f"step {s.id} depends on unknown {dep}")
        self._store = store
        self._gate = gate
        self._sleep = sleep

    def topological_order(self) -> list[str]:
        indeg = {sid: 0 for sid in self._steps}
        children: dict[str, list[str]] = {sid: [] for sid in self._steps}
        for sid, step in self._steps.items():
            for dep in step.depends_on:
                indeg[sid] += 1
                children[dep].append(sid)
        ready = sorted(sid for sid, d in indeg.items() if d == 0)
        order: list[str] = []
        while ready:
            sid = ready.pop(0)
            order.append(sid)
            for child in children[sid]:
                indeg[child] -= 1
                if indeg[child] == 0:
                    ready.append(child)
            ready.sort()
        if len(order) != len(self._steps):
            raise CycleError("step graph contains a cycle")
        return order

    # -- execution ------------------------------------------------------------
    def execute(self, ctx: RunContext) -> dict[str, Any]:
        order = self.topological_order()
        idx = 0
        while idx < len(order):
            step = self._steps[order[idx]]
            checkpoint = self._store.get_step(ctx.run_id, step.id)
            if checkpoint and checkpoint["status"] == StepStatus.SUCCEEDED.value:
                ctx.outputs[step.id] = checkpoint["output"] or {}
                idx += 1
                continue
            if (
                checkpoint
                and checkpoint["status"] == StepStatus.BLOCKED.value
                and checkpoint["output"]
            ):
                # Gated step already produced output; re-enter the gate, not the LLM.
                ctx.outputs[step.id] = checkpoint["output"]
                idx = self._apply_gate(ctx, step, order, idx, checkpoint["output"])
                continue
            ctx.outputs.pop(step.id, None)
            out = self._run_step(ctx, step)
            ctx.outputs[step.id] = out
            if step.approval is not None:
                idx = self._apply_gate(ctx, step, order, idx, out)
                continue
            idx += 1
        return ctx.outputs

    def _apply_gate(
        self,
        ctx: RunContext,
        step: Step,
        order: list[str],
        idx: int,
        out: dict[str, Any],
    ) -> int:
        assert step.approval is not None and self._gate is not None
        policy = step.approval
        row = self._gate.decision_for(ctx.run_id, step.id)
        if row is None or row["status"] == "superseded":
            approval_id = self._gate.request(
                ctx.run_id, step.id, policy.kind, self._gate_payload(step, out)
            )
            self._store.mark_step(
                ctx.run_id, step.id, StepStatus.BLOCKED, output=out
            )
            self._store.set_run_status(ctx.run_id, RunStatus.AWAITING_APPROVAL)
            raise AwaitApproval(ctx.run_id, approval_id, "pending")
        if row["status"] == "pending":
            self._gate.expire_stale()
            row = self._gate.decision_for(ctx.run_id, step.id) or row
            if row["status"] == "pending":
                raise AwaitApproval(ctx.run_id, row["approval_id"], "pending")
        if row["status"] == "expired":
            self._store.set_run_status(ctx.run_id, RunStatus.FAILED)
            raise AwaitApproval(ctx.run_id, row["approval_id"], "expired")
        if row["status"] == "rejected":
            return self._reopen_from_rejection(ctx, policy, order, idx, row)
        # approved: checkpoint the gated step and move on.
        self._store.mark_step(ctx.run_id, step.id, StepStatus.SUCCEEDED, output=out)
        return idx + 1

    def _reopen_from_rejection(
        self,
        ctx: RunContext,
        policy: ApprovalPolicy,
        order: list[str],
        idx: int,
        row: dict[str, Any],
    ) -> int:
        if policy.rerun_from not in order:
            raise ValueError(f"rerun_from {policy.rerun_from!r} not in DAG")
        start = order.index(policy.rerun_from)
        ctx.inputs["reviewer_note"] = row.get("note") or ""
        ctx.tracer.event(
            "approval.rejected.reopen", from_step=policy.rerun_from,
            approval_id=row["approval_id"],
        )
        self._store.set_run_status(ctx.run_id, RunStatus.REJECTED_REVISION)
        for stale in order[start : idx + 1]:
            ctx.outputs.pop(stale, None)
            self._store.mark_step(ctx.run_id, stale, StepStatus.PENDING)
        # The fresh decision row still says 'rejected'; clear the gate slot by
        # requesting a new approval when the writer step completes again.
        self._store.update_approval(row["approval_id"], "superseded", row.get("note"), None)
        return start

    @staticmethod
    def _gate_payload(step: Step, out: dict[str, Any]) -> dict[str, Any]:
        """What the reviewer sees: the report plus its audit summary."""
        return {
            "step": step.id,
            "report_markdown": out.get("report_markdown"),
            "numeric_traceability": out.get("numeric_traceability"),
            "flagged_claims": out.get("flagged_claims", []),
        }

    def _run_step(self, ctx: RunContext, step: Step) -> dict[str, Any]:
        attempts = max(1, step.retry.attempts)
        last_error: BaseException | None = None
        for attempt in range(1, attempts + 1):
            ctx.current_step_id = step.id
            self._store.mark_step(ctx.run_id, step.id, StepStatus.RUNNING, attempt=attempt)
            try:
                with ctx.tracer.span(f"step.{step.id}", attempt=attempt):
                    out = step.run(ctx)
                if not isinstance(out, dict):
                    raise TypeError(f"step {step.id} must return dict")
            except BudgetExceededError as exc:
                self._store.mark_step(
                    ctx.run_id, step.id, StepStatus.FAILED,
                    error={"budget": json.dumps(exc.args)}, attempt=attempt,
                )
                self._store.set_run_status(ctx.run_id, RunStatus.BUDGET_EXCEEDED)
                raise
            except Exception as exc:  # noqa: BLE001 — classified just below
                last_error = exc
                self._store.mark_step(
                    ctx.run_id, step.id, StepStatus.FAILED,
                    error={"type": type(exc).__name__, "msg": str(exc)}, attempt=attempt,
                )
                ctx.tracer.event(
                    "step.failed", step=step.id, attempt=attempt, error=repr(exc)
                )
                if attempt < attempts and step.retry.should_retry(exc):
                    delay = step.retry.delay(attempt)
                    ctx.tracer.event("step.retry_scheduled", step=step.id, delay_s=delay)
                    self._sleep(delay)
                    continue
                raise StepFailure(step.id, exc) from exc
            self._store.mark_step(
                ctx.run_id, step.id, StepStatus.SUCCEEDED, output=out, attempt=attempt
            )
            return out
        raise StepFailure(step.id, last_error or RuntimeError("no attempt ran"))


def make_run_context(
    run_id: str,
    *,
    settings: Settings | None = None,
    store: MemoryStore,
    tracer: Tracer,
    budget: BudgetGuard,
    llm: LlmClient,
    tools: ToolRegistry,
    inputs: dict[str, Any] | None = None,
) -> RunContext:
    return RunContext(
        run_id=run_id,
        settings=settings or get_settings(),
        store=store,
        tracer=tracer,
        budget=budget,
        llm=llm,
        tools=tools,
        inputs=dict(inputs or {}),
    )


def budget_from_settings(settings: Settings) -> BudgetGuard:
    return BudgetGuard(
        BudgetConfig(
            run_total_tokens=settings.max_run_tokens,
            step_tokens=settings.max_step_tokens,
            agent_tokens=settings.max_agent_tokens,
            prompt_price_per_1k=settings.shadow_prompt_price_per_1k,
            completion_price_per_1k=settings.shadow_completion_price_per_1k,
        )
    )
