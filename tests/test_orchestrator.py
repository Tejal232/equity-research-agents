"""Orchestrator behaviors: ordering, retries, resume, cycles."""

from __future__ import annotations

import pytest

from equity_agents.memory.store import MemoryStore, StepStatus
from equity_agents.orchestrator import CycleError, Orchestrator, RetryPolicy, Step
from equity_agents.tools.registry import TransientToolError


def _noop_step(step_id: str, log: list[str], depends_on=(), **kw) -> Step:
    def run(ctx):
        log.append(step_id)
        return {"step": step_id}

    return Step(id=step_id, run=run, depends_on=depends_on, **kw)


def test_dag_executes_dependents_only_after_predecessors(ctx, store):
    log: list[str] = []
    orch = Orchestrator(
        [
            _noop_step("draft", log, depends_on=("factcheck",)),
            _noop_step("factcheck", log, depends_on=("notes",)),
            _noop_step("notes", log),
        ],
        store,
    )
    orch.execute(ctx)
    assert log == ["notes", "factcheck", "draft"]


def test_topological_order_is_deterministic_for_equal_ready_sets(ctx, store):
    log: list[str] = []
    orch = Orchestrator(
        [_noop_step(name, log) for name in ("zeta", "alpha", "mid")], store
    )
    assert orch.topological_order() == ["alpha", "mid", "zeta"]


def test_step_retries_transient_failure_three_times_with_exponential_backoff(ctx, store):
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky(_ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientToolError("rate limited")
        return {"value": calls["n"]}

    retry = RetryPolicy(attempts=3, base_delay_s=1.0, factor=3.0)
    orch = Orchestrator(
        [Step(id="flaky", run=flaky, retry=retry)], store, sleep=sleeps.append
    )
    out = orch.execute(ctx)
    assert out["flaky"] == {"value": 3}
    assert calls["n"] == 3
    assert sleeps == [1.0, 3.0]  # base * factor^(attempt-1)


def test_non_retryable_failure_fails_fast_after_first_attempt(ctx, store):
    calls = {"n": 0}

    def bad(_ctx):
        calls["n"] += 1
        raise RuntimeError("programming error")

    orch = Orchestrator([Step(id="bad", run=bad)], store, sleep=lambda s: None)
    with pytest.raises(Exception, match="bad"):
        orch.execute(ctx)
    assert calls["n"] == 1


def test_run_resumes_from_checkpointed_steps(ctx, store):
    log: list[str] = []
    steps = [_noop_step("first", log), _noop_step("second", log, depends_on=("first",))]
    # Pre-checkpoint 'first' as a previous (crashed) process would have left it.
    store.mark_step("test-run", "first", StepStatus.SUCCEEDED, output={"from": "cache"})
    orch = Orchestrator(steps, store)
    outputs = orch.execute(ctx)
    assert log == ["second"]  # first was not re-executed
    assert outputs["first"] == {"from": "cache"}


def test_cycle_in_step_graph_is_detected(store):
    a = Step(id="a", run=lambda ctx: {}, depends_on=("b",))
    b = Step(id="b", run=lambda ctx: {}, depends_on=("a",))
    orch = Orchestrator([a, b], store)
    with pytest.raises(CycleError):
        orch.topological_order()
