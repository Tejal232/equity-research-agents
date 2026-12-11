"""Budget guard behaviors: reservations, ceilings, commit accounting."""

from __future__ import annotations

import pytest

from equity_agents.budget import BudgetConfig, BudgetExceededError, BudgetGuard
from equity_agents.llm import LlmUsage


def make_guard(**overrides) -> BudgetGuard:
    cfg = {
        "run_total_tokens": 1000,
        "step_tokens": 1000,
        "agent_tokens": 1000,
        "prompt_price_per_1k": 0.002,
        "completion_price_per_1k": 0.006,
    }
    cfg.update(overrides)
    return BudgetGuard(BudgetConfig(**cfg))


def test_reservation_that_would_cross_run_ceiling_raises_before_call():
    guard = make_guard()
    r1 = guard.reserve("writer", 700, step_id="draft")
    guard.commit(r1, LlmUsage(350, 350))
    # A different agent/step so only the *run* ceiling can trip (checks are
    # ordered step -> agent -> run; each local scope would pass here).
    with pytest.raises(BudgetExceededError) as err:
        guard.reserve("risk", 400, step_id="market")
    assert err.value.scope == "run"


def test_per_step_ceiling_is_enforced_independently_of_run_ceiling():
    guard = make_guard(step_tokens=300)
    with pytest.raises(BudgetExceededError) as err:
        guard.reserve("risk", 350, step_id="risk_step")
    assert err.value.scope == "step:risk_step"


def test_per_agent_ceiling_can_be_overridden_for_one_agent():
    guard = make_guard(per_agent_tokens={"debate": 200})
    with pytest.raises(BudgetExceededError) as err:
        guard.reserve("debate", 250, step_id="debate")
    assert err.value.scope == "agent:debate"
    # other agents keep the global ceiling
    guard.reserve("bull", 250, step_id="debate")


def test_abandoned_reservation_is_released_and_ceiling_again_available():
    guard = make_guard()
    reservation = guard.reserve("risk", 900, step_id="s1")
    guard.release(reservation)
    ok = guard.reserve("risk", 900, step_id="s2")
    guard.commit(ok, LlmUsage(500, 400))
    snap = guard.snapshot()
    assert snap["run_used"] == 900
    assert snap["pending"] == 0


def test_commit_records_shadow_hosted_cost_from_actual_usage():
    guard = make_guard(prompt_price_per_1k=0.01, completion_price_per_1k=0.02)
    reservation = guard.reserve("writer", 100, step_id="draft")
    cost = guard.commit(reservation, LlmUsage(prompt_tokens=1000, completion_tokens=500))
    assert cost == pytest.approx(0.02)  # 1000/1k*0.01 + 500/1k*0.02
    assert guard.snapshot()["shadow_cost_usd"] == pytest.approx(0.02)
