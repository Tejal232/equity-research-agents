"""Token budget enforcement.

The guard implements the *reserve-then-commit* protocol from
docs/architecture.md section 5: before an LLM call the caller must reserve an
estimated cost; if the reservation would cross any ceiling (step, agent, or
run) :class:`BudgetExceededError` is raised and the call is never made —
overspend is structurally impossible. After the call, actual server-reported
usage is committed (refunding or charging the difference). Shadow pricing turns
free local tokens into a hosted-equivalent dollar figure on every span.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from equity_agents.llm import LlmUsage


class BudgetExceededError(RuntimeError):
    """Raised when a reservation would cross a configured ceiling."""

    def __init__(self, scope: str, used: int, reserved: int, ceiling: int) -> None:
        self.scope, self.used, self.reserved, self.ceiling = scope, used, reserved, ceiling
        super().__init__(
            f"budget exceeded for {scope}: used={used} reserved={reserved} ceiling={ceiling}"
        )


@dataclass(frozen=True)
class BudgetConfig:
    run_total_tokens: int = 150_000
    step_tokens: int = 30_000
    agent_tokens: int = 60_000
    per_agent_tokens: dict[str, int] = field(default_factory=dict)
    prompt_price_per_1k: float = 0.002
    completion_price_per_1k: float = 0.006


@dataclass(frozen=True)
class Reservation:
    agent: str
    step_id: str | None
    est_tokens: int


class BudgetGuard:
    """Thread-safe run/step/agent token meter with shadow $ accounting."""

    def __init__(self, config: BudgetConfig) -> None:
        self._cfg = config
        self._lock = threading.Lock()
        self._used_run = 0
        self._used_agent: dict[str, int] = {}
        self._used_step: dict[str, int] = {}
        self._shadow_cost = 0.0
        self._reserved = 0
        self._pending_step: dict[str, int] = {}
        self._pending_agent: dict[str, int] = {}

    # -- reservation protocol ------------------------------------------------
    def reserve(self, agent: str, est_tokens: int, step_id: str | None = None) -> Reservation:
        """Check ceilings *including* the pending estimate; raise if it fails."""
        with self._lock:
            if step_id is not None:
                used = self._used_step.get(step_id, 0) + self._pending_for_step(step_id)
                self._check(f"step:{step_id}", used, est_tokens, self._cfg.step_tokens)
            agent_ceiling = self._cfg.per_agent_tokens.get(agent, self._cfg.agent_tokens)
            used = self._used_agent.get(agent, 0) + self._pending_for_agent(agent)
            self._check(f"agent:{agent}", used, est_tokens, agent_ceiling)
            self._check("run", self._used_run + self._reserved, est_tokens, self._cfg.run_total_tokens)
            self._reserved += est_tokens
            if step_id is not None:
                self._pending_step[step_id] = self._pending_step.get(step_id, 0) + est_tokens
            self._pending_agent[agent] = self._pending_agent.get(agent, 0) + est_tokens
            return Reservation(agent=agent, step_id=step_id, est_tokens=est_tokens)

    def commit(self, reservation: Reservation, usage: LlmUsage) -> float:
        """Replace the reservation with real usage; returns shadow cost of the call."""
        cost = (
            usage.prompt_tokens / 1000.0 * self._cfg.prompt_price_per_1k
            + usage.completion_tokens / 1000.0 * self._cfg.completion_price_per_1k
        )
        with self._lock:
            self._reserved -= reservation.est_tokens
            self._release_pending(reservation, reservation.est_tokens)
            self._used_run += usage.total
            self._used_agent[reservation.agent] = self._used_agent.get(reservation.agent, 0) + usage.total
            if reservation.step_id:
                self._used_step[reservation.step_id] = (
                    self._used_step.get(reservation.step_id, 0) + usage.total
                )
            self._shadow_cost += cost
        return cost

    def release(self, reservation: Reservation) -> None:
        """Drop a reservation when a call is abandoned (error path)."""
        with self._lock:
            self._reserved -= reservation.est_tokens
            self._release_pending(reservation, reservation.est_tokens)

    # -- inspection ------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "run_used": self._used_run,
                "run_ceiling": self._cfg.run_total_tokens,
                "pending": self._reserved,
                "per_agent_used": dict(self._used_agent),
                "per_step_used": dict(self._used_step),
                "shadow_cost_usd": round(self._shadow_cost, 6),
            }

    # -- internals ---------------------------------------------------------------
    def _check(self, scope: str, used: int, est: int, ceiling: int) -> None:
        if used + est > ceiling:
            raise BudgetExceededError(scope, used, est, ceiling)

    def _pending_for_step(self, step_id: str) -> int:
        return self._pending_step.get(step_id, 0)

    def _pending_for_agent(self, agent: str) -> int:
        return self._pending_agent.get(agent, 0)

    def _release_pending(self, reservation: Reservation, amount: int) -> None:
        self._pending_agent[reservation.agent] = max(
            0, self._pending_agent.get(reservation.agent, 0) - amount
        )
        if reservation.step_id:
            self._pending_step[reservation.step_id] = max(
                0, self._pending_step.get(reservation.step_id, 0) - amount
            )
