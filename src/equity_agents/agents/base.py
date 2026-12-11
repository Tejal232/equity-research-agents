"""Agent base class: prompt contract + budget-gated, traced LLM access.

Every model call an agent makes goes through :meth:`Agent.chat`, which
(1) reserves tokens against the run/step/agent budgets *before* the call,
(2) wraps the call in a trace span, (3) commits actual usage afterwards.
Agents never touch the LLM client directly — that is what makes the budget
invariant ("over-ceiling is impossible") hold.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from equity_agents.llm import ChatMessage, LlmResponse, estimate_tokens

if TYPE_CHECKING:  # avoids an import cycle; RunContext lives in orchestrator
    from equity_agents.orchestrator import RunContext

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class MalformedAgentOutput(ValueError):
    """Model returned non-JSON/unparseable structure. Orchestrator retries."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Best-effort extraction of a single JSON object from model text."""
    fenced = _FENCE_RE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        raise MalformedAgentOutput(f"no JSON object found in: {candidate[:120]!r}")
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MalformedAgentOutput(f"invalid JSON ({exc.msg}): {candidate[:120]!r}") from exc
    if not isinstance(parsed, dict):
        raise MalformedAgentOutput(f"expected object, got {type(parsed).__name__}")
    return parsed


def json_block(payload: Any) -> str:
    """Compact JSON for embedding tool outputs into prompts."""
    return json.dumps(payload, separators=(",", ":"), default=str)


class Agent(ABC):
    name: str = "agent"
    system_prompt: str = ""
    max_tokens: int = 1024
    temperature: float = 0.2

    @abstractmethod
    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        """Produce this agent's structured output; raise on unusable input."""

    # -- shared plumbing ----------------------------------------------------
    def chat(self, ctx: "RunContext", user_prompt: str, *, json_mode: bool = True) -> LlmResponse:
        messages = [
            ChatMessage("system", self.system_prompt),
            ChatMessage("user", user_prompt),
        ]
        estimate = sum(estimate_tokens(m.content) for m in messages) + self.max_tokens
        step_id = ctx.current_step_id or self.name
        reservation = ctx.budget.reserve(self.name, estimate, step_id=step_id)
        try:
            with ctx.tracer.span("llm.complete", agent=self.name):
                response = ctx.llm.complete(
                    messages,
                    model=ctx.settings.chat_model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    json_mode=json_mode,
                )
        except BaseException:
            ctx.budget.release(reservation)
            raise
        shadow_cost = ctx.budget.commit(reservation, response.usage)
        ctx.tracer.event(
            "llm.usage",
            agent=self.name,
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            shadow_cost_usd=round(shadow_cost, 6),
        )
        return response

    def chat_json(self, ctx: "RunContext", user_prompt: str) -> dict[str, Any]:
        """Chat + strict object parse; parse failures raise MalformedAgentOutput."""
        return parse_json_object(self.chat(ctx, user_prompt).text)
