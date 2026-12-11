"""Adversarial debate: bull vs bear researchers, moderated, early-stopping.

Two researcher agents re-read the analyst notes and attack each other's thesis
for up to ``settings.max_debate_rounds`` rounds, stopping early when both
signal consensus. The moderator merges the surviving arguments into a balanced
thesis the writer must reflect. Debate exists to kill one-sided drafts — the
evaluation plan ablates it to prove its worth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from equity_agents.agents.base import Agent, json_block

if TYPE_CHECKING:
    from equity_agents.orchestrator import RunContext

_STANCE_PROMPT = (
    "You are the {stance} researcher in an investment committee debate about "
    "{ticker}. Argue strictly from the evidence provided: {stance_guidance}. "
    "Every argument must cite a finding (number or filing reference); rhetoric "
    "without evidence is disqualified. Concede a point only when the other side "
    "produces stronger evidence, and set consensus=true only if no material "
    "disagreement remains. Return ONLY JSON: "
    '{{"arguments": [str], "concessions": [str], "attacks": [str], '
    '"consensus": bool}}'
)

_RESEARCHER_CONTRACT = {
    "bull": "defend the investability case: growth durability, margins, FCF, moat",
    "bear": "attack the investability case: leverage, deceleration, valuation risk, "
    "disclosed risks",
}


class ResearcherAgent(Agent):
    def __init__(self, stance: str) -> None:
        if stance not in _RESEARCHER_CONTRACT:
            raise ValueError(f"unknown stance: {stance}")
        self.stance = stance
        self.name = f"{stance}_researcher"
        self.system_prompt = _STANCE_PROMPT.format(
            stance=stance, ticker="the target company",
            stance_guidance=_RESEARCHER_CONTRACT[stance],
        )
        self.temperature = 0.4  # a little diversity in argument generation

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        prior = inputs.get("prior_round") or {}
        prompt = (
            f"Analyst notes: {json_block(inputs.get('notes', []))}\n"
            f"Opposition's last move: {json_block(prior)}\n"
            f"Reviewer feedback (mandatory to address if present): "
            f"{json_block(inputs.get('reviewer_note', ''))}\n"
            f"Round {inputs.get('round', 1)}: make your {self.stance} case."
        )
        reply = self.chat_json(ctx, prompt)
        reply["stance"] = self.stance
        return reply


class DebateModerator:
    """Runs the exchange; not itself an LLM role (no extra token spend)."""

    def __init__(self, rounds: int = 3) -> None:
        self.rounds = rounds
        self.bull = ResearcherAgent("bull")
        self.bear = ResearcherAgent("bear")

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        notes = inputs.get("notes", [])
        reviewer_note = inputs.get("reviewer_note", "")
        last_bull: dict[str, Any] = {}
        last_bear: dict[str, Any] = {}
        transcript: list[dict[str, Any]] = []
        rounds_used = 0
        for round_no in range(1, self.rounds + 1):
            rounds_used = round_no
            bull_payload = {
                "notes": notes, "prior_round": last_bear, "round": round_no,
                "reviewer_note": reviewer_note,
            }
            bear_payload = {
                "notes": notes, "prior_round": last_bull, "round": round_no,
                "reviewer_note": reviewer_note,
            }
            with ctx.tracer.span("debate.round", round=round_no):
                last_bull = self.bull.run(ctx, bull_payload)
                last_bear = self.bear.run(ctx, bear_payload)
            transcript.append({"round": round_no, "bull": last_bull, "bear": last_bear})
            if last_bull.get("consensus") and last_bear.get("consensus"):
                ctx.tracer.event("debate.consensus", round=round_no)
                break

        unresolved = [
            a
            for side in (last_bull, last_bear)
            for a in side.get("attacks", [])
            if isinstance(a, str)
        ]
        return {
            "rounds_used": rounds_used,
            "bull_arguments": last_bull.get("arguments", []),
            "bear_arguments": last_bear.get("arguments", []),
            "concessions": last_bull.get("concessions", [])
            + last_bear.get("concessions", []),
            "unresolved": unresolved,
            "transcript": transcript,
        }
