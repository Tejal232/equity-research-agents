"""Agent plumbing: JSON parsing, budget release on failure, debate dynamics."""

from __future__ import annotations

import json

import pytest

from equity_agents.agents.base import MalformedAgentOutput, parse_json_object
from equity_agents.agents.debate import DebateModerator, ResearcherAgent
from equity_agents.agents.writer import ReportWriterAgent
from equity_agents.llm import LlmError, ScriptedLlm


def test_parse_json_object_tolerates_markdown_fences_and_prose():
    text = 'Sure! Here you go:\n```json\n{"a": 1, "b": [2]}\n```\nThanks.'
    assert parse_json_object(text) == {"a": 1, "b": [2]}


def test_parse_json_object_raises_retryable_error_on_garbage():
    with pytest.raises(MalformedAgentOutput):
        parse_json_object("I could not answer that.")


def test_failed_llm_call_releases_budget_reservation(ctx, boom_llm):
    ctx.llm = boom_llm
    with pytest.raises(LlmError):
        ReportWriterAgent().chat(ctx, "write the note")
    snap = ctx.budget.snapshot()
    assert snap["pending"] == 0 and snap["run_used"] == 0


def test_writer_ships_deterministic_skeleton_when_model_is_down(ctx, boom_llm):
    ctx.llm = boom_llm
    out = ReportWriterAgent().run(
        ctx,
        {
            "ticker": "DEMO",
            "notes": [],
            "debate": {"bull_arguments": ["growth"], "bear_arguments": ["leverage"]},
            "factcheck": {"flagged": [{"claim": "x", "reason": "untraceable_number"}],
                          "numeric_traceability": 0.5},
            "metrics": {"gross_margin": {2023: 0.43, 2024: 0.44}},
            "filings": [{"form": "10-K", "filing_date": "2024-11-01", "url": "u"}],
            "reviewer_note": "tighten the risk section (RISK-9)",
        },
    )
    report = out["report_markdown"]
    assert "Key metrics" in report and "0.44" in report
    assert "untraceable_number" in report  # flags reach the appendix
    assert "RISK-9" in report  # reviewer feedback section included
    assert out["sources"] == ["u"]


def _debate_reply(consensus: bool) -> str:
    return json.dumps(
        {"arguments": ["a"], "concessions": [], "attacks": ["x"], "consensus": consensus}
    )


def test_debate_stops_early_once_both_sides_signal_consensus(ctx):
    ctx.llm = ScriptedLlm([_debate_reply(False), _debate_reply(False),
                           _debate_reply(True), _debate_reply(True)])
    out = DebateModerator(rounds=3).run(ctx, {"notes": []})
    assert out["rounds_used"] == 2  # stopped before the configured max
    assert len(out["transcript"]) == 2
    assert out["bull_arguments"] == ["a"]


def test_debate_honours_round_cap_without_consensus(ctx):
    ctx.llm = ScriptedLlm([_debate_reply(False)])
    out = DebateModerator(rounds=2).run(ctx, {"notes": []})
    assert out["rounds_used"] == 2
    assert len(ctx.llm.calls) == 4  # 2 rounds x (bull + bear)


def test_researcher_rejects_unknown_stance():
    with pytest.raises(ValueError, match="unknown stance"):
        ResearcherAgent("neutral")
