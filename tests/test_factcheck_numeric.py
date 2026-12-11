"""Fact-checker numeric audit: extraction, scale/percent matching, flagging."""

from __future__ import annotations

import pytest

from equity_agents.agents.factcheck import (
    FactCheckerAgent,
    collect_observed_values,
    extract_numbers,
    traceable,
)


def test_extract_numbers_applies_scale_suffixes_and_skips_bare_years():
    text = "Revenue of $10.3 billion grew 12% from 2023 to 2024; debt was 4.1T."
    # 2023/2024 skipped as years; float product is exact-enough, not bit-equal.
    assert extract_numbers(text) == pytest.approx([10.3e9, 12.0, 4.1e12])


def test_extract_numbers_handles_thousands_separators():
    assert extract_numbers("capex of 1,250m last fiscal year") == [1.25e9]


def test_traceable_matches_percent_form_and_scale_of_observed_values():
    observed = {0.12, 391.0e9, 0.43}
    assert traceable(12.0, observed)          # "12%" vs stored 0.12
    assert traceable(391, observed)           # 391 vs 391e9 (scale form)
    assert traceable(0.121, observed)         # rounding tolerance
    assert not traceable(999.0, observed)


def test_collect_observed_values_walks_nested_payloads_including_strings():
    payload = {"facts": {"revenue": {2024: 121.0e9}}, "note": "margin of 44%",
               "flagged": True}
    values = collect_observed_values(payload)
    assert values == {121.0e9, 44.0}  # booleans never leak in as 1.0


def test_factchecker_flags_claim_numbers_absent_from_tool_outputs(ctx):
    out = FactCheckerAgent().run(
        ctx,
        {
            "claims": [
                {"claim": "Revenue grew 10.0% year over year", "value": 0.10},
                {"claim": "Debt reached 999 trillion dollars", "value": None},
            ],
            "observed_payloads": [{"metrics": {"revenue_growth_yoy": {2024: 0.1}}}],
            "evidence_excerpts": ["growth steady"],
        },
    )
    assert out["numeric_traceability"] == 0.5
    assert out["flagged"][0]["reason"] == "untraceable_number"
    assert "999" in out["flagged"][0]["claim"]
    assert len(out["passed"]) == 1
