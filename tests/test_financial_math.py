"""Deterministic financial math: hand-computed values, None-safe divisions."""

from __future__ import annotations

from equity_agents.tools.financial_math import (
    derive_metrics,
    pct_change,
    safe_div,
    yoy_growth,
)


def test_yoy_growth_hand_computed():
    assert yoy_growth({2022: 100.0, 2023: 110.0, 2024: 99.0}) == {
        2023: 0.1,
        2024: -0.1,
    }


def test_pct_change_uses_absolute_base_so_negative_revenue_reads_correctly():
    assert pct_change(-5.0, -10.0) == -1.0  # loss doubled


def test_safe_div_guards_zero_and_missing_denominators():
    assert safe_div(10.0, 0.0) is None
    assert safe_div(None, 2.0) is None
    assert safe_div(9.0, 3.0) == 3.0


def test_derive_metrics_full_panel_matches_hand_calculations():
    metrics = derive_metrics(
        revenue={2023: 100.0, 2024: 121.0},
        gross_profit={2023: 42.0, 2024: 53.24},
        net_income={2024: 31.0},
        current_assets={2024: 60.0},
        current_liabilities={2024: 68.0},
        total_debt={2024: 28.0},
        equity={2024: 85.0},
        cfo={2024: 38.0},
        capex={2024: 10.0},
    )
    assert metrics["revenue_growth_yoy"] == {2024: 0.21}
    assert metrics["gross_margin"] == {2023: 0.42, 2024: 0.44}
    assert metrics["net_margin"] == {2024: 31.0 / 121.0}
    assert metrics["current_ratio"] == {2024: 60.0 / 68.0}
    assert metrics["debt_to_equity"] == {2024: 28.0 / 85.0}
    assert metrics["free_cash_flow"] == {2024: 28.0}


def test_derive_metrics_skips_missing_inputs_instead_of_guessing():
    metrics = derive_metrics(revenue={2024: 100.0})  # single year: no growth pair
    assert metrics == {}
