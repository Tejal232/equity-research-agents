"""Deterministic financial math — all arithmetic lives here, never in the model.

The fact-checker whitelists these outputs, so a number can only reach the
final report if it is an observed EDGAR value or derived by these functions.
Pure, dependency-free, unit-tested against hand-computed values.
"""

from __future__ import annotations

from typing import Callable, Mapping


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def pct_change(old: float | None, new: float | None) -> float | None:
    """Percent change from old -> new, as a fraction (0.12 == +12%)."""
    if old is None or new is None or old == 0:
        return None
    return (new - old) / abs(old)


def yoy_growth(series: Mapping[int, float]) -> dict[int, float]:
    years = sorted(series)
    out: dict[int, float] = {}
    for prev, curr in zip(years, years[1:]):
        change = pct_change(series[prev], series[curr])
        if change is not None:
            out[curr] = change
    return out


def _per_year(
    series: Mapping[int, float], fn: Callable[[int], float | None]
) -> dict[int, float]:
    result: dict[int, float] = {}
    for year in sorted(series):
        value = fn(year)
        if value is not None:
            result[year] = value
    return result


def derive_metrics(
    revenue: Mapping[int, float],
    gross_profit: Mapping[int, float] | None = None,
    operating_income: Mapping[int, float] | None = None,
    net_income: Mapping[int, float] | None = None,
    current_assets: Mapping[int, float] | None = None,
    current_liabilities: Mapping[int, float] | None = None,
    total_debt: Mapping[int, float] | None = None,
    equity: Mapping[int, float] | None = None,
    cfo: Mapping[int, float] | None = None,
    capex: Mapping[int, float] | None = None,
) -> dict[str, dict[int, float]]:
    """Compute a metrics panel {metric: {fiscal_year: value}} from fact series.

    Missing inputs are skipped, never guessed. Margins/ratios are fractions;
    capex is a positive spend magnitude (FCF = CFO - capex).
    """
    metrics: dict[str, dict[int, float]] = {}

    growth = yoy_growth(revenue)
    if growth:
        metrics["revenue_growth_yoy"] = growth
    if gross_profit:
        gm = _per_year(gross_profit, lambda y: safe_div(gross_profit[y], revenue.get(y)))
        if gm:
            metrics["gross_margin"] = gm
    if operating_income:
        om = _per_year(
            operating_income, lambda y: safe_div(operating_income[y], revenue.get(y))
        )
        if om:
            metrics["operating_margin"] = om
    if net_income:
        nm = _per_year(net_income, lambda y: safe_div(net_income[y], revenue.get(y)))
        if nm:
            metrics["net_margin"] = nm
    if current_assets and current_liabilities:
        cr = _per_year(
            current_assets, lambda y: safe_div(current_assets[y], current_liabilities.get(y))
        )
        if cr:
            metrics["current_ratio"] = cr
    if total_debt and equity:
        de = _per_year(total_debt, lambda y: safe_div(total_debt[y], equity.get(y)))
        if de:
            metrics["debt_to_equity"] = de
    if cfo and capex is not None:
        fcf = _per_year(cfo, lambda y: cfo[y] - capex.get(y, 0.0))
        if fcf:
            metrics["free_cash_flow"] = fcf
    return metrics
