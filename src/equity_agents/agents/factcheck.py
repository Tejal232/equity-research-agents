"""Fact-checker: deterministic numeric audit first, LLM audit of prose second.

The core of the project's faithfulness story: every numeric literal extracted
from agent claims must match an *observed* value (XBRL fact or tool-derived
ratio) within tolerance — accounting for scale ("10.3B" vs 10300000000) and
percent form ("12%" vs 0.12). Numbers that fail are flagged and the writer must
drop or attribute them. This pass is pure code: it works with the LLM down and
it is the source of the >=95% numeric faithfulness target.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from equity_agents.agents.base import Agent, json_block

if TYPE_CHECKING:
    from equity_agents.orchestrator import RunContext

# Number with optional thousands separators/decimals + optional scale suffix.
# Single-letter suffixes require a word boundary so "2023 to 2024" never reads
# the "t" of "to" as trillion.
_NUMBER_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*(billion|trillion|million|bn|[bBmMTkK](?![A-Za-z]))?"
)
_SUFFIX_SCALE = {
    "billion": 1e9, "bn": 1e9, "b": 1e9, "B": 1e9,
    "million": 1e6, "m": 1e6, "M": 1e6,
    "trillion": 1e12, "t": 1e12, "T": 1e12,
    "k": 1e3, "K": 1e3,
}
_PLURAL_UNITS = re.compile(r"\b(billions?|millions?|trillions?)\b", re.IGNORECASE)


def extract_numbers(text: str) -> list[float]:
    """Numeric literals with scale applied; bare years (1900-2100) skipped."""
    out: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        suffix = match.group(2)
        scaled = value * _SUFFIX_SCALE[suffix] if suffix else value
        is_year_like = (
            suffix is None and value.is_integer() and 1900 <= value <= 2100
            and "." not in raw and "," not in raw
        )
        if is_year_like:
            continue
        out.append(scaled)
    return out


def collect_observed_values(payload: Any, into: set[float] | None = None) -> set[float]:
    """Walk any JSON-like structure and collect every numeric value in it."""
    values: set[float] = into if into is not None else set()
    if isinstance(payload, bool):
        return values
    if isinstance(payload, (int, float)):
        values.add(float(payload))
    elif isinstance(payload, dict):
        for v in payload.values():
            collect_observed_values(v, values)
    elif isinstance(payload, (list, tuple)):
        for v in payload:
            collect_observed_values(v, values)
    elif isinstance(payload, str):
        # Numbers embedded in tool-produced strings (e.g. "10.3 billion") count.
        if _PLURAL_UNITS.search(payload) or any(c.isdigit() for c in payload):
            for n in extract_numbers(payload):
                values.add(n)
    return values


def traceable(
    value: float,
    observed: set[float],
    rel_tol: float = 0.005,
    abs_tol: float = 0.01,
) -> bool:
    """True if value matches an observed number under tolerant unit conversions.

    Compares the value itself plus common reformulations: percent form
    ("12" in text vs 0.12 stored) and SI-scale shifts (1e3..1e12), each with a
    relative/absolute tolerance. Deterministic and cheap by design.
    """
    forms = [value, value / 100.0]
    for scale in (1e3, 1e6, 1e9, 1e12):
        forms.append(value * scale)
        forms.append(value / scale)
    for obs in observed:
        tol = max(abs_tol, rel_tol * abs(obs))
        if any(abs(form - obs) <= tol for form in forms):
            return True
    return False


class FactCheckerAgent(Agent):
    name = "fact_checker"
    system_prompt = (
        "You are the compliance fact-checker. Given draft claims and the evidence "
        "excerpts they rely on, judge each *qualitative* claim as supported, "
        "overstated, or unsupported. Never bless a claim the evidence does not "
        "carry. Return ONLY JSON: {\"verdicts\": [{\"claim\": str, \"verdict\": "
        "\"supported|overstated|unsupported\", \"reason\": str}]} "
    )

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        claims: list[dict[str, Any]] = inputs.get("claims", [])
        observed = collect_observed_values(inputs.get("observed_payloads", []))

        flagged: list[dict[str, Any]] = []
        passed: list[dict[str, Any]] = []
        total_numbers = 0
        traceable_numbers = 0
        for claim in claims:
            text = str(claim.get("claim", ""))
            for value in extract_numbers(text):
                total_numbers += 1
                if traceable(value, observed):
                    traceable_numbers += 1
                else:
                    flagged.append(
                        {"claim": text, "value": value, "reason": "untraceable_number"}
                    )
                    break
            else:
                passed.append(claim)

        # Second pass: LLM judgement of qualitative claims (skippable if down).
        qualitative = [c for c in passed if c.get("value") is None]
        if qualitative and ctx.settings.max_run_tokens:
            try:
                verdict_payload = self.chat_json(
                    ctx,
                    f"Claims: {json_block(qualitative)}\n"
                    f"Evidence excerpts: {json_block(inputs.get('evidence_excerpts', []))}",
                )
                verdicts = verdict_payload.get("verdicts", [])
                for verdict in verdicts:
                    if verdict.get("verdict") in ("overstated", "unsupported"):
                        flagged.append(
                            {"claim": verdict.get("claim", ""), "value": None,
                             "reason": f"llm:{verdict.get('verdict')}"}
                        )
                        passed = [c for c in passed if c.get("claim") != verdict.get("claim")]
            except Exception as exc:  # fact-check must not sink the run
                ctx.tracer.event("factcheck.llm_pass_failed", error=str(exc))

        coverage = (
            round(traceable_numbers / total_numbers, 4) if total_numbers else 1.0
        )
        ctx.tracer.event(
            "factcheck.summary", traceable=traceable_numbers, total=total_numbers
        )
        return {
            "passed": passed,
            "flagged": flagged,
            "numeric_traceability": coverage,
            "observed_value_count": len(observed),
        }
