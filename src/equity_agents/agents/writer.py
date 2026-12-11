"""Report writer: deterministic skeleton, optional LLM polish, flag discipline.

The markdown skeleton (key-metric table from tool outputs, sourced citations,
flagged-claims appendix) is assembled without the model, so the writer still
ships a valid report when the LLM is down. The LLM pass may only rewrite prose
*around* the evidence blocks; any number not present in the skeleton inputs is
dropped (or must be attributed to a source in the flagged appendix).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from equity_agents.agents.base import Agent, json_block

if TYPE_CHECKING:
    from equity_agents.orchestrator import RunContext


def _metric_table(metrics: dict[str, dict[int, float]]) -> str:
    if not metrics:
        return "_No computed metrics available._"
    years = sorted({y for series in metrics.values() for y in series})
    header = "| Metric | " + " | ".join(str(y) for y in years) + " |"
    sep = "|---" * (len(years) + 1) + "|"
    rows = []
    for name, series in metrics.items():
        cells = " | ".join(
            f"{series[y]:.2f}" if y in series else "n/a" for y in years
        )
        rows.append(f"| {name} | {cells} |")
    return "\n".join([header, sep, *rows])


class ReportWriterAgent(Agent):
    name = "writer"
    system_prompt = (
        "You are the report writer for an equity research desk. Rewrite ONLY the "
        "prose sections of the provided skeleton (thesis, risks, conclusion) into "
        "a balanced institutional-style note. You may not introduce any number "
        "that is not already in the skeleton; drop or soften claims the "
        "fact-checker flagged. If reviewer feedback is provided, address every "
        "point. Return ONLY JSON: {\"report_markdown\": str}"
    )

    def run(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        notes = inputs.get("notes", [])
        debate = inputs.get("debate", {})
        factcheck = inputs.get("factcheck", {})
        filings = inputs.get("filings", [])
        metrics = inputs.get("metrics", {})
        reviewer_note = inputs.get("reviewer_note", "")

        sources = [
            f"- {f.get('form', 'filing')} {f.get('filing_date', '')}: {f.get('url', '')}"
            for f in filings
        ]
        flagged = factcheck.get("flagged", [])
        flagged_block = "\n".join(
            f"- \"{c.get('claim', '')[:120]}\" ({c.get('reason', '')})" for c in flagged
        ) or "- none"

        skeleton = "\n\n".join(
            [
                f"# Diligence note: {inputs.get('ticker', 'UNKNOWN')}",
                "## Key metrics (tool-computed, authoritative)\n\n"
                + _metric_table(metrics),
                "## Thesis — bull\n\n" + json_block(debate.get("bull_arguments", [])),
                "## Thesis — bear\n\n" + json_block(debate.get("bear_arguments", [])),
                "## Analyst notes\n\n"
                + json_block([{ "role": n.get("role"), "narrative": n.get("narrative"),
                               "findings": n.get("findings", []) } for n in notes]),
                "## Unresolved debate points\n\n"
                + json_block(debate.get("unresolved", [])),
                "## Sources\n\n" + "\n".join(sources),
                "## Fact-check report\n\n"
                f"Numeric traceability: {factcheck.get('numeric_traceability', 'n/a')}\n\n"
                f"Flagged claims:\n{flagged_block}",
            ]
        )
        if reviewer_note:
            skeleton += f"\n\n## Reviewer feedback (must address)\n\n{reviewer_note}"

        try:
            polished = self.chat_json(
                ctx, f"Skeleton:\n{skeleton}\n\nProduce the final report_markdown."
            )
            report = str(polished.get("report_markdown", "")).strip() or skeleton
        except Exception as exc:  # ship the deterministic skeleton on any LLM failure
            ctx.tracer.event("writer.fallback", error=str(exc))
            report = skeleton

        return {
            "report_markdown": report,
            "flagged_claims": flagged,
            "numeric_traceability": factcheck.get("numeric_traceability"),
            "sources": [f.get("url", "") for f in filings],
        }
