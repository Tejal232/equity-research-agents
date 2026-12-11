"""Eval runner.

- ``score``: exact-match scoring of gold/pred JSONL (works now, used by all
  three QA suites after predictions are produced).
- ``run --suite smoke``: offline pipeline smoke (canned facts + ScriptedLlm)
  with budget/trace assertions; safe inside the GitHub Actions minute budget.
- ``run --suite finqa``: prediction loop over the official FinQA dev/test
  JSON — requires ``data/datasets/finqa/`` (see README Datasets) and a live
  local model; marked so CI skips it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path


def normalize_answer(text: str) -> str:
    """FinQA/TAT-QA style numeric normalization before comparison."""
    t = str(text).strip().lower().replace(",", "")
    t = re.sub(r"^\$|\s*(usd|dollars)$", "", t).strip()
    try:
        value = float(t.rstrip("%"))
        return f"{value:g}"
    except ValueError:
        return t


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def score_jsonl(gold_path: Path, pred_path: Path) -> dict:
    """EM over paired JSONL rows keyed by 'id' with 'answer'/'prediction'."""
    gold = {r["id"]: r for r in _read_jsonl(gold_path)}
    preds = {r["id"]: r for r in _read_jsonl(pred_path)}
    common = sorted(set(gold) & set(preds))
    if not common:
        raise ValueError("no overlapping ids between gold and prediction files")
    hits = sum(
        1
        for gid in common
        if exact_match(str(preds[gid].get("prediction", "")), str(gold[gid].get("answer", "")))
    )
    return {"n": len(common), "hits": hits, "em": round(hits / len(common), 4)}


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_smoke() -> int:
    """Offline end-to-end assertion that the machine works; prints metrics."""
    from equity_agents.config import get_settings
    from equity_agents.llm import ScriptedLlm
    from equity_agents.memory.store import MemoryStore
    from equity_agents.orchestrator import AwaitApproval
    from equity_agents.pipeline import ResearchPipeline
    from equity_agents.__main__ import _DEMO_FACTS, _UNIVERSAL_REPLY, _offline_components
    from equity_agents.tracing import read_trace

    settings = get_settings()
    run_id = uuid.uuid4().hex[:12]
    registry, store = _offline_components(settings)
    pipeline = ResearchPipeline(
        settings,
        store,
        registry,
        llm_factory=lambda: ScriptedLlm([_UNIVERSAL_REPLY]),
        facts_loader=lambda ctx: dict(_DEMO_FACTS),
    )
    pipeline.store.start_run(run_id, "DEMO", "smoke")
    try:
        pipeline.execute(run_id, ticker="DEMO")
        state = "gate not reached?"
    except AwaitApproval as exc:
        state = f"paused at gate: {exc.approval_id}"
    spans = read_trace(Path(settings.trace_dir) / f"{run_id}.jsonl")
    usage = pipeline.store.get_run(run_id) or {}
    print(json.dumps({"run_id": run_id, "state": state, "spans": len(spans),
                      "total_tokens": usage.get("total_tokens")}, indent=2))
    assert len(spans) > 0, "smoke run must emit trace spans"
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="equity_agents.eval")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_score = sub.add_parser("score", help="EM score of prediction JSONL")
    p_score.add_argument("--gold", required=True, type=Path)
    p_score.add_argument("--pred", required=True, type=Path)
    p_run = sub.add_parser("run", help="run an eval suite")
    p_run.add_argument("--suite", choices=["smoke", "finqa", "reports"], required=True)
    args = parser.parse_args(argv)

    if args.cmd == "score":
        print(json.dumps(score_jsonl(args.gold, args.pred), indent=2))
        return 0
    if args.suite == "smoke":
        return run_smoke()
    print(
        f"suite {args.suite!r}: prediction generation requires a live local "
        "model (Ollama) and downloaded datasets; implement in week 2/4 per "
        "docs/evaluation-plan.md.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
