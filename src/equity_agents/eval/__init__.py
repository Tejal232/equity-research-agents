"""Evaluation harness: scoring functions and suite runners.

Protocol: docs/evaluation-plan.md. Scoring here is real and deterministic
(exact match, program-AST match placeholder); dataset loading expects the
official splits downloaded per README "Datasets" into ``data/datasets/``.
"""

from equity_agents.eval.runner import exact_match, main, score_jsonl

__all__ = ["exact_match", "main", "score_jsonl"]
