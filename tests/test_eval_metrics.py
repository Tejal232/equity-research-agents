"""Eval harness metrics: numeric normalization and exact-match scoring."""

from __future__ import annotations

import json

import pytest

from equity_agents.eval.runner import exact_match, normalize_answer, score_jsonl


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("$1,234", "1234"),
        (" 12.0 ", "12"),
        ("0.1234", "0.1234"),
        ("42 dollars", "42"),
        ("Apple Inc.", "apple inc."),  # non-numeric: lowercased passthrough
    ],
)
def test_normalize_answer_canonicalizes_numeric_answers(raw, expected):
    assert normalize_answer(raw) == expected


def test_exact_match_agrees_across_equivalent_formats():
    assert exact_match("1,200.0", "$1200")
    assert not exact_match("1200", "1201")


def test_score_jsonl_computes_em_over_paired_ids(tmp_path):
    gold = tmp_path / "gold.jsonl"
    pred = tmp_path / "pred.jsonl"
    gold.write_text(
        json.dumps({"id": "1", "answer": "1,200"}) + "\n"
        + json.dumps({"id": "2", "answer": "5"}) + "\n"
        + json.dumps({"id": "3", "answer": "33.5"}) + "\n",
        encoding="utf-8",
    )
    pred.write_text(
        json.dumps({"id": "1", "prediction": "1200.0"}) + "\n"
        + json.dumps({"id": "2", "prediction": "6"}) + "\n"
        + json.dumps({"id": "3", "prediction": "$33.5"}) + "\n",
        encoding="utf-8",
    )
    result = score_jsonl(gold, pred)
    assert result == {"n": 3, "hits": 2, "em": pytest.approx(0.6667)}


def test_score_jsonl_rejects_unpaired_files(tmp_path):
    gold = tmp_path / "g.jsonl"
    pred = tmp_path / "p.jsonl"
    gold.write_text(json.dumps({"id": "1", "answer": "5"}), encoding="utf-8")
    pred.write_text(json.dumps({"id": "2", "prediction": "5"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no overlapping ids"):
        score_jsonl(gold, pred)
