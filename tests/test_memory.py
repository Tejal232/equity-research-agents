"""Memory: episodic SQLite checkpointing + semantic vector index."""

from __future__ import annotations

import numpy as np
import pytest

from equity_agents.memory.semantic import HashingEmbedder, NumpyVectorIndex
from equity_agents.memory.store import MemoryStore, RunStatus, StepStatus


def test_step_output_roundtrips_through_sqlite(store):
    store.start_run("r1", "AAPL", "mandate text")
    assert store.get_run("r1")["status"] == RunStatus.QUEUED.value
    store.mark_step("r1", "fundamentals", StepStatus.SUCCEEDED,
                    output={"findings": [{"claim": "x"}], "confidence": 0.7}, attempt=2)
    step = store.get_step("r1", "fundamentals")
    assert step["status"] == StepStatus.SUCCEEDED.value
    assert step["attempt"] == 2
    assert step["output"]["confidence"] == 0.7


def test_mark_step_upserts_and_only_succeeded_outputs_resume(store):
    store.start_run("r1", "AAPL")
    store.mark_step("r1", "risk", StepStatus.FAILED, error={"msg": "boom"})
    store.mark_step("r1", "risk", StepStatus.SUCCEEDED, output={"ok": True}, attempt=2)
    assert store.get_step("r1", "risk")["attempt"] == 2
    store.mark_step("r1", "market", StepStatus.RUNNING)
    assert store.succeeded_step_outputs("r1") == {"risk": {"ok": True}}


def test_run_usage_totals_are_persisted(store):
    store.start_run("r1", "AAPL")
    store.record_run_usage("r1", 12345, 0.0741)
    run = store.get_run("r1")
    assert run["total_tokens"] == 12345
    assert run["shadow_cost_usd"] == pytest.approx(0.0741)


def test_two_runs_are_isolated_in_step_checkpoints(store):
    store.start_run("r1", "AAPL")
    store.start_run("r2", "MSFT")
    store.mark_step("r1", "draft", StepStatus.SUCCEEDED, output={"a": 1})
    assert store.get_step("r2", "draft") is None
    assert {r["run_id"] for r in store.list_runs()} == {"r1", "r2"}


def test_numpy_index_ranks_by_cosine_and_keeps_metadata(tmp_path):
    index = NumpyVectorIndex(dim=2)
    index.add(["a", "b", "c"],
              np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32),
              metas=[{"doc": "revenue"}, {"doc": "debt"}, {"doc": "both"}])
    hits = index.search(np.array([1, 0]), k=2)
    assert [h[0] for h in hits] == ["a", "c"]
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[0][2] == {"doc": "revenue"}

    reloaded = NumpyVectorIndex.load(index_save(index, tmp_path))
    assert reloaded.size == 3
    assert [h[0] for h in reloaded.search(np.array([1, 0]), k=1)] == ["a"]

    with pytest.raises(ValueError):
        index.add(["bad"], np.array([[1.0]]))  # wrong dimension


def index_save(index, tmp_path):
    path = tmp_path / "index.npz"
    index.save(path)
    return path


def test_hashing_embedder_retrieves_lexical_neighbours():
    embedder = HashingEmbedder(dim=256)
    docs = ["revenue grew eleven percent year over year",
            "long term debt maturity schedule and covenants"]
    vectors = embedder.embed(docs)
    index = NumpyVectorIndex(dim=embedder.dim)
    index.add(["d1", "d2"], vectors)
    top_id, score, _ = index.search(embedder.embed(["revenue grew eleven percent"])[0],
                                    k=1)[0]
    assert top_id == "d1"
    assert score > 0.5
