"""Approval gate state machine: pending -> approved/rejected/expired."""

from __future__ import annotations

import pytest

from equity_agents.approval import ApprovalGate


@pytest.fixture()
def gate(store) -> ApprovalGate:
    return ApprovalGate(store, timeout_s=100)


def test_request_creates_pending_approval_visible_in_queue(gate, store):
    store.start_run("r1", "AAPL")
    approval_id = gate.request("r1", "draft", "report_publish", {"report_markdown": "x"})
    pending = gate.list_pending()
    assert [p["approval_id"] for p in pending] == [approval_id]
    assert pending[0]["payload_json"].find("report_markdown") >= 0


def test_decision_is_terminal_and_finalized_once(gate, store):
    store.start_run("r1", "AAPL")
    approval_id = gate.request("r1", "draft", "report_publish", {})
    row = gate.decide(approval_id, "approve", decided_by="tejal")
    assert row["status"] == "approved"
    assert row["decided_by"] == "tejal"
    with pytest.raises(ValueError, match="already approved"):
        gate.decide(approval_id, "reject")


def test_decision_for_returns_latest_row_per_step(gate, store):
    store.start_run("r1", "AAPL")
    first = gate.request("r1", "draft", "report_publish", {})
    gate.decide(first, "reject", note="v1 too bullish")
    second = gate.request("r1", "draft", "report_publish", {})
    assert gate.decision_for("r1", "draft")["approval_id"] == second


def test_stale_pending_requests_expire_after_timeout(gate, store):
    store.start_run("r1", "AAPL")
    approval_id = gate.request("r1", "draft", "report_publish", {})
    assert gate.expire_stale() == 0  # just created, still fresh
    future = 10_000_000_000_000  # far beyond created_at + 100s
    assert gate.expire_stale(now=future) == 1
    assert store.get_approval(approval_id)["status"] == "expired"
    assert gate.list_pending() == []


def test_unknown_approval_raises_lookup(store):
    gate = ApprovalGate(store)
    with pytest.raises(LookupError):
        gate.decide("does-not-exist", "approve")
