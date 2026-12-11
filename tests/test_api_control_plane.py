"""FastAPI control plane: full queue -> gate -> decision -> publish loop offline."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from equity_agents.api.main import create_app


@pytest.fixture()
def client(settings, offline_pipeline) -> TestClient:
    return TestClient(create_app(settings, pipeline=offline_pipeline))


def queue_run(client) -> str:
    resp = client.post("/api/runs", json={"ticker": "demo", "mandate": "pytest"})
    assert resp.status_code == 202
    return resp.json()["run_id"]


def test_healthz_reports_version(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["version"]


def test_run_pauses_in_queue_and_surfaces_pending_approval(client):
    run_id = queue_run(client)  # BackgroundTasks run before TestClient returns
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "awaiting_approval"
    approval = run["pending_approval"]
    assert approval["step_id"] == "draft" and approval["status"] == "pending"
    assert client.get("/api/approvals").json()["approvals"][0]["run_id"] == run_id
    assert run_id in [r["run_id"] for r in client.get("/api/runs").json()["runs"]]
    report = client.get(f"/api/runs/{run_id}/report").json()
    assert report["report_markdown"]  # held draft is served before approval


def test_approve_decision_publishes_and_exposes_trace(client):
    run_id = queue_run(client)
    approval_id = client.get(f"/api/runs/{run_id}").json()["pending_approval"][
        "approval_id"
    ]
    decided = client.post(
        f"/api/approvals/{approval_id}", json={"decision": "approve"}
    ).json()
    assert decided["status"] == "approved"
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "published"
    trace = client.get(f"/api/runs/{run_id}/trace").json()
    assert trace["trace_id"] == run_id and trace["roots"]


def test_reject_without_note_is_422_and_keeps_approval_pending(client):
    run_id = queue_run(client)
    approval_id = client.get(f"/api/runs/{run_id}").json()["pending_approval"][
        "approval_id"
    ]
    bad = client.post(f"/api/approvals/{approval_id}", json={"decision": "reject"})
    assert bad.status_code == 422
    assert client.get(f"/api/runs/{run_id}").json()["pending_approval"]["status"] == (
        "pending"
    )


def test_reject_with_note_reruns_dag_and_queues_second_review(client):
    run_id = queue_run(client)
    first = client.get(f"/api/runs/{run_id}").json()["pending_approval"]["approval_id"]
    client.post(
        f"/api/approvals/{first}",
        json={"decision": "reject", "note": "quantify the debt risk (API-7)"},
    )
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "awaiting_approval"
    assert run["pending_approval"]["approval_id"] != first
    rows = client.get("/api/approvals?status=all").json()["approvals"]
    assert [r["status"] for r in rows if r["run_id"] == run_id] == [
        "superseded",
        "pending",
    ]


def test_unknown_ids_return_404(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/nope/report").status_code == 404
    assert client.get("/api/runs/nope/trace").status_code == 404
    assert client.post("/api/approvals/nope", json={"decision": "approve"}).status_code == 404
