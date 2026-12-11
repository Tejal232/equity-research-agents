"""Persistent run/step/approval state (working + episodic memory).

Single SQLite file is the source of truth (see docs/architecture.md section 2);
the schema maps 1:1 onto DynamoDB tables for the AWS variant. Checkpointing a
step's output here is what makes resume-after-crash and DAG re-entry after a
reviewer rejection possible.
"""

from __future__ import annotations

import json
import sqlite3
import time
from enum import Enum
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    mandate TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    shadow_cost_usd REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    output_json TEXT,
    error_json TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, step_id)
);
CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    note TEXT,
    decided_by TEXT,
    created_at REAL NOT NULL,
    decided_at REAL
);
"""


class RunStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    REJECTED_REVISION = "rejected_revision"
    PUBLISHED = "published"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


class MemoryStore:
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- runs ---------------------------------------------------------------
    def start_run(self, run_id: str, ticker: str, mandate: str = "") -> None:
        now = time.time()
        self._conn.execute(
            "INSERT INTO runs (run_id, ticker, mandate, status, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, ticker, mandate, RunStatus.QUEUED.value, now, now),
        )
        self._conn.commit()

    def set_run_status(self, run_id: str, status: RunStatus) -> None:
        self._conn.execute(
            "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
            (status.value, time.time(), run_id),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def record_run_usage(self, run_id: str, total_tokens: int, shadow_cost_usd: float) -> None:
        self._conn.execute(
            "UPDATE runs SET total_tokens = ?, shadow_cost_usd = ?, updated_at = ?"
            " WHERE run_id = ?",
            (total_tokens, shadow_cost_usd, time.time(), run_id),
        )
        self._conn.commit()

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # -- steps (checkpointing) ------------------------------------------------
    def mark_step(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        output: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        attempt: int = 0,
    ) -> None:
        self._conn.execute(
            "INSERT INTO steps (run_id, step_id, status, attempt, output_json, error_json,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(run_id, step_id) DO UPDATE SET status = excluded.status,"
            " attempt = excluded.attempt, output_json = excluded.output_json,"
            " error_json = excluded.error_json, updated_at = excluded.updated_at",
            (
                run_id,
                step_id,
                status.value,
                attempt,
                json.dumps(output) if output is not None else None,
                json.dumps(error) if error is not None else None,
                time.time(),
            ),
        )
        self._conn.commit()

    def get_step(self, run_id: str, step_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM steps WHERE run_id = ? AND step_id = ?", (run_id, step_id)
        ).fetchone()
        if row is None:
            return None
        step = dict(row)
        step["output"] = json.loads(step["output_json"]) if step["output_json"] else None
        return step

    def succeeded_step_outputs(self, run_id: str) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT step_id, output_json FROM steps WHERE run_id = ? AND status = ?",
            (run_id, StepStatus.SUCCEEDED.value),
        ).fetchall()
        return {r["step_id"]: json.loads(r["output_json"]) for r in rows if r["output_json"]}

    # -- approvals ------------------------------------------------------------
    def insert_approval(
        self,
        approval_id: str,
        run_id: str,
        step_id: str,
        kind: str,
        payload: dict[str, Any],
    ) -> None:
        self._conn.execute(
            "INSERT INTO approvals (approval_id, run_id, step_id, kind, payload_json,"
            " status, created_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
            (approval_id, run_id, step_id, kind, json.dumps(payload), time.time()),
        )
        self._conn.commit()

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_approval(
        self, approval_id: str, status: str, note: str | None, decided_by: str | None
    ) -> None:
        self._conn.execute(
            "UPDATE approvals SET status = ?, note = ?, decided_by = ?, decided_at = ?"
            " WHERE approval_id = ?",
            (status, note, decided_by, time.time(), approval_id),
        )
        self._conn.commit()

    def list_approvals(self, status: str | None = "pending") -> list[dict[str, Any]]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM approvals ORDER BY created_at").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM approvals WHERE status = ? ORDER BY created_at", (status,)
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
