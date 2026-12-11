"""Human-in-the-loop approval gate.

A three-state machine (pending -> approved/rejected, plus expiry) persisted in
the MemoryStore so approvals survive process restarts. The orchestrator pauses
a run at a gated step and re-enters it after a decision; a rejection carries
the reviewer's note back into the DAG via ``rerun_from``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from equity_agents.memory.store import MemoryStore
from equity_agents.tracing import new_id

Decision = Literal["approve", "reject"]
_TERMINAL = ("approved", "rejected", "expired")


@dataclass(frozen=True)
class ApprovalPolicy:
    kind: str = "report_publish"
    # On rejection, invalidate checkpoints and re-enter the DAG from this step.
    rerun_from: str = "debate"


class ApprovalGate:
    def __init__(self, store: MemoryStore, timeout_s: float = 86_400) -> None:
        self._store = store
        self._timeout_s = timeout_s

    def request(
        self, run_id: str, step_id: str, kind: str, payload: dict[str, Any]
    ) -> str:
        approval_id = new_id()
        self._store.insert_approval(approval_id, run_id, step_id, kind, payload)
        return approval_id

    def decision_for(self, run_id: str, step_id: str) -> dict[str, Any] | None:
        rows = [
            a
            for a in self._store.list_approvals(status=None)
            if a["run_id"] == run_id and a["step_id"] == step_id
        ]
        return rows[-1] if rows else None

    def decide(
        self,
        approval_id: str,
        decision: Decision,
        note: str | None = None,
        decided_by: str = "reviewer",
    ) -> dict[str, Any]:
        row = self._store.get_approval(approval_id)
        if row is None:
            raise LookupError(f"no such approval: {approval_id}")
        if row["status"] in _TERMINAL:
            raise ValueError(f"approval already {row['status']}: {approval_id}")
        status = "approved" if decision == "approve" else "rejected"
        self._store.update_approval(approval_id, status, note, decided_by)
        return self._store.get_approval(approval_id) or {}

    def list_pending(self) -> list[dict[str, Any]]:
        return self._store.list_approvals(status="pending")

    def expire_stale(self, now: float | None = None) -> int:
        """Pending -> expired after timeout_s. Returns number expired."""
        import time

        now = now if now is not None else time.time()
        expired = 0
        for row in self.list_pending():
            if now - row["created_at"] > self._timeout_s:
                self._store.update_approval(
                    row["approval_id"], "expired", "timed out", None
                )
                expired += 1
        return expired
