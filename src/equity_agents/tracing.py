"""Structured tracing: OTel-shaped spans emitted as per-run JSONL.

Usage::

    tracer = Tracer.for_run(settings.trace_dir, run_id)
    with tracer.span("step.fetch_facts", tool="edgar") as span:
        span.set_attribute("ticker", "AAPL")
        ...

Spans nest via a context variable (works across threads and asyncio tasks
when the context is copied). The emitter must never raise into business logic:
I/O errors are swallowed after recording them on stderr. The nightly trace
review and `GET /api/runs/{id}/trace` read these files with :func:`read_trace`.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


def new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ns: int
    end_ns: int | None = None
    status: str = "ok"
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def to_json(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_unix_ns": self.start_ns,
            "end_unix_ns": self.end_ns,
            "duration_ms": (
                round((self.end_ns - self.start_ns) / 1_000_000, 3)
                if self.end_ns is not None
                else None
            ),
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
        }


_current_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "equity_agents_current_span", default=None
)


class Tracer:
    """Append-only JSONL span emitter bound to one trace (usually one run)."""

    def __init__(self, path: Path, trace_id: str) -> None:
        self._path = Path(path)
        self._trace_id = trace_id
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_run(cls, trace_dir: Path, run_id: str) -> "Tracer":
        return cls(Path(trace_dir) / f"{run_id}.jsonl", trace_id=run_id)

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def start(self, name: str, **attributes: Any) -> Span:
        parent = _current_span.get()
        span = Span(
            trace_id=self._trace_id,
            span_id=new_id(),
            parent_span_id=parent.span_id if parent else None,
            name=name,
            start_ns=time.time_ns(),
            attributes=dict(attributes),
        )
        return span

    def end(self, span: Span, status: str = "ok", error: str | None = None) -> None:
        span.end_ns = time.time_ns()
        span.status = status
        span.error = error
        self._emit(span)

    @contextlib.contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        span = self.start(name, **attributes)
        token = _current_span.set(span)
        try:
            yield span
        except Exception as exc:
            self.end(span, status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.end(span)
        finally:
            _current_span.reset(token)

    def event(self, name: str, **attributes: Any) -> None:
        """Zero-duration child span for point-in-time facts (retries, flags)."""
        parent = _current_span.get()
        now = time.time_ns()
        span = Span(
            trace_id=self._trace_id,
            span_id=new_id(),
            parent_span_id=parent.span_id if parent else None,
            name=name,
            start_ns=now,
            end_ns=now,
            attributes=dict(attributes),
        )
        self._emit(span)

    def _emit(self, span: Span) -> None:
        try:
            line = json.dumps(span.to_json(), separators=(",", ":"))
            with self._lock, self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:  # tracing must never break the business flow
            print(f"[tracing] dropped span {span.name}: {exc}", file=sys.stderr)


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Parse a run's JSONL trace file into span records."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def span_tree(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Nest flat span records under their parents (for the trace endpoint)."""
    by_id = {s["span_id"]: {**s, "children": []} for s in spans}
    roots: list[dict[str, Any]] = []
    for s in spans:
        node = by_id[s["span_id"]]
        parent = by_id.get(s.get("parent_span_id") or "")
        if parent is not None:
            parent["children"].append(node)
        else:
            roots.append(node)
    return {"trace_id": spans[0]["trace_id"] if spans else None, "roots": roots}
