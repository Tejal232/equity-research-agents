"""Tracing behaviors: nesting, JSONL emission, error capture, tree replay."""

from __future__ import annotations

from equity_agents.tracing import Tracer, read_trace, span_tree


def test_nested_spans_record_parent_ids_and_emit_jsonl(settings):
    tracer = Tracer.for_run(settings.trace_dir, "trace-1")
    with tracer.span("run", ticker="DEMO") as outer:
        outer.set_attribute("attempt", 1)
        with tracer.span("step.fetch", tool="edgar"):
            pass
        with tracer.span("step.draft"):
            pass

    spans = read_trace(settings.trace_dir / "trace-1.jsonl")
    assert [s["name"] for s in spans] == ["step.fetch", "step.draft", "run"]
    run = spans[-1]
    assert run["attributes"]["ticker"] == "DEMO"
    assert run["attributes"]["attempt"] == 1
    for child in spans[:2]:
        assert child["parent_span_id"] == run["span_id"]
        assert child["trace_id"] == "trace-1"
    assert run["duration_ms"] is not None and run["duration_ms"] >= 0


def test_exception_inside_span_is_captured_and_reraised(settings):
    tracer = Tracer.for_run(settings.trace_dir, "trace-2")
    try:
        with tracer.span("step.boom"):
            raise ValueError("kaboom")
    except ValueError:
        pass
    span = read_trace(settings.trace_dir / "trace-2.jsonl")[0]
    assert span["status"] == "error"
    assert "kaboom" in span["error"]


def test_span_tree_nests_children_under_parents(settings):
    tracer = Tracer.for_run(settings.trace_dir, "trace-3")
    with tracer.span("run"):
        with tracer.span("step.a"):
            tracer.event("retry", attempt=2)
    tree = span_tree(read_trace(settings.trace_dir / "trace-3.jsonl"))
    assert len(tree["roots"]) == 1
    step_a = tree["roots"][0]["children"][0]
    assert step_a["name"] == "step.a"
    assert step_a["children"][0]["name"] == "retry"
