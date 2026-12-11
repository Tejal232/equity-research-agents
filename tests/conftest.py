"""Shared fixtures: offline settings/store/context and a deterministic LLM."""

from __future__ import annotations

import os

os.environ.setdefault("EQUITY_AGENTS_MODULE_APP", "0")

import pytest  # noqa: E402

from equity_agents.config import Settings  # noqa: E402
from equity_agents.llm import ScriptedLlm  # noqa: E402
from equity_agents.memory.store import MemoryStore  # noqa: E402
from equity_agents.orchestrator import (  # noqa: E402
    RunContext,
    budget_from_settings,
    make_run_context,
)
from equity_agents.tools.registry import ToolRegistry  # noqa: E402
from equity_agents.tracing import Tracer  # noqa: E402


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        sec_user_agent="era-tests (contact: tests@example.com)",
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "memory.sqlite",
        trace_dir=tmp_path / "data" / "traces",
    )


@pytest.fixture()
def store(settings) -> MemoryStore:
    mem = MemoryStore(settings.db_path)
    yield mem
    mem.close()


@pytest.fixture()
def llm() -> ScriptedLlm:
    return ScriptedLlm(['{"ok": true}'])


@pytest.fixture()
def ctx(settings, store, llm) -> RunContext:
    store.start_run("test-run", "DEMO")
    return make_run_context(
        "test-run",
        settings=settings,
        store=store,
        tracer=Tracer.for_run(settings.trace_dir, "test-run"),
        budget=budget_from_settings(settings),
        llm=llm,
        tools=ToolRegistry(),
    )


@pytest.fixture()
def demo_llm() -> ScriptedLlm:
    """Scripted model whose single reply satisfies every agent contract."""
    from equity_agents.__main__ import _UNIVERSAL_REPLY

    return ScriptedLlm([_UNIVERSAL_REPLY])


@pytest.fixture()
def offline_pipeline(settings, store, demo_llm):
    """Full default DAG running offline: canned facts + scripted model."""
    from equity_agents.__main__ import _DEMO_FACTS
    from equity_agents.pipeline import ResearchPipeline, register_math_tool

    registry = ToolRegistry()
    register_math_tool(registry)
    return ResearchPipeline(
        settings,
        store,
        registry,
        llm_factory=lambda: demo_llm,
        facts_loader=lambda ctx: dict(_DEMO_FACTS, ticker=ctx.inputs["ticker"]),
    )


class BoomLlm:
    """Fails every completion — exercises error/fallback paths."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        from equity_agents.llm import LlmError

        raise LlmError("model server is down")


@pytest.fixture()
def boom_llm() -> BoomLlm:
    return BoomLlm()
