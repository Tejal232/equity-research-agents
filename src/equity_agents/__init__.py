"""Equity Research Agents.

Hand-rolled multi-agent due-diligence pipeline over SEC EDGAR: distinct agent
roles, tool use, memory, retries, human-in-the-loop approval, tracing, and
hard token budgets. Public entry points:

- :func:`equity_agents.pipeline.build_default_pipeline` (DAG assembly)
- :class:`equity_agents.orchestrator.Orchestrator` (execution)
- :func:`equity_agents.api.main.create_app` (FastAPI control plane)
"""

__version__ = "0.1.0"
