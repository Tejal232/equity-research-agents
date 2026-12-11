"""Agent roles: analysts, adversarial researchers, fact-checker, writer."""

from equity_agents.agents.analysts import FundamentalsAgent, MarketAgent, RiskAgent
from equity_agents.agents.base import Agent, MalformedAgentOutput, parse_json_object
from equity_agents.agents.debate import DebateModerator, ResearcherAgent
from equity_agents.agents.factcheck import FactCheckerAgent, extract_numbers, traceable
from equity_agents.agents.writer import ReportWriterAgent

__all__ = [
    "Agent",
    "DebateModerator",
    "FactCheckerAgent",
    "FundamentalsAgent",
    "MalformedAgentOutput",
    "MarketAgent",
    "ReportWriterAgent",
    "ResearcherAgent",
    "RiskAgent",
    "extract_numbers",
    "parse_json_object",
    "traceable",
]
