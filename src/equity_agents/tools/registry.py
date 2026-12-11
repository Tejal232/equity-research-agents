"""Tool registry: JSON-schema-validated dispatch with typed errors.

Invalid model-produced arguments are returned as *correctable observations*
(``ToolArgumentError``) rather than crashes, so the retry loop and the agent
can repair them. ``TransientToolError`` marks failures worth retrying
(rate-limits, timeouts); everything else is treated as terminal by the
orchestrator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import jsonschema


class ToolError(RuntimeError):
    """Base error surfaced back to the agent as an observation."""


class ToolNotFound(ToolError):
    pass


class ToolArgumentError(ToolError):
    """Arguments failed schema validation."""


class TransientToolError(ToolError):
    """Retryable transport/rate-limit failure."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (type: object)
    fn: Callable[..., dict[str, Any]]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._tools:
            raise ValueError(f"tool already registered: {definition.name}")
        self._tools[definition.name] = definition

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound(name) from None

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate then execute. Raises ToolNotFound/ToolArgumentError."""
        definition = self.get(name)
        try:
            jsonschema.validate(instance=arguments, schema=definition.parameters)
        except jsonschema.ValidationError as exc:
            raise ToolArgumentError(f"{name}: {exc.message}") from exc
        return definition.fn(**arguments)

    def prompt_block(self) -> str:
        """Render the tool catalog for the agent system prompt."""
        lines = ["Available tools (call with valid JSON arguments):"]
        for tool in self._tools.values():
            schema = json.dumps(tool.parameters, separators=(",", ":"))
            lines.append(f"- {tool.name}: {tool.description}\n  params: {schema}")
        return "\n".join(lines)
