"""Tool registry: schema validation and correctable error semantics."""

from __future__ import annotations

import pytest

from equity_agents.tools.registry import (
    ToolArgumentError,
    ToolDefinition,
    ToolNotFound,
    ToolRegistry,
)


@pytest.fixture()
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolDefinition(
            name="math.divide",
            description="Divide two numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "num": {"type": "number"},
                    "den": {"type": "number"},
                },
                "required": ["num", "den"],
            },
            fn=lambda num, den: {"quotient": num / den if den else None},
        )
    )
    return reg


def test_valid_arguments_dispatch_to_the_tool_function(registry):
    assert registry.call("math.divide", {"num": 10, "den": 4}) == {"quotient": 2.5}


def test_missing_or_wrongly_typed_argument_is_a_correctable_observation(registry):
    with pytest.raises(ToolArgumentError) as err:
        registry.call("math.divide", {"num": 10})  # den missing
    assert "math.divide" in str(err.value)  # message names the tool for the agent
    with pytest.raises(ToolArgumentError):
        registry.call("math.divide", {"num": "ten", "den": 4})


def test_unknown_tool_raises_tool_not_found(registry):
    with pytest.raises(ToolNotFound):
        registry.call("math.sqrt", {})


def test_duplicate_registration_is_rejected(registry):
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            ToolDefinition(name="math.divide", description="", parameters={}, fn=lambda: {})
        )


def test_prompt_block_lists_tool_names_and_schemas_for_agents(registry):
    block = registry.prompt_block()
    assert "math.divide" in block and "Divide two numbers." in block and "params:" in block
