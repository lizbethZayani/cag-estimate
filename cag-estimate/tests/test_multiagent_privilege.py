"""Least privilege: each agent may call only its declared tools, and every call is audited."""

from typing import Any

import pytest
from structlog.testing import capture_logs

from cag_estimate.multiagent.errors import PrivilegeError
from cag_estimate.multiagent.privilege import AGENT_TOOLS, ToolBox
from tests.graph_fakes import healthy_retriever

SECRET = "super secret transcript text"
ESTIMATE_ARGS: dict[str, Any] = {"components": [{"name": "Cart", "reference_amounts": [100.0]}]}
SEARCH_ARGS: dict[str, Any] = {"query": "Cart (backend)", "filters": None}
VALIDATE_ARGS: dict[str, Any] = {
    "estimate": None,
    "components": [{"name": "Cart", "category": "backend"}],
    "budget_matches": [],
}
CALL_ARGS = {
    "search_budgets": SEARCH_ARGS,
    "calculate_estimate": ESTIMATE_ARGS,
    "validate_estimate": VALIDATE_ARGS,
}
ALL_TOOLS = ("search_budgets", "calculate_estimate", "validate_estimate")


def test_declared_privileges() -> None:
    assert AGENT_TOOLS == {
        "requirements_extractor": frozenset(),
        "budget_searcher": frozenset({"search_budgets"}),
        "estimate_generator": frozenset({"calculate_estimate"}),
        "coherence_validator": frozenset({"validate_estimate"}),
        "supervisor": frozenset(),
    }


@pytest.mark.parametrize(
    ("agent", "tool"),
    [(agent, tool) for agent, tools in AGENT_TOOLS.items() for tool in sorted(tools)],
)
async def test_each_agent_can_call_its_own_tool(agent: str, tool: str) -> None:
    result = await ToolBox(healthy_retriever()).call(agent, tool, CALL_ARGS[tool])
    assert isinstance(result, dict)


@pytest.mark.parametrize(
    ("agent", "tool"),
    [
        (agent, tool)
        for agent, tools in AGENT_TOOLS.items()
        for tool in ALL_TOOLS
        if tool not in tools
    ],
)
async def test_calls_outside_the_declared_set_are_rejected(agent: str, tool: str) -> None:
    with pytest.raises(PrivilegeError):
        await ToolBox(healthy_retriever()).call(agent, tool, CALL_ARGS[tool])


@pytest.mark.parametrize("agent", ["requirements_extractor", "supervisor"])
async def test_agents_without_tools_can_call_nothing(agent: str) -> None:
    for tool in ALL_TOOLS:
        with pytest.raises(PrivilegeError):
            await ToolBox(healthy_retriever()).call(agent, tool, CALL_ARGS[tool])


async def test_unknown_agent_and_unknown_tool_are_rejected() -> None:
    box = ToolBox(healthy_retriever())
    with pytest.raises(PrivilegeError):
        await box.call("intruder", "search_budgets", SEARCH_ARGS)
    with pytest.raises(PrivilegeError):
        await box.call("budget_searcher", "drop_tables", {})


async def test_rejection_is_logged_without_arguments() -> None:
    box = ToolBox(healthy_retriever())
    with capture_logs() as logs, pytest.raises(PrivilegeError):
        await box.call("supervisor", "search_budgets", {"query": SECRET, "filters": None})
    rejected = [entry for entry in logs if entry["event"] == "agent_action_rejected"]
    assert len(rejected) == 1
    assert rejected[0]["agent"] == "supervisor"
    assert rejected[0]["tool"] == "search_budgets"
    assert SECRET not in str(logs)


async def test_allowed_call_is_audited_without_raw_content() -> None:
    box = ToolBox(healthy_retriever())
    with capture_logs() as logs:
        await box.call("budget_searcher", "search_budgets", {"query": "Cart", "filters": None})
    actions = [entry for entry in logs if entry["event"] == "agent_action"]
    assert len(actions) == 1
    entry = actions[0]
    assert entry["agent"] == "budget_searcher"
    assert entry["tool"] == "search_budgets"
    assert entry["input_keys"] == ["filters", "query"]
    assert entry["result_summary"] == "items=2"
    assert "B1" not in str(entry)


async def test_error_messages_never_echo_values() -> None:
    with pytest.raises(PrivilegeError) as raised:
        await ToolBox(healthy_retriever()).call("supervisor", "search_budgets", {"q": SECRET})
    assert SECRET not in str(raised.value)
