"""Least-privilege tool access: each agent may call only the tools declared for it.

Every call is audited with structlog. Logs carry the agent, the tool, the argument names
and a count-only result summary, never argument values, transcript text or results.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from cag_estimate.agent.tools import Retriever, SearchBudgetsTool, calculate_estimate
from cag_estimate.multiagent.errors import PrivilegeError
from cag_estimate.multiagent.tools import validate_estimate

log = structlog.get_logger()

AGENT_TOOLS: dict[str, frozenset[str]] = {
    "requirements_extractor": frozenset(),
    "budget_searcher": frozenset({"search_budgets"}),
    "estimate_generator": frozenset({"calculate_estimate"}),
    "coherence_validator": frozenset({"validate_estimate"}),
    "supervisor": frozenset(),
}

ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class ToolBox:
    """Dispatches tool calls on behalf of an agent after checking its privileges."""

    def __init__(self, retriever: Retriever) -> None:
        self._handlers: dict[str, ToolHandler] = {
            "search_budgets": SearchBudgetsTool(retriever).search,
            "calculate_estimate": _as_async(calculate_estimate),
            "validate_estimate": _as_async(validate_estimate),
        }

    async def call(self, agent: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool not in AGENT_TOOLS.get(agent, frozenset()) or tool not in self._handlers:
            log.warning("agent_action_rejected", agent=agent, tool=tool)
            raise PrivilegeError("agent is not allowed to call this tool")
        result = await self._handlers[tool](args)
        log.info(
            "agent_action",
            agent=agent,
            tool=tool,
            input_keys=sorted(args),
            result_summary=_summarize(result),
        )
        return result


def _as_async(tool: Callable[[dict[str, Any]], dict[str, Any]]) -> ToolHandler:
    async def run(args: dict[str, Any]) -> dict[str, Any]:
        return tool(args)

    return run


def _summarize(result: dict[str, Any]) -> str:
    """Sizes of the list and dict fields only, e.g. ``items=3``."""
    sizes = {key: len(value) for key, value in result.items() if isinstance(value, list | dict)}
    return ", ".join(f"{key}={size}" for key, size in sorted(sizes.items()))
