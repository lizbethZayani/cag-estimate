"""The four worker agents and the finalize node of the multi-agent graph.

Each agent returns only a partial state update and appends one entry to ``agent_log``.
Tools are reached exclusively through the ``ToolBox`` under the agent's own name.
Logs and errors never carry transcript text, queries or tool inputs and outputs.
"""

from typing import Any

from cag_estimate.graph.llm import StructuredLlm
from cag_estimate.graph.nodes import reference_args, search_components, status_for
from cag_estimate.graph.observability import node_span
from cag_estimate.graph.schemas import ClassifiedComponents, ExtractedRequirements, GraphEstimate
from cag_estimate.multiagent.privilege import ToolBox
from cag_estimate.multiagent.state import MultiAgentState
from cag_estimate.prompts.loader import (
    render_graph_classify_prompt,
    render_graph_estimate_prompt,
    render_graph_extract_prompt,
)

HUMAN_STATUS = {
    "approve": "human_approved",
    "adjust": "human_adjusted",
    "reject": "human_rejected",
}


def _entry(agent: str, summary: str) -> list[dict[str, str]]:
    return [{"agent": agent, "summary": summary}]


class Agents:
    """The worker agents with their dependencies injected (LLM and per-agent ToolBox)."""

    def __init__(self, llm: StructuredLlm, toolbox: ToolBox) -> None:
        self._llm = llm
        self._toolbox = toolbox

    async def requirements_extractor(self, state: MultiAgentState) -> dict[str, Any]:
        with node_span("requirements_extractor"):
            system, user = render_graph_extract_prompt(state["transcript"])
            extracted = await self._llm.parse(system, user, ExtractedRequirements)
            system, user = render_graph_classify_prompt(extracted.requirements)
            classified = await self._llm.parse(system, user, ClassifiedComponents)
            components = [item.model_dump() for item in classified.components]
            summary = f"{len(extracted.requirements)} requirements, {len(components)} components"
            return {
                "requirements": extracted.requirements,
                "components": components,
                "agent_log": _entry("requirements_extractor", summary),
            }

    async def budget_searcher(self, state: MultiAgentState) -> dict[str, Any]:
        with node_span("budget_searcher"):
            matches, errors = await search_components(state["components"], self._search)
            update: dict[str, Any] = {
                "budget_matches": matches,
                "agent_log": _entry("budget_searcher", f"{len(matches)} matches"),
            }
            if errors:
                update["errors"] = errors
            return update

    async def estimate_generator(self, state: MultiAgentState) -> dict[str, Any]:
        with node_span("estimate_generator"):
            components = state["components"]
            matches = state.get("budget_matches", [])
            result = await self._toolbox.call(
                "estimate_generator", "calculate_estimate", reference_args(components, matches)
            )
            system, user = render_graph_estimate_prompt(components, matches, result["components"])
            estimate = (await self._llm.parse(system, user, GraphEstimate)).model_dump()
            summary = f"{len(estimate['lines'])} lines"
            return {"estimate": estimate, "agent_log": _entry("estimate_generator", summary)}

    async def coherence_validator(self, state: MultiAgentState) -> dict[str, Any]:
        with node_span("coherence_validator"):
            result = await self._toolbox.call(
                "coherence_validator",
                "validate_estimate",
                {
                    "estimate": state.get("estimate"),
                    "components": state["components"],
                    "budget_matches": state.get("budget_matches", []),
                },
            )
            summary = f"{len(result['issues'])} issues, confidence {result['confidence']}"
            return {
                "estimate": result["estimate"],
                "validation": {"issues": result["issues"], "signals": result["signals"]},
                "confidence": result["confidence"],
                "errors": result["issues"],
                "agent_log": _entry("coherence_validator", summary),
            }

    async def _search(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._toolbox.call("budget_searcher", "search_budgets", args)


def final_status(state: MultiAgentState) -> str:
    """A human decision decides the status; otherwise the S13 rule applies."""
    decision = state.get("human_decision")
    if decision:
        return HUMAN_STATUS[decision["action"]]
    return status_for(state.get("estimate"), state.get("errors", []))


async def finalize(state: MultiAgentState) -> dict[str, Any]:
    """Set the final status."""
    with node_span("finalize"):
        return {"status": final_status(state)}
