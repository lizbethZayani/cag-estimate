"""The supervisor: an LLM router with deterministic guards, no tools, and a full route log."""

from typing import Any

from langgraph.types import Command

from cag_estimate.graph.llm import StructuredLlm
from cag_estimate.graph.observability import node_span
from cag_estimate.multiagent.schemas import NextAgent, RouteDecision
from cag_estimate.multiagent.state import MultiAgentState
from cag_estimate.prompts.loader import render_supervisor_prompt

FINAL_NODE = "human_review_gate"
MAX_STEPS_REASON = "max_steps_reached"
MAX_STEPS_ERROR = "supervisor stopped: max steps reached"


def required_next(state: MultiAgentState) -> str:
    """The only step whose prerequisites are met and whose artifact is still missing."""
    ran = {entry["agent"] for entry in state.get("agent_log", [])}
    if not state.get("requirements") or not state.get("components"):
        return "requirements_extractor"
    if "budget_searcher" not in ran:
        return "budget_searcher"
    if state.get("estimate") is None:
        return "estimate_generator"
    if state.get("validation") is None:
        return "coherence_validator"
    return FINAL_NODE


def summarize(state: MultiAgentState, max_steps: int) -> dict[str, Any]:
    """Compact view of the state for the router: which artifacts exist, never any text."""
    ran = {entry["agent"] for entry in state.get("agent_log", [])}
    return {
        "has_requirements": bool(state.get("requirements")),
        "component_count": len(state.get("components") or []),
        "budget_searched": "budget_searcher" in ran,
        "budget_match_count": len(state.get("budget_matches", [])),
        "has_estimate": state.get("estimate") is not None,
        "has_validation": state.get("validation") is not None,
        "error_count": len(state.get("errors", [])),
        "steps": state.get("steps", 0),
        "max_steps": max_steps,
    }


class Supervisor:
    """Routes the run through ``Command``; every decision lands in ``route_log``."""

    def __init__(self, router: StructuredLlm, max_steps: int) -> None:
        self._router = router
        self._max_steps = max_steps

    async def __call__(self, state: MultiAgentState) -> Command[NextAgent]:
        step = state.get("steps", 0)
        with node_span("supervisor") as span:
            if step >= self._max_steps:
                command = _command(step, FINAL_NODE, MAX_STEPS_REASON, True, [MAX_STEPS_ERROR])
            else:
                command = await self._route(state, step)
            entry = command.update["route_log"][0]
            span.set_attribute("next", entry["next"])
            span.set_attribute("reason", entry["reason"])
            span.set_attribute("step", step)
            return command

    async def _route(self, state: MultiAgentState, step: int) -> Command[NextAgent]:
        system, user = render_supervisor_prompt(summarize(state, self._max_steps))
        decision = await self._router.parse(system, user, RouteDecision)
        expected = required_next(state)
        if decision.next == expected:
            return _command(step, decision.next, decision.reason, False)
        reason = f"guard_override: router chose {decision.next}, {expected} is required"
        return _command(step, expected, reason, True)


def _command(
    step: int, target: str, reason: str, overridden: bool, errors: list[str] | None = None
) -> Command[NextAgent]:
    update: dict[str, Any] = {
        "route_log": [{"step": step, "next": target, "reason": reason, "overridden": overridden}],
        "steps": step + 1,
    }
    if errors:
        update["errors"] = errors
    return Command(goto=target, update=update)
