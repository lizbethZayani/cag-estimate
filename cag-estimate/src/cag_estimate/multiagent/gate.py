"""The human review gate: pauses the run with ``interrupt()`` when the estimate is doubtful.

Reasons are stable codes derived only from the confidence and the validator signals, so a
resumed run and a first run always agree on them.
"""

from typing import Any, Literal, get_args

from langgraph.types import Command, interrupt

from cag_estimate.graph.observability import node_span
from cag_estimate.multiagent.schemas import HumanDecision
from cag_estimate.multiagent.state import MultiAgentState

FinalizeTarget = Literal["finalize"]
FINALIZE_NODE = get_args(FinalizeTarget)[0]
SIGNAL_REASONS = ("outside_historical_range", "no_precedent", "weak_precedent")
LOW_CONFIDENCE = "low_confidence"
UNKNOWN_COMPONENT = "adjustment for unknown component: "


def review_reasons(state: MultiAgentState, threshold: float) -> list[str]:
    """The reasons a person must review the estimate (empty when it can proceed)."""
    confidence = state.get("confidence")
    signals = (state.get("validation") or {}).get("signals", {})
    reasons = [LOW_CONFIDENCE] if confidence is None or confidence < threshold else []
    return reasons + [reason for reason in SIGNAL_REASONS if signals.get(reason)]


def apply_decision(estimate: dict | None, decision: HumanDecision) -> tuple[dict | None, list[str]]:
    """Fold the decision into the estimate; only ``adjust`` changes it."""
    if decision.action != "adjust":
        return estimate, []
    overrides = {item.component: item.estimated_hours for item in decision.adjustments}
    lines = (estimate or {}).get("lines", [])
    known = {line["component"] for line in lines}
    errors = [UNKNOWN_COMPONENT + name for name in overrides if name not in known]
    if estimate is None:
        return None, errors
    adjusted = [
        {**line, "estimated_hours": overrides.get(line["component"], line["estimated_hours"])}
        for line in lines
    ]
    total = round(sum(line["estimated_hours"] for line in adjusted), 1)
    return {**estimate, "lines": adjusted, "total_hours": total}, errors


class ReviewGate:
    """Graph node that routes to ``finalize``, pausing for a human decision when needed."""

    def __init__(self, threshold: float) -> None:
        self._threshold = threshold

    async def __call__(self, state: MultiAgentState) -> Command[FinalizeTarget]:
        """Review the estimate.

        LangGraph re-executes this whole node from the top when the run resumes, so
        everything before ``interrupt()`` must stay side-effect free and idempotent: no
        logging of values and no state writes. Spans are safe, they carry no state.
        """
        with node_span("human_review_gate"):
            reasons = review_reasons(state, self._threshold)
            if not reasons:
                return Command(goto=FINALIZE_NODE, update={"review_reasons": []})
            answer = interrupt(_payload(state, reasons))
            decision = HumanDecision.model_validate(answer)
            return Command(goto=FINALIZE_NODE, update=_update(state, reasons, decision))


def _payload(state: MultiAgentState, reasons: list[str]) -> dict[str, Any]:
    return {
        "reason": reasons[0],
        "reasons": reasons,
        "estimate": state.get("estimate"),
        "confidence": state.get("confidence"),
        "estimation_id": state.get("estimation_id"),
    }


def _update(state: MultiAgentState, reasons: list[str], decision: HumanDecision) -> dict[str, Any]:
    estimate, errors = apply_decision(state.get("estimate"), decision)
    summary = f"{decision.action} after {len(reasons)} reasons"
    update: dict[str, Any] = {
        "estimate": estimate,
        "human_decision": decision.model_dump(),
        "review_reasons": reasons,
        "agent_log": [{"agent": "human_review_gate", "summary": summary}],
    }
    if errors:
        update["errors"] = errors
    return update
