"""Typed shared state of the multi-agent graph (extends the S13 estimation state).

``operator.add`` fields accumulate the updates returned by successive agents; the routing
and contribution logs are append-only so a run stays auditable after a pause and resume.
"""

import operator
from typing import Annotated, TypedDict

from cag_estimate.graph.state import BudgetMatch, Component


class MultiAgentState(TypedDict, total=False):
    """State shared by the supervisor and its four worker agents."""

    estimation_id: str
    transcript: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict | None
    validation: dict | None
    confidence: float | None
    # "validated" | "needs_review" | "human_approved" | "human_adjusted" | "human_rejected"
    status: str | None
    review_reasons: list[str]
    human_decision: dict | None
    # One entry per supervisor routing decision: {"step", "next", "reason"}.
    route_log: Annotated[list[dict], operator.add]
    # One entry per agent contribution: {"agent", "summary"}.
    agent_log: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
    steps: int
