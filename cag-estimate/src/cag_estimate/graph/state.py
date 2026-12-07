"""Typed shared state of the estimation graph.

``total=False`` lets a run start from a partial state (``transcript`` and
``estimation_id`` only); list fields annotated with ``operator.add`` accumulate the
updates returned by successive nodes instead of overwriting them.
"""

import operator
from typing import Annotated, TypedDict


class Component(TypedDict):
    """One classified component of the project."""

    name: str
    category: str


class BudgetMatch(TypedDict):
    """A reference budget found for a component (hours, not days)."""

    component: str
    reference_budget_id: str
    hours: float
    distance: float | None


class EstimationState(TypedDict, total=False):
    """State shared by the five estimation nodes."""

    estimation_id: str
    transcript: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict | None
    # "validated" | "needs_review"
    status: str | None
    errors: Annotated[list[str], operator.add]
