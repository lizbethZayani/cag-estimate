"""Structured output of the supervisor's router LLM (strict-friendly: no defaults)."""

from typing import Literal

from pydantic import BaseModel

NextAgent = Literal[
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "finalize",
]


class RouteDecision(BaseModel):
    """Which agent runs next, and why."""

    next: NextAgent
    reason: str
