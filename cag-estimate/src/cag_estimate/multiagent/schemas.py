"""Structured output of the supervisor's router LLM (strict-friendly: no defaults)."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cag_estimate.graph.schemas import NonEmptyStr

NextAgent = Literal[
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "human_review_gate",
]


class RouteDecision(BaseModel):
    """Which agent runs next, and why."""

    next: NextAgent
    reason: str


class HoursAdjustment(BaseModel):
    """A human override of the hours of one estimate line."""

    model_config = ConfigDict(extra="forbid")

    component: NonEmptyStr
    estimated_hours: float = Field(ge=0)


class HumanDecision(BaseModel):
    """The reviewer's answer to a paused estimate (an API input, not an LLM output)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "adjust", "reject"]
    adjustments: list[HoursAdjustment] = []
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _adjustments_match_the_action(self) -> Self:
        if self.action == "adjust" and not self.adjustments:
            raise ValueError("the adjust action requires at least one adjustment")
        if self.action != "adjust" and self.adjustments:
            raise ValueError("only the adjust action accepts adjustments")
        return self
