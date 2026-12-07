"""Structured final answer of the estimation agent (strict ``text_format`` friendly).

LLM-facing fields carry no defaults; the semantic rule lives in a validator that runs
after parsing and reports the rule only, never the input values.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TOTAL_TOLERANCE = 0.1


class AgentComponentEstimate(BaseModel):
    """One estimated component with the budgets that support it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    estimated_hours: float = Field(ge=0)
    reference_budget_ids: list[str]
    rationale: str


class AgentEstimate(BaseModel):
    """The agent's final estimate: components, their total and the stated assumptions."""

    model_config = ConfigDict(extra="forbid")

    components: list[AgentComponentEstimate] = Field(min_length=1)
    total_hours: float
    assumptions: list[str]
    confidence: Literal["high", "medium", "low"]

    @model_validator(mode="after")
    def check_total(self) -> "AgentEstimate":
        expected = round(sum(component.estimated_hours for component in self.components), 1)
        if abs(self.total_hours - expected) > TOTAL_TOLERANCE:
            raise ValueError(
                "total_hours must equal the sum of the components' estimated_hours "
                "(rounded to one decimal)."
            )
        return self
