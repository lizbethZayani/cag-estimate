"""Structured outputs of the graph nodes (strict ``text_format`` friendly).

LLM-facing fields carry no defaults; semantic rules live in validators that run after
parsing and report the rule only, never the input values.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

TOTAL_TOLERANCE = 0.1

NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class ExtractedRequirements(BaseModel):
    """Requirements extracted from the transcript."""

    model_config = ConfigDict(extra="forbid")

    requirements: list[NonEmptyStr] = Field(min_length=1)


class ClassifiedComponent(BaseModel):
    """One project component with its category."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyStr
    category: Literal[
        "backend",
        "integration",
        "mobile",
        "analytics",
        "frontend",
        "data",
        "infrastructure",
        "other",
    ]


class ClassifiedComponents(BaseModel):
    """Components inferred from the requirements."""

    model_config = ConfigDict(extra="forbid")

    components: list[ClassifiedComponent] = Field(min_length=1)

    @model_validator(mode="after")
    def check_unique_names(self) -> "ClassifiedComponents":
        names = [component.name.casefold() for component in self.components]
        if len(set(names)) != len(names):
            raise ValueError("component names must be unique (case-insensitive).")
        return self


class GraphEstimateLine(BaseModel):
    """One estimated component with the budgets that support it."""

    model_config = ConfigDict(extra="forbid")

    component: str
    category: str
    estimated_hours: float = Field(ge=0)
    reference_budget_ids: list[str]
    rationale: str


class GraphEstimate(BaseModel):
    """The graph's estimate: lines, their total, confidence and assumptions."""

    model_config = ConfigDict(extra="forbid")

    lines: list[GraphEstimateLine] = Field(min_length=1)
    total_hours: float
    confidence: Literal["high", "medium", "low"]
    assumptions: list[str]

    @model_validator(mode="after")
    def check_total(self) -> "GraphEstimate":
        expected = round(sum(line.estimated_hours for line in self.lines), 1)
        if abs(self.total_hours - expected) > TOTAL_TOLERANCE:
            raise ValueError(
                "total_hours must equal the sum of the lines' estimated_hours "
                "(rounded to one decimal)."
            )
        return self
