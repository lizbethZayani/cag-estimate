"""HTTP envelope of ``POST /api/v1/estimate/graph`` (separate from the LLM-facing schemas)."""

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from cag_estimate.graph.schemas import GraphEstimate
from cag_estimate.graph.state import EstimationState


class GraphNoEstimateError(Exception):
    """The graph finished without an estimate to return."""


class GraphEstimateRequest(BaseModel):
    """The meeting transcript to estimate and an optional id to resume or label the run."""

    transcript: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)
    ]
    estimation_id: Annotated[
        str | None, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    ] = None


class ComponentModel(BaseModel):
    """One classified component."""

    name: str
    category: str


class GraphEstimateResponse(BaseModel):
    """The validated estimate with the intermediate results of the graph."""

    estimation_id: str
    status: Literal["validated", "needs_review"]
    estimate: GraphEstimate
    errors: list[str]
    requirements: list[str]
    components: list[ComponentModel]

    @classmethod
    def from_state(cls, state: EstimationState) -> "GraphEstimateResponse":
        """Map the final graph state; raises ``GraphNoEstimateError`` without an estimate."""
        estimate = state.get("estimate")
        if not estimate:
            raise GraphNoEstimateError("the graph produced no estimate")
        return cls(
            estimation_id=state["estimation_id"],
            status=state.get("status") or "needs_review",
            estimate=GraphEstimate.model_validate(estimate),
            errors=state.get("errors", []),
            requirements=state.get("requirements", []),
            components=[ComponentModel(**item) for item in state.get("components", [])],
        )
