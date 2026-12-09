"""HTTP envelope of the multi-agent endpoints (separate from the LLM-facing schemas)."""

from typing import Any

from pydantic import BaseModel

from cag_estimate.multiagent.build import pending_review
from cag_estimate.multiagent.state import MultiAgentState
from cag_estimate.schemas.graph_estimation_api import ComponentModel, GraphEstimateRequest

AWAITING_REVIEW = "awaiting_human_review"


class MultiAgentEstimateRequest(GraphEstimateRequest):
    """The meeting transcript to estimate and an optional id to label and resume the run."""


class RouteEntry(BaseModel):
    """One supervisor routing decision."""

    step: int
    next: str
    reason: str
    overridden: bool


class ReviewRequest(BaseModel):
    """What a person needs to decide on a paused estimate."""

    reason: str
    reasons: list[str]
    confidence: float | None = None
    estimate: dict | None = None


class MultiAgentEstimateResponse(BaseModel):
    """The final estimate, or the review request while the run waits for a person."""

    estimation_id: str
    status: str
    estimate: dict | None = None
    confidence: float | None = None
    review: ReviewRequest | None = None
    route: list[RouteEntry]
    errors: list[str]
    requirements: list[str]
    components: list[ComponentModel]

    @classmethod
    def from_result(cls, result: MultiAgentState | dict[str, Any]) -> "MultiAgentEstimateResponse":
        """Map a run result; a paused run exposes only the draft, inside ``review``."""
        payload = pending_review(result)
        review = ReviewRequest.model_validate(payload) if payload else None
        return cls(
            estimation_id=result["estimation_id"],
            status=AWAITING_REVIEW if review else result.get("status") or "needs_review",
            estimate=None if review else result.get("estimate"),
            confidence=result.get("confidence"),
            review=review,
            route=[RouteEntry(**entry) for entry in result.get("route_log", [])],
            errors=result.get("errors", []),
            requirements=result.get("requirements", []),
            components=[ComponentModel(**item) for item in result.get("components", [])],
        )
