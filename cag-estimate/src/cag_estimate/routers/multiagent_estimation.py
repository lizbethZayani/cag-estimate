"""HTTP layer of the multi-agent estimation: start and resume (human-in-the-loop) endpoints."""

from typing import Annotated, Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from cag_estimate.multiagent.build import resume_multiagent, review_state, run_multiagent
from cag_estimate.multiagent.schemas import HumanDecision
from cag_estimate.routers.graph_estimation import GRAPH_NOT_CONFIGURED, error_detail, to_http_error
from cag_estimate.schemas.multiagent_api import (
    MultiAgentEstimateRequest,
    MultiAgentEstimateResponse,
)

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

NOT_FOUND = "No estimation exists with this id."
NOT_PAUSED = "The estimation is not waiting for a human decision."


def get_multiagent_graph(request: Request) -> Any:
    """The graph built at startup; 503 when it could not be assembled."""
    graph = getattr(request.app.state, "multiagent_graph", None)
    if graph is None:
        raise HTTPException(
            status_code=503, detail=error_detail("graph_not_configured", GRAPH_NOT_CONFIGURED)
        )
    return graph


MultiAgentGraph = Annotated[Any, Depends(get_multiagent_graph)]


async def _ensure_paused(graph: Any, estimation_id: str) -> None:
    state = await review_state(graph, estimation_id)
    if state == "missing":
        raise HTTPException(status_code=404, detail=error_detail("estimation_not_found", NOT_FOUND))
    if state == "finished":
        raise HTTPException(
            status_code=409, detail=error_detail("estimation_not_paused", NOT_PAUSED)
        )


@router.post("/estimate/multi-agent", response_model=MultiAgentEstimateResponse)
async def estimate_multi_agent(
    request: MultiAgentEstimateRequest, graph: MultiAgentGraph
) -> MultiAgentEstimateResponse:
    """Estimate a project with the supervisor and its worker agents.

    Responses:
        200: the estimate and its ``status``, or ``awaiting_human_review`` with the review request.
        422: invalid body (FastAPI validation).
        502: the graph failed or the embeddings API failed; the body is generic.
        503: the graph is not configured or the database is not available.
    """
    estimation_id = request.estimation_id or uuid4().hex
    try:
        result = await run_multiagent(graph, request.transcript, estimation_id)
        return MultiAgentEstimateResponse.from_result(result)
    except Exception as exc:
        log.error("multiagent_estimate_failed", error_type=type(exc).__name__)
        raise to_http_error(exc) from exc


@router.post(
    "/estimate/multi-agent/{estimation_id}/resume", response_model=MultiAgentEstimateResponse
)
async def resume_multi_agent(
    estimation_id: str, decision: HumanDecision, graph: MultiAgentGraph
) -> MultiAgentEstimateResponse:
    """Resume a paused estimation with the reviewer's decision (approve, adjust or reject).

    Responses:
        200: the final estimate with its human ``status``.
        404: no estimation exists with this id.
        409: the estimation is not waiting for a decision.
        422: invalid decision (FastAPI validation).
        502: the graph failed or the embeddings API failed; the body is generic.
        503: the graph is not configured or the database is not available.
    """
    try:
        await _ensure_paused(graph, estimation_id)
        result = await resume_multiagent(graph, estimation_id, decision)
        return MultiAgentEstimateResponse.from_result(result)
    except HTTPException:
        raise
    except Exception as exc:
        log.error("multiagent_resume_failed", error_type=type(exc).__name__)
        raise to_http_error(exc) from exc
