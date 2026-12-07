"""HTTP layer of the LangGraph estimation: ``POST /api/v1/estimate/graph``."""

from typing import Annotated, Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from cag_estimate.embedding_pipeline.retriever import SearchEmbeddingError
from cag_estimate.embedding_pipeline.router import (
    DATABASE_ERRORS,
    DATABASE_UNAVAILABLE,
    EMBEDDINGS_FAILED,
)
from cag_estimate.graph.build import run_graph
from cag_estimate.schemas.graph_estimation_api import GraphEstimateRequest, GraphEstimateResponse

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

GRAPH_NOT_CONFIGURED = "The estimation graph is not configured."
GRAPH_FAILED = "The estimation graph could not produce an estimate. Please try again later."


def error_detail(reason: str, message: str) -> dict[str, str]:
    return {"reason": reason, "message": message}


def get_estimation_graph(request: Request) -> Any:
    """The graph built at startup; 503 when it could not be assembled."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=503, detail=error_detail("graph_not_configured", GRAPH_NOT_CONFIGURED)
        )
    return graph


Graph = Annotated[Any, Depends(get_estimation_graph)]


def to_http_error(exc: Exception) -> HTTPException:
    """Map a failure to a generic HTTP error; the exception text never reaches the client."""
    if isinstance(exc, SearchEmbeddingError):
        return HTTPException(
            status_code=502, detail=error_detail("embeddings_failed", EMBEDDINGS_FAILED)
        )
    if isinstance(exc, DATABASE_ERRORS):
        detail = error_detail("database_unavailable", DATABASE_UNAVAILABLE)
        return HTTPException(status_code=503, detail=detail)
    return HTTPException(status_code=502, detail=error_detail("graph_failed", GRAPH_FAILED))


@router.post("/estimate/graph", response_model=GraphEstimateResponse)
async def estimate_graph(request: GraphEstimateRequest, graph: Graph) -> GraphEstimateResponse:
    """Estimate a project from a meeting transcript with the five-node LangGraph.

    Responses:
        200: the estimate, its ``status`` (validated or needs_review) and the graph's findings.
        422: invalid body (FastAPI validation).
        502: the graph failed or the embeddings API failed; the body is generic.
        503: the graph is not configured or the database is not available.
    """
    estimation_id = request.estimation_id or uuid4().hex
    try:
        state = await run_graph(graph, request.transcript, estimation_id)
        return GraphEstimateResponse.from_state(state)
    except Exception as exc:
        log.error("graph_estimate_failed", error_type=type(exc).__name__)
        raise to_http_error(exc) from exc
