"""HTTP layer of the tool-calling estimation agent: ``POST /api/v1/estimate/agent``."""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from cag_estimate.agent.errors import AgentMaxIterationsError
from cag_estimate.agent.loop import AgentLoop
from cag_estimate.dependencies import get_agent_loop
from cag_estimate.embedding_pipeline.retriever import SearchEmbeddingError
from cag_estimate.embedding_pipeline.router import (
    DATABASE_ERRORS,
    DATABASE_UNAVAILABLE,
    EMBEDDINGS_FAILED,
)
from cag_estimate.schemas.agent_estimation_api import AgentEstimateRequest, AgentEstimateResponse

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

AGENT_NOT_CONFIGURED = "The estimation agent is not configured."
AGENT_DID_NOT_FINISH = "The agent did not reach an estimate within its step limit. Please retry."
AGENT_FAILED = "The agent could not produce an estimate. Please try again later."


def _detail(reason: str, message: str) -> dict[str, str]:
    return {"reason": reason, "message": message}


def _require_loop(loop: Annotated[AgentLoop | None, Depends(get_agent_loop)]) -> AgentLoop:
    if loop is None:
        raise HTTPException(
            status_code=503, detail=_detail("agent_not_configured", AGENT_NOT_CONFIGURED)
        )
    return loop


Loop = Annotated[AgentLoop, Depends(_require_loop)]


def _to_http_error(exc: Exception) -> HTTPException:
    """Map a failure to a generic HTTP error; the exception text never reaches the client."""
    if isinstance(exc, AgentMaxIterationsError):
        detail = _detail("agent_did_not_finish", AGENT_DID_NOT_FINISH)
        return HTTPException(status_code=502, detail=detail)
    if isinstance(exc, SearchEmbeddingError):
        return HTTPException(
            status_code=502, detail=_detail("embeddings_failed", EMBEDDINGS_FAILED)
        )
    if isinstance(exc, DATABASE_ERRORS):
        detail = _detail("database_unavailable", DATABASE_UNAVAILABLE)
        return HTTPException(status_code=503, detail=detail)
    return HTTPException(status_code=502, detail=_detail("agent_failed", AGENT_FAILED))


@router.post("/estimate/agent", response_model=AgentEstimateResponse)
async def estimate_agent(request: AgentEstimateRequest, loop: Loop) -> AgentEstimateResponse:
    """Estimate a project from a meeting transcript with a tool-calling agent.

    Responses:
        200: the estimate, the structured trace, its readable rendering and the prompt version.
        422: invalid body (FastAPI validation).
        502: the agent failed or did not finish within its step limit, or the embeddings API
            failed; the body is generic, details go to the logs.
        503: the agent is not configured or the database is not available.
    """
    try:
        result = await loop.run(request.transcript)
    except Exception as exc:
        log.error("agent_estimate_failed", error_type=type(exc).__name__)
        raise _to_http_error(exc) from exc
    return AgentEstimateResponse.from_result(result)
