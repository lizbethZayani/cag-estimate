"""Offline tests for POST /api/v1/estimate/agent (fake loop injected via dependency override)."""

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from cag_estimate.agent.errors import (
    AgentGenerationError,
    AgentMaxIterationsError,
    AgentOutputError,
)
from cag_estimate.agent.trace import AgentResult, AgentTrace, TraceAction, TraceStep
from cag_estimate.dependencies import get_agent_loop
from cag_estimate.embedding_pipeline.retriever import SearchEmbeddingError
from cag_estimate.main import app
from cag_estimate.schemas.agent_estimate import AgentComponentEstimate, AgentEstimate

URL = "/api/v1/estimate/agent"
SECRET = "sk-secret-failure-detail"


def make_result() -> AgentResult:
    estimate = AgentEstimate(
        components=[
            AgentComponentEstimate(
                name="Cart",
                estimated_hours=40.0,
                reference_budget_ids=["BUD-1"],
                rationale="Median of references plus contingency.",
            )
        ],
        total_hours=40.0,
        assumptions=["Card payments only."],
        confidence="medium",
    )
    steps = [
        TraceStep(
            1,
            "Look up the cart.",
            [TraceAction("search_budgets", {"query": "shopping cart"})],
            ["3 results"],
        ),
        TraceStep(2, "Done.", [TraceAction("final_answer", {})], ["structured estimate returned"]),
    ]
    return AgentResult(estimate, AgentTrace(steps))


class FakeLoop:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.transcripts: list[str] = []

    async def run(self, transcript: str) -> AgentResult:
        if self.error:
            raise self.error
        self.transcripts.append(transcript)
        return make_result()


@pytest.fixture
def loop() -> FakeLoop:
    return FakeLoop()


@pytest.fixture(autouse=True)
def overrides(loop: FakeLoop) -> Iterator[None]:
    app.dependency_overrides[get_agent_loop] = lambda: loop
    yield
    app.dependency_overrides.clear()


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


async def test_returns_the_estimate_and_the_trace(client, loop):
    response = await client.post(URL, json={"transcript": "  Quiero una tienda  "})

    assert response.status_code == 200
    body = response.json()
    assert body["estimate"]["total_hours"] == 40.0
    assert body["estimate"]["components"][0]["name"] == "Cart"
    assert [step["index"] for step in body["trace"]] == [1, 2]
    first = body["trace"][0]
    assert first["reasoning"] == "Look up the cart."
    assert first["actions"] == [{"tool": "search_budgets", "arguments": {"query": "shopping cart"}}]
    assert first["observations"] == ["3 results"]
    assert "STEP 1" in body["trace_text"]
    assert body["prompt_version"] == "v1"
    assert loop.transcripts == ["Quiero una tienda"]


@pytest.mark.parametrize(
    "body", [{"transcript": ""}, {"transcript": "   "}, {"transcript": "x" * 20001}, {}]
)
async def test_invalid_bodies_are_rejected_with_422(client, loop, body):
    response = await client.post(URL, json=body)

    assert response.status_code == 422
    assert loop.transcripts == []


async def test_an_unconfigured_agent_returns_503(client):
    app.dependency_overrides[get_agent_loop] = lambda: None

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "agent_not_configured"


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (AgentMaxIterationsError(3, AgentTrace([])), 502, "agent_did_not_finish"),
        (AgentOutputError(SECRET), 502, "agent_failed"),
        (AgentGenerationError(SECRET), 502, "agent_failed"),
        (ValueError(SECRET), 502, "agent_failed"),
        (SearchEmbeddingError(SECRET), 502, "embeddings_failed"),
        (SQLAlchemyError(SECRET), 503, "database_unavailable"),
        (OSError(SECRET), 503, "database_unavailable"),
    ],
)
async def test_failures_map_to_a_status_and_reason_without_leaking(
    client, loop, error, status, reason
):
    loop.error = error

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == status
    assert response.json()["detail"]["reason"] == reason
    assert response.json()["detail"]["message"]
    assert SECRET not in response.text
    assert str(error) not in response.text


def test_the_route_is_in_the_openapi_schema():
    operation = app.openapi()["paths"][URL]["post"]

    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert "AgentEstimateResponse" in schema["$ref"]


def test_the_rag_and_legacy_routes_are_still_registered():
    paths = app.openapi()["paths"]

    assert "/api/v1/estimate" in paths
    assert "/api/v1/estimate/rag" in paths
