"""Offline tests for POST /api/v1/estimate/graph (fake graph on ``app.state``)."""

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from cag_estimate.embedding_pipeline.retriever import SearchEmbeddingError
from cag_estimate.graph.errors import GraphGenerationError, GraphOutputError
from cag_estimate.main import app

URL = "/api/v1/estimate/graph"
SECRET = "sk-secret-failure-detail"
LINE = {
    "component": "Cart",
    "category": "backend",
    "estimated_hours": 40.0,
    "reference_budget_ids": ["B1"],
    "rationale": "Median plus contingency.",
}
ESTIMATE = {"lines": [LINE], "total_hours": 40.0, "confidence": "medium", "assumptions": []}


class FakeGraph:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.status = "validated"
        self.estimate: dict | None = ESTIMATE
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, state: dict, config: dict) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.calls.append((state, config))
        return {
            "estimation_id": state["estimation_id"],
            "transcript": state["transcript"],
            "requirements": ["Cart"],
            "components": [{"name": "Cart", "category": "backend"}],
            "budget_matches": [],
            "estimate": self.estimate,
            "status": self.status,
            "errors": [] if self.status == "validated" else ["Cart: no budgets"],
        }


@pytest.fixture
def graph() -> Iterator[FakeGraph]:
    fake = FakeGraph()
    app.state.graph = fake
    yield fake
    app.state.graph = None


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


async def test_returns_the_estimate_with_a_generated_id_used_as_thread_id(client, graph):
    response = await client.post(URL, json={"transcript": "  A store  "})

    assert response.status_code == 200
    body = response.json()
    assert len(body["estimation_id"]) == 32
    assert body["status"] == "validated"
    assert body["estimate"]["total_hours"] == 40.0
    assert body["errors"] == []
    assert body["requirements"] == ["Cart"]
    assert body["components"] == [{"name": "Cart", "category": "backend"}]
    state, config = graph.calls[0]
    assert config["configurable"]["thread_id"] == body["estimation_id"]
    assert state["transcript"] == "A store"


async def test_a_given_estimation_id_is_echoed(client, graph):
    response = await client.post(URL, json={"transcript": "store", "estimation_id": "est-1.A_b"})

    assert response.json()["estimation_id"] == "est-1.A_b"
    assert graph.calls[0][1]["configurable"]["thread_id"] == "est-1.A_b"


async def test_needs_review_passes_through(client, graph):
    graph.status = "needs_review"

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == 200
    assert response.json()["status"] == "needs_review"
    assert response.json()["errors"] == ["Cart: no budgets"]


@pytest.mark.parametrize(
    "body",
    [
        {"transcript": ""},
        {"transcript": "   "},
        {"transcript": "x" * 20001},
        {},
        {"transcript": "ok", "estimation_id": ""},
        {"transcript": "ok", "estimation_id": "has space"},
        {"transcript": "ok", "estimation_id": "a" * 65},
    ],
)
async def test_invalid_bodies_are_rejected_with_422(client, graph, body):
    response = await client.post(URL, json=body)

    assert response.status_code == 422
    assert graph.calls == []


async def test_without_a_graph_the_answer_is_503(client):
    app.state.graph = None

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "graph_not_configured"


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (GraphOutputError(SECRET), 502, "graph_failed"),
        (GraphGenerationError(SECRET), 502, "graph_failed"),
        (ValueError(SECRET), 502, "graph_failed"),
        (SearchEmbeddingError(SECRET), 502, "embeddings_failed"),
        (SQLAlchemyError(SECRET), 503, "database_unavailable"),
        (OSError(SECRET), 503, "database_unavailable"),
    ],
)
async def test_failures_map_to_a_status_and_reason_without_leaking(
    client, graph, error, status, reason
):
    graph.error = error

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == status
    assert response.json()["detail"]["reason"] == reason
    assert response.json()["detail"]["message"]
    assert SECRET not in response.text


async def test_a_graph_without_an_estimate_is_a_502(client, graph):
    graph.estimate = None

    response = await client.post(URL, json={"transcript": "store"})

    assert response.status_code == 502
    assert response.json()["detail"]["reason"] == "graph_failed"


def test_the_route_is_in_the_openapi_schema():
    operation = app.openapi()["paths"][URL]["post"]

    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert "GraphEstimateResponse" in schema["$ref"]
