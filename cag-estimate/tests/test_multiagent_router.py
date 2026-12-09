"""Offline tests for the multi-agent endpoints (a real graph over fakes and MemorySaver)."""

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.exc import SQLAlchemyError

from cag_estimate.embedding_pipeline.retriever import SearchEmbeddingError
from cag_estimate.main import app
from tests.multiagent_fakes import ALWAYS_REVIEW, ORDER, graph_for

URL = "/api/v1/estimate/multi-agent"
SECRET = "sk-secret-failure-detail"


def resume_url(estimation_id: str) -> str:
    return f"{URL}/{estimation_id}/resume"


class FailingGraph:
    def __init__(self, error: Exception) -> None:
        self._error = error

    async def ainvoke(self, state: dict, config: dict) -> dict:
        raise self._error

    async def aget_state(self, config: dict) -> None:
        raise self._error


def install(graph: object) -> None:
    app.state.multiagent_graph = graph


@pytest.fixture(autouse=True)
def reset_graph() -> Iterator[None]:
    yield
    app.state.multiagent_graph = None


@pytest.fixture
def confident() -> CompiledStateGraph:
    graph = graph_for(*ORDER)
    install(graph)
    return graph


@pytest.fixture
def paused() -> CompiledStateGraph:
    graph = graph_for(*ORDER, threshold=ALWAYS_REVIEW)
    install(graph)
    return graph


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


async def start(client: httpx.AsyncClient, estimation_id: str = "est-1") -> httpx.Response:
    return await client.post(URL, json={"transcript": "A store", "estimation_id": estimation_id})


async def test_a_confident_run_returns_the_final_estimate_and_the_route(client, confident):
    response = await client.post(URL, json={"transcript": "  A store  "})

    assert response.status_code == 200
    body = response.json()
    assert len(body["estimation_id"]) == 32
    assert body["status"] == "validated"
    assert body["estimate"]["total_hours"] == 218.5
    assert body["review"] is None
    assert [step["next"] for step in body["route"]] == ORDER
    assert set(body["route"][0]) == {"step", "next", "reason", "overridden"}
    assert body["components"] == [
        {"name": "Cart", "category": "backend"},
        {"name": "Auth", "category": "backend"},
    ]
    assert body["requirements"]


async def test_a_doubtful_run_pauses_without_returning_the_final_estimate(client, paused):
    response = await start(client)

    assert response.status_code == 200
    body = response.json()
    assert body["estimation_id"] == "est-1"
    assert body["status"] == "awaiting_human_review"
    assert body["estimate"] is None
    assert body["review"]["reasons"] == ["low_confidence"]
    assert body["review"]["reason"] == "low_confidence"
    assert body["review"]["estimate"]["total_hours"] == 218.5
    assert body["route"][-1]["next"] == "human_review_gate"


async def test_resume_approve_returns_the_estimate(client, paused):
    await start(client)

    response = await client.post(resume_url("est-1"), json={"action": "approve"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "human_approved"
    assert body["estimate"]["total_hours"] == 218.5
    assert body["review"] is None


async def test_resume_adjust_changes_the_hours_and_the_total(client, paused):
    await start(client)
    decision = {"action": "adjust", "adjustments": [{"component": "Auth", "estimated_hours": 100}]}

    response = await client.post(resume_url("est-1"), json=decision)

    body = response.json()
    assert body["status"] == "human_adjusted"
    assert body["estimate"]["total_hours"] == 226.5


async def test_resume_reject_marks_the_run_rejected(client, paused):
    await start(client)

    response = await client.post(resume_url("est-1"), json={"action": "reject", "note": "no"})

    assert response.json()["status"] == "human_rejected"


async def test_resuming_an_unknown_id_is_a_404(client, paused):
    response = await client.post(resume_url("ghost"), json={"action": "approve"})

    assert response.status_code == 404
    assert response.json()["detail"]["reason"] == "estimation_not_found"


async def test_resuming_a_finished_run_is_a_409(client, confident):
    await start(client)

    response = await client.post(resume_url("est-1"), json={"action": "approve"})

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "estimation_not_paused"


@pytest.mark.parametrize(
    "decision",
    [
        {"action": "adjust"},
        {"action": "approve", "adjustments": [{"component": "Auth", "estimated_hours": 1}]},
        {"action": "maybe"},
        {},
    ],
)
async def test_invalid_decisions_are_rejected_with_422(client, paused, decision):
    await start(client)

    response = await client.post(resume_url("est-1"), json=decision)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"transcript": ""},
        {"transcript": "   "},
        {"transcript": "x" * 20001},
        {"transcript": "ok", "estimation_id": "has space"},
    ],
)
async def test_invalid_bodies_are_rejected_with_422(client, confident, body):
    response = await client.post(URL, json=body)

    assert response.status_code == 422


async def test_without_a_graph_both_endpoints_answer_503(client):
    app.state.multiagent_graph = None

    started = await client.post(URL, json={"transcript": "store"})
    resumed = await client.post(resume_url("est-1"), json={"action": "approve"})

    assert started.status_code == resumed.status_code == 503
    assert started.json()["detail"]["reason"] == "graph_not_configured"


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (ValueError(SECRET), 502, "graph_failed"),
        (SearchEmbeddingError(SECRET), 502, "embeddings_failed"),
        (SQLAlchemyError(SECRET), 503, "database_unavailable"),
    ],
)
async def test_failures_map_to_a_status_and_reason_without_leaking(client, error, status, reason):
    install(FailingGraph(error))

    started = await client.post(URL, json={"transcript": "store"})
    resumed = await client.post(resume_url("est-1"), json={"action": "approve"})

    for response in (started, resumed):
        assert response.status_code == status
        assert response.json()["detail"]["reason"] == reason
        assert SECRET not in response.text


def test_the_routes_are_in_the_openapi_schema():
    paths = app.openapi()["paths"]

    assert URL in paths
    assert resume_url("{estimation_id}") in paths
