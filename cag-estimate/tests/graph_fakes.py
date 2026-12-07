"""Offline fakes shared by the graph build and checkpointer tests (no OpenAI, no database)."""

from typing import Any

from cag_estimate.embedding_pipeline.schemas import SearchRequest, SearchResponse
from cag_estimate.graph.schemas import (
    ClassifiedComponent,
    ClassifiedComponents,
    ExtractedRequirements,
    GraphEstimate,
    GraphEstimateLine,
)
from tests.rag_fakes import make_response
from tests.test_agent_tools import make_hit

TRANSCRIPT = "Necesitamos un carrito de compra y un sistema de login para la tienda."


class ScriptedLlm:
    """Returns the scripted outputs in order."""

    def __init__(self, *outputs: Any) -> None:
        self._outputs = list(outputs)

    async def parse(self, system: str, user: str, schema: type) -> Any:
        return self._outputs.pop(0)


class NamedRetriever:
    """Hits per query keyword; a keyword mapped to an exception raises it."""

    def __init__(self, outcomes: dict[str, Any]) -> None:
        self._outcomes = outcomes

    async def search(self, request: SearchRequest) -> SearchResponse:
        for keyword, outcome in self._outcomes.items():
            if keyword in request.query:
                if isinstance(outcome, Exception):
                    raise outcome
                return make_response(outcome)
        raise AssertionError(f"unexpected query: {request.query}")


def _line(component: str, hours: float, ids: list[str]) -> GraphEstimateLine:
    return GraphEstimateLine(
        component=component,
        category="backend",
        estimated_hours=hours,
        reference_budget_ids=ids,
        rationale="because",
    )


def healthy_retriever() -> NamedRetriever:
    return NamedRetriever(
        {
            "Cart": [
                make_hit(budget_id="B1", hours=100.0),
                make_hit(budget_id="B2", hours=120.0, chunk_id=2),
            ],
            "Auth": [make_hit(budget_id="B3", hours=80.0, chunk_id=3)],
        }
    )


def failing_auth_retriever() -> NamedRetriever:
    retriever = healthy_retriever()
    retriever._outcomes["Auth"] = RuntimeError("db password=hunter2 refused")
    return retriever


def llm_script(auth_hours: float = 92.0, auth_ids: list[str] | None = None) -> ScriptedLlm:
    """Cart is median(100, 120) * 1.15 = 126.5; Auth is 80 * 1.15 = 92.0."""
    lines = [_line("Cart", 126.5, ["B1", "B2"]), _line("Auth", auth_hours, auth_ids or ["B3"])]
    estimate = GraphEstimate(
        lines=lines,
        total_hours=round(sum(line.estimated_hours for line in lines), 1),
        confidence="medium",
        assumptions=[],
    )
    return ScriptedLlm(
        ExtractedRequirements(requirements=["Cart", "Login"]),
        ClassifiedComponents(
            components=[
                ClassifiedComponent(name="Cart", category="backend"),
                ClassifiedComponent(name="Auth", category="backend"),
            ]
        ),
        estimate,
    )
