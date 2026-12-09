"""Tests for the five estimation nodes, with hand-written fakes (no network, no Logfire cloud)."""

import copy
from typing import Any

import logfire
import pytest
from logfire.testing import CaptureLogfire

from cag_estimate.embedding_pipeline.schemas import SearchRequest, SearchResponse
from cag_estimate.graph.nodes import EstimationNodes
from cag_estimate.graph.schemas import (
    ClassifiedComponent,
    ClassifiedComponents,
    ExtractedRequirements,
    GraphEstimate,
    GraphEstimateLine,
)
from cag_estimate.graph.state import EstimationState
from tests.rag_fakes import make_response
from tests.test_agent_tools import make_hit


@pytest.fixture(autouse=True)
def _offline_logfire() -> None:
    """Spans stay local: no cloud, no console, no 'not configured' warning."""
    logfire.configure(send_to_logfire=False, console=False)


class FakeLlm:
    """Returns scripted outputs in order and records every call."""

    def __init__(self, *outputs: Any) -> None:
        self._outputs = list(outputs)
        self.calls: list[tuple[str, str, type]] = []

    async def parse(self, system: str, user: str, schema: type) -> Any:
        self.calls.append((system, user, schema))
        return self._outputs.pop(0)


class ScriptedRetriever:
    """One scripted outcome per search: a list of hits or an exception."""

    def __init__(self, *outcomes: Any) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[SearchRequest] = []

    async def search(self, request: SearchRequest) -> SearchResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return make_response(outcome)


def _nodes(llm: FakeLlm | None = None, retriever: ScriptedRetriever | None = None):
    return EstimationNodes(llm or FakeLlm(), retriever or ScriptedRetriever())


def _line(component: str, hours: float, ids: list[str]) -> GraphEstimateLine:
    return GraphEstimateLine(
        component=component,
        category="backend",
        estimated_hours=hours,
        reference_budget_ids=ids,
        rationale="because",
    )


def _estimate_dict(*lines: GraphEstimateLine) -> dict[str, Any]:
    total = round(sum(line.estimated_hours for line in lines), 1)
    estimate = GraphEstimate(
        lines=list(lines), total_hours=total, confidence="medium", assumptions=[]
    )
    return estimate.model_dump()


def _match(component: str, budget_id: str, hours: float) -> dict[str, Any]:
    return {
        "component": component,
        "reference_budget_id": budget_id,
        "hours": hours,
        "distance": 0.1,
    }


def _state() -> EstimationState:
    """Two components; cart median(100, 120)*1.15 = 126.5, auth 80*1.15 = 92.0."""
    return {
        "transcript": "t",
        "components": [
            {"name": "Cart", "category": "backend"},
            {"name": "Auth", "category": "backend"},
        ],
        "budget_matches": [
            _match("Cart", "B1", 100.0),
            _match("Cart", "B2", 120.0),
            _match("Auth", "B3", 80.0),
        ],
        "estimate": _estimate_dict(_line("Cart", 126.5, ["B1", "B2"]), _line("Auth", 92.0, ["B3"])),
        "errors": [],
    }


# --- extract_requirements / classify_components ------------------------------------------------


async def test_extract_requirements_returns_only_the_requirements() -> None:
    llm = FakeLlm(ExtractedRequirements(requirements=["Cart", "Login"]))
    state: EstimationState = {"transcript": "Necesitamos un carrito y login"}
    before = copy.deepcopy(state)

    update = await _nodes(llm).extract_requirements(state)

    assert update == {"requirements": ["Cart", "Login"]}
    assert state == before
    assert llm.calls[0][2] is ExtractedRequirements
    assert "Necesitamos un carrito y login" in llm.calls[0][1]


async def test_classify_components_returns_only_the_components() -> None:
    llm = FakeLlm(
        ClassifiedComponents(
            components=[ClassifiedComponent(name="Shopping cart", category="backend")]
        )
    )
    state: EstimationState = {"requirements": ["Cart"]}
    before = copy.deepcopy(state)

    update = await _nodes(llm).classify_components(state)

    assert update == {"components": [{"name": "Shopping cart", "category": "backend"}]}
    assert state == before
    assert llm.calls[0][2] is ClassifiedComponents
    assert "Cart" in llm.calls[0][1]


# --- search_budgets -----------------------------------------------------------------------------


async def test_search_budgets_maps_matches_in_component_order() -> None:
    retriever = ScriptedRetriever(
        [make_hit(budget_id="B1", hours=100.0, distance=0.1)],
        [
            make_hit(budget_id="B2", hours=50.0, distance=0.3, chunk_id=2),
            make_hit(budget_id="B3", hours=70.0, distance=None, chunk_id=3),
        ],
        [make_hit(budget_id="B4", hours=10.0, distance=0.2, chunk_id=4)],
    )
    state: EstimationState = {
        "components": [
            {"name": "Cart", "category": "backend"},
            {"name": "Auth", "category": "backend"},
            {"name": "Reports", "category": "analytics"},
        ]
    }
    before = copy.deepcopy(state)

    update = await _nodes(retriever=retriever).search_budgets(state)

    assert set(update) == {"budget_matches"}
    assert state == before
    matches = update["budget_matches"]
    assert [m["component"] for m in matches] == ["Cart", "Auth", "Auth", "Reports"]
    assert [m["reference_budget_id"] for m in matches] == ["B1", "B2", "B3", "B4"]
    assert [m["hours"] for m in matches] == [100.0, 50.0, 70.0, 10.0]
    assert [m["distance"] for m in matches] == [0.1, 0.3, None, 0.2]
    queries = [request.query for request in retriever.requests]
    assert len(queries) == 3
    assert "Cart" in queries[0] and "backend" in queries[0]


async def test_search_budgets_isolates_a_failing_component() -> None:
    retriever = ScriptedRetriever(
        [make_hit(budget_id="B1", hours=100.0)],
        RuntimeError("db password=hunter2 refused"),
        [make_hit(budget_id="B4", hours=10.0, chunk_id=4)],
    )
    state: EstimationState = {
        "components": [
            {"name": "Cart", "category": "backend"},
            {"name": "Auth", "category": "backend"},
            {"name": "Reports", "category": "analytics"},
        ]
    }

    update = await _nodes(retriever=retriever).search_budgets(state)

    assert [m["component"] for m in update["budget_matches"]] == ["Cart", "Reports"]
    assert update["errors"] == ["search failed for component: Auth"]
    assert "hunter2" not in str(update)


async def test_search_budgets_without_failures_reports_no_errors_key() -> None:
    retriever = ScriptedRetriever([make_hit()])
    state: EstimationState = {"components": [{"name": "Cart", "category": "backend"}]}

    update = await _nodes(retriever=retriever).search_budgets(state)

    assert "errors" not in update


# --- generate_estimate --------------------------------------------------------------------------


async def test_generate_estimate_feeds_the_llm_the_deterministic_hours() -> None:
    state = _state()
    model_estimate = GraphEstimate.model_validate(state["estimate"])
    llm = FakeLlm(model_estimate)
    del state["estimate"]
    before = copy.deepcopy(state)

    update = await _nodes(llm).generate_estimate(state)

    assert update == {"estimate": model_estimate.model_dump()}
    assert state == before
    _, user, schema = llm.calls[0]
    assert schema is GraphEstimate
    assert "126.5" in user and "92.0" in user
    assert "B1" in user and "B3" in user


# --- validate_and_consolidate -------------------------------------------------------------------


async def test_validate_consistent_estimate_is_validated() -> None:
    state = _state()
    before = copy.deepcopy(state)

    update = await _nodes().validate_and_consolidate(state)

    assert set(update) == {"estimate", "status", "errors"}
    assert update["status"] == "validated"
    assert update["errors"] == []
    assert update["estimate"] == state["estimate"]
    assert state == before


async def test_validate_overwrites_drifted_hours_and_flags_review() -> None:
    state = _state()
    state["estimate"] = _estimate_dict(
        _line("Cart", 200.0, ["B1", "B2"]), _line("Auth", 92.0, ["B3"])
    )

    update = await _nodes().validate_and_consolidate(state)

    lines = {line["component"]: line for line in update["estimate"]["lines"]}
    assert lines["Cart"]["estimated_hours"] == 126.5
    assert update["estimate"]["total_hours"] == 218.5
    assert update["status"] == "needs_review"
    assert len(update["errors"]) == 1
    assert "Cart" in update["errors"][0]


async def test_validate_accepts_a_component_name_suffixed_with_its_category() -> None:
    state = _state()
    state["estimate"] = _estimate_dict(
        _line("Cart (backend)", 126.5, ["B1", "B2"]), _line("Auth (Backend)", 92.0, ["B3"])
    )

    update = await _nodes().validate_and_consolidate(state)

    assert update["errors"] == []
    assert update["status"] == "validated"
    assert [line["component"] for line in update["estimate"]["lines"]] == ["Cart", "Auth"]
    assert update["estimate"]["total_hours"] == 218.5


async def test_validate_accepts_a_suffix_matching_the_component_category_only() -> None:
    state = _state()
    state["components"][0]["category"] = "integration"
    state["estimate"] = _estimate_dict(
        _line("Cart (integration)", 126.5, ["B1", "B2"]), _line("Auth", 92.0, ["B3"])
    )

    update = await _nodes().validate_and_consolidate(state)

    assert update["errors"] == []


async def test_validate_keeps_a_parenthetical_that_is_not_the_category_unknown() -> None:
    state = _state()
    state["estimate"] = _estimate_dict(
        _line("Cart (legacy)", 126.5, ["B1", "B2"]), _line("Auth", 92.0, ["B3"])
    )

    update = await _nodes().validate_and_consolidate(state)

    assert "unknown component in the estimate: Cart (legacy)" in update["errors"]
    assert "component missing from the estimate: Cart" in update["errors"]


async def test_validate_recomputes_a_wrong_total_without_flagging_review() -> None:
    state = _state()
    state["estimate"] = {**state["estimate"], "total_hours": 999.0}

    update = await _nodes().validate_and_consolidate(state)

    assert update["estimate"]["total_hours"] == 218.5
    assert update["status"] == "validated"
    assert update["errors"] == []


async def test_validate_flags_unbudgeted_components() -> None:
    state = _state()
    state["components"].append({"name": "Reports", "category": "analytics"})
    state["estimate"] = _estimate_dict(
        _line("Cart", 126.5, ["B1", "B2"]),
        _line("Auth", 92.0, ["B3"]),
        _line("Reports", 0.0, []),
    )

    update = await _nodes().validate_and_consolidate(state)

    assert "no reference budget for component: Reports" in update["errors"]
    assert update["status"] == "needs_review"


async def test_validate_drops_invented_budget_ids() -> None:
    state = _state()
    state["estimate"] = _estimate_dict(
        _line("Cart", 126.5, ["B1", "B2", "FAKE-9"]), _line("Auth", 92.0, ["B3"])
    )

    update = await _nodes().validate_and_consolidate(state)

    lines = {line["component"]: line for line in update["estimate"]["lines"]}
    assert lines["Cart"]["reference_budget_ids"] == ["B1", "B2"]


async def test_validate_flags_missing_and_extra_components() -> None:
    state = _state()
    state["estimate"] = _estimate_dict(_line("Cart", 126.5, ["B1", "B2"]), _line("Ghost", 10.0, []))

    update = await _nodes().validate_and_consolidate(state)

    assert any("Auth" in error for error in update["errors"])
    assert any("Ghost" in error for error in update["errors"])
    assert update["status"] == "needs_review"


async def test_validate_keeps_pre_existing_errors_as_needs_review() -> None:
    state = _state()
    state["errors"] = ["search failed for component: Auth"]

    update = await _nodes().validate_and_consolidate(state)

    assert update["errors"] == []
    assert update["status"] == "needs_review"


@pytest.mark.parametrize("estimate", [None, {}])
async def test_validate_empty_estimate_needs_review(estimate: dict | None) -> None:
    state = _state()
    state["estimate"] = estimate

    update = await _nodes().validate_and_consolidate(state)

    assert update["status"] == "needs_review"
    assert update["errors"]


# --- observability ------------------------------------------------------------------------------


@pytest.fixture
def spans(capfire: CaptureLogfire) -> CaptureLogfire:
    return capfire


async def test_each_node_opens_one_named_span(spans: CaptureLogfire) -> None:
    llm = FakeLlm(
        ExtractedRequirements(requirements=["Cart"]),
        ClassifiedComponents(components=[ClassifiedComponent(name="Cart", category="backend")]),
    )
    nodes = _nodes(llm, ScriptedRetriever([make_hit()]))
    state = _state()
    llm._outputs.append(GraphEstimate.model_validate(state["estimate"]))

    await nodes.extract_requirements({"transcript": "t"})
    await nodes.classify_components({"requirements": ["Cart"]})
    await nodes.search_budgets({"components": [{"name": "Cart", "category": "backend"}]})
    await nodes.generate_estimate(state)
    await nodes.validate_and_consolidate(state)

    exported = spans.exporter.exported_spans_as_dict()
    titles = [span["attributes"]["logfire.msg"] for span in exported]
    assert [span["attributes"]["name"] for span in exported] == [
        "extract_requirements",
        "classify_components",
        "search_budgets",
        "generate_estimate",
        "validate_and_consolidate",
    ]
    assert titles == [
        "node: extract_requirements",
        "node: classify_components",
        "node: search_budgets",
        "node: generate_estimate",
        "node: validate_and_consolidate",
    ]
