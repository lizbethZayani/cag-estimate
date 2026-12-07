"""Agent tools: strict schemas, the deterministic estimate, the search tool and the dispatcher."""

from typing import Any

import pytest

from cag_estimate.agent.tools import (
    ALLOWED_COMPLEXITIES,
    ALLOWED_SECTORS,
    CONTINGENCY_FACTOR,
    FILTERS_EMPTY_NOTE,
    SEARCH_TOP_K,
    TOOL_SCHEMAS,
    AgentTools,
    SearchBudgetsTool,
    calculate_estimate,
    summarize_observation,
)
from cag_estimate.embedding_pipeline.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from tests.rag_fakes import FakeRetriever, make_response


def make_hit(
    budget_id: str = "BUD-2024-005",
    component_id: str = "CART-001",
    name: str = "Shopping cart",
    hours: float = 210.0,
    sector: str = "ecommerce",
    complexity: str = "medium",
    distance: float | None = 0.12,
    chunk_id: int = 1,
) -> SearchResultItem:
    return SearchResultItem(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="component",
        content=f"[Project: A store]\n\nComponent: {name}\nEstimated hours: {hours}",
        distance=distance,
        metadata={
            "budget_id": budget_id,
            "component_id": component_id,
            "client_sector": sector,
            "complexity": complexity,
            "estimated_hours": hours,
        },
    )


class BrokenRetriever:
    async def search(self, request: SearchRequest) -> SearchResponse:
        raise RuntimeError("db password=hunter2 refused")


def _tool(name: str) -> dict[str, Any]:
    return next(schema for schema in TOOL_SCHEMAS if schema["name"] == name)


def _assert_strict_object(schema: dict[str, Any]) -> None:
    """Every object is closed and lists all of its properties as required."""
    if "object" in _types(schema):
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        for child in schema["properties"].values():
            _assert_strict_object(child)
    if "array" in _types(schema):
        _assert_strict_object(schema["items"])


def _types(schema: dict[str, Any]) -> list[str]:
    declared = schema.get("type", [])
    return [declared] if isinstance(declared, str) else declared


# --- schemas -------------------------------------------------------------------------------


def test_schemas_are_flat_strict_function_tools() -> None:
    assert [schema["name"] for schema in TOOL_SCHEMAS] == ["search_budgets", "calculate_estimate"]
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "function" not in schema
        assert schema["strict"] is True
        assert schema["description"]
        _assert_strict_object(schema["parameters"])


def test_search_budgets_schema_takes_a_query_and_nullable_filters() -> None:
    parameters = _tool("search_budgets")["parameters"]
    assert parameters["properties"]["query"]["type"] == "string"
    filters = parameters["properties"]["filters"]
    assert set(filters["type"]) == {"object", "null"}
    assert set(filters["properties"]) == {"client_sector", "complexity"}
    for field in filters["properties"].values():
        assert set(field["type"]) == {"string", "null"}


def test_search_budgets_filters_are_closed_enums_with_null() -> None:
    properties = _tool("search_budgets")["parameters"]["properties"]["filters"]["properties"]
    sector = properties["client_sector"]["enum"]
    complexity = properties["complexity"]["enum"]
    assert set(sector) == {"ecommerce", "finance", "healthcare", "industrial", None}
    assert set(complexity) == {"low", "medium", "high", None}
    assert set(ALLOWED_SECTORS) == set(sector) - {None}
    assert set(ALLOWED_COMPLEXITIES) == set(complexity) - {None}


def test_search_budgets_description_guides_the_model() -> None:
    description = _tool("search_budgets")["description"].lower()
    hints = ("english", "once per component", "distance", "empty", "estimated_hours")
    hints += ("optional", "null by default", "explicitly")
    for hint in hints:
        assert hint in description


def test_calculate_estimate_schema_takes_components_with_reference_amounts() -> None:
    parameters = _tool("calculate_estimate")["parameters"]
    items = parameters["properties"]["components"]["items"]
    assert items["properties"]["name"]["type"] == "string"
    assert items["properties"]["reference_amounts"]["type"] == "array"
    assert items["properties"]["reference_amounts"]["items"]["type"] == "number"


# --- calculate_estimate --------------------------------------------------------------------


def test_estimate_applies_the_median_and_the_flat_contingency() -> None:
    result = calculate_estimate(
        {"components": [{"name": "Auth", "reference_amounts": [100.0, 300.0, 200.0]}]}
    )
    assert CONTINGENCY_FACTOR == 0.15
    assert result["components"] == [
        {"name": "Auth", "reference_count": 3, "estimated_hours": 230.0, "unbudgeted": False}
    ]
    assert result["total_hours"] == 230.0


def test_estimate_rounds_hours_to_one_decimal_and_totals_the_rounded_components() -> None:
    result = calculate_estimate(
        {
            "components": [
                {"name": "A", "reference_amounts": [100.1]},
                {"name": "B", "reference_amounts": [10.0, 11.0]},
            ]
        }
    )
    assert [c["estimated_hours"] for c in result["components"]] == [115.1, 12.1]
    assert result["total_hours"] == 127.2
    assert "127.2" in result["summary"]


def test_estimate_flags_components_without_references_as_unbudgeted() -> None:
    result = calculate_estimate(
        {
            "components": [
                {"name": "Auth", "reference_amounts": [100.0]},
                {"name": "Chat", "reference_amounts": []},
            ]
        }
    )
    chat = result["components"][1]
    assert chat == {
        "name": "Chat",
        "reference_count": 0,
        "estimated_hours": 0.0,
        "unbudgeted": True,
    }
    assert result["total_hours"] == 115.0
    assert "Chat" in result["summary"]


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"components": "auth"},
        {"components": [{"reference_amounts": [1.0]}]},
        {"components": [{"name": "", "reference_amounts": [1.0]}]},
        {"components": [{"name": "A"}]},
        {"components": [{"name": "A", "reference_amounts": "10"}]},
        {"components": [{"name": "A", "reference_amounts": ["10"]}]},
        {"components": [{"name": "A", "reference_amounts": [True]}]},
        {"components": [{"name": "A", "reference_amounts": [-5.0]}]},
        {"components": [{"name": "A", "reference_amounts": [float("nan")]}]},
        {"components": ["A"]},
    ],
)
def test_estimate_rejects_malformed_arguments(args: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        calculate_estimate(args)


# --- search_budgets ------------------------------------------------------------------------


async def test_search_maps_hits_to_items() -> None:
    retriever = FakeRetriever(make_response([make_hit()]))
    observation = await SearchBudgetsTool(retriever).search(
        {"query": "shopping cart", "filters": None}
    )
    assert observation["items"] == [
        {
            "budget_id": "BUD-2024-005",
            "component": "Shopping cart",
            "estimated_hours": 210.0,
            "distance": 0.12,
            "content_preview": "[Project: A store]\n\nComponent: Shopping cart\nEstimated hours: 210.0",
        }
    ]


async def test_search_builds_a_hybrid_request_without_rerank() -> None:
    retriever = FakeRetriever(make_response([make_hit()]))
    await SearchBudgetsTool(retriever).search({"query": "shopping cart", "filters": None})
    (request,) = retriever.requests
    assert request.query == "shopping cart"
    assert (request.k, request.search_mode, request.rerank) == (SEARCH_TOP_K, "hybrid", False)
    assert SEARCH_TOP_K == 5


async def test_search_truncates_the_content_preview() -> None:
    hit = make_hit()
    long_hit = hit.model_copy(update={"content": "x" * 1000})
    tool = SearchBudgetsTool(FakeRetriever(make_response([long_hit])))
    items = (await tool.search({"query": "q"}))["items"]
    assert len(items[0]["content_preview"]) < 400


async def test_search_falls_back_to_the_component_id_and_skips_items_without_hours() -> None:
    nameless = make_hit().model_copy(update={"content": "no component line"})
    hourless = make_hit(chunk_id=2)
    del hourless.metadata["estimated_hours"]
    tool = SearchBudgetsTool(FakeRetriever(make_response([nameless, hourless])))
    items = (await tool.search({"query": "q"}))["items"]
    assert [item["component"] for item in items] == ["CART-001"]


async def test_search_omits_distance_for_a_lexical_only_hit() -> None:
    lexical = make_hit(distance=None)
    tool = SearchBudgetsTool(FakeRetriever(make_response([lexical])))
    items = (await tool.search({"query": "q"}))["items"]
    assert "distance" not in items[0]


async def test_search_applies_the_metadata_filters_it_documents() -> None:
    hits = [
        make_hit(budget_id="B-1", sector="finance", complexity="high", chunk_id=1),
        make_hit(budget_id="B-2", sector="ecommerce", complexity="high", chunk_id=2),
        make_hit(budget_id="B-3", sector="ecommerce", complexity="low", chunk_id=3),
    ]
    tool = SearchBudgetsTool(FakeRetriever(make_response(hits)))
    filters = {"client_sector": "ecommerce", "complexity": None}
    items = (await tool.search({"query": "q", "filters": filters}))["items"]
    assert [item["budget_id"] for item in items] == ["B-2", "B-3"]
    filters = {"client_sector": "ecommerce", "complexity": "high"}
    items = (await tool.search({"query": "q", "filters": filters}))["items"]
    assert [item["budget_id"] for item in items] == ["B-2"]


async def test_search_with_no_hits_returns_an_empty_list() -> None:
    tool = SearchBudgetsTool(FakeRetriever(make_response([])))
    assert await tool.search({"query": "q"}) == {"items": []}


async def test_search_notes_when_the_filters_empty_a_non_empty_result() -> None:
    tool = SearchBudgetsTool(FakeRetriever(make_response([make_hit(sector="finance")])))
    filters = {"client_sector": "ecommerce", "complexity": None}
    observation = await tool.search({"query": "q", "filters": filters})
    assert observation == {"items": [], "note": FILTERS_EMPTY_NOTE}
    assert "null" in FILTERS_EMPTY_NOTE


async def test_search_has_no_note_when_nothing_was_filtered() -> None:
    tool = SearchBudgetsTool(FakeRetriever(make_response([])))
    assert "note" not in await tool.search({"query": "q", "filters": None})
    all_null = {"client_sector": None, "complexity": None}
    assert "note" not in await tool.search({"query": "q", "filters": all_null})


async def test_search_has_no_note_when_the_filters_keep_some_items() -> None:
    tool = SearchBudgetsTool(FakeRetriever(make_response([make_hit()])))
    filters = {"client_sector": "ecommerce", "complexity": None}
    observation = await tool.search({"query": "q", "filters": filters})
    assert "note" not in observation
    assert len(observation["items"]) == 1


async def test_search_ignores_filter_values_outside_the_allowed_sets() -> None:
    tool = SearchBudgetsTool(FakeRetriever(make_response([make_hit()])))
    invented = {"client_sector": "logistics", "complexity": "complex"}
    observation = await tool.search({"query": "q", "filters": invented})
    assert len(observation["items"]) == 1
    assert "note" not in observation


@pytest.mark.parametrize("args", [{}, {"query": ""}, {"query": "  "}, {"query": 3}])
async def test_search_rejects_a_missing_or_blank_query(args: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        await SearchBudgetsTool(FakeRetriever(make_response([]))).search(args)


async def test_search_rejects_malformed_filters() -> None:
    with pytest.raises(ValueError):
        await SearchBudgetsTool(FakeRetriever(make_response([]))).search(
            {"query": "q", "filters": "ecommerce"}
        )


# --- dispatcher ----------------------------------------------------------------------------


async def test_dispatcher_routes_search_budgets() -> None:
    tools = AgentTools(FakeRetriever(make_response([make_hit()])))
    observation = await tools.run("search_budgets", {"query": "cart", "filters": None})
    assert [item["budget_id"] for item in observation["items"]] == ["BUD-2024-005"]


async def test_dispatcher_passes_the_filter_note_through() -> None:
    tools = AgentTools(FakeRetriever(make_response([make_hit(sector="finance")])))
    filters = {"client_sector": "healthcare", "complexity": None}
    observation = await tools.run("search_budgets", {"query": "cart", "filters": filters})
    assert observation == {"items": [], "note": FILTERS_EMPTY_NOTE}


async def test_dispatcher_routes_calculate_estimate() -> None:
    tools = AgentTools(FakeRetriever(make_response([])))
    observation = await tools.run(
        "calculate_estimate", {"components": [{"name": "A", "reference_amounts": [100.0]}]}
    )
    assert observation["total_hours"] == 115.0


async def test_dispatcher_turns_an_unknown_tool_into_an_error_observation() -> None:
    tools = AgentTools(FakeRetriever(make_response([])))
    assert await tools.run("drop_tables", {}) == {"error": "Unknown tool: drop_tables"}


async def test_dispatcher_turns_invalid_arguments_into_an_error_observation() -> None:
    tools = AgentTools(FakeRetriever(make_response([])))
    observation = await tools.run("calculate_estimate", {"components": "auth"})
    assert observation["error"].startswith("Invalid arguments")


async def test_dispatcher_hides_the_raw_exception_text_of_a_failing_tool() -> None:
    observation = await AgentTools(BrokenRetriever()).run("search_budgets", {"query": "cart"})
    assert observation == {"error": "Tool search_budgets failed (RuntimeError)"}
    assert "hunter2" not in str(observation)


# --- trace summaries -----------------------------------------------------------------------


def test_summary_of_a_search_lists_ids_and_hours() -> None:
    observation = {
        "items": [
            {"budget_id": "BUD-1", "estimated_hours": 210.0},
            {"budget_id": "BUD-2", "estimated_hours": 95.5},
        ]
    }
    assert summarize_observation(observation) == "2 items: BUD-1 (210.0h), BUD-2 (95.5h)"


def test_summary_of_an_empty_search_says_so() -> None:
    assert summarize_observation({"items": []}) == "0 items"


def test_summary_of_a_filtered_out_search_suggests_retrying_without_filters() -> None:
    observation = {"items": [], "note": FILTERS_EMPTY_NOTE}
    assert summarize_observation(observation) == (
        "0 items (no match for the filters; retry without filters)"
    )


def test_summary_of_an_estimate_is_its_own_summary() -> None:
    assert summarize_observation({"summary": "total=115.0h"}) == "total=115.0h"


def test_summary_of_an_error_is_prefixed() -> None:
    assert summarize_observation({"error": "Unknown tool: x"}) == "error: Unknown tool: x"
