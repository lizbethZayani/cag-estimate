from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from cag_estimate.graph.state import BudgetMatch, EstimationState


def _match(component: str) -> BudgetMatch:
    return {
        "component": component,
        "reference_budget_id": f"budget-{component}",
        "hours": 40.0,
        "distance": None,
    }


def _build_graph():
    async def first(state: EstimationState) -> dict:
        return {"budget_matches": [_match("auth")]}

    async def second(state: EstimationState) -> dict:
        return {"budget_matches": [_match("billing")], "errors": ["boom"]}

    builder = StateGraph(EstimationState)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile(checkpointer=MemorySaver())


def test_state_declares_the_expected_fields() -> None:
    assert set(EstimationState.__annotations__) == {
        "estimation_id",
        "transcript",
        "requirements",
        "components",
        "budget_matches",
        "estimate",
        "status",
        "errors",
    }


async def test_partial_input_is_accepted_and_reducers_concatenate() -> None:
    graph = _build_graph()
    config = {"configurable": {"thread_id": "est-1"}}

    result = await graph.ainvoke({"transcript": "hello", "estimation_id": "est-1"}, config)

    assert result["transcript"] == "hello"
    assert [m["component"] for m in result["budget_matches"]] == ["auth", "billing"]
    assert result["errors"] == ["boom"]
