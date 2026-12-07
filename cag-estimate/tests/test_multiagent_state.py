"""MultiAgentState extends the S13 state and accumulates its log fields."""

import operator
from typing import get_args, get_type_hints

import pytest
from langgraph.graph import END, START, StateGraph

from cag_estimate.graph.state import EstimationState
from cag_estimate.multiagent.state import MultiAgentState

ACCUMULATED = ("budget_matches", "route_log", "agent_log", "errors")


def _hints() -> dict:
    return get_type_hints(MultiAgentState, include_extras=True)


def test_extends_every_s13_key() -> None:
    assert set(EstimationState.__annotations__) <= set(MultiAgentState.__annotations__)


def test_adds_supervisor_and_review_keys() -> None:
    added = {"validation", "confidence", "review_reasons", "human_decision", "route_log"}
    assert added <= set(MultiAgentState.__annotations__)
    assert {"agent_log", "steps"} <= set(MultiAgentState.__annotations__)


def test_state_is_partial() -> None:
    assert MultiAgentState.__total__ is False


@pytest.mark.parametrize("key", ACCUMULATED)
def test_log_fields_use_the_add_reducer(key: str) -> None:
    hint = _hints()[key]
    assert get_args(hint)[1] is operator.add


async def test_reducers_accumulate_across_nodes() -> None:
    async def first(state: MultiAgentState) -> dict:
        return {"route_log": [{"step": 1, "next": "a", "reason": "r"}], "steps": 1}

    async def second(state: MultiAgentState) -> dict:
        return {"route_log": [{"step": 2, "next": "b", "reason": "r"}], "steps": 2}

    graph = StateGraph(MultiAgentState)
    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    result = await graph.compile().ainvoke({"transcript": "t"})
    assert [entry["step"] for entry in result["route_log"]] == [1, 2]
    assert result["steps"] == 2
