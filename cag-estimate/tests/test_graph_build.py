"""The compiled estimation graph, end to end over fakes and an in-memory checkpointer."""

import logfire
import pytest
from langgraph.checkpoint.memory import MemorySaver
from logfire.testing import CaptureLogfire

from cag_estimate.graph.build import build_graph, run_graph
from cag_estimate.graph.nodes import EstimationNodes
from tests.graph_fakes import (
    TRANSCRIPT,
    failing_auth_retriever,
    healthy_retriever,
    llm_script,
)

NODE_ORDER = [
    "extract_requirements",
    "classify_components",
    "search_budgets",
    "generate_estimate",
    "validate_and_consolidate",
]


@pytest.fixture(autouse=True)
def _offline_logfire() -> None:
    logfire.configure(send_to_logfire=False, console=False)


def _graph(retriever=None, llm=None):
    nodes = EstimationNodes(llm or llm_script(), retriever or healthy_retriever())
    return build_graph(nodes, MemorySaver())


async def test_graph_runs_the_five_nodes_in_order(capfire: CaptureLogfire) -> None:
    result = await run_graph(_graph(), TRANSCRIPT, "est-1")

    exported = capfire.exporter.exported_spans_as_dict()
    assert [span["attributes"]["logfire.msg"] for span in exported] == [
        f"node: {name}" for name in NODE_ORDER
    ]
    assert result["status"] == "validated"
    assert result["requirements"] == ["Cart", "Login"]
    assert [c["name"] for c in result["components"]] == ["Cart", "Auth"]
    assert result["estimate"]["total_hours"] == 218.5
    assert result["estimation_id"] == "est-1"


async def test_budget_matches_accumulate_across_components() -> None:
    result = await run_graph(_graph(), TRANSCRIPT, "est-2")

    assert [m["reference_budget_id"] for m in result["budget_matches"]] == ["B1", "B2", "B3"]
    assert result.get("errors", []) == []


async def test_failed_retrieval_accumulates_errors_and_needs_review() -> None:
    graph = _graph(failing_auth_retriever(), llm_script(auth_hours=0.0, auth_ids=[]))

    result = await run_graph(graph, TRANSCRIPT, "est-3")

    assert result["status"] == "needs_review"
    assert "search failed for component: Auth" in result["errors"]
    assert "hunter2" not in str(result)


async def test_checkpoint_is_persisted_per_thread_id() -> None:
    graph = _graph()
    await run_graph(graph, TRANSCRIPT, "est-a")
    graph_b = build_graph(EstimationNodes(llm_script(), healthy_retriever()), graph.checkpointer)
    await run_graph(graph_b, "otro texto", "est-b")

    snapshot_a = await graph.aget_state({"configurable": {"thread_id": "est-a"}})
    snapshot_b = await graph.aget_state({"configurable": {"thread_id": "est-b"}})

    assert snapshot_a.values["transcript"] == TRANSCRIPT
    assert snapshot_a.values["status"] == "validated"
    assert snapshot_b.values["transcript"] == "otro texto"
    assert snapshot_a.values["estimation_id"] == "est-a"
    assert snapshot_b.values["estimation_id"] == "est-b"
