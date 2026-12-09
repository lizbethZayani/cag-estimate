"""The supervisor/workers graph end to end, with MemorySaver and offline fakes."""

from cag_estimate.multiagent.build import run_multiagent
from tests.graph_fakes import TRANSCRIPT
from tests.multiagent_fakes import ORDER, RecordingToolBox, graph_for


async def test_happy_path_visits_every_agent_in_order() -> None:
    graph = graph_for(*ORDER)

    result = await run_multiagent(graph, TRANSCRIPT, "est-1")

    assert [entry["next"] for entry in result["route_log"]] == ORDER
    assert [entry["step"] for entry in result["route_log"]] == [0, 1, 2, 3, 4]
    assert not any(entry["overridden"] for entry in result["route_log"])
    assert result["status"] == "validated"
    assert result["steps"] == 5


async def test_accumulators_grow_across_agents() -> None:
    result = await run_multiagent(graph_for(*ORDER), TRANSCRIPT, "est-2")

    assert [entry["agent"] for entry in result["agent_log"]] == ORDER[:4]
    assert len(result["budget_matches"]) == 3
    assert result["estimate"]["total_hours"] == 218.5
    assert result["confidence"] is not None


async def test_a_router_that_skips_ahead_is_corrected() -> None:
    graph = graph_for("estimate_generator", *ORDER)

    result = await run_multiagent(graph, TRANSCRIPT, "est-3")

    first = result["route_log"][0]
    assert first["overridden"] is True
    assert first["next"] == "requirements_extractor"
    assert [entry["next"] for entry in result["route_log"]] == ORDER
    assert result["status"] == "validated"


async def test_checkpoint_is_stored_under_the_estimation_id() -> None:
    graph = graph_for(*ORDER)
    await run_multiagent(graph, TRANSCRIPT, "est-4")

    snapshot = await graph.aget_state({"configurable": {"thread_id": "est-4"}})

    assert snapshot.values["estimation_id"] == "est-4"
    assert snapshot.values["status"] == "validated"


async def test_each_agent_only_used_its_own_tool() -> None:
    toolbox = RecordingToolBox()
    await run_multiagent(graph_for(*ORDER, toolbox=toolbox), TRANSCRIPT, "est-5")

    assert toolbox.calls[0] == ("budget_searcher", "search_budgets")
    assert toolbox.calls[-2:] == [
        ("estimate_generator", "calculate_estimate"),
        ("coherence_validator", "validate_estimate"),
    ]
