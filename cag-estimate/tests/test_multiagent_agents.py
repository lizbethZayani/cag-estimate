"""Each worker agent: partial update only, no state mutation, own tools only."""

import copy

from cag_estimate.graph.schemas import (
    ClassifiedComponent,
    ClassifiedComponents,
    ExtractedRequirements,
)
from cag_estimate.multiagent.agents import Agents, finalize
from cag_estimate.multiagent.privilege import ToolBox
from cag_estimate.multiagent.state import MultiAgentState
from tests.graph_fakes import TRANSCRIPT, ScriptedLlm, failing_auth_retriever
from tests.multiagent_fakes import COMPONENTS, RecordingToolBox, estimate_output


def _agents(llm: ScriptedLlm, toolbox: ToolBox) -> Agents:
    return Agents(llm, toolbox)


async def _matches() -> list[dict]:
    agents = _agents(ScriptedLlm(), RecordingToolBox())
    update = await agents.budget_searcher({"components": COMPONENTS})
    return update["budget_matches"]


async def test_extractor_returns_requirements_and_components_without_tools() -> None:
    llm = ScriptedLlm(
        ExtractedRequirements(requirements=["Cart", "Login"]),
        ClassifiedComponents(components=[ClassifiedComponent(name="Cart", category="backend")]),
    )
    toolbox = RecordingToolBox()
    state: MultiAgentState = {"transcript": TRANSCRIPT}
    before = copy.deepcopy(state)

    update = await _agents(llm, toolbox).requirements_extractor(state)

    assert update["requirements"] == ["Cart", "Login"]
    assert update["components"] == [{"name": "Cart", "category": "backend"}]
    assert [entry["agent"] for entry in update["agent_log"]] == ["requirements_extractor"]
    assert toolbox.calls == []
    assert state == before


async def test_searcher_uses_only_its_tool_and_returns_matches() -> None:
    toolbox = RecordingToolBox()
    state: MultiAgentState = {"components": COMPONENTS}
    before = copy.deepcopy(state)

    update = await _agents(ScriptedLlm(), toolbox).budget_searcher(state)

    assert {match["reference_budget_id"] for match in update["budget_matches"]} == {
        "B1",
        "B2",
        "B3",
    }
    assert set(toolbox.calls) == {("budget_searcher", "search_budgets")}
    assert update["agent_log"][0]["agent"] == "budget_searcher"
    assert "errors" not in update
    assert state == before


async def test_searcher_fails_soft_without_leaking_the_error() -> None:
    agents = _agents(ScriptedLlm(), ToolBox(failing_auth_retriever()))

    update = await agents.budget_searcher({"components": COMPONENTS})

    assert update["errors"] == ["search failed for component: Auth"]
    assert {match["component"] for match in update["budget_matches"]} == {"Cart"}
    assert "hunter2" not in str(update)


async def test_generator_uses_calculate_estimate_then_the_llm() -> None:
    toolbox = RecordingToolBox()
    state: MultiAgentState = {"components": COMPONENTS, "budget_matches": await _matches()}
    before = copy.deepcopy(state)

    update = await _agents(ScriptedLlm(estimate_output()), toolbox).estimate_generator(state)

    assert update["estimate"]["total_hours"] == 218.5
    assert toolbox.calls == [("estimate_generator", "calculate_estimate")]
    assert update["agent_log"][0]["agent"] == "estimate_generator"
    assert state == before


async def test_validator_corrects_hours_and_reports_issues() -> None:
    toolbox = RecordingToolBox()
    estimate = estimate_output(auth_hours=50.0).model_dump()
    state: MultiAgentState = {
        "components": COMPONENTS,
        "budget_matches": await _matches(),
        "estimate": estimate,
    }
    before = copy.deepcopy(state)

    update = await _agents(ScriptedLlm(), toolbox).coherence_validator(state)

    assert toolbox.calls == [("coherence_validator", "validate_estimate")]
    assert update["estimate"]["total_hours"] == 218.5
    assert any("corrected" in error for error in update["errors"])
    assert set(update["validation"]) == {"issues", "signals"}
    assert 0.0 <= update["confidence"] <= 1.0
    assert update["agent_log"][0]["agent"] == "coherence_validator"
    assert state == before


async def test_finalize_marks_a_clean_estimate_validated() -> None:
    estimate = estimate_output().model_dump()

    assert (await finalize({"estimate": estimate, "errors": []}))["status"] == "validated"


async def test_finalize_marks_errors_or_missing_estimate_needs_review() -> None:
    estimate = estimate_output().model_dump()

    assert (await finalize({"estimate": estimate, "errors": ["x"]}))["status"] == "needs_review"
    assert (await finalize({}))["status"] == "needs_review"


async def test_finalize_maps_a_human_decision_to_its_status() -> None:
    estimate = estimate_output().model_dump()
    expected = {
        "approve": "human_approved",
        "adjust": "human_adjusted",
        "reject": "human_rejected",
    }
    for action, status in expected.items():
        state = {"estimate": estimate, "errors": ["x"], "human_decision": {"action": action}}
        assert (await finalize(state))["status"] == status
