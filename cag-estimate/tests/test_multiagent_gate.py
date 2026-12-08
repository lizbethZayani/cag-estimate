"""The human review gate: reasons, the persisted pause and the resumable decisions."""

import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from cag_estimate.multiagent.build import (
    pending_review,
    resume_multiagent,
    review_state,
    run_multiagent,
)
from cag_estimate.multiagent.gate import review_reasons
from cag_estimate.multiagent.schemas import HoursAdjustment, HumanDecision
from cag_estimate.multiagent.tools import validate_estimate
from tests.graph_fakes import TRANSCRIPT
from tests.multiagent_fakes import ALWAYS_REVIEW, ORDER, graph_for

CALM = {"validation": {"signals": {}}, "confidence": 0.9}


def _decision(action: str, *adjustments: HoursAdjustment, note: str | None = None):
    return HumanDecision(action=action, adjustments=list(adjustments), note=note)


async def _paused(estimation_id: str, saver: MemorySaver | None = None):
    graph = graph_for(*ORDER, threshold=ALWAYS_REVIEW, checkpointer=saver)
    result = await run_multiagent(graph, TRANSCRIPT, estimation_id)
    return graph, result


def test_a_confident_calm_state_has_no_reasons() -> None:
    assert review_reasons(CALM, 0.6) == []


def test_each_signal_maps_to_a_stable_reason_code() -> None:
    low = {**CALM, "confidence": 0.59}
    assert review_reasons(low, 0.6) == ["low_confidence"]
    assert review_reasons({**CALM, "confidence": None}, 0.6) == ["low_confidence"]
    assert review_reasons({**CALM, "confidence": 0.6}, 0.6) == []
    signals = {"outside_historical_range": True}
    assert review_reasons({**CALM, "validation": {"signals": signals}}, 0.6) == [
        "outside_historical_range"
    ]
    signals = {"no_precedent": True}
    assert review_reasons({**CALM, "validation": {"signals": signals}}, 0.6) == ["no_precedent"]


def test_weak_precedent_is_a_reason_only_when_components_are_listed() -> None:
    weak = {**CALM, "validation": {"signals": {"weak_precedent": ["Cart"]}}}
    assert review_reasons(weak, 0.6) == ["weak_precedent"]
    empty = {**CALM, "validation": {"signals": {"weak_precedent": []}}}
    assert review_reasons(empty, 0.6) == []


def test_two_weak_components_make_the_gate_pause_with_both_reasons() -> None:
    components = [{"name": "Cart", "category": "backend"}, {"name": "Auth", "category": "backend"}]
    matches = [
        {"component": c, "reference_budget_id": f"B{i}{c}", "hours": 100.0, "distance": 0.7}
        for c in ("Cart", "Auth")
        for i in (1, 2)
    ]
    lines = [
        {
            "component": c,
            "category": "backend",
            "estimated_hours": 115.0,
            "reference_budget_ids": [],
        }
        for c in ("Cart", "Auth")
    ]
    estimate = {"lines": lines, "total_hours": 230.0}
    result = validate_estimate(
        {"estimate": estimate, "components": components, "budget_matches": matches}
    )
    state = {"validation": result, "confidence": result["confidence"]}
    assert result["confidence"] == 0.5
    assert review_reasons(state, 0.6) == ["low_confidence", "weak_precedent"]


def test_reasons_combine_in_a_fixed_order() -> None:
    signals = {"outside_historical_range": True, "no_precedent": True}
    state = {"validation": {"signals": signals}, "confidence": 0.1}

    assert review_reasons(state, 0.6) == [
        "low_confidence",
        "outside_historical_range",
        "no_precedent",
    ]
    assert review_reasons({"confidence": 0.1}, 0.6) == ["low_confidence"]


def test_a_decision_must_match_its_action() -> None:
    line = HoursAdjustment(component="Auth", estimated_hours=10)
    with pytest.raises(ValidationError, match="adjust action requires"):
        _decision("adjust")
    with pytest.raises(ValidationError, match="only the adjust action"):
        _decision("approve", line)
    with pytest.raises(ValidationError):
        HumanDecision.model_validate({"action": "approve", "bogus": 1})
    with pytest.raises(ValidationError):
        HoursAdjustment(component="Auth", estimated_hours=-1)
    with pytest.raises(ValidationError):
        _decision("approve", note="x" * 501)


async def test_a_confident_run_does_not_pause() -> None:
    graph = graph_for(*ORDER)

    result = await run_multiagent(graph, TRANSCRIPT, "gate-1")

    assert "__interrupt__" not in result
    assert pending_review(result) is None
    assert result["status"] == "validated"
    assert result["review_reasons"] == []
    assert result.get("human_decision") is None
    assert await review_state(graph, "gate-1") == "finished"


async def test_a_low_confidence_run_pauses_with_the_review_payload() -> None:
    graph, result = await _paused("gate-2")

    payload = pending_review(result)

    assert payload is not None
    assert payload["reason"] == "low_confidence"
    assert payload["reasons"] == ["low_confidence"]
    assert payload["estimation_id"] == "gate-2"
    assert payload["estimate"]["total_hours"] == 218.5
    assert payload["confidence"] == result["confidence"]
    assert "status" not in result
    assert await review_state(graph, "gate-2") == "paused"


async def test_the_paused_state_is_persisted_in_the_checkpoint() -> None:
    graph, _ = await _paused("gate-3")

    snapshot = await graph.aget_state({"configurable": {"thread_id": "gate-3"}})

    assert snapshot.next == ("human_review_gate",)
    assert snapshot.values["estimate"]["total_hours"] == 218.5
    assert snapshot.values.get("status") is None


async def test_approve_keeps_the_estimate_and_sets_human_approved() -> None:
    graph, _ = await _paused("gate-4")

    result = await resume_multiagent(graph, "gate-4", _decision("approve", note="ok"))

    assert result["status"] == "human_approved"
    assert result["estimate"]["total_hours"] == 218.5
    assert result["human_decision"]["action"] == "approve"
    assert result["human_decision"]["note"] == "ok"
    assert result["review_reasons"] == ["low_confidence"]
    assert result["agent_log"][-1] == {
        "agent": "human_review_gate",
        "summary": "approve after 1 reasons",
    }
    assert await review_state(graph, "gate-4") == "finished"


async def test_adjust_overrides_the_lines_and_recomputes_the_total() -> None:
    graph, _ = await _paused("gate-5")
    adjustment = HoursAdjustment(component="Auth", estimated_hours=100.04)

    result = await resume_multiagent(graph, "gate-5", _decision("adjust", adjustment))

    hours = {line["component"]: line["estimated_hours"] for line in result["estimate"]["lines"]}
    assert hours == {"Cart": 126.5, "Auth": 100.04}
    assert result["estimate"]["total_hours"] == 226.5
    assert result["status"] == "human_adjusted"


async def test_adjusting_an_unknown_component_is_recorded_not_applied() -> None:
    graph, _ = await _paused("gate-6")
    adjustment = HoursAdjustment(component="Ghost", estimated_hours=5)

    result = await resume_multiagent(graph, "gate-6", _decision("adjust", adjustment))

    assert result["estimate"]["total_hours"] == 218.5
    assert "adjustment for unknown component: Ghost" in result["errors"]
    assert result["status"] == "human_adjusted"


async def test_reject_keeps_the_estimate_and_sets_human_rejected() -> None:
    graph, _ = await _paused("gate-7")

    result = await resume_multiagent(graph, "gate-7", _decision("reject"))

    assert result["status"] == "human_rejected"
    assert result["estimate"]["total_hours"] == 218.5


async def test_an_invalid_decision_is_rejected_before_resuming() -> None:
    graph, _ = await _paused("gate-8")

    with pytest.raises(ValidationError):
        await resume_multiagent(graph, "gate-8", _decision("adjust"))

    assert await review_state(graph, "gate-8") == "paused"


async def test_a_second_graph_sharing_the_checkpointer_resumes_the_pause() -> None:
    saver = MemorySaver()
    await _paused("gate-9", saver)
    restarted = graph_for(*ORDER, threshold=ALWAYS_REVIEW, checkpointer=saver)

    assert await review_state(restarted, "gate-9") == "paused"
    result = await resume_multiagent(restarted, "gate-9", _decision("approve"))

    assert result["status"] == "human_approved"


async def test_review_state_tells_missing_from_finished() -> None:
    graph = graph_for(*ORDER)
    await run_multiagent(graph, TRANSCRIPT, "gate-10")

    assert await review_state(graph, "never-ran") == "missing"
    assert await review_state(graph, "gate-10") == "finished"


async def test_max_steps_still_reaches_the_gate_and_pauses() -> None:
    graph = graph_for("requirements_extractor", max_steps=1)

    result = await run_multiagent(graph, TRANSCRIPT, "gate-11")

    payload = pending_review(result)
    assert payload is not None
    assert payload["reasons"] == ["low_confidence"]
    assert payload["estimate"] is None
    assert "supervisor stopped: max steps reached" in result["errors"]
