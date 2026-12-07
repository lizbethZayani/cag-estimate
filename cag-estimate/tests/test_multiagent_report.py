"""The plain-text report of a multi-agent run (finished or paused for a human)."""

from types import SimpleNamespace

from cag_estimate.multiagent.build import resume_multiagent, run_multiagent
from cag_estimate.multiagent.report import render_multiagent_report
from cag_estimate.multiagent.schemas import HumanDecision
from tests.graph_fakes import TRANSCRIPT
from tests.multiagent_fakes import ALWAYS_REVIEW, ORDER, graph_for

ESTIMATE = {
    "lines": [
        {
            "component": "Cart",
            "category": "backend",
            "estimated_hours": 40.0,
            "reference_budget_ids": ["BUD-1"],
            "rationale": "r",
        }
    ],
    "total_hours": 40.0,
    "confidence": "high",
    "assumptions": [],
}


def _result(**extra) -> dict:
    return {
        "estimation_id": "e1",
        "status": "validated",
        "transcript": "SECRET-TRANSCRIPT-TEXT",
        "requirements": ["Online cart"],
        "components": [{"name": "Cart", "category": "backend"}],
        "estimate": ESTIMATE,
        "confidence": 0.82,
        "route_log": [
            {"step": 0, "next": "requirements_extractor", "reason": "start", "overridden": False},
            {"step": 1, "next": "budget_searcher", "reason": "skipped", "overridden": True},
        ],
        "agent_log": [{"agent": "requirements_extractor", "summary": "2 requirements"}],
        **extra,
    }


def _paused(**extra) -> dict:
    payload = {
        "reason": "low_confidence",
        "reasons": ["low_confidence", "no_precedent"],
        "estimate": ESTIMATE,
        "confidence": 0.4,
        "estimation_id": "e1",
    }
    return _result(__interrupt__=[SimpleNamespace(value=payload)], **extra)


def test_a_finished_run_has_every_section() -> None:
    report = render_multiagent_report(_result())

    assert "estimation_id: e1" in report
    assert "status: validated" in report
    for title in ("ROUTING", "REQUIREMENTS", "COMPONENTS", "ESTIMATE", "CONFIDENCE", "AGENT LOG"):
        assert f"\n{title}\n" in report
    assert "TOTAL: 40h (confidence high)" in report
    assert "0.82" in report
    assert "HUMAN REVIEW" not in report
    assert "ERRORS" not in report


def test_routing_lines_show_the_step_the_agent_the_reason_and_the_override() -> None:
    report = render_multiagent_report(_result())

    assert "step 0 -> requirements_extractor (start)\n" in report
    assert "step 1 -> budget_searcher (skipped) [overridden]" in report


def test_agent_log_and_errors_are_listed() -> None:
    report = render_multiagent_report(_result(errors=["bad hours"]))

    assert "- requirements_extractor: 2 requirements" in report
    assert "ERRORS\n- bad hours" in report


def test_a_paused_run_shows_the_human_review_block() -> None:
    report = render_multiagent_report(_paused())

    assert "status: awaiting_human_review" in report
    assert "HUMAN REVIEW (waiting for a decision)" in report
    assert "reasons: low_confidence, no_precedent" in report
    assert "confidence: 0.4" in report
    assert "Cart [backend]: 40h" in report
    assert "\nESTIMATE\n" not in report


def test_a_resolved_run_shows_the_human_decision() -> None:
    decision = {
        "action": "adjust",
        "adjustments": [{"component": "Cart", "estimated_hours": 50.0}],
        "note": "checked with the client",
    }
    report = render_multiagent_report(
        _result(status="human_adjusted", human_decision=decision, review_reasons=["low_confidence"])
    )

    assert "HUMAN DECISION" in report
    assert "action: adjust" in report
    assert "note: checked with the client" in report
    assert "- Cart: 50h" in report
    assert "reasons: low_confidence" in report
    assert "waiting" not in report


def test_a_missing_confidence_and_estimate_are_marked_none() -> None:
    report = render_multiagent_report({"estimation_id": "e2"})

    assert "status: needs_review" in report
    assert "(none)" in report


def test_the_transcript_never_appears() -> None:
    assert "SECRET-TRANSCRIPT-TEXT" not in render_multiagent_report(_paused())
    assert "SECRET-TRANSCRIPT-TEXT" not in render_multiagent_report(_result())


async def test_a_real_paused_run_and_its_resume_render() -> None:
    graph = graph_for(*ORDER, threshold=ALWAYS_REVIEW)

    paused = await run_multiagent(graph, TRANSCRIPT, "est-r")
    resumed = await resume_multiagent(graph, "est-r", HumanDecision(action="approve", note="ok"))

    assert "HUMAN REVIEW (waiting for a decision)" in render_multiagent_report(paused)
    final = render_multiagent_report(resumed)
    assert "status: human_approved" in final
    assert "action: approve" in final
