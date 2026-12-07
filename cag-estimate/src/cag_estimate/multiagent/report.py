"""Plain-text report of a multi-agent run, finished or paused (every unit is hours).

The transcript is never printed. The shared line helpers come from the S13 graph report.
"""

from typing import Any

from cag_estimate.graph.report import (
    NONE_MARK,
    _bullets,
    _estimate_section,
    _one_line,
    _optional_section,
)
from cag_estimate.multiagent.build import pending_review

AWAITING_REVIEW = "awaiting_human_review"


def _route_line(entry: dict[str, Any]) -> str:
    mark = " [overridden]" if entry.get("overridden") else ""
    return f"step {entry['step']} -> {entry['next']} ({_one_line(entry['reason'])}){mark}"


def _confidence_section(confidence: float | None) -> list[str]:
    return ["CONFIDENCE", NONE_MARK if confidence is None else f"{confidence:g}"]


def _review_block(payload: dict[str, Any]) -> list[str]:
    draft = _estimate_section(payload.get("estimate"))
    confidence = payload.get("confidence")
    return [
        "HUMAN REVIEW (waiting for a decision)",
        f"reasons: {', '.join(payload['reasons'])}",
        f"confidence: {NONE_MARK if confidence is None else f'{confidence:g}'}",
        "draft estimate:",
        *draft[1:],
    ]


def _decision_block(decision: dict[str, Any], reasons: list[str]) -> list[str]:
    adjustments = [
        f"- {_one_line(item['component'])}: {item['estimated_hours']:g}h"
        for item in decision.get("adjustments", [])
    ]
    lines = ["HUMAN DECISION", f"action: {decision['action']}"]
    if reasons:
        lines.append(f"reasons: {', '.join(reasons)}")
    if decision.get("note"):
        lines.append(f"note: {_one_line(decision['note'])}")
    return [*lines, *adjustments]


def _human_section(result: dict[str, Any], payload: dict[str, Any] | None) -> list[str]:
    if payload:
        return _review_block(payload)
    decision = result.get("human_decision")
    return _decision_block(decision, result.get("review_reasons", [])) if decision else []


def _agent_log(result: dict[str, Any]) -> list[str]:
    entries = [f"{e['agent']}: {_one_line(e['summary'])}" for e in result.get("agent_log", [])]
    return ["AGENT LOG", *_bullets(entries)]


def render_multiagent_report(result: dict[str, Any]) -> str:
    """Render a run result as text; tolerant of missing optional keys."""
    payload = pending_review(result)
    status = AWAITING_REVIEW if payload else result.get("status") or "needs_review"
    components = [f"{_one_line(c['name'])} [{c['category']}]" for c in result.get("components", [])]
    routes = [_route_line(entry) for entry in result.get("route_log", [])]
    sections = [
        [f"estimation_id: {result['estimation_id']}", f"status: {status}"],
        ["ROUTING", *(routes or [NONE_MARK])],
        ["REQUIREMENTS", *_bullets(result.get("requirements", []))],
        ["COMPONENTS", *_bullets(components)],
        [] if payload else _estimate_section(result.get("estimate")),
        _confidence_section(result.get("confidence")),
        _human_section(result, payload),
        _agent_log(result),
        _optional_section("ERRORS", result.get("errors", [])),
    ]
    return "\n\n".join("\n".join(section) for section in sections if section) + "\n"
