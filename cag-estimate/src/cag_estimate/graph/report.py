"""Plain-text report of a finished graph run (deterministic; every unit is hours)."""

from typing import Any

from cag_estimate.graph.state import EstimationState

NONE_MARK = "(none)"


def _one_line(text: Any) -> str:
    return " ".join(str(text).split())


def _hours(value: Any) -> str:
    return f"{float(value):g}h"


def _bullets(items: list[str]) -> list[str]:
    return [f"- {_one_line(item)}" for item in items] or [NONE_MARK]


def _match_line(match: dict[str, Any]) -> str:
    distance = match.get("distance")
    shown = "n/a" if distance is None else f"{distance:g}"
    return (
        f"- {_one_line(match['component'])}: {_hours(match['hours'])} "
        f"(ref {match['reference_budget_id']}, distance {shown})"
    )


def _estimate_line(line: dict[str, Any]) -> str:
    refs = ", ".join(line.get("reference_budget_ids") or []) or "none"
    return (
        f"- {_one_line(line['component'])} [{line['category']}]: "
        f"{_hours(line['estimated_hours'])} ({refs}) - {_one_line(line.get('rationale', ''))}"
    )


def _estimate_section(estimate: dict[str, Any] | None) -> list[str]:
    if not estimate:
        return ["ESTIMATE", NONE_MARK]
    lines = [_estimate_line(line) for line in estimate.get("lines", [])]
    total = f"TOTAL: {_hours(estimate['total_hours'])} (confidence {estimate['confidence']})"
    return ["ESTIMATE", *lines, total]


def _optional_section(title: str, items: list[str]) -> list[str]:
    return [title, *_bullets(items)] if items else []


def render_graph_report(state: EstimationState) -> str:
    """Render the final state as text; tolerant of missing optional keys."""
    estimate = state.get("estimate")
    matches = state.get("budget_matches", [])
    components = [f"{_one_line(c['name'])} [{c['category']}]" for c in state.get("components", [])]
    sections = [
        [
            f"estimation_id: {state['estimation_id']}",
            f"status: {state.get('status') or 'needs_review'}",
        ],
        ["REQUIREMENTS", *_bullets(state.get("requirements", []))],
        ["COMPONENTS", *_bullets(components)],
        [
            f"BUDGET MATCHES ({len(matches)} matches total)",
            *([_match_line(m) for m in matches] or [NONE_MARK]),
        ],
        _estimate_section(estimate),
        _optional_section("ASSUMPTIONS", (estimate or {}).get("assumptions", [])),
        _optional_section("ERRORS", state.get("errors", [])),
    ]
    return "\n\n".join("\n".join(section) for section in sections if section) + "\n"
