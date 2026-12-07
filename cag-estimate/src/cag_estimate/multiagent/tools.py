"""The ``validate_estimate`` tool: a pure check over the S13 consolidation logic."""

from typing import Any

from cag_estimate.graph.nodes import HOURS_TOLERANCE, consolidate, reference_lines
from cag_estimate.graph.state import BudgetMatch, Component

RANGE_SCALE = 1.5
MIN_AVG_MATCHES = 2
UNBUDGETED_PENALTY = 0.3
CORRECTION_PENALTY = 0.1
SPARSE_PENALTY = 0.2


def validate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Recompute the estimate and score it; never mutates its inputs.

    ``args`` carries ``estimate``, ``components`` and ``budget_matches``. Returns the
    consolidated ``estimate`` (hours corrected, total recomputed), the ``issues`` found, a
    ``confidence`` in [0, 1] and the review ``signals``.

    Confidence is deterministic: start at 1.0, subtract 0.3 per unbudgeted component, 0.1
    per hours correction and 0.2 when the budgeted components average fewer than 2 matches;
    floor at 0.0. An estimate with no lines scores 0.0.

    Signals: ``no_precedent`` is true when at least half of the components are unbudgeted.
    ``outside_historical_range`` is true when the total the model submitted falls outside
    [sum of the per-component minimum reference hours / 1.5, sum of the maximums * 1.5].
    """
    estimate = args.get("estimate")
    components: list[Component] = args["components"]
    matches: list[BudgetMatch] = args.get("budget_matches", [])
    reference = reference_lines(components, matches)
    consolidated, issues = consolidate(estimate, reference, matches)
    unbudgeted = sum(1 for line in reference if line["unbudgeted"])
    signals = {
        "outside_historical_range": _outside_range(estimate, components, matches),
        "no_precedent": bool(components) and unbudgeted * 2 >= len(components),
    }
    confidence = _confidence(estimate, consolidated, unbudgeted, len(components), matches)
    return {
        "estimate": consolidated,
        "issues": issues,
        "confidence": confidence,
        "signals": signals,
    }


def _confidence(
    estimate: dict | None,
    consolidated: dict | None,
    unbudgeted: int,
    component_count: int,
    matches: list[BudgetMatch],
) -> float:
    if not (estimate or {}).get("lines"):
        return 0.0
    score = 1.0 - UNBUDGETED_PENALTY * unbudgeted
    score -= CORRECTION_PENALTY * _corrections(estimate, consolidated)
    budgeted = component_count - unbudgeted
    if len(matches) < MIN_AVG_MATCHES * budgeted or budgeted == 0:
        score -= SPARSE_PENALTY
    return round(max(score, 0.0), 2)


def _corrections(estimate: dict | None, consolidated: dict | None) -> int:
    fixed = {line["component"]: line["estimated_hours"] for line in (consolidated or {})["lines"]}
    return sum(
        1
        for line in (estimate or {})["lines"]
        if line["component"] in fixed
        and abs(line["estimated_hours"] - fixed[line["component"]]) > HOURS_TOLERANCE
    )


def _outside_range(
    estimate: dict | None, components: list[Component], matches: list[BudgetMatch]
) -> bool:
    per_component = [
        [m["hours"] for m in matches if m["component"] == component["name"]]
        for component in components
    ]
    hours = [amounts for amounts in per_component if amounts]
    if not hours or not (estimate or {}).get("lines"):
        return False
    low = sum(min(amounts) for amounts in hours) / RANGE_SCALE
    high = sum(max(amounts) for amounts in hours) * RANGE_SCALE
    return not low <= (estimate or {}).get("total_hours", 0) <= high
