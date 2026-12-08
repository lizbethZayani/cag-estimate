"""The ``validate_estimate`` tool: a pure check over the S13 consolidation logic."""

from typing import Any

from cag_estimate.graph.nodes import (
    HOURS_TOLERANCE,
    MISSING_PREFIX,
    UNKNOWN_PREFIX,
    consolidate,
    reference_lines,
)
from cag_estimate.graph.state import BudgetMatch, Component

RANGE_SCALE = 1.5
MIN_AVG_MATCHES = 2
UNBUDGETED_PENALTY = 0.3
CORRECTION_PENALTY = 0.1
SPARSE_PENALTY = 0.2
COVERAGE_PENALTY = 0.2
WEAK_PENALTY = 0.25
# Best-match distance above which a component's precedent counts as weak. Calibrated on 13
# observations (8 edge-case and 5 normal components): a heuristic, not a calibrated probability.
WEAK_PRECEDENT_DISTANCE = 0.65


def validate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Recompute the estimate and score it; never mutates its inputs.

    ``args`` carries ``estimate``, ``components`` and ``budget_matches``. Returns the
    consolidated ``estimate`` (hours corrected, total recomputed), the ``issues`` found, a
    ``confidence`` in [0, 1] and the review ``signals``.

    Confidence is deterministic: start at 1.0, subtract 0.3 per unbudgeted component, 0.1
    per hours correction, 0.2 per coverage issue (component missing from or unknown to the
    estimate) and 0.2 when the budgeted components average fewer than 2 matches; 0.25
    per weak component (see below); floor at 0.0. An estimate whose consolidated form has no lines or a total <= 0 scores 0.0.

    A component is weak when its best (minimum) match distance is above
    ``WEAK_PRECEDENT_DISTANCE`` (0.65); missing distances are ignored. Retrieval always
    returns matches, so distance is the only hint that they are irrelevant. The threshold is
    a heuristic fitted to a handful of runs, not a calibrated probability. Weak components
    only affect the confidence and ``signals``; they are never added to ``issues``.

    Signals: ``weak_precedent`` is the sorted list of weak component names.
    ``no_precedent`` is true when at least half of the components are unbudgeted.
    ``outside_historical_range`` is true when the total the model submitted falls outside
    [sum of the per-component minimum reference hours / 1.5, sum of the maximums * 1.5].
    """
    estimate = args.get("estimate")
    components: list[Component] = args["components"]
    matches: list[BudgetMatch] = args.get("budget_matches", [])
    reference = reference_lines(components, matches)
    consolidated, issues = consolidate(estimate, reference, matches, components)
    unbudgeted = sum(1 for line in reference if line["unbudgeted"])
    signals = {
        "outside_historical_range": _outside_range(estimate, components, matches),
        "no_precedent": bool(components) and unbudgeted * 2 >= len(components),
        "weak_precedent": _weak_components(components, matches),
    }
    weak = len(signals["weak_precedent"])
    confidence = _confidence(estimate, consolidated, issues, unbudgeted, components, matches, weak)
    return {
        "estimate": consolidated,
        "issues": issues,
        "confidence": confidence,
        "signals": signals,
    }


def _confidence(
    estimate: dict | None,
    consolidated: dict | None,
    issues: list[str],
    unbudgeted: int,
    components: list[Component],
    matches: list[BudgetMatch],
    weak: int,
) -> float:
    kept = (consolidated or {}).get("lines") or []
    if not kept or (consolidated or {}).get("total_hours", 0) <= 0:
        return 0.0
    score = 1.0 - UNBUDGETED_PENALTY * unbudgeted
    score -= CORRECTION_PENALTY * _corrections(estimate, consolidated)
    score -= COVERAGE_PENALTY * sum(_is_coverage_issue(issue) for issue in issues)
    score -= WEAK_PENALTY * weak
    budgeted = len(components) - unbudgeted
    if len(matches) < MIN_AVG_MATCHES * budgeted or budgeted == 0:
        score -= SPARSE_PENALTY
    return round(max(score, 0.0), 2)


def _is_coverage_issue(issue: str) -> bool:
    return issue.startswith((MISSING_PREFIX, UNKNOWN_PREFIX))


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


def _weak_components(components: list[Component], matches: list[BudgetMatch]) -> list[str]:
    best = {
        component["name"]: min(
            (
                m["distance"]
                for m in matches
                if m["component"] == component["name"] and m["distance"] is not None
            ),
            default=None,
        )
        for component in components
    }
    return sorted(
        name
        for name, distance in best.items()
        if distance is not None and distance > WEAK_PRECEDENT_DISTANCE
    )
