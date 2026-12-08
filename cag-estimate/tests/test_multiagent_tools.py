"""validate_estimate: recomputed total, issues, deterministic confidence and review signals."""

import copy
from typing import Any

from cag_estimate.multiagent.tools import validate_estimate

COMPONENTS = [
    {"name": "Cart", "category": "backend"},
    {"name": "Auth", "category": "backend"},
]


def _match(
    component: str, budget_id: str, hours: float, distance: float | None = 0.1
) -> dict[str, Any]:
    return {
        "component": component,
        "reference_budget_id": budget_id,
        "hours": hours,
        "distance": distance,
    }


def _line(component: str, hours: float, ids: list[str]) -> dict[str, Any]:
    return {
        "component": component,
        "category": "backend",
        "estimated_hours": hours,
        "reference_budget_ids": ids,
        "rationale": "because",
    }


def _args(
    cart_hours: float = 126.5,
    auth_hours: float = 92.0,
    matches: list[dict[str, Any]] | None = None,
    components: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Cart is median(100, 120) * 1.15 = 126.5; Auth is median(80, 80) * 1.15 = 92.0."""
    default = [
        _match("Cart", "B1", 100.0),
        _match("Cart", "B2", 120.0),
        _match("Auth", "B3", 80.0),
        _match("Auth", "B4", 80.0),
    ]
    lines = [_line("Cart", cart_hours, ["B1", "B2"]), _line("Auth", auth_hours, ["B3", "B4"])]
    return {
        "estimate": {"lines": lines, "total_hours": cart_hours + auth_hours, "assumptions": []},
        "components": components or COMPONENTS,
        "budget_matches": default if matches is None else matches,
    }


def test_consistent_estimate_has_full_confidence_and_no_flags() -> None:
    result = validate_estimate(_args())
    assert result["issues"] == []
    assert result["confidence"] == 1.0
    assert result["signals"] == {
        "outside_historical_range": False,
        "no_precedent": False,
        "weak_precedent": [],
    }
    assert result["estimate"]["total_hours"] == 218.5


def test_drifted_hours_are_corrected_and_cost_confidence() -> None:
    result = validate_estimate(_args(auth_hours=500.0))
    lines = {line["component"]: line for line in result["estimate"]["lines"]}
    assert lines["Auth"]["estimated_hours"] == 92.0
    assert result["estimate"]["total_hours"] == 218.5
    assert any("corrected" in issue for issue in result["issues"])
    assert result["confidence"] == 0.9


def test_unbudgeted_component_lowers_confidence_by_point_three() -> None:
    matches = [_match("Cart", "B1", 100.0), _match("Cart", "B2", 120.0)]
    result = validate_estimate(_args(auth_hours=0.0, matches=matches))
    assert any("no reference budget" in issue for issue in result["issues"])
    assert result["confidence"] == 0.7


def test_sparse_matches_subtract_point_two() -> None:
    matches = [_match("Cart", "B1", 100.0), _match("Auth", "B3", 80.0)]
    result = validate_estimate(_args(cart_hours=115.0, auth_hours=92.0, matches=matches))
    assert result["confidence"] == 0.8


def test_no_precedent_when_half_the_components_are_unbudgeted() -> None:
    matches = [_match("Cart", "B1", 100.0), _match("Cart", "B2", 120.0)]
    result = validate_estimate(_args(auth_hours=0.0, matches=matches))
    assert result["signals"]["no_precedent"] is True


def test_confidence_never_drops_below_zero() -> None:
    four = [{"name": name, "category": "backend"} for name in ("Cart", "Auth", "Chat", "Pay")]
    result = validate_estimate(_args(matches=[], components=four))
    assert result["confidence"] == 0.0
    assert result["signals"]["no_precedent"] is True


def test_submitted_total_above_the_scaled_range_is_flagged() -> None:
    # references: Cart 100..120 + Auth 80..80 -> sums 180..200 -> scaled range 120..300
    result = validate_estimate(_args(auth_hours=500.0))
    assert result["signals"]["outside_historical_range"] is True


def test_submitted_total_below_the_scaled_range_is_flagged() -> None:
    result = validate_estimate(_args(cart_hours=10.0, auth_hours=10.0))
    assert result["signals"]["outside_historical_range"] is True


def test_no_range_flag_without_any_reference() -> None:
    result = validate_estimate(_args(matches=[]))
    assert result["signals"]["outside_historical_range"] is False


def test_empty_estimate_reports_issue_and_zero_confidence() -> None:
    args = _args()
    args["estimate"] = None
    result = validate_estimate(args)
    assert result["issues"] == ["the estimate has no lines"]
    assert result["confidence"] == 0.0


def test_inputs_are_not_mutated() -> None:
    args = _args(auth_hours=500.0)
    snapshot = copy.deepcopy(args)
    validate_estimate(args)
    assert args == snapshot


def test_coverage_issues_cost_two_tenths_each() -> None:
    args = _args()
    args["estimate"]["lines"][0]["component"] = "Ghost"
    result = validate_estimate(args)
    # missing Cart + unknown Ghost = 2 coverage issues; Auth line still kept
    assert result["confidence"] == 0.6


def test_estimate_without_kept_lines_has_zero_confidence() -> None:
    args = _args()
    for line in args["estimate"]["lines"]:
        line["component"] = f"{line['component']} (legacy)"
    result = validate_estimate(args)
    assert result["estimate"]["lines"] == []
    assert result["confidence"] == 0.0


def test_suffixed_names_do_not_count_as_coverage_issues() -> None:
    args = _args()
    for line in args["estimate"]["lines"]:
        line["component"] = f"{line['component']} (backend)"
    assert validate_estimate(args)["confidence"] == 1.0


def _distant(cart: float | None, auth: float | None) -> list[dict[str, Any]]:
    """Same hours as the default matches; the best distance of each component is given."""
    return [
        _match("Cart", "B1", 100.0, cart),
        _match("Cart", "B2", 120.0, 0.9 if cart is not None else None),
        _match("Auth", "B3", 80.0, auth),
        _match("Auth", "B4", 80.0, 0.9 if auth is not None else None),
    ]


def test_a_weak_best_match_lowers_confidence_and_is_signalled() -> None:
    result = validate_estimate(_args(matches=_distant(0.70, 0.60)))
    assert result["confidence"] == 0.75
    assert result["signals"]["weak_precedent"] == ["Cart"]
    assert result["issues"] == []


def test_a_best_match_within_the_threshold_is_not_weak() -> None:
    result = validate_estimate(_args(matches=_distant(0.65, 0.60)))
    assert result["confidence"] == 1.0
    assert result["signals"]["weak_precedent"] == []


def test_two_weak_components_halve_a_perfect_estimate() -> None:
    result = validate_estimate(_args(matches=_distant(0.70, 0.62 + 0.1)))
    assert result["confidence"] == 0.5
    assert result["signals"]["weak_precedent"] == ["Auth", "Cart"]


def test_missing_distances_are_not_weak() -> None:
    result = validate_estimate(_args(matches=_distant(None, None)))
    assert result["confidence"] == 1.0
    assert result["signals"]["weak_precedent"] == []


def test_the_best_distance_decides_not_the_worst() -> None:
    matches = [_match("Cart", "B1", 100.0, 0.5), _match("Cart", "B2", 120.0, 0.9)]
    matches += [_match("Auth", "B3", 80.0), _match("Auth", "B4", 80.0)]
    assert validate_estimate(_args(matches=matches))["signals"]["weak_precedent"] == []


def test_an_unbudgeted_component_is_not_also_weak() -> None:
    matches = [_match("Cart", "B1", 100.0), _match("Cart", "B2", 120.0)]
    result = validate_estimate(_args(auth_hours=0.0, matches=matches))
    assert result["confidence"] == 0.7
    assert result["signals"]["weak_precedent"] == []
