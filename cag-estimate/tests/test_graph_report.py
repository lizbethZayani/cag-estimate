"""Tests for the plain-text report of a graph run."""

from cag_estimate.graph.report import render_graph_report
from cag_estimate.graph.state import EstimationState


def _state(**overrides) -> EstimationState:
    state: EstimationState = {
        "estimation_id": "abc123",
        "status": "validated",
        "requirements": ["Online store", "Card checkout"],
        "components": [{"name": "Cart", "category": "backend"}],
        "budget_matches": [
            {"component": "Cart", "reference_budget_id": "BUD-1", "hours": 40.0, "distance": 0.25}
        ],
        "estimate": {
            "lines": [
                {
                    "component": "Cart",
                    "category": "backend",
                    "estimated_hours": 46.0,
                    "reference_budget_ids": ["BUD-1", "BUD-2"],
                    "rationale": "Median of two budgets.",
                }
            ],
            "total_hours": 46.0,
            "confidence": "high",
            "assumptions": ["Payments via Stripe"],
        },
        "errors": ["one problem"],
    }
    state.update(overrides)
    return state


def test_full_state_renders_every_section_in_order():
    report = render_graph_report(_state())

    assert report == (
        "estimation_id: abc123\n"
        "status: validated\n"
        "\n"
        "REQUIREMENTS\n"
        "- Online store\n"
        "- Card checkout\n"
        "\n"
        "COMPONENTS\n"
        "- Cart [backend]\n"
        "\n"
        "BUDGET MATCHES (1 matches total)\n"
        "- Cart: 40h (ref BUD-1, distance 0.25)\n"
        "\n"
        "ESTIMATE\n"
        "- Cart [backend]: 46h (BUD-1, BUD-2) - Median of two budgets.\n"
        "TOTAL: 46h (confidence high)\n"
        "\n"
        "ASSUMPTIONS\n"
        "- Payments via Stripe\n"
        "\n"
        "ERRORS\n"
        "- one problem\n"
    )


def test_missing_estimate_prints_none():
    report = render_graph_report(_state(estimate=None))

    assert "ESTIMATE\n(none)" in report
    assert "TOTAL" not in report
    assert "ASSUMPTIONS" not in report


def test_missing_status_defaults_to_needs_review():
    state = _state()
    del state["status"]

    assert "status: needs_review" in render_graph_report(state)


def test_empty_assumptions_and_errors_are_omitted():
    state = _state(errors=[])
    state["estimate"]["assumptions"] = []

    report = render_graph_report(state)

    assert "ASSUMPTIONS" not in report
    assert "ERRORS" not in report


def test_free_text_whitespace_is_collapsed():
    state = _state(requirements=["Line one\n  line   two"])
    state["estimate"]["lines"][0]["rationale"] = "a\n\nb\t c"

    report = render_graph_report(state)

    assert "- Line one line two" in report
    assert "- a b c" in report.replace("(BUD-1, BUD-2) - ", "- ")


def test_missing_distance_prints_na_and_no_ref_ids_print_none():
    state = _state()
    state["budget_matches"][0]["distance"] = None
    state["estimate"]["lines"][0]["reference_budget_ids"] = []

    report = render_graph_report(state)

    assert "distance n/a)" in report
    assert "46h (none) - " in report


def test_a_nearly_empty_state_does_not_crash():
    report = render_graph_report({"estimation_id": "x"})

    assert report.startswith("estimation_id: x\nstatus: needs_review\n")
    assert "BUDGET MATCHES (0 matches total)" in report
    assert "ESTIMATE\n(none)" in report
