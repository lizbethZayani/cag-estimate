"""Tests for the agent trace and report rendering."""

from cag_estimate.agent.trace import AgentResult, AgentTrace, TraceAction, TraceStep
from cag_estimate.agent.trace_render import render_report, render_trace
from cag_estimate.schemas.agent_estimate import AgentComponentEstimate, AgentEstimate


def _step(
    index: int,
    reasoning: str = "thinking",
    actions: list[TraceAction] | None = None,
    observations: list[str] | None = None,
) -> TraceStep:
    return TraceStep(index, reasoning, actions or [], observations or [])


def _search(query: str = "cart", filters: object = None) -> TraceAction:
    return TraceAction("search_budgets", {"query": query, "filters": filters})


def _result(name: str = "Cart", hours: float = 10.0, ids: list[str] | None = None) -> AgentResult:
    component = AgentComponentEstimate(
        name=name,
        estimated_hours=hours,
        reference_budget_ids=["B-1"] if ids is None else ids,
        rationale="because",
    )
    estimate = AgentEstimate(
        components=[component],
        total_hours=hours,
        assumptions=["Stable scope"],
        confidence="medium",
    )
    return AgentResult(estimate, AgentTrace([_step(1)]))


def test_step_has_reasoning_action_and_observation_lines() -> None:
    trace = AgentTrace([_step(1, "plan", [_search()], ["3 results"])])

    assert render_trace(trace).splitlines() == [
        "STEP 1",
        "reasoning: plan",
        'action: search_budgets(query="cart", filters=null)',
        "observation: 3 results",
    ]


def test_steps_are_separated_by_a_blank_line() -> None:
    trace = AgentTrace([_step(1, "a"), _step(2, "b")])

    assert render_trace(trace).split("\n\n") == ["STEP 1\nreasoning: a", "STEP 2\nreasoning: b"]


def test_final_answer_step_keeps_reasoning_only() -> None:
    lines = render_trace(AgentTrace([_step(3, "done")])).splitlines()

    assert lines == ["STEP 3", "reasoning: done"]


def test_parallel_actions_line_up_with_observations() -> None:
    step = _step(1, "go", [_search("a"), _search("b")], ["first", "second"])

    lines = render_trace(AgentTrace([step])).splitlines()

    assert lines[2:] == [
        'action: search_budgets(query="a", filters=null)',
        'action: search_budgets(query="b", filters=null)',
        "observation: first",
        "observation: second",
    ]


def test_long_argument_values_are_truncated_with_an_ellipsis() -> None:
    step = _step(1, "go", [_search("x" * 500)], ["ok"])

    action = render_trace(AgentTrace([step])).splitlines()[2]

    assert 'query="' + "x" * 199 + "..., filters=null)" in action
    assert "x" * 200 not in action


def test_multiline_reasoning_is_collapsed_to_one_line() -> None:
    trace = AgentTrace([_step(1, "first\n\n  second \t third\n")])

    assert render_trace(trace).splitlines()[1] == "reasoning: first second third"


def test_empty_reasoning_renders_a_placeholder() -> None:
    trace = AgentTrace([_step(1, "  \n ")])

    assert render_trace(trace).splitlines()[1] == "reasoning: (no reasoning summary returned)"


def test_non_ascii_arguments_are_not_escaped() -> None:
    step = _step(1, "go", [_search("carrito de compras")], ["ok"])

    assert 'query="carrito de compras"' in render_trace(AgentTrace([step]))


def test_report_has_header_estimate_table_and_trace_fence() -> None:
    report = render_report(_result())

    assert report.startswith("# Agent run\n")
    assert "## Estimate" in report
    assert "| Component | Hours | Budgets used |" in report
    assert "| Cart | 10.0 | B-1 |" in report
    assert "**Total hours:** 10.0" in report
    assert "**Confidence:** medium" in report
    assert "- Stable scope" in report
    assert "## Trace\n\n```text\nSTEP 1\nreasoning: thinking\n```" in report


def test_report_marks_components_without_budgets() -> None:
    report = render_report(_result(ids=[]))

    assert "| Cart | 10.0 | none |" in report


def test_report_escapes_pipes_in_table_cells() -> None:
    report = render_report(_result(name="Auth | SSO"))

    assert "| Auth \\| SSO | 10.0 | B-1 |" in report
