"""Human-readable rendering of an agent trace and of the full run report."""

import json
from typing import Any

from cag_estimate.agent.trace import AgentResult, AgentTrace, TraceAction, TraceStep
from cag_estimate.schemas.agent_estimate import AgentComponentEstimate

MAX_VALUE_CHARS = 200
NO_REASONING = "(no reasoning summary returned)"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _truncate(text: str) -> str:
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "..."


def _render_value(value: Any) -> str:
    return _truncate(json.dumps(value, ensure_ascii=False, default=str))


def _render_action(action: TraceAction) -> str:
    arguments = ", ".join(
        f"{key}={_render_value(value)}" for key, value in action.arguments.items()
    )
    return f"action: {action.tool}({arguments})"


def _render_step(step: TraceStep) -> str:
    lines = [f"STEP {step.index}", f"reasoning: {_one_line(step.reasoning) or NO_REASONING}"]
    lines += [_render_action(action) for action in step.actions]
    lines += [f"observation: {_one_line(observation)}" for observation in step.observations]
    return "\n".join(lines)


def render_trace(trace: AgentTrace) -> str:
    """Render each step as STEP / reasoning / action / observation lines, blank-line separated."""
    return "\n\n".join(_render_step(step) for step in trace.steps)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _component_row(component: AgentComponentEstimate) -> str:
    budgets = ", ".join(component.reference_budget_ids) or "none"
    return f"| {_cell(component.name)} | {component.estimated_hours} | {_cell(budgets)} |"


def _render_estimate(result: AgentResult) -> str:
    estimate = result.estimate
    table = [
        "| Component | Hours | Budgets used |",
        "| --- | --- | --- |",
        *(_component_row(component) for component in estimate.components),
    ]
    assumptions = [f"- {assumption}" for assumption in estimate.assumptions] or ["- none"]
    return "\n".join(
        [
            *table,
            "",
            f"**Total hours:** {estimate.total_hours}",
            f"**Confidence:** {estimate.confidence}",
            "",
            "**Assumptions:**",
            *assumptions,
        ]
    )


def render_report(result: AgentResult) -> str:
    """Render a Markdown report: the estimate table and the fenced step-by-step trace."""
    return (
        "# Agent run\n\n"
        f"## Estimate\n\n{_render_estimate(result)}\n\n"
        f"## Trace\n\n```text\n{render_trace(result.trace)}\n```\n"
    )
