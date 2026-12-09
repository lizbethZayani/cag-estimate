"""The five nodes of the estimation graph.

Each node is an async method returning only a partial state update; it never mutates the
state it receives. Retrieval and LLM failures never log transcripts, queries or contents.
"""

import re
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from cag_estimate.agent.tools import Retriever, SearchBudgetsTool, calculate_estimate
from cag_estimate.graph.llm import StructuredLlm
from cag_estimate.graph.observability import node_span
from cag_estimate.graph.schemas import ClassifiedComponents, ExtractedRequirements, GraphEstimate
from cag_estimate.graph.state import BudgetMatch, Component, EstimationState
from cag_estimate.prompts.loader import (
    render_graph_classify_prompt,
    render_graph_estimate_prompt,
    render_graph_extract_prompt,
)

log = structlog.get_logger()

HOURS_TOLERANCE = 0.1
MISSING_PREFIX = "component missing from the estimate"
UNKNOWN_PREFIX = "unknown component in the estimate"
_CATEGORY_SUFFIX = re.compile(r"^(?P<name>.*\S)\s*\((?P<category>[^()]+)\)$")
STATUS_VALIDATED = "validated"
STATUS_NEEDS_REVIEW = "needs_review"


class EstimationNodes:
    """The graph's nodes with their dependencies injected (LLM and retriever)."""

    def __init__(self, llm: StructuredLlm, retriever: Retriever) -> None:
        self._llm = llm
        self._search = SearchBudgetsTool(retriever)

    async def extract_requirements(self, state: EstimationState) -> dict[str, Any]:
        with node_span("extract_requirements"):
            system, user = render_graph_extract_prompt(state["transcript"])
            extracted = await self._llm.parse(system, user, ExtractedRequirements)
            return {"requirements": extracted.requirements}

    async def classify_components(self, state: EstimationState) -> dict[str, Any]:
        with node_span("classify_components"):
            system, user = render_graph_classify_prompt(state["requirements"])
            classified = await self._llm.parse(system, user, ClassifiedComponents)
            return {"components": [item.model_dump() for item in classified.components]}

    async def search_budgets(self, state: EstimationState) -> dict[str, Any]:
        with node_span("search_budgets"):
            matches, errors = await search_components(state["components"], self._search.search)
            update: dict[str, Any] = {"budget_matches": matches}
            if errors:
                update["errors"] = errors
            return update

    async def generate_estimate(self, state: EstimationState) -> dict[str, Any]:
        with node_span("generate_estimate"):
            components = state["components"]
            matches = state.get("budget_matches", [])
            reference = reference_lines(components, matches)
            system, user = render_graph_estimate_prompt(components, matches, reference)
            estimate = await self._llm.parse(system, user, GraphEstimate)
            return {"estimate": estimate.model_dump()}

    async def validate_and_consolidate(self, state: EstimationState) -> dict[str, Any]:
        with node_span("validate_and_consolidate"):
            estimate = state.get("estimate")
            matches = state.get("budget_matches", [])
            reference = reference_lines(state["components"], matches)
            consolidated, new_errors = consolidate(
                estimate, reference, matches, state["components"]
            )
            all_errors = [*state.get("errors", []), *new_errors]
            return {
                "estimate": consolidated,
                "status": status_for(consolidated, all_errors),
                "errors": new_errors,
            }


SearchCall = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def search_components(
    components: list[Component], search: SearchCall
) -> tuple[list[BudgetMatch], list[str]]:
    """Search the reference budgets of every component; one failing search never stops it.

    ``search`` takes the ``search_budgets`` arguments. Failures log only the error type.
    """
    matches: list[BudgetMatch] = []
    errors: list[str] = []
    for component in components:
        query = f"{component['name']} ({component['category']})"
        try:
            observation = await search({"query": query, "filters": None})
        except Exception as exc:  # noqa: BLE001 - one failing search never stops the others
            log.warning("graph_search_failed", error_type=type(exc).__name__)
            errors.append(f"search failed for component: {component['name']}")
            continue
        matches.extend(_to_matches(component, observation))
    return matches, errors


def _to_matches(component: Component, observation: dict[str, Any]) -> list[BudgetMatch]:
    return [
        BudgetMatch(
            component=component["name"],
            reference_budget_id=item["budget_id"],
            hours=item["estimated_hours"],
            distance=item.get("distance"),
        )
        for item in observation["items"]
    ]


def reference_lines(
    components: list[Component], matches: list[BudgetMatch]
) -> list[dict[str, Any]]:
    """Deterministic per-component hours (median of the matches plus contingency)."""
    return calculate_estimate(reference_args(components, matches))["components"]


def reference_args(components: list[Component], matches: list[BudgetMatch]) -> dict[str, Any]:
    """The ``calculate_estimate`` arguments: the reference hours found per component."""
    amounts = {
        component["name"]: [m["hours"] for m in matches if m["component"] == component["name"]]
        for component in components
    }
    request = [{"name": name, "reference_amounts": hours} for name, hours in amounts.items()]
    return {"components": request}


def consolidate(
    estimate: dict | None,
    reference: list[dict[str, Any]],
    matches: list[BudgetMatch],
    components: list[Component],
) -> tuple[dict | None, list[str]]:
    lines = (estimate or {}).get("lines") or []
    if not lines:
        return estimate, ["the estimate has no lines"]
    by_name = {line["name"]: line for line in reference}
    categories = {component["name"]: component["category"] for component in components}
    lines = [_canonical_line(line, categories) for line in lines]
    allowed_ids = _allowed_ids(matches)
    errors = _coverage_errors(lines, by_name)
    kept: list[dict[str, Any]] = []
    for line in lines:
        expected = by_name.get(line["component"])
        if expected is None:
            continue
        errors.extend(_drift_errors(line, expected))
        kept.append(_consolidated_line(line, expected, allowed_ids.get(line["component"], [])))
    total = round(sum(line["estimated_hours"] for line in kept), 1)
    return {**estimate, "lines": kept, "total_hours": total}, errors


def _canonical_line(line: dict[str, Any], categories: dict[str, str]) -> dict[str, Any]:
    """Drop a trailing ``(<category>)`` the model appended to the component name."""
    found = _CATEGORY_SUFFIX.match(line["component"])
    if found is None or found["name"] not in categories:
        return line
    known = {str(line.get("category", "")).lower(), categories[found["name"]].lower()}
    if found["category"].strip().lower() not in known:
        return line
    return {**line, "component": found["name"]}


def _allowed_ids(matches: list[BudgetMatch]) -> dict[str, list[str]]:
    allowed: dict[str, list[str]] = {}
    for match in matches:
        allowed.setdefault(match["component"], []).append(match["reference_budget_id"])
    return allowed


def _coverage_errors(lines: list[dict[str, Any]], by_name: dict[str, dict[str, Any]]) -> list[str]:
    estimated = {line["component"] for line in lines}
    errors = [f"{MISSING_PREFIX}: {name}" for name in by_name if name not in estimated]
    errors += [f"{UNKNOWN_PREFIX}: {name}" for name in estimated - by_name.keys()]
    errors += [
        f"no reference budget for component: {name}"
        for name, line in by_name.items()
        if line["unbudgeted"]
    ]
    return errors


def _drift_errors(line: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    if abs(line["estimated_hours"] - expected["estimated_hours"]) <= HOURS_TOLERANCE:
        return []
    message = (
        f"hours for component {line['component']} corrected from "
        f"{line['estimated_hours']} to {expected['estimated_hours']}"
    )
    return [message]


def _consolidated_line(
    line: dict[str, Any], expected: dict[str, Any], allowed_ids: list[str]
) -> dict[str, Any]:
    return {
        **line,
        "estimated_hours": expected["estimated_hours"],
        "reference_budget_ids": [i for i in line["reference_budget_ids"] if i in allowed_ids],
    }


def status_for(estimate: dict | None, errors: list[str]) -> str:
    lines = (estimate or {}).get("lines") or []
    total = (estimate or {}).get("total_hours") or 0
    if errors or not lines or total <= 0:
        return STATUS_NEEDS_REVIEW
    return STATUS_VALIDATED
