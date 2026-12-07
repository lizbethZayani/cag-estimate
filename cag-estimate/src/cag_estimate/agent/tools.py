"""Tools of the estimation agent: strict schemas, the deterministic estimate and the dispatcher.

Observations are plain JSON-serialisable dicts. A failing tool never raises out of the
dispatcher: the model gets a short generic error it can react to, never raw exception text.
Query text and result contents are never logged, only counts.
"""

import math
import re
import statistics
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import structlog

from cag_estimate.embedding_pipeline.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)

log = structlog.get_logger()

SEARCH_TOP_K = 5
CONTINGENCY_FACTOR = 0.15
_PREVIEW_CHARS = 300
_COMPONENT_LINE = re.compile(r"^Component:\s*(.+)$", re.MULTILINE)
ALLOWED_SECTORS = ("ecommerce", "finance", "healthcare", "industrial")
ALLOWED_COMPLEXITIES = ("low", "medium", "high")
FILTERS_EMPTY_NOTE = "No item matched the filters; retry with filters set to null."
_FILTER_VALUES = {"client_sector": ALLOWED_SECTORS, "complexity": ALLOWED_COMPLEXITIES}


def _enum_or_null(values: tuple[str, ...]) -> dict[str, Any]:
    return {"type": ["string", "null"], "enum": [*values, None]}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_budgets",
        "description": (
            "Search the historical budget corpus for items similar to ONE component or "
            "requirement. Call it once per component, never with the whole transcript. "
            "Write the query in ENGLISH (the corpus is English), even if the transcript is "
            "in another language. Each result has budget_id, component, estimated_hours "
            "(the hours that past project spent), content_preview and, when available, "
            "distance (lower is closer; a large distance means the item may be irrelevant, "
            "so ignore it). Pass the estimated_hours of the relevant items to "
            "calculate_estimate as reference_amounts. The filters are OPTIONAL and must be "
            "null by default: set client_sector or complexity only when the transcript "
            "explicitly states that sector or complexity. client_sector is one of "
            "ecommerce, finance, healthcare, industrial; complexity is one of low, medium, "
            "high. A filter that matches nothing empties the result. If the list is empty, "
            "retry with the filters null and/or rephrase the query (synonyms, a more "
            "generic component name); never invent numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "English description of one component."},
                "filters": {
                    "type": ["object", "null"],
                    "properties": {
                        "client_sector": _enum_or_null(ALLOWED_SECTORS),
                        "complexity": _enum_or_null(ALLOWED_COMPLEXITIES),
                    },
                    "required": ["client_sector", "complexity"],
                    "additionalProperties": False,
                },
            },
            "required": ["query", "filters"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "calculate_estimate",
        "description": (
            "Compute the cost of the project deterministically, without an LLM: per component "
            "the median of its reference_amounts plus a flat 15% contingency, and the total. "
            "Pass the estimated_hours values returned by search_budgets as reference_amounts. "
            "A component with an empty reference_amounts is costed 0 and flagged "
            "unbudgeted: true; search again for it instead of reporting it as zero."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "components": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "reference_amounts": {"type": "array", "items": {"type": "number"}},
                        },
                        "required": ["name", "reference_amounts"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["components"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class InvalidArgumentsError(ValueError):
    """The model sent arguments that do not match the tool schema."""


class Retriever(Protocol):
    async def search(self, request: SearchRequest) -> SearchResponse: ...


# --- calculate_estimate --------------------------------------------------------------------


def calculate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Median of the references plus the flat contingency, per component and in total."""
    components = args.get("components")
    if not isinstance(components, list):
        raise InvalidArgumentsError("components must be a list")
    lines = [_estimate_component(component) for component in components]
    total = round(sum(line["estimated_hours"] for line in lines), 1)
    return {"components": lines, "total_hours": total, "summary": _estimate_summary(lines, total)}


def _estimate_component(component: Any) -> dict[str, Any]:
    if not isinstance(component, dict):
        raise InvalidArgumentsError("each component must be an object")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise InvalidArgumentsError("component name must be a non-empty string")
    amounts = _reference_amounts(component.get("reference_amounts"))
    hours = 0.0
    if amounts:
        hours = round(statistics.median(amounts) * (1 + CONTINGENCY_FACTOR), 1)
    return {
        "name": name,
        "reference_count": len(amounts),
        "estimated_hours": hours,
        "unbudgeted": not amounts,
    }


def _reference_amounts(raw: Any) -> list[float]:
    if not isinstance(raw, list):
        raise InvalidArgumentsError("reference_amounts must be a list")
    for amount in raw:
        is_number = isinstance(amount, int | float) and not isinstance(amount, bool)
        if not is_number or not math.isfinite(amount) or amount < 0:
            raise InvalidArgumentsError("reference_amounts must be non-negative finite numbers")
    return [float(amount) for amount in raw]


def _estimate_summary(lines: list[dict[str, Any]], total: float) -> str:
    unbudgeted = [line["name"] for line in lines if line["unbudgeted"]]
    summary = f"{len(lines)} components, total {total}h"
    if unbudgeted:
        summary += f"; unbudgeted: {', '.join(unbudgeted)}"
    return summary


# --- search_budgets ------------------------------------------------------------------------


class SearchBudgetsTool:
    """Wraps the existing retriever (hybrid, no rerank) and shapes hits for the model."""

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever

    async def search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgumentsError("query must be a non-empty string")
        filters = _parse_filters(args.get("filters"))
        request = SearchRequest(query=query, k=SEARCH_TOP_K, search_mode="hybrid", rerank=False)
        response = await self._retriever.search(request)
        items = [
            item
            for hit in response.results
            if _matches(hit, filters) and (item := _to_item(hit)) is not None
        ]
        log.info("agent_search_budgets", hits=len(response.results), returned=len(items))
        observation: dict[str, Any] = {"items": items}
        if filters and not items and response.results:
            observation["note"] = FILTERS_EMPTY_NOTE
        return observation


def _parse_filters(raw: Any) -> dict[str, str]:
    """Keep only the filters the model set to an allowed value; anything else is no filter."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise InvalidArgumentsError("filters must be an object or null")
    return {
        field: value
        for field, allowed in _FILTER_VALUES.items()
        if isinstance(value := raw.get(field), str) and value in allowed
    }


def _matches(hit: SearchResultItem, filters: dict[str, str]) -> bool:
    return all(hit.metadata.get(key) == value for key, value in filters.items())


def _to_item(hit: SearchResultItem) -> dict[str, Any] | None:
    hours = hit.metadata.get("estimated_hours")
    if isinstance(hours, bool) or not isinstance(hours, int | float):
        return None
    item: dict[str, Any] = {
        "budget_id": hit.metadata.get("budget_id"),
        "component": _component_name(hit),
        "estimated_hours": float(hours),
        "content_preview": hit.content[:_PREVIEW_CHARS],
    }
    if hit.distance is not None:
        item["distance"] = hit.distance
    return item


def _component_name(hit: SearchResultItem) -> str | None:
    match = _COMPONENT_LINE.search(hit.content)
    if match:
        return match.group(1).strip()
    return hit.metadata.get("component_id")


# --- dispatcher ----------------------------------------------------------------------------


class AgentTools:
    """Routes a tool call by name and always answers with an observation, never an exception."""

    def __init__(self, retriever: Retriever) -> None:
        self._search = SearchBudgetsTool(retriever)
        self._handlers: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = {
            "search_budgets": self._run_search,
            "calculate_estimate": self._run_estimate,
        }

    async def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            log.warning("agent_tool_unknown", tool=name)
            return {"error": f"Unknown tool: {name}"}
        try:
            return await handler(arguments)
        except InvalidArgumentsError:
            log.warning("agent_tool_invalid_arguments", tool=name)
            return {"error": f"Invalid arguments for {name}"}
        except Exception as exc:  # noqa: BLE001 - the model gets a generic observation
            log.error("agent_tool_failed", tool=name, error_type=type(exc).__name__)
            return {"error": f"Tool {name} failed ({type(exc).__name__})"}

    async def _run_search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return await self._search.search(arguments)

    async def _run_estimate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return calculate_estimate(arguments)


def summarize_observation(observation: dict[str, Any]) -> str:
    """One short line describing an observation, for the readable trace."""
    if "error" in observation:
        return f"error: {observation['error']}"
    if "items" in observation:
        return _summarize_items(observation["items"], observation.get("note"))
    return str(observation.get("summary", ""))


def _summarize_items(items: list[dict[str, Any]], note: str | None) -> str:
    if not items:
        return "0 items (no match for the filters; retry without filters)" if note else "0 items"
    listed = ", ".join(f"{item['budget_id']} ({item['estimated_hours']}h)" for item in items)
    return f"{len(items)} items: {listed}"
