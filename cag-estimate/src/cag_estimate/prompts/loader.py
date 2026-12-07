"""Jinja2 loader for versioned prompt templates.

On-disk layout: ``prompts/<use_case>/<version>/<role>.j2``. Switching to a new
prompt version is a string change at the call site (``version="v2"``).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from cag_estimate.context.examples import ESTIMATION_EXAMPLES
from cag_estimate.graph.schemas import ClassifiedComponent
from cag_estimate.schemas.acb import CriticFeedback
from cag_estimate.schemas.estimation import (
    COMPLEXITY_HOURS,
    MAX_HOURLY_RATE,
    MAX_TASKS,
    MIN_HOURLY_RATE,
    MIN_TASKS,
    EstimationRequest,
)
from cag_estimate.schemas.session import ProjectMetadata

RAG_ESTIMATION_PROMPT_VERSION = "v1"
AGENT_PROMPT_VERSION = "v1"
GRAPH_PROMPT_VERSION = "v1"
MULTIAGENT_PROMPT_VERSION = "v1"
_GRAPH_CATEGORIES = get_args(ClassifiedComponent.model_fields["category"].annotation)

OutputFormat = Literal["json", "markdown"]
_OUTPUT_FORMATS = get_args(OutputFormat)
_BASE_DIR = Path(__file__).resolve().parent


def _to_pretty_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


_env = Environment(
    loader=FileSystemLoader(_BASE_DIR),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
    keep_trailing_newline=True,
)
_env.filters["pretty_json"] = _to_pretty_json


def _render(use_case: str, role: str, version: str, context: dict[str, Any]) -> str:
    try:
        template = _env.get_template(f"{use_case}/{version}/{role}.j2")
    except TemplateNotFound as error:
        raise ValueError(f"Unknown {use_case} prompt version: {version!r}") from error
    return template.render(**context)


def _context(
    output_format: str, project_metadata: ProjectMetadata | None, tier: str | None
) -> dict[str, Any]:
    """Template variables shared by the system and user prompts."""
    if output_format not in _OUTPUT_FORMATS:
        raise ValueError(f"Unknown output_format: {output_format!r}")
    return {
        "output_format": output_format,
        "project_metadata": project_metadata,
        "tier": tier,
        "examples": ESTIMATION_EXAMPLES,
        "complexity_hours": COMPLEXITY_HOURS,
        "min_tasks": MIN_TASKS,
        "max_tasks": MAX_TASKS,
        "min_rate": MIN_HOURLY_RATE,
        "max_rate": MAX_HOURLY_RATE,
    }


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
    output_format: OutputFormat = "json",
    project_metadata: ProjectMetadata | None = None,
    tier: str | None = None,
    critic_feedback: CriticFeedback | None = None,
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts for the estimation use case.

    Args:
        request: The estimation request (description and hourly rate).
        version: Prompt template version directory, e.g. ``"v1"``.
        output_format: ``"json"`` for structured output, ``"markdown"`` for
            the human-readable streamed response.
        project_metadata: Facts known from earlier turns of a session. ``None``
            or empty metadata renders no ``<project_metadata>`` block at all,
            so non-session output is byte-identical to the pre-session prompt.
        tier: Audience tier name (a ``Tier`` is a ``str``). Only ``v2`` uses it; ``None``
            renders the balanced audience, and ``v1`` ignores it.
        critic_feedback: The latest review of a previous draft. Only ``v2`` uses
            it, to add a ``<critic_feedback>`` block; ``None`` renders nothing.

    Raises:
        ValueError: If the version or the output format is unknown.
    """
    context = {
        **_context(output_format, project_metadata, tier),
        "description": request.transcription,
        "hourly_rate": request.hourly_rate,
        "critic_feedback": critic_feedback,
    }
    return (
        _render("estimation", "system", version, context),
        _render("estimation", "user", version, context),
    )


def render_rag_estimation_prompt(
    query: str,
    context_block: str,
    feedback: str | None = None,
    version: str = RAG_ESTIMATION_PROMPT_VERSION,
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts of the cited RAG estimate.

    Args:
        query: The project description to estimate.
        context_block: The ``<sources>`` block built from the retrieved chunks.
        feedback: Why the previous answer was rejected; ``None`` renders no feedback section.
        version: Prompt template version directory, e.g. ``"v1"``.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"query": query, "context_block": context_block, "feedback": feedback}
    return (
        _render("rag_estimation", "system", version, context),
        _render("rag_estimation", "user", version, context),
    )


def render_agent_prompt(version: str = AGENT_PROMPT_VERSION) -> str:
    """Render the system prompt (``instructions``) of the tool-calling estimation agent.

    Raises:
        ValueError: If the version is unknown.
    """
    return _render("agent_estimation", "system", version, {})


def render_graph_extract_prompt(
    transcript: str, version: str = GRAPH_PROMPT_VERSION
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts that extract requirements from a transcript.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"transcript": transcript}
    return (
        _render("graph_estimation", "extract_requirements_system", version, context),
        _render("graph_estimation", "extract_requirements_user", version, context),
    )


def render_graph_classify_prompt(
    requirements: list[str], version: str = GRAPH_PROMPT_VERSION
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts that group requirements into components.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"requirements": requirements, "categories": _GRAPH_CATEGORIES}
    return (
        _render("graph_estimation", "classify_components_system", version, context),
        _render("graph_estimation", "classify_components_user", version, context),
    )


def render_graph_estimate_prompt(
    components: list[Any],
    matches: list[Any],
    reference: list[Any],
    version: str = GRAPH_PROMPT_VERSION,
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts of the final estimate.

    Args:
        components: The classified components (``name``, ``category``).
        matches: The reference budget matches per component.
        reference: The deterministic per-component hours (``calculate_estimate`` lines).
        version: Prompt template version directory, e.g. ``"v1"``.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"components": components, "matches": matches, "reference": reference}
    return (
        _render("graph_estimation", "generate_estimate_system", version, context),
        _render("graph_estimation", "generate_estimate_user", version, context),
    )


def render_system_prompt(
    metadata: ProjectMetadata,
    version: str = "v1",
    output_format: OutputFormat = "json",
    tier: str | None = None,
) -> str:
    """Render only the system prompt from session metadata (no request needed).

    The system template uses no per-request data (the hourly rate travels in
    the user message), so this works as a ``SessionStore`` system-prompt
    provider. Empty metadata omits the ``<project_metadata>`` block.

    Raises:
        ValueError: If the version or the output format is unknown.
    """
    return _render("estimation", "system", version, _context(output_format, metadata, tier))


@dataclass(frozen=True)
class SummaryTurn:
    """One evicted turn for the summary prompt; ``digest=None`` marks a pinned constraint."""

    user: str
    digest: str | None


def render_summary_prompt(
    previous_summary: str | None,
    turns: list[SummaryTurn],
    max_chars: int,
    version: str = "v1",
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts that fold evicted turns into a summary.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"previous_summary": previous_summary, "turns": turns, "max_chars": max_chars}
    return (
        _render("conversation_summary", "system", version, context),
        _render("conversation_summary", "user", version, context),
    )


def render_critic_prompt(
    *,
    transcript: str,
    metadata: ProjectMetadata,
    tier: str,
    previous_digest: str | None,
    estimate_digest: str,
    version: str = "v1",
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts of the independent estimate auditor.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {
        "transcript": transcript,
        "metadata": metadata,
        "tier": tier,
        "previous_digest": previous_digest,
        "estimate_digest": estimate_digest,
    }
    return (
        _render("critic", "system", version, context),
        _render("critic", "user", version, context),
    )


def render_supervisor_prompt(
    summary: dict[str, Any], version: str = MULTIAGENT_PROMPT_VERSION
) -> tuple[str, str]:
    """Render the ``(system, user)`` prompts of the supervisor's routing decision.

    Args:
        summary: A compact, transcript-free view of the state (artifacts present, counts).
        version: Prompt template version directory, e.g. ``"v1"``.

    Raises:
        ValueError: If the version is unknown.
    """
    context = {"summary": summary}
    return (
        _render("multiagent", "supervisor_system", version, context),
        _render("multiagent", "supervisor_user", version, context),
    )
