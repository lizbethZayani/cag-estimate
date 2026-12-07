"""Tests for the versioned graph prompts (extract, classify, estimate)."""

import pytest

from cag_estimate.graph.schemas import ClassifiedComponent
from cag_estimate.prompts.loader import (
    GRAPH_PROMPT_VERSION,
    render_graph_classify_prompt,
    render_graph_estimate_prompt,
    render_graph_extract_prompt,
)

TRANSCRIPT = "Necesitamos una tienda online con carrito de compras."
COMPONENTS = [{"name": "Shopping cart", "category": "backend"}]
MATCHES = [
    {
        "component": "Shopping cart",
        "reference_budget_id": "BUD-1",
        "hours": 100.0,
        "distance": 0.1,
    }
]
REFERENCE = [
    {"name": "Shopping cart", "reference_count": 1, "estimated_hours": 115.0, "unbudgeted": False}
]


def _extract() -> tuple[str, str]:
    return render_graph_extract_prompt(TRANSCRIPT)


def _classify() -> tuple[str, str]:
    return render_graph_classify_prompt(["Online shopping cart"])


def _estimate() -> tuple[str, str]:
    return render_graph_estimate_prompt(COMPONENTS, MATCHES, REFERENCE)


def test_prompt_version_is_v1() -> None:
    assert GRAPH_PROMPT_VERSION == "v1"


@pytest.mark.parametrize("render", [_extract, _classify, _estimate])
def test_every_step_renders_a_system_and_a_user_prompt(render) -> None:
    system, user = render()

    assert system.strip()
    assert user.strip()


@pytest.mark.parametrize("render", [_extract, _classify, _estimate])
def test_every_step_requires_english_output(render) -> None:
    system, _ = render()

    assert "ENGLISH" in system


def test_extract_prompt_carries_the_transcript_and_the_rules() -> None:
    system, user = _extract()

    assert TRANSCRIPT in user
    assert "Spanish" in system
    assert "no duplicates" in system
    assert "Never invent" in system


def test_classify_prompt_lists_requirements_and_every_allowed_category() -> None:
    system, user = _classify()

    assert "Online shopping cart" in user
    assert "one component per distinct deliverable" in system
    allowed = ClassifiedComponent.model_fields["category"].annotation.__args__
    for category in allowed:
        assert category in system


def test_estimate_prompt_forbids_inventing_numbers_and_ids() -> None:
    system, user = _estimate()

    assert "ONLY the hours" in system
    assert "Never invent" in system
    assert "reference_budget_ids" in system
    assert "assumptions" in system
    assert "confidence" in system
    assert "low" in system
    assert "BUD-1" in user
    assert "115.0" in user


def test_unknown_version_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown graph_estimation prompt version"):
        render_graph_extract_prompt(TRANSCRIPT, version="v99")
    with pytest.raises(ValueError, match="Unknown graph_estimation prompt version"):
        render_graph_classify_prompt(["x"], version="v99")
    with pytest.raises(ValueError, match="Unknown graph_estimation prompt version"):
        render_graph_estimate_prompt(COMPONENTS, MATCHES, REFERENCE, version="v99")
