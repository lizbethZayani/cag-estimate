"""Tests for the versioned agent system prompt."""

import pytest

from cag_estimate.prompts.loader import AGENT_PROMPT_VERSION, render_agent_prompt


def test_prompt_version_is_v1() -> None:
    assert AGENT_PROMPT_VERSION == "v1"


def test_prompt_renders_non_empty_text() -> None:
    assert render_agent_prompt().strip()


@pytest.mark.parametrize(
    "rule",
    [
        "search_budgets",
        "calculate_estimate",
        "English",
        "ONCE PER COMPONENT",
        "never the whole transcript",
        "rephrased",
        "reference_amounts",
        "Never invent",
        "unbudgeted",
        "assumptions",
        "reference_budget_ids",
        "confidence",
        "retry once",
        "Do not ask the user",
        "filters null",
        "explicitly names a sector or complexity",
        "returns no items",
        "do not repeat a search",
        "only AFTER `calculate_estimate` has been called",
        "never be costed at zero",
    ],
)
def test_prompt_states_the_key_rules(rule: str) -> None:
    assert rule in render_agent_prompt()


def test_unknown_version_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown agent_estimation prompt version"):
        render_agent_prompt(version="v99")
