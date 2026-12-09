"""The supervisor prompt templates."""

import pytest

from cag_estimate.prompts.loader import render_supervisor_prompt

SUMMARY = {"has_requirements": True, "component_count": 2, "steps": 3, "max_steps": 8}


def test_system_prompt_states_roles_and_gate_rule() -> None:
    system, _ = render_supervisor_prompt(SUMMARY)

    for agent in (
        "requirements_extractor",
        "budget_searcher",
        "estimate_generator",
        "coherence_validator",
        "human_review_gate",
    ):
        assert agent in system
    assert "human_review_gate only after validation" in system.lower()
    assert "guards" in system.lower()


def test_user_prompt_carries_the_summary() -> None:
    _, user = render_supervisor_prompt(SUMMARY)

    assert '"component_count": 2' in user
    assert '"max_steps": 8' in user


def test_unknown_version_raises() -> None:
    with pytest.raises(ValueError):
        render_supervisor_prompt(SUMMARY, version="v99")
