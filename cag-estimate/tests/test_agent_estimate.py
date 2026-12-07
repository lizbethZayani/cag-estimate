import pytest
from pydantic import ValidationError

from cag_estimate.schemas.agent_estimate import AgentComponentEstimate, AgentEstimate


def _component(name: str = "Login", hours: float = 10.0) -> dict:
    return {
        "name": name,
        "estimated_hours": hours,
        "reference_budget_ids": ["BUD-1"],
        "rationale": "Median of two references plus contingency.",
    }


def _estimate(components: list[dict], total: float) -> dict:
    return {
        "components": components,
        "total_hours": total,
        "assumptions": ["Standard complexity"],
        "confidence": "medium",
    }


def test_valid_estimate_is_accepted() -> None:
    estimate = AgentEstimate.model_validate(
        _estimate([_component("A", 10.0), _component("B", 5.5)], 15.5)
    )

    assert estimate.total_hours == 15.5
    assert isinstance(estimate.components[0], AgentComponentEstimate)


def test_total_within_tolerance_is_accepted() -> None:
    AgentEstimate.model_validate(_estimate([_component("A", 10.04)], 10.0))


def test_total_mismatch_is_rejected_with_a_rule_message_only() -> None:
    with pytest.raises(ValidationError) as excinfo:
        AgentEstimate.model_validate(_estimate([_component("A", 10.0)], 99.0))

    message = excinfo.value.errors()[0]["msg"]
    assert "total_hours" in message
    assert "99" not in message


def test_negative_hours_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentComponentEstimate.model_validate(_component(hours=-1.0))


def test_empty_components_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentEstimate.model_validate(_estimate([], 0.0))


def test_extra_field_is_forbidden() -> None:
    payload = _component()
    payload["surprise"] = 1

    with pytest.raises(ValidationError):
        AgentComponentEstimate.model_validate(payload)


def test_invalid_confidence_is_rejected() -> None:
    payload = _estimate([_component("A", 10.0)], 10.0)
    payload["confidence"] = "insufficient"

    with pytest.raises(ValidationError):
        AgentEstimate.model_validate(payload)
