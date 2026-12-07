import pytest
from pydantic import ValidationError

from cag_estimate.graph.schemas import (
    ClassifiedComponent,
    ClassifiedComponents,
    ExtractedRequirements,
    GraphEstimate,
    GraphEstimateLine,
)


def _line(hours: float = 10.0, name: str = "auth") -> dict:
    return {
        "component": name,
        "category": "backend",
        "estimated_hours": hours,
        "reference_budget_ids": ["b-1"],
        "rationale": "similar past work",
    }


def _estimate(**overrides) -> dict:
    data = {
        "lines": [_line(10.0, "auth"), _line(5.5, "billing")],
        "total_hours": 15.5,
        "confidence": "medium",
        "assumptions": [],
    }
    return data | overrides


def test_extracted_requirements_valid() -> None:
    assert ExtractedRequirements(requirements=["a"]).requirements == ["a"]


@pytest.mark.parametrize("value", [[], [""], ["ok", ""]])
def test_extracted_requirements_rejects_empty(value) -> None:
    with pytest.raises(ValidationError):
        ExtractedRequirements(requirements=value)


def test_classified_components_valid() -> None:
    result = ClassifiedComponents(components=[ClassifiedComponent(name="API", category="backend")])

    assert result.components[0].category == "backend"


def test_classified_components_rejects_empty_list() -> None:
    with pytest.raises(ValidationError):
        ClassifiedComponents(components=[])


def test_classified_components_rejects_duplicate_names_case_insensitively() -> None:
    with pytest.raises(ValidationError):
        ClassifiedComponents(
            components=[
                ClassifiedComponent(name="API", category="backend"),
                ClassifiedComponent(name="api", category="data"),
            ]
        )


def test_classified_component_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        ClassifiedComponent(name="API", category="quantum")


def test_extra_fields_are_forbidden() -> None:
    with pytest.raises(ValidationError):
        ClassifiedComponent(name="API", category="backend", extra="x")


def test_graph_estimate_valid() -> None:
    estimate = GraphEstimate(**_estimate())

    assert estimate.total_hours == 15.5
    assert isinstance(estimate.lines[0], GraphEstimateLine)


def test_graph_estimate_rejects_empty_lines() -> None:
    with pytest.raises(ValidationError):
        GraphEstimate(**_estimate(lines=[], total_hours=0.0))


def test_graph_estimate_rejects_total_mismatch_without_echoing_values() -> None:
    with pytest.raises(ValidationError) as exc_info:
        GraphEstimate(**_estimate(total_hours=99.0))

    assert "total_hours must equal" in str(exc_info.value)
    assert "99.0" not in exc_info.value.errors()[0]["msg"]


def test_graph_estimate_accepts_total_within_tolerance() -> None:
    assert GraphEstimate(**_estimate(total_hours=15.55)).total_hours == 15.55


def test_graph_estimate_rejects_negative_hours() -> None:
    with pytest.raises(ValidationError):
        GraphEstimate(**_estimate(lines=[_line(-1.0)], total_hours=-1.0))
