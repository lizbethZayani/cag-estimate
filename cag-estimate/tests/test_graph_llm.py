"""Tests for the graph's structured LLM wrapper, with a scripted fake client (no network)."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from cag_estimate.graph.errors import GraphError, GraphGenerationError, GraphOutputError
from cag_estimate.graph.llm import GraphLlm
from cag_estimate.graph.schemas import ExtractedRequirements

MODEL = "gpt-test"
MAX_TOKENS = 777
RAW_SECRET = "sk-very-secret raw provider text"


class FakeResponses:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(output_parsed=outcome)


class FakeClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.responses = FakeResponses(outcomes)


def _llm(*outcomes: Any) -> tuple[GraphLlm, FakeResponses]:
    client = FakeClient(list(outcomes))
    return GraphLlm(client, MODEL, MAX_TOKENS), client.responses


def _validation_error() -> ValidationError:
    try:
        ExtractedRequirements.model_validate({"requirements": []})
    except ValidationError as exc:
        return exc
    raise AssertionError("the payload should be invalid")


async def test_parse_returns_the_parsed_output() -> None:
    parsed = ExtractedRequirements(requirements=["Online checkout"])
    llm, _ = _llm(parsed)

    assert await llm.parse("sys", "usr", ExtractedRequirements) is parsed


async def test_parse_sends_model_format_tokens_and_both_messages() -> None:
    llm, responses = _llm(ExtractedRequirements(requirements=["Online checkout"]))

    await llm.parse("the system", "the user", ExtractedRequirements)

    (call,) = responses.calls
    assert call["model"] == MODEL
    assert call["max_output_tokens"] == MAX_TOKENS
    assert call["text_format"] is ExtractedRequirements
    assert call["input"] == [
        {"role": "system", "content": "the system"},
        {"role": "user", "content": "the user"},
    ]


async def test_validation_error_becomes_an_output_error_with_the_rules_only() -> None:
    error = _validation_error()
    llm, _ = _llm(error)

    with pytest.raises(GraphOutputError) as info:
        await llm.parse("sys", "usr", ExtractedRequirements)

    assert "at least 1 item" in str(info.value)
    assert info.value.__cause__ is error
    assert isinstance(info.value, GraphError)


async def test_provider_failure_becomes_a_generic_generation_error() -> None:
    error = RuntimeError(RAW_SECRET)
    llm, _ = _llm(error)

    with pytest.raises(GraphGenerationError) as info:
        await llm.parse("sys", "usr", ExtractedRequirements)

    assert str(info.value) == "the generation request failed"
    assert RAW_SECRET not in str(info.value)
    assert info.value.__cause__ is error
    assert isinstance(info.value, GraphError)


async def test_missing_parsed_output_is_a_generation_error() -> None:
    llm, _ = _llm(None)

    with pytest.raises(GraphGenerationError, match="no parsable"):
        await llm.parse("sys", "usr", ExtractedRequirements)
