"""Offline tests for the agent loop dependency builder."""

from cag_estimate import dependencies
from cag_estimate.agent.loop import AgentLoop
from cag_estimate.config import Settings


def _patch_settings(monkeypatch, **overrides) -> Settings:
    settings = Settings(anthropic_api_key="test", **overrides)
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    return settings


def test_build_agent_loop_needs_a_retriever(monkeypatch):
    _patch_settings(monkeypatch, openai_api_key="sk-test")
    monkeypatch.setattr(dependencies, "get_semantic_retriever", lambda: None)

    assert dependencies.build_agent_loop() is None


def test_build_agent_loop_needs_an_openai_key(monkeypatch):
    _patch_settings(monkeypatch, openai_api_key=None)
    monkeypatch.setattr(dependencies, "get_semantic_retriever", lambda: object())

    assert dependencies.build_agent_loop() is None


def test_build_agent_loop_takes_the_agent_settings(monkeypatch):
    _patch_settings(
        monkeypatch,
        openai_api_key="sk-test",
        agent_model="gpt-test",
        agent_max_iterations=4,
        agent_max_output_tokens=321,
        agent_reasoning_effort="low",
    )
    monkeypatch.setattr(dependencies, "get_semantic_retriever", lambda: object())

    loop = dependencies.build_agent_loop()

    assert isinstance(loop, AgentLoop)
    assert loop._model == "gpt-test"
    assert loop._max_iterations == 4
    assert loop._max_output_tokens == 321
    assert loop._reasoning_effort == "low"
    assert loop._instructions


def test_build_agent_loop_accepts_a_model_override(monkeypatch):
    _patch_settings(monkeypatch, openai_api_key="sk-test", agent_model="gpt-5")
    monkeypatch.setattr(dependencies, "get_semantic_retriever", lambda: object())

    loop = dependencies.build_agent_loop("gpt-5-mini")

    assert loop is not None
    assert loop._model == "gpt-5-mini"


def test_get_agent_loop_is_cached(monkeypatch):
    dependencies.get_agent_loop.cache_clear()
    _patch_settings(monkeypatch, openai_api_key="sk-test")
    monkeypatch.setattr(dependencies, "get_semantic_retriever", lambda: object())
    try:
        first = dependencies.get_agent_loop()
        assert first is not None
        assert first is dependencies.get_agent_loop()
    finally:
        dependencies.get_agent_loop.cache_clear()
