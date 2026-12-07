import pytest

from cag_estimate.config import Settings

ENV_NAMES = ("GENERATION_MODEL", "RAG_TOP_K", "GENERATION_MAX_OUTPUT_TOKENS")


@pytest.fixture(autouse=True)
def api_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_generation_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.generation_model == "gpt-4o-mini"
    assert settings.rag_top_k == 10
    assert settings.generation_max_output_tokens == 4000


def test_agent_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.agent_model == "gpt-5"
    assert settings.agent_reasoning_effort == "medium"
    assert settings.agent_max_iterations == 10
    assert settings.agent_max_output_tokens == 16000


def test_graph_defaults(monkeypatch) -> None:
    for name in ("GRAPH_MODEL", "GRAPH_MAX_OUTPUT_TOKENS", "LOGFIRE_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.graph_model == "gpt-4o-mini"
    assert settings.graph_max_output_tokens == 4000
    assert settings.logfire_token is None


def test_multiagent_max_steps_default_and_override(monkeypatch) -> None:
    monkeypatch.delenv("MULTIAGENT_MAX_STEPS", raising=False)
    assert Settings(_env_file=None).multiagent_max_steps == 8

    monkeypatch.setenv("MULTIAGENT_MAX_STEPS", "5")
    assert Settings(_env_file=None).multiagent_max_steps == 5


def test_human_review_threshold_default_and_override(monkeypatch) -> None:
    monkeypatch.delenv("HUMAN_REVIEW_CONFIDENCE_THRESHOLD", raising=False)
    assert Settings(_env_file=None).human_review_confidence_threshold == 0.6

    monkeypatch.setenv("HUMAN_REVIEW_CONFIDENCE_THRESHOLD", "0.8")
    assert Settings(_env_file=None).human_review_confidence_threshold == 0.8


def test_generation_settings_are_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_MODEL", "gpt-4o")
    monkeypatch.setenv("RAG_TOP_K", "4")
    monkeypatch.setenv("GENERATION_MAX_OUTPUT_TOKENS", "1500")

    settings = Settings(_env_file=None)

    assert settings.generation_model == "gpt-4o"
    assert settings.rag_top_k == 4
    assert settings.generation_max_output_tokens == 1500
