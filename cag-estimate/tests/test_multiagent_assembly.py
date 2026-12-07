"""Assembly of the multi-agent graph for the app lifespan (fakes only)."""

from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from cag_estimate.multiagent.assembly import MultiAgentAssembly, build_multiagent_assembly
from tests.graph_fakes import healthy_retriever


def make_settings(key: str | None = "k") -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key=key,
        graph_model="gpt-test",
        graph_max_output_tokens=100,
        multiagent_max_steps=8,
        human_review_confidence_threshold=0.6,
    )


def assemble(
    settings: Any, retriever: Any, checkpointer: Any = None, clients: list[str] | None = None
) -> MultiAgentAssembly:
    def client_factory(api_key: str) -> object:
        if clients is not None:
            clients.append(api_key)
        return object()

    return build_multiagent_assembly(
        settings, checkpointer, lambda: retriever, client_factory=client_factory
    )


def test_builds_the_graph_over_the_given_checkpointer() -> None:
    assembly = assemble(make_settings(), healthy_retriever(), MemorySaver())

    assert assembly.reason is None
    assert assembly.graph is not None


def test_no_checkpointer_leaves_the_graph_unavailable() -> None:
    assembly = assemble(make_settings(), healthy_retriever(), None)

    assert (assembly.graph, assembly.reason) == (None, "no_checkpointer")


def test_no_openai_key_leaves_the_graph_unavailable_without_a_client() -> None:
    clients: list[str] = []

    assembly = assemble(make_settings(key=None), healthy_retriever(), MemorySaver(), clients)

    assert (assembly.graph, assembly.reason) == (None, "no_openai_key")
    assert clients == []


def test_no_retriever_leaves_the_graph_unavailable() -> None:
    assembly = assemble(make_settings(), None, MemorySaver())

    assert (assembly.graph, assembly.reason) == (None, "no_retriever")
