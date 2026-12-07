"""Assembly of the estimation graph for the app lifespan (fakes only)."""

from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from cag_estimate.graph.assembly import GraphAssembly, build_estimation_graph
from tests.graph_fakes import healthy_retriever


class FakeCheckpointer:
    def __init__(self) -> None:
        self.saver = MemorySaver()


def make_settings(
    database_url: str | None = "postgresql+asyncpg://u:p@h/db", key: str | None = "k"
):
    return SimpleNamespace(
        database_url=database_url,
        openai_api_key=key,
        graph_model="gpt-test",
        graph_max_output_tokens=100,
    )


def checkpointer_factory(calls: list[str]):
    async def factory(database_url: str | None) -> Any:
        calls.append("checkpointer")
        return FakeCheckpointer()

    return factory


async def assemble(settings: Any, retriever: Any, calls: list[str]) -> GraphAssembly:
    return await build_estimation_graph(
        settings,
        checkpointer_factory=checkpointer_factory(calls),
        retriever_getter=lambda: retriever,
        client_factory=lambda api_key: object(),
    )


async def test_builds_the_graph_when_everything_is_available() -> None:
    calls: list[str] = []

    assembly = await assemble(make_settings(), healthy_retriever(), calls)

    assert assembly.reason is None
    assert assembly.graph is not None
    assert isinstance(assembly.checkpointer, FakeCheckpointer)


async def test_no_database_url_leaves_the_graph_unavailable() -> None:
    calls: list[str] = []

    assembly = await assemble(make_settings(database_url=None), healthy_retriever(), calls)

    assert (assembly.graph, assembly.checkpointer, assembly.reason) == (None, None, "no_database")
    assert calls == []


async def test_no_openai_key_leaves_the_graph_unavailable_without_opening_a_pool() -> None:
    calls: list[str] = []

    assembly = await assemble(make_settings(key=None), healthy_retriever(), calls)

    assert assembly.graph is None
    assert assembly.reason == "no_openai_key"
    assert calls == []


async def test_no_retriever_leaves_the_graph_unavailable_without_opening_a_pool() -> None:
    calls: list[str] = []

    assembly = await assemble(make_settings(), None, calls)

    assert assembly.graph is None
    assert assembly.reason == "no_retriever"
    assert calls == []


async def test_a_checkpointer_that_cannot_start_reports_no_database() -> None:
    async def failing(database_url: str | None) -> None:
        return None

    assembly = await build_estimation_graph(
        make_settings(),
        checkpointer_factory=failing,
        retriever_getter=lambda: healthy_retriever(),
        client_factory=lambda api_key: object(),
    )

    assert (assembly.graph, assembly.reason) == (None, "no_database")
