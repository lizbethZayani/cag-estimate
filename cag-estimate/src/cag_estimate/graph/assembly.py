"""Assembly of the estimation graph for the app lifespan; never raises when a piece is missing."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import structlog
from langgraph.graph.state import CompiledStateGraph
from openai import AsyncOpenAI

from cag_estimate.dependencies import get_semantic_retriever
from cag_estimate.graph.build import build_graph
from cag_estimate.graph.checkpointer import PostgresCheckpointer, create_checkpointer
from cag_estimate.graph.llm import GraphLlm
from cag_estimate.graph.nodes import EstimationNodes

log = structlog.get_logger()


@dataclass(frozen=True)
class GraphAssembly:
    """The compiled graph and its checkpointer, or a ``reason`` it is unavailable."""

    graph: CompiledStateGraph | None = None
    checkpointer: PostgresCheckpointer | None = None
    reason: str | None = None


def _unavailable(reason: str) -> GraphAssembly:
    log.warning("graph_unavailable", reason=reason)
    return GraphAssembly(reason=reason)


async def build_estimation_graph(
    settings: Any,
    checkpointer_factory: Callable[[str | None], Awaitable[Any]] = create_checkpointer,
    retriever_getter: Callable[[], Any] = get_semantic_retriever,
    client_factory: Callable[..., Any] = AsyncOpenAI,
) -> GraphAssembly:
    """Build the graph only when the database, the OpenAI key and the retriever all exist.

    The cheap checks run first so no connection pool is opened for a graph that cannot run.
    """
    if not settings.database_url:
        return _unavailable("no_database")
    if not settings.openai_api_key:
        return _unavailable("no_openai_key")
    retriever = retriever_getter()
    if retriever is None:
        return _unavailable("no_retriever")
    checkpointer = await checkpointer_factory(settings.database_url)
    if checkpointer is None:
        return _unavailable("no_database")
    client = client_factory(api_key=settings.openai_api_key)
    llm = GraphLlm(client, settings.graph_model, settings.graph_max_output_tokens)
    graph = build_graph(EstimationNodes(llm, retriever), checkpointer.saver)
    return GraphAssembly(graph=graph, checkpointer=checkpointer)
