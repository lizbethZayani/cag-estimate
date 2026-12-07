"""Assembly of the multi-agent graph for the app lifespan; never raises when a piece is missing."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import structlog
from langgraph.graph.state import CompiledStateGraph
from openai import AsyncOpenAI

from cag_estimate.dependencies import get_semantic_retriever
from cag_estimate.graph.llm import GraphLlm
from cag_estimate.multiagent.agents import Agents
from cag_estimate.multiagent.build import build_multiagent_graph
from cag_estimate.multiagent.gate import ReviewGate
from cag_estimate.multiagent.privilege import ToolBox
from cag_estimate.multiagent.supervisor import Supervisor

log = structlog.get_logger()


@dataclass(frozen=True)
class MultiAgentAssembly:
    """The compiled multi-agent graph, or a ``reason`` it is unavailable."""

    graph: CompiledStateGraph | None = None
    reason: str | None = None


def _unavailable(reason: str) -> MultiAgentAssembly:
    log.warning("multiagent_unavailable", reason=reason)
    return MultiAgentAssembly(reason=reason)


def build_multiagent_assembly(
    settings: Any,
    checkpointer: Any,
    retriever_getter: Callable[[], Any] = get_semantic_retriever,
    client_factory: Callable[..., Any] = AsyncOpenAI,
) -> MultiAgentAssembly:
    """Build the graph over the checkpointer the S13 graph already opened.

    ``checkpointer`` is the saver itself (no second connection pool is opened here).
    """
    if checkpointer is None:
        return _unavailable("no_checkpointer")
    if not settings.openai_api_key:
        return _unavailable("no_openai_key")
    retriever = retriever_getter()
    if retriever is None:
        return _unavailable("no_retriever")
    client = client_factory(api_key=settings.openai_api_key)
    llm = GraphLlm(client, settings.graph_model, settings.graph_max_output_tokens)
    agents = Agents(llm, ToolBox(retriever))
    supervisor = Supervisor(llm, settings.multiagent_max_steps)
    gate = ReviewGate(settings.human_review_confidence_threshold)
    return MultiAgentAssembly(graph=build_multiagent_graph(agents, supervisor, gate, checkpointer))
