"""Assembly of the estimation graph: five nodes in a straight line, with a checkpointer."""

from itertools import pairwise
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from cag_estimate.graph.nodes import EstimationNodes
from cag_estimate.graph.state import EstimationState

NODE_NAMES = (
    "extract_requirements",
    "classify_components",
    "search_budgets",
    "generate_estimate",
    "validate_and_consolidate",
)


def build_graph(nodes: EstimationNodes, checkpointer: Any) -> CompiledStateGraph:
    """Compile the graph; ``checkpointer`` is a ``MemorySaver`` or an ``AsyncPostgresSaver``."""
    builder = StateGraph(EstimationState)
    for name in NODE_NAMES:
        builder.add_node(name, getattr(nodes, name))
    builder.add_edge(START, NODE_NAMES[0])
    for current, following in pairwise(NODE_NAMES):
        builder.add_edge(current, following)
    builder.add_edge(NODE_NAMES[-1], END)
    return builder.compile(checkpointer=checkpointer)


async def run_graph(
    graph: CompiledStateGraph, transcript: str, estimation_id: str
) -> EstimationState:
    """Run one estimation; its checkpoints are stored under the estimation id."""
    config = {"configurable": {"thread_id": estimation_id}}
    return await graph.ainvoke({"estimation_id": estimation_id, "transcript": transcript}, config)
