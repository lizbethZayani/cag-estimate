"""Assembly of the supervisor/workers graph: hand-built ``StateGraph`` plus ``Command``."""

from typing import Any, get_args

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from cag_estimate.multiagent.agents import Agents, finalize
from cag_estimate.multiagent.schemas import NextAgent
from cag_estimate.multiagent.state import MultiAgentState
from cag_estimate.multiagent.supervisor import FINAL_NODE, Supervisor

AGENT_NAMES = tuple(name for name in get_args(NextAgent) if name != FINAL_NODE)


def build_multiagent_graph(
    agents: Agents, supervisor: Supervisor, checkpointer: Any
) -> CompiledStateGraph:
    """Compile the graph; the supervisor routes through ``Command``, agents return to it."""
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor, destinations=(*AGENT_NAMES, FINAL_NODE))
    for name in AGENT_NAMES:
        builder.add_node(name, getattr(agents, name))
        builder.add_edge(name, "supervisor")
    builder.add_node(FINAL_NODE, finalize)
    builder.add_edge(START, "supervisor")
    builder.add_edge(FINAL_NODE, END)
    return builder.compile(checkpointer=checkpointer)


async def run_multiagent(
    graph: CompiledStateGraph, transcript: str, estimation_id: str
) -> MultiAgentState:
    """Run one estimation; its checkpoints are stored under the estimation id."""
    config = {"configurable": {"thread_id": estimation_id}}
    return await graph.ainvoke({"estimation_id": estimation_id, "transcript": transcript}, config)
