"""Assembly of the supervisor/workers graph: hand-built ``StateGraph`` plus ``Command``."""

from typing import Any, Literal, get_args

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from cag_estimate.multiagent.agents import Agents, finalize
from cag_estimate.multiagent.gate import FINALIZE_NODE, ReviewGate
from cag_estimate.multiagent.schemas import HumanDecision, NextAgent
from cag_estimate.multiagent.state import MultiAgentState
from cag_estimate.multiagent.supervisor import FINAL_NODE, Supervisor

AGENT_NAMES = tuple(name for name in get_args(NextAgent) if name != FINAL_NODE)


def _config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": estimation_id}}


def build_multiagent_graph(
    agents: Agents, supervisor: Supervisor, gate: ReviewGate, checkpointer: Any
) -> CompiledStateGraph:
    """Compile the graph; the supervisor routes through ``Command``, agents return to it.

    The supervisor ends at the review gate, which pauses (persisted by the checkpointer)
    or continues to ``finalize``.
    """
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor, destinations=(*AGENT_NAMES, FINAL_NODE))
    for name in AGENT_NAMES:
        builder.add_node(name, getattr(agents, name))
        builder.add_edge(name, "supervisor")
    builder.add_node(FINAL_NODE, gate, destinations=(FINALIZE_NODE,))
    builder.add_node(FINALIZE_NODE, finalize)
    builder.add_edge(START, "supervisor")
    builder.add_edge(FINALIZE_NODE, END)
    return builder.compile(checkpointer=checkpointer)


async def run_multiagent(
    graph: CompiledStateGraph, transcript: str, estimation_id: str
) -> MultiAgentState:
    """Run one estimation; its checkpoints are stored under the estimation id."""
    state = {"estimation_id": estimation_id, "transcript": transcript}
    return await graph.ainvoke(state, _config(estimation_id))


def pending_review(result: dict[str, Any]) -> dict[str, Any] | None:
    """The review payload of a paused run (LangGraph adds ``__interrupt__`` to the result)."""
    interrupts = result.get("__interrupt__")
    return interrupts[0].value if interrupts else None


async def resume_multiagent(
    graph: CompiledStateGraph, estimation_id: str, decision: HumanDecision
) -> MultiAgentState:
    """Resume a paused run with the human decision, on the same thread."""
    command = Command(resume=decision.model_dump())
    return await graph.ainvoke(command, _config(estimation_id))


async def review_state(
    graph: CompiledStateGraph, estimation_id: str
) -> Literal["missing", "paused", "finished"]:
    """Whether the thread is unknown, waiting for a human decision, or done."""
    snapshot = await graph.aget_state(_config(estimation_id))
    if not snapshot.values:
        return "missing"
    return "paused" if snapshot.next else "finished"
