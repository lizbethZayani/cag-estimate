"""HTTP envelope of ``POST /api/v1/estimate/agent`` (separate from the LLM-facing schema)."""

from typing import Annotated, Any

from pydantic import BaseModel, StringConstraints

from cag_estimate.agent.trace import AgentResult
from cag_estimate.agent.trace_render import render_trace
from cag_estimate.prompts.loader import AGENT_PROMPT_VERSION
from cag_estimate.schemas.agent_estimate import AgentEstimate


class AgentEstimateRequest(BaseModel):
    """The meeting transcript to estimate."""

    transcript: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)
    ]


class AgentActionModel(BaseModel):
    """One tool call of a step."""

    tool: str
    arguments: dict[str, Any]


class AgentTraceStepModel(BaseModel):
    """One model turn: its reasoning summary, tool calls and observations."""

    index: int
    reasoning: str
    actions: list[AgentActionModel]
    observations: list[str]


class AgentEstimateResponse(BaseModel):
    """The estimate with the structured trace and its readable rendering."""

    estimate: AgentEstimate
    trace: list[AgentTraceStepModel]
    trace_text: str
    prompt_version: str

    @classmethod
    def from_result(cls, result: AgentResult) -> "AgentEstimateResponse":
        steps = [
            AgentTraceStepModel(
                index=step.index,
                reasoning=step.reasoning,
                actions=[
                    AgentActionModel(tool=action.tool, arguments=action.arguments)
                    for action in step.actions
                ],
                observations=step.observations,
            )
            for step in result.trace.steps
        ]
        return cls(
            estimate=result.estimate,
            trace=steps,
            trace_text=render_trace(result.trace),
            prompt_version=AGENT_PROMPT_VERSION,
        )
