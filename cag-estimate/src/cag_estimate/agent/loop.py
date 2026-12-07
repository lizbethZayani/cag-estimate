"""Hand-written agent loop over the OpenAI Responses API (reason -> act -> observe).

Every turn is chained with ``previous_response_id`` and answers the model's function calls
with ``function_call_output`` items. ``parse`` is the SDK wrapper of ``responses.create``
that adds strict structured output; the loop itself is driven by hand. Instructions, tools,
text format and reasoning are re-sent each turn because ``previous_response_id`` does not
carry them over. The transcript, tool arguments and observations are never logged.
"""

import json
from dataclasses import dataclass
from typing import Any, Protocol

import structlog
from pydantic import ValidationError

from cag_estimate.agent.errors import (
    AgentGenerationError,
    AgentMaxIterationsError,
    AgentOutputError,
)
from cag_estimate.agent.tools import TOOL_SCHEMAS, summarize_observation
from cag_estimate.agent.trace import AgentResult, AgentTrace, TraceAction, TraceStep
from cag_estimate.schemas.agent_estimate import AgentEstimate
from cag_estimate.services.rag_generation import ResponsesClient, failed_rules

log = structlog.get_logger()

_FINAL_ACTION = "final_answer"
_FINAL_OBSERVATION = "structured estimate returned"
_REJECTED_ACTION = "final_answer_rejected"
_REJECTED_OBSERVATION = "rejected: calculate_estimate was not called"
_CALCULATE_TOOL = "calculate_estimate"

CORRECTION_MESSAGE = (
    "You answered without calling calculate_estimate. Call calculate_estimate once with every "
    "component and the estimated_hours of its relevant search results as reference_amounts, "
    "then answer again using its numbers."
)


@dataclass
class _RunState:
    """Per-run guard state: whether calculate_estimate ran and the correction was spent."""

    calculated: bool = False
    rejected: bool = False


class ToolRunner(Protocol):
    """Runs a tool by name and always answers with an observation."""

    async def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


class AgentLoop:
    """Drives the model until it returns the structured estimate or the limit is hit."""

    def __init__(
        self,
        client: ResponsesClient,
        tools: ToolRunner,
        model: str,
        max_iterations: int,
        instructions: str,
        max_output_tokens: int,
        reasoning_effort: str = "medium",
    ) -> None:
        self._client = client
        self._tools = tools
        self._model = model
        self._max_iterations = max_iterations
        self._instructions = instructions
        self._max_output_tokens = max_output_tokens
        self._reasoning_effort = reasoning_effort

    async def run(self, transcript: str) -> AgentResult:
        """Return the estimate and the trace of the run.

        Raises:
            AgentGenerationError: A model call failed.
            AgentOutputError: The final answer is missing or broke the estimate rules.
            AgentMaxIterationsError: No final answer within ``max_iterations`` turns.
        """
        steps: list[TraceStep] = []
        state = _RunState()
        turn_input: str | list[dict[str, Any]] = transcript
        previous_id: str | None = None
        for index in range(1, self._max_iterations + 1):
            response = await self._call(turn_input, previous_id)
            calls = [item for item in response.output if item.type == "function_call"]
            log.info("agent_step", step=index, tool_calls=len(calls))
            reasoning = _reasoning_text(response.output)
            if calls:
                step, turn_input = await self._act(index, reasoning, calls, state)
            elif state.calculated:
                steps.append(_final_step(index, reasoning))
                return AgentResult(_final_estimate(response), AgentTrace(steps))
            else:
                step, turn_input = _reject_final(index, reasoning, state)
            steps.append(step)
            previous_id = response.id
        raise AgentMaxIterationsError(self._max_iterations, AgentTrace(steps))

    async def _call(self, turn_input: str | list[dict[str, Any]], previous_id: str | None) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "instructions": self._instructions,
            "input": turn_input,
            "tools": TOOL_SCHEMAS,
            "text_format": AgentEstimate,
            "reasoning": {"effort": self._reasoning_effort, "summary": "auto"},
            "max_output_tokens": self._max_output_tokens,
        }
        if previous_id is not None:
            kwargs["previous_response_id"] = previous_id
        try:
            return await self._client.responses.parse(**kwargs)
        except ValidationError as exc:
            raise _rules_error(exc) from exc
        except Exception as exc:
            log.warning("agent_model_call_failed", error_type=type(exc).__name__)
            raise AgentGenerationError("the generation request failed") from exc

    async def _act(
        self, index: int, reasoning: str, calls: list[Any], state: _RunState
    ) -> tuple[TraceStep, list[dict[str, Any]]]:
        actions: list[TraceAction] = []
        observations: list[str] = []
        outputs: list[dict[str, Any]] = []
        for item in calls:
            state.calculated = state.calculated or item.name == _CALCULATE_TOOL
            arguments = _parse_arguments(item.arguments)
            if arguments is None:
                observation: dict[str, Any] = {"error": f"Invalid arguments for {item.name}"}
            else:
                observation = await self._tools.run(item.name, arguments)
            actions.append(TraceAction(item.name, arguments or {}))
            observations.append(summarize_observation(observation))
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(observation),
                }
            )
        return TraceStep(index, reasoning, actions, observations), outputs


def _reasoning_text(output: list[Any]) -> str:
    texts = [part.text for item in output if item.type == "reasoning" for part in item.summary]
    return " ".join(texts)


def _parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None


def _final_step(index: int, reasoning: str) -> TraceStep:
    return TraceStep(index, reasoning, [TraceAction(_FINAL_ACTION, {})], [_FINAL_OBSERVATION])


def _reject_final(
    index: int, reasoning: str, state: _RunState
) -> tuple[TraceStep, list[dict[str, Any]]]:
    """Reject a final answer given before ``calculate_estimate``; allowed once per run."""
    if state.rejected:
        raise AgentOutputError("the agent answered without calling calculate_estimate")
    state.rejected = True
    log.info("agent_final_rejected", step=index)
    step = TraceStep(index, reasoning, [TraceAction(_REJECTED_ACTION, {})], [_REJECTED_OBSERVATION])
    return step, [{"role": "user", "content": CORRECTION_MESSAGE}]


def _final_estimate(response: Any) -> AgentEstimate:
    if response.output_parsed is None:
        raise AgentOutputError("the model returned no parsable estimate")
    return response.output_parsed


def _rules_error(exc: ValidationError) -> AgentOutputError:
    return AgentOutputError(f"the final estimate broke these rules: {failed_rules(exc)}")
