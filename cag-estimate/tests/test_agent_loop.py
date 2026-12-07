import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from cag_estimate.agent.errors import (
    AgentError,
    AgentGenerationError,
    AgentMaxIterationsError,
    AgentOutputError,
)
from cag_estimate.agent.loop import CORRECTION_MESSAGE, AgentLoop
from cag_estimate.agent.tools import TOOL_SCHEMAS
from cag_estimate.agent.trace import AgentResult, TraceAction
from cag_estimate.schemas.agent_estimate import AgentEstimate

TRANSCRIPT = "SECRET-TRANSCRIPT-TEXT: necesitamos un login y un carrito"
INSTRUCTIONS = "You are an estimator."


def make_estimate() -> AgentEstimate:
    return AgentEstimate.model_validate(
        {
            "components": [
                {
                    "name": "Login",
                    "estimated_hours": 11.5,
                    "reference_budget_ids": ["BUD-1"],
                    "rationale": "Median plus contingency.",
                }
            ],
            "total_hours": 11.5,
            "assumptions": [],
            "confidence": "high",
        }
    )


def reasoning(*texts: str) -> SimpleNamespace:
    return SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=text) for text in texts])


def call(name: str, arguments: Any, call_id: str) -> SimpleNamespace:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(type="function_call", name=name, arguments=raw, call_id=call_id)


def response(response_id: str, *output: SimpleNamespace, parsed: Any = None) -> SimpleNamespace:
    return SimpleNamespace(id=response_id, output=list(output), output_parsed=parsed)


def final(response_id: str = "resp_final", *output: SimpleNamespace) -> SimpleNamespace:
    return response(response_id, *output, parsed=make_estimate())


def calc(response_id: str = "resp_calc") -> SimpleNamespace:
    return response(response_id, call("calculate_estimate", {"components": []}, "call_calc"))


class FakeResponses:
    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakeClient:
    def __init__(self, script: list[Any]) -> None:
        self.responses = FakeResponses(script)


class FakeTools:
    def __init__(self, observations: dict[str, dict] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._observations = observations or {}

    async def run(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        return self._observations.get(name, {"items": []})


def make_loop(client: FakeClient, tools: FakeTools, max_iterations: int = 10) -> AgentLoop:
    return AgentLoop(
        client=client,
        tools=tools,
        model="gpt-test",
        max_iterations=max_iterations,
        instructions=INSTRUCTIONS,
        reasoning_effort="low",
        max_output_tokens=1234,
    )


async def test_scripted_run_chains_calls_and_builds_the_trace() -> None:
    client = FakeClient(
        [
            response(
                "resp_1",
                reasoning("Need login", "references"),
                call("search_budgets", {"query": "login", "filters": None}, "call_a"),
            ),
            response(
                "resp_2",
                reasoning("Now the cart"),
                call("search_budgets", {"query": "cart", "filters": None}, "call_b"),
            ),
            response(
                "resp_3",
                reasoning("Compute"),
                call("calculate_estimate", {"components": []}, "call_c"),
            ),
            final("resp_4", reasoning("Done")),
        ]
    )
    tools = FakeTools(
        {
            "search_budgets": {"items": [{"budget_id": "BUD-1", "estimated_hours": 10.0}]},
            "calculate_estimate": {"summary": "1 components, total 11.5h"},
        }
    )

    result = await make_loop(client, tools).run(TRANSCRIPT)

    assert isinstance(result, AgentResult)
    assert result.estimate == make_estimate()
    calls = client.responses.calls
    assert len(calls) == 4
    assert "previous_response_id" not in calls[0]
    assert calls[0]["input"] == TRANSCRIPT
    assert [c["previous_response_id"] for c in calls[1:]] == ["resp_1", "resp_2", "resp_3"]
    for later, call_id in zip(calls[1:3], ["call_a", "call_b"], strict=True):
        (item,) = later["input"]
        assert item["type"] == "function_call_output"
        assert item["call_id"] == call_id
        assert isinstance(item["output"], str)
        assert json.loads(item["output"])
    for each in calls:
        assert each["model"] == "gpt-test"
        assert each["instructions"] == INSTRUCTIONS
        assert each["tools"] == TOOL_SCHEMAS
        assert each["text_format"] is AgentEstimate
        assert each["reasoning"] == {"effort": "low", "summary": "auto"}
        assert each["max_output_tokens"] == 1234
    steps = result.trace.steps
    assert [s.index for s in steps] == [1, 2, 3, 4]
    assert steps[0].reasoning == "Need login references"
    assert steps[0].actions == [TraceAction("search_budgets", {"query": "login", "filters": None})]
    assert steps[0].observations == ["1 items: BUD-1 (10.0h)"]
    assert steps[2].observations == ["1 components, total 11.5h"]
    assert steps[3].reasoning == "Done"
    assert steps[3].actions == [TraceAction("final_answer", {})]
    assert steps[3].observations == ["structured estimate returned"]
    assert tools.calls[0] == ("search_budgets", {"query": "login", "filters": None})


async def test_several_function_calls_in_one_response() -> None:
    client = FakeClient(
        [
            response(
                "resp_1",
                call("search_budgets", {"query": "a", "filters": None}, "c1"),
                call("search_budgets", {"query": "b", "filters": None}, "c2"),
            ),
            calc(),
            final(),
        ]
    )
    tools = FakeTools()

    result = await make_loop(client, tools).run(TRANSCRIPT)

    assert [c[1]["query"] for c in tools.calls[:2]] == ["a", "b"]
    outputs = client.responses.calls[1]["input"]
    assert [o["call_id"] for o in outputs] == ["c1", "c2"]
    assert len(result.trace.steps[0].actions) == 2
    assert len(result.trace.steps[0].observations) == 2


async def test_missing_reasoning_item_gives_an_empty_string() -> None:
    client = FakeClient([response("resp_1", call("search_budgets", {}, "c1")), calc(), final()])

    result = await make_loop(client, FakeTools()).run(TRANSCRIPT)

    assert result.trace.steps[0].reasoning == ""


async def test_malformed_arguments_become_an_error_observation() -> None:
    client = FakeClient(
        [response("resp_1", call("search_budgets", "{not json", "c1")), calc(), final()]
    )
    tools = FakeTools()

    result = await make_loop(client, tools).run(TRANSCRIPT)

    assert [c[0] for c in tools.calls] == ["calculate_estimate"]
    output = json.loads(client.responses.calls[1]["input"][0]["output"])
    assert output == {"error": "Invalid arguments for search_budgets"}
    assert result.trace.steps[0].observations == ["error: Invalid arguments for search_budgets"]


async def test_non_object_arguments_become_an_error_observation() -> None:
    client = FakeClient(
        [response("resp_1", call("search_budgets", "[1, 2]", "c1")), calc(), final()]
    )
    tools = FakeTools()

    await make_loop(client, tools).run(TRANSCRIPT)

    assert [c[0] for c in tools.calls] == ["calculate_estimate"]


async def test_tool_error_is_passed_through_as_an_observation() -> None:
    client = FakeClient([response("resp_1", call("search_budgets", {}, "c1")), calc(), final()])
    tools = FakeTools({"search_budgets": {"error": "Tool search_budgets failed (X)"}})

    result = await make_loop(client, tools).run(TRANSCRIPT)

    output = json.loads(client.responses.calls[1]["input"][0]["output"])
    assert output == {"error": "Tool search_budgets failed (X)"}
    assert result.trace.steps[0].observations == ["error: Tool search_budgets failed (X)"]


async def test_unknown_tool_goes_through_tools_run() -> None:
    client = FakeClient([response("resp_1", call("mystery", {"a": 1}, "c1")), calc(), final()])
    tools = FakeTools()

    await make_loop(client, tools).run(TRANSCRIPT)

    assert tools.calls[0] == ("mystery", {"a": 1})


async def test_max_iterations_raises_with_the_partial_trace() -> None:
    client = FakeClient(
        [
            response("r1", reasoning("one"), call("search_budgets", {}, "c1")),
            response("r2", reasoning("two"), call("search_budgets", {}, "c2")),
            final("r3"),
        ]
    )

    with pytest.raises(AgentMaxIterationsError) as excinfo:
        await make_loop(client, FakeTools(), max_iterations=2).run(TRANSCRIPT)

    assert isinstance(excinfo.value, AgentError)
    assert len(client.responses.calls) == 2
    assert [s.reasoning for s in excinfo.value.trace.steps] == ["one", "two"]
    assert "2" in str(excinfo.value)


async def test_provider_failure_is_generic_and_chained() -> None:
    boom = RuntimeError("sk-secret leaked in provider text")
    client = FakeClient([boom])

    with capture_logs() as logs, pytest.raises(AgentGenerationError) as excinfo:
        await make_loop(client, FakeTools()).run(TRANSCRIPT)

    assert "sk-secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is boom
    failed = [e for e in logs if e["event"] == "agent_model_call_failed"]
    assert failed[0]["error_type"] == "RuntimeError"
    assert "sk-secret" not in json.dumps(logs, default=str)


async def test_missing_parsed_output_raises_output_error() -> None:
    client = FakeClient([calc(), response("r1", parsed=None)])

    with pytest.raises(AgentOutputError):
        await make_loop(client, FakeTools()).run(TRANSCRIPT)


async def test_validation_error_reports_rules_only() -> None:
    with pytest.raises(ValidationError) as source:
        AgentEstimate.model_validate(
            {
                "components": [
                    {
                        "name": "X",
                        "estimated_hours": 1.0,
                        "reference_budget_ids": [],
                        "rationale": "r",
                    }
                ],
                "total_hours": 50.0,
                "assumptions": [],
                "confidence": "low",
            }
        )
    client = FakeClient([source.value])

    with pytest.raises(AgentOutputError) as excinfo:
        await make_loop(client, FakeTools()).run(TRANSCRIPT)

    message = str(excinfo.value)
    assert message.startswith("the final estimate broke these rules: ")
    assert "total_hours" in message
    assert "50.0" not in message


async def test_transcript_arguments_and_observations_are_never_logged() -> None:
    client = FakeClient(
        [
            response("r1", call("search_budgets", {"query": "TOPSECRETQUERY"}, "c1")),
            calc(),
            final(),
        ]
    )
    tools = FakeTools({"search_budgets": {"items": [{"budget_id": "B", "estimated_hours": 1}]}})

    with capture_logs() as logs:
        await make_loop(client, tools).run(TRANSCRIPT)

    dumped = json.dumps(logs, default=str)
    assert "SECRET-TRANSCRIPT-TEXT" not in dumped
    assert "TOPSECRETQUERY" not in dumped
    steps = [e for e in logs if e["event"] == "agent_step"]
    assert [(e["step"], e["tool_calls"]) for e in steps] == [(1, 1), (2, 1), (3, 0)]


async def test_final_answer_without_calculate_gets_one_corrective_turn() -> None:
    client = FakeClient(
        [
            response("r1", reasoning("Search"), call("search_budgets", {}, "c1")),
            final("r2", reasoning("I did the math myself")),
            response("r3", reasoning("Calculating"), call("calculate_estimate", {}, "c3")),
            final("r4", reasoning("Done")),
        ]
    )
    tools = FakeTools({"calculate_estimate": {"summary": "1 components, total 11.5h"}})

    with capture_logs() as logs:
        result = await make_loop(client, tools).run(TRANSCRIPT)

    assert result.estimate == make_estimate()
    calls = client.responses.calls
    assert len(calls) == 4
    assert calls[2]["previous_response_id"] == "r2"
    assert calls[2]["input"] == [{"role": "user", "content": CORRECTION_MESSAGE}]
    for each in calls:
        assert each["instructions"] == INSTRUCTIONS
        assert each["tools"] == TOOL_SCHEMAS
        assert each["text_format"] is AgentEstimate
        assert each["reasoning"] == {"effort": "low", "summary": "auto"}
    steps = result.trace.steps
    assert [s.index for s in steps] == [1, 2, 3, 4]
    assert steps[1].reasoning == "I did the math myself"
    assert steps[1].actions == [TraceAction("final_answer_rejected", {})]
    assert steps[1].observations == ["rejected: calculate_estimate was not called"]
    assert steps[2].actions == [TraceAction("calculate_estimate", {})]
    assert steps[3].actions == [TraceAction("final_answer", {})]
    rejected = [e for e in logs if e["event"] == "agent_final_rejected"]
    assert [e["step"] for e in rejected] == [2]


async def test_second_answer_without_calculate_raises_output_error() -> None:
    client = FakeClient([final("r1"), final("r2")])

    with pytest.raises(AgentOutputError, match="without calling calculate_estimate"):
        await make_loop(client, FakeTools()).run(TRANSCRIPT)

    assert len(client.responses.calls) == 2


async def test_rejected_turn_counts_toward_max_iterations() -> None:
    client = FakeClient([final("r1"), calc("r2"), final("r3")])

    with pytest.raises(AgentMaxIterationsError) as excinfo:
        await make_loop(client, FakeTools(), max_iterations=2).run(TRANSCRIPT)

    assert len(client.responses.calls) == 2
    assert [s.actions[0].tool for s in excinfo.value.trace.steps] == [
        "final_answer_rejected",
        "calculate_estimate",
    ]
