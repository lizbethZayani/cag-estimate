"""The supervisor: LLM routing with deterministic guards and a full route log."""

from cag_estimate.multiagent.supervisor import FINAL_NODE, Supervisor
from tests.graph_fakes import TRANSCRIPT
from tests.multiagent_fakes import COMPONENTS, router

SEARCHED = [{"agent": "budget_searcher", "summary": "done"}]


async def test_follows_the_router_when_the_target_is_allowed() -> None:
    supervisor = Supervisor(router("requirements_extractor"), max_steps=8)

    command = await supervisor({"transcript": TRANSCRIPT, "steps": 0})

    assert command.goto == "requirements_extractor"
    assert command.update["steps"] == 1
    assert command.update["route_log"] == [
        {"step": 0, "next": "requirements_extractor", "reason": "scripted", "overridden": False}
    ]


async def test_overrides_a_target_whose_prerequisites_are_unmet() -> None:
    supervisor = Supervisor(router("estimate_generator"), max_steps=8)

    command = await supervisor({"transcript": TRANSCRIPT, "steps": 0})

    entry = command.update["route_log"][0]
    assert command.goto == "requirements_extractor"
    assert entry["overridden"] is True
    assert entry["reason"].startswith("guard_override: ")


async def test_each_prerequisite_gate_picks_the_next_missing_step() -> None:
    base = {"requirements": ["r"], "components": COMPONENTS, "steps": 1}
    cases = [
        (base, "budget_searcher"),
        ({**base, "agent_log": SEARCHED}, "estimate_generator"),
        ({**base, "agent_log": SEARCHED, "estimate": {"lines": []}}, "coherence_validator"),
        (
            {**base, "agent_log": SEARCHED, "estimate": {}, "validation": {"issues": []}},
            FINAL_NODE,
        ),
    ]
    for state, expected in cases:
        command = await Supervisor(router("human_review_gate"), max_steps=8)(state)
        assert command.goto == expected


async def test_cannot_review_before_validation() -> None:
    state = {"requirements": ["r"], "components": COMPONENTS, "steps": 2, "estimate": {}}

    command = await Supervisor(router("human_review_gate"), max_steps=8)(state)

    assert command.goto == "budget_searcher"
    assert command.update["route_log"][0]["overridden"] is True


async def test_max_steps_goes_to_the_gate_without_asking_the_router() -> None:
    llm = router()
    supervisor = Supervisor(llm, max_steps=3)

    command = await supervisor({"transcript": TRANSCRIPT, "steps": 3})

    assert command.goto == FINAL_NODE
    assert command.update["route_log"][0]["reason"] == "max_steps_reached"
    assert command.update["route_log"][0]["overridden"] is True
    assert command.update["errors"] == ["supervisor stopped: max steps reached"]
    assert llm.prompts == []


async def test_router_prompt_never_contains_the_transcript() -> None:
    llm = router("requirements_extractor")

    await Supervisor(llm, max_steps=8)({"transcript": TRANSCRIPT, "steps": 0})

    system, user = llm.prompts[0]
    assert TRANSCRIPT not in system + user
    assert "carrito" not in system + user
