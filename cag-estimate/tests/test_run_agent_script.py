"""Tests for scripts/run_agent.py, loaded as a module (scripts/ is not a package)."""

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest

from cag_estimate.agent.errors import AgentGenerationError, AgentMaxIterationsError
from cag_estimate.agent.trace import AgentResult, AgentTrace, TraceAction, TraceStep
from cag_estimate.schemas.agent_estimate import AgentComponentEstimate, AgentEstimate

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_agent.py"
SECRET = "sk-secret-failure-detail"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_agent_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script() -> ModuleType:
    return _load_script()


def _steps() -> list[TraceStep]:
    return [TraceStep(1, "Look up.", [TraceAction("search_budgets", {"query": "cart"})], ["ok"])]


def _result() -> AgentResult:
    estimate = AgentEstimate(
        components=[
            AgentComponentEstimate(
                name="Cart", estimated_hours=40.0, reference_budget_ids=["BUD-1"], rationale="r"
            )
        ],
        total_hours=40.0,
        assumptions=[],
        confidence="high",
    )
    return AgentResult(estimate, AgentTrace(_steps()))


class FakeLoop:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.transcripts: list[str] = []

    async def run(self, transcript: str) -> AgentResult:
        if self.error:
            raise self.error
        self.transcripts.append(transcript)
        return _result()


def _run(script, argv, loop=None, models=None):
    out, err = io.StringIO(), io.StringIO()

    def build(model: str | None):
        if models is not None:
            models.append(model)
        return loop

    code = script.main(argv, build_loop=build, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_parse_args_defaults(script):
    args = script.parse_args(["t.txt"])

    assert args.transcript == Path("t.txt")
    assert args.model is None
    assert args.out is None


def test_parse_args_rejects_an_unknown_model(script):
    with pytest.raises(SystemExit):
        script.parse_args(["t.txt", "--model", "gpt-4"])


def test_a_run_prints_the_report_and_exits_zero(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("Quiero una tienda con carrito, ñandú.", encoding="utf-8")
    loop = FakeLoop()

    code, out, err = _run(script, [str(path), "--model", "gpt-5-mini"], loop)

    assert code == 0
    assert "# Agent run" in out
    assert "STEP 1" in out
    assert err == ""
    assert loop.transcripts == ["Quiero una tienda con carrito, ñandú."]


def test_the_model_override_reaches_the_builder(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("x", encoding="utf-8")
    models: list[str | None] = []

    _run(script, [str(path), "--model", "gpt-5-mini"], FakeLoop(), models)

    assert models == ["gpt-5-mini"]


def test_the_report_is_written_to_out(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("x", encoding="utf-8")
    out_path = tmp_path / "report.md"

    _, out, _ = _run(script, [str(path), "--out", str(out_path)], FakeLoop())

    assert out_path.read_text(encoding="utf-8") == out.rstrip("\n") + "\n"


def test_not_configured_exits_one_with_a_generic_message(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("x", encoding="utf-8")

    code, out, err = _run(script, [str(path)], None)

    assert code == 1
    assert out == ""
    assert "not configured" in err


def test_a_missing_transcript_exits_two(script, tmp_path):
    code, out, err = _run(script, [str(tmp_path / "missing.txt")], FakeLoop())

    assert code == 2
    assert out == ""
    assert "transcript" in err


def test_an_agent_error_exits_one_without_leaking(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("x", encoding="utf-8")

    code, out, err = _run(script, [str(path)], FakeLoop(AgentGenerationError(SECRET)))

    assert code == 1
    assert out == ""
    assert "failed" in err


def test_max_iterations_prints_the_partial_trace(script, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("x", encoding="utf-8")
    error = AgentMaxIterationsError(3, AgentTrace(_steps()))

    code, out, err = _run(script, [str(path)], FakeLoop(error))

    assert code == 1
    assert "STEP 1" in out
    assert "step limit" in err
