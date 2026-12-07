"""Tests for scripts/run_graph.py, loaded as a module (scripts/ is not a package)."""

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import BaseModel

from cag_estimate.graph.assembly import GraphAssembly

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_graph.py"
SECRET = "sk-secret-failure-detail"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_graph_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script() -> ModuleType:
    return _load_script()


class FakeSettings(BaseModel):
    graph_model: str = "gpt-4o-mini"
    logfire_token: str | None = None


class FakeCheckpointer:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


class Harness:
    """Collects what the script did through its injectable collaborators."""

    def __init__(self, assembly: GraphAssembly, error: Exception | None = None) -> None:
        self.assembly = assembly
        self.error = error
        self.seen_models: list[str] = []
        self.runs: list[tuple[str, str]] = []
        self.observed: list[str | None] = []
        self.flushed = 0

    async def build(self, settings) -> GraphAssembly:
        self.seen_models.append(settings.graph_model)
        return self.assembly

    async def run(self, graph, transcript: str, estimation_id: str) -> dict:
        if self.error:
            raise self.error
        self.runs.append((transcript, estimation_id))
        return {
            "estimation_id": estimation_id,
            "status": "validated",
            "estimate": {
                "lines": [
                    {
                        "component": "Cart",
                        "category": "backend",
                        "estimated_hours": 40.0,
                        "reference_budget_ids": ["BUD-1"],
                        "rationale": "r",
                    }
                ],
                "total_hours": 40.0,
                "confidence": "high",
                "assumptions": [],
            },
        }


def _ready() -> tuple[Harness, FakeCheckpointer]:
    checkpointer = FakeCheckpointer()
    return Harness(GraphAssembly(graph=object(), checkpointer=checkpointer)), checkpointer


def _run(script, argv, harness: Harness, settings: FakeSettings | None = None):
    out, err = io.StringIO(), io.StringIO()
    code = script.main(
        argv,
        build_assembly=harness.build,
        run=harness.run,
        configure=harness.observed.append,
        flush=lambda: setattr(harness, "flushed", harness.flushed + 1),
        settings=settings or FakeSettings(),
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue(), err.getvalue()


def _transcript(tmp_path) -> Path:
    path = tmp_path / "t.txt"
    path.write_text("Quiero una tienda con carrito, ñandú.", encoding="utf-8")
    return path


def test_parse_args_defaults(script):
    args = script.parse_args(["t.txt"])

    assert args.transcript == Path("t.txt")
    assert args.estimation_id is None
    assert args.model is None
    assert args.out is None


def test_parse_args_accepts_all_options(script):
    args = script.parse_args(
        ["t.txt", "--estimation-id", "e1", "--model", "gpt-5-mini", "--out", "r.txt"]
    )

    assert (args.estimation_id, args.model, args.out) == ("e1", "gpt-5-mini", Path("r.txt"))


def test_an_unreadable_transcript_exits_two(script, tmp_path):
    harness, _ = _ready()

    code, out, err = _run(script, [str(tmp_path / "missing.txt")], harness)

    assert code == 2
    assert out == ""
    assert "transcript" in err
    assert harness.seen_models == []


def test_graph_unavailable_exits_one_with_the_reason(script, tmp_path):
    harness = Harness(GraphAssembly(reason="no_database"))

    code, out, err = _run(script, [str(_transcript(tmp_path))], harness)

    assert code == 1
    assert out == ""
    assert "not configured (reason: no_database)" in err
    assert "Traceback" not in err


def test_success_prints_the_report_closes_the_checkpointer_and_flushes(script, tmp_path):
    harness, checkpointer = _ready()

    code, out, err = _run(script, [str(_transcript(tmp_path)), "--estimation-id", "e1"], harness)

    assert code == 0
    assert "estimation_id: e1" in out
    assert "TOTAL: 40h (confidence high)" in out
    assert harness.runs == [("Quiero una tienda con carrito, ñandú.", "e1")]
    assert checkpointer.closed == 1
    assert harness.flushed == 1
    assert harness.observed == [None]
    assert "e1" in err


def test_a_generated_estimation_id_is_used_and_reported(script, tmp_path):
    harness, _ = _ready()

    code, _, err = _run(script, [str(_transcript(tmp_path))], harness)

    generated = harness.runs[0][1]
    assert code == 0
    assert len(generated) == 32
    assert generated in err


def test_the_report_is_written_to_out(script, tmp_path):
    harness, _ = _ready()
    out_path = tmp_path / "report.txt"

    _, out, _ = _run(script, [str(_transcript(tmp_path)), "--out", str(out_path)], harness)

    assert out_path.read_text(encoding="utf-8") == out


def test_a_run_failure_exits_one_without_leaking_and_still_closes(script, tmp_path):
    harness, checkpointer = _ready()
    harness.error = RuntimeError(SECRET)

    code, out, err = _run(script, [str(_transcript(tmp_path))], harness)

    assert code == 1
    assert out == ""
    assert "failed" in err
    assert SECRET not in err
    assert checkpointer.closed == 1
    assert harness.flushed == 1


def test_the_model_override_does_not_mutate_the_settings(script, tmp_path):
    harness, _ = _ready()
    settings = FakeSettings()

    _run(script, [str(_transcript(tmp_path)), "--model", "gpt-5-mini"], harness, settings)

    assert harness.seen_models == ["gpt-5-mini"]
    assert settings.graph_model == "gpt-4o-mini"


def test_without_the_override_the_configured_model_is_used(script, tmp_path):
    harness, _ = _ready()

    _run(script, [str(_transcript(tmp_path))], harness)

    assert harness.seen_models == ["gpt-4o-mini"]
