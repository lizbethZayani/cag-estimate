"""Tests for scripts/run_multi_agent.py (start and resume modes), over fakes and MemorySaver."""

import asyncio
import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import BaseModel

from cag_estimate.graph.assembly import GraphAssembly
from cag_estimate.multiagent.build import review_state, run_multiagent
from tests.graph_fakes import TRANSCRIPT
from tests.multiagent_fakes import ALWAYS_REVIEW, ORDER, graph_for

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SECRET = "sk-secret-failure-detail"


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "run_multi_agent_script", SCRIPTS / "run_multi_agent.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeSettings(BaseModel):
    graph_model: str = "gpt-4o-mini"
    logfire_token: str | None = None


class FakeCheckpointer:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


class Harness:
    """Real graph over fakes; records what the script asked of its collaborators."""

    def __init__(self, threshold: float, assembly: GraphAssembly | None = None) -> None:
        self.checkpointer = FakeCheckpointer()
        self.graph = graph_for(*ORDER, threshold=threshold)
        self.assembly = assembly or GraphAssembly(graph=self.graph, checkpointer=self.checkpointer)
        self.observed: list[str | None] = []
        self.flushed = 0
        self.seen_models: list[str] = []

    async def build(self, settings) -> GraphAssembly:
        self.seen_models.append(settings.graph_model)
        return self.assembly


def _run(script, argv, harness: Harness):
    out, err = io.StringIO(), io.StringIO()
    code = script.main(
        argv,
        build_assembly=harness.build,
        configure=harness.observed.append,
        flush=lambda: setattr(harness, "flushed", harness.flushed + 1),
        settings=FakeSettings(),
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue(), err.getvalue()


def _transcript(tmp_path) -> Path:
    path = tmp_path / "t.txt"
    path.write_text(TRANSCRIPT, encoding="utf-8")
    return path


def _pause(harness: Harness, estimation_id: str = "e1") -> None:
    asyncio.run(run_multiagent(harness.graph, TRANSCRIPT, estimation_id))


def _state(harness: Harness, estimation_id: str = "e1") -> str:
    return asyncio.run(review_state(harness.graph, estimation_id))


def _resume_argv(*extra: str, estimation_id: str = "e1") -> list[str]:
    return ["--resume", estimation_id, *extra]


def test_parse_args_start_and_resume(script):
    start = script.parse_args(["t.txt", "--estimation-id", "e1", "--model", "m", "--out", "r.txt"])
    resume = script.parse_args(
        _resume_argv("--decision", "adjust", "--adjust", "Cart=50", "--note", "n")
    )

    assert (start.transcript, start.estimation_id, start.model) == (Path("t.txt"), "e1", "m")
    assert (resume.resume, resume.decision, resume.adjust, resume.note) == (
        "e1",
        "adjust",
        ["Cart=50"],
        "n",
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["t.txt", "--resume", "e1", "--decision", "approve"],
        ["--resume", "e1"],
        ["t.txt", "--decision", "approve"],
    ],
)
def test_incoherent_modes_exit_two(script, argv):
    with pytest.raises(SystemExit) as exc:
        script.parse_args(argv)

    assert exc.value.code == 2


def test_an_unreadable_transcript_exits_two(script, tmp_path):
    harness = Harness(0.6)

    code, out, err = _run(script, [str(tmp_path / "missing.txt")], harness)

    assert (code, out) == (2, "")
    assert "transcript" in err
    assert harness.seen_models == []


def test_start_that_pauses_exits_zero_with_the_review_block_and_the_resume_hint(script, tmp_path):
    harness = Harness(ALWAYS_REVIEW)

    code, out, err = _run(script, [str(_transcript(tmp_path)), "--estimation-id", "e1"], harness)

    assert code == 0
    assert "status: awaiting_human_review" in out
    assert "HUMAN REVIEW (waiting for a decision)" in out
    assert "--resume e1 --decision" in err
    assert harness.checkpointer.closed == 1
    assert harness.flushed == 1
    assert harness.observed == [None]
    assert _state(harness) == "paused"


def test_start_that_is_confident_exits_zero_without_a_resume_hint(script, tmp_path):
    harness = Harness(0.6)

    code, out, err = _run(script, [str(_transcript(tmp_path)), "--estimation-id", "e2"], harness)

    assert code == 0
    assert "status: validated" in out
    assert "HUMAN REVIEW" not in out
    assert "--resume" not in err
    assert "e2" in err


def test_the_report_is_written_to_out(script, tmp_path):
    harness = Harness(0.6)
    out_path = tmp_path / "report.txt"

    _, out, _ = _run(script, [str(_transcript(tmp_path)), "--out", str(out_path)], harness)

    assert out_path.read_text(encoding="utf-8") == out


def test_the_model_override_reaches_the_builder(script, tmp_path):
    harness = Harness(0.6)

    _run(script, [str(_transcript(tmp_path)), "--model", "gpt-5-mini"], harness)

    assert harness.seen_models == ["gpt-5-mini"]


@pytest.mark.parametrize(
    ("extra", "status"),
    [
        (["--decision", "approve", "--note", "ok"], "human_approved"),
        (["--decision", "adjust", "--adjust", "Auth=50"], "human_adjusted"),
        (["--decision", "reject"], "human_rejected"),
    ],
)
def test_resume_finishes_the_paused_run(script, extra, status):
    harness = Harness(ALWAYS_REVIEW)
    _pause(harness)

    code, out, err = _run(script, _resume_argv(*extra), harness)

    assert code == 0
    assert f"status: {status}" in out
    assert "HUMAN DECISION" in out
    assert "--resume" not in err
    assert harness.checkpointer.closed == 1
    assert harness.flushed == 1
    assert _state(harness) == "finished"


def test_resume_adjust_changes_the_hours(script):
    harness = Harness(ALWAYS_REVIEW)
    _pause(harness)

    _, out, _ = _run(script, _resume_argv("--decision", "adjust", "--adjust", "Auth=50"), harness)

    assert "- Auth: 50h" in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--decision", "adjust"],
        ["--decision", "approve", "--adjust", "Auth=50"],
        ["--decision", "adjust", "--adjust", "Auth"],
        ["--decision", "adjust", "--adjust", "Auth=many"],
        ["--decision", "adjust", "--adjust", "Auth=-4"],
        ["--decision", "approve", "--note", "x" * 501],
    ],
)
def test_an_invalid_decision_exits_two_before_touching_the_graph(script, extra):
    harness = Harness(ALWAYS_REVIEW)
    _pause(harness)

    code, out, err = _run(script, _resume_argv(*extra), harness)

    assert (code, out) == (2, "")
    assert err.startswith("error:")
    assert "Traceback" not in err
    assert harness.seen_models == []
    assert _state(harness) == "paused"


def test_a_missing_checkpoint_exits_one(script):
    harness = Harness(ALWAYS_REVIEW)

    code, out, err = _run(script, _resume_argv("--decision", "approve"), harness)

    assert (code, out) == (1, "")
    assert "no checkpoint for that estimation id" in err
    assert harness.checkpointer.closed == 1


def test_a_finished_run_cannot_be_resumed(script):
    harness = Harness(0.6)
    _pause(harness)

    code, out, err = _run(script, _resume_argv("--decision", "approve"), harness)

    assert (code, out) == (1, "")
    assert "the run is not paused" in err
    assert harness.checkpointer.closed == 1


@pytest.mark.parametrize("mode", ["start", "resume"])
def test_an_unavailable_assembly_exits_one_with_the_reason(script, tmp_path, mode):
    harness = Harness(0.6, assembly=GraphAssembly(reason="no_database"))
    argv = [str(_transcript(tmp_path))] if mode == "start" else _resume_argv("--decision", "reject")

    code, out, err = _run(script, argv, harness)

    assert (code, out) == (1, "")
    assert "not configured (reason: no_database)" in err
    assert harness.flushed == 1


def test_a_failing_run_exits_one_without_leaking_and_closes(script, tmp_path):
    harness = Harness(0.6)

    async def boom(*_args):
        raise RuntimeError(SECRET)

    out, err = io.StringIO(), io.StringIO()
    code = script.main(
        [str(_transcript(tmp_path))],
        build_assembly=harness.build,
        run=boom,
        configure=lambda _token: None,
        flush=lambda: None,
        settings=FakeSettings(),
        stdout=out,
        stderr=err,
    )

    assert code == 1
    assert "failed" in err.getvalue()
    assert SECRET not in err.getvalue()
    assert harness.checkpointer.closed == 1


def test_a_failing_resume_exits_one_and_closes(script):
    harness = Harness(ALWAYS_REVIEW)
    _pause(harness)

    async def boom(*_args):
        raise RuntimeError(SECRET)

    out, err = io.StringIO(), io.StringIO()
    code = script.main(
        _resume_argv("--decision", "approve"),
        build_assembly=harness.build,
        resume=boom,
        configure=lambda _token: None,
        flush=lambda: None,
        settings=FakeSettings(),
        stdout=out,
        stderr=err,
    )

    assert code == 1
    assert SECRET not in err.getvalue()
    assert harness.checkpointer.closed == 1
