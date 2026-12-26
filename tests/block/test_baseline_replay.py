"""D16: drive the read-only B baseline with empty experience and fixed actions."""

import json
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from rsi_eda.block.assets import inventory
from rsi_eda.block.baseline_replay import (
    BackendRun,
    BaselineProfile,
    CalibrationTrace,
    FixedAction,
    replay_b,
)

_CASE = "Block2"


def _bench(root: Path) -> Path:
    content = {
        "testcase/asap7/asap7.lydrc": b"deck-bytes",
        f"testcase/asap7/block/layout_script/{_CASE}.py": b"original-script",
        f"testcase/asap7/block/gds/{_CASE}.gds": b"original-gds",
        f"testcase/asap7/block/drc_report/{_CASE}.drc.json": b"report-bytes",
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


class FakeBackend:
    def __init__(self, complete: bool = True) -> None:
        self.source = {"src/agent.py": "a" * 64, "evaluate.py": "b" * 64}
        self.history = {"score/Block2_score.json": "c" * 64}
        self.complete = complete
        self.seen: list[tuple[str, tuple[FixedAction, ...], str]] = []

    def source_digests(self) -> dict[str, str]:
        return dict(self.source)

    def history_digests(self) -> dict[str, str]:
        return dict(self.history)

    def run(
        self,
        case: str,
        actions: tuple[FixedAction, ...],
        memory_path: Path,
        out: Path,
    ) -> BackendRun:
        memory = json.loads(memory_path.read_text())
        self.seen.append((case, actions, json.dumps(memory, sort_keys=True)))
        if not self.complete:
            return BackendRun(
                status="INCOMPLETE",
                candidate_script=None,
                candidate_gds=None,
                verdict_record=None,
                checks=None,
                costs={"api": 0, "drc": 0},
                model_calls=0,
            )
        names = ",".join(action.name for action in actions)
        script = out / "candidate.py"
        script.write_text(f"# script {names}\n")
        gds = out / "candidate.gds"
        gds.write_bytes(f"gds:{names}".encode())
        return BackendRun(
            status="COMPLETE",
            candidate_script=str(script),
            candidate_gds=str(gds),
            verdict_record={"outcome": "kept", "changed": bool(actions)},
            checks={"hard": "PASSED", "targets": 1},
            costs={"api": 0, "drc": 1, "model_calls": 0},
            model_calls=0,
            raw_conclusion={"summary": "fixed action replay"},
        )


def _profile(backend: FakeBackend) -> BaselineProfile:
    return BaselineProfile(
        case=_CASE,
        backend=backend,
        expected_source=MappingProxyType({"src/agent.py": "a" * 64, "evaluate.py": "b" * 64}),
        expected_history=MappingProxyType({"score/Block2_score.json": "c" * 64}),
    )


def test_dac_replay_no_model(tmp_path: Path) -> None:
    assets = inventory(_bench(tmp_path / "bench"), _CASE)
    backend = FakeBackend()
    profile = _profile(backend)
    fixed = FixedAction(name="shift-via", op="translate", target="i0001", axis="x", delta=20)

    empty_out = tmp_path / "replay-empty"
    empty = replay_b(assets, (), profile, empty_out)
    assert isinstance(empty, CalibrationTrace)
    assert empty.status == "COMPARABLE"
    assert empty.reason == ""
    assert empty.actions == ()
    assert empty.model_calls == 0
    assert empty.source_unchanged and empty.history_unchanged
    assert empty.comparable
    assert empty.gaps == ()
    assert empty.candidate_script_sha256 == sha256((empty_out / "candidate.py").read_bytes()).hexdigest()
    assert empty.candidate_gds_sha256 == sha256((empty_out / "candidate.gds").read_bytes()).hexdigest()
    assert dict(empty.costs) == {"api": 0, "drc": 1, "model_calls": 0}
    assert empty.conclusion == {"outcome": "kept", "changed": False}
    memory = json.loads(Path(empty.memory_path).read_text())
    assert memory == {"version": "v0", "entries": []}
    assert empty.memory_sha256 == sha256(Path(empty.memory_path).read_bytes()).hexdigest()
    assert Path(empty.trace_path).is_file()
    assert empty.trace_sha256 == sha256(Path(empty.trace_path).read_bytes()).hexdigest()

    fixed_out = tmp_path / "replay-fixed"
    one = replay_b(assets, (fixed,), profile, fixed_out)
    assert one.status == "COMPARABLE"
    assert one.actions == (fixed,)
    assert one.model_calls == 0
    assert one.source_unchanged and one.history_unchanged
    assert one.candidate_script_sha256 != empty.candidate_script_sha256
    assert one.candidate_gds_sha256 != empty.candidate_gds_sha256
    assert one.conclusion == {"outcome": "kept", "changed": True}
    assert len(backend.seen) == 2
    assert backend.seen[0][0] == _CASE and backend.seen[0][1] == ()
    assert backend.seen[1][1] == (fixed,)
    assert backend.seen[0][2] == backend.seen[1][2] == json.dumps(
        {"entries": [], "version": "v0"}, sort_keys=True
    )
    assert backend.source == {"src/agent.py": "a" * 64, "evaluate.py": "b" * 64}
    assert backend.history == {"score/Block2_score.json": "c" * 64}


def test_dac_replay_incomplete(tmp_path: Path) -> None:
    assets = inventory(_bench(tmp_path / "bench"), _CASE)
    backend = FakeBackend(complete=False)

    trace = replay_b(assets, (), _profile(backend), tmp_path / "replay-bad")

    assert trace.status == "INCOMPLETE"
    assert not trace.comparable
    assert trace.gaps
    assert any("candidate" in gap for gap in trace.gaps)
    assert "verdict" in trace.gaps
    assert trace.candidate_script_path is None
    assert trace.candidate_gds_path is None
    assert trace.conclusion is None
    assert Path(trace.trace_path).is_file()
    payload = json.loads(Path(trace.trace_path).read_text())
    assert payload["status"] == "INCOMPLETE"
    assert payload["gaps"] == list(trace.gaps)
    assert trace.model_calls == 0

    other_backend = FakeBackend()
    wrong_assets = inventory(_bench(tmp_path / "bench-other"), "Block1")
    mismatch = replay_b(
        wrong_assets, (), _profile(other_backend), tmp_path / "replay-mismatch"
    )
    assert mismatch.status == "INVALID"
    assert not mismatch.comparable
    assert mismatch.gaps == ("assets",)
    assert "assets" in mismatch.reason and "case" in mismatch.reason
    assert other_backend.seen == []
    assert mismatch.candidate_script_path is None
    assert mismatch.candidate_gds_path is None
    assert Path(mismatch.trace_path).is_file()
    mismatch_payload = json.loads(Path(mismatch.trace_path).read_text())
    assert mismatch_payload["status"] == "INVALID"
    assert mismatch_payload["gaps"] == ["assets"]
    assert mismatch.model_calls == 0
