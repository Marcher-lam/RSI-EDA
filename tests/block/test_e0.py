"""D99: E0 interface calibration across real B and H on an approved dev block."""

import json
from pathlib import Path

from rsi_eda.block.baseline_replay import FixedAction
from rsi_eda.block.e0 import (
    ArmEvidence,
    ArmRecord,
    BlockPreflight,
    CalibrationReport,
    Difference,
    E0Actions,
    E0Profile,
    RescoreRecord,
    run_e0,
)

_DEV = "Block2"
_PLANNED = ("Block1", "Block2", "Block3", "Block4")

ACTIONS = E0Actions(
    no_change=(),
    legal=(FixedAction(name="shift-via", op="translate", target="i0001", axis="x", delta=20),),
    illegal=(FixedAction(name="locked-layer", op="translate", target="p0", axis="x", delta=4),),
    remote_damage=(FixedAction(name="remote-bridge", op="translate", target="i0002", axis="y", delta=8),),
)


class FakeBackend:
    def __init__(
        self,
        *,
        gap_h_legal: bool = False,
        shift_h_legal: bool = False,
        gap_h_remote: bool = False,
    ) -> None:
        self.gap_h_legal = gap_h_legal
        self.shift_h_legal = shift_h_legal
        self.gap_h_remote = gap_h_remote
        self.scores: dict[str, dict[str, object]] = {}
        self.rescore_calls: list[str] = []
        self.outs: list[tuple[str, str]] = []
        self.seen_actions: dict[str, tuple[FixedAction, ...]] = {}
        self.preflights = {
            "Block1": BlockPreflight("Block1", "supported", ""),
            "Block2": BlockPreflight("Block2", "supported", ""),
            "Block3": BlockPreflight("Block3", "missing", "drc_report", missing=("drc_report",)),
            "Block4": BlockPreflight(
                "Block4", "unsupported", "nested placement",
                unsupported=("nested placement@9",),
            ),
        }

    def preflight(self, case: str) -> BlockPreflight:
        return self.preflights[case]

    def run(
        self,
        system: str,
        case: str,
        action: str,
        actions: tuple[FixedAction, ...],
        out: Path,
    ) -> ArmRecord:
        assert out.is_dir()
        self.outs.append((system, action))
        self.seen_actions[action] = actions
        if action in ("illegal", "remote_damage"):
            missing_remote = (
                self.gap_h_remote and system == "H" and action == "remote_damage"
            )
            return ArmRecord(
                positions=(("M1.S.1", "T", 1),),
                counts={"M1.S.1": 1},
                geometry_sha256="g" * 64,
                hard_status="REJECTED",
                verdict="REJECTED",
                score={"valid_repair": False, "system": system},
                duration_seconds=2.0,
                evidence_sha256=None if missing_remote else "e" * 64,
                gaps=("check_missing",) if missing_remote else (),
            )
        positions: tuple[tuple[str, str, int], ...] = (
            (("M1.S.1", "T", 1),) if action == "no_change" else ()
        )
        if action == "legal" and self.shift_h_legal:
            positions = (("M1.S.1", "U" if system == "H" else "T", 1),)
        counts = {"M1.S.1": 1} if positions else {}
        score: dict[str, object] = {
            "repair_rate": 0.0 if action == "no_change" else 1.0,
            "valid_repair": True,
            "system": system,
        }
        if action == "legal" and system == "H" and self.gap_h_legal:
            return ArmRecord(
                positions=positions,
                counts=counts,
                geometry_sha256="g" * 64,
                hard_status="PASSED",
                verdict="ADVANCE",
                score=score,
                duration_seconds=1.25,
                evidence_sha256=None,
                handoff_ref=None,
                gaps=("handoff_missing",),
            )
        ref = f"handoff-{system}-{action}"
        self.scores[ref] = dict(score)
        return ArmRecord(
            positions=positions,
            counts=counts,
            geometry_sha256="g" * 64,
            hard_status="PASSED",
            verdict="ADVANCE",
            score=score,
            duration_seconds=1.5 if system == "H" else 2.5,
            evidence_sha256="e" * 64,
            handoff_ref=ref,
        )

    def rescore(self, handoff_ref: str, out: Path) -> dict[str, object]:
        self.rescore_calls.append(handoff_ref)
        return dict(self.scores[handoff_ref])


def test_dac_e0_real(tmp_path: Path) -> None:
    backend = FakeBackend()
    profile = E0Profile(backend=backend, workdir=tmp_path / "e0")

    report = run_e0(_DEV, _PLANNED, profile, ACTIONS)

    assert isinstance(report, CalibrationReport)
    assert report.development_case == _DEV
    assert report.qualified is True
    assert report.reason == ""
    assert report.first_difference is None
    assert [item.case for item in report.preflight] == list(_PLANNED)
    by_case = {item.case: item for item in report.preflight}
    assert by_case["Block1"].status == "supported"
    assert by_case["Block2"].status == "supported"
    assert by_case["Block3"].status == "missing"
    assert by_case["Block3"].missing == ("drc_report",)
    assert by_case["Block4"].status == "unsupported"
    assert by_case["Block4"].unsupported == ("nested placement@9",)

    assert len(report.arms) == 8
    assert len({(arm.system, arm.action) for arm in report.arms}) == 8
    assert len(set(backend.outs)) == 8
    for arm in report.arms:
        assert isinstance(arm, ArmEvidence)
        assert Path(arm.out_dir).is_dir()
    durations = {(a.system, a.action): a.record.duration_seconds for a in report.arms}
    assert durations[("H", "legal")] == 1.5
    assert durations[("B", "legal")] == 2.5
    assert durations[("H", "illegal")] == 2.0
    assert durations[("B", "remote_damage")] == 2.0
    verdicts = {(a.system, a.action): a.record.verdict for a in report.arms}
    assert verdicts[("B", "illegal")] == "REJECTED"
    assert verdicts[("H", "illegal")] == "REJECTED"
    assert verdicts[("B", "remote_damage")] == "REJECTED"
    assert verdicts[("H", "remote_damage")] == "REJECTED"
    assert verdicts[("B", "legal")] == "ADVANCE"
    assert verdicts[("H", "legal")] == "ADVANCE"
    assert backend.seen_actions["legal"] == ACTIONS.legal
    assert backend.seen_actions["illegal"] == ACTIONS.illegal
    assert backend.seen_actions["remote_damage"] == ACTIONS.remote_damage

    assert len(report.rescores) == 4
    for item in report.rescores:
        assert isinstance(item, RescoreRecord)
        assert item.score_equal is True
        assert item.rescored == item.original
    assert sorted(backend.rescore_calls) == [
        "handoff-B-legal",
        "handoff-B-no_change",
        "handoff-H-legal",
        "handoff-H-no_change",
    ]
    assert report.report_path is not None
    payload = json.loads(Path(report.report_path).read_text())
    assert payload["qualified"] is True
    assert payload["counts_for_end_to_end"] is False
    assert len(payload["preflight"]) == 4
    assert len(payload["arms"]) == 8


def _report_with(tmp_path: Path, backend: FakeBackend) -> CalibrationReport:
    profile = E0Profile(backend=backend, workdir=tmp_path / "e0")
    return run_e0(_DEV, _PLANNED, profile, ACTIONS)


def test_dac_e0_mismatch(tmp_path: Path) -> None:
    missing = _report_with(tmp_path / "missing", FakeBackend(gap_h_legal=True))

    assert not missing.qualified
    assert missing.first_difference is not None
    assert isinstance(missing.first_difference, Difference)
    assert missing.first_difference.field == "evidence"
    assert "evidence" in missing.reason or "handoff" in missing.reason
    durations = {(a.system, a.action): a.record.duration_seconds for a in missing.arms}
    scores = {(a.system, a.action): a.record.score for a in missing.arms}
    assert durations[("H", "legal")] == 1.25
    assert scores[("H", "legal")]["repair_rate"] == 1.0
    assert durations[("B", "legal")] == 2.5
    assert len(missing.preflight) == 4
    assert missing.report_path is not None
    payload = json.loads(Path(missing.report_path).read_text())
    assert payload["qualified"] is False
    assert payload["first_difference"]["field"] == "evidence"

    shifted = _report_with(tmp_path / "shifted", FakeBackend(shift_h_legal=True))

    assert not shifted.qualified
    assert shifted.first_difference is not None
    assert shifted.first_difference.field == "positions"
    assert "positions" in shifted.reason
    shifted_durations = {
        (a.system, a.action): a.record.duration_seconds for a in shifted.arms
    }
    shifted_scores = {(a.system, a.action): a.record.score for a in shifted.arms}
    assert shifted_durations[("H", "legal")] == 1.5
    assert shifted_scores[("H", "legal")]["repair_rate"] == 1.0
    assert shifted_scores[("B", "legal")]["repair_rate"] == 1.0
    assert len(shifted.preflight) == 4
    b_legal = next(a for a in shifted.arms if a.system == "B" and a.action == "legal")
    h_legal = next(a for a in shifted.arms if a.system == "H" and a.action == "legal")
    assert dict(b_legal.record.counts) == dict(h_legal.record.counts) == {"M1.S.1": 1}
    assert b_legal.record.positions != h_legal.record.positions

    damaged = _report_with(tmp_path / "damaged", FakeBackend(gap_h_remote=True))

    assert not damaged.qualified
    assert damaged.first_difference is not None
    assert damaged.first_difference.field == "evidence"
    assert "evidence" in damaged.reason
    damaged_durations = {
        (a.system, a.action): a.record.duration_seconds for a in damaged.arms
    }
    damaged_scores = {
        (a.system, a.action): a.record.score for a in damaged.arms
    }
    assert damaged_durations[("H", "remote_damage")] == 2.0
    assert damaged_scores[("H", "remote_damage")]["valid_repair"] is False
    assert len(damaged.preflight) == 4
