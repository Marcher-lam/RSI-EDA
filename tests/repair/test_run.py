"""R99: run a repair from an empty store and deliver the nearest accepted draft."""

import copy
import json
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, TextIO, cast

import pytest

from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import (
    Answer,
    ApiBudget,
    RecordedDecision,
    Request,
    Session,
    ask,
)
from rsi_eda.core.geometry import Rect
from rsi_eda.memory.evidence import EvidenceReview
from rsi_eda.memory.objects import ObjectIdentity, identity_path
from rsi_eda.memory.revision import Guidance, Match, Revision, revision_to_bytes
from rsi_eda.memory.snapshot import (
    Snapshot,
    SnapshotEntry,
    manifest_bytes,
    snapshot_manifest,
)
from rsi_eda.memory.view import FrozenView, ViewPolicy, export_view
from rsi_eda.repair.diagnose import Opening, RepairBudget
from rsi_eda.repair.initial import (
    Assignment,
    InitialReport,
    MarkerView,
    TaskTarget,
)
from rsi_eda.repair.run import (
    Delivery,
    Delivered,
    RepairBinding,
    RepairReplay,
    RepairResult,
    replay,
    run_repair,
)
from rsi_eda.runtime.budget import Charge, Ledger, Resource, reserve
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.tools.expand import CONDITIONS, Candidate, Condition
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import Limits, Parent, draft_identity
from rsi_eda.tools.rules import RuleBundle, RuleEntry

_ORIGINAL = "p" * 64
_RULES = RuleBundle(
    "b" * 64, "v1", {"S.1": RuleEntry("shapes left of B keep 30 from it", "DBU")}
)
_QUOTAS: dict[Resource, int] = {
    "api": 12,
    "program": 12,
    "preview": 24,
    "measure": 24,
    "drc": 4,
}


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    *,
    y0: int = 0,
    y1: int = 18,
    datatype: int = 3,
    editable: bool = False,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=71,
        datatype=datatype,
        bounds=Rect(x0, y0, x1, y1),
        editable=editable,
    )


def _block(b_left: int = 117) -> dict[str, ObjectView]:
    """§7.2 的三矩形、右侧邻居 R，以及 B 下面的通孔 V。A、B、R 获准编辑。"""
    return {
        "A": _shape("A", 0, 90, editable=True),
        "C": _shape("C", 30, 88),
        "B": _shape("B", b_left, b_left + 90, editable=True),
        "R": _shape("R", 215, 300, editable=True),
        "V": _shape("V", 150, 160, y0=4, y1=14, datatype=5),
    }


@dataclass(frozen=True)
class _Position:
    rule: str
    key: str
    bounds: Rect
    multiplicity: int = 1
    layer: int | None = 71
    datatype: int | None = 3


@dataclass(frozen=True)
class _Report:
    verification_id: str
    report_sha256: str
    status: str
    reason: str
    markers: tuple[MarkerView, ...]


class Bench:
    """A controlled backend: two spacing rules, a read-back, a delivery of bytes."""

    def __init__(
        self,
        *,
        b_left: int = 117,
        tight: bool = False,
        corrupt: bool = False,
        stray: bool = False,
        broken: BaseException | None = None,
        bounds: Rect | None = None,
        settled: Callable[[Candidate], frozenset[Condition]] | None = None,
    ) -> None:
        self.objects = _block(b_left)
        self.tight = tight
        self.corrupt = corrupt
        self.stray = stray
        self.broken = broken
        self.bounds = bounds
        self.settled = settled
        self.read: list[Candidate] = []
        self.checked: list[Candidate] = []
        self.delivered: list[Parent] = []

    def _positions(self, objects: Mapping[str, ObjectView]) -> tuple[_Position, ...]:
        """S.1: the shapes left of B keep 30 from B. S.2: R keeps 10 from B."""
        found: list[_Position] = []
        left = max(objects["A"].bounds.x1, objects["C"].bounds.x1)
        edge = objects["B"].bounds.x0
        if edge - left < 30:
            found.append(_Position("S.1", f"B@{edge}", self._between(left, edge)))
        near = objects["R"].bounds.x0
        far = objects["B"].bounds.x1
        if self.tight and near - far < 10:
            found.append(_Position("S.2", f"R@{near}", self._between(far, near)))
        if self.stray:
            found.append(_Position("S.1", "B@999", Rect(900, 0, 999, 18)))
        return tuple(found)

    @staticmethod
    def _between(one: int, other: int) -> Rect:
        """The span between two edges, in whichever order they are."""
        return Rect(min(one, other), 0, max(one, other) + 1, 18)

    def _report(self, objects: Mapping[str, ObjectView]) -> _Report:
        positions = self._positions(objects)
        said = ";".join(f"{one.rule}@{one.key}" for one in positions)
        digest = sha256(said.encode()).hexdigest()
        return _Report(f"v-{digest[:12]}", digest, "VERIFIED", "", positions)

    def opening(self) -> Opening:
        return Opening(
            parent=Parent(_ORIGINAL, self.objects),
            report=self._report(self.objects),
            rules=_RULES,
            bounds=self.bounds,
        )

    def settles(self, candidate: Candidate) -> frozenset[Condition]:
        if self.settled is not None:
            return self.settled(candidate)
        return frozenset(CONDITIONS)

    def check(self, candidate: Candidate) -> Verification:
        self.checked.append(candidate)
        if self.broken is not None:
            raise self.broken

        def facts(objects: Mapping[str, ObjectView]) -> tuple[MarkerFact, ...]:
            return tuple(
                MarkerFact(one.rule, one.key, one.multiplicity)
                for one in self._positions(objects)
            )

        return Verification(
            status="VERIFIED",
            reason="",
            parent_digest=candidate.parent.digest,
            revision=candidate.draft.revision,
            candidate_facts=facts(candidate.draft.objects),
            parent_facts=facts(self.objects),
            hard_status="PASSED",
            hard_items=(),
        )

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        self.read.append(candidate)
        self.objects = dict(candidate.draft.objects)
        digest = draft_identity(candidate.draft)
        return Opening(
            parent=Parent(digest, self.objects),
            report=self._report(self.objects),
            rules=_RULES,
        )

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        self.delivered.append(parent)
        out.mkdir(parents=True, exist_ok=True)
        target = out / "final.gds"
        target.write_text("corrupt" if self.corrupt else parent.digest, encoding="utf-8")
        status: Delivery = "ORIGINAL" if parent.digest == _ORIGINAL else "DELIVERED"
        digest = target.read_text(encoding="utf-8")
        return Delivered(status=status, digest=digest, report_sha256=report.report_sha256)


class _Scripted:
    """A service that answers from a list."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        raw = self.answers.pop(0)

        def waiting() -> Answer:
            return Answer(raw=raw, usage={"input": 12, "output": 7})

        return waiting


class Recorded:
    """The Actor as a recording: each answer goes through R10, in the same ledger."""

    def __init__(self, *answers: str) -> None:
        self.session = Session(_Scripted(*answers), "frozen-model@v1")
        self.shown: list[str] = []

    def __call__(
        self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act"
    ) -> RecordedDecision:
        self.shown.append(visible_input)
        return ask(self.session, visible_input, budget, phase=phase)


def _budget(**changes: object) -> RepairBudget:
    """A repair budget that may edit, booked in a fresh task ledger."""
    options: dict[str, object] = dict(
        ledger=Ledger("task", _QUOTAS),
        charge=Charge(
            resource="api",
            run_id="run-1",
            task_id="task-1",
            revision=1,
            attempt_id=1,
            event_id="task-1",
            purpose="repair",
        ),
        program=ProgramLimits(
            source_bytes=8192,
            nodes=2000,
            steps=2000,
            depth=16,
            calls=32,
            values=400_000,
            seconds=60.0,
        ),
        view=Limits(relations=256, objects=12),
        edits=True,
    )
    options.update(changes)
    return RepairBudget(**cast(Any, options))


def _view(kind: Literal["empty", "text"] = "empty", entries: int = 0) -> FrozenView:
    """A frozen view L22 exports: an empty store, or a snapshot it excludes entries of.

    The snapshot is built here with a self-consistent manifest rather than
    stored, so L08 storage verification is not needed.
    """
    rows: list[SnapshotEntry] = []
    for number in range(1, entries + 1):
        name = f"exp-{number:06d}"
        value = Revision(
            format_version=1,
            experience_id=name,
            revision=1,
            previous_revision=None,
            status="recommended",
            match=Match(
                rule_bundle="asap7-config-a",
                physical_relation="spacing",
                topology="same_net_overlapping_metal",
                required_observations=(),
            ),
            guidance=Guidance(
                claim="claim", procedure=("step",), recheck=("recheck",)
            ),
            skill_refs=(),
            evidence_refs=(),
            change_reason="first entry",
        )
        rows.append(
            SnapshotEntry(
                experience_id=name,
                revision=1,
                path=identity_path(ObjectIdentity("experience", name, 1)),
                sha256=sha256(revision_to_bytes(value)).hexdigest(),
                value=value,
            )
        )
    manifest = snapshot_manifest(
        parent_snapshot_id=None,
        entries=[
            {
                "experience_id": row.experience_id,
                "revision": row.revision,
                "path": row.path,
                "sha256": row.sha256,
            }
            for row in rows
        ],
    )
    snapshot_id = cast(str, manifest["snapshot_id"])
    snapshot = Snapshot(
        format_version=1,
        snapshot_id=snapshot_id,
        parent_snapshot_id=None,
        entries=tuple(rows),
        skills=(),
        path=identity_path(ObjectIdentity("snapshot", snapshot_id)),
        sha256=sha256(manifest_bytes(manifest)).hexdigest(),
    )
    return export_view(
        snapshot,
        ViewPolicy(kind=kind),
        EvidenceReview(facts=(), problems=(), publishable=True),
    )


def _binding(
    *rules: str, strategy: str = "target_strict", **changes: object
) -> RepairBinding:
    """What a run is bound to: the task's identity, its targets, recorded decisions."""
    targets = tuple(TaskTarget(f"R{number}", rule) for number, rule in enumerate(rules))
    options: dict[str, object] = dict(
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        assignment=Assignment(
            experience="empty", strategy=cast(Any, strategy), targets=targets
        ),
        decisions="recorded",
        view=_view(),
    )
    options.update(changes)
    return RepairBinding(**cast(Any, options))


def _move(name: str, delta: int, target: str, *, apply: bool = True) -> str:
    """A recorded answer that moves one shape by ``delta`` and asks for verification."""
    side = "right" if delta > 0 else "left"
    answer: dict[str, object] = {
        "program": f"edit(id='{name}', side='{side}', delta={abs(delta)})\nverify()\n",
        "edit": {
            "target": target,
            "checkpoint": f"{name} is where the report puts it",
            "parameters": {f"{name}.delta": "the rule"},
            "expected": f"{name} moves {delta}",
            "recheck": ["spacing to the neighbours"],
        },
    }
    if apply:
        answer["submit"] = True
    return json.dumps(answer)


def _stop(reason: str) -> str:
    return json.dumps({"stop": reason})


def _markers(result: RepairResult) -> list[str]:
    report = cast(_Report, result.trace.report)
    return [f"{one.rule}@{one.key}" for one in report.markers]


def _short_of(what: Condition) -> Callable[[Candidate], frozenset[Condition]]:
    """A backend's word on candidates: the first has every condition, the next lacks one."""
    answers = [frozenset(CONDITIONS), frozenset(CONDITIONS) - {what}]

    def settles(candidate: Candidate) -> frozenset[Condition]:
        return answers.pop(0) if answers else frozenset(CONDITIONS)

    return settles


def test_real_no_memory(tmp_path: Path) -> None:
    fixing = _move("B", 4, "S.1@B@117")

    # 清零：目标消掉了，交付的是最近接受的那一稿。
    bench = Bench()
    result = run_repair(
        _binding("S.1"), Recorded(fixing), bench, _budget(), tmp_path / "cleared"
    )

    assert (result.outcome, result.reason) == (
        "COMPLETED",
        "every target is gone from the accepted report",
    ), result
    assert (result.decisions, result.backflow) == ("recorded", False)
    assert result.delivered.status == "DELIVERED"
    assert result.delivered.digest == result.parent_digest != _ORIGINAL
    assert result.parent_digest == result.trace.parent.digest
    assert result.report_sha256 == result.trace.report.report_sha256
    delivered = (tmp_path / "cleared" / "final.gds").read_text(encoding="utf-8")
    assert delivered == result.parent_digest
    assert (result.cost.model_calls, result.cost.replays) == (0, 1)
    assert result.cost.charged == {"api": 1, "program": 1, "preview": 1, "drc": 1}
    assert result.cost.completed == {"api": 1, "program": 1, "preview": 1, "drc": 1}
    assert result.archive == tmp_path / "cleared" / "repair-record.json"
    record = json.loads(result.archive.read_text(encoding="utf-8"))
    assert (record["schema"], record["decisions"], record["backflow"]) == (
        "rsi-eda-repair-record-v1",
        "recorded",
        False,
    )
    assert (record["view"]["kind"], record["view"]["entries"]) == ("empty", [])

    # 部分改善：整块模式下修好一处、另一处还在，交付的仍是接受过的那一稿。
    bench = Bench(tight=True)
    actor = Recorded(_move("B", 4, "S.1@B@117"), _stop("the rest is fine"))
    result = run_repair(
        _binding(strategy="block_progress"), actor, bench, _budget(), tmp_path / "partial"
    )
    assert result.outcome == "PARTIAL"
    assert result.reason == "the Actor stopped: the rest is fine"
    assert result.delivered.status == "DELIVERED"
    assert result.delivered.digest == result.parent_digest
    sent = cast(Candidate, result.trace.rounds[0].candidate)
    assert result.parent_digest == draft_identity(sent.draft)
    assert _markers(result) == ["S.2@R@215"]

    # 未修复：一稿都没接受，原图原样交回。
    bench = Bench()
    actor = Recorded(_move("A", 4, "S.1@B@117"), _stop("no idea"))
    result = run_repair(_binding("S.1"), actor, bench, _budget(), tmp_path / "unrepaired")
    assert (result.outcome, result.trace.accepted) == ("UNREPAIRED", 0)
    assert (result.delivered.status, result.delivered.digest) == ("ORIGINAL", _ORIGINAL)
    assert result.parent_digest == _ORIGINAL
    assert (tmp_path / "unrepaired" / "final.gds").read_text(encoding="utf-8") == _ORIGINAL
    assert (bench.read, len(bench.checked)) == ([], 1)

    # 无需修复：原图上目标已不在，不问模型。
    bench = Bench(b_left=121)
    actor = Recorded()
    result = run_repair(_binding("S.1"), actor, bench, _budget(), tmp_path / "clean")
    assert (result.outcome, result.delivered.status) == ("NO_REPAIR", "ORIGINAL")
    assert (result.trace.rounds, actor.shown, result.cost.charged) == ((), [], {})


_VOLATILE = ("frozen", "usage", "seconds")


def record_events(result: RepairResult) -> list[dict[str, Any]]:
    """The events of a run's record, in order."""
    record = json.loads(result.archive.read_text(encoding="utf-8"))
    return cast(list[dict[str, Any]], record["events"])


def _rewritten(archive: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Change the record under ``archive`` as ``change`` says, leaving everything else."""
    record = json.loads(archive.read_text(encoding="utf-8"))
    change(record)
    archive.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def test_failed_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binding = _binding(strategy="block_progress")
    first = _move("B", 4, "S.1@B@117")

    # 第一稿接受；第二稿把 R 挪到 B 身上，检查在新的位置报违规——保留第一稿。
    bench = Bench(tight=True)
    actor = Recorded(first, _move("R", -20, "S.2@R@215"), _stop("enough"))

    result = run_repair(binding, actor, bench, _budget(), tmp_path / "failed")

    assert (result.outcome, result.trace.accepted) == ("PARTIAL", 1), result
    kept = result.trace.rounds[0]
    assert kept.accepted and kept.read is not None, result
    assert result.parent_digest == kept.read.parent.digest == result.delivered.digest
    assert (result.delivered.status, result.delivered.digest != _ORIGINAL) == (
        "DELIVERED",
        True,
    )
    second = result.trace.rounds[1]
    assert second.verdict is not None and second.accepted is False and second.read is None
    assert (second.verdict.decision, second.verdict.reason) == ("REJECTED", "new_location")
    assert (len(bench.read), len(bench.checked)) == (1, 2)
    assert _markers(result) == ["S.2@R@215"]
    assert bench.delivered == [result.trace.parent]
    taken = next(one for one in record_events(result) if one["kind"] == "accept")
    assert taken["markers"] == [["S.2", "R@215", 1, [211, 0, 216, 18], 71, 3]], taken
    checks = [one for one in record_events(result) if one["kind"] == "check"]
    changed = [(one["removed"], one["added"], one["retained"]) for one in checks]
    assert changed == [(1, 0, 1), (1, 1, 0)], checks
    # 证据原样入档：裁决（移除、新增、保留）就是从这两份位置数算出来的。
    facts_of = [one["evidence"] for one in checks]
    assert [(one["candidate_facts"], one["parent_facts"]) for one in facts_of] == [
        ([["S.2", "R@215", 1]], [["S.1", "B@117", 1], ["S.2", "R@215", 1]]),
        ([["S.2", "R@195", 1]], [["S.2", "R@215", 1]]),
    ], checks

    # 离线回放：只读档案、不碰网络，结论与原事件一致。
    def refuse(*args: object, **options: object) -> None:
        raise AssertionError("the network was touched")

    monkeypatch.setattr(socket, "socket", refuse)
    again = replay(result.archive.parent)
    assert again == RepairReplay(ok=True, reason="the record agrees with itself"), again

    # 篡改结论、事件、账目或交付：报出第一处不一致。
    def second_ask(said: dict[str, Any]) -> None:
        ask = next(
            one for one in said["events"] if one["kind"] == "ask" and one["round"] == 2
        )
        ask["parent"] = "x" * 64

    def outcome(name: str) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["result"].__setitem__("outcome", name)

    def in_result(name: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["result"].__setitem__(name, value)

    def in_cost(name: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["cost"].__setitem__(name, value)

    def in_count(name: str, count: int) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["cost"][name].__setitem__("drc", count)

    def in_delivery(name: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["delivery"].__setitem__(name, value)

    def in_view(entries: list[str]) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["view"].__setitem__("entries", entries)

    pristine = result.archive.read_text(encoding="utf-8")
    for change, difference in (
        (outcome("COMPLETED"), "violations left by a COMPLETED task"),
        (outcome("UNREPAIRED"), "acceptances of an unrepaired task"),
        (in_result("accepted", 3), "accepted: recorded 3"),
        (in_result("formal_checks", 7), "formal checks: recorded 7"),
        (second_ask, "the parent of round 2"),
        (
            in_delivery("digest", "x" * 64),
            "the outcome of a run whose delivery is not what stands",
        ),
        (in_count("charged", 5), "charged: recorded"),
        (outcome("INVALID"), "the outcome of a run that delivered"),
        (in_result("parent", "x" * 64), "the parent that stands"),
        (in_result("report", "x" * 64), "the report that stands"),
        (in_result("left", []), "what is left"),
        (outcome("NO_REPAIR"), "the outcome of a task that was ready"),
        (in_count("completed", 9), "completed: recorded"),
        (in_count("not_started", 1), "not_started: recorded"),
        (in_cost("failed", {"drc": 1}), "failed: recorded"),
        (in_cost("model_calls", 1), "what the api charge was"),
        (
            in_delivery("status", "ORIGINAL"),
            "the outcome of a run whose delivery is not what stands",
        ),
        (lambda said: said.__setitem__("backflow", True), "backflow: recorded True"),
        (in_view(["E7"]), "the experience the run read"),
    ):
        _rewritten(result.archive, change)
        broken = replay(result.archive.parent)
        assert broken.ok is False
        assert broken.reason == "the record does not agree with itself"
        assert broken.difference.startswith(difference), broken
        result.archive.write_text(pristine, encoding="utf-8")
    assert replay(result.archive.parent).ok is True
    _rewritten(result.archive, lambda said: said.__setitem__("schema", "someone-else-v9"))
    assert replay(result.archive.parent).ok is False

    # 一稿都没接受的记录说成了完成或部分改善：接受次数对不上。
    undone = Recorded(_stop("nothing to try"))
    bare = run_repair(binding, undone, Bench(tight=True), _budget(), tmp_path / "undone")
    assert (bare.outcome, bare.trace.accepted) == ("UNREPAIRED", 0), bare
    pristine = bare.archive.read_text(encoding="utf-8")
    for name, difference in (
        ("COMPLETED", "acceptances of a COMPLETED task"),
        ("PARTIAL", "acceptances of a PARTIAL task"),
    ):
        _rewritten(bare.archive, outcome(name))
        broken = replay(bare.archive.parent)
        assert broken.ok is False, broken
        assert broken.difference.startswith(difference), broken
        bare.archive.write_text(pristine, encoding="utf-8")

    # 开发回流默认关闭；工作区里只有交付的文件与档案，没有写给任何经验库。
    record = json.loads(result.archive.read_text(encoding="utf-8"))
    assert (result.backflow, record["backflow"]) == (False, False)
    with pytest.raises(ValueError):
        replace(binding, backflow=True)
    written = sorted(path.name for path in (tmp_path / "failed").iterdir())
    assert written == ["final.gds", "repair-record.json"]


def test_a_record_nested_past_reading_is_said_not_raised(tmp_path: Path) -> None:
    # 档案嵌套得读不动：回放说它读不成，不把解释器的递归错误抛给调用方。
    deep = tmp_path / "deep"
    deep.mkdir()
    nested = "[" * 200_000 + "]" * 200_000
    (deep / "repair-record.json").write_text(nested, encoding="utf-8")

    found = replay(deep)

    assert (found.ok, found.reason) == (False, "the record cannot be read as one")
    assert found.difference == "repair-record.json: RecursionError"


def test_a_record_that_is_not_there_is_not_replayed(tmp_path: Path) -> None:
    lost = replay(tmp_path / "nowhere")

    assert (lost.ok, lost.reason) == (False, "the record cannot be read as one")
    assert lost.difference == "repair-record.json: FileNotFoundError"
    (tmp_path / "nowhere").mkdir()
    (tmp_path / "nowhere" / "repair-record.json").write_text("{not json", encoding="utf-8")
    assert replay(tmp_path / "nowhere").ok is False


def test_a_candidate_short_of_connectivity_evidence_keeps_the_first(tmp_path: Path) -> None:
    # 第二稿在局部看不出毛病，可是连通的证据缺失：不送验，第一稿照旧是最后接受稿。
    bench = Bench(tight=True, settled=_short_of("connectivity"))
    budget = _budget()
    actor = Recorded(
        _move("B", 4, "S.1@B@117"), _move("R", 10, "S.2@R@215"), _stop("enough")
    )

    result = run_repair(
        _binding(strategy="block_progress"), actor, bench, budget, tmp_path / "short"
    )

    assert (result.outcome, result.trace.accepted) == ("PARTIAL", 1), result
    second = result.trace.rounds[1]
    looked = second.expansion
    assert looked is not None and looked.unsettled == ("connectivity",), result
    assert (second.verdict, len(bench.checked)) == (None, 1)
    assert budget.ledger.balance("drc").charged == 1
    kept = result.trace.rounds[0].read
    assert kept is not None and result.delivered.digest == kept.parent.digest
    assert replay(tmp_path / "short").ok is True


def test_the_api_charge_is_named_by_where_the_decisions_came_from(tmp_path: Path) -> None:
    fixing = _move("B", 4, "S.1@B@117")

    taped = run_repair(
        _binding("S.1"), Recorded(fixing), Bench(), _budget(), tmp_path / "tape"
    )
    wired = run_repair(
        replace(_binding("S.1"), decisions="live"),
        Recorded(fixing),
        Bench(),
        _budget(),
        tmp_path / "wire",
    )

    assert (taped.outcome, wired.outcome) == ("COMPLETED", "COMPLETED")
    assert (taped.decisions, wired.decisions) == ("recorded", "live")
    assert (taped.cost.model_calls, taped.cost.replays) == (0, 1)
    assert (wired.cost.model_calls, wired.cost.replays) == (1, 0)
    origins = []
    for one in (taped, wired):
        record = json.loads(one.archive.read_text(encoding="utf-8"))
        origins.append(record["decisions"])
    assert origins == ["recorded", "live"]
    assert replay(tmp_path / "wire").ok is True


class _Misdelivering(Bench):
    """A backend that delivers other bytes than the parent's, or none at all."""

    def __init__(self, *, losing: bool = False) -> None:
        super().__init__()
        self.losing = losing

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        if self.losing:
            raise OSError("disk gone")
        out.mkdir(parents=True, exist_ok=True)
        (out / "final.gds").write_text("some older file", encoding="utf-8")
        return Delivered(
            status="DELIVERED",
            digest="some older file",
            report_sha256=report.report_sha256,
        )


def test_a_delivery_that_is_not_what_stands_makes_the_run_invalid(tmp_path: Path) -> None:
    # 交付的字节不是最近接受稿：明确报无效，不拿更旧的文件顶替；回放同样得出无效。
    fixing = _move("B", 4, "S.1@B@117")
    result = run_repair(
        _binding("S.1"), Recorded(fixing), _Misdelivering(), _budget(), tmp_path / "other"
    )

    said = "the delivered bytes are not the nearest accepted candidate: "
    said += "nothing older is delivered in its place"
    assert (result.outcome, result.reason) == ("INVALID", said), result
    assert (result.delivered.status, result.delivered.digest) == (
        "DELIVERED",
        "some older file",
    )
    assert result.trace.accepted == 1 and result.parent_digest != result.delivered.digest
    assert replay(tmp_path / "other") == RepairReplay(
        ok=True, reason="the record agrees with itself"
    )

    # 原图也没交对：同样无效。
    leaving = Recorded(_stop("leave it"))
    nothing = run_repair(
        _binding("S.1"), leaving, _Misdelivering(), _budget(), tmp_path / "none"
    )
    original = "the delivered bytes are not the original image"
    verdict = (nothing.outcome, nothing.reason, nothing.trace.accepted)
    assert verdict == ("INVALID", original, 0), nothing
    assert replay(tmp_path / "none").ok is True
    # 顶替的旧文件不留在交付的位置上：工作区里没有 final.gds。
    for name in ("other", "none"):
        left_behind = sorted(path.name for path in (tmp_path / name).iterdir())
        assert left_behind == ["invalid.gds", "repair-record.json"], left_behind
    stale = (tmp_path / "other" / "invalid.gds").read_text(encoding="utf-8")
    assert stale == "some older file"

    # 后端交不出来。
    lost = run_repair(
        _binding("S.1"),
        Recorded(fixing),
        _Misdelivering(losing=True),
        _budget(),
        tmp_path / "broken",
    )
    assert (lost.outcome, lost.delivered.status) == ("INVALID", "INVALID"), lost
    assert lost.reason == "the backend could not deliver: OSError: disk gone", lost.reason
    # 模型问了、程序跑了、预演做了，交付没有做成：账目分得清。
    spent = {"api": 1, "program": 1, "preview": 1, "drc": 1}
    assert lost.cost.charged == spent and lost.cost.completed == spent
    assert (lost.cost.failed, lost.cost.not_started) == ({}, {})
    said = json.loads(lost.archive.read_text(encoding="utf-8"))["delivery"]
    assert said == {
        "status": "INVALID",
        "digest": "",
        "report_sha256": None,
        "reason": "the backend could not deliver: OSError: disk gone",
    }
    assert replay(tmp_path / "broken").ok is True
    left_behind = [path.name for path in (tmp_path / "broken").iterdir()]
    assert left_behind == ["repair-record.json"]

    def say_completed(said: dict[str, Any]) -> None:
        said["result"].__setitem__("outcome", "COMPLETED")

    _rewritten(lost.archive, say_completed)
    prefix = "the outcome of a run nothing was delivered for"
    worked_out = replay(tmp_path / "broken")
    assert (worked_out.ok, worked_out.difference.startswith(prefix)) == (False, True)


class _Misworded(Bench):
    """A backend that delivers the parent's bytes under the wrong word."""

    def __init__(self, status: Delivery, another_report: bool = False) -> None:
        super().__init__()
        self.status = status
        self.another_report = another_report

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        said = "another report" if self.another_report else report.report_sha256
        return Delivered(status=self.status, digest=parent.digest, report_sha256=said)


def test_a_delivery_under_the_wrong_word_is_not_an_acceptance(tmp_path: Path) -> None:
    fixing = _move("B", 4, "S.1@B@117")
    for backend, why in (
        (
            _Misworded("DELIVERED", another_report=True),
            "the delivered report is not the report",
        ),
        (
            _Misworded("ORIGINAL"),
            "the delivered bytes are not the nearest accepted candidate",
        ),
    ):
        result = run_repair(
            _binding("S.1"), Recorded(fixing), backend, _budget(), tmp_path / why[:16]
        )
        assert (result.outcome, result.trace.accepted) == ("INVALID", 1), result
        assert result.reason.startswith(why), result.reason
        assert replay(result.archive.parent).ok is True

    # 没接受过却说是交付了修复稿：也不是。
    leaving = Recorded(_stop("leave it"))
    said = run_repair(
        _binding("S.1"), leaving, _Misworded("DELIVERED"), _budget(), tmp_path / "boast"
    )
    assert (said.outcome, said.reason) == (
        "INVALID",
        "the delivered bytes are not the original image",
    ), said
    assert replay(said.archive.parent).ok is True


def test_the_run_refuses_what_it_cannot_stand_on(tmp_path: Path) -> None:
    template = _binding("S.1")
    empty = _view()
    for changes in (
        {"run_id": " "},
        {"task_id": ""},
        {"revision": -1},
        {"attempt_id": -1},
        {"decisions": "maybe"},
        {"backflow": True},
        {"view": _view("text", entries=1)},
        {"view": _view("text")},
        {"view": replace(empty, view_id="f" * 64)},
        {"view": replace(empty, visible_sha256="f" * 64)},
    ):
        with pytest.raises(ValueError):
            replace(template, **cast(Any, changes))
    assert (empty.view_id, empty.kind, empty.entries, len(empty.view_id)) == (
        empty.view_id,
        "empty",
        (),
        64,
    )

    # 工作区里已经有一份档案：不覆盖，也不花一分钱。
    budget = _budget()
    actor = Recorded(_move("B", 4, "S.1@B@117"))
    bench = Bench()
    run_repair(template, actor, bench, budget, tmp_path / "twice")

    again = Recorded(_move("B", 4, "S.1@B@117"))
    fresh = Bench()
    with pytest.raises(FileExistsError):
        run_repair(template, again, fresh, budget, tmp_path / "twice")
    assert (len(actor.shown), len(bench.read), again.shown) == (1, 1, [])
    assert (fresh.checked, fresh.delivered) == ([], [])


def test_the_cost_counts_only_what_this_run_booked(tmp_path: Path) -> None:
    # 调用方按 D12 的定案在同一本账上先记了初态检查（一笔 drc）：
    # 这次运行的 cost 与 spend 不算它。
    budget = _budget()
    initial = Charge(
        resource="drc",
        run_id="caller",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id="initial",
        purpose="initial",
    )
    permit = reserve(budget.ledger, initial)
    permit.start(lambda timeout: None)
    permit.complete()
    result = run_repair(
        _binding("S.1"),
        Recorded(_move("B", 4, "S.1@B@117")),
        Bench(),
        budget,
        tmp_path / "shared",
    )

    assert result.outcome == "COMPLETED", result
    mine = {"api": 1, "program": 1, "preview": 1, "drc": 1}
    assert (result.cost.charged, result.cost.completed) == (mine, mine)
    spent = [one for one in record_events(result) if one["kind"] == "spend"]
    assert "initial" not in {one["event_id"] for one in spent}
    assert budget.ledger.balance("drc").charged == 2
    assert replay(tmp_path / "shared").ok is True


def test_the_run_is_booked_under_its_binding(tmp_path: Path) -> None:
    # 账上的题号、修订、尝试号取自绑定；事件号沿用预算给的抬头。
    budget = _budget()
    charge = replace(
        budget.charge,
        run_id="someone-else",
        task_id="t-9",
        revision=7,
        attempt_id=3,
        event_id="case-3",
    )
    budget = replace(budget, charge=charge)
    binding = replace(
        _binding("S.1"), run_id="run-7", task_id="task-7", revision=2, attempt_id=5
    )

    result = run_repair(
        binding, Recorded(_move("B", 4, "S.1@B@117")), Bench(), budget, tmp_path / "bound"
    )

    assert result.outcome == "COMPLETED", result
    requests = [event.request for event in budget.ledger.events]
    whose = {(one.run_id, one.task_id, one.revision, one.attempt_id) for one in requests}
    assert whose == {("run-7", "task-7", 2, 5)}
    asked = {one.event_id for one in requests if one.resource == "api"}
    assert asked == {"case-3:1.act"}
    record = json.loads(result.archive.read_text(encoding="utf-8"))
    held = record["binding"]
    identity = (held["run_id"], held["task_id"], held["revision"], held["attempt_id"])
    assert identity == ("run-7", "task-7", 2, 5), held


def test_the_view_is_the_empty_one_l22_exported(tmp_path: Path) -> None:
    # 视图是 L22 导出的空库视图：快照里的条目全部排除留审计，身份与内容摘要重核通过才收。
    view = _view("empty", entries=1)
    assert [(one.experience_id, one.revision) for one in view.excluded] == [
        ("exp-000001", 1)
    ]
    result = run_repair(
        _binding("S.1", view=view),
        Recorded(_move("B", 4, "S.1@B@117")),
        Bench(),
        _budget(),
        tmp_path / "exported",
    )

    assert result.outcome == "COMPLETED", result
    held = _record_of(result)["view"]
    assert (held["view_id"], held["kind"], held["source_snapshot_id"]) == (
        view.view_id,
        "empty",
        view.source_snapshot_id,
    )
    assert held["excluded"] == [
        ["exp-000001", 1, "empty view policy excludes all experiences"]
    ]
    assert held["permitted_revisions"] == [] and held["entries"] == []
    assert held["visible_sha256"] == view.visible_sha256
    assert replay(tmp_path / "exported").ok is True


def test_what_the_record_holds(tmp_path: Path) -> None:
    asked = _move("B", 4, "S.1@B@117", apply=False)
    actor = Recorded(asked, json.dumps({"submit": True}))
    budget = _budget()
    result = run_repair(_binding("S.1"), actor, Bench(), budget, tmp_path / "told")
    record = json.loads(result.archive.read_text(encoding="utf-8"))

    assert record["binding"]["assignment"] == {
        "experience": "empty",
        "strategy": "target_strict",
        "targets": [["R0", "S.1", None, 1]],
    }
    opening = sha256(b"S.1@B@117").hexdigest()
    assert record["start"] == {
        "parent": _ORIGINAL,
        "report": opening,
        "verification_id": f"v-{opening[:12]}",
        "status": "VERIFIED",
        "reason": "",
        "markers": [["S.1", "B@117", 1, [90, 0, 118, 18], 71, 3]],
        "left": ["S.1@B@117"],
    }
    view = _view()
    assert record["view"] == {
        "view_id": view.view_id,
        "kind": "empty",
        "source_snapshot_id": view.source_snapshot_id,
        "source_snapshot_sha256": view.source_snapshot_sha256,
        "policy_version": "1",
        "permitted_revisions": [],
        "entries": [],
        "visible_sha256": view.visible_sha256,
        "skill_whitelist": [],
        "excluded": [],
    }
    events = record["events"]
    kinds = [one["kind"] for one in events]
    assert kinds[:6] == ["ask", "program", "expansion", "check", "submit", "accept"]
    assert set(kinds[6:]) == {"spend"}
    assert [one["seq"] for one in events] == list(range(1, len(events) + 1))
    first_ask = events[0]
    said = {name: first_ask[name] for name in first_ask if name not in _VOLATILE}
    assert said == {
        "seq": 1,
        "kind": "ask",
        "round": 1,
        "parent": _ORIGINAL,
        "event_id": "task-1:1.act",
        "outcome": "ANSWERED",
        "decision": "edit",
        "submit": False,
        "reason": "",
        "response": asked,
    }
    assert len(first_ask["frozen"]) == 64 and isinstance(first_ask["seconds"], float)
    bookings = [one for one in events[6:] if one["event_id"] == first_ask["event_id"]]
    assert first_ask["frozen"] == actor.session.frozen.digest
    assert (first_ask["usage"], first_ask["seconds"]) == (
        {"input": 12, "output": 7},
        bookings[-1]["seconds"],
    )
    program = events[1]
    assert (program["round"], program["outcome"], program["reason"]) == (1, "COMPLETED", "")
    calls = program["calls"]
    assert [one["tool"] for one in calls] == ["edit", "verify"]
    assert calls[0]["keywords"] == {"id": "B", "side": "right", "delta": 4}
    assert calls[0]["arguments"] == [] and "reason" not in calls[0]["reply"]
    assert calls[0]["reply"]["value"] == {"revision": "1", "moved": ["B"]}
    assert calls[1]["reply"]["outcome"] == "done"
    assert calls[1]["reply"]["reason"] == "locked for the Runtime to verify"
    assert events[2] == {
        "seq": 3,
        "kind": "expansion",
        "round": 1,
        "outcome": "READY_TO_VERIFY",
        "exit_reason": "",
        "gaps": [],
        "unsettled": [],
        "blockers": [],
        "looks": [],
    }
    check = events[3]
    verdict = (check["decision"], check["reason"], check["removed"], check["added"])
    assert verdict == ("ADVANCE", "target_removed", 1, 0)
    assert check["retained"] == 0
    assert events[4] == {
        "seq": 5,
        "kind": "submit",
        "round": 1,
        "event_id": "task-1:1.submit",
        "outcome": "ANSWERED",
        "decision": "submit",
        "reason": "",
        "response": '{"submit": true}',
        "usage": {"input": 12, "output": 7},
    }
    standing = cast(str, result.report_sha256)
    assert events[5] == {
        "seq": 6,
        "kind": "accept",
        "round": 1,
        "parent": result.parent_digest,
        "report": standing,
        "verification_id": f"v-{standing[:12]}",
        "status": "VERIFIED",
        "reason": "",
        "markers": [],
        "left": [],
    }
    settled = [(one["resource"], one["state"]) for one in events[6:]]
    assert ("drc", "completed") in settled and ("api", "charged") in settled
    # 两问（行动阶段与提交阶段）、一段程序、一次预演、一次正式检查。
    assert record["cost"]["charged"] == {"api": 2, "program": 1, "preview": 1, "drc": 1}
    assert record["delivery"] == {
        "status": "DELIVERED",
        "digest": result.parent_digest,
        "report_sha256": result.report_sha256,
        "reason": "",
    }
    assert record["result"] == {
        "outcome": "COMPLETED",
        "reason": "every target is gone from the accepted report",
        "parent": result.parent_digest,
        "report": result.report_sha256,
        "accepted": 1,
        "formal_checks": 1,
        "left": [],
    }
    spends: list[tuple[object, ...]] = [
        (
            one["resource"],
            one["event_id"],
            one["purpose"],
            one["state"],
            one["reason"],
            one["seconds"],
        )
        for one in events[6:]
    ]
    booked: list[tuple[object, ...]] = [
        (
            one.request.resource,
            one.request.event_id,
            one.request.purpose,
            one.state,
            one.reason,
            one.elapsed_seconds,
        )
        for one in budget.ledger.events
    ]
    assert spends == booked
    json.dumps(record)
    # 费用是副本，改它动不了结果。
    with pytest.raises(TypeError):
        result.cost.charged["api"] = 99  # type: ignore[index]

    # 按位置给的参数原样记下；没答上的那一问带着原因。
    reading = json.dumps({"program": "text = rule('S.1')\n"})
    short = replace(_budget(), ledger=Ledger("task", {**_QUOTAS, "api": 1}))
    mum = Recorded(reading, reading)
    cut = run_repair(_binding("S.1"), mum, Bench(), short, tmp_path / "cut")
    assert (cut.outcome, cut.cost.replays) == ("UNREPAIRED", 1), cut
    told = json.loads(cut.archive.read_text(encoding="utf-8"))["events"]
    assert told[1]["calls"][0]["arguments"] == ["S.1"]
    # 只读的程序没有依据可写。
    assert told[1]["basis"] is None
    unpaid = "the task cannot pay for this call: task exhausted api"
    second_ask = {name: told[2][name] for name in told[2] if name not in _VOLATILE}
    assert second_ask == {
        "seq": 3,
        "kind": "ask",
        "round": 2,
        "parent": _ORIGINAL,
        "event_id": "task-1:2.act",
        "outcome": "NOT_BOOKED",
        "decision": None,
        "submit": None,
        "reason": unpaid,
        "response": None,
    }
    assert replay(cut.archive.parent).ok is True


def test_only_declared_targets_count_as_what_is_left(tmp_path: Path) -> None:
    # 严格目标：声明的目标清零就算完成；报告里另有一条不是本题目标的旧违例，不算「还剩」。
    bench = Bench(tight=True)
    actor = Recorded(_move("B", 4, "S.1@B@117"))

    result = run_repair(_binding("S.1"), actor, bench, _budget(), tmp_path / "strict")

    assert (result.outcome, result.trace.accepted) == ("COMPLETED", 1), result
    assert _markers(result) == ["S.2@R@215"] and result.trace.left == ()
    assert replay(tmp_path / "strict").ok is True


def test_a_clean_task_asked_nothing_however_it_is_told(tmp_path: Path) -> None:
    clean = run_repair(
        _binding("S.1"), Recorded(), Bench(b_left=121), _budget(), tmp_path / "asked"
    )
    assert (clean.outcome, clean.delivered.status) == ("NO_REPAIR", "ORIGINAL"), clean
    stood = "the outcome of a task that stood NO_REPAIR at the start"

    def as_(name: str) -> Callable[[dict[str, Any]], None]:
        return lambda said: said["result"].__setitem__("outcome", name)

    for name in ("UNREPAIRED", "COMPLETED", "TARGET_UNCLEAR"):
        assert _finding(clean, as_(name)).startswith(stood)
    assert replay(clean.archive.parent).ok is True


def test_a_task_that_cannot_be_told_apart_delivers_the_original(tmp_path: Path) -> None:
    bench = Bench(stray=True)
    actor = Recorded()

    result = run_repair(_binding("S.1"), actor, bench, _budget(), tmp_path / "unclear")

    said = (result.outcome, result.delivered.status, result.delivered.digest)
    assert said == ("TARGET_UNCLEAR", "ORIGINAL", _ORIGINAL), result
    assert (actor.shown, result.trace.rounds, result.cost.charged) == ([], (), {})
    assert replay(tmp_path / "unclear").ok is True


def test_a_formal_check_that_could_not_start_is_priced_apart(tmp_path: Path) -> None:
    # 检查没启动：额度照扣，记成未启动，不算完成也不算失败。
    bench = Bench(broken=RuntimeError("klayout died"))
    fixing = _move("B", 4, "S.1@B@117")
    result = run_repair(
        _binding("S.1"), Recorded(fixing), bench, _budget(), tmp_path / "late"
    )

    assert result.outcome == "UNVERIFIED", result
    used = {"api": 1, "program": 1, "preview": 1}
    assert result.cost.charged == {**used, "drc": 1}
    assert result.cost.completed == used
    assert (result.cost.failed, result.cost.not_started) == ({}, {"drc": 1})
    delivered = (result.delivered.status, result.delivered.digest)
    assert delivered == ("ORIGINAL", _ORIGINAL)
    assert replay(tmp_path / "late").ok is True


def _expansion_of(result: RepairResult, turn: int) -> dict[str, Any]:
    """How the looking went in one turn, as the record tells it."""
    told = [one for one in record_events(result) if one["kind"] == "expansion"]
    return next(one for one in told if one["round"] == turn)


def test_how_the_looking_went_is_written_down(tmp_path: Path) -> None:
    # 缺哪一项证据、缺口去了哪里、看到了什么阻碍：补查的结论都写下。
    actor = Recorded(
        _move("B", 4, "S.1@B@117"), _move("R", 10, "S.2@R@215"), _stop("enough")
    )
    binding = _binding(strategy="block_progress")
    bench = Bench(tight=True, settled=_short_of("connectivity"))
    short = run_repair(binding, actor, bench, _budget(), tmp_path / "s")
    looked = _expansion_of(short, 2)
    assert looked == {
        "seq": looked["seq"],
        "kind": "expansion",
        "round": 2,
        "outcome": "INSUFFICIENT",
        "exit_reason": "",
        "gaps": [],
        "unsettled": ["connectivity"],
        "blockers": [],
        "looks": [],
    }, looked

    far_actor = Recorded(_move("B", 500, "S.1@B@117", apply=False), _stop("leave"))
    far = run_repair(_binding("S.1"), far_actor, Bench(), _budget(), tmp_path / "far")
    looked = _expansion_of(far, 1)
    assert (looked["outcome"], looked["exit_reason"], looked["gaps"]) == (
        "READY_TO_VERIFY",
        "no_progress",
        ["reaches_window_right"],
    ), looked
    # 一眼又一眼往右扩，缺口始终没关上：每一眼都留着它。
    looks = looked["looks"]
    assert looks[0][:3] == ["reaches_window_right", "right", 200], looks
    assert [one[-1] for one in looks] == [["reaches_window_right"]] * len(looks), looks

    outside = Recorded(_move("B", 4, "S.1@B@117"), _stop("blocked"))
    edge = Rect(0, 0, 210, 18)
    out = run_repair(
        _binding("S.1"), outside, Bench(bounds=edge), _budget(), tmp_path / "out"
    )
    looked = _expansion_of(out, 1)
    assert (looked["outcome"], looked["exit_reason"], looked["blockers"]) == (
        "LOCAL_BLOCKER",
        "blocker",
        ["out_of_bounds"],
    ), looked
    for one in (short, far, out):
        assert replay(one.archive.parent).ok is True, one
    # 连通缺证没有对应的查询：一眼也没翻。
    assert _expansion_of(short, 2)["looks"] == []


def test_a_truncated_looking_turns_a_page_before_the_check(tmp_path: Path) -> None:
    # 视图只装得下一组关系：第一眼被截断，补查翻一页才看全；翻的每一眼都入档。
    narrow = replace(_budget(), view=Limits(relations=1, objects=12))
    fixing = _move("B", 4, "S.1@B@117")
    result = run_repair(
        _binding("S.1"), Recorded(fixing), Bench(), narrow, tmp_path / "page"
    )

    assert (result.outcome, result.trace.accepted) == ("COMPLETED", 1), result
    looked = _expansion_of(result, 1)
    assert (looked["outcome"], looked["gaps"]) == ("READY_TO_VERIFY", []), looked
    # 那一眼：为哪个缺口翻、往哪边扩、扩多远，添了多少对象、层、关系，还剩什么缺口。
    assert looked["looks"] == [["relations_truncated", None, 0, 0, 1, 5, []]], looked
    assert result.trace.formal_checks == 1
    assert replay(tmp_path / "page").ok is True


def test_a_refused_program_is_written_down_with_its_reason(tmp_path: Path) -> None:
    # 程序被拒：停下的原因与那一声拒绝都写下，第二问付不起的原因也写下。
    denied = Recorded(_move("C", 4, "S.1@B@117"))
    short = replace(_budget(), ledger=Ledger("task", {**_QUOTAS, "api": 1}))

    result = run_repair(_binding("S.1"), denied, Bench(), short, tmp_path / "denied")

    assert result.outcome == "UNREPAIRED", result
    events = record_events(result)
    ran = result.trace.rounds[0].program
    assert ran is not None and ran.outcome == "REFUSED"
    why = "edit refused: C may not be edited"
    assert (events[1]["outcome"], events[1]["reason"]) == ("REFUSED", why), events[1]
    assert events[1]["calls"] == [
        {
            "tool": "edit",
            "arguments": [],
            "keywords": {"id": "C", "side": "right", "delta": 4},
            "reply": {"outcome": "refused", "reason": "C may not be edited"},
        }
    ], events[1]
    unpaid = "the task cannot pay for this call: task exhausted api"
    assert (events[2]["outcome"], events[2]["reason"]) == ("NOT_BOOKED", unpaid), events[2]
    assert replay(result.archive.parent).ok is True


def _record_of(result: RepairResult) -> dict[str, Any]:
    """The run's record, as it was written."""
    said: object = json.loads(result.archive.read_text(encoding="utf-8"))
    return cast(dict[str, Any], said)


def _finding(result: RepairResult, change: Callable[[dict[str, Any]], None]) -> str:
    """What a replay makes of the record once ``change`` has tampered with it."""
    pristine = result.archive.read_text(encoding="utf-8")
    _rewritten(result.archive, change)
    found = replay(result.archive.parent).difference
    result.archive.write_text(pristine, encoding="utf-8")
    return found


class _Wordless(Exception):
    """An exception that cannot say what it is."""

    def __str__(self) -> str:
        raise RuntimeError("no words for it")


class _Leaving(Bench):
    """A backend whose delivery leaves by the back door."""

    def __init__(self, wrong: BaseException) -> None:
        super().__init__()
        self.wrong = wrong

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        raise self.wrong


def test_a_delivery_that_leaves_by_the_back_door_still_ends_in_a_record(
    tmp_path: Path,
) -> None:
    # 交付时后端直接退出，或抛出一个说不出话的异常：运行照样记成无效，账目都在档案里。
    fixing = _move("B", 4, "S.1@B@117")
    for name, wrong, said in (
        ("exit", SystemExit(3), "the backend could not deliver: SystemExit: 3"),
        ("mute", _Wordless(), "the backend could not deliver: _Wordless: "),
    ):
        out = tmp_path / name
        result = run_repair(
            _binding("S.1"), Recorded(fixing), _Leaving(wrong), _budget(), out
        )

        assert (result.outcome, result.delivered.status) == ("INVALID", "INVALID"), name
        assert result.reason == said, result.reason
        assert (result.trace.accepted, result.cost.charged["drc"]) == (1, 1)
        assert replay(out).ok is True, name
        assert [path.name for path in out.iterdir()] == ["repair-record.json"]


def test_a_record_is_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 档案写到一半磁盘满了：不留半份档案冒充记录，回放说它读不成。
    def half(said: object, stream: TextIO, *args: object, **options: object) -> None:
        stream.write('{"schema": ')
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("rsi_eda.repair.run.json.dump", half)
    out = tmp_path / "cut"
    fixing = _move("B", 4, "S.1@B@117")
    with pytest.raises(OSError, match="No space left"):
        run_repair(_binding("S.1"), Recorded(fixing), Bench(), _budget(), out)

    assert (out / "repair-record.json").exists() is False
    lost = replay(out)
    assert (lost.ok, lost.reason) == (False, "the record cannot be read as one")
    left = sorted(path.name for path in out.iterdir())
    assert left == ["final.gds", "repair-record.json.writing"], left


def test_the_answers_and_the_evidence_are_written_down(tmp_path: Path) -> None:
    # 决策原话、程序源码、检查所依据的证据、闸门、规则包与带时区的时间都入档。
    asked = _move("B", 4, "S.1@B@117", apply=False)
    actor = Recorded(asked, json.dumps({"submit": True}))
    result = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "told")
    record = _record_of(result)
    events = record_events(result)

    answer, ran, submit = events[0], events[1], events[4]
    source = "edit(id='B', side='right', delta=4)\nverify()\n"
    assert (answer["event_id"], answer["response"]) == ("task-1:1.act", asked)
    assert len(answer["frozen"]) == 64 and isinstance(answer["seconds"], float)
    assert isinstance(answer["usage"], dict)
    assert ran["source"] == source
    assert ran["basis"] == {
        "target": "S.1@B@117",
        "checkpoint": "B is where the report puts it",
        "parameters": {"B.delta": "the rule"},
        "expected": "B moves 4",
        "recheck": ["spacing to the neighbours"],
    }
    applying = ("task-1:1.submit", '{"submit": true}')
    assert (submit["event_id"], submit["response"]) == applying
    check = events[3]
    sent = cast(Candidate, result.trace.rounds[0].candidate)
    assert check["parent"] == _ORIGINAL and check["draft"] == draft_identity(sent.draft)
    assert (check["draft_revision"], check["lineage"]) == (
        "1",
        [[_ORIGINAL, "1", check["draft"]]],
    )
    assert check["evidence"] == {
        "status": "VERIFIED",
        "reason": "",
        "parent_digest": _ORIGINAL,
        "revision": "1",
        "hard_status": "PASSED",
        "hard_items": [],
        "candidate_facts": [],
        "parent_facts": [["S.1", "B@117", 1]],
    }
    kept = events[5]
    assert kept["markers"] == [] and (kept["status"], kept["reason"]) == ("VERIFIED", "")
    assert record["start"]["markers"] == [["S.1", "B@117", 1, [90, 0, 118, 18], 71, 3]]
    started = record["start"]
    assert (started["status"], started["left"]) == ("VERIFIED", ["S.1@B@117"])
    assert record["task"] == {
        "status": "READY",
        "policy": {"strategy": "target_strict", "targets": [["S.1", "B@117"]]},
        "rules": {"bundle_sha256": "b" * 64, "version": "v1"},
    }
    assert (record["edits"], record["attempts"]) == (
        True,
        [[_ORIGINAL, "1", check["draft"]]],
    )
    spent = events[-1]
    under = (spent["run_id"], spent["task_id"], spent["revision"], spent["attempt_id"])
    assert under == ("run-1", "task-1", 1, 1)
    assert datetime.fromisoformat(spent["at"]).utcoffset() is not None
    assert record["binding"]["assignment"]["targets"] == [["R0", "S.1", None, 1]]
    assert replay(tmp_path / "told").ok is True

    # 闸门关着的运行，档案里也这么记。
    shut = replace(_budget(), edits=False)
    closed = run_repair(
        _binding("S.1"), Recorded(), Bench(b_left=121), shut, tmp_path / "shut"
    )
    assert _record_of(closed)["edits"] is False


def _event(said: dict[str, Any], kind: str, turn: int) -> dict[str, Any]:
    found = next(
        one for one in said["events"] if one["kind"] == kind and one["round"] == turn
    )
    return cast(dict[str, Any], found)


def test_the_verdicts_are_judged_again(tmp_path: Path) -> None:
    # 裁决按档案里的证据重判：改了裁决、添了一次接受、多问了一句提交，回放都报出来。
    actor = Recorded(
        _move("B", 4, "S.1@B@117"), _move("R", -20, "S.2@R@215"), _stop("enough")
    )
    bench = Bench(tight=True)
    result = run_repair(
        _binding(strategy="block_progress"), actor, bench, _budget(), tmp_path / "again"
    )
    assert (result.outcome, result.trace.accepted) == ("PARTIAL", 1), result

    def judged(said: dict[str, Any]) -> None:
        _event(said, "check", 2)["decision"] = "ADVANCE"

    def taken(said: dict[str, Any]) -> None:
        extra = copy.deepcopy(_event(said, "accept", 1))
        extra["round"] = 2
        said["events"].append(extra)
        said["result"]["accepted"] = 2

    def asked_twice(said: dict[str, Any]) -> None:
        said["events"].append(
            {"seq": 99, "kind": "submit", "round": 1, "decision": "submit"}
        )

    def no_ask(said: dict[str, Any]) -> None:
        said["events"].remove(_event(said, "ask", 2))

    def no_history(said: dict[str, Any]) -> None:
        said["attempts"] = []

    def other_draft(said: dict[str, Any]) -> None:
        _event(said, "check", 1)["draft"] = "x" * 64

    def other_left(said: dict[str, Any]) -> None:
        said["result"]["left"] = ["S.9@nowhere"]
        _event(said, "accept", 1)["left"] = ["S.9@nowhere"]

    def undeclared(said: dict[str, Any]) -> None:
        said["decisions"] = "maybe"

    for change, difference in (
        (judged, "the verdict of round 2"),
        (taken, "the acceptance of round 2"),
        (asked_twice, "the submit asked for in round 1"),
        (no_ask, "the ask of round 2"),
        (no_history, "the history the check of round 1 was sent with"),
        (other_draft, "the draft the check of round 1 names"),
        (other_left, "what round 1 left"),
        (undeclared, "where the decisions came from"),
    ):
        found = _finding(result, change)
        assert found.startswith(difference), found
    assert replay(result.archive.parent).ok is True


def test_an_acceptance_needs_the_application_that_asked_for_it(tmp_path: Path) -> None:
    # 程序没带提交申请、接受靠的是提交那一问：把那一问从档案里抹掉，接受就没了来由。
    actor = Recorded(_move("B", 4, "S.1@B@117", apply=False), json.dumps({"submit": True}))
    result = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "apply")

    def unasked(said: dict[str, Any]) -> None:
        said["events"] = [one for one in said["events"] if one["kind"] != "submit"]

    found = _finding(result, unasked)
    assert found.startswith("the acceptance of round 1"), found


def test_the_task_is_classified_again_on_the_start_report(tmp_path: Path) -> None:
    # 分流按档案里的起点报告重做：无需修复、目标不明、未验证三种结论各有来由。
    clean = run_repair(
        _binding("S.1"), Recorded(), Bench(b_left=121), _budget(), tmp_path / "clean"
    )
    unclear = run_repair(
        _binding("S.1"), Recorded(), Bench(stray=True), _budget(), tmp_path / "stray"
    )
    undone = run_repair(
        _binding("S.1"), Recorded(_stop("nothing")), Bench(), _budget(), tmp_path / "none"
    )
    assert (clean.outcome, unclear.outcome, undone.outcome) == (
        "NO_REPAIR",
        "TARGET_UNCLEAR",
        "UNREPAIRED",
    )
    broken = ["S.1", "B@117", 1, [90, 0, 118, 18], 71, 3]

    def put_back(said: dict[str, Any]) -> None:
        said["start"]["markers"].append(broken)

    def as_(said: dict[str, Any], name: str) -> None:
        said["result"]["outcome"] = name

    assert _finding(clean, put_back).startswith("how the task stood at the start")
    stood = "the outcome of a task that stood "
    assert _finding(unclear, lambda said: as_(said, "UNREPAIRED")).startswith(
        stood + "TARGET_UNCLEAR"
    )
    assert _finding(clean, lambda said: as_(said, "TARGET_UNCLEAR")).startswith(
        stood + "NO_REPAIR"
    )
    assert _finding(undone, lambda said: as_(said, "TARGET_UNCLEAR")).startswith(
        "the outcome of a task that was ready"
    )

    def other_policy(said: dict[str, Any]) -> None:
        said["task"]["policy"]["targets"].append(["S.9", "nowhere"])

    def an_ask(said: dict[str, Any]) -> None:
        said["events"].append(
            {"seq": 99, "kind": "ask", "round": 1, "parent": _ORIGINAL, "submit": False}
        )

    found = _finding(undone, other_policy)
    assert found.startswith("the policy the task was bound by"), found
    found = _finding(clean, an_ask)
    assert found.startswith("asks of a task that stood NO_REPAIR at the start"), found

    def a_check_too(said: dict[str, Any]) -> None:
        an_ask(said)
        said["events"].append({"seq": 98, "kind": "check", "round": 1})

    found = _finding(clean, a_check_too)
    assert found.startswith("a formal check on a task that was never ready"), found


def test_what_is_left_is_read_off_the_reports_again(tmp_path: Path) -> None:
    undone = run_repair(
        _binding("S.1"), Recorded(_stop("nothing")), Bench(), _budget(), tmp_path / "left"
    )

    def emptied(said: dict[str, Any]) -> None:
        said["start"]["left"] = []
        said["result"]["left"] = []

    assert _finding(undone, emptied).startswith("what was left at the start")


def test_the_view_and_every_booking_are_the_run_s_own(tmp_path: Path) -> None:
    result = run_repair(
        _binding("S.1"),
        Recorded(_move("B", 4, "S.1@B@117")),
        Bench(),
        _budget(),
        tmp_path / "own",
    )

    def other_view(said: dict[str, Any]) -> None:
        said["view"]["view_id"] = "someone-else-s-full-store"

    def other_digest(said: dict[str, Any]) -> None:
        said["view"]["visible_sha256"] = "f" * 64

    def other_excluded(said: dict[str, Any]) -> None:
        said["view"]["excluded"].append(["E7", 1, "excluded"])

    def entries_not_a_list(said: dict[str, Any]) -> None:
        said["view"]["entries"] = 0

    def other_run(said: dict[str, Any]) -> None:
        said["binding"]["run_id"] = "someone-else"

    def other_task(said: dict[str, Any]) -> None:
        next(one for one in said["events"] if one["kind"] == "spend")["task_id"] = "t-9"

    def other_attempt(said: dict[str, Any]) -> None:
        next(one for one in said["events"] if one["kind"] == "spend")["attempt_id"] = 9

    for change in (other_view, other_digest, other_excluded, entries_not_a_list):
        assert _finding(result, change).startswith("the experience the run read")
    assert _finding(result, other_run).startswith("the booking task-1:1.act: recorded")
    assert _finding(result, other_task).startswith("the booking task-1:1.act")
    assert _finding(result, other_attempt).startswith("the booking task-1:1.act")


def test_a_task_with_nothing_to_start_on_ends_before_the_first_ask(tmp_path: Path) -> None:
    # 程序一分额度也没有：不问模型就停，记成未修复；回放认得这种停法。
    broke = replace(_budget(), ledger=Ledger("task", {**_QUOTAS, "program": 0}))
    actor = Recorded(_move("B", 4, "S.1@B@117"))

    result = run_repair(_binding("S.1"), actor, Bench(), broke, tmp_path / "broke")

    assert (result.outcome, result.trace.accepted) == ("UNREPAIRED", 0), result
    assert (result.trace.rounds, actor.shown) == ((), [])
    assert result.reason == "no budget for a program: none left", result.reason
    assert replay(tmp_path / "broke").ok is True

    def as_unverified(said: dict[str, Any]) -> None:
        said["result"]["outcome"] = "UNVERIFIED"

    found = _finding(result, as_unverified)
    assert found.startswith("asks of an unverified task"), found


class _Misbound(Bench):
    """A backend whose formal check names a parent the candidate was not bound to."""

    def check(self, candidate: Candidate) -> Verification:
        return replace(super().check(candidate), parent_digest="x" * 64)


def test_a_check_that_names_another_parent_is_no_verdict(tmp_path: Path) -> None:
    fixing = _move("B", 4, "S.1@B@117")
    result = run_repair(
        _binding("S.1"), Recorded(fixing), _Misbound(), _budget(), tmp_path / "misbound"
    )

    said = "the formal check names another parent or revision than the candidate's"
    assert (result.outcome, result.trace.accepted) == ("UNVERIFIED", 0), result
    assert result.reason == said, result.reason
    checked = [one for one in record_events(result) if one["kind"] == "check"]
    named = (checked[0]["parent"], checked[0]["evidence"]["parent_digest"])
    assert named == (_ORIGINAL, "x" * 64) and checked[0]["decision"] is None, checked
    assert (result.delivered.status, result.delivered.digest) == ("ORIGINAL", _ORIGINAL)
    # 答复原样入档，回放同样不把它当成裁决。
    assert replay(tmp_path / "misbound").ok is True


class _Dropping(Bench):
    """A backend whose formal check goes away after the first one."""

    def check(self, candidate: Candidate) -> Verification:
        if self.checked:
            raise ConnectionError("the checker went away")
        return super().check(candidate)


class _Unreadable(Bench):
    """A backend whose read-back of an accepted candidate is no verified report."""

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        opening = super().read_back(candidate, verification)
        report = replace(cast(_Report, opening.report), status="UNVERIFIED")
        return replace(opening, report=cast(InitialReport, report))


def test_an_acceptance_that_cannot_be_read_back_is_no_acceptance(tmp_path: Path) -> None:
    # G2 让推进、Actor 也申请了提交，可是读回的报告不是已验证的报告：不算接受，原图交回。
    fixing = _move("B", 4, "S.1@B@117")
    result = run_repair(
        _binding("S.1"), Recorded(fixing), _Unreadable(), _budget(), tmp_path / "unread"
    )

    said = "the read-back of the accepted candidate is not a verified report: UNVERIFIED"
    assert (result.outcome, result.trace.accepted) == ("UNVERIFIED", 0), result
    assert result.reason == said, result.reason
    assert (result.delivered.status, result.delivered.digest) == ("ORIGINAL", _ORIGINAL)
    checked = [one for one in record_events(result) if one["kind"] == "check"]
    assert (len(checked), checked[0]["decision"]) == (1, "ADVANCE"), checked
    # 该来的接受没来：回放认得这是读回失败，只许结论是未验证。
    assert replay(tmp_path / "unread").ok is True

    def as_completed(said: dict[str, Any]) -> None:
        said["result"]["outcome"] = "COMPLETED"

    found = _finding(result, as_completed)
    prefix = "the acceptance that did not come in round 1"
    assert found.startswith(prefix), found


def test_the_connection_dropping_after_an_acceptance_keeps_the_first(
    tmp_path: Path,
) -> None:
    # 第一稿接受后正式检查断连：不是几何裁决，记成未验证，第一稿照旧交付。
    actor = Recorded(
        _move("B", 4, "S.1@B@117"), _move("R", 10, "S.2@R@215"), _stop("enough")
    )
    bench = _Dropping(tight=True)
    budget = _budget()
    result = run_repair(
        _binding(strategy="block_progress"), actor, bench, budget, tmp_path / "dropped"
    )

    assert (result.outcome, result.trace.accepted) == ("UNVERIFIED", 1), result
    said = "the formal check came to nothing: it could not start: "
    assert result.reason == said + "ConnectionError: the checker went away", result.reason
    kept = result.trace.rounds[0].read
    assert kept is not None and result.parent_digest == kept.parent.digest
    delivered = (result.delivered.status, result.delivered.digest)
    assert delivered == ("DELIVERED", kept.parent.digest)
    assert (result.cost.completed["drc"], result.cost.not_started) == (1, {"drc": 1})
    assert replay(tmp_path / "dropped").ok is True


def test_the_budget_running_out_after_an_acceptance_keeps_the_first(tmp_path: Path) -> None:
    # 第一稿用掉了最后一次正式检查的额度：第二稿不送验，第一稿照旧交付。
    actor = Recorded(
        _move("B", 4, "S.1@B@117"), _move("R", -20, "S.2@R@215"), _stop("enough")
    )
    budget = replace(_budget(), ledger=Ledger("task", {**_QUOTAS, "drc": 1}))
    result = run_repair(
        _binding(strategy="block_progress"),
        actor,
        Bench(tight=True),
        budget,
        tmp_path / "spent",
    )

    kept = result.trace.rounds[0].read
    assert (result.outcome, result.trace.accepted) == ("PARTIAL", 1), result
    assert result.trace.formal_checks == budget.ledger.balance("drc").charged == 1
    assert result.reason.startswith("no budget for the formal check"), result.reason
    assert kept is not None and result.delivered.digest == kept.parent.digest
    assert replay(tmp_path / "spent").ok is True


def test_an_edit_after_the_verify_changes_nothing(tmp_path: Path) -> None:
    # 验证之后程序接着改稿：被拒；送验与接受的都是锁定的那一稿（旧证据用不上）。
    answer = json.loads(_move("B", 4, "S.1@B@117"))
    answer["program"] += "edit(id='B', side='right', delta=4)\n"
    result = run_repair(
        _binding("S.1"), Recorded(json.dumps(answer)), Bench(), _budget(), tmp_path / "late"
    )

    calls = record_events(result)[1]["calls"]
    assert [one["reply"]["outcome"] for one in calls] == ["done", "done", "refused"]
    shut = "the edit stage of this program is closed: verify ended it"
    assert calls[2]["reply"]["reason"] == shut, calls[2]
    sent = cast(Candidate, result.trace.rounds[0].candidate)
    assert (result.outcome, result.parent_digest) == (
        "COMPLETED",
        draft_identity(sent.draft),
    )
    assert sent.draft.objects["B"].bounds == Rect(121, 0, 211, 18)
    assert replay(tmp_path / "late").ok is True


def test_replay_respects_explicit_submit_false(tmp_path: Path) -> None:
    # G2 允许推进，提交阶段明确拒绝，下一轮仍在原图上停止。
    out = tmp_path / "declined"
    bench = Bench()
    declined = json.dumps({"submit": False})
    actor = Recorded(_move("B", 4, "S.1@B@117", apply=False), declined, _stop("keep original"))
    result = run_repair(_binding("S.1"), actor, bench, _budget(), out)

    first, second = result.trace.rounds
    assert first.verdict is not None and first.verdict.advance
    assert first.submit is not None and first.submit.decision is not None
    assert first.submit.decision.kind == "submit" and first.submit.decision.submit is False
    assert not first.accepted and first.read is None and second.parent == _ORIGINAL
    assert (result.outcome, result.reason) == ("UNREPAIRED", "the Actor stopped: keep original")
    assert (result.trace.accepted, result.trace.formal_checks) == (0, 1)
    assert len(bench.checked) == 1 and not bench.read
    assert result.delivered.status == "ORIGINAL"
    assert result.delivered.digest == result.parent_digest == _ORIGINAL
    assert (out / "final.gds").read_text(encoding="utf-8") == _ORIGINAL
    assert _markers(result) == ["S.1@B@117"]
    assert result.report_sha256 == sha256(b"S.1@B@117").hexdigest()
    assert (result.cost.model_calls, result.cost.replays) == (0, 3)
    assert result.cost.charged == result.cost.completed == {
        "api": 3, "program": 1, "preview": 1, "drc": 1,
    }

    record = _record_of(result)
    assert _event(record, "ask", 1)["submit"] is False
    assert _event(record, "submit", 1)["response"] == declined
    assert _event(record, "ask", 2)["decision"] == "stop"
    assert not any(event["kind"] == "accept" for event in record["events"])
    original = replay(out)
    assert original.ok, original.difference

    # 只改提交回复，原先没有接受事件的轨迹就不再自洽。
    def reversed_answer(said: dict[str, Any]) -> None:
        _event(said, "submit", 1)["response"] = json.dumps({"submit": True})

    assert _finding(result, reversed_answer)
    assert replay(out).ok


def test_submission_must_agree_with_its_response_and_outcome(tmp_path: Path) -> None:
    actor = Recorded(_move("B", 4, "S.1@B@117", apply=False),
                     json.dumps({"submit": False}), _stop("done"))
    run = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "declined")
    assert replay(run.archive.parent).ok

    for name, substitute in (("decision", "stop"), ("outcome", "EXPIRED"),
                             ("response", '{"submit": 0}'), ("response", "invalid")):
        def alter(record: dict[str, Any]) -> None:
            _event(record, "submit", 1)[name] = substitute

        assert _finding(run, alter), name


def test_declined_submit_event_cannot_disappear(tmp_path: Path) -> None:
    for i, answer in enumerate(('{"submit": false}', 'not JSON', _stop("decline"))):
        actor = Recorded(_move("B", 4, "S.1@B@117", apply=False), answer, _stop("done"))
        result = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / str(i))
        assert result.trace.accepted == 0 and replay(result.archive.parent).ok

        def remove(record: dict[str, Any]) -> None:
            record["events"].remove(_event(record, "submit", 1))

        assert _finding(result, remove)


def test_duplicate_submission_not_silently_overwritten(tmp_path: Path) -> None:
    actor = Recorded(_move("B", 4, "S.1@B@117", apply=False), '{"submit": true}')
    result = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "accepted")
    assert result.trace.accepted == 1 and replay(result.archive.parent).ok

    def duplicate(record: dict[str, Any]) -> None:
        record["events"].append(copy.deepcopy(_event(record, "submit", 1)))

    assert _finding(result, duplicate)


def test_application_flag_must_match_the_original_edit(tmp_path: Path) -> None:
    actor = Recorded(_move("B", 4, "S.1@B@117", apply=True))
    result = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "accepted")
    assert result.trace.accepted == 1 and replay(result.archive.parent).ok

    def remove_request(record: dict[str, Any]) -> None:
        _event(record, "ask", 1)["response"] = _move("B", 4, "S.1@B@117", apply=False)

    assert _finding(result, remove_request)


@pytest.mark.parametrize("fault", ("stop", "accept", "ask_id", "new_id", "spent", "shift",
                                   "early", "late", "moved", "duplicate_ask",
                                   "duplicate_check", "duplicate_accept", "kind"))
def test_submit_replay_requires_ordered_original_decisions_and_bookings(tmp_path: Path, fault: str) -> None:
    original = _move("B", 4, "S.1@B@117", apply=False)
    decline = fault in ("stop", "accept", "late", "kind")
    answer = json.dumps({"submit": not decline})
    actor = Recorded(original, answer, _stop("done"))
    run = run_repair(_binding("S.1"), actor, Bench(corrupt=fault == "accept"),
                     _budget(), tmp_path / fault)
    assert replay(run.archive.parent).ok
    assert run.trace.accepted == int(not decline)
    if fault == "accept":
        assert run.outcome == "INVALID"

    def change(record: dict[str, Any]) -> None:
        ask = _event(record, "ask", 1)
        put = _event(record, "submit", 1)
        events = record["events"]
        if fault == "stop":
            put.update(response=_stop("end"), decision="stop")
        elif fault == "accept":
            put["response"] = json.dumps({"submit": True})
        elif fault in ("ask_id", "new_id"):
            put["event_id"] = ask["event_id"] if fault == "ask_id" else "foreign"
        elif fault == "spent":
            for event in events:
                if event["kind"] == "spend" and event["event_id"] == put["event_id"]:
                    event["purpose"] = "act"
        elif fault == "shift":
            ask["response"] = _move("B", 5, "S.1@B@117", apply=False)
        elif fault == "kind":
            put.update(outcome="EXPIRED", decision=None)
        elif fault.startswith("duplicate_"):
            event = _event(record, fault.removeprefix("duplicate_"), 1)
            events.insert(events.index(event), copy.deepcopy(event))
        else:
            events.remove(put)
            pos = {"early": ("check", 1), "late": ("ask", 2), "moved": ("accept", 1)}[fault]
            events.insert(events.index(_event(record, *pos)) + int(fault != "early"), put)
        for i, event in enumerate(events, 1):
            event["seq"] = i

    assert _finding(run, change), fault


@pytest.mark.parametrize("timeout", (True, False))
def test_unanswered_submit_replays_without_applying(tmp_path: Path, timeout: bool) -> None:
    class SlowSubmit(_Scripted):
        def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
            if request.phase == "submit":
                def expired() -> Answer:
                    raise TimeoutError("timed out")

                return expired
            return super().start(request, timeout)

    actor = Recorded()
    script = SlowSubmit(_move("B", 4, "S.1@B@117", apply=False), _stop("done"))
    actor.session = Session(script, "frozen-model@v1")
    quota = 3 if timeout else 1
    budget = _budget(ledger=Ledger("task", {**_QUOTAS, "api": quota}))
    run = run_repair(_binding("S.1"), actor, Bench(), budget, tmp_path / "no-answer")
    submit = _event(_record_of(run), "submit", 1)
    assert submit["outcome"] == ("TIMED_OUT" if timeout else "NOT_BOOKED")
    assert submit["decision"] is None and run.trace.accepted == 0
    assert run.cost.charged["api"] == quota and run.parent_digest == _ORIGINAL
    assert replay(run.archive.parent).ok


@pytest.mark.parametrize("failure", ("rejected", "late", "unknown"))
def test_failed_submit_keeps_its_own_usage(tmp_path: Path, failure: str) -> None:
    from rsi_eda.actor.session import LateAnswer, RejectedAnswer

    measured = {"input": 19, "output": 3}

    class MeteredSubmit(_Scripted):
        def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
            if request.phase != "submit":
                return super().start(request, timeout)

            def failed() -> Answer:
                if failure == "late":
                    raise LateAnswer(measured)
                if failure == "rejected":
                    raise RejectedAnswer("truncated answer", measured)
                raise TimeoutError("no receipt")

            return failed

    actor = Recorded()
    service = MeteredSubmit(_move("B", 4, "S.1@B@117", apply=False), _stop("done"))
    actor.session = Session(service, "frozen-model@v1")
    run = run_repair(_binding("S.1"), actor, Bench(), _budget(), tmp_path / "repair")
    record = _record_of(run)
    submit = _event(record, "submit", 1)
    assert submit["outcome"] == ("FAILED" if failure == "rejected" else "TIMED_OUT")
    assert submit["event_id"] == "task-1:1.submit" and submit["response"] is None
    assert submit["usage"] == ({} if failure == "unknown" else measured)
    for turn in (1, 2):
        assert _event(record, "ask", turn)["usage"] == {"input": 12, "output": 7}
    assert run.cost.charged["api"] == 3 and run.cost.failed["api"] == 1
    assert run.trace.accepted == 0 and run.parent_digest == _ORIGINAL
    assert replay(run.archive.parent).ok

    # Older archives did not include per-submit token counts.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    del submit["usage"]
    (legacy / run.archive.name).write_text(json.dumps(record), encoding="utf-8")
    assert replay(legacy).ok
