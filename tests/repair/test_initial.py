"""R01: classify a real repair task from the image's own initial report."""

from dataclasses import dataclass, replace
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.locations import Location
from rsi_eda.physical.full_drc import DrcEvidence, Marker
from rsi_eda.repair.initial import (
    Assignment,
    Fallback,
    InitialReport,
    InitialState,
    LocatedTarget,
    MarkerView,
    TaskTarget,
    classify_task,
)
from rsi_eda.runtime.binding import MarkerFact

# 编译期核对：上游完整报告 DrcEvidence 直接满足只读视图，不需要转换。
_UPSTREAM_VIEW: InitialReport = cast(DrcEvidence, None)


@dataclass(frozen=True)
class Original:
    """Read-back identity of the immutable original image."""

    sha256: str


@dataclass(frozen=True)
class _Report:
    """Smallest complete-report view: identity, status and positions."""

    verification_id: str
    report_sha256: str | None
    status: str
    reason: str
    markers: tuple[MarkerView, ...] | None


@dataclass(frozen=True)
class _Unplaced:
    """A report position whose rectangle is unknown."""

    rule: str
    key: str
    multiplicity: int
    bounds: Rect | None
    layer: int | None = 71
    datatype: int | None = 3


_LEFT = Rect(0, 0, 40, 20)
_RIGHT = Rect(500, 0, 560, 20)
_BLOCK_FALLBACKS: tuple[Fallback, ...] = ("script_reexport", "original_bytes")


def _marker(rule: str, x: int) -> Marker:
    """One spacing position whose bounds start at ``x`` on the route layer."""
    key = f"{rule}@{x}"
    return Marker(
        rule,
        71,
        3,
        key,
        key,
        Rect(x, 0, x + 4, 18),
        Interval(0, 18),
        (("left_route", "right_route"),),
        1,
    )


def _report(*markers: MarkerView) -> _Report:
    return _Report("v-init-1", "b" * 64, "VERIFIED", "", markers)


def _assert_unclear(state: InitialState) -> None:
    assert state.status == "TARGET_UNCLEAR"
    assert state.repairable is False
    assert state.targets == ()
    assert state.policy is None


def test_old_markers() -> None:
    original = Original("a" * 64)
    # 设计判例（§4.2.2）：左侧目标 R，右侧历史违例 S。
    report = _report(_marker("R", 10), _marker("S", 520))
    assignment = Assignment(
        experience="empty", targets=(TaskTarget("t1", "R", window=_LEFT),)
    )

    state = classify_task(original, report, assignment)

    assert isinstance(state, InitialState)
    assert state.status == "READY"
    assert state.reason == ""
    assert state.repairable is True
    assert state.targets == (LocatedTarget("t1", "R", (Location("R", "R@10"),), 1),)
    assert state.absent == ()
    # 初态全部旧标记入账作为比较基线：目标 R 与历史 S 都保留，不经合成白名单。
    assert state.baseline == (MarkerFact("R", "R@10", 1), MarkerFact("S", "S@520", 1))
    assert state.policy == Policy("target_strict", targets=(Location("R", "R@10"),))
    assert state.original_sha256 == "a" * 64
    assert state.fallback == "original"
    assert (state.verification_id, state.report_sha256) == ("v-init-1", "b" * 64)

    # 整块任务没有指定目标，范围是全图；无接受时按 D12 的策略交付。
    for fallback in _BLOCK_FALLBACKS:
        block = classify_task(
            original,
            report,
            Assignment(experience="empty", strategy="block_progress", fallback=fallback),
        )
        assert block.status == "READY"
        assert block.targets == ()
        assert block.policy == Policy("block_progress")
        assert block.baseline == (
            MarkerFact("R", "R@10", 1),
            MarkerFact("S", "S@520", 1),
        )
        assert block.fallback == fallback

    # 目标不存在：只剩历史违例，记无需修复。
    absent = classify_task(original, _report(_marker("S", 520)), assignment)
    assert absent.status == "NO_REPAIR"
    assert "t1" in absent.reason
    assert absent.repairable is False
    assert absent.targets == ()
    assert absent.absent == ("t1",)
    assert absent.baseline == (MarkerFact("S", "S@520", 1),)
    assert absent.policy is None

    # 多个目标只缺一个：在场的照常定位，缺失的单独记下，不能算作已修。
    partial = classify_task(
        original,
        report,
        Assignment(
            experience="empty",
            targets=(
                TaskTarget("t1", "R", window=_LEFT),
                TaskTarget("t2", "S", window=_RIGHT),
                TaskTarget("t3", "S", window=Rect(900, 0, 960, 20)),
            ),
        ),
    )
    assert partial.status == "READY"
    assert [item.target_id for item in partial.targets] == ["t1", "t2"]
    assert partial.absent == ("t3",)
    assert partial.policy == Policy(
        "target_strict",
        targets=(Location("R", "R@10"), Location("S", "S@520")),
    )

    # 全图干净：同样记无需修复，不当作修复成果。
    clean = classify_task(original, _report(), assignment)
    assert clean.status == "NO_REPAIR"
    assert clean.repairable is False
    assert clean.targets == ()
    assert clean.absent == ("t1",)
    assert clean.baseline == ()
    assert clean.policy is None

    # 空库必须显式声明；本卡不提供其他经验视图。
    with pytest.raises(ValueError, match="not supported"):
        replace(assignment, experience="snapshot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_strict"):
        replace(assignment, targets=())


def test_ambiguous_site() -> None:
    original = Original("a" * 64)
    report = _report(_marker("R", 10), _marker("R", 60))
    by_rule = Assignment(experience="empty", targets=(TaskTarget("t1", "R"),))

    def declared(*targets: TaskTarget) -> Assignment:
        return Assignment(experience="empty", targets=targets)

    # 未补证：同规则两处候选，目标不明。
    unclear = classify_task(original, report, by_rule)
    _assert_unclear(unclear)
    assert "t1" in unclear.reason
    assert "R@10" in unclear.reason and "R@60" in unclear.reason

    # 补证限定窗口，两处都落在窗口内，仍然歧义。
    wide = declared(TaskTarget("t1", "R", window=Rect(0, 0, 100, 20)))
    still = classify_task(original, report, wide)
    _assert_unclear(still)

    # 补证足以区分时才定位到一处。
    target = TaskTarget("t1", "R", window=_LEFT)
    narrowed = classify_task(original, report, declared(target))
    assert narrowed.status == "READY"
    assert narrowed.targets == (LocatedTarget("t1", "R", (Location("R", "R@10"),), 1),)

    # 任务明确声明该目标含两处标记时，不视为歧义。
    grouped = classify_task(original, report, declared(TaskTarget("t1", "R", count=2)))
    assert grouped.status == "READY"
    assert grouped.targets == (
        LocatedTarget("t1", "R", (Location("R", "R@10"), Location("R", "R@60")), 2),
    )

    # 同规则有一处位置未知：不能排除它，有无窗口、数量是否相符都不能定位。
    unplaced = _report(_marker("R", 10), _Unplaced("R", "R@?", 1, None))
    for target in (TaskTarget("t1", "R", window=_LEFT), TaskTarget("t1", "R", count=2)):
        unknown = classify_task(original, unplaced, declared(target))
        _assert_unclear(unknown)
        assert "R@?" in unknown.reason

    # 候选跨在窗口边界上：判不出在窗口内还是窗外，不能记成目标不存在。
    edge = classify_task(
        original, report, declared(TaskTarget("t1", "R", window=Rect(0, 0, 62, 20)))
    )
    _assert_unclear(edge)
    assert "R@60" in edge.reason

    # 两个声明目标落在同一位置：一个标记不能抵两个目标。
    shared = classify_task(
        original,
        _report(_marker("R", 10)),
        declared(TaskTarget("t1", "R", window=_LEFT), TaskTarget("t2", "R", window=_LEFT)),
    )
    _assert_unclear(shared)
    assert "t1" in shared.reason and "t2" in shared.reason

    # 多个目标都不明时逐个列出。
    both = classify_task(
        original,
        _report(_marker("R", 10), _marker("R", 60), _marker("S", 10), _marker("S", 60)),
        declared(TaskTarget("t1", "R"), TaskTarget("t2", "S")),
    )
    _assert_unclear(both)
    assert "t1" in both.reason and "t2" in both.reason

    # 缺报告或报告未验证：记未验证，不解释为零违例，也不是无需修复。
    missing_reports = (
        (_Report("v-init-1", "b" * 64, "UNVERIFIED", "", None), "missing complete report"),
        (
            _Report("v-init-1", "b" * 64, "UNVERIFIED", "scope insufficient", None),
            "scope insufficient",
        ),
        (
            _Report(
                "v-init-1",
                "b" * 64,
                "UNVERIFIED",
                "scope insufficient",
                (_marker("R", 10),),
            ),
            "unverified report: scope insufficient",
        ),
        (
            _Report("v-init-1", "b" * 64, "INVALID", "report digest mismatch", None),
            "report digest mismatch",
        ),
    )
    for missing, fragment in missing_reports:
        unverified = classify_task(original, missing, by_rule)
        assert unverified.status == "UNVERIFIED", missing
        assert fragment in unverified.reason
        assert unverified.repairable is False
        assert unverified.targets == ()
        assert unverified.baseline == ()
        assert unverified.policy is None
