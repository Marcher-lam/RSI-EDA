from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.drs.derive import Baseline, derive_arms
from rsi_eda.drs.protocol import Ledger, Policy, register_pair
from rsi_eda.physical.full_drc import Marker
from .test_derive import design, scene
from .test_protocol import selected


def spacing() -> tuple[Marker, ...]:
    return (Marker("SPACE", 1, 0, "controlled", "gap", Rect(10, 0, 14, 10),
                   Interval(0, 10), (("left", "right"),), 1),)


def test_drs_clean_arm(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    d = replace(design(), expected=("clean", "violation"))
    plan = register_pair(selected(tmp_path), d, Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    runtime = Runtime(tmp_path / "pair", lambda event: () if event.side == "C" else spacing())
    result = admit_pair(plan, pair, runtime, ledger)
    assert result.admitted and result.revision == 0
    assert [x.decision.goals[0].count for x in result.starts] == [0, 1]
    assert all(x.report.gds.path.is_file() and x.report.report.is_file() for x in result.starts)
    assert ledger.spent == ledger.held == 2
    assert len({x.report.verification_id for x in result.starts}) == 2


def test_drs_pair_revision(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event, Runtime, admit_pair

    events: list[Event] = []

    def recording(e: Event) -> tuple[Marker, ...] | None:
        events.append(e)
        if e.revision == 0 and e.side == "T":
            return ()
        if e.revision == 1 and e.side == "C" and not e.attempt:
            return None
        return spacing()

    ledger = Ledger(7)
    plan = register_pair(selected(tmp_path, 7), design(), Policy(rebuilds=1, retries=1), ledger)
    runtime = Runtime(tmp_path / "pair", recording)
    base = Baseline("via-family", scene())
    first = admit_pair(plan, derive_arms(plan, base), runtime, ledger)
    assert not first.admitted and first.starts[1].decision.status == "REJECTED"
    blocker = base.scene.features[-1]
    moved = replace(blocker, points=tuple((x + 1, y) for x, y in blocker.points))
    rebuilt = replace(base, scene=replace(base.scene, features=(*base.scene.features[:-1], moved)))
    arms = derive_arms(plan, rebuilt)
    with pytest.raises(ValueError):
        admit_pair(plan, arms, runtime, ledger)
    second = admit_pair(plan, arms, runtime, ledger, previous=first)
    assert second.revision == 1 and second.admitted and ledger.spent == 5
    assert [(e.revision, e.side, e.attempt) for e in events] == [
        (0, "C", 0), (0, "T", 0), (1, "C", 0), (1, "C", 1), (1, "T", 0)]
    assert events[2].gds_digest == events[3].gds_digest
    assert first.starts[0].report.verification_id != second.starts[0].report.verification_id
    with pytest.raises(ValueError):
        admit_pair(plan, arms, runtime, ledger, previous=first)
    assert ledger.spent == 5


def test_missing_is_not_clean(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), replace(design(), expected=("clean", "violation")),
                         Policy(), ledger)
    arms = derive_arms(plan, Baseline("via-family", scene()))
    result = admit_pair(plan, arms, Runtime(tmp_path, lambda _: None), ledger)
    assert not result.admitted and result.starts[0].decision.status == "UNVERIFIED"


def test_drs_arm_swap_before_charge(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    c, t = pair.arms
    for wrong in (replace(t, scene=c.scene), replace(t, scene=c.scene, signature=c.signature)):
        with pytest.raises(ValueError):
            admit_pair(plan, replace(pair, arms=(c, wrong)), Runtime(tmp_path, lambda _: spacing()), ledger)
        assert ledger.spent == 0


def test_replay_cannot_relabel(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event, Runtime, admit_pair

    ledger = Ledger(6)
    plan = register_pair(selected(tmp_path, 6), design(), Policy(rebuilds=1), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    first = admit_pair(plan, pair, Runtime(tmp_path, lambda _: ()), ledger)
    with pytest.raises(ValueError):
        admit_pair(plan, replace(pair, changes=()), Runtime(tmp_path, lambda _: spacing()), ledger, previous=first)
    assert ledger.spent == 2


def test_replay_overwrite_invalidates_readback(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event, Runtime, admit_pair
    from rsi_eda.memory.request import canonical_digest

    def overwrite(e: Event) -> tuple[Marker, ...]:
        (tmp_path / canonical_digest(e) / "layout.gds").write_bytes(b"changed")
        return spacing()

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    first = admit_pair(plan, pair, Runtime(tmp_path, overwrite), ledger)
    assert all(x.decision.status == "UNVERIFIED" for x in first.starts)


def test_declared_count_and_window_match_geometry(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    base = scene()
    counted = replace(base, goals=(replace(base.goals[0], min_count=2, max_count=2),))
    result = admit_pair(
        plan,
        derive_arms(plan, Baseline("via-family", counted)),
        Runtime(tmp_path / "counted", lambda _: spacing()),
        ledger,
    )
    assert not result.admitted
    assert result.starts[0].decision.status == "REJECTED"
    shifted = replace(base, goals=(replace(base.goals[0], window=Rect(50, 0, 54, 10)),))
    ledger2 = Ledger(4)
    plan2 = register_pair(selected(tmp_path / "two"), design(), Policy(), ledger2)
    with pytest.raises(ValueError, match="measurements"):
        admit_pair(
            plan2,
            derive_arms(plan2, Baseline("via-family", shifted)),
            Runtime(tmp_path / "shifted", lambda _: spacing()),
            ledger2,
        )
    assert ledger2.spent == 0


def test_marker_must_be_on_real_edges(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    pick = selected(tmp_path)
    for i, bounds in enumerate((Rect(11, 0, 13, 10), Rect(10, 2, 14, 8))):
        ledger = Ledger(4)
        plan = register_pair(pick, design(), Policy(), ledger)
        pair = derive_arms(plan, Baseline("via-family", scene()))
        wrong = replace(spacing()[0], bounds=bounds)
        result = admit_pair(plan, pair, Runtime(tmp_path / str(i), lambda _: (wrong,)), ledger)
        assert all(s.decision.status == "REJECTED" and "edges" in s.decision.reason
                   for s in result.starts)
        assert ledger.spent == 2


def test_clean_side_is_separate_from_counted_violation(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    d = replace(design(), expected=("clean", "violation"))
    plan = register_pair(selected(tmp_path), d, Policy(), ledger)
    s = scene()
    counted = replace(s, goals=(replace(s.goals[0], min_count=2, max_count=2),))
    pair = derive_arms(plan, Baseline("via-family", counted))
    markers = (replace(spacing()[0], multiplicity=2),)
    runtime = Runtime(tmp_path, lambda e: () if e.side == "C" else markers)
    result = admit_pair(plan, pair, runtime, ledger)
    assert result.admitted and [s.decision.goals[0].count for s in result.starts] == [0, 2]


def test_hidden_second_factor_rejected_before_recording(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair
    from rsi_eda.wide.signature import Scene

    def change(side: str, s: Scene) -> Scene:
        blocker = s.features[-1]
        moved = replace(blocker, points=tuple((x - 2, y) for x, y in blocker.points))
        return replace(s, features=(*s.features[:-1], moved)) if side == "T" else s

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    base = Baseline("via-family", scene())
    actual = derive_arms(plan, base, change)
    clean = derive_arms(plan, base)
    for bad in (replace(actual, confounded=()), replace(clean, arms=(clean.arms[0], actual.arms[1]))):
        with pytest.raises(ValueError, match="derivation"):
            admit_pair(plan, bad, Runtime(tmp_path, lambda _: spacing()), ledger)
        assert ledger.spent == 0 and ledger.held == 4


@pytest.mark.parametrize("error", (KeyError, RuntimeError, ValueError, TimeoutError))
def test_failed_recording_keeps_its_charge_and_identity(tmp_path: Path, error: type[Exception]) -> None:
    import json
    from rsi_eda.drs.admission import Event, Runtime, admit_pair

    def missing(e: Event) -> tuple[Marker, ...]:
        if e.side == "T":
            raise error("unavailable")
        return spacing()

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    result = admit_pair(plan, pair, Runtime(tmp_path / "recorded", missing), ledger)
    assert not result.admitted and ledger.spent == ledger.held == 2
    c, t = result.starts
    assert c.decision.status == "ADMITTED" and t.decision.status == "UNVERIFIED"
    assert error.__name__ in t.decision.reason
    data = json.loads(t.report.report.read_bytes())
    assert data["markers"] is None and data["failure"] == t.report.reason
    assert data["event"]["side"] == "T" and data["event"]["stage"] == "initial"


def test_unsupported_match_policy_cannot_consume_a_check(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    s = scene()
    goal = replace(s.goals[0], match_policy="other")
    pair = derive_arms(plan, Baseline("via-family", replace(s, goals=(goal,))))
    with pytest.raises(ValueError, match="unsupported controlled goal"):
        admit_pair(plan, pair, Runtime(tmp_path, lambda _: spacing()), ledger)
    assert ledger.spent == 0


def test_duplicate_marker_key_cannot_hide_an_extra_row(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    pick = selected(tmp_path)
    good, = spacing()
    short = replace(good, bounds=Rect(10, 2, 14, 8), projection=Interval(2, 8))
    for i, bad in enumerate((short, replace(good, layer=2), replace(good, datatype=2))):
        ledger = Ledger(4)
        plan = register_pair(pick, design(), Policy(), ledger)
        pair = derive_arms(plan, Baseline("via-family", scene()))
        runtime = Runtime(tmp_path / str(i), lambda _: (good, bad))
        result = admit_pair(plan, pair, runtime, ledger)
        assert not result.admitted and ledger.spent == 2
        assert all(s.decision.status == "REJECTED" for s in result.starts)


def test_declared_goal_cannot_be_relaxed_before_first_check(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    s = scene()
    goal, = s.goals
    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    counted = replace(s, goals=(replace(goal, min_count=2, max_count=2),))
    relaxed = derive_arms(plan, Baseline("via-family", counted),
                          lambda _, arm: replace(arm, goals=s.goals))
    malformed = (replace(goal, min_count=2), replace(goal, tolerance_dbu=-1),
                 replace(goal, min_count=True))
    bad = [derive_arms(plan, Baseline("via-family", replace(s, goals=(g,)))) for g in malformed]
    for pair in [relaxed, *bad]:
        with pytest.raises(ValueError, match="goal"):
            admit_pair(plan, pair, Runtime(tmp_path, lambda _: spacing()), ledger)
        assert ledger.spent == 0


def test_pair_rebuild_cannot_change_goal_or_permissions(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(6)
    plan = register_pair(selected(tmp_path, 6), design(), Policy(rebuilds=1), ledger)
    s = scene()
    counted = replace(s, goals=(replace(s.goals[0], min_count=2, max_count=2),))
    runtime = Runtime(tmp_path, lambda _: spacing())
    first = admit_pair(plan, derive_arms(plan, Baseline("via-family", counted)), runtime, ledger)
    assert not first.admitted and ledger.spent == 2
    blocker = counted.features[-1]
    moved = replace(blocker, points=tuple((x + 1, y) for x, y in blocker.points))
    rebuilt = replace(counted, features=(*counted.features[:-1], moved))
    for bad in (replace(rebuilt, goals=s.goals), replace(rebuilt, max_delta=5)):
        pair = derive_arms(plan, Baseline("via-family", bad))
        with pytest.raises(ValueError, match="unapproved reconstruction"):
            admit_pair(plan, pair, runtime, ledger, previous=first)
        assert ledger.spent == 2


def test_rebuild_rejects_reordered_or_earlier_geometry(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Runtime, admit_pair

    ledger = Ledger(8)
    plan = register_pair(selected(tmp_path, 8), design(), Policy(rebuilds=2), ledger)
    s = scene()
    first = derive_arms(plan, Baseline("via-family", s))
    runtime = Runtime(tmp_path, lambda _: ())
    opening = admit_pair(plan, first, runtime, ledger)
    reordered = replace(s, features=tuple(reversed(s.features)))
    same = derive_arms(plan, Baseline("via-family", reordered))
    with pytest.raises(ValueError, match="unapproved reconstruction"):
        admit_pair(plan, same, runtime, ledger, previous=opening)
    assert ledger.spent == 2
    blocker = s.features[-1]
    moved = replace(blocker, points=tuple((x + 1, y) for x, y in blocker.points))
    changed = replace(s, features=(*s.features[:-1], moved))
    revised = derive_arms(plan, Baseline("via-family", changed))
    second = admit_pair(plan, revised, runtime, ledger, previous=opening)
    with pytest.raises(ValueError, match="unapproved reconstruction"):
        admit_pair(plan, first, runtime, ledger, previous=second)
    assert ledger.spent == 4 and second.revision == 1
