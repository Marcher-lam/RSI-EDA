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
