from dataclasses import replace
from pathlib import Path

from rsi_eda.drs.derive import Baseline
from rsi_eda.drs.settlement import next_binding, settle_experiment
from rsi_eda.drs.validation import Independent, check_scope
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.request import canonical_digest
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.partition import Material
from .test_derive import scene
from .test_settlement import world


BASE = Baseline("via-family", scene())


def independent(name: str, dx: int, margin: int, retain: bool) -> Independent:
    base = scene()
    shapes = []
    for feature in base.features:
        offset = {"blocker": dx, "via": margin - 4}.get(feature.role, 0)
        shapes.append(replace(feature, points=tuple((x + offset, y) for x, y in feature.points)))
    actual = replace(base, features=tuple(shapes))
    parent = canonical_digest(actual)
    source = Provenance(name, name, parent, "acceptance", "controlled")
    material = Material(source, actual, parent, 1)
    target = Target(parent, canonical_digest(("accepted", parent)), 1, "target", (0, 10), "SPACE")
    facts = LocalFacts(1, parent, target.report_digest, "controlled", "SPACE", 1000,
                       {"controlled": 1000}, frozenset(), True, "spacing", "via", "b", (),
                       False, False, True, {"margin": margin})
    return Independent(name, material, target, facts, retain)


def cases() -> tuple[Independent, ...]:
    return independent("hold", 5, 7, True), independent("excluded", -6, 3, False)


def test_drs_revision_scope(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    receipt = settle_experiment(old, exp, store, policy, rev)
    new = next_binding(receipt, store, policy, exp)
    assert new
    hold, excluded = cases()
    result = check_scope(old, new, (hold, excluded), exp, BASE)
    assert result.passed and len(result.rows) == 2
    assert [r.old.suggestions[0].revision for r in result.rows] == [1, 1]
    assert result.rows[0].new.suggestions[0].revision == 2
    assert not result.rows[1].new.suggestions
    assert result.rows[1].new.rejections[0].reasons == ("condition not met: margin",)
    missing = replace(excluded, facts=replace(excluded.facts, values={}))
    assert not check_scope(old, new, (hold, missing), exp, BASE).passed


def test_drs_validation_isolation(tmp_path: Path) -> None:
    from rsi_eda.memory.eligibility import LearningPermit, admit_learning
    from rsi_eda.memory.history import read_pointer

    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    pointer = read_pointer(store)
    hold, excluded = cases()
    renamed = independent("renamed", 0, 6, True)
    same = replace(hold.material.source, family_id="via-family")
    translated = replace(hold, material=replace(hold.material, source=same))
    for invalid in (renamed, translated):
        check = check_scope(old, new, (invalid, excluded), exp, BASE)
        assert not check.passed and check.rows[0].reason == "not independent"
    check = check_scope(old, new, cases(), exp, BASE)
    for row in check.rows:
        permit = LearningPermit(row.source.seal_id, ("learn",), True)
        assert not admit_learning(row.source, "learn", (permit,)).admitted
    assert read_pointer(store) == pointer


def test_discovery_baseline_and_foreign_net(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    renamed = independent("renamed-base", 0, 4, False)
    wrong = replace(excluded, facts=replace(excluded.facts, target_net="other"))
    for invalid in (renamed, wrong):
        assert not check_scope(old, new, (hold, invalid), exp, BASE).passed
