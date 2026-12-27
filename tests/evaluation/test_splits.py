from dataclasses import replace

import pytest

from rsi_eda.evaluation.splits import Block, Exposure, audit_splits
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.partition import Material, Registry, place_family
from rsi_eda.wide.signature import Feature, Scene


def block(name: str = "case", split: str = "evaluation", width: int = 8,
          x: int = 0, key: str = "a") -> Block:
    source = Provenance(name, name, key * 64, split, "licensed")
    shape = Feature(name, "rect", "VDD", 10, 0,
                    ((x, 0), (x + width, 0), (x + width, 8), (x, 8)))
    return Block(name, split, Material(source, Scene("d", 1000, (shape,), ()), key * 64, 2))


def registry(*items: Block) -> Registry:
    return Registry(GridPolicy(rule_bundle="d", x_period=4, y_period=1), "v1", 1,
                    tuple(item.material.source for item in items))


def test_eval_contact_history() -> None:
    item = block()
    registered = registry(item)
    pre = Exposure("case", "preflight", "compliant")
    debug = Exposure("case", "report", "audit-01")
    log = audit_splits((item,), registered, (pre, debug))
    assert log.exposures == (pre, debug) and not log.unseen
    assert audit_splits((item,), registered, (pre,)).unseen == ("case",)
    assert registered.history == []
    for invalid in (replace(pre, block="other"), replace(pre, reference="site details")):
        with pytest.raises(ValueError):
            audit_splits((item,), registered, (invalid,))


def test_eval_family_leak() -> None:
    held = block()
    crop = block("crop", "development", 22, key="b")
    crop = replace(crop, material=replace(crop.material, source=replace(
        crop.material.source, family_id="case")))
    copy = block("renamed", "development", 8, 5, "c")
    near = block("near", "acceptance", 9, 6, "d")
    items = held, crop, copy, near
    registered = registry(*items)
    result = audit_splits(items, registered, ())
    assert not result.allowed
    for other in items[1:]:
        assert ("case", other.name) in result.conflicts
    assert place_family(copy.material, "development", "new", registered).allowed
    assert not audit_splits((held,), registered, ()).allowed
    assert len(registered.history) == 1
    with pytest.raises(ValueError, match="unapproved"):
        audit_splits((replace(held, split="acceptance"),), registered, ())


def test_contact_cannot_be_hidden_by_alias_or_family() -> None:
    a = block()
    b = replace(a, name="alias")
    debug = Exposure(a.name, "debug", "review-2")
    result = audit_splits((a, b), registry(a), (debug,))
    assert not result.allowed and not result.unseen
    c = block("related", width=9, key="c")
    assert not audit_splits((c, a), registry(c, a), (debug,)).unseen


def test_prior_contact_propagates_through_history_and_near_geometry() -> None:
    prior = block("prior", width=8, key="a")
    bridge = block("middle", width=9, key="b")
    held = block("hold", width=10, key="c")
    clean = block("clean", width=20, key="d")
    families = registry(prior, bridge, held, clean)
    for item in (prior, bridge):
        assert place_family(item.material, item.split, "new", families).allowed
    history = tuple(families.history)
    assert audit_splits((held, clean), families, ()).unseen == ("hold", "clean")
    families.contacts = (prior.material.source.source,)
    audit = audit_splits((held, clean), families, ())
    assert audit.allowed and audit.unseen == ("clean",)
    assert audit.prior == history == tuple(families.history)
    audit.verify()
    assert audit_splits((prior, bridge, held, clean), families, ()).unseen == ("clean",)


def test_cumulative_family_ambiguity_is_a_split_conflict() -> None:
    left = block("left", width=8)
    right = block("right", width=10, key="b")
    bridge = block("bridge", width=9, key="c")
    for past in (0, 1, 2):
        items = left, right, bridge
        registered = registry(*items)
        for held in items[:past]:
            assert place_family(held.material, held.split, "new", registered).allowed
        original = tuple(registered.history)
        split = audit_splits(items[past:], registered, ())
        assert not split.allowed
        assert set(split.conflicts) == {("left", "bridge"), ("right", "bridge")}
        assert tuple(registered.history) == original
        split.verify()
        with pytest.raises(ValueError, match="changed"):
            replace(split, conflicts=()).verify()


def test_frozen_history_retains_a_recorded_contact_rejection() -> None:
    prior, held = block("seen"), block("held", width=9, key="b")
    families = registry(prior, held)
    families.contacts = (prior.name,)
    rejected = place_family(prior.material, prior.split, "new", families)
    assert rejected.reason == "development_contact"
    families.contacts = ()
    audit = audit_splits((held,), families, ())
    assert not audit.unseen
    audit.verify()


def test_earlier_contact_rejection_cannot_merge_two_families() -> None:
    left = block("left", width=8)
    right = block("right", width=10, key="b")
    bridge = block("bridge", width=9, key="c")
    families = registry(left, right, bridge)
    families.contacts = ("bridge",)
    prior = place_family(bridge.material, bridge.split, "new", families)
    assert prior.reason == "development_contact"
    families.contacts = ()
    result = audit_splits((left, right, bridge), families, ())
    assert not result.allowed and not result.unseen
    assert set(result.conflicts) == {("left", "bridge"), ("right", "bridge")}
    assert families.history == [prior]
    result.verify()


@pytest.mark.parametrize("reason", ("split_conflict", "unregistered_use"))
def test_late_contacts_include_earlier_rejections(reason: str) -> None:
    dev = block("dev", "development", width=8)
    middle = block("examined", width=9, key="b")
    fresh = block("fresh", width=10, key="c")
    families = registry(dev, middle, fresh)
    if reason == "split_conflict":
        assert place_family(dev.material, dev.split, "new", families).allowed
        rejected = place_family(middle.material, middle.split, "new", families)
    else:
        rejected = place_family(middle.material, middle.split, "replay", families)
    assert not rejected.allowed and rejected.reason == reason
    families.contacts = ("examined",)
    result = audit_splits((fresh,), families, ())
    assert not result.unseen and rejected in result.prior
    assert result.allowed  # An old rejection must not count as a current allocation.
    result.verify()


def test_frozen_threshold_rechecks_historical_assignments() -> None:
    left = block("left", width=8)
    right = block("right", width=10, key="b")
    bridge = block("bridge", width=9, key="c")
    families = registry(left, right, bridge)
    families.near_dbu = 2
    for item in (left, right):
        assert place_family(item.material, item.split, "new", families).allowed
    prior = tuple(families.history)
    audit_splits((bridge,), families, ()).verify()
    families.near_dbu = 1
    with pytest.raises(ValueError, match="history"):
        audit_splits((bridge,), families, ())
    assert prior == tuple(families.history)

    first = block("dev", "development", width=8)
    families = registry(first, bridge, right)
    families.near_dbu = 0
    for item in (first, bridge):
        assert place_family(item.material, item.split, "new", families).allowed
    families.near_dbu = 1
    with pytest.raises(ValueError, match="history"):
        audit_splits((right,), families, ())


def test_authorized_history_reuse_is_not_a_new_allocation() -> None:
    from rsi_eda.wide.partition import Use

    held = block()
    families = registry(held)
    digest = held.material.input_digest
    families.uses = (Use("replay", held.split, digest, digest),)
    for purpose in ("new", "replay"):
        assert place_family(held.material, held.split, purpose, families).allowed
    audit = audit_splits((held,), families, ())
    assert audit.allowed and audit.unseen == ("case",)
    audit.verify()
    tampered = replace(audit.prior[-1], family_id="invented")
    with pytest.raises(ValueError, match="history"):
        replace(audit, prior=(audit.prior[0], tampered)).verify()


def test_registered_alias_links_contacts_without_claiming_an_allocation() -> None:
    original = block("original", "development", width=30)
    held = block("held", width=12, key="c")
    clean = block("clean", width=20, key="d")
    families = registry(original, held, clean)
    alias = replace(original.material.source, source="alias", family_id=held.name)
    families.sources += (alias,)
    families.contacts = (original.name,)
    audit = audit_splits((held, clean), families, ())
    assert audit.allowed and audit.unseen == ("clean",)
    assert not families.history
    audit.verify()
    families.contacts = ()
    assert audit_splits((held, clean), families, ()).unseen == ("held", "clean")
    clash = audit_splits((original, held, clean), families, ())
    assert clash.conflicts == (("original", "held"),)
    clash.verify()


def test_registered_alias_exposes_cross_split_history() -> None:
    original = block("original", "development", width=30)
    held = block("held", width=12, key="c")
    fresh = block("fresh", width=13, key="d")
    families = registry(original, held, fresh)
    alias = replace(original.material.source, source="alias", family_id=held.name)
    families.sources += (alias,)
    for item in (original, held):
        assert place_family(item.material, item.split, "new", families).allowed
    history = tuple(families.history)
    audit = audit_splits((fresh,), families, ())
    assert not audit.allowed and ("original", "held") in audit.conflicts
    audit.verify()
    assert tuple(families.history) == history
