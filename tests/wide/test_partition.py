from dataclasses import replace

from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.partition import Material, Registry, Use, place_family
from rsi_eda.wide.signature import Feature, Scene

GRID = GridPolicy(rule_bundle="d", x_period=4, y_period=1)
DEV = Provenance("cells", "mother", "a" * 64, "development", "license")
HELD = Provenance("other", "copy", "b" * 64, "acceptance", "private")


def material(source: Provenance, width: int, x: int = 0, label: str = "0") -> Material:
    shape = Feature(source.source, "rect", "VDD", 10, 0,
                    ((x, 0), (x + width, 0), (x + width, 8), (x, 8)))
    return Material(source, Scene("d", 1000, (shape,), ()), label * 64, 2)


def test_wide_family_leak() -> None:
    renamed = replace(HELD, family_id=DEV.family_id)
    exposed = replace(HELD, source="exposed", family_id="exposed", material_digest="c" * 64)
    registry = Registry(GRID, "v1", 1, (DEV, HELD, renamed, exposed), contacts=(exposed.source,))
    original = place_family(material(DEV, 8), "development", "new", registry)
    assert original.allowed and original.independent
    for sample in (
        material(renamed, 20), material(HELD, 8, 4), material(HELD, 9, 1),
    ):
        blocked = place_family(sample, "acceptance", "new", registry)
        assert not blocked.allowed and blocked.reason == "split_conflict"
        assert blocked.family_id == original.family_id
    assert not place_family(material(exposed, 100), "acceptance", "new", registry).allowed
    assert not place_family(material(DEV, 60), "evaluation", "new", registry).allowed
    assert registry.independent_count == 1 and len(registry.history) == 6


def test_wide_reuse_purpose() -> None:
    sample = material(DEV, 8)
    close = material(DEV, 9, label="1")
    uses = (
        Use("replay", "development", sample.input_digest, sample.input_digest),
        Use("prefix", "development", sample.input_digest, sample.input_digest),
        Use("pair", "development", close.input_digest, sample.input_digest),
        Use("prefix", "acceptance", sample.input_digest, sample.input_digest),
    )
    registry = Registry(GRID, "v1", 1, (DEV, HELD), uses=uses)
    place_family(sample, "development", "new", registry)
    duplicate = place_family(sample, "development", "new", registry)
    assert not duplicate.allowed and duplicate.reason == "duplicate"
    for purpose in ("prefix", "replay"):
        row = place_family(sample, "development", purpose, registry)
        assert row.allowed and not row.independent and row.reason == "registered_reuse"
    pair = place_family(close, "development", "pair", registry)
    assert pair.allowed and not pair.independent
    assert not place_family(sample, "development", "ablation", registry).allowed
    assert not place_family(replace(sample, source=HELD), "acceptance", "prefix", registry).allowed
    assert not place_family(material(DEV, 60), "development", "replay", registry).allowed
    assert registry.independent_count == 1
    assert [row.charge_id for row in registry.history] == list(range(1, 9))
    assert sum(row.sample.generation_cost for row in registry.history) == 16


def test_contact_cannot_be_hidden_by_source_alias() -> None:
    alias = replace(HELD, source="renamed", material_digest=DEV.material_digest)
    registry = Registry(GRID, "v1", 0, (DEV, alias), contacts=(DEV.source,))
    blocked = place_family(material(alias, 12), "acceptance", "new", registry)
    assert not blocked.allowed and blocked.reason == "development_contact"


def test_near_shapes_can_switch_sort_order() -> None:
    def stacked(source: Provenance, x: int, label: str) -> Material:
        base = material(source, 8, x, label)
        top = replace(base.scene.features[0], role="remote",
                      points=((0, 40), (8, 40), (8, 48), (0, 48)))
        return replace(base, scene=replace(base.scene, features=(*base.scene.features, top)))

    registry = Registry(GRID, "v1", 1, (DEV, HELD))
    assert place_family(stacked(DEV, 0, "0"), "development", "new", registry).allowed
    blocked = place_family(stacked(HELD, 1, "1"), "acceptance", "new", registry)
    assert blocked.reason == "split_conflict" and not blocked.allowed
