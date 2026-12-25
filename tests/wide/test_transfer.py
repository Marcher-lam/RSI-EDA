from dataclasses import replace
from pathlib import Path

import klayout.db as db
import pytest

from rsi_eda.block.permissions import BlockPolicy
from rsi_eda.block.placement import EdgeRef
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.runtime.budget import Charge, Ledger
from rsi_eda.synthetic.pair import Budget, Grant, Grid
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Domain, Permissions, Provenance, Template, register_template
from rsi_eda.wide.mechanism import DevelopmentRule
from rsi_eda.wide.partition import Registry
from rsi_eda.wide.seeding import Slot, assign
from rsi_eda.wide.signature import Goal
from rsi_eda.wide.transfer import Binding, Copy, Hierarchy, Label, Member, sample_transfer


def fixture(out: Path) -> Binding:
    original = Hierarchy("MAIN", 1000, (
        Member("MAIN", "wall", 20, 0, ((0, 0), (12, 0), (12, 12), (8, 12), (8, 16), (0, 16))),
        Member("MAIN", "pin", 20, 251, ((1, 1), (3, 1), (3, 3), (1, 3))),
        Member("VIA_dev", "pad", 20, 0, ((0, 0), (12, 0), (12, 14), (0, 14))),
        Member("VIA_dev", "cut", 21, 0, ((4, 4), (8, 4), (8, 8), (4, 8))),
        Member("STD", "block", 20, 0, ((0, 0), (10, 0), (10, 10), (0, 10))),
    ), (
        Copy("VIA_dev", 1, False, 40, 0), Copy("VIA_dev", 0, True, 90, 40),
        Copy("STD", 0, False, 60, 0),
    ), (Label("MAIN", 20, 251, "P", 2, 2),))
    source = Provenance("original_cells", "two_vias", original.digest, "development", "dev")
    grant = Grant(owner="VIA_dev", definition="pad", layer=20, datatype=0, action="move_edge",
                  placements=("i0001_pad", "i0002_pad"))
    limits = Budget(max_actions=4, max_drc=5, timeout_s=30)
    policy = Permissions((source,), (grant,), limits)
    roles = ("wall", "pin", "i0001_pad", "i0001_cut", "i0002_pad", "i0002_cut", "i0003_block")
    spec = Template("cell", "v1", "transfer", "hierarchical", "open", roles,
                    (Domain("dx", -9, -9),), (grant,),
                    Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"), limits)
    rule = DevelopmentRule("LOCAL.S.1", 20, 0, 8)
    registry = Registry(GridPolicy(rule_bundle=rule.digest, x_period=1, y_period=1),
                        "v1", 1, (source,))
    seeds = assign([Slot(2, "transfer")], 19, "wide-v1", "batch")
    return Binding(register_template(spec, source, policy), policy, seeds, registry,
                   Charge("drc", "run", "w-000002", 0, 0, "base-2", "baseline", batch_id="batch"),
                   out, original, EdgeRef(20, 0, "x", 26, 0, 12),
                   Goal(rule.name, ("wall", "i0001_pad"), Rect(10, 0, 30, 12),
                        Interval(0, 12), layer=20, datatype=0), rule,
                   BlockPolicy(frozenset({(20, 251)}), "VIA_"),
                   "BLOCK_LOCKED_LAYERS = [(20,251)]\nVIA_CELL_PREFIX = 'VIA_'")


def test_wide_transfer_readback(tmp_path: Path) -> None:
    binding = fixture(tmp_path / "valid")
    ledger = Ledger("transfer", {"drc": 1}, seconds=30)
    result = sample_transfer(binding.template, binding.seeds.rows[0], binding, ledger)
    assert result.affected == ("i0001_pad", "i0002_pad")
    assert result.placement.allowed and result.baseline.markers == ()
    assert ledger.balance("drc").completed == 1
    assert result.material.labels == binding.material.labels
    assert result.material.copies == binding.material.copies
    disk = db.Layout()
    disk.read(str(result.gds))
    top = disk.top_cell()
    assert top.name == "MAIN" and disk.dbu == 0.001
    assert {(i.layer, i.datatype) for i in disk.layer_infos()} == {(20, 0), (21, 0), (20, 251)}
    assert {str(i.trans) for i in top.each_inst()} == {"r90 40,0", "m0 90,40", "r0 60,0"}
    assert [s.text.string for s in top.shapes(disk.layer(20, 251)).each() if s.is_text()] == ["P"]
    features = {f.role: f for f in result.initial.features}
    assert min(x for x, _ in features["i0001_pad"].points) == 17
    assert min(y for _, y in features["i0002_pad"].points) == 17
    assert len(features["wall"].points) == 6
    assert features["pin"].protected and features["i0003_block"].protected


def test_wide_transfer_forbidden(tmp_path: Path) -> None:
    for label, edge, reason in (
        ("pin", EdgeRef(20, 251, "x", 1, 1, 3), "pin"),
        ("block", EdgeRef(20, 0, "x", 60, 0, 10), "fixed_source"),
        ("remote", EdgeRef(20, 0, "x", 26, 0, 12), "protected_placement"),
        ("wall", EdgeRef(20, 0, "x", 12, 0, 12), "no_grant"),
    ):
        bound = replace(fixture(tmp_path / label), edge=edge,
                        fixed=("i0002_pad",) if label == "remote" else ())
        ledger = Ledger(label, {"drc": 0}, seconds=30)
        with pytest.raises(ValueError, match=reason) as denied:
            sample_transfer(bound.template, bound.seeds.rows[0], bound, ledger)
        assert ("pad" if label == "remote" else label) in str(denied.value)
        assert not ledger.events and not bound.registry.history
        assert not (bound.out / "initial.gds").exists()


def test_transfer_invalid_grid_or_target(tmp_path: Path) -> None:
    original = fixture(tmp_path / "invalid")
    spec = original.template.spec
    bad = replace(spec, grid=replace(spec.grid, step=3))
    other = register_template(bad, original.template.source, original.permissions)
    for binding, reason in (
        (replace(original, template=other), "grid"),
        (replace(original, goal=replace(original.goal, datatype=251)), "target"),
    ):
        ledger = Ledger("invalid", {"drc": 0}, seconds=30)
        with pytest.raises(ValueError, match=reason):
            sample_transfer(binding.template, binding.seeds.rows[0], binding, ledger)
        assert not ledger.events


def test_pin_grant_cannot_relax_policy(tmp_path: Path) -> None:
    original = fixture(tmp_path / "masked")
    pin = Grant(owner="MAIN", definition="pin", layer=20, datatype=251, action="move_edge",
                placements=("pin",))
    actions = (*original.template.spec.actions, pin)
    policy = replace(original.permissions, grants=actions)
    template = register_template(replace(original.template.spec, actions=actions),
                                 original.template.source, policy)
    bound = replace(original, template=template, permissions=policy)
    result = sample_transfer(template, bound.seeds.rows[0], bound,
                             Ledger("masked", {"drc": 1}, seconds=30))
    assert next(f for f in result.initial.features if f.role == "pin").protected


def test_readback_must_match_written_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bound = fixture(tmp_path / "tamper")
    read = Path.read_bytes

    def changed(path: Path) -> bytes:
        raw = read(path)
        return raw + bytes(4) if path.name == "initial.gds" else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="bytes"):
        sample_transfer(bound.template, bound.seeds.rows[0], bound,
                        Ledger("tamper", {"drc": 1}, seconds=30))
