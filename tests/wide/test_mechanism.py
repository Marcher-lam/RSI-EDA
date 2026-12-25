from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.runtime.budget import Charge, Ledger
from rsi_eda.synthetic.pair import Budget, Grant, Grid
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Domain, Permissions, Provenance, Template, register_template
from rsi_eda.wide.mechanism import (
    Binding, DevelopmentRule, FlatMaterial, Plate, sample_mechanism,
)
from rsi_eda.wide.partition import Registry
from rsi_eda.wide.seeding import Slot, assign
from rsi_eda.wide.signature import Goal


def fixture(out: Path, end_pm: int = 12000) -> Binding:
    flat = FlatMaterial("MECH", (
        Plate("left", "a", 20, 0, Rect(0, 0, end_pm, 16000)),
        Plate("right", "b", 20, 0, Rect(26000, 0, 38000, 16000)),
        Plate("via", "a", 21, 2, Rect(3000, 4000, 7000, 8000), via=True),
    ))
    source = Provenance("original", "device", flat.digest, "development", "dev")
    limits = Budget(max_actions=3, max_drc=5, timeout_s=30)
    grant = Grant(owner=flat.top, definition="rect", layer=20, datatype=0,
                  placements=("right",), action="translate_x")
    policy = Permissions((source,), (grant,), limits)
    spec = Template("gap", "v1", "mechanism", "via", "open", ("left", "right", "via"),
                    (Domain("dx", -10, -8),), (grant,),
                    Grid(dbu_pm=1000, step=1, origin_x=-2, origin_y=2, rounding="exact"), limits)
    rule = DevelopmentRule("LOCAL.S.1", 20, 0, 8)
    registry = Registry(GridPolicy(rule_bundle=rule.digest, x_period=1, y_period=1),
                        "v1", 1, (source,))
    seeds = assign([Slot(1, "mechanism")], 19, "wide-v1", "batch")
    return Binding(
        register_template(spec, source, policy), policy, seeds, registry,
        Charge("drc", "run", "w-000001", 0, 0, "baseline-1", "baseline", batch_id="batch"),
        out, flat, "right", Goal(rule.name, ("left", "right"), Rect(10, 0, 24, 16),
                                Interval(0, 16), layer=20, datatype=0), rule,
    )


def test_wide_mechanism_replay(tmp_path: Path) -> None:
    binding = fixture(tmp_path / "first")
    seed = binding.seeds.rows[0]
    ledger = Ledger("mechanism", {"drc": 1}, seconds=30)
    first = sample_mechanism(binding.template, seed, binding, ledger)
    assert first.baseline.report.is_file() and first.baseline.scope == "full"
    assert first.baseline.gds.is_file() and first.baseline.markers == ()
    assert ledger.balance("drc").completed == ledger.balance("drc").charged == 1
    assert ledger.events[0].request.task_id == seed.task_id
    assert first.parameters == (("dx", -10 + seed.seed % 3),)
    assert [(f.layer, f.datatype) for f in first.initial.features] == [(20, 0), (20, 0), (21, 2)]
    assert first.placement.allowed and first.before.features[2] == first.initial.features[2]
    assert first.before.features[1].points[0][0] == 26
    assert first.initial.features[1].points[0][0] == 26 + first.parameters[0][1]
    assert first.grid.origin_x == -2 and first.grid.rounding == "exact"
    other = replace(fixture(tmp_path / "second"), cache=first.baseline)
    replay = sample_mechanism(other.template, seed, other, ledger)
    assert replay.parameters == first.parameters and replay.placement.key == first.placement.key
    assert replay.baseline == first.baseline and ledger.balance("drc").charged == 1
    for bad in (replace(first.baseline, scope="window"),
                replace(first.baseline, rule_bundle="b" * 64),
                replace(first.baseline, material_digest="c" * 64)):
        with pytest.raises(ValueError, match="baseline"):
            sample_mechanism(other.template, seed, replace(other, cache=bad), ledger)


def test_wide_unrounded(tmp_path: Path) -> None:
    binding = fixture(tmp_path / "bad", end_pm=12500)
    ledger = Ledger("invalid", {"drc": 0}, seconds=30)
    with pytest.raises(ValueError, match="exact"):
        sample_mechanism(binding.template, binding.seeds.rows[0], binding, ledger)
    assert ledger.events == () and not binding.registry.history and not binding.out.exists()


def test_baseline_artifacts_and_tamper(tmp_path: Path) -> None:
    import json

    binding = fixture(tmp_path / "audit")
    seed = binding.seeds.rows[0]
    ledger = Ledger("audit", {"drc": 1}, seconds=30)
    result = sample_mechanism(binding.template, seed, binding, ledger)
    evidence = json.loads((binding.out / "sample.json").read_bytes())
    assert evidence["placement"]["key"]["digest"] == result.placement.key.digest
    assert evidence["sample"]["seed"] == seed.seed and not evidence["cache_hit"]
    assert [x["state"] for x in evidence["events"]] == [
        "reserved", "charged", "started", "completed",
    ]
    report = json.loads(result.baseline.report.read_bytes())
    assert report["engine"] == "0.30.14" and report["elapsed_seconds"] >= 0
    assert report["exit_code"] == 0 and not report["markers"]
    assert report["gds"] == report["after_sha256"] == result.baseline.gds_sha256
    corrupted = replace(result.baseline, report=tmp_path / "corrupted.json")
    corrupted.report.write_bytes(b"{}")
    with pytest.raises(ValueError, match="baseline"):
        sample_mechanism(binding.template, seed, replace(binding, cache=corrupted), ledger)
    assert ledger.balance("drc").charged == 1


def test_wrong_rule_layer_never_checks(tmp_path: Path) -> None:
    binding = fixture(tmp_path / "mismatch")
    invalid = replace(binding, goal=replace(binding.goal, datatype=1))
    ledger = Ledger("invalid", {"drc": 0}, seconds=30)
    with pytest.raises(ValueError, match="target"):
        sample_mechanism(binding.template, binding.seeds.rows[0], invalid, ledger)
    assert not ledger.events


def test_actual_dirty_baseline_is_charged_and_never_sampled(tmp_path: Path) -> None:
    binding = fixture(tmp_path / "dirty", end_pm=20000)
    ledger = Ledger("dirty", {"drc": 1}, seconds=30)
    with pytest.raises(ValueError, match="unclean"):
        sample_mechanism(binding.template, binding.seeds.rows[0], binding, ledger)
    assert ledger.balance("drc").completed == 1
    assert not binding.registry.history


def test_dirty_proof_keeps_completed_events(tmp_path: Path) -> None:
    import json

    binding = fixture(tmp_path / "rejected", end_pm=20000)
    ledger = Ledger("rejected", {"drc": 1}, seconds=30)
    with pytest.raises(ValueError, match="unclean"):
        sample_mechanism(binding.template, binding.seeds.rows[0], binding, ledger)
    events = json.loads((binding.out / "events.json").read_bytes())
    assert [e["state"] for e in events] == ["reserved", "charged", "started", "completed"]
    assert events[-1]["request"]["event_id"] == "baseline-1"
