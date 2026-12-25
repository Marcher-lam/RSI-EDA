from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g2 import judge
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.runtime.budget import Ledger
from rsi_eda.synthetic.pair import Grant
from rsi_eda.wide.catalog import register_template
from rsi_eda.wide.mechanism import Plate, ResolvedScene, sample_mechanism
from rsi_eda.wide.mechanism_backend import Action, Environment, edit_mechanism, open_mechanism
from .test_mechanism import fixture


def sample(tmp_path: Path, backup: bool, remote: bool = False) -> tuple[ResolvedScene, Environment]:
    base = fixture(tmp_path / "baseline")
    a, b, via = base.material.plates
    plates = (a, b, via, Plate("overlap", "a", 20, 0, Rect(0, 4000, 9000, 12000))) if backup else (
        a, b, replace(via, pm=Rect(9000, 4000, 11000, 8000)),
    )
    if remote:
        plates = (a, replace(b, pm=Rect(26000, 0, 38000, 24000)), via,
                  Plate("overlap", "a", 20, 0, Rect(0, 16000, 9000, 24000)))
    flat = replace(base.material, plates=plates)
    source = replace(base.template.source, material_digest=flat.digest)
    edge = Grant(owner="MECH", definition="rect", layer=20, datatype=0,
                 action="move_right", placements=("left",))
    grants = (*base.template.spec.actions, edge)
    permissions = replace(base.permissions, development=(source,), grants=grants)
    spec = replace(base.template.spec, roles=tuple(p.role for p in plates), actions=grants)
    template = register_template(spec, source, permissions)
    binding = replace(base, template=template, permissions=permissions, material=flat,
                      registry=replace(base.registry, sources=(source,)))
    if remote:
        binding = replace(binding, goal=replace(binding.goal, window=Rect(10, 0, 24, 24)))
    ledger = Ledger("physical", {"drc": 3, "measure": 2}, seconds=30)
    scene = sample_mechanism(template, binding.seeds.rows[0], binding, ledger)
    env = Environment(template, permissions, base.rule, ledger, base.charge, tmp_path / "edits",
                      Rect(-10, -10, 70, 70), 10,
                      (Endpoint("left", 1, 1), Endpoint("left", 2, 2),
                       Endpoint("right", 27, 1), Endpoint("right", 26, 2)), (("via", ((20, 0),)),))
    return scene, env


def test_mechanism_edge(tmp_path: Path) -> None:
    scene, env = sample(tmp_path, True)
    parent = open_mechanism(scene, env)
    assert parent.policy.targets and parent.report.markers
    action = Action("left", "move_right", -5, parent.report.gds_sha256, 1)
    result = edit_mechanism(scene, action, parent, env)
    assert result.interval == Interval(0, 16)
    measured = result.measurement
    assert measured and measured.decidable and measured.value == 8
    assert measured.worst and (measured.worst.x, measured.worst.y) == (9, 4)
    assert {c.object_id for c in measured.contributors} == {"overlap", "right"}
    assert result.verification.issued and result.verification.hard_status == "PASSED"
    assert result.verification.candidate_digest == sha256(result.report.gds.read_bytes()).hexdigest()
    assert judge(result.verification, parent.policy).task_complete
    assert result.report.markers == () and env.ledger.balance("drc").completed == 3
    assert parent.report.gds.read_bytes() != result.report.gds.read_bytes()
    for invalid in (replace(action, role="via"), replace(action, parent="stale"),
                    replace(action, delta=-12), replace(action, kind="translate_x")):
        with pytest.raises(ValueError):
            edit_mechanism(scene, invalid, parent, env)


def test_mechanism_disconnect(tmp_path: Path) -> None:
    scene, env = sample(tmp_path, False)
    parent = open_mechanism(scene, env)
    action = Action("left", "move_right", -5, parent.report.gds_sha256, 1)
    result = edit_mechanism(scene, action, parent, env)
    assert result.verification.issued and result.report.markers == ()
    assert result.verification.hard_status == "REJECTED"
    verdict = judge(result.verification, parent.policy)
    assert "partitions" in verdict.reason and not verdict.task_complete
    assert env.ledger.balance("drc").charged == 3
    assert env.ledger.balance("measure").completed == 1


def test_measurement_and_fees_are_sealed(tmp_path: Path) -> None:
    import json

    scene, env = sample(tmp_path, True)
    parent = open_mechanism(scene, env)
    action = Action("right", "translate_x", 5, parent.report.gds_sha256, 1)
    result = edit_mechanism(scene, action, parent, env)
    record = json.loads((result.report.report.parent / "measurement.json").read_bytes())
    assert record["interval"] == {"lo": 0, "hi": 16}
    assert record["measurement"]["value"] == 10 and record["worst"]["x"] == 12
    assert record["events"][-1]["state"] == "completed"
    assert record["events"][-1]["request"]["input_digest"] == result.report.gds_sha256


def test_takeover_outside_original_interval(tmp_path: Path) -> None:
    scene, env = sample(tmp_path, True, remote=True)
    parent = open_mechanism(scene, env)
    action = Action("left", "move_right", -5, parent.report.gds_sha256, 1)
    result = edit_mechanism(scene, action, parent, env)
    assert result.interval == Interval(0, 16)
    assert result.measurement and result.measurement.value == 10
    worst = result.global_measurement
    assert worst and worst.value == 8 and worst.worst and worst.worst.y == 16
    assert worst.contributors[0].object_id == "overlap"
    assert env.ledger.balance("measure").completed == 2


@pytest.mark.parametrize("missing", ["net", "original", "via"])
def test_incomplete_connectivity_is_not_a_physical_result(tmp_path: Path, missing: str) -> None:
    scene, env = sample(tmp_path, True)
    if missing == "via":
        env = replace(env, via_links=())
    elif missing == "net":
        env = replace(env, endpoints=tuple(e for e in env.endpoints if e.role != "right"))
    else:
        env = replace(env, endpoints=(*env.endpoints, Endpoint("right", 30, 2)))
    parent = open_mechanism(scene, env)
    action = Action("right", "translate_x", 5, parent.report.gds_sha256, 1)
    result = edit_mechanism(scene, action, parent, env)
    assert result.verification.status == "UNVERIFIED"
    assert judge(result.verification, parent.policy).decision == "UNVERIFIED"
