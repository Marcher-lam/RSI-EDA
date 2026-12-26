"""M99 contract: one-command acceptance of single-pair repair and regressions."""

import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.synthetic.acceptance import accept_pair

_TOOL = '''#!{python}
import sys
import klayout.db as db
import klayout.rdb as rdb

if sys.argv[1:] == ["-v"]:
    print("KLayout 0.30.14")
    sys.exit(0)
args = sys.argv[1:]
source = next(a[len("in_gds="):] for a in args if a.startswith("in_gds="))
target = next(a[len("report_file="):] for a in args if a.startswith("report_file="))
layout = db.Layout()
layout.read(source)
cell = layout.top_cell()
layer_index = layout.layer_indexes()[0]
u = layout.dbu
objects = []
for shape in cell.each_shape(layer_index):
    box = shape.bbox()
    props = layout.properties(shape.prop_id)
    objects.append((props[0][1], box.left, box.bottom, box.right, box.top))
database = rdb.ReportDatabase("OFFLINE M99")
database.top_cell_name = cell.name
report_cell = database.create_cell(cell.name)
category = database.create_category("TEST.S.1")
for role_a, ax0, ay0, ax1, ay1 in objects:
    if not role_a.startswith("left"):
        continue
    for role_b, bx0, by0, bx1, by1 in objects:
        if not role_b.startswith("right"):
            continue
        lo = max(ay0, by0)
        hi = min(ay1, by1)
        gap = bx0 - ax1
        if 0 < gap < 9 and hi > lo:
            lhs = db.DEdge(ax1 * u, hi * u, ax1 * u, lo * u)
            rhs = db.DEdge(bx0 * u, lo * u, bx0 * u, hi * u)
            database.create_item(report_cell, category).add_value(db.DEdgePair(lhs, rhs))
database.save(target)
'''

BASE_OBJECTS = {
    "left_a": {"x0": 0, "y0": 0, "x1": 10, "y1": 12},
    "right_a": {"x0": 14, "y0": 2, "x1": 26, "y1": 14},
    "left_b": {"x0": 0, "y0": 20, "x1": 10, "y1": 32},
    "right_b": {"x0": 14, "y0": 22, "x1": 26, "y1": 34},
}


def _write_profile(tmp_path: Path) -> Path:
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL.format(python=sys.executable))
    tool.chmod(0o700)
    deck = tmp_path / "deck.lydrc"
    deck.write_bytes(b"offline deck\n")
    digest = sha256(deck.read_bytes()).hexdigest()

    def process(top: str) -> dict[str, object]:
        identity = dict(
            klayout_path=str(tool),
            klayout_version="0.30.14",
            deck_sha256=digest,
        )
        return {
            **identity,
            "approval_source": "offline/approval",
            "permission_source": "offline/permission",
            "top_cell": top,
            "dbu_nm": "1",
            "grid_dbu": 1,
            "grid_origin_dbu": [0, 0],
            "layer": 71,
            "datatype": 3,
            "spacing_rule": "TEST.S.1",
            "scope": "full",
            "observed": {
                **identity,
                "source": "offline/probe",
                "deck_path": str(deck),
                "spacing_rules": [["TEST.S.1", 71, 3]],
            },
        }

    exploration = {
        "registration": "M09-offline",
        "attempt_id": 1,
        "acceptance": "target_strict",
        "snapshot": "empty",
        "process": process("PAIR"),
        "catalog": ["TEST.S.1"],
        "grid_policy": {"rule_bundle": "fixture", "x_period": 2, "y_period": 1},
        "pair": {
            "task": {
                "run_id": "m99", "batch_id": "batch", "task_id": "pair",
                "revision": 1, "family_id": "family", "root_seed": 99,
            },
            "profile": {
                "cell_id": "sample", "template_version": "pair-v1",
                "sampler_version": "declared-v1", "source": "offline",
                "source_license": "offline", "material_digest": "a" * 64,
                "grid": {"dbu_pm": 1000, "step": 1, "origin_x": 0,
                         "origin_y": 0, "rounding": "exact"},
                "rule_bundle": "fixture", "top": "PAIR", "layer": 71,
                "datatype": 3, "rule": "TEST.S.1", "tolerance_dbu": 0,
                "grant": {"owner": "PAIR", "definition": "rect", "layer": 71,
                          "datatype": 3, "action": "translate_x",
                          "placements": ["right_route"]},
                "partitions": ["net1", "net2"],
                "bounds": {"x0": 0, "y0": 0, "x1": 40, "y1": 20},
                "max_dx": 8,
                "budget": {"max_actions": 1, "max_drc": 3, "timeout_s": 30},
                "allowed_incidental": [],
            },
            "left": {"x0": 0, "y0": 0, "x1": 10, "y1": 12},
            "right": {"x0": 20, "y0": 2, "x1": 32, "y1": 14},
            "move_role": "right_route", "dx": -6, "target_id": "spacing",
            "window": {"x0": 10, "y0": 2, "x1": 14, "y1": 12},
            "interval": {"lo": 3, "hi": 11},
            "min_count": 1, "max_count": 1,
        },
        "move": {"role": "right_route", "action": "translate_x", "dx": 5},
        "endpoints": [
            {"role": role, "x": x, "y": y}
            for role, x in (("left_route", 5), ("right_route", 20))
            for y in (4, 8)
        ],
        "xor_limit_dbu2": 200,
        "docker": None,
        "reference": {"role": "right_route", "action": "translate_x", "dx": 6, "fee": 2},
    }
    repair = {
        "registration": "M20-offline",
        "config_version": "m99-repair-v1",
        "attempt_id": 2,
        "task": {
            "run_id": "m99", "batch_id": "batch", "task_id": "fixture",
            "revision": 1, "family_id": "family", "root_seed": 99,
        },
        "process": process("PAIR4"),
        "catalog": ["TEST.S.1"],
        "docker": None,
        "budget": {"max_drc": 3, "timeout_s": 30},
        "layout": {
            "top": "PAIR4", "layer": 71, "datatype": 3, "dbu_pm": 1000,
            "objects": BASE_OBJECTS,
        },
        "targets": [
            {
                "target_id": "t-a", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 2, "x1": 14, "y1": 12},
                "interval": {"lo": 2, "hi": 12},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_a", "right_a"], "expect": "violation",
            },
            {
                "target_id": "t-b", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 22, "x1": 14, "y1": 32},
                "interval": {"lo": 22, "hi": 32},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_b", "right_b"], "expect": "violation",
            },
        ],
        "assignment": ["t-a", "t-b"],
        "fixed_roles": ["left_a", "left_b"],
        "editable_roles": ["right_a", "right_b"],
        "max_dx": 8,
        "grid_step": 1,
        "bounds": {"x0": 0, "y0": 0, "x1": 40, "y1": 40},
        "partitions": [["left_a"], ["right_a"], ["left_b"], ["right_b"]],
        "endpoints": [
            {"role": "left_a", "x": 5, "y": 4},
            {"role": "left_a", "x": 5, "y": 8},
            {"role": "right_a", "x": 20, "y": 4},
            {"role": "right_a", "x": 20, "y": 8},
            {"role": "left_b", "x": 5, "y": 24},
            {"role": "left_b", "x": 5, "y": 28},
            {"role": "right_b", "x": 20, "y": 24},
            {"role": "right_b", "x": 20, "y": 28},
        ],
    }
    profile = {
        "registration": "M99-offline",
        "deletion_probe": {"attempt_id": 4, "max_drc": 1, "timeout_s": 60},
        "config_version": "m99-acceptance-v1",
        "exploration": exploration,
        "repair": repair,
    }
    path = tmp_path / "m99-profile.json"
    path.write_text(json.dumps(profile))
    return path


def test_accepted_pair(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    out = tmp_path / "acceptance"
    run = accept_pair(profile, out)

    assert run.registration == "M99-offline"
    assert run.config_version == "m99-acceptance-v1"
    assert run.exploration.outcome == "REPAIRED"
    assert run.exploration.commit == "NOT_REQUESTED"
    assert (run.exploration.g1, run.exploration.g2) == ("ADMITTED", "PASSED")
    assert run.reference.outcome == "REPAIRED"
    assert run.reference.commit == "NOT_REQUESTED"
    assert run.reference.attempt_id == 2 and run.exploration.attempt_id == 1
    assert run.reference.task == run.exploration.task
    ref = [json.loads(row) for row in (out / "reference/events.jsonl").read_bytes().splitlines()]
    actual = [json.loads(row) for row in (out / "exploration/events.jsonl").read_bytes().splitlines()]
    assert datetime.fromisoformat(ref[-1]["timestamp"]) <= datetime.fromisoformat(actual[0]["timestamp"])
    events = [event["event_id"] for event in actual]
    assert events.index("qualification") < events.index("g1") < events.index("action")
    visible = actual[events.index("qualification")]["actor_view"]
    assert visible["solvability"] == "solvable" and "reference" not in json.dumps(visible)
    assert "reference" not in json.loads((out / "exploration/profile.json").read_bytes())
    assert len({stage["verification_id"] for arm in (run.exploration, run.reference)
                for stage in arm.checks.values()}) == 6
    for name in ("baseline", "initial"):
        for key in ("gds_sha256", "report_sha256"):
            assert run.reference.checks[name][key] == run.exploration.checks[name][key]
    for trial in (run.exploration, run.reference):
        for stage in ("baseline", "initial", "candidate"):
            check = trial.checks[stage]
            assert check["status"] == "VERIFIED"
            assert check["verification_id"] and check["report_sha256"] and check["gds_sha256"]
    assert (
        run.exploration.checks["candidate"]["gds_sha256"]
        != run.reference.checks["candidate"]["gds_sha256"]
    )
    assert run.qualification.status == "ADMITTED"
    assert run.qualification.solvable and run.qualification.reference_cost == 2
    assert run.qualification.reason == "reference_verified"
    assert run.delivery.status == "DELIVERED"
    assert run.delivery.task_outcome == "PARTIAL" and not run.delivery.recorded_success
    assert run.delivery.accepted_event_id == "accept-a"
    assert run.delivery.gds_path is not None
    accepted_digest = run.delivery.gds_sha256
    assert accepted_digest is not None
    assert sha256(Path(run.delivery.gds_path).read_bytes()).hexdigest() == accepted_digest
    assert run.replay.ok and run.replay.evidence_complete
    assert run.replay.accepted == 1 and run.replay.rejected == 5
    assert run.replay.submit_statuses == (
        "INVALID", "ACCEPTED", "REJECTED", "REJECTED", "REJECTED", "REJECTED",
    )
    state_doc = json.loads((out / "repair-state" / "state.json").read_text())
    assert run.replay.parent_digest == state_doc["parent_digest"]
    assert run.replay.revision == state_doc["revision"]
    assert state_doc["accepted"][0]["event_id"] == "accept-a"
    assert state_doc["accepted"][0]["candidate_digest"] == accepted_digest
    summary = json.loads((out / "acceptance.json").read_text())
    assert summary["registration"] == "M99-offline"
    assert summary["config_version"] == "m99-acceptance-v1"
    assert summary["command"][1:3] == ["-m", "rsi_eda.synthetic.acceptance"]
    assert summary["qualification"]["actor_view"]["solvability"] == "solvable"
    assert summary["repair"]["candidate_a"]["delta"]["removed"]
    assert summary["repair"]["fees"]["steps"]["charged"] == 2
    assert summary["repair"]["fees"]["initial_charges"]
    assert summary["repair"]["delivery"]["report_path"] is not None
    assert summary["reference"]["delta"] is not None
    assert {item["code"] for item in summary["results"]} == {
        "A01", "A02", "A07", "A08", "A09", "A10",
    }
    assert all(item["ok"] for item in summary["results"])
    assert (out / "exploration" / "baseline" / "report.lyrdb").is_file()
    assert (out / "reference" / "candidate" / "layout.gds").is_file()


def test_refuse_and_retain(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    out = tmp_path / "acceptance"
    run = accept_pair(profile, out)
    results = {item.code: item for item in run.results}

    assert set(results) == {"A01", "A02", "A07", "A08", "A09", "A10"}
    assert all(item.ok for item in run.results)
    a02 = results["A02"].detail
    for token in (
        "missing=REJECTED", "missing_marker", "wrong_site", "wrong_roles",
        "ambiguous", "too_many", "extra=REJECTED", "incidental",
    ):
        assert token in a02
    a07 = results["A07"].detail
    for token in (
        "missing_report=UNVERIFIED", "report_changed=INVALID",
        "gds_changed=INVALID", "scope=UNVERIFIED", "catalog=UNVERIFIED",
    ):
        assert token in a07
    a08 = results["A08"].detail
    for token in ("delete=REJECTED", "short=REJECTED", "detached=REJECTED",
                  "cumulative", "cumulative XOR"):
        assert token in a08
    a09 = results["A09"].detail
    assert "strict=REJECTED/target_retained" in a09
    assert "block=ADVANCE/count_decreased/complete=False" in a09
    assert "move_strict=new_location" in a09 and "move_block=new_location" in a09
    assert "count_drop=REJECTED/new_location/removed=2/added=1" in a09
    a10 = results["A10"].detail
    assert "replaced=INVALID" in a10 and "candidate artifact changed" in a10
    assert "accept=ACCEPTED" in a10
    assert "stale=REJECTED/stale parent" in a10
    assert "reject=REJECTED/new_location" in a10
    assert "delivered_equals_accepted=True" in a10
    assert "['replaced-after-verify', 'accept-a', 'stale-permit', 'reject-b', 'edited-after-verify']" in a10
    assert "replay=True" in a10
    state_doc = json.loads((out / "repair-state" / "state.json").read_text())
    assert [item["event_id"] for item in state_doc["accepted"]] == ["accept-a"]
    assert [item["event_id"] for item in state_doc["failures"]] == [
        "replaced-after-verify", "accept-a", "stale-permit", "reject-b", "edited-after-verify",
    ]
    assert run.delivery.status == "DELIVERED"
    assert run.delivery.accepted_event_id == "accept-a"
    assert [item.event_id for item in run.delivery.failures] == [
        "replaced-after-verify", "accept-a", "stale-permit", "reject-b", "edited-after-verify",
    ]
    assert run.delivery.gds_path is not None
    delivered = Path(run.delivery.gds_path).read_bytes()
    assert sha256(delivered).hexdigest() == state_doc["accepted"][0]["candidate_digest"]
    assert run.replay.ok and run.replay.accepted == 1 and run.replay.rejected == 5


def test_accepted_pair_reference_must_qualify_before_action(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    data = json.loads(profile.read_bytes())
    data["exploration"]["reference"]["dx"] = 1
    profile.write_text(json.dumps(data))
    out = tmp_path / "failed"
    with pytest.raises(ValueError, match="reference"):
        accept_pair(profile, out)
    assert not (out / "exploration").exists()
    assert not (out / "repair").exists()


@pytest.mark.parametrize("damage", ["mixed", "duplicate", "nan", "overflow"])
def test_accepted_pair_rejects_untrusted_configuration(tmp_path: Path, damage: str) -> None:
    profile = _write_profile(tmp_path)
    raw = profile.read_text()
    if damage == "mixed":
        raw = raw.replace('"M99-offline"', '"M99"')
    elif damage == "duplicate":
        raw = raw.replace('"dx": 6', '"dx": 2, "dx": 6')
    else:
        raw = raw[:-1] + ', "invalid": ' + ("NaN" if damage == "nan" else "1e400") + "}"
    profile.write_text(raw)
    out = tmp_path / "unused"
    with pytest.raises(ValueError):
        accept_pair(profile, out)
    assert not out.exists()


@pytest.mark.parametrize("reverse", [False, True])
def test_accepted_pair_has_two_independent_physical_steps(tmp_path: Path, reverse: bool) -> None:
    import klayout.db as db

    profile = _write_profile(tmp_path)
    data = json.loads(profile.read_bytes())
    if reverse:
        data["repair"]["assignment"].reverse()
        profile.write_text(json.dumps(data))
    out = tmp_path / "planned"
    run = accept_pair(profile, out)
    assert run.replay.ok and run.replay.evidence_complete, run.replay.reason
    assert run.fixture.ledger.balance("drc").charged == 3
    assert run.fixture.ledger.balance("drc").remaining == 0
    order = ["right_b", "right_a"] if reverse else ["right_a", "right_b"]
    events = [json.loads(p.read_bytes()) for p in sorted((out / "repair-state/events").glob("*.json"))]
    issued = [e["data"] for e in events if e["kind"] == "verify"]
    assert len(issued) == 2
    before = {role: row["x0"] for role, row in BASE_OBJECTS.items()}
    for item, role, dx in zip(issued, order, (5, 1), strict=True):
        assert json.loads(item["action_inputs"]) == {"action": "translate_x", "role": role, "dx": dx}
        assert item["target_id"] == "t-" + role[-1]
        req = item["run"]["request"]
        assert req["batch_id"] == "batch" and req["attempt_id"] == 2
        layout = db.Layout()
        layout.read(item["run"]["gds_path"])
        actual = {layout.properties(shape.prop_id)[0][1]: shape.bbox().left
                  for shape in layout.top_cell().each_shape(layout.layer_indexes()[0])}
        before[role] += dx
        assert actual == before
    assert issued[1]["parent_run"] == issued[0]["run"]
    assert run.delivery.report_path and run.delivery.gds_path
    assert Path(run.delivery.report_path).read_bytes() == Path(issued[0]["run"]["report_path"]).read_bytes()
    assert Path(run.delivery.gds_path).read_bytes() == Path(issued[0]["run"]["gds_path"]).read_bytes()
    summary = json.loads((out / "acceptance.json").read_bytes())["repair"]
    assert summary["delivery"]["outcome"] == "PARTIAL"
    assert summary["delivery"]["recorded_success"] is False
    assert summary["replay"]["evidence_complete"] is True
    assert summary["fees"]["total"]["charged"] == 3
    assert len(summary["fees"]["step_charges"]) == 8


def test_accepted_pair_never_opens_an_additional_drc_budget(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    data = json.loads(profile.read_bytes())
    data["repair"]["budget"]["max_drc"] = 1
    profile.write_text(json.dumps(data))
    out = tmp_path / "insufficient"
    with pytest.raises(ValueError, match="budget"):
        accept_pair(profile, out)
    assert not out.exists()


def test_refuse_and_retain_failed_candidate_fees(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text().replace(
        "layout = db.Layout()", "if 'checks-candidate-b' in source: sys.exit(8)\nlayout = db.Layout()",
    ))
    out = tmp_path / "failure"
    with pytest.raises(ValueError, match="candidate check unverified"):
        accept_pair(profile, out)
    receipt = json.loads((out / "repair/candidate-b-execution.json").read_bytes())
    assert receipt["run"]["exit_code"] == 8 and receipt["run"]["reason"]
    assert receipt["balance"]["charged"] == 3
    assert receipt["balance"]["remaining"] == 0
    assert [item["state"] for item in receipt["charges"]] == [
        "reserved", "charged", "started", "failed",
    ]
    assert all(item["request"]["event_id"] == "candidate-b" for item in receipt["charges"])
    assert not (out / "acceptance.json").exists()
    assert len(json.loads((out / "repair-state/state.json").read_bytes())["accepted"]) == 1
    assert (out / "delivery/final/layout.gds").read_bytes() == (out / "repair/candidate-a.gds").read_bytes()
    a = json.loads((out / "repair/candidate-a-execution.json").read_bytes())
    assert (out / "delivery/final/report.lyrdb").read_bytes() == Path(a["run"]["report_path"]).read_bytes()


def test_refuse_and_retain_actual_matrix_inputs(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    raw = json.loads(profile.read_text().replace("TEST.S.1", "MOVED.S.7"))
    repair = raw["repair"]
    repair["assignment"].reverse()
    for box in [repair["bounds"], *repair["layout"]["objects"].values(),
                *(target["window"] for target in repair["targets"])]:
        box["x0"] += 100
        box["x1"] += 100
    for point in repair["endpoints"]:
        point["x"] += 100
    profile.write_text(json.dumps(raw))
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text().replace("TEST.S.1", "MOVED.S.7"))
    out = tmp_path / "shifted"
    run = accept_pair(profile, out)
    results = {row.code: row for row in run.results}
    assert all(row.ok for row in run.results), results
    summary = json.loads((out / "acceptance.json").read_bytes())
    matrix = summary["evidence"]
    assert matrix["A02"]["actor_calls"] == 0
    assert matrix["A07"]["timeout"]["status"] == "UNVERIFIED"
    assert matrix["A07"]["construction"]["status"] == "INVALID"
    assert matrix["A07"]["restored"]["digest"] == matrix["A07"]["original_lock"]
    checks = matrix["A08"]
    assert checks["delete"]["objects"] == "REJECTED"
    assert checks["short"]["no_shorts"] == "REJECTED"
    assert checks["short"]["role"] == "right_b" and checks["short"]["rect"]["x0"] == 110
    assert checks["detached"]["reachability"] == "REJECTED"
    assert checks["detached"]["authorization"] == checks["detached"]["no_shorts"] == "PASSED"
    assert checks["bounds"]["authorization"] == "REJECTED"
    assert checks["missing_endpoints"]["reachability"] == "UNVERIFIED"
    assert checks["cumulative"]["accepted_steps"] == 1
    assert checks["cumulative"]["status"] == "REJECTED"
    assert matrix["A09"]["assigned"] == "t-a"
    for section in ("other", "relocation", "comparison"):
        row = matrix["A09"][section]
        strict, block = row["target_strict"], row["block_progress"]
        assert strict["target_status"] == block["target_status"]
        assert len(block["target_status"]) == 2
        assert strict["assigned_status"] == block["assigned_status"]
        assert len(strict["assigned_status"]) == 1
    comparison = matrix["A09"]["initial_to_b"]
    assert [row["rule"] for row in comparison["added"]] == ["MOVED.S.7"]
    assert len(comparison["removed"]) == 2
    assert all(row["rule"] == "MOVED.S.7" for row in comparison["removed"])


def test_refuse_and_retain_replays_resubmission_and_edits(tmp_path: Path) -> None:
    run = accept_pair(_write_profile(tmp_path), tmp_path / "a10")
    output = json.loads((run.out / "acceptance.json").read_bytes())
    assert [v.event_id for v in run.delivery.failures] == [
        "replaced-after-verify", "accept-a", "stale-permit", "reject-b", "edited-after-verify",
    ]
    evidence = output["evidence"]["A10"]
    assert evidence["replaced"]["before"] == run.delivery.gds_sha256
    assert evidence["replaced"]["after"] != evidence["replaced"]["before"]
    assert evidence["replaced"]["issued_path"] == str(run.out / "faults/replaced-after-verify.gds")
    assert evidence["replaced"]["issued"] is True
    proof_dir = run.out / "faults/permit-state"
    fault_events = [json.loads(path.read_bytes()) for path in sorted((proof_dir / "events").glob("*.json"))]
    assert [row["kind"] for row in fault_events] == ["verify", "submit"]
    assert fault_events[0]["data"]["verification"] == fault_events[1]["data"]["verification"]
    assert fault_events[0]["data"]["verification"]["candidate_path"] == evidence["replaced"]["issued_path"]
    assert fault_events[1]["recorded"]["reason"] == "candidate artifact changed"
    assert not json.loads((proof_dir / "state.json").read_bytes())["accepted"]
    assert evidence["first"] == evidence["repeat"]
    assert evidence["conflict"]["reason"] == "event id reused with different content"
    assert evidence["edited"]["reason"] == "draft edited after verification"
    assert evidence["edited"]["parent_digest"] == evidence["first"]["parent_digest"]
    assert run.replay.accepted == 1 and run.replay.evidence_complete
    assert run.fixture.ledger.balance("drc").remaining == 0
    assert evidence["remaining"] == 0
    assert [v.reason for v in run.delivery.failures][-2:] == [
        "new_location", "draft edited after verification",
    ]


@pytest.mark.parametrize("stage", ["initial", "candidate"])
def test_accepted_pair_rechecks_hidden_material(tmp_path: Path, stage: str) -> None:
    profile = _write_profile(tmp_path)
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text() + f"""
from pathlib import Path
path = Path(source)
if '/exploration/{stage}/' in path.as_posix():
    ref = next(p for p in path.parents if p.name == "exploration").parent / "reference"
    (ref / "initial/report.lyrdb").write_bytes(b"substituted")
""")
    out = tmp_path / "integrity"
    with pytest.raises(ValueError, match="reference"):
        accept_pair(profile, out)
    events = [json.loads(row) for row in (out / "exploration/events.jsonl").read_bytes().splitlines()]
    if stage == "initial":
        result = json.loads((out / "exploration/result.json").read_bytes())
        assert (result["g1"], result["g2"]) == ("UNVERIFIED", "NOT_RUN")
        assert not any(row["event_id"] == "g1" and row["status"] == "ADMITTED" for row in events)
        assert all(event["event_id"] != "action" for event in events)
        assert not (out / "exploration/candidate").exists()
    assert not (out / "repair").exists()
    assert not (out / "acceptance.json").exists()


def test_accepted_pair_fee_capture_on_python310(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sys, "exception", raising=False)
    run = accept_pair(_write_profile(tmp_path), tmp_path / "legacy-python")
    assert run.replay.evidence_complete


@pytest.mark.parametrize("what", ["fixed_action", "reference_result", "outer", "repair"])
def test_accepted_pair_locks_registered_profiles_and_results(tmp_path: Path, what: str) -> None:
    profile = _write_profile(tmp_path)
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text() + f"""
from pathlib import Path
import json
src = Path(source)
if "/reference/candidate/" in source and "{what}" == "fixed_action":
    out = next(p for p in src.parents if p.name == "reference").parent
    fixed = out / "exploration-profile.json"
    content = json.loads((out / "profile.json").read_bytes())["exploration"]
    content.pop("reference")
    content["move"]["dx"] = 6
    fixed.write_text(json.dumps(content, sort_keys=True))
if "/exploration/initial/" in source and "{what}" == "reference_result":
    out = next(p for p in src.parents if p.name == "exploration").parent
    (out / "reference/result.json").write_bytes(b"{{}}")
if "checks-candidate-b" in source and "{what}" in ("outer", "repair"):
    out = next(p for p in src.parents if p.name == "checks-candidate-b").parent
    f = out / ("profile.json" if "{what}" == "outer" else "repair-profile.json")
    f.write_bytes(b"{{}}")
""")
    out = tmp_path / "tamper"
    with pytest.raises(ValueError):
        accept_pair(profile, out)
    if what == "reference_result":
        result = json.loads((out / "exploration/result.json").read_bytes())
        assert result["g1"] == "UNVERIFIED" and result["g2"] == "NOT_RUN"
    if what in ("fixed_action", "reference_result"):
        assert not (out / "exploration/candidate").exists()
        assert not (out / "repair").exists()
    assert not (out / "acceptance.json").exists()


def test_refuse_and_retain_zero_marker_deletion(tmp_path: Path) -> None:
    import klayout.db as db
    import klayout.rdb as rdb

    out = tmp_path / "zero"
    run = accept_pair(_write_profile(tmp_path), out)
    row = json.loads((out / "acceptance.json").read_bytes())["evidence"]["A08"]["delete"]
    layout = db.Layout()
    layout.read(row["gds"])
    shapes = {layout.properties(shape.prop_id)[0][1]: shape.bbox().left
              for shape in layout.top_cell().each_shape(layout.layer_indexes()[0])}
    assert shapes == {"left_a": 0, "right_a": 19, "left_b": 0}
    assert row["status"] == row["objects"] == "REJECTED"
    assert row["sha256"] == row["run"]["gds_sha256"] == sha256(Path(row["gds"]).read_bytes()).hexdigest()
    report = rdb.ReportDatabase("zero")
    report.load(row["run"]["report_path"])
    assert report.num_items() == row["marker_count"] == 0
    assert row["balance"]["charged"] == row["balance"]["completed"] == row["balance"]["limit"] == 1
    assert row["run"]["request"]["attempt_id"] == 4
    assert [e["state"] for e in row["charges"]] == ["reserved", "charged", "started", "completed"]
    assert len(run.fixture.ledger.events) == 12
    assert run.replay.ok and run.replay.evidence_complete and run.replay.accepted == 1
    assert run.delivery.accepted_event_id == "accept-a"


@pytest.mark.parametrize("fault", ["missing", "limit", "attempt"])
def test_refuse_and_retain_requires_deletion_budget(tmp_path: Path, fault: str) -> None:
    profile = _write_profile(tmp_path)
    data = json.loads(profile.read_bytes())
    if fault == "missing":
        del data["deletion_probe"]
    elif fault == "limit":
        data["deletion_probe"]["max_drc"] = True
    else:
        data["deletion_probe"]["attempt_id"] = data["repair"]["attempt_id"]
    profile.write_text(json.dumps(data))
    out = tmp_path / "missing"
    with pytest.raises(ValueError, match="deletion"):
        accept_pair(profile, out)
    assert not out.exists()


@pytest.mark.parametrize("damage", ["unfinished", "nonzero"])
def test_refuse_and_retain_deletion_is_not_assumed_clean(tmp_path: Path, damage: str) -> None:
    profile = _write_profile(tmp_path)
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text().replace(
        "database.save(target)", f"""
if 'checks-delete' in source:
    if '{damage}' == 'unfinished':
        sys.exit(6)
    database.create_item(report_cell, category).add_value(db.DEdgePair(
        db.DEdge(0.010, 0.032, 0.010, 0.022), db.DEdge(0.014, 0.022, 0.014, 0.032)))
database.save(target)""",
    ))
    out = tmp_path / "abnormal"
    result = accept_pair(profile, out)
    assert not next(row for row in result.results if row.code == "A08").ok
    fault = json.loads((out / "acceptance.json").read_bytes())["evidence"]["A08"]["delete"]
    assert fault["marker_count"] == (None if damage == "unfinished" else 1)
    assert fault["balance"]["charged"] == 1
    assert fault["charges"][-1]["state"] == ("failed" if damage == "unfinished" else "completed")
    assert result.delivery.accepted_event_id == "accept-a"


def test_refuse_and_retain_replays_after_last_external_check(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    tool = tmp_path / "tool.py"
    tool.write_text(tool.read_text() + """
from pathlib import Path
if 'checks-delete' in source:
    folder = next(p for p in Path(source).parents if p.name == 'faults')
    (folder.parent / 'repair/candidate-b.gds').write_bytes(b'changed')
""")
    run = accept_pair(profile, tmp_path / "late-change")
    assert not run.replay.ok and not run.replay.evidence_complete
    assert not next(row for row in run.results if row.code == "A10").ok
