"""Offline M09 contract. Only the external KLayout batch process is replaced."""

import json
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.synthetic.demo import run_pair
from rsi_eda.synthetic.signature import SceneRegistry


def _report(path: Path, rows: list[tuple[str, int, int]], *, low: float = .002) -> None:
    database = rdb.ReportDatabase("OFFLINE ONLY")
    database.top_cell_name = "PAIR"
    cell = database.create_cell("PAIR")
    rules = {name: database.create_category(name) for name in ("TEST.S.1", "TEST.S.2")}
    for name, x1, x2 in rows:
        lhs = db.DEdge(x1 / 1000, .012, x1 / 1000, low)
        rhs = db.DEdge(x2 / 1000, low, x2 / 1000, .012)
        database.create_item(cell, rules[name]).add_value(db.DEdgePair(lhs, rhs))
    database.save(str(path))


def _registration(root: Path) -> dict[str, Any]:
    deck = root / "offline.lydrc"
    deck.write_bytes(b"offline only")
    tool = root / "batch"
    tool.write_text("""#!/bin/sh
set -eu
if [ "$1" = "-v" ]; then echo 'KLayout offline'; exit 0; fi
dir=$(dirname "$0")
case "$PWD" in
    */baseline/*) stage=baseline ;;
    */initial/*) stage=initial ;;
    */candidate/*) stage=candidate ;;
    *) exit 1 ;;
esac
echo "$stage" >> "$dir/calls"
if [ -f "$dir/$stage.lyrdb" ]; then
    cp "$dir/$stage.lyrdb" "${7#report_file=}"
fi
""")
    tool.chmod(0o700)
    _report(root / "baseline.lyrdb", [])
    _report(root / "initial.lyrdb", [("TEST.S.1", 10, 14)])
    _report(root / "candidate.lyrdb", [])
    identity = dict(klayout_path=str(tool), klayout_version="offline",
                    deck_sha256=sha256(deck.read_bytes()).hexdigest())
    return {
        "registration": "M09-offline", "attempt_id": 1,
        "acceptance": "target_strict", "snapshot": "empty",
        "process": {
            **identity, "approval_source": "offline/test", "permission_source": "offline/test",
            "top_cell": "PAIR", "dbu_nm": "1", "grid_dbu": 1, "grid_origin_dbu": [0, 0],
            "layer": 71, "datatype": 3, "spacing_rule": "TEST.S.1", "scope": "full",
            "observed": {**identity, "source": "test", "deck_path": str(deck),
                         "spacing_rules": [["TEST.S.1", 71, 3], ["TEST.S.2", 71, 3]]},
        },
        "catalog": ["TEST.S.1", "TEST.S.2"],
        "grid_policy": {"rule_bundle": "fixture", "x_period": 2, "y_period": 1},
        "pair": {
            "task": dict(run_id="run", batch_id="batch", task_id="pair", revision=1,
                         family_id="family", root_seed=42),
            "profile": {
                "cell_id": "sample", "template_version": "pair-v1", "sampler_version": "declared-v1",
                "source": "test", "source_license": "test", "material_digest": "a" * 64,
                "grid": dict(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"),
                "rule_bundle": "fixture", "top": "PAIR", "layer": 71, "datatype": 3,
                "rule": "TEST.S.1", "tolerance_dbu": 0,
                "grant": dict(owner="PAIR", definition="rect", layer=71, datatype=3,
                              action="translate_x", placements=["right_route"]),
                "partitions": ["net1", "net2"], "bounds": dict(x0=0, y0=0, x1=40, y1=20),
                "max_dx": 8, "budget": dict(max_actions=1, max_drc=3, timeout_s=30),
                "allowed_incidental": [],
            },
            "left": dict(x0=0, y0=0, x1=10, y1=12), "right": dict(x0=20, y0=2, x1=32, y1=14),
            "move_role": "right_route", "dx": -6, "target_id": "spacing",
            "window": dict(x0=10, y0=2, x1=14, y1=12), "interval": dict(lo=3, hi=11),
            "min_count": 1, "max_count": 1,
        },
        "move": dict(role="right_route", action="translate_x", dx=5),
        "endpoints": [dict(role=role, x=x, y=y) for role, x in
                      (("left_route", 5), ("right_route", 22)) for y in (4, 8)],
        "xor_limit_dbu2": 120, "docker": None,
    }


def _launch(root: Path, profile: dict[str, Any], expected: int) -> dict[str, Any]:
    source = root / "input.json"
    source.write_text(json.dumps(profile))
    out = root / "demo-001"
    command = [sys.executable, "-m", "rsi_eda.synthetic.demo",
               "--profile", str(source), "--out", str(out)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert result.returncode == expected, result.stderr or result.stdout
    saved: dict[str, Any] = json.loads((out / "result.json").read_bytes())
    assert json.loads(result.stdout) == saved
    assert (out / "profile.json").read_bytes() == source.read_bytes()
    assert saved["command"] == command
    assert saved["registration"] == "M09-offline"
    assert saved["commit"] == "NOT_REQUESTED"
    return saved


def test_real_repair(tmp_path: Path) -> None:
    """Exercise the real CLI and GDS readback. S0 alone runs the physical AC."""
    profile = _registration(tmp_path)
    trial = _launch(tmp_path, profile, 0)
    out = tmp_path / "demo-001"
    stages = ["baseline", "initial", "candidate"]
    assert (tmp_path / "calls").read_text().splitlines() == stages
    assert (trial["g1"], trial["g2"], trial["outcome"]) == ("ADMITTED", "PASSED", "REPAIRED")
    case = json.loads((out / "case.json").read_bytes())
    assert (case["snapshot"], case["acceptance"], case["solvability"]) == (
        "empty", "target_strict", "open",
    )
    for stage, x, count in zip(stages, [20, 14, 19], [0, 1, 0]):
        directory = out / stage
        binding = json.loads((directory / "binding.json").read_bytes())
        layout = db.Layout()
        gds = (directory / "layout.gds").read_bytes()
        layout.read_bytes(gds)
        assert sorted(str(shape.bbox()) for shape in layout.top_cell().each_shape(
            layout.layer(71, 3))) == ["(0,0;10,12)", f"({x},2;{x + 12},14)"]
        assert binding["gds"]["sha256"] == sha256(gds).hexdigest()
        report = (directory / "report.lyrdb").read_bytes()
        assert report == (tmp_path / f"{stage}.lyrdb").read_bytes()
        assert binding["report_sha256"] == sha256(report).hexdigest()
        assert binding["env"]["profile"]["scope"] == "full" and binding["exit_code"] == 0
        assert trial["checks"][stage]["count"] == count
        assert trial["checks"][stage]["verification_id"] == binding["verification_id"]
        assert trial["checks"][stage]["gds_sha256"] == binding["gds"]["sha256"]
    assert trial["delta"]["removed"] == [
        dict(rule="TEST.S.1", key="((10, 2, 12), (14, 2, 12))", count=1)
    ]
    assert trial["delta"]["added"] == trial["delta"]["retained"] == []
    assert trial["delta"]["by_rule"]["TEST.S.1"] == dict(removed=1, added=0, retained=0)
    assert trial["hard_checks"]["protection"]["status"] == "PASSED"
    assert trial["hard_checks"]["reachability"]["status"] == "PASSED"
    assert trial["hard_checks"]["no_shorts"]["status"] == "PASSED"
    assert trial["xor_dbu2"] == 120
    assert trial["fees"]["drc"] == dict(limit=3, reserved=0, charged=3, started=3,
                                       completed=3, failed=0, not_started=0)
    assert trial["fees"]["api"]["charged"] == 0
    events = [json.loads(row) for row in (out / "events.jsonl").read_text().splitlines()]
    assert [e["stage"] for e in events if e["kind"] == "check"] == stages
    assert [e["move"] for e in events if e["kind"] == "action"] == [profile["move"]]
    assert trial["draft_revision"] and trial["parent_digest"] == trial["hard_checks"]["parent_digest"]
    assert events[0]["kind"] == "generation" and events[0]["status"] == "UNIQUE"
    assert all(e["task_id"] == "pair" and e["attempt_id"] == 1 for e in events)


@pytest.mark.parametrize(("fault", "reason", "calls"), [
    ("dirty", "dirty_baseline", 1),
    ("absent", "missing_marker", 2),
    ("extra", "incidental", 2),
    ("count", "too_many", 2),
    ("site", "wrong_site", 2),
    ("roles", "wrong_roles", 2),
    ("projection", "wrong_projection", 2),
    ("missing-baseline", "missing regular report", 1),
    ("missing-initial", "missing regular report", 2),
    ("missing-candidate", "missing regular report", 3),
])
def test_bad_initial(tmp_path: Path, fault: str, reason: str, calls: int) -> None:
    profile = _registration(tmp_path)
    target = ("TEST.S.1", 10, 14)
    if fault.startswith("missing-"):
        (tmp_path / f"{fault[8:]}.lyrdb").unlink()
    elif fault == "dirty":
        _report(tmp_path / "baseline.lyrdb", [("TEST.S.1", 10, 20)])
    elif fault == "site":
        profile["pair"]["window"]["x1"] = 13
    elif fault == "roles":
        _report(tmp_path / "initial.lyrdb", [("TEST.S.1", 10, 13)])
    elif fault == "projection":
        _report(tmp_path / "initial.lyrdb", [target], low=.005)
    else:
        rows = {"absent": [], "extra": [target, ("TEST.S.2", 10, 14)], "count": [target, target]}
        _report(tmp_path / "initial.lyrdb", rows[fault])
    trial = _launch(tmp_path, profile, 1)
    out = tmp_path / "demo-001"
    missing = fault.startswith("missing-")
    status = "UNVERIFIED" if missing else "REJECTED"
    assert trial["outcome"] == status and reason in trial["reason"]
    assert trial["g1"] == ("ADMITTED" if calls == 3 else status)
    assert trial["g2"] == (status if calls == 3 else "NOT_RUN")
    assert (tmp_path / "calls").read_text().splitlines() == ["baseline", "initial", "candidate"][:calls]
    assert (out / "initial").exists() == (calls >= 2)
    assert (out / "candidate").exists() == (calls == 3)
    assert (trial["draft_revision"] is not None) == (calls == 3)
    events = [json.loads(row) for row in (out / "events.jsonl").read_text().splitlines()]
    assert sum(e["kind"] == "action" for e in events) == int(calls == 3)
    bill = trial["fees"]["drc"]
    assert bill["charged"] == bill["started"] == calls
    assert bill["reserved"] == 0 and bill["failed"] == int(missing)
    assert bill["completed"] == calls - int(missing)
    if missing:
        stage = fault[8:]
        assert trial["checks"][stage]["count"] is None
        assert not (out / stage / "report.lyrdb").exists()


@pytest.mark.parametrize(("field", "value", "status"), [
    ("acceptance", "block_progress", "REJECTED"),
    ("snapshot", "loaded", "REJECTED"),
    ("pair.max_count", 2, "REJECTED"),
    ("pair.profile.allowed_incidental", [{"rule": "TEST.S.2"}], "REJECTED"),
    ("pair.profile.budget.max_drc", 2, "UNVERIFIED"),
    ("process.grid_dbu", 2, "UNVERIFIED"),
    ("process.approval_source", None, "UNVERIFIED"),
    ("process.scope", "window", "UNVERIFIED"),
    ("endpoints", [], "UNVERIFIED"),
    ("move.role", "left_route", "REJECTED"),
    ("move.dx", 20, "REJECTED"),
])
def test_no_launch(tmp_path: Path, field: str, value: object, status: str) -> None:
    profile = _registration(tmp_path)
    group = profile
    *path, key = field.split(".")
    for part in path:
        group = group[part]
    group[key] = value
    trial = _launch(tmp_path, profile, 1)
    assert trial["outcome"] == status and trial["reason"]
    assert not (tmp_path / "calls").exists()
    assert not (tmp_path / "demo-001" / "baseline").exists()
    assert trial["fees"]["drc"]["charged"] == trial["fees"]["drc"]["reserved"] == 0
    if field == "pair.profile.budget.max_drc":
        assert [event["state"] for event in trial["charges"]] == [
            "reserved", "reserved", "denied", "cancelled", "cancelled",
        ]


def test_duplicate_before_drc(tmp_path: Path) -> None:
    source = tmp_path / "profile.json"
    profile = _registration(tmp_path)
    source.write_text(json.dumps(profile))
    registry = SceneRegistry()
    first = tmp_path / "first"
    assert run_pair(source, first, registry=registry).outcome == "REPAIRED"
    profile["pair"]["task"]["task_id"] = "renamed"
    source.write_text(json.dumps(profile))
    out = tmp_path / "second"
    trial = run_pair(source, out, registry=registry)
    assert trial.g1 == "REJECTED" and trial.reason == "duplicate"
    assert not trial.checks and trial.fees["drc"].charged == 0
    assert registry.records[-1].generation_cost == 1
    assert not (out / "baseline").exists()
    with pytest.raises(FileExistsError):
        run_pair(source, first)
    assert (tmp_path / "calls").read_text().splitlines() == ["baseline", "initial", "candidate"]


@pytest.mark.parametrize(("fault", "reason", "count"), [
    ("relocated", "new_location", 3),
    ("retained", "target_retained", 3),
    ("detached", "hard_checks", 3),
    ("xor", "xor_limit", 3),
    ("incomplete", "reachability", 2),
    ("catalog", "catalog", 1),
])
def test_strict_gates(tmp_path: Path, fault: str, reason: str, count: int) -> None:
    profile = _registration(tmp_path)
    if fault == "relocated":
        _report(tmp_path / "candidate.lyrdb", [("TEST.S.1", 10, 19)] * 2)
    elif fault == "retained":
        _report(tmp_path / "candidate.lyrdb", [("TEST.S.1", 10, 14)])
    elif fault == "detached":
        profile["endpoints"][-1]["x"] = 15
    elif fault == "xor":
        profile["xor_limit_dbu2"] = 119
    elif fault == "incomplete":
        profile["endpoints"].pop()
    else:
        profile["catalog"].append("TEST.S.3")
    trial = _launch(tmp_path, profile, 1)
    assert trial["outcome"] == ("REJECTED" if count == 3 else "UNVERIFIED")
    assert reason in trial["reason"]
    assert trial["fees"]["drc"]["charged"] == count
    assert trial["g1"] == ("ADMITTED" if count == 3 else "UNVERIFIED")
    if fault == "relocated":
        assert trial["delta"]["added"] == [
            dict(rule="TEST.S.1", key="((10, 2, 12), (19, 2, 12))", count=2)
        ]
        assert trial["delta"]["by_rule"]["TEST.S.1"] == dict(removed=1, added=2, retained=0)
    if fault == "detached":
        assert trial["hard_checks"]["reachability"]["status"] == "REJECTED"


@pytest.mark.parametrize("artifact", [
    "initial/layout.gds", "initial/report.lyrdb", "baseline/binding.json", "profile.json",
])
def test_broken_chain(tmp_path: Path, artifact: str) -> None:
    profile = _registration(tmp_path)
    tool = tmp_path / "batch"
    with tool.open("a") as script:
        script.write(f'if [ "$stage" = candidate ]; then echo x >> "../../{artifact}"; fi\n')
    source = tmp_path / "input.json"
    source.write_text(json.dumps(profile))
    out = tmp_path / "demo-001"
    trial = run_pair(source, out)
    assert trial.g2 == trial.outcome == "UNVERIFIED" and artifact in trial.reason
    assert trial.commit == "NOT_REQUESTED" and trial.fees["drc"].completed == 3
    assert trial.validity == "INVALID" and artifact in trial.invalid_reason
    assert (out / artifact).read_bytes().endswith(b"x\n")
    assert sha256(source.read_bytes()).hexdigest() == trial.profile_sha256
    assert json.loads((out / "result.json").read_bytes())["g2"] == "UNVERIFIED"


def test_audit(tmp_path: Path) -> None:
    trial = _launch(tmp_path, _registration(tmp_path), 0)
    out = tmp_path / "demo-001"
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert trial["task"]["run_id"] == "run" and trial["attempt_id"] == 1
    assert trial["validity"] == "VALID"
    assert trial["g1_reason"] == "unique_target" and trial["g2_reason"] == "target_removed"
    assert trial["generation_cost"] == 1
    assert trial["fees"]["program"]["completed"] == 1
    assert trial["fees"]["measure"]["completed"] == 3
    assert events[-1]["kind"] == "settlement" and events[-1]["charges"] == trial["charges"]
    assert events[-1]["fees"] == trial["fees"]
    for event in events:
        assert event["timestamp"].endswith("+00:00") and event["snapshot"] == "empty"
        if event["kind"] == "check":
            assert event["tool_version"] == "offline" and event["status"] == "VERIFIED"
    charges = [e for e in trial["charges"] if e["request"]["resource"] == "drc"]
    assert [e["state"] for e in charges] == ["reserved"] * 3 + ["charged", "started", "completed"] * 3
    for name, digest in trial["artifacts"].items():
        assert sha256((out / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("mode", ["scope", "quota", "profile", "geometry", "not_started"])
def test_incomplete_evidence(tmp_path: Path, mode: str) -> None:
    profile = _registration(tmp_path)
    if mode == "scope":
        profile["catalog"].append("absent")
    elif mode == "quota":
        profile["pair"]["profile"]["budget"]["max_drc"] = 1
    elif mode == "profile":
        profile["process"]["dbu_nm"] = "not-a-number"
    elif mode == "geometry":
        profile["pair"]["dx"] = 0
    else:
        (tmp_path / "batch").unlink()
    trial = _launch(tmp_path, profile, 1)
    assert trial["outcome"] == ("REJECTED" if mode == "geometry" else "UNVERIFIED")
    assert trial["fees"]["drc"]["reserved"] == 0
    if mode == "scope":
        assert trial["checks"]["baseline"]["count"] is None
        assert trial["checks"]["baseline"]["status"] == "UNVERIFIED"
    if mode == "quota":
        assert trial["generation_cost"] == 1
    if mode == "not_started":
        assert trial["fees"]["drc"]["not_started"] == 1
    events = (tmp_path / "demo-001" / "events.jsonl").read_text().splitlines()
    assert json.loads(events[-1])["outcome"] == trial["outcome"]


@pytest.mark.parametrize("fault", ["nets", "dbu", "incomplete_move", "empty_catalog", "permissions"])
def test_registration_shape(tmp_path: Path, fault: str) -> None:
    profile = _registration(tmp_path)
    if fault == "nets":
        profile["pair"]["profile"]["partitions"] = "AB"
    elif fault == "dbu":
        profile["process"]["dbu_nm"] = True
    elif fault == "incomplete_move":
        del profile["move"]["action"]
    elif fault == "empty_catalog":
        profile["catalog"] = []
    else:
        profile["pair"]["profile"]["grant"]["placements"] = {"right_route": False}
    trial = _launch(tmp_path, profile, 1)
    assert trial["reason"] and not trial["checks"]
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("problem", ["missing", "duplicate"])
def test_unusable_profile(tmp_path: Path, problem: str) -> None:
    source = tmp_path / "runtime.json"
    if problem == "duplicate":
        raw = json.dumps(_registration(tmp_path))
        source.write_text('{"snapshot": "loaded",' + raw[1:])
    out = tmp_path / "out"
    result = run_pair(source, out)
    assert result.outcome == "UNVERIFIED" and result.reason
    assert not (tmp_path / "calls").exists()
    assert json.loads((out / "result.json").read_bytes())["commit"] == "NOT_REQUESTED"


@pytest.mark.parametrize("fault", ["mixed", "duplicates", "unlisted", "role", "point"])
def test_metadata_before_charge(tmp_path: Path, fault: str) -> None:
    profile = _registration(tmp_path)
    if fault == "mixed":
        profile["catalog"].append(None)
    elif fault == "duplicates":
        profile["catalog"].append("TEST.S.1")
    elif fault == "unlisted":
        profile["catalog"].remove("TEST.S.1")
    elif fault == "role":
        profile["endpoints"][0]["role"] = []
    else:
        profile["endpoints"][0]["x"] = True
    trial = _launch(tmp_path, profile, 1)
    assert trial["g1"] == "UNVERIFIED" and trial["reason"]
    assert trial["fees"]["drc"]["charged"] == 0 and not trial["checks"]
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("fault", ["cpus", "memory_bytes", "platform", "zero", "deck", "executable"])
def test_docker_registration(tmp_path: Path, fault: str) -> None:
    profile = _registration(tmp_path)
    image = "sha256:" + "a" * 64
    profile["process"]["image_digest"] = image
    profile["process"]["observed"]["image_digest"] = image
    docker: dict[str, Any] = dict(executable=str(tmp_path / "batch"), platform="linux/amd64",
                                  cpus=2, memory_bytes=2**30, deck=str(tmp_path / "offline.lydrc"))
    if fault == "zero":
        docker["cpus"] = 0
    elif fault in ("deck", "executable"):
        docker[fault] = "./unapproved"
    else:
        del docker[fault]
    profile["docker"] = docker
    trial = _launch(tmp_path, profile, 1)
    assert trial["outcome"] == "UNVERIFIED" and not trial["checks"]
    assert trial["fees"]["drc"]["charged"] == 0
    assert not (tmp_path / "demo-001" / "baseline").exists()


@pytest.mark.parametrize("fault", ["left", "interval", "bounds"])
def test_degenerate_geometry(tmp_path: Path, fault: str) -> None:
    profile = _registration(tmp_path)
    pair = profile["pair"]
    if fault == "left":
        pair["left"]["x1"] = 0
    elif fault == "interval":
        pair["interval"]["hi"] = 3
    else:
        pair["profile"]["bounds"]["y1"] = 0
    trial = _launch(tmp_path, profile, 1)
    assert trial["g1"] == trial["outcome"] == "REJECTED"
    assert trial["fees"]["drc"]["charged"] == 0


def test_event_loss(tmp_path: Path) -> None:
    profile = _registration(tmp_path)
    with (tmp_path / "batch").open("a") as script:
        script.write('if [ "$stage" = candidate ]; then : > ../../events.jsonl; fi\n')
    trial = _launch(tmp_path, profile, 1)
    out = tmp_path / "demo-001"
    assert trial["g2"] == "UNVERIFIED" and "events.jsonl" in trial["reason"]
    log = (out / "events.jsonl").read_bytes()
    assert trial["artifacts"]["events.jsonl"] == sha256(log).hexdigest()
    assert [json.loads(line)["kind"] for line in log.splitlines()] == [
        "generation", "check", "check", "gate", "action", "check", "stop", "settlement",
    ]
    assert trial["fees"]["drc"]["completed"] == 3


@pytest.mark.parametrize("number", ["1e400", "NaN"])
def test_nonfinite_profile(tmp_path: Path, number: str) -> None:
    source = tmp_path / "input.json"
    source.write_text(json.dumps(_registration(tmp_path)).replace('"attempt_id": 1', '"attempt_id": ' + number))
    out = tmp_path / "run"
    trial = run_pair(source, out)
    assert trial.outcome == "UNVERIFIED" and not trial.checks
    assert json.loads((out / "result.json").read_bytes())["fees"]["drc"]["charged"] == 0


def test_fractional_coordinate(tmp_path: Path) -> None:
    profile = _registration(tmp_path)
    profile["pair"]["left"]["x0"] = 1.5
    trial = _launch(tmp_path, profile, 1)
    assert trial["g1"] == "REJECTED" and not trial["checks"]


def test_interrupt_settlement(tmp_path: Path) -> None:
    source, out = tmp_path / "input.json", tmp_path / "out"
    source.write_text(json.dumps(_registration(tmp_path)))
    with (tmp_path / "batch").open("a") as script:
        script.write('if [ "$stage" = initial ]; then touch "$dir/ready"; sleep 5; fi\n')
    command = [sys.executable, "-m", "rsi_eda.synthetic.demo",
               "--profile", str(source), "--out", str(out)]
    with subprocess.Popen(command, start_new_session=True, stderr=subprocess.PIPE) as cli:
        deadline = monotonic() + 15
        while not (tmp_path / "ready").exists():
            assert cli.poll() is None and monotonic() < deadline
            sleep(.01)
        cli.send_signal(signal.SIGINT)
        _, stderr = cli.communicate(timeout=15)
        assert cli.returncode != 0 and b"KeyboardInterrupt" in stderr
    trial = json.loads((out / "result.json").read_bytes())
    bill = trial["fees"]["drc"]
    assert bill["charged"] == 2 and bill["failed"] == 1 and bill["completed"] == 1
    assert bill["reserved"] == 0 and trial["g1"] == "UNVERIFIED"
    assert trial["commit"] == "NOT_REQUESTED" and "KeyboardInterrupt" in trial["reason"]
    last = json.loads((out / "events.jsonl").read_text().splitlines()[-1])
    assert last["kind"] == "settlement" and last["fees"]["drc"] == bill
