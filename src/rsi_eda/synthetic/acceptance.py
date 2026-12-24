"""Independent acceptance entry: synthetic exploration and two-target repair."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

from rsi_eda.audit.replay import (
    ReplayResult,
    record_admission,
    record_budget,
    record_scene,
    replay,
)
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Admission, GoalResult, Scenario, admit_markers
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location, diff
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.physical.preflight import Preflight
from rsi_eda.physical.preflight import probe as preflight
from rsi_eda.runtime.binding import (
    ActionRecord,
    HardChecksView,
    Candidate,
    EvidenceSet,
    MarkerFact,
    Verification,
    bind,
)
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.runtime.commit import (
    LayoutState,
    Original,
    SubmitRequest,
    submit,
)
from rsi_eda.runtime.delivery import Delivery, finalize
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import DraftState, EditOperation, EditRejected
from rsi_eda.runtime.history import revise as revise_state
from rsi_eda.synthetic.demo import Trial, run_pair
from rsi_eda.synthetic.pair import Grant, Target
from rsi_eda.synthetic.reference import Action, Qualification, qualify
from rsi_eda.synthetic.repair_fixture import (
    RepairBound,
    RepairFixture,
    RepairLayout,
    draft_for,
    inspect_layout,
    pair_case_for,
    prepare_repair_fixture,
    round_trip,
)
from rsi_eda.synthetic.signature import GridPolicy


def _json_default(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(cast(Any, value))
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot encode {type(value).__name__}")


def _delta_json(
    parent_facts: tuple[MarkerFact, ...] | None,
    candidate_facts: tuple[MarkerFact, ...] | None,
) -> dict[str, object]:
    parent: Counter[Location] = Counter()
    for fact in parent_facts or ():
        parent[Location(fact.rule, fact.key)] += fact.multiplicity
    candidate: Counter[Location] = Counter()
    for fact in candidate_facts or ():
        candidate[Location(fact.rule, fact.key)] += fact.multiplicity
    delta = diff(parent, candidate)

    def rows(counter: Counter[Location]) -> list[dict[str, object]]:
        return [
            {"rule": loc.rule, "key": loc.key, "count": count}
            for loc, count in sorted(
                counter.items(), key=lambda item: (item[0].rule, item[0].key)
            )
        ]

    return {
        "removed": rows(delta.removed),
        "added": rows(delta.added),
        "retained": rows(delta.retained),
        "by_rule": {rule: asdict(counts) for rule, counts in delta.by_rule.items()},
    }


@dataclass(frozen=True)
class ItemResult:
    """One acceptance matrix result with its concise factual detail."""

    code: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class AcceptanceRun:
    """Everything produced by one independent acceptance run."""

    out: Path
    registration: str
    config_version: str
    command: tuple[str, ...]
    exploration: Trial
    reference: Trial
    qualification: Qualification
    fixture: RepairFixture
    delivery: Delivery
    replay: ReplayResult
    results: tuple[ItemResult, ...]


def _rect(data: object, name: str) -> Rect:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    raw = cast(dict[str, Any], data)
    values = [raw.get(key) for key in ("x0", "y0", "x1", "y1")]
    if any(type(value) is not int for value in values):
        raise ValueError(f"{name} coordinates must be integers")
    return Rect(cast(int, values[0]), cast(int, values[1]),
                cast(int, values[2]), cast(int, values[3]))


def _interval(data: object, name: str) -> Interval:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    raw = cast(dict[str, Any], data)
    lo, hi = raw.get("lo"), raw.get("hi")
    if type(lo) is not int or type(hi) is not int:
        raise ValueError(f"{name} endpoints must be integers")
    return Interval(lo, hi)


def _target_from_profile(exploration: dict[str, Any]) -> Target:
    pair = cast(dict[str, Any], exploration["pair"])
    profile = cast(dict[str, Any], pair["profile"])
    grant = cast(dict[str, Any], profile["grant"])
    if profile.get("allowed_incidental") != []:
        raise ValueError("M99 exploration requires an empty incidental list")
    return Target(
        target_id=str(pair["target_id"]),
        rule=str(profile["rule"]),
        layer=cast(int, profile["layer"]),
        datatype=cast(int, profile["datatype"]),
        window=_rect(pair["window"], "window"),
        interval=_interval(pair["interval"], "interval"),
        min_count=cast(int, pair["min_count"]),
        max_count=cast(int, pair["max_count"]),
        tolerance_dbu=cast(int, profile["tolerance_dbu"]),
        allowed_incidental=(),
        object_roles=("left_route", "right_route"),
        expect="violation",
    )


def _scenario_from_profile(exploration: dict[str, Any]) -> Scenario:
    target = _target_from_profile(exploration)
    pair = cast(dict[str, Any], exploration["pair"])
    profile = cast(dict[str, Any], pair["profile"])
    grant_raw = cast(dict[str, Any], profile["grant"])
    grant = Grant(
        owner=str(grant_raw["owner"]),
        definition=str(grant_raw["definition"]),
        layer=cast(int, grant_raw["layer"]),
        datatype=cast(int, grant_raw["datatype"]),
        action=str(grant_raw["action"]),
        placements=tuple(str(item) for item in cast(list[object], grant_raw["placements"])),
    )
    return Scenario(
        targets=(target,),
        grant=grant,
        max_dx=cast(int, profile["max_dx"]),
        fixed_roles=("left_route",),
        bounds=_rect(profile["bounds"], "bounds"),
        solvability="solvable",
    )


def _markers_from_report(evidence: DrcEvidence) -> tuple[TargetMarker, ...]:
    return tuple(
        TargetMarker(
            key=marker.key,
            rule=marker.rule,
            layer=marker.layer,
            datatype=marker.datatype,
            role_pairs=marker.role_pairs,
            bounds=marker.bounds,
            projection=marker.projection,
            multiplicity=marker.multiplicity,
        )
        for marker in (evidence.markers or ())
    )


def _layout_with(fixture: RepairFixture, updates: dict[str, Rect]) -> RepairLayout:
    return RepairLayout(
        fixture.layout.top_cell,
        fixture.layout.dbu,
        fixture.layout.layer,
        fixture.layout.datatype,
        {**dict(fixture.layout.objects), **updates},
    )


def _check_candidate(
    fixture: RepairFixture,
    out_dir: Path,
    layout: RepairLayout,
    tag: str,
    ledger: Ledger,
    attempt_id: int,
) -> tuple[RepairBound, DrcEvidence]:
    bound = round_trip(layout, fixture.out / f"{tag}.gds")
    permit = reserve(
        ledger,
        Charge(
            "drc", fixture.task.run_id, fixture.task.task_id,
            fixture.task.revision, attempt_id, tag, tag, bound.sha256,
        ),
    )
    report = check(
        bound, fixture.preflight, out_dir / f"checks-{tag}",
        permit=permit, docker=fixture.docker,
    )
    if report.status != "VERIFIED":
        raise ValueError(f"candidate check unverified: {report.reason}")
    return bound, report


def _bind_candidate(
    fixture: RepairFixture,
    parent_digest: str,
    revision: str,
    parent_report: DrcEvidence,
    parent_gds_sha: str,
    bound: RepairBound,
    report: DrcEvidence,
    checks: HardChecksView,
    inputs: str,
) -> Verification:
    action = ActionRecord(parent_digest=parent_digest, revision=revision, inputs=inputs)
    candidate = Candidate(
        parent_digest=parent_digest, revision=revision, action=action, gds=bound
    )
    evidence = EvidenceSet(
        parent_digest=parent_digest,
        parent_gds_sha256=parent_gds_sha,
        parent_report=parent_report,
        report=report,
        hard_checks=checks,
        catalog=fixture.catalog,
    )
    return bind(candidate, evidence)


def accept_pair(profile: Path, out: Path) -> AcceptanceRun:
    """Run synthetic exploration, hidden reference and two-target repair."""
    raw = profile.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("profile must be an object")
    registration = data.get("registration")
    if registration not in ("M99", "M99-offline"):
        raise ValueError("not an M99 registration")
    config_version = data.get("config_version")
    if not isinstance(config_version, str) or not config_version.strip():
        raise ValueError("missing config_version")
    exploration_profile = data.get("exploration")
    repair_profile = data.get("repair")
    if not isinstance(exploration_profile, dict) or not isinstance(repair_profile, dict):
        raise ValueError("profile needs exploration and repair registrations")
    exploration_dict = deepcopy(cast(dict[str, Any], exploration_profile))
    reference_spec = exploration_dict.pop("reference", None)
    if (
        not isinstance(reference_spec, dict)
        or not isinstance(reference_spec.get("role"), str)
        or not isinstance(reference_spec.get("action"), str)
        or type(reference_spec.get("dx")) is not int
        or type(reference_spec.get("fee")) is not int
        or cast(int, reference_spec.get("fee")) <= 0
    ):
        raise ValueError("M99 requires a hidden reference action and positive fee")

    out = out.absolute()
    out.mkdir(mode=0o700)
    (out / "profile.json").write_bytes(raw)
    exploration_path = out / "exploration-profile.json"
    exploration_path.write_text(json.dumps(exploration_dict, sort_keys=True))
    trial = run_pair(exploration_path, out / "exploration")
    reference_dict = deepcopy(exploration_dict)
    reference_dict["move"] = {
        "role": reference_spec["role"],
        "action": reference_spec["action"],
        "dx": reference_spec["dx"],
    }
    reference_path = out / "reference-profile.json"
    reference_path.write_text(json.dumps(reference_dict, sort_keys=True))
    reference_trial = run_pair(reference_path, out / "reference")
    if trial.g1 != "ADMITTED" or len(trial.marker_keys) != 1:
        raise ValueError(f"exploration was not admitted: {trial.reason}")
    if reference_trial.outcome != "REPAIRED":
        raise ValueError(f"reference did not repair: {reference_trial.reason}")

    scenario = _scenario_from_profile(exploration_dict)
    admission = trial.admission
    if not isinstance(admission, Admission):
        raise ValueError("exploration trial did not expose an admission record")
    for stage in ("initial",):
        for key in ("report_sha256", "gds_sha256"):
            if trial.checks[stage][key] != reference_trial.checks[stage][key]:
                raise ValueError("reference initial evidence mismatch")
    reference_verification = reference_trial.verification
    if not isinstance(reference_verification, Verification):
        raise ValueError("reference trial did not expose a verification record")
    reference_action = Action(
        role=str(reference_spec["role"]),
        action=str(reference_spec["action"]),
        dx=cast(int, reference_spec["dx"]),
        verification=reference_verification,
        fee=cast(int, reference_spec["fee"]),
    )
    qualification = qualify(scenario, admission, reference_action)

    repair_path = out / "repair-profile.json"
    repair_path.write_text(json.dumps(repair_profile, sort_keys=True))
    fixture = prepare_repair_fixture(repair_path, out / "repair")
    loc_a, loc_b = fixture.targets[0].location, fixture.targets[1].location
    first_target, second_target = fixture.assignment
    first_role, second_role = fixture.rules.editable_roles
    repair_attempt = repair_profile.get("attempt_id", 0)
    if type(repair_attempt) is not int:
        raise ValueError("repair attempt_id must be an integer")
    draft0: DraftState = draft_for(fixture, first_target, xor_limit_dbu2=1000)
    policy = Policy(
        "target_strict", targets=(loc_a, loc_b), assigned=(loc_a,)
    )
    original = Original(
        gds_path=str(fixture.bound.path),
        gds_sha256=fixture.bound.sha256,
        report_path=str(fixture.evidence.report),
        report_sha256=fixture.evidence.report_sha256,
        needs_repair=True,
    )
    state = LayoutState(
        out / "repair-state",
        mode="repair",
        policy=policy,
        draft=draft0,
        original=original,
        metadata={"config_version": config_version},
    )
    record_scene(
        state,
        pair_case_for(fixture, first_target),
        GridPolicy(rule_bundle="fixture", x_period=2, y_period=1),
    )
    fixture_markers = _markers_from_report(fixture.evidence)
    record_admission(
        state, "admission", fixture.scenario, fixture_markers, fixture.admission
    )
    record_budget(
        state,
        "budget-initial",
        {"drc": fixture.initial_balance.limit},
        fixture.initial_charges,
    )
    step_ledger = Ledger("M99-repair", {"drc": 2}, seconds=30)

    draft_a = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=5)),
        event_id="draft-a",
    )
    layout_a = _layout_with(fixture, {first_role: draft_a.geometry.right})
    bound_a, report_a = _check_candidate(
        fixture, out, layout_a, "candidate-a", step_ledger, repair_attempt
    )
    checks_a = inspect_layout(fixture.rules, state.parent_digest, layout_a)
    if checks_a.status != "PASSED":
        raise ValueError(f"candidate-a hard checks failed: {checks_a.status}")
    verification_a = _bind_candidate(
        fixture, state.parent_digest, draft_a.revision, fixture.evidence,
        fixture.bound.sha256, bound_a, report_a, checks_a,
        json.dumps({"dx": 5}),
    )
    if verification_a.status != "VERIFIED":
        raise ValueError(f"candidate-a binding failed: {verification_a.reason}")

    strict_all = judge(verification_a, Policy("target_strict", targets=(loc_a, loc_b)))
    block_any = judge(verification_a, Policy("block_progress", targets=()))

    # A07 evidence faults against real verified artifacts.
    faults = out / "faults"
    faults.mkdir(mode=0o700)
    fault_evidence = EvidenceSet(
        parent_digest=state.parent_digest,
        parent_gds_sha256=fixture.bound.sha256,
        parent_report=fixture.evidence,
        report=report_a,
        hard_checks=checks_a,
        catalog=fixture.catalog,
    )
    fault_candidate = Candidate(
        parent_digest=state.parent_digest,
        revision=draft_a.revision,
        action=ActionRecord(
            parent_digest=state.parent_digest,
            revision=draft_a.revision,
            inputs=json.dumps({"dx": 5}),
        ),
        gds=bound_a,
    )
    a07: list[tuple[str, str, str]] = []
    missing_report = bind(fault_candidate, replace(fault_evidence, report=None))
    a07.append(("missing_report", missing_report.status, missing_report.reason))
    changed_report = faults / "report-changed.lyrdb"
    changed_report.write_bytes(report_a.report.read_bytes() + b"x")
    report_mutated = bind(
        fault_candidate,
        replace(fault_evidence, report=replace(report_a, report=changed_report)),
    )
    a07.append(("report_changed", report_mutated.status, report_mutated.reason))
    changed_gds = faults / "gds-changed.gds"
    changed_gds.write_bytes(bound_a.path.read_bytes() + b"x")
    gds_mutated = bind(
        replace(
            fault_candidate,
            gds=RepairBound(changed_gds, bound_a.sha256, bound_a.layout),
        ),
        fault_evidence,
    )
    a07.append(("gds_changed", gds_mutated.status, gds_mutated.reason))
    narrowed_env = preflight(replace(fixture.preflight.profile, scope="window"))
    scope_mutated = bind(
        fault_candidate,
        replace(fault_evidence, report=replace(report_a, env=narrowed_env)),
    )
    a07.append(("scope", scope_mutated.status, scope_mutated.reason))
    catalog_mutated = bind(
        fault_candidate, replace(fault_evidence, catalog=("OTHER.RULE",))
    )
    a07.append(("catalog", catalog_mutated.status, catalog_mutated.reason))

    # A10: replacing the candidate bytes after verification must be refused.
    replaced_gds = faults / "replaced-after-verify.gds"
    replaced_gds.write_bytes(bound_a.path.read_bytes() + b"x")
    replaced_verification = replace(verification_a, candidate_path=str(replaced_gds))
    replaced_receipt = submit(
        state,
        SubmitRequest(
            event_id="replaced-after-verify",
            submit=True,
            verification=replaced_verification,
        ),
    )
    accepted_receipt = submit(
        state,
        SubmitRequest(event_id="accept-a", submit=True, verification=verification_a),
    )
    stale_receipt = submit(
        state,
        SubmitRequest(event_id="stale-permit", submit=True, verification=verification_a),
    )

    draft_step = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=1)),
        event_id="draft-b",
    )
    draft_b = draft_for(
        fixture, second_target, xor_limit_dbu2=1000, parent_digest=state.parent_digest
    )
    draft_b = revise_state(
        draft_b, EditOperation(kind="apply", move=Move(role="right_route", dx=1))
    )
    layout_b = _layout_with(
        fixture,
        {first_role: draft_step.geometry.right, second_role: draft_b.geometry.right},
    )
    bound_b, report_b = _check_candidate(
        fixture, out, layout_b, "candidate-b", step_ledger, repair_attempt
    )
    checks_b = inspect_layout(fixture.rules, state.parent_digest, layout_b)
    if checks_b.status != "PASSED":
        raise ValueError(f"candidate-b hard checks failed: {checks_b.status}")
    verification_b = _bind_candidate(
        fixture, state.parent_digest, draft_step.revision, report_a,
        bound_a.sha256, bound_b, report_b, checks_b,
        json.dumps({"dx": 1}),
    )
    relocation_strict = judge(verification_b, state.policy)
    relocation_block = judge(verification_b, Policy("block_progress", targets=()))
    new_key = (
        verification_b.candidate_facts[0].key
        if verification_b.candidate_facts
        else "missing"
    )
    count_drop = Verification(
        status="VERIFIED",
        reason="",
        parent_facts=(
            MarkerFact("TEST.S.1", loc_a.key, 1),
            MarkerFact("TEST.S.1", loc_b.key, 1),
        ),
        candidate_facts=(MarkerFact("TEST.S.1", new_key, 1),),
        hard_status="PASSED",
    )
    drop_strict = judge(count_drop, Policy("target_strict", targets=(loc_a, loc_b)))
    drop_block = judge(count_drop, Policy("block_progress", targets=()))
    rejected_receipt = submit(
        state,
        SubmitRequest(event_id="reject-b", submit=True, verification=verification_b),
    )
    record_budget(state, "budget-checks", {"drc": 2}, step_ledger.events)

    delivery = finalize(state, out / "delivery")
    accepted_bytes = bound_a.path.read_bytes()
    replay_result = replay(state.root)

    # A02 refusals on G1 with the fixture's first target.
    target_a = fixture.targets[0]
    marker_a = next(
        marker for marker in fixture_markers if marker.key == loc_a.key
    )
    scenario_a = Scenario(targets=(target_a.target,))
    a02: list[tuple[str, str, str]] = []
    variants = [
        ("missing", ()),
        ("wrong_site", (replace(marker_a, bounds=Rect(20, 2, 24, 12)),)),
        ("wrong_roles", (replace(marker_a, role_pairs=(("left_b", "right_b"),)),)),
        (
            "ambiguous",
            (
                replace(
                    marker_a,
                    role_pairs=(("left_a", "right_a"), ("left_b", "right_b")),
                ),
            ),
        ),
        ("too_many", (marker_a, replace(marker_a, multiplicity=2))),
        (
            "extra",
            (
                marker_a,
                replace(
                    marker_a,
                    key="extra-marker",
                    bounds=Rect(20, 20, 24, 24),
                    projection=Interval(20, 24),
                ),
            ),
        ),
    ]
    for name, markers in variants:
        outcome = admit_markers(scenario_a, markers)
        a02.append((name, outcome.status, outcome.reason))

    # A08 hard failures on readback geometry and cumulative limits.
    a08: list[tuple[str, str]] = []
    missing_role = RepairLayout(
        fixture.layout.top_cell, fixture.layout.dbu, fixture.layout.layer,
        fixture.layout.datatype,
        {k: v for k, v in fixture.layout.objects.items() if k != "right_a"},
    )
    a08.append(("delete", inspect_layout(fixture.rules, fixture.parent_digest, missing_role).status))
    contact = inspect_layout(
        fixture.rules, fixture.parent_digest,
        _layout_with(fixture, {"right_a": Rect(9, 2, 21, 14)}),
    )
    a08.append(("short", contact.status))
    detached = inspect_layout(
        fixture.rules, fixture.parent_digest,
        _layout_with(fixture, {"right_a": Rect(22, 2, 34, 14)}),
    )
    a08.append(("detached", detached.status))
    limited = draft_for(fixture, "t-a", xor_limit_dbu2=30)
    try:
        revise_state(
            limited, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
        )
    except EditRejected as exc:
        a08.append(("cumulative", str(exc)))
    else:
        a08.append(("cumulative", "ACCEPTED"))

    a01_ok = (
        trial.outcome == "REPAIRED"
        and trial.commit == "NOT_REQUESTED"
        and reference_trial.outcome == "REPAIRED"
        and qualification.status == "ADMITTED"
        and qualification.solvable
        and qualification.reference_cost > 0
    )
    a02_ok = all(status == "REJECTED" for _, status, _ in a02) and all(
        token in reason
        for (name, _, reason), token in zip(
            a02,
            ("missing_marker", "wrong_site", "wrong_roles", "ambiguous", "too_many", "incidental"),
            strict=True,
        )
    )
    a07_ok = (
        a07[0][1] == "UNVERIFIED"
        and a07[1][1] == "INVALID"
        and a07[2][1] == "INVALID"
        and a07[3][1] == "UNVERIFIED"
        and a07[4][1] == "UNVERIFIED"
    )
    a08_ok = (
        a08[0][1] == "REJECTED"
        and a08[1][1] == "REJECTED"
        and a08[2][1] == "REJECTED"
        and a08[3][1] != "ACCEPTED"
    )
    a09_ok = (
        strict_all.decision == "REJECTED"
        and strict_all.reason == "target_retained"
        and block_any.decision == "ADVANCE"
        and not block_any.task_complete
        and relocation_strict.decision == "REJECTED"
        and relocation_strict.reason == "new_location"
        and relocation_block.decision == "REJECTED"
        and relocation_block.reason == "new_location"
        and drop_strict.decision == "REJECTED"
        and drop_strict.reason == "new_location"
        and drop_block.decision == "REJECTED"
        and drop_block.reason == "new_location"
        and drop_strict.removed == 2
        and drop_strict.added == 1
    )
    a10_ok = (
        replaced_receipt.status == "INVALID"
        and accepted_receipt.status == "ACCEPTED"
        and stale_receipt.status == "REJECTED"
        and stale_receipt.reason == "stale parent"
        and rejected_receipt.status == "REJECTED"
        and rejected_receipt.reason == "new_location"
        and delivery.status == "DELIVERED"
        and delivery.gds_sha256 == bound_a.sha256
        and delivery.gds_path is not None
        and Path(delivery.gds_path).read_bytes() == accepted_bytes
        and [item.event_id for item in delivery.failures]
        == ["replaced-after-verify", "stale-permit", "reject-b"]
        and replay_result.ok
    )
    results = (
        ItemResult(
            "A01", a01_ok,
            f"exploration={trial.outcome}/{trial.commit}; reference={reference_trial.outcome}; "
            f"qualification={qualification.status}/solvable={qualification.solvable}; "
            f"reference_cost={qualification.reference_cost}",
        ),
        ItemResult(
            "A02", a02_ok,
            "; ".join(f"{name}={status}:{reason}" for name, status, reason in a02),
        ),
        ItemResult(
            "A07", a07_ok,
            "; ".join(f"{name}={status}:{reason}" for name, status, reason in a07),
        ),
        ItemResult("A08", a08_ok, "; ".join(f"{name}={value}" for name, value in a08)),
        ItemResult(
            "A09", a09_ok,
            f"strict={strict_all.decision}/{strict_all.reason}; "
            f"block={block_any.decision}/{block_any.reason}/complete={block_any.task_complete}; "
            f"move_strict={relocation_strict.reason}; move_block={relocation_block.reason}; "
            f"count_drop={drop_strict.decision}/{drop_strict.reason}/removed={drop_strict.removed}/added={drop_strict.added}",
        ),
        ItemResult(
            "A10", a10_ok,
            f"replaced={replaced_receipt.status}/{replaced_receipt.reason}; "
            f"accept={accepted_receipt.status}; stale={stale_receipt.status}/{stale_receipt.reason}; "
            f"reject={rejected_receipt.status}/{rejected_receipt.reason}; "
            f"delivery={delivery.status}/{delivery.gds_sha256}; "
            f"delivered_equals_accepted={delivery.gds_path is not None and Path(delivery.gds_path).read_bytes() == accepted_bytes}; "
            f"failures={[item.event_id for item in delivery.failures]}; "
            f"replay={replay_result.ok}",
        ),
    )
    command = (
        sys.executable, "-m", "rsi_eda.synthetic.acceptance",
        "--profile", str(profile.absolute()), "--out", str(out),
    )
    summary = {
        "registration": registration,
        "config_version": config_version,
        "profile_sha256": sha256(raw).hexdigest(),
        "command": list(command),
        "exploration": {
            "out": str(out / "exploration"),
            "outcome": trial.outcome,
            "commit": trial.commit,
            "g1": trial.g1,
            "g2": trial.g2,
            "checks": trial.checks,
            "delta": trial.delta,
            "fees": {key: vars(balance) for key, balance in trial.fees.items()},
        },
        "reference": {
            "out": str(out / "reference"),
            "outcome": reference_trial.outcome,
            "checks": reference_trial.checks,
            "delta": reference_trial.delta,
            "fees": {key: vars(balance) for key, balance in reference_trial.fees.items()},
        },
        "qualification": {
            "status": qualification.status,
            "reason": qualification.reason,
            "solvable": qualification.solvable,
            "reference_cost": qualification.reference_cost,
            "actor_view": asdict(qualification.actor_view),
        },
        "repair": {
            "fixture": str(fixture.out),
            "state": str(state.root),
            "parent_digest": state.parent_digest,
            "accepted": [item.event_id for item in state.accepted],
            "failures": [item.event_id for item in state.failures],
            "candidate_a": {
                "verification_id": verification_a.verification_id,
                "candidate_digest": verification_a.candidate_digest,
                "report_sha256": verification_a.report_sha256,
                "delta": _delta_json(verification_a.parent_facts, verification_a.candidate_facts),
            },
            "candidate_b": {
                "verification_id": verification_b.verification_id,
                "candidate_digest": verification_b.candidate_digest,
                "report_sha256": verification_b.report_sha256,
                "delta": _delta_json(verification_b.parent_facts, verification_b.candidate_facts),
            },
            "fees": {
                "initial": asdict(fixture.initial_balance),
                "steps": asdict(step_ledger.balance("drc")),
                "initial_charges": [
                    {
                        "resource": event.request.resource,
                        "state": event.state,
                        "purpose": event.request.purpose,
                        "timestamp": event.timestamp,
                    }
                    for event in fixture.initial_charges
                ],
                "step_charges": [
                    {
                        "resource": event.request.resource,
                        "state": event.state,
                        "purpose": event.request.purpose,
                        "timestamp": event.timestamp,
                    }
                    for event in step_ledger.events
                ],
            },
            "delivery": {
                "status": delivery.status,
                "outcome": delivery.outcome,
                "gds_sha256": delivery.gds_sha256,
                "gds_path": delivery.gds_path,
                "report_sha256": delivery.report_sha256,
                "report_path": delivery.report_path,
            },
            "replay": {
                "ok": replay_result.ok,
                "parent_digest": replay_result.parent_digest,
                "accepted": replay_result.accepted,
                "rejected": replay_result.rejected,
                "submit_statuses": list(replay_result.submit_statuses),
            },
        },
        "results": [
            {"code": item.code, "ok": item.ok, "detail": item.detail}
            for item in results
        ],
    }
    with (out / "acceptance.json").open("x") as stream:
        stream.write(json.dumps(summary, sort_keys=True, indent=2, default=_json_default) + "\n")
    return AcceptanceRun(
        out=out,
        registration=str(registration),
        config_version=config_version,
        command=command,
        exploration=trial,
        reference=reference_trial,
        qualification=qualification,
        fixture=fixture,
        delivery=delivery,
        replay=replay_result,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    acceptance = accept_pair(args.profile, args.out)
    print(json.dumps({
        "registration": acceptance.registration,
        "results": [
            {"code": item.code, "ok": item.ok} for item in acceptance.results
        ],
    }, sort_keys=True))
    sys.exit(0 if all(item.ok for item in acceptance.results) else 1)
