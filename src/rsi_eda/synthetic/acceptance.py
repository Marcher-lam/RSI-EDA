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
from typing import Any, cast

from rsi_eda.audit.replay import (
    ReplayResult,
    record_admission,
    record_budget,
    record_scene,
    replay,
)
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g1 import Scenario, admit_markers
from rsi_eda.gates.g2 import Policy, Verdict, compare_chain, judge
from rsi_eda.gates.locations import Location, diff
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.physical.full_drc import DrcEvidence, check, reread_report
from rsi_eda.physical.preflight import probe as preflight
from rsi_eda.runtime.binding import (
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
    RepairStep,
    run_to_json,
    step_action,
    SubmitRequest,
    submit,
)
from rsi_eda.runtime.delivery import Delivery, finalize
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import DraftState, EditOperation, EditRejected
from rsi_eda.runtime.history import revise as revise_state
from rsi_eda.synthetic.demo import Trial, parse_pair_json, run_pair
from rsi_eda.synthetic.reference import Action, Qualification, qualify
from rsi_eda.synthetic.repair_fixture import (
    RepairBound,
    RepairFixture,
    RepairLayout,
    draft_for,
    inspect_layout,
    layout_digest,
    pair_case_for,
    parse_repair_profile,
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


def _same_inputs(reference: Trial, actual: Trial) -> None:
    if (reference.task != actual.task or reference.attempt_id == actual.attempt_id
            or actual.parent_digest != reference.parent_digest
            or actual.marker_keys != reference.marker_keys):
        raise ValueError("reference identity or initial state mismatch")
    for stage in ("baseline", "initial"):
        for key in ("report_sha256", "gds_sha256"):
            if actual.checks[stage][key] != reference.checks[stage][key]:
                raise ValueError("reference initial evidence mismatch")
    checks = [*reference.checks.values(), *actual.checks.values()]
    if len({row["verification_id"] for row in checks}) != len(checks):
        raise ValueError("reused reference verification")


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
    attempt_id: int,
) -> tuple[RepairBound, DrcEvidence]:
    bound = round_trip(layout, fixture.out / f"{tag}.gds")
    ledger = fixture.ledger
    offset = len(ledger.events)
    request = Charge("drc", fixture.task.run_id, fixture.task.task_id, fixture.task.revision,
                     attempt_id, tag, tag, bound.sha256, batch_id=fixture.task.batch_id)
    report = None
    try:
        report = check(
            bound, fixture.preflight, out_dir / f"checks-{tag}",
            permit=reserve(ledger, request), docker=fixture.docker,
        )
    finally:
        # A failed or interrupted launch must retain its exact charges, even
        # when the completed-run archive can no longer be sealed for replay.
        balance = ledger.balance("drc")
        failure = sys.exc_info()[1]
        record = {
            "request": asdict(request),
            "run": None if report is None else run_to_json(report),
            "charges": ledger.events[offset:],
            "balance": {**asdict(balance), "remaining": balance.remaining},
            "error": None if failure is None else type(failure).__name__,
        }
        with (fixture.out / f"{tag}-execution.json").open("x") as stream:
            json.dump(record, stream, sort_keys=True, default=_json_default, allow_nan=False)
    if report.status != "VERIFIED":
        raise ValueError(f"candidate check unverified: {report.reason}")
    return bound, report


def _repair_step(
    fixture: RepairFixture, state: LayoutState, step: RepairStep, parent: DrcEvidence,
    tag: str, dx: int, attempt_id: int,
) -> tuple[RepairBound, DrcEvidence, Candidate, EvidenceSet, Verification]:
    draft = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=dx)), event_id=f"draft-{tag}",
    )
    layout = _layout_with(fixture, {**parent.gds.layout.objects, step.roles[1]: draft.geometry.right})
    bound, report = _check_candidate(
        fixture, fixture.out.parent, layout, f"candidate-{tag}", attempt_id,
    )
    checks = inspect_layout(fixture.rules, state.parent_digest, bound.layout)
    if checks.status != "PASSED":
        raise ValueError(f"candidate-{tag} hard checks failed: {checks.status}")
    candidate = Candidate(state.parent_digest, draft.revision, step_action(step, draft), bound)
    evidence = EvidenceSet(state.parent_digest, parent.gds.sha256, parent, report, checks, fixture.catalog)
    verification = state.verify(candidate, evidence)
    if not verification.issued:
        raise ValueError(f"candidate-{tag} binding failed: {verification.reason}")
    return bound, report, candidate, evidence, verification


@dataclass(frozen=True)
class _DeletionProbe:
    attempt_id: int
    timeout_s: int

    @classmethod
    def parse(cls, data: object, repair_attempt: int) -> "_DeletionProbe":
        if not isinstance(data, dict) or set(data) != {"attempt_id", "max_drc", "timeout_s"}:
            raise ValueError("missing deletion probe registration")
        attempt, limit, timeout = data["attempt_id"], data["max_drc"], data["timeout_s"]
        if (type(attempt) is not int or attempt < 0 or attempt == repair_attempt
                or type(limit) is not int or limit != 1 or type(timeout) is not int or timeout <= 0):
            raise ValueError("invalid deletion probe budget or attempt")
        return cls(attempt, timeout)

    def inspect(
        self, fixture: RepairFixture, folder: Path, accepted: RepairBound, second: RepairStep,
    ) -> dict[str, object]:
        """Delete the outstanding right object in a diagnostic copy only."""
        role = second.roles[1]
        layout = replace(accepted.layout, objects={
            key: value for key, value in accepted.layout.objects.items() if key != role
        })
        bound = round_trip(layout, folder / "delete.gds")
        checks = inspect_layout(fixture.rules, layout_digest(accepted.layout), bound.layout)
        ledger = Ledger("A08", {"drc": 1}, seconds=self.timeout_s)
        task = fixture.task
        request = Charge("drc", task.run_id, task.task_id, task.revision, self.attempt_id,
                         "a08-delete", "A08 diagnostic deletion only", bound.sha256,
                         batch_id=task.batch_id)
        run = None
        try:
            run = check(bound, fixture.preflight, folder / "checks-delete",
                        permit=reserve(ledger, request), docker=fixture.docker)
        finally:
            row: dict[str, object] = {
                "role": role, "parent_gds_sha256": accepted.sha256,
                "gds": str(bound.path), "sha256": bound.sha256,
                "objects": checks.objects.status, "status": checks.status,
                "details": checks.objects.details, "balance": asdict(ledger.balance("drc")),
                "charges": ledger.events, "run": None if run is None else run_to_json(run),
            }
            with (folder / "delete-execution.json").open("x") as stream:
                json.dump(row, stream, sort_keys=True, default=_json_default, allow_nan=False)
        observed = reread_report(run)
        count = None
        if (observed.status == "VERIFIED" and observed.markers is not None
                and sorted(observed.categories) == sorted(fixture.catalog)):
            count = sum(marker.multiplicity for marker in observed.markers)
        row.update(marker_count=count, report_status=observed.status, reason=observed.reason)
        return row


def _hard_regressions(
    fixture: RepairFixture, step: RepairStep, folder: Path, deletion: dict[str, object],
) -> tuple[dict[str, dict[str, object]], bool]:
    """Exercise each hard condition on a separate readback of the registered geometry."""
    left_role, role = step.roles
    rules = fixture.rules
    left, right = fixture.layout.objects[left_role], fixture.layout.objects[role]
    results: dict[str, dict[str, object]] = {"delete": deletion}

    def moved(dx: int) -> RepairLayout:
        return _layout_with(fixture, {role: replace(right, x0=right.x0 + dx, x1=right.x1 + dx)})

    def inspect(name: str, layout: RepairLayout) -> None:
        bound = round_trip(layout, folder / f"{name}.gds")
        conditions = replace(rules, endpoints=()) if name == "missing_endpoints" else rules
        checks = inspect_layout(conditions, fixture.parent_digest, bound.layout)
        rect = bound.layout.objects.get(role)
        results[name] = {
            "role": role, "rect": asdict(rect) if rect is not None else None,
            "gds": str(bound.path), "sha256": bound.sha256, "status": checks.status,
            "objects": checks.objects.status, "authorization": checks.authorization.status,
            "reachability": checks.reachability.status, "no_shorts": checks.no_shorts.status,
            "details": [checks.authorization.details, checks.reachability.details,
                        checks.no_shorts.details],
        }

    inspect("short", moved(left.x1 - right.x0))
    inspect("bounds", moved(rules.bounds.x1 - right.x1 + rules.grid_step))
    inspect("missing_endpoints", fixture.layout)
    xs = [p.x for p in rules.endpoints if p.role == role]
    grid = rules.grid_step
    # Displace just far enough to lose an endpoint without causing contact.
    for dx in (-(1 + (right.x1 - max(xs)) // grid) * grid,
               (1 + (min(xs) - right.x0) // grid) * grid):
        if (abs(dx) <= rules.max_dx and right.x0 + dx > left.x1
                and rules.bounds.x0 <= right.x0 + dx and right.x1 + dx <= rules.bounds.x1):
            break
    else:
        raise ValueError("no authorized displacement isolates endpoint loss")
    inspect("detached", moved(dx))

    limit = 2 * grid * (right.y1 - right.y0)
    limited = draft_for(fixture, step.case.target.target_id, xor_limit_dbu2=limit)
    move = EditOperation(kind="apply", move=Move(role="right_route", dx=grid))
    limited = revise_state(limited, move)
    reason = ""
    try:
        revise_state(limited, move)
    except EditRejected as exc:
        reason = str(exc)
    results["cumulative"] = {
        "accepted_steps": len(limited.history), "dx_per_step": grid, "xor_limit_dbu2": limit,
        "reason": reason, "status": "REJECTED" if reason else "ACCEPTED",
    }
    ok = (
        results["delete"]["objects"] == results["delete"]["status"] == "REJECTED"
        and results["delete"]["marker_count"] == 0
        and results["short"]["no_shorts"] == "REJECTED"
        and results["bounds"]["authorization"] == "REJECTED"
        and results["detached"]["reachability"] == "REJECTED"
        and results["detached"]["authorization"] == results["detached"]["no_shorts"] == "PASSED"
        and results["missing_endpoints"]["reachability"] == "UNVERIFIED"
        and "cumulative XOR" in reason
    )
    return results, ok


def _keep_config(path: Path, content: bytes) -> None:
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError as exc:
        raise ValueError(f"unexpected profile: {path.name}") from exc


def _policy_records(strict: Verdict, block: Verdict) -> dict[str, object]:
    return {
        row.strategy: {
            "decision": row.decision, "reason": row.reason, "task_complete": row.task_complete,
            "target_status": row.target_status, "assigned_status": row.assigned_status,
            "removed": row.removed, "added": row.added, "retained": row.retained,
        }
        for row in (strict, block)
    }


def accept_pair(profile: Path, out: Path) -> AcceptanceRun:
    """Run synthetic exploration, hidden reference and two-target repair."""
    raw = profile.read_bytes()
    data = parse_pair_json(raw)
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
    suffix = "-offline" if registration == "M99-offline" else ""
    if (exploration_profile.get("registration") != "M09" + suffix
            or repair_profile.get("registration") != "M20" + suffix):
        raise ValueError("inconsistent registration modes")
    attempt = exploration_profile.get("attempt_id")
    if type(attempt) is not int or attempt < 0:
        raise ValueError("invalid exploration attempt")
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

    repair_raw = json.dumps(repair_profile, sort_keys=True).encode()
    registration_b = parse_repair_profile(repair_raw)
    deletion = _DeletionProbe.parse(data.get("deletion_probe"), registration_b.attempt_id)
    if registration_b.max_drc < 3:
        raise ValueError("repair budget requires initial, A and B checks")
    out = out.absolute()
    out.mkdir(mode=0o700)
    _keep_config(out / "profile.json", raw)
    exploration_path = out / "exploration-profile.json"
    exploration_raw = json.dumps(exploration_dict, sort_keys=True).encode()
    reference_dict = deepcopy(exploration_dict)
    reference_dict["attempt_id"] = attempt + 1
    reference_dict["move"] = {
        "role": reference_spec["role"],
        "action": reference_spec["action"],
        "dx": reference_spec["dx"],
    }
    reference_path = out / "reference-profile.json"
    reference_raw = json.dumps(reference_dict, sort_keys=True).encode()
    _keep_config(reference_path, reference_raw)
    repair_path = out / "repair-profile.json"
    registered = {profile: raw, out / "profile.json": raw, reference_path: reference_raw}

    def verify_profiles() -> None:
        for path, expected in registered.items():
            if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
                raise ValueError(f"changed profile: {path.name}")

    reference_trial = run_pair(reference_path, out / "reference")
    verify_profiles()
    reference_trial.verify_result(out / "reference")
    if reference_trial.profile_sha256 != sha256(reference_raw).hexdigest():
        raise ValueError("reference profile mismatch")
    if reference_trial.outcome != "REPAIRED":
        raise ValueError(f"reference did not repair: {reference_trial.reason}")
    if registration == "M99" and reference_spec["fee"] != reference_trial.fees["drc"].charged:
        raise ValueError("reference fee must match full-layout charges")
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

    decisions: list[Qualification] = []

    def qualify_before_action(current: Trial, scenario: Scenario) -> Qualification:
        verify_profiles()
        if current.profile_sha256 != sha256(exploration_raw).hexdigest():
            raise ValueError("exploration profile mismatch")
        reference_trial.verify_result(out / "reference")
        _same_inputs(reference_trial, current)
        if current.admission is None:
            raise ValueError("exploration has no admission")
        decision = qualify(replace(scenario, solvability="solvable"), current.admission, reference_action)
        decisions.append(decision)
        return decision

    _keep_config(exploration_path, exploration_raw)
    registered[exploration_path] = exploration_raw
    trial = run_pair(exploration_path, out / "exploration", before_action=qualify_before_action)
    if (trial.outcome != "REPAIRED" or trial.g1 != "ADMITTED" or len(trial.marker_keys) != 1
            or len(decisions) != 1):
        raise ValueError(f"exploration did not qualify or repair: {trial.reason}")
    qualification, = decisions
    _same_inputs(reference_trial, trial)
    verify_profiles()
    reference_trial.verify_result(out / "reference")
    trial.verify_result(out / "exploration")

    _keep_config(repair_path, repair_raw)
    registered[repair_path] = repair_raw
    fixture = prepare_repair_fixture(repair_path, out / "repair")
    verify_profiles()
    if fixture.profile_sha256 != sha256(repair_raw).hexdigest():
        raise ValueError("repair profile mismatch")
    steps = tuple(
        RepairStep(pair_case_for(fixture, key), fixture.target(key).location,
                   fixture.target(key).target.object_roles)
        for key in fixture.assignment
    )
    first, second = steps
    loc_a, loc_b = first.location, second.location
    first_target = fixture.assignment[0]
    repair_attempt = registration_b.attempt_id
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
        steps=steps,
        original=original,
        metadata={"config_version": config_version},
    )
    record_scene(
        state,
        first.case,
        GridPolicy(rule_bundle=first.case.profile.rule_bundle, x_period=2, y_period=1),
    )
    fixture_markers = _markers_from_report(fixture.evidence)
    record_admission(
        state, "admission", fixture.scenario, fixture_markers, fixture.admission,
        initial=fixture.evidence,
    )
    record_budget(
        state,
        "budget-initial",
        {"drc": fixture.initial_balance.limit},
        fixture.initial_charges,
    )
    bound_a, report_a, fault_candidate, fault_evidence, verification_a = _repair_step(
        fixture, state, first, fixture.evidence, "a", 5, repair_attempt,
    )

    other_target = replace(policy, assigned=(loc_b,))
    strict_all = judge(verification_a, other_target)
    block_any = judge(verification_a, replace(other_target, strategy="block_progress"))

    # A07 evidence faults against real verified artifacts.
    faults = out / "faults"
    faults.mkdir(mode=0o700)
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

    timed_out = bind(
        fault_candidate, replace(fault_evidence, report=replace(report_a, reason="timeout", markers=None)),
    )
    a07.append(("timeout", timed_out.status, timed_out.reason))
    action = replace(fault_candidate.action, inputs=json.dumps(
        {"role": second.roles[1], "action": "translate_x", "dx": 5}, sort_keys=True,
    ))
    wrong_input = bind(replace(fault_candidate, action=action, locked_action_sha256=None),
                       fault_evidence)
    a07.append(("construction", wrong_input.status, wrong_input.reason))
    restored = bind(fault_candidate, fault_evidence)

    # A10: replacing the candidate bytes after verification must be refused.
    replaced_gds = faults / "replaced-after-verify.gds"
    replaced_gds.write_bytes(bound_a.path.read_bytes())
    copy_candidate = replace(fault_candidate, gds=replace(bound_a, path=replaced_gds))
    # Keep the deliberately broken file out of the primary verify events.
    # The fault branch starts from the very same draft and uses the original
    # physical check, without a duplicate DRC or a newly claimed check ID.
    fault_state = LayoutState(
        faults / "permit-state", mode="repair", policy=policy, draft=state.draft,
        original=original, steps=steps, metadata={"fault": "swap_after_issue"},
    )
    replaced_verification = fault_state.verify(copy_candidate, fault_evidence)
    if not replaced_verification.issued or replaced_verification.candidate_path != str(replaced_gds):
        raise ValueError("cannot verify the unchanged fault copy")
    before_swap = sha256(replaced_gds.read_bytes()).hexdigest()
    replaced_gds.write_bytes(fixture.bound.path.read_bytes())
    after_swap = sha256(replaced_gds.read_bytes()).hexdigest()
    invalidated = submit(fault_state, SubmitRequest("swap", True, replaced_verification))
    replaced_receipt = submit(
        state,
        SubmitRequest(
            event_id="replaced-after-verify",
            submit=True,
            verification=replaced_verification,
        ),
    )
    request = SubmitRequest(event_id="accept-a", submit=True, verification=verification_a)
    accepted_receipt = submit(state, request)
    repeated = submit(state, request)
    conflict = submit(state, replace(request, submit=False))
    stale_receipt = submit(
        state,
        SubmitRequest(event_id="stale-permit", submit=True, verification=verification_a),
    )

    if not accepted_receipt.committed or state.accepted[-1].task_complete:
        raise ValueError(f"first target did not advance independently: {accepted_receipt.reason}")
    try:
        bound_b, report_b, _, _, verification_b = _repair_step(
            fixture, state, second, report_a, "b", 1, repair_attempt,
        )
    except BaseException:
        # Even if B never returns a usable report, preserve the last accepted bytes.
        interrupted = finalize(state, out / "delivery")
        with (out / "interrupted-delivery.json").open("x") as stream:
            json.dump(asdict(interrupted), stream, default=_json_default, sort_keys=True)
        raise
    strict_policy = state.policy
    block_policy = replace(strict_policy, strategy="block_progress")
    relocation_strict = judge(verification_b, strict_policy)
    relocation_block = judge(verification_b, block_policy)
    # Compare the actual endpoints without constructing a third verification.
    drop_strict = compare_chain(verification_a, verification_b, strict_policy)
    drop_block = compare_chain(verification_a, verification_b, block_policy)
    rejected_receipt = submit(
        state,
        SubmitRequest(event_id="reject-b", submit=True, verification=verification_b),
    )
    state.revise(EditOperation(kind="undo"), event_id="edit-after-verification")
    edited = submit(state, SubmitRequest("edited-after-verify", True, verification_b))
    step_charges = fixture.ledger.events[len(fixture.initial_charges):]
    total = fixture.ledger.balance("drc")
    record_budget(state, "budget-checks", {"drc": total.limit}, step_charges)

    delivery = finalize(state, out / "delivery")
    accepted_bytes = bound_a.path.read_bytes()

    # A02 refusals on G1 with the fixture's first target.
    target_a = fixture.target(first_target)
    marker_a = next(
        marker for marker in fixture_markers if marker.key == loc_a.key
    )
    scenario_a = Scenario(targets=(target_a.target,))
    a02: list[tuple[str, str, str]] = []
    marker_b = next(marker for marker in fixture_markers if marker.key == loc_b.key)
    variants = [
        ("missing", ()),
        ("wrong_site", (replace(marker_a, bounds=marker_b.bounds, projection=marker_b.projection),)),
        ("wrong_roles", (replace(marker_a, role_pairs=(second.roles,)),)),
        ("ambiguous", (replace(marker_a, role_pairs=(first.roles, second.roles)),)),
        ("too_many", (marker_a, replace(marker_a, multiplicity=2))),
        ("extra", (marker_a, marker_b)),
    ]
    prior_calls = len(fixture.ledger.events)
    for name, markers in variants:
        outcome = admit_markers(scenario_a, markers)
        a02.append((name, outcome.status, outcome.reason))

    actor_calls = sum(e.state == "charged" and e.request.resource in ("program", "api")
                      for e in fixture.ledger.events[prior_calls:])
    deletion_row = deletion.inspect(fixture, faults, bound_a, second)
    hard, a08_ok = _hard_regressions(fixture, first, faults, deletion_row)
    a08 = [(key, str(value["status"])) for key, value in hard.items()]
    a08.append(("delete_marker_count", str(deletion_row["marker_count"])))
    a08.append(("cumulative_reason", str(hard["cumulative"]["reason"])))

    a01_ok = (
        trial.outcome == "REPAIRED"
        and trial.commit == "NOT_REQUESTED"
        and reference_trial.outcome == "REPAIRED"
        and qualification.status == "ADMITTED"
        and qualification.solvable
        and qualification.reference_cost > 0
    )
    a02_ok = actor_calls == 0 and all(status == "REJECTED" for _, status, _ in a02) and all(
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
        and timed_out.status == "UNVERIFIED" and "timeout" in timed_out.reason
        and wrong_input.status == "INVALID"
        and restored == verification_a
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
    replay_result = replay(state.root)
    a10_ok = (
        replaced_receipt.status == "INVALID"
        and invalidated.status == "INVALID" and not fault_state.accepted
        and invalidated.reason == replaced_receipt.reason == "candidate artifact changed"
        and before_swap == bound_a.sha256 and before_swap != after_swap
        and accepted_receipt.status == "ACCEPTED" and accepted_receipt == repeated
        and conflict.status == "REJECTED" and conflict.reason == "event id reused with different content"
        and edited.status == "REJECTED" and edited.reason == "draft edited after verification"
        and len(state.accepted) == 1 and state.parent_digest == accepted_receipt.parent_digest
        and stale_receipt.status == "REJECTED"
        and stale_receipt.reason == "stale parent"
        and rejected_receipt.status == "REJECTED"
        and rejected_receipt.reason == "new_location"
        and delivery.status == "DELIVERED"
        and delivery.gds_sha256 == bound_a.sha256
        and delivery.gds_path is not None
        and Path(delivery.gds_path).read_bytes() == accepted_bytes
        and [item.event_id for item in delivery.failures]
        == ["replaced-after-verify", "accept-a", "stale-permit", "reject-b", "edited-after-verify"]
        and delivery.task_outcome == "PARTIAL" and not delivery.recorded_success
        and delivery.report_path is not None
        and Path(delivery.report_path).read_bytes() == report_a.report.read_bytes()
        and replay_result.ok and replay_result.evidence_complete
        and replay_result.parent_digest == state.parent_digest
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
            "attempt_id": trial.attempt_id,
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
            "attempt_id": reference_trial.attempt_id,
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
                "total": asdict(total),
                "steps": {"charged": total.charged - fixture.initial_balance.charged},
                "initial_charges": [
                    {
                        **asdict(event),
                        "resource": event.request.resource,
                        "state": event.state,
                        "purpose": event.request.purpose,
                        "timestamp": event.timestamp,
                    }
                    for event in fixture.initial_charges
                ],
                "step_charges": [
                    {
                        **asdict(event),
                        "resource": event.request.resource,
                        "state": event.state,
                        "purpose": event.request.purpose,
                        "timestamp": event.timestamp,
                    }
                    for event in step_charges
                ],
            },
            "delivery": {
                "status": delivery.status,
                "outcome": delivery.task_outcome,
                "recorded_success": delivery.recorded_success,
                "gds_sha256": delivery.gds_sha256,
                "gds_path": delivery.gds_path,
                "report_sha256": delivery.report_sha256,
                "report_path": delivery.report_path,
            },
            "replay": {
                "ok": replay_result.ok,
                "evidence_complete": replay_result.evidence_complete,
                "reason": replay_result.reason,
                "parent_digest": replay_result.parent_digest,
                "accepted": replay_result.accepted,
                "rejected": replay_result.rejected,
                "submit_statuses": list(replay_result.submit_statuses),
            },
        },
        "evidence": {
            "A10": {
                "replaced": {"before": before_swap, "after": after_swap,
                             "issued": replaced_verification.issued,
                             "issued_path": replaced_verification.candidate_path,
                             "same_state_receipt": asdict(invalidated),
                             "receipt": asdict(replaced_receipt)},
                "first": asdict(accepted_receipt), "repeat": asdict(repeated),
                "conflict": asdict(conflict), "edited": asdict(edited),
                "remaining": total.remaining, "stale": asdict(stale_receipt),
                "second": asdict(rejected_receipt),
            },
            "A02": {"actor_calls": actor_calls, "rejections": a02},
            "A07": {
                **{name: {"status": status, "reason": reason} for name, status, reason in a07},
                "original_lock": verification_a.lock_digest,
                "restored": {"digest": restored.lock_digest, "status": restored.status},
            },
            "A08": hard,
            "A09": {
                "assigned": second.case.target.target_id,
                "other": _policy_records(strict_all, block_any),
                "relocation": _policy_records(relocation_strict, relocation_block),
                "comparison": _policy_records(drop_strict, drop_block),
                "mode": "policy comparison of initial and B, no new verification",
                "sources": [fixture.evidence.verification_id, report_a.verification_id,
                            report_b.verification_id],
                "initial_to_b": _delta_json(verification_a.parent_facts, verification_b.candidate_facts),
            },
        },
        "results": [
            {"code": item.code, "ok": item.ok, "detail": item.detail}
            for item in results
        ],
    }
    verify_profiles()
    reference_trial.verify_result(out / "reference")
    trial.verify_result(out / "exploration")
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
