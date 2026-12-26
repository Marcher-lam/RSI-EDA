"""Offline replay of a sealed repair archive.

Recomputes the scene signature, draft revisions, G1 admission, G2 judgments,
submit transitions and budget balances from the ordered archive events. It
calls no model and no physical tool; the first event whose recomputation
disagrees with its recorded result ends the replay.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast, get_args
from xml.etree.ElementTree import ParseError

from rsi_eda.gates.g1 import Admission, Scenario, admit_initial, admit_markers
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.physical.full_drc import DrcEvidence, reread_report
from rsi_eda.runtime.binding import Candidate, EvidenceSet, bind
from rsi_eda.runtime.budget import Balance, Charge, Event, Resource
from rsi_eda.runtime.commit import (
    Accepted,
    Failure,
    Original,
    RepairStep,
    edit_operation_to_json,
    file_digest,
    original_to_json,
    revise_external,
    run_to_json,
    step_action,
    step_from_json,
    step_to_json,
    submit_data,
    policy_to_json,
    validate_steps,
    verification_to_json,
    LayoutState,
    Receipt,
    SubmitRequest,
    accepted_to_json,
    case_from_json,
    case_to_json,
    edit_operation_from_json,
    evaluate_submit,
    failure_to_json,
    grant_from_json,
    grant_to_json,
    grid_policy_from_json,
    grid_policy_to_json,
    interval_from_json,
    interval_to_json,
    move_from_json,
    pair_from_json,
    pair_to_json,
    policy_from_json,
    receipt_to_json,
    rect_from_json,
    rect_to_json,
    request_digest,
    target_from_json,
    target_to_json,
    verification_from_json,
)
from rsi_eda.runtime.history import (
    DraftState,
    EditOperation,
    EditRejected,
    revise as revise_draft,
    start as start_draft,
)
from rsi_eda.synthetic.pair import Grant, PairCase
from rsi_eda.synthetic.repair_fixture import (
    RepairLayout, RepairRegistration, inspect_layout, layout_digest, parse_repair_profile,
    read_repair_gds,
)
from rsi_eda.synthetic.signature import GridPolicy, signature

_ALLOWED_STATES = {
    "denied", "reserved", "cancelled", "charged", "not_started",
    "started", "completed", "failed",
}
_ARCHIVE_SCHEMA = "rsi-eda-runtime-archive-v2"
_RECEIPT_FIELDS = (
    "status", "event_id", "request_digest", "committed", "parent_digest",
    "previous_parent", "candidate_digest", "revision", "reason", "exploration",
)


@dataclass(frozen=True)
class ReplayResult:
    """Recomputed final state, or the first event where replay diverged."""

    ok: bool
    reason: str
    first_error_event: str | None
    first_error_index: int | None
    parent_digest: str | None
    revision: str | None
    accepted: int
    rejected: int
    submit_statuses: tuple[str, ...]
    signature: str | None
    evidence_complete: bool = False


def _obj(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def _arr(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _int_checked(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def scenario_to_json(scenario: Scenario) -> dict[str, object]:
    return {
        "targets": [target_to_json(item) for item in scenario.targets],
        "groups": [list(group) for group in scenario.groups],
        "grant": None if scenario.grant is None else grant_to_json(scenario.grant),
        "max_dx": scenario.max_dx,
        "fixed_roles": list(scenario.fixed_roles),
        "bounds": None if scenario.bounds is None else rect_to_json(scenario.bounds),
        "solvability": scenario.solvability,
    }


def scenario_from_json(value: object) -> Scenario:
    data = _obj(value, "scenario")
    targets = tuple(
        target_from_json(item) for item in _arr(data.get("targets"), "targets")
    )
    groups: list[tuple[str, ...]] = []
    for group in _arr(data.get("groups"), "groups"):
        items = _arr(group, "group")
        if not all(isinstance(part, str) for part in items):
            raise ValueError("group entries must be strings")
        groups.append(tuple(cast(list[str], items)))
    grant_raw = data.get("grant")
    grant = None if grant_raw is None else grant_from_json(grant_raw)
    max_dx_value: int | None = None
    if data.get("max_dx") is not None:
        max_dx_value = _int_checked(data.get("max_dx"), "max_dx")
    fixed_raw = _arr(data.get("fixed_roles"), "fixed_roles")
    if not all(isinstance(part, str) for part in fixed_raw):
        raise ValueError("fixed_roles must be strings")
    bounds_raw = data.get("bounds")
    bounds = None if bounds_raw is None else rect_from_json(bounds_raw)
    return Scenario(
        targets=targets,
        groups=tuple(groups),
        grant=grant,
        max_dx=max_dx_value,
        fixed_roles=tuple(cast(list[str], fixed_raw)),
        bounds=bounds,
        solvability=_text(data.get("solvability"), "solvability"),
    )


def target_marker_to_json(marker: TargetMarker) -> dict[str, object]:
    return {
        "key": marker.key,
        "rule": marker.rule,
        "layer": marker.layer,
        "datatype": marker.datatype,
        "role_pairs": [[left, right] for left, right in marker.role_pairs],
        "bounds": rect_to_json(marker.bounds),
        "projection": interval_to_json(marker.projection),
        "multiplicity": marker.multiplicity,
    }


def target_marker_from_json(value: object) -> TargetMarker:
    data = _obj(value, "marker")
    pairs: list[tuple[str, str]] = []
    for pair in _arr(data.get("role_pairs"), "role_pairs"):
        items = _arr(pair, "role_pair")
        if len(items) != 2 or not all(isinstance(part, str) for part in items):
            raise ValueError("role pairs must be string pairs")
        pairs.append((cast(str, items[0]), cast(str, items[1])))
    return TargetMarker(
        key=_text(data.get("key"), "key"),
        rule=_text(data.get("rule"), "rule"),
        layer=_int_checked(data.get("layer"), "layer"),
        datatype=_int_checked(data.get("datatype"), "datatype"),
        role_pairs=tuple(pairs),
        bounds=rect_from_json(data.get("bounds")),
        projection=interval_from_json(data.get("projection")),
        multiplicity=_int_checked(data.get("multiplicity"), "multiplicity"),
    )


def admission_recorded(admission: Admission) -> dict[str, object]:
    return {
        "status": admission.status,
        "reason": admission.reason,
        "goals": [
            {
                "target_id": goal.target_id,
                "expect": goal.expect,
                "marker_keys": list(goal.marker_keys),
                "count": goal.count,
                "reason": goal.reason,
            }
            for goal in admission.goals
        ],
        "incidental": [
            {
                "rule": item.rule,
                "region": rect_to_json(item.region),
                "count": item.count,
                "keys": list(item.keys),
                "must_clear": item.must_clear,
            }
            for item in admission.incidental
        ],
    }


def signature_digest(case: PairCase, grid_policy: GridPolicy) -> str:
    key = signature(case, grid_policy)
    payload = {
        "grid": grid_policy_to_json(key.grid),
        "phase": list(key.phase),
        "dbu_pm": key.dbu_pm,
        "edit_step": key.edit_step,
        "same_net": key.same_net,
        "grant": grant_to_json(key.grant),
        "max_dx": key.max_dx,
        "max_actions": key.max_actions,
        "fixed_roles": list(key.fixed_roles),
        "initial": pair_to_json(key.initial),
        "bounds": rect_to_json(key.bounds),
        "target": target_to_json(key.target),
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _balances_from_charges(
    limits: Mapping[str, int], charges: Sequence[tuple[str, str]]
) -> dict[str, dict[str, int]]:
    resources = sorted(set(limits) | {resource for resource, _ in charges})
    counts: dict[str, Counter[str]] = {resource: Counter() for resource in resources}
    for resource, state in charges:
        if resource not in counts or state not in _ALLOWED_STATES:
            raise ValueError("unknown resource or charge state")
        counts[resource][state] += 1
    balances: dict[str, dict[str, int]] = {}
    for resource in resources:
        counted = counts[resource]
        limit = limits.get(resource, 0)
        if type(limit) is not int or limit < 0:
            raise ValueError("limits must be nonnegative integers")
        reserved = counted["reserved"] - counted["charged"] - counted["cancelled"]
        if reserved < 0 or limit - reserved - counted["charged"] < 0:
            raise ValueError("charges exceed registered limit")
        balances[resource] = {
            "limit": limit,
            "reserved": reserved,
            "charged": counted["charged"],
            "started": counted["started"],
            "completed": counted["completed"],
            "failed": counted["failed"],
            "not_started": counted["not_started"],
        }
    return balances


def record_scene(
    state: LayoutState, case: PairCase, grid_policy: GridPolicy
) -> int:
    return state.record_event(
        "scene",
        "scene",
        {"case": case_to_json(case), "grid_policy": grid_policy_to_json(grid_policy)},
        {"signature": signature_digest(case, grid_policy)},
    )


def record_admission(
    state: LayoutState,
    event_id: str,
    scenario: Scenario,
    markers: Sequence[TargetMarker],
    admission: Admission,
    *,
    initial: DrcEvidence | None = None,
) -> int:
    return state.record_event(
        "admission",
        event_id,
        {
            "scenario": scenario_to_json(scenario),
            **({"initial_run": run_to_json(initial)} if initial is not None else {}),
            "markers": [target_marker_to_json(marker) for marker in markers],
        },
        admission_recorded(admission),
    )


def record_budget(
    state: LayoutState,
    event_id: str,
    limits: Mapping[str, int],
    charges: Sequence[Event],
) -> int:
    limits_copy: dict[str, int] = {}
    for resource, limit in limits.items():
        if not isinstance(resource, str) or type(limit) is not int or limit < 0:
            raise ValueError("limits must map names to nonnegative integers")
        limits_copy[resource] = limit
    pairs = [(event.request.resource, event.state) for event in charges]
    balances = _balances_from_charges(limits_copy, pairs)
    details = [
        {
            "request": asdict(event.request),
            "elapsed_seconds": event.elapsed_seconds,
            "reason": event.reason,
            "resource": event.request.resource,
            "state": event.state,
            "purpose": event.request.purpose,
            "event_id": event.request.event_id,
            "timestamp": event.timestamp.isoformat(),
        }
        for event in charges
    ]
    return state.record_event(
        "budget",
        event_id,
        {"limits": limits_copy, "charges": details},
        {"balances": balances},
    )


def _rebuild_draft(
    manifest: dict[str, Any],
    case: PairCase,
    xor_limit: int,
) -> DraftState:
    draft_data = _obj(manifest.get("draft"), "draft")
    accepted_digest = _text(draft_data.get("accepted_digest"), "accepted_digest")
    history_raw = _arr(draft_data.get("history"), "history")
    actions_raw = _arr(draft_data.get("actions"), "actions")
    log_raw = _arr(draft_data.get("log"), "log")
    rejections_raw = _arr(draft_data.get("rejections"), "rejections")
    rebuilt = start_draft(case, xor_limit_dbu2=xor_limit, parent_digest=accepted_digest)
    for item in history_raw:
        rebuilt = revise_draft(
            rebuilt, EditOperation(kind="apply", move=move_from_json(item))
        )
    expected_actions = tuple(move_from_json(item) for item in actions_raw)
    expected_log = tuple(_text(item, "log entry") for item in log_raw)
    expected_rejections = tuple(_text(item, "rejection") for item in rejections_raw)
    if (
        rebuilt.accepted_parent != pair_from_json(draft_data.get("accepted_parent"))
        or rebuilt.geometry != pair_from_json(draft_data.get("geometry"))
        or rebuilt.revision != _text(draft_data.get("revision"), "revision")
        or rebuilt.accepted_digest != accepted_digest
        or rebuilt.sequence != _int_checked(draft_data.get("sequence"), "sequence")
        or rebuilt.actions != expected_actions
        or rebuilt.log != expected_log
        or rebuilt.rejections != expected_rejections
    ):
        raise ValueError("draft snapshot mismatch")
    return rebuilt


def _distinct(items: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate archive field")
    return data


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError("unexpected archive link")
    document = _obj(json.loads(path.read_bytes(), object_pairs_hook=_distinct), path.name)
    json.dumps(document, allow_nan=False)
    return document


def _same(left: object, right: object) -> bool:
    """Serialized facts must agree on types as well as values (True is not 1)."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def _read_request(value: object, reg: RepairRegistration | None) -> Charge:
    raw = _obj(value, "charge request")
    request = Charge(**raw)
    if (not _same(raw, asdict(request))
            or _int_checked(request.revision, "revision") < 0
            or _int_checked(request.attempt_id, "attempt_id") < 0
            or request.resource not in get_args(Resource)):
        raise ValueError("invalid charge identity")
    for name in ("run_id", "task_id", "event_id", "purpose"):
        if not _text(raw[name], name).strip():
            raise ValueError(f"empty {name}")
    for name in ("batch_id", "input_digest", "pair_id", "arm"):
        if raw[name] is not None and not _text(raw[name], name).strip():
            raise ValueError(f"empty {name}")
    if reg is not None and (
        request.run_id != reg.task.run_id or request.task_id != reg.task.task_id
        or request.revision != reg.task.revision or request.batch_id != reg.task.batch_id
        or request.attempt_id != reg.attempt_id
    ):
        raise ValueError("charge does not match registered task or attempt")
    return request


def _read_run(
    value: object, reg: RepairRegistration, expected: RepairLayout,
) -> DrcEvidence:
    """Load original M04 files, without invoking its batch entry point."""
    data = _obj(value, "physical run")
    gds = Path(_text(data["gds_path"], "GDS path"))
    path = Path(_text(data["report_path"], "report path"))
    if file_digest(gds) != data["gds_sha256"] or file_digest(path) != data["report_sha256"]:
        raise ValueError("physical artifact digest mismatch")
    bound = read_repair_gds(gds, expected)
    request = _read_request(data["request"], reg)
    if request.resource != "drc" or request.input_digest != bound.sha256:
        raise ValueError("DRC request disagrees with registration")
    elapsed = data["elapsed_seconds"]
    if type(elapsed) not in (float, int) or not 0 <= elapsed <= reg.timeout_s:
        raise ValueError("invalid DRC time")
    report = DrcEvidence(
        verification_id=_text(data["verification_id"], "verification id"),
        gds=bound, env=reg.preflight, request=request,
        command=tuple(_text(item, "command argument") for item in _arr(data["command"], "command")),
        report=path, report_sha256=sha256(path.read_bytes()).hexdigest(),
        exit_code=_int_checked(data["exit_code"], "exit code"),
        elapsed_seconds=elapsed, docker=reg.docker, container_id=data["container_id"],
        client_exit_code=data["client_exit_code"], reason=_text(data["reason"], "DRC reason"),
    )
    if (report.exit_code != 0 or report.reason or report.directory.name != report.verification_id
            or not _same(run_to_json(report), data)):
        raise ValueError("run identity, execution or environment mismatch")
    parsed = reread_report(report)
    if parsed.status != "VERIFIED":
        raise ValueError(f"physical evidence unverified: {parsed.reason}")
    if sorted(parsed.categories) != sorted(reg.catalog):
        raise ValueError("incomplete rule catalog")
    return parsed


@dataclass
class _RepairTrace:
    registration: RepairRegistration
    steps: tuple[RepairStep, ...]
    initial: DrcEvidence
    parent: DrcEvidence
    runs: dict[str, DrcEvidence]
    referenced: dict[str, datetime]
    issued: dict[str, DrcEvidence]

    @classmethod
    def begin(
        cls, original: Original, draft: DraftState, steps: tuple[RepairStep, ...], at: datetime,
        data: dict[str, Any], scenario: Scenario, markers: tuple[TargetMarker, ...],
    ) -> "_RepairTrace":
        root = Path(original.gds_path).parent
        profile = (root.parent / "profile.json").read_bytes()
        reg = parse_repair_profile(profile)
        report = _read_run(data["initial_run"], reg, reg.layout)
        if (original != Original(str(report.gds.path), report.gds.sha256, str(report.report),
                                 report.report_sha256)
                or (root / "report.lyrdb").read_bytes() != report.report.read_bytes()
                or report.request is None or report.request.event_id != "initial"
                or draft.accepted_digest != layout_digest(reg.layout)
                or draft.history or draft.sequence != 0):
            raise ValueError("initial parent mismatch")
        grant = Grant(
            owner=reg.top_cell, definition="rect", layer=reg.layer, datatype=reg.datatype,
            action="translate_x", placements=reg.editable_roles,
        )
        expected = Scenario(targets=reg.targets, grant=grant, max_dx=reg.max_dx,
                            fixed_roles=reg.fixed_roles, bounds=reg.bounds, solvability="open")
        if scenario != expected or markers != tuple(
            TargetMarker(key=m.key, rule=m.rule, layer=m.layer, datatype=m.datatype,
                         role_pairs=m.role_pairs, bounds=m.bounds, projection=m.projection,
                         multiplicity=m.multiplicity)
            for m in report.markers or ()
        ):
            raise ValueError("registered scenario or initial markers mismatch")
        admission = admit_initial(expected, report)
        if (admission.status != "ADMITTED"
                or inspect_layout(reg.rules, draft.accepted_digest, reg.layout).status != "PASSED"):
            raise ValueError("original failed admission or hard checks")
        goals = {goal.target_id: goal.marker_keys for goal in admission.goals}
        targets = {target.target_id: target for target in reg.targets}
        for step, key in zip(steps, reg.assignment, strict=True):
            if (step.case != reg.case_for(key) or step.roles != targets[key].object_roles
                    or goals[key] != (step.location.key,)):
                raise ValueError("step disagrees with original registration")
        common = {
            "verification_id": report.verification_id, "gds_sha256": report.gds.sha256,
            "report_sha256": report.report_sha256,
        }
        binding = {
            **common, "status": report.status, "categories": list(report.categories),
            "markers": [{"key": m.key, "rule": m.rule, "multiplicity": m.multiplicity}
                        for m in report.markers or ()],
        }
        totals = asdict(Balance(limit=reg.max_drc, charged=1, started=1, completed=1))
        summary = {
            **common, "assignment": list(reg.assignment), "config_version": reg.config_version,
            "fees": totals, "parent_digest": draft.accepted_digest,
            "profile_sha256": reg.profile_sha256,
            "targets": [{"key": step.location.key, "rule": step.location.rule, "target_id": key}
                        for step, key in zip(steps, reg.assignment, strict=True)],
        }
        if not _same(_read_json(root / "binding.json"), binding) or not _same(
            _read_json(root.parent / "fixture.json"), summary
        ):
            raise ValueError("initial physical binding or summary mismatch")
        return cls(reg, steps, report, report, {report.verification_id: report},
                   {report.verification_id: at}, {})

    def verify(
        self, draft: DraftState, event_id: str, data: dict[str, Any], recorded: dict[str, Any],
        at: datetime,
    ) -> None:
        step = next((entry for entry in self.steps if entry.case == draft.origin), None)
        if step is None or not draft.history:
            raise ValueError("no registered edit to verify")
        left, right = step.roles
        before = self.parent.gds.layout.objects
        if (before[left], before[right]) != (draft.accepted_parent.left, draft.accepted_parent.right):
            raise ValueError("accepted geometry mismatch")
        reg = self.registration
        expected = replace(reg.layout, objects={**before, right: draft.geometry.right})
        report = _read_run(data["run"], reg, expected)
        action = step_action(step, draft)
        candidate = Candidate(draft.accepted_digest, draft.revision, action, report.gds)
        hard = inspect_layout(reg.rules, draft.accepted_digest, expected)
        evidence = EvidenceSet(draft.accepted_digest, self.parent.gds.sha256, self.parent,
                               report, hard, reg.catalog)
        proof = bind(candidate, evidence)
        if not proof.issued:
            raise ValueError(f"recomputed binding failed: {proof.reason}")
        expected_data = {
            "target_id": step.case.target.target_id, "action_inputs": action.inputs,
            "parent_gds": str(self.parent.gds.path), "parent_report": str(self.parent.report),
            "parent_command": list(self.parent.command), "command": list(report.command),
            "parent_run": run_to_json(self.parent), "run": run_to_json(report),
            "verification": verification_to_json(proof),
        }
        if (not _same(data, expected_data) or recorded != {"lock_digest": proof.lock_digest}
                or event_id != f"verify-{proof.lock_digest}" or report.verification_id in self.runs):
            raise ValueError("verification event mismatch")
        self.runs[report.verification_id] = report
        self.referenced[report.verification_id] = at
        self.issued[proof.lock_digest] = report


def _validate_budget(
    limits: dict[str, int], rows: list[Any], trace: _RepairTrace | None,
    charged_runs: set[Charge], previous: datetime | None, recorded_at: datetime,
) -> datetime | None:
    """Each closed budget batch must account for the runs since the last batch."""
    allowed = {
        None: ("reserved", "denied"), "reserved": ("charged", "cancelled"),
        "charged": ("started", "not_started"), "started": ("completed", "failed"),
    }
    states: dict[Charge, str] = {}
    last_elapsed: dict[Charge, float] = {}
    if set(limits).difference(get_args(Resource)):
        raise ValueError("unknown budget resource")
    # Carry prior DRC charges forward. Check even a short-lived reservation
    # against the remaining quota before a later cancellation releases it.
    used = Counter(request.resource for request in charged_runs)
    initial_rows: list[dict[str, object]] = []
    run_by_request = {run.request: run for run in trace.runs.values()} if trace else {}
    if trace and limits.get("drc") != trace.registration.max_drc:
        raise ValueError("DRC limit differs from registration")
    for row in rows:
        detail = _obj(row, "charge")
        timestamp = datetime.fromisoformat(_text(detail["timestamp"], "charge timestamp"))
        if (timestamp.tzinfo is None or timestamp > recorded_at
                or (previous is not None and timestamp < previous)):
            raise ValueError("charge timestamp mismatch")
        previous = timestamp
        if "request" not in detail and trace is None:
            # Historical unplanned records only contain a partial request.
            continue
        request = _read_request(detail["request"], trace.registration if trace else None)
        resource = request.resource
        state = _text(detail["state"], "charge state")
        elapsed = detail["elapsed_seconds"]
        if (resource not in limits
                or detail["resource"] != resource or detail["purpose"] != request.purpose
                or detail["event_id"] != request.event_id or not request.event_id
                or type(elapsed) not in (float, int) or elapsed < 0
                or not isinstance(detail.get("reason"), str)):
            raise ValueError("invalid charge identity or elapsed time")
        if elapsed < last_elapsed.get(request, 0.0):
            raise ValueError("charge duration decreased")
        last_elapsed[request] = elapsed
        if trace and elapsed > trace.registration.timeout_s:
            raise ValueError("charge exceeds registered duration")
        if state not in allowed.get(states.get(request), ()):
            raise ValueError("invalid charge transition")
        states[request] = state
        if state == "reserved":
            used[resource] += 1
            if used[resource] > limits[resource]:
                raise ValueError("outstanding requests exceed budget")
        elif state == "cancelled":
            used[resource] -= 1
        if trace and request == trace.initial.request:
            initial_rows.append({key: detail[key] for key in (
                "request", "state", "timestamp", "reason", "elapsed_seconds"
            )})
        if trace and resource == "drc" and state in ("failed", "not_started", "completed"):
            run = run_by_request.get(request)
            if (run is None or elapsed > run.elapsed_seconds
                    or timestamp > trace.referenced[run.verification_id]):
                raise ValueError("unmatched DRC request or duration")
            if state != "completed" or request in charged_runs:
                raise ValueError("unmatched or duplicate DRC charge")
            charged_runs.add(request)
    if any(state in allowed for state in states.values()):
        raise ValueError("unsettled reservation")
    if trace:
        if initial_rows:
            expected = asdict(Balance(limit=trace.registration.max_drc, charged=1,
                                      started=1, completed=1))
            fees = _read_json(trace.initial.gds.path.parent / "fees.json")
            if not _same(fees, {"balance": expected, "events": initial_rows}):
                raise ValueError("initial fee event mismatch")
        requests = [run.request for run in trace.runs.values()]
        if (len(charged_runs) != len(requests) or charged_runs != set(requests)
                or len(charged_runs) > trace.registration.max_drc):
            raise ValueError("DRC runs and charged requests differ")
    return previous


def replay(archive: Path) -> ReplayResult:
    """Recompute the sealed archive in order; report the first divergence."""
    root = Path(archive)
    try:
        manifest = _read_json(root / "manifest.json")
        if manifest.get("schema") != _ARCHIVE_SCHEMA:
            raise ValueError("unsupported archive schema")
        if manifest.get("mode") not in ("repair", "exploration"):
            raise ValueError("unknown layout mode")
        mode = cast(Literal["repair", "exploration"], manifest.get("mode"))
        case = case_from_json(manifest.get("origin"))
        policy = policy_from_json(manifest.get("policy"))
        xor_limit = _int_checked(manifest.get("xor_limit_dbu2"), "xor_limit_dbu2")
        draft = _rebuild_draft(manifest, case, xor_limit)
        original = Original(**_obj(manifest["original"], "original"))
        if type(original.needs_repair) is not bool:
            raise ValueError("needs_repair must be a boolean")
        steps = tuple(step_from_json(row) for row in _arr(manifest.get("steps", []), "steps"))
        if not (_same(manifest["origin"], case_to_json(case))
                and _same(manifest["original"], original_to_json(original))
                and _same(manifest["policy"], policy_to_json(policy))):
            raise ValueError("noncanonical archive header")
        if "steps" in manifest:
            validate_steps(steps, draft, policy)
            if not _same(manifest["steps"], [step_to_json(step) for step in steps]):
                raise ValueError("step mismatch")
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        return ReplayResult(
            ok=False,
            reason=f"invalid archive header: {exc}",
            first_error_event=None,
            first_error_index=None,
            parent_digest=None,
            revision=None,
            accepted=0,
            rejected=0,
            submit_statuses=(),
            signature=None,
        )

    current = draft
    parent: Original | Accepted = original
    trace: _RepairTrace | None = None
    receipts: dict[str, Receipt] = {}
    accepted_records: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    accepted_count = 0
    failure_count = 0
    submit_statuses: list[str] = []
    computed_signature: str | None = None

    def fail(reason: str, event_id: str | None, index: int) -> ReplayResult:
        return ReplayResult(
            ok=False,
            reason=reason,
            first_error_event=event_id,
            first_error_index=index,
            parent_digest=current.accepted_digest,
            revision=current.revision,
            accepted=accepted_count,
            rejected=failure_count,
            submit_statuses=tuple(submit_statuses),
            signature=computed_signature,
        )

    directory = root / "events"
    if not directory.is_dir() or directory.is_symlink():
        return fail("missing event directory", None, 0)
    files = sorted(directory.glob("*.json"))
    kinds: dict[str, str] = {}
    previous_time: datetime | None = None
    last_charge: datetime | None = None
    paid: set[Charge] = set()
    for index, path in enumerate(files):
        try:
            event = _read_json(path)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            return fail(f"invalid archive events: {exc}", path.name, index)
        raw_event_id = event.get("event_id")
        event_id = raw_event_id if isinstance(raw_event_id, str) else f"event-{index + 1}"
        if (path.name != f"{index + 1:04d}.json" or type(event.get("seq")) is not int
                or event["seq"] != index + 1):
            return fail(f"event sequence gap at {path.name}", event_id, index)
        if not isinstance(raw_event_id, str) or not event_id.strip():
            return fail("missing event identity", event_id, index)
        timestamp_raw = event.get("timestamp")
        if not isinstance(timestamp_raw, str):
            return fail("event timestamp missing", event_id, index)
        try:
            parsed = datetime.fromisoformat(timestamp_raw)
        except ValueError:
            return fail("invalid event timestamp", event_id, index)
        if parsed.tzinfo is None:
            return fail("event timestamp missing timezone", event_id, index)
        if previous_time and parsed < previous_time:
            return fail("event time moved backwards", event_id, index)
        previous_time = parsed
        kind = event.get("kind")
        if not isinstance(kind, str) or (kind != "submit" and event_id in kinds):
            return fail("duplicate or unknown event", event_id, index)
        prior_kind = kinds.setdefault(event_id, kind)
        if (index == 0 and kind != "scene") or (index == 1 and kind != "admission"):
            return fail("missing scene or admission", event_id, index)
        if index > 1 and kind in ("scene", "admission"):
            return fail("duplicate scene or admission", event_id, index)
        data_raw = event.get("data")
        recorded_raw = event.get("recorded")
        if not isinstance(data_raw, dict) or not isinstance(recorded_raw, dict):
            return fail("invalid event payload", event_id, index)
        data = cast(dict[str, Any], data_raw)
        recorded = cast(dict[str, Any], recorded_raw)

        if kind == "scene":
            try:
                scene_case = case_from_json(data.get("case"))
                grid_policy = grid_policy_from_json(data.get("grid_policy"))
                if not _same(data["case"], case_to_json(case)):
                    return fail("scene case mismatch", event_id, index)
                computed_signature = signature_digest(scene_case, grid_policy)
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"scene decode failed: {exc}", event_id, index)
            if not _same(recorded, {"signature": computed_signature}):
                return fail("signature mismatch", event_id, index)
        elif kind == "admission":
            try:
                scenario = scenario_from_json(data.get("scenario"))
                markers = tuple(
                    target_marker_from_json(item)
                    for item in _arr(data.get("markers"), "markers")
                )
                if steps:
                    trace = _RepairTrace.begin(original, draft, steps, parsed, data, scenario, markers)
                recomputed_admission = admission_recorded(admit_markers(scenario, markers))
            except (ValueError, KeyError, TypeError, OSError, RuntimeError, ParseError) as exc:
                return fail(f"admission decode failed: {exc}", event_id, index)
            if not _same(recomputed_admission, recorded):
                return fail("admission mismatch", event_id, index)
        elif kind == "budget":
            try:
                limits_raw = _obj(data.get("limits"), "limits")
                limits = {
                    str(key): _int_checked(value, "limit")
                    for key, value in limits_raw.items()
                }
                charge_pairs: list[tuple[str, str]] = []
                rows = _arr(data.get("charges"), "charges")
                last_charge = _validate_budget(limits, rows, trace, paid, last_charge, parsed)
                for charge in rows:
                    entry = _obj(charge, "charge")
                    charge_pairs.append(
                        (
                            _text(entry.get("resource"), "resource"),
                            _text(entry.get("state"), "state"),
                        )
                    )
                balances = _balances_from_charges(limits, charge_pairs)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return fail(f"budget decode failed: {exc}", event_id, index)
            if not _same(recorded, {"balances": balances}):
                return fail("budget mismatch", event_id, index)
        elif kind == "draft":
            try:
                operation = edit_operation_from_json(data.get("operation"))
                if (data.get("before_revision") != current.revision
                        or not _same(data["operation"], edit_operation_to_json(operation))):
                    return fail("draft input mismatch", event_id, index)
                accepted_flag = recorded.get("accepted")
                if type(accepted_flag) is not bool:
                    return fail("invalid draft record", event_id, index)
                if accepted_flag:
                    new_draft = revise_external(current, operation)
                    if not _same(data.get("geometry"), pair_to_json(new_draft.geometry)):
                        return fail("draft geometry mismatch", event_id, index)
                    if (
                        recorded.get("revision") != new_draft.revision
                        or recorded.get("accepted_digest") != new_draft.accepted_digest
                        or not _same(recorded.get("sequence"), new_draft.sequence)
                    ):
                        return fail("draft revision mismatch", event_id, index)
                    current = new_draft
                else:
                    try:
                        revise_external(current, operation)
                    except EditRejected as exc:
                        if recorded.get("reason") != str(exc):
                            return fail("draft rejection reason mismatch", event_id, index)
                        if (
                            recorded.get("revision") != current.revision
                            or recorded.get("accepted_digest") != current.accepted_digest
                            or not _same(recorded.get("sequence"), current.sequence)
                        ):
                            return fail("rejected draft mutated state", event_id, index)
                        failure = Failure(
                            event_id=event_id,
                            status="REJECTED",
                            reason=f"edit rejected: {exc}",
                            request_digest=None,
                            revision=current.revision,
                            candidate_digest=None,
                        )
                        failures.append(failure_to_json(failure))
                        failure_count += 1
                    else:
                        return fail("draft should have been rejected", event_id, index)
            except EditRejected:
                return fail("draft unexpectedly rejected", event_id, index)
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"draft decode failed: {exc}", event_id, index)
        elif kind == "verify":
            if trace is None:
                return fail("missing registered initial run", event_id, index)
            try:
                trace.verify(current, event_id, data, recorded, parsed)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError, ParseError) as exc:
                return fail(f"verification mismatch: {exc}", event_id, index)
        elif kind == "submit":
            try:
                verification = verification_from_json(data.get("verification"))
                submit_flag = data.get("submit")
                source = data.get("source")
                if type(submit_flag) is not bool or source not in ("runtime", "program"):
                    return fail("invalid submit payload", event_id, index)
                request = SubmitRequest(
                    event_id=event_id,
                    submit=submit_flag,
                    verification=verification,
                    source=cast(Literal["runtime", "program"], source),
                )
                digest = request_digest(request)
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"submit decode failed: {exc}", event_id, index)
            if not _same(data, submit_data(request, digest)):
                return fail("submit request mismatch", event_id, index)
            existing = receipts.get(event_id)
            if existing and existing.request_digest == digest:
                return fail("duplicate idempotent receipt", event_id, index)
            binding = None
            if trace is not None and verification.lock_digest in trace.issued:
                binding = verification.lock_digest
            outcome = evaluate_submit(
                current, policy, mode, request, digest, existing, accepted_parent=parent,
                steps=steps, binding_digest=binding, event_conflict=prior_kind != "submit",
            )
            receipt = outcome.receipt
            expected_json = receipt_to_json(receipt)
            for field in _RECEIPT_FIELDS:
                if not _same(recorded.get(field), expected_json.get(field)):
                    return fail(
                        f"submit mismatch at {event_id}: field {field} expected "
                        f"{expected_json.get(field)!r} recorded {recorded.get(field)!r}",
                        event_id,
                        index,
                    )
            if not _same(recorded, expected_json):
                return fail("unexpected receipt fields", event_id, index)
            submit_statuses.append(receipt.status)
            if outcome.accepted is not None and outcome.new_draft is not None:
                accepted_records.append(accepted_to_json(outcome.accepted))
                accepted_count += 1
                current = outcome.new_draft
                parent = outcome.accepted
                if outcome.next_policy is not None:
                    policy = outcome.next_policy
                if trace is not None:
                    trace.parent = trace.issued[verification.lock_digest]
            if outcome.failed:
                failure = Failure(
                    event_id=event_id,
                    status=receipt.status,
                    reason=receipt.reason,
                    request_digest=digest,
                    revision=verification.revision,
                    candidate_digest=verification.candidate_digest,
                )
                failures.append(failure_to_json(failure))
                failure_count += 1
            if outcome.keep_receipt:
                receipts[event_id] = receipt
        else:
            return fail(f"unknown event kind: {kind!r}", event_id, index)

    try:
        state_doc = _read_json(root / "state.json")
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        return fail(f"invalid final state: {exc}", "state", len(files))
    if state_doc.get("schema") != "rsi-eda-runtime-state-v1":
        return fail("final state schema mismatch", "state", len(files))
    if not {"scene", "admission", "budget"}.issubset(kinds.values()):
        return fail("incomplete event sequence", "state", len(files))
    if trace and len(paid) != len(trace.runs):
        return fail("unsettled DRC run", "state", len(files))
    if state_doc.get("parent_digest") != current.accepted_digest:
        return fail("final parent mismatch", "state", len(files))
    if state_doc.get("revision") != current.revision:
        return fail("final revision mismatch", "state", len(files))
    if not _same(state_doc.get("sequence"), current.sequence):
        return fail("final sequence mismatch", "state", len(files))
    if not _same(state_doc.get("accepted"), accepted_records):
        return fail("final accepted records mismatch", "state", len(files))
    if not _same(state_doc.get("failures"), failures):
        return fail("final failure records mismatch", "state", len(files))
    if not _same(state_doc.get("events"), len(files)):
        return fail("final event count mismatch", "state", len(files))
    return ReplayResult(
        ok=True,
        reason="",
        first_error_event=None,
        first_error_index=None,
        parent_digest=current.accepted_digest,
        revision=current.revision,
        accepted=accepted_count,
        rejected=failure_count,
        submit_statuses=tuple(submit_statuses),
        signature=computed_signature,
        evidence_complete=trace is not None,
    )
