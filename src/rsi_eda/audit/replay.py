"""Offline replay of a sealed repair archive.

Recomputes the scene signature, draft revisions, G1 admission, G2 judgments,
submit transitions and budget balances from the ordered archive events. It
calls no model and no physical tool; the first event whose recomputation
disagrees with its recorded result ends the replay.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

from rsi_eda.gates.g1 import Admission, Scenario, admit_markers
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.runtime.budget import Event
from rsi_eda.runtime.commit import (
    Failure,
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
from rsi_eda.synthetic.pair import PairCase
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
) -> int:
    return state.record_event(
        "admission",
        event_id,
        {
            "scenario": scenario_to_json(scenario),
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


def replay(archive: Path) -> ReplayResult:
    """Recompute the sealed archive in order; report the first divergence."""
    root = Path(archive)
    try:
        manifest = _obj(json.loads((root / "manifest.json").read_text()), "manifest")
        state_doc = _obj(json.loads((root / "state.json").read_text()), "state")
        if manifest.get("schema") != _ARCHIVE_SCHEMA:
            raise ValueError("unsupported archive schema")
        if manifest.get("mode") not in ("repair", "exploration"):
            raise ValueError("unknown layout mode")
        mode = cast(Literal["repair", "exploration"], manifest.get("mode"))
        case = case_from_json(manifest.get("origin"))
        policy = policy_from_json(manifest.get("policy"))
        xor_limit = _int_checked(manifest.get("xor_limit_dbu2"), "xor_limit_dbu2")
        draft = _rebuild_draft(manifest, case, xor_limit)
    except (OSError, ValueError, KeyError, TypeError) as exc:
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

    events: list[dict[str, Any]] = []
    try:
        files = sorted((root / "events").glob("*.json"))
        for index, path in enumerate(files):
            record = _obj(json.loads(path.read_text()), "event")
            if record.get("seq") != index + 1:
                return ReplayResult(
                    ok=False,
                    reason=f"event sequence gap at {path.name}",
                    first_error_event=None,
                    first_error_index=index,
                    parent_digest=draft.accepted_digest,
                    revision=draft.revision,
                    accepted=0,
                    rejected=0,
                    submit_statuses=(),
                    signature=None,
                )
            events.append(record)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return ReplayResult(
            ok=False,
            reason=f"invalid archive events: {exc}",
            first_error_event=None,
            first_error_index=None,
            parent_digest=draft.accepted_digest,
            revision=draft.revision,
            accepted=0,
            rejected=0,
            submit_statuses=(),
            signature=None,
        )

    current = draft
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

    for index, event in enumerate(events):
        raw_event_id = event.get("event_id")
        event_id = raw_event_id if isinstance(raw_event_id, str) else f"event-{index + 1}"
        timestamp_raw = event.get("timestamp")
        if not isinstance(timestamp_raw, str):
            return fail("event timestamp missing", event_id, index)
        try:
            parsed = datetime.fromisoformat(timestamp_raw)
        except ValueError:
            return fail("invalid event timestamp", event_id, index)
        if parsed.tzinfo is None:
            return fail("event timestamp missing timezone", event_id, index)
        kind = event.get("kind")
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
                computed_signature = signature_digest(scene_case, grid_policy)
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"scene decode failed: {exc}", event_id, index)
            if recorded.get("signature") != computed_signature:
                return fail("signature mismatch", event_id, index)
        elif kind == "admission":
            try:
                scenario = scenario_from_json(data.get("scenario"))
                markers = tuple(
                    target_marker_from_json(item)
                    for item in _arr(data.get("markers"), "markers")
                )
                recomputed_admission = admission_recorded(admit_markers(scenario, markers))
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"admission decode failed: {exc}", event_id, index)
            if recomputed_admission != dict(recorded):
                return fail("admission mismatch", event_id, index)
        elif kind == "budget":
            try:
                limits_raw = _obj(data.get("limits"), "limits")
                limits = {
                    str(key): _int_checked(value, "limit")
                    for key, value in limits_raw.items()
                }
                charge_pairs: list[tuple[str, str]] = []
                for charge in _arr(data.get("charges"), "charges"):
                    entry = _obj(charge, "charge")
                    charge_pairs.append(
                        (
                            _text(entry.get("resource"), "resource"),
                            _text(entry.get("state"), "state"),
                        )
                    )
                balances = _balances_from_charges(limits, charge_pairs)
            except (ValueError, KeyError, TypeError) as exc:
                return fail(f"budget decode failed: {exc}", event_id, index)
            if recorded.get("balances") != balances:
                return fail("budget mismatch", event_id, index)
        elif kind == "draft":
            try:
                operation = edit_operation_from_json(data.get("operation"))
                accepted_flag = recorded.get("accepted")
                if type(accepted_flag) is not bool:
                    return fail("invalid draft record", event_id, index)
                if accepted_flag:
                    new_draft = revise_draft(current, operation)
                    if data.get("geometry") is not None:
                        expected_geometry = pair_from_json(data.get("geometry"))
                        if new_draft.geometry != expected_geometry:
                            return fail("draft geometry mismatch", event_id, index)
                    if (
                        recorded.get("revision") != new_draft.revision
                        or recorded.get("accepted_digest") != new_draft.accepted_digest
                        or recorded.get("sequence") != new_draft.sequence
                    ):
                        return fail("draft revision mismatch", event_id, index)
                    current = new_draft
                else:
                    try:
                        revise_draft(current, operation)
                    except EditRejected as exc:
                        if recorded.get("reason") != str(exc):
                            return fail("draft rejection reason mismatch", event_id, index)
                        if (
                            recorded.get("revision") != current.revision
                            or recorded.get("accepted_digest") != current.accepted_digest
                            or recorded.get("sequence") != current.sequence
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
            existing = receipts.get(event_id)
            outcome = evaluate_submit(current, policy, mode, request, digest, existing)
            receipt = outcome.receipt
            expected_json = receipt_to_json(receipt)
            for field in _RECEIPT_FIELDS:
                if recorded.get(field) != expected_json.get(field):
                    return fail(
                        f"submit mismatch at {event_id}: field {field} expected "
                        f"{expected_json.get(field)!r} recorded {recorded.get(field)!r}",
                        event_id,
                        index,
                    )
            submit_statuses.append(receipt.status)
            if existing is not None and existing.request_digest == digest:
                continue
            if outcome.accepted is not None and outcome.new_draft is not None:
                accepted_records.append(accepted_to_json(outcome.accepted))
                accepted_count += 1
                current = outcome.new_draft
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

    if state_doc.get("parent_digest") != current.accepted_digest:
        return fail("final parent mismatch", "state", len(events))
    if state_doc.get("revision") != current.revision:
        return fail("final revision mismatch", "state", len(events))
    if state_doc.get("sequence") != current.sequence:
        return fail("final sequence mismatch", "state", len(events))
    if state_doc.get("accepted") != accepted_records:
        return fail("final accepted records mismatch", "state", len(events))
    if state_doc.get("failures") != failures:
        return fail("final failure records mismatch", "state", len(events))
    if state_doc.get("events") != len(events):
        return fail("final event count mismatch", "state", len(events))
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
    )
