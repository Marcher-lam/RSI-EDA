"""Atomic repair submission: idempotent receipts, stale-event refusal and archive."""

import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Any, Literal, cast

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.physical.full_drc import DrcEvidence
from rsi_eda.runtime.binding import ActionRecord, Candidate, EvidenceSet, MarkerFact, Verification, bind
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import (
    DraftState,
    EditOperation,
    EditRejected,
    revise as revise_draft,
    start,
)
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    Incidental,
    Pair,
    PairCase,
    PairProfile,
    Target,
    Task,
)
from rsi_eda.synthetic.signature import GridPolicy

Mode = Literal["repair", "exploration"]
ReceiptStatus = Literal[
    "ACCEPTED", "REJECTED", "UNVERIFIED", "INVALID", "SIMULATED", "NOT_REQUESTED"
]
_DIGEST = re.compile("[0-9a-f]{64}")
_ARCHIVE_SCHEMA = "rsi-eda-runtime-archive-v2"
_STATE_SCHEMA = "rsi-eda-runtime-state-v1"


# ---------------------------------------------------------------------------
# Archive JSON codecs
# ---------------------------------------------------------------------------

def _dict(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def _str(data: dict[str, Any], key: str) -> str:
    if key not in data:
        raise ValueError(f"missing {key}")
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _opt_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string or null")
    return value


def _int(data: dict[str, Any], key: str) -> int:
    if key not in data:
        raise ValueError(f"missing {key}")
    value = data[key]
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _bool(data: dict[str, Any], key: str) -> bool:
    if key not in data:
        raise ValueError(f"missing {key}")
    value = data[key]
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _list(data: dict[str, Any], key: str) -> list[Any]:
    if key not in data:
        raise ValueError(f"missing {key}")
    value = data[key]
    if not isinstance(value, list):
        raise ValueError(f"{key} must be an array")
    return value


def rect_to_json(value: Rect) -> dict[str, int]:
    return {"x0": value.x0, "y0": value.y0, "x1": value.x1, "y1": value.y1}


def rect_from_json(value: object) -> Rect:
    data = _dict(value, "rect")
    return Rect(
        _int(data, "x0"), _int(data, "y0"), _int(data, "x1"), _int(data, "y1")
    )


def interval_to_json(value: Interval) -> dict[str, int]:
    return {"lo": value.lo, "hi": value.hi}


def interval_from_json(value: object) -> Interval:
    data = _dict(value, "interval")
    return Interval(_int(data, "lo"), _int(data, "hi"))


def pair_to_json(value: Pair) -> dict[str, object]:
    return {"left": rect_to_json(value.left), "right": rect_to_json(value.right)}


def pair_from_json(value: object) -> Pair:
    data = _dict(value, "pair")
    return Pair(rect_from_json(data["left"]), rect_from_json(data["right"]))


def move_to_json(value: Move) -> dict[str, object]:
    return {"role": value.role, "dx": value.dx, "action": value.action}


def move_from_json(value: object) -> Move:
    data = _dict(value, "move")
    return Move(role=_str(data, "role"), dx=_int(data, "dx"), action=_str(data, "action"))


def edit_operation_to_json(operation: EditOperation) -> dict[str, object]:
    return {
        "kind": operation.kind,
        "move": None if operation.move is None else move_to_json(operation.move),
        "geometry": (
            None if operation.geometry is None else pair_to_json(operation.geometry)
        ),
    }


def edit_operation_from_json(value: object) -> EditOperation:
    data = _dict(value, "edit_operation")
    kind = _str(data, "kind")
    if kind not in ("apply", "undo", "reset", "reparent"):
        raise ValueError("unknown edit operation kind")
    move = data.get("move")
    geometry = data.get("geometry")
    return EditOperation(
        kind=cast(Literal["apply", "undo", "reset", "reparent"], kind),
        move=None if move is None else move_from_json(move),
        geometry=None if geometry is None else pair_from_json(geometry),
    )


def incidental_to_json(value: Incidental) -> dict[str, object]:
    return {
        "rule": value.rule,
        "region": rect_to_json(value.region),
        "min_count": value.min_count,
        "max_count": value.max_count,
        "must_clear": value.must_clear,
    }


def incidental_from_json(value: object) -> Incidental:
    data = _dict(value, "incidental")
    return Incidental(
        rule=_str(data, "rule"),
        region=rect_from_json(data["region"]),
        min_count=_int(data, "min_count"),
        max_count=_int(data, "max_count"),
        must_clear=_bool(data, "must_clear"),
    )


def target_to_json(value: Target) -> dict[str, object]:
    return {
        "target_id": value.target_id,
        "rule": value.rule,
        "layer": value.layer,
        "datatype": value.datatype,
        "window": rect_to_json(value.window),
        "interval": interval_to_json(value.interval),
        "min_count": value.min_count,
        "max_count": value.max_count,
        "tolerance_dbu": value.tolerance_dbu,
        "allowed_incidental": [
            incidental_to_json(item) for item in value.allowed_incidental
        ],
        "object_roles": list(value.object_roles),
        "relation": value.relation,
        "axis": value.axis,
        "expect": value.expect,
        "match_policy": value.match_policy,
        "completion": value.completion,
    }


def target_from_json(value: object) -> Target:
    data = _dict(value, "target")
    roles = _list(data, "object_roles")
    if len(roles) != 2 or not all(isinstance(part, str) for part in roles):
        raise ValueError("object_roles must be two role names")
    return Target(
        target_id=_str(data, "target_id"),
        rule=_str(data, "rule"),
        layer=_int(data, "layer"),
        datatype=_int(data, "datatype"),
        window=rect_from_json(data["window"]),
        interval=interval_from_json(data["interval"]),
        min_count=_int(data, "min_count"),
        max_count=_int(data, "max_count"),
        tolerance_dbu=_int(data, "tolerance_dbu"),
        allowed_incidental=tuple(
            incidental_from_json(item) for item in _list(data, "allowed_incidental")
        ),
        object_roles=(cast(str, roles[0]), cast(str, roles[1])),
        relation=_str(data, "relation"),
        axis=_str(data, "axis"),
        expect=_str(data, "expect"),
        match_policy=_str(data, "match_policy"),
        completion=_str(data, "completion"),
    )


def grant_to_json(value: Grant) -> dict[str, object]:
    return {
        "owner": value.owner,
        "definition": value.definition,
        "layer": value.layer,
        "datatype": value.datatype,
        "action": value.action,
        "placements": list(value.placements),
    }


def grant_from_json(value: object) -> Grant:
    data = _dict(value, "grant")
    placements = _list(data, "placements")
    if not all(isinstance(item, str) for item in placements):
        raise ValueError("placements must be strings")
    return Grant(
        owner=_str(data, "owner"),
        definition=_str(data, "definition"),
        layer=_int(data, "layer"),
        datatype=_int(data, "datatype"),
        action=_str(data, "action"),
        placements=tuple(cast(list[str], placements)),
    )


def _grid_to_json(value: Grid) -> dict[str, object]:
    return {
        "dbu_pm": value.dbu_pm,
        "step": value.step,
        "origin_x": value.origin_x,
        "origin_y": value.origin_y,
        "rounding": value.rounding,
    }


def _grid_from_json(value: object) -> Grid:
    data = _dict(value, "grid")
    return Grid(
        dbu_pm=_int(data, "dbu_pm"),
        step=_int(data, "step"),
        origin_x=_int(data, "origin_x"),
        origin_y=_int(data, "origin_y"),
        rounding=_str(data, "rounding"),
    )


def _budget_to_json(value: Budget) -> dict[str, object]:
    return {
        "max_actions": value.max_actions,
        "max_drc": value.max_drc,
        "timeout_s": value.timeout_s,
    }


def _budget_from_json(value: object) -> Budget:
    data = _dict(value, "budget")
    return Budget(
        max_actions=_int(data, "max_actions"),
        max_drc=_int(data, "max_drc"),
        timeout_s=_int(data, "timeout_s"),
    )


def task_to_json(value: Task) -> dict[str, object]:
    return {
        "run_id": value.run_id,
        "batch_id": value.batch_id,
        "task_id": value.task_id,
        "revision": value.revision,
        "family_id": value.family_id,
        "root_seed": value.root_seed,
    }


def task_from_json(value: object) -> Task:
    data = _dict(value, "task")
    return Task(
        run_id=_str(data, "run_id"),
        batch_id=_str(data, "batch_id"),
        task_id=_str(data, "task_id"),
        revision=_int(data, "revision"),
        family_id=_str(data, "family_id"),
        root_seed=_int(data, "root_seed"),
    )


def _profile_to_json(value: PairProfile) -> dict[str, object]:
    return {
        "cell_id": value.cell_id,
        "template_version": value.template_version,
        "sampler_version": value.sampler_version,
        "source": value.source,
        "source_license": value.source_license,
        "material_digest": value.material_digest,
        "grid": _grid_to_json(value.grid),
        "rule_bundle": value.rule_bundle,
        "top": value.top,
        "layer": value.layer,
        "datatype": value.datatype,
        "rule": value.rule,
        "tolerance_dbu": value.tolerance_dbu,
        "grant": grant_to_json(value.grant),
        "partitions": list(value.partitions),
        "bounds": rect_to_json(value.bounds),
        "max_dx": value.max_dx,
        "budget": _budget_to_json(value.budget),
        "allowed_incidental": [
            incidental_to_json(item) for item in value.allowed_incidental
        ],
    }


def _profile_from_json(value: object) -> PairProfile:
    data = _dict(value, "profile")
    partitions = _list(data, "partitions")
    if len(partitions) != 2 or not all(isinstance(item, str) for item in partitions):
        raise ValueError("partitions must be two strings")
    return PairProfile(
        cell_id=_str(data, "cell_id"),
        template_version=_str(data, "template_version"),
        sampler_version=_str(data, "sampler_version"),
        source=_str(data, "source"),
        source_license=_str(data, "source_license"),
        material_digest=_str(data, "material_digest"),
        grid=_grid_from_json(data["grid"]),
        rule_bundle=_str(data, "rule_bundle"),
        top=_str(data, "top"),
        layer=_int(data, "layer"),
        datatype=_int(data, "datatype"),
        rule=_str(data, "rule"),
        tolerance_dbu=_int(data, "tolerance_dbu"),
        grant=grant_from_json(data["grant"]),
        partitions=(cast(str, partitions[0]), cast(str, partitions[1])),
        bounds=rect_from_json(data["bounds"]),
        max_dx=_int(data, "max_dx"),
        budget=_budget_from_json(data["budget"]),
        allowed_incidental=tuple(
            incidental_from_json(item) for item in _list(data, "allowed_incidental")
        ),
    )


def case_to_json(value: PairCase) -> dict[str, object]:
    return {
        "task": task_to_json(value.task),
        "profile": _profile_to_json(value.profile),
        "sample_seed": value.sample_seed,
        "baseline": pair_to_json(value.baseline),
        "initial": pair_to_json(value.initial),
        "dx": value.dx,
        "target": target_to_json(value.target),
        "fixed_roles": list(value.fixed_roles),
        "check_scope": value.check_scope,
        "solvability": value.solvability,
        "acceptance": value.acceptance,
        "snapshot": value.snapshot,
        "read_policy": value.read_policy,
        "retest_revisions": list(value.retest_revisions),
    }


def case_from_json(value: object) -> PairCase:
    data = _dict(value, "case")
    fixed_roles = _list(data, "fixed_roles")
    retest = _list(data, "retest_revisions")
    if not all(isinstance(item, str) for item in fixed_roles + retest):
        raise ValueError("roles and revisions must be strings")
    return PairCase(
        task=task_from_json(data["task"]),
        profile=_profile_from_json(data["profile"]),
        sample_seed=_int(data, "sample_seed"),
        baseline=pair_from_json(data["baseline"]),
        initial=pair_from_json(data["initial"]),
        dx=_int(data, "dx"),
        target=target_from_json(data["target"]),
        fixed_roles=tuple(cast(list[str], fixed_roles)),
        check_scope=_str(data, "check_scope"),
        solvability=_str(data, "solvability"),
        acceptance=_str(data, "acceptance"),
        snapshot=_str(data, "snapshot"),
        read_policy=_str(data, "read_policy"),
        retest_revisions=tuple(cast(list[str], retest)),
    )


def grid_policy_to_json(value: GridPolicy) -> dict[str, object]:
    return {
        "rule_bundle": value.rule_bundle,
        "x_period": value.x_period,
        "y_period": value.y_period,
    }


def grid_policy_from_json(value: object) -> GridPolicy:
    data = _dict(value, "grid_policy")
    return GridPolicy(
        rule_bundle=_str(data, "rule_bundle"),
        x_period=_int(data, "x_period"),
        y_period=_int(data, "y_period"),
    )


def location_to_json(value: Location) -> list[str]:
    return [value.rule, value.key]


def location_from_json(value: object) -> Location:
    if not isinstance(value, list) or len(value) != 2 or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("location must be [rule, key]")
    return Location(cast(str, value[0]), cast(str, value[1]))


def policy_to_json(policy: Policy) -> dict[str, object]:
    return {
        "strategy": policy.strategy,
        "targets": [location_to_json(item) for item in policy.targets],
        "assigned": (
            None
            if policy.assigned is None
            else [location_to_json(item) for item in policy.assigned]
        ),
    }


def policy_from_json(value: object) -> Policy:
    data = _dict(value, "policy")
    strategy = _str(data, "strategy")
    if strategy not in ("target_strict", "block_progress", "repair_progress"):
        raise ValueError("unknown policy strategy")
    targets = tuple(location_from_json(item) for item in _list(data, "targets"))
    raw_assigned = data.get("assigned")
    assigned = None
    if raw_assigned is not None:
        if not isinstance(raw_assigned, list):
            raise ValueError("assigned must be an array or null")
        assigned = tuple(
            location_from_json(item) for item in cast(list[object], raw_assigned)
        )
    return Policy(
        strategy=cast(Literal["target_strict", "block_progress", "repair_progress"], strategy),
        targets=targets,
        assigned=assigned,
    )


def marker_fact_to_json(value: MarkerFact) -> list[object]:
    return [value.rule, value.key, value.multiplicity]


def marker_fact_from_json(value: object) -> MarkerFact:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("marker fact must be [rule, key, multiplicity]")
    rule, key, multiplicity = value
    if not isinstance(rule, str) or not isinstance(key, str):
        raise ValueError("marker fact rule/key must be strings")
    if type(multiplicity) is not int:
        raise ValueError("marker fact multiplicity must be an integer")
    return MarkerFact(rule, key, multiplicity)


def run_to_json(report: DrcEvidence) -> dict[str, object]:
    """Persist the actual execution inputs and measurements, separate from G2."""
    profile = asdict(report.env.profile)
    profile["observed"]["spacing_rules"] = [
        list(rule) for rule in sorted(report.env.actual.spacing_rules)
    ]
    if report.env.profile.dbu_nm is not None:
        profile["dbu_nm"] = str(report.env.profile.dbu_nm)
    if report.env.profile.grid_origin_dbu is not None:
        profile["grid_origin_dbu"] = list(report.env.profile.grid_origin_dbu)
    docker = None
    if report.docker is not None:
        docker = {**asdict(report.docker), "deck": str(report.docker.deck)}
    return {
        "verification_id": report.verification_id,
        "gds_path": str(report.gds.path),
        "gds_sha256": report.gds.sha256,
        "report_path": str(report.report),
        "report_sha256": report.report_sha256,
        "profile": profile,
        "request": None if report.request is None else asdict(report.request),
        "command": list(report.command),
        "docker": docker,
        "container_id": report.container_id,
        "client_exit_code": report.client_exit_code,
        "exit_code": report.exit_code,
        "elapsed_seconds": report.elapsed_seconds,
        "reason": report.reason,
    }


def verification_to_json(value: Verification) -> dict[str, object]:
    return {
        "status": value.status,
        "reason": value.reason,
        "parent_digest": value.parent_digest,
        "candidate_digest": value.candidate_digest,
        "revision": value.revision,
        "action_sha256": value.action_sha256,
        "verification_id": value.verification_id,
        "report_sha256": value.report_sha256,
        "candidate_path": value.candidate_path,
        "report_path": value.report_path,
        "parent_verification_id": value.parent_verification_id,
        "parent_report_sha256": value.parent_report_sha256,
        "parent_gds_sha256": value.parent_gds_sha256,
        "deck_sha256": value.deck_sha256,
        "parent_deck_sha256": value.parent_deck_sha256,
        "candidate_facts": (
            None
            if value.candidate_facts is None
            else [marker_fact_to_json(item) for item in value.candidate_facts]
        ),
        "parent_facts": (
            None
            if value.parent_facts is None
            else [marker_fact_to_json(item) for item in value.parent_facts]
        ),
        "hard_status": value.hard_status,
        "hard_items": (
            None
            if value.hard_items is None
            else [
                [name, state, list(details)]
                for name, state, details in value.hard_items
            ]
        ),
        "catalog": None if value.catalog is None else list(value.catalog),
    }


def verification_from_json(value: object) -> Verification:
    data = _dict(value, "verification")
    status = _str(data, "status")
    if status not in ("VERIFIED", "UNVERIFIED", "INVALID"):
        raise ValueError("unknown verification status")
    hard_status = _opt_str(data, "hard_status")
    if hard_status is not None and hard_status not in ("PASSED", "REJECTED", "UNVERIFIED"):
        raise ValueError("unknown hard status")
    raw_candidate = data.get("candidate_facts")
    raw_parent = data.get("parent_facts")
    facts_candidate = None
    if raw_candidate is not None:
        if not isinstance(raw_candidate, list):
            raise ValueError("candidate_facts must be an array or null")
        facts_candidate = tuple(
            marker_fact_from_json(item) for item in cast(list[object], raw_candidate)
        )
    facts_parent = None
    if raw_parent is not None:
        if not isinstance(raw_parent, list):
            raise ValueError("parent_facts must be an array or null")
        facts_parent = tuple(
            marker_fact_from_json(item) for item in cast(list[object], raw_parent)
        )
    raw_items = data.get("hard_items")
    items = None
    if raw_items is not None:
        if not isinstance(raw_items, list):
            raise ValueError("hard_items must be an array or null")
        parsed: list[tuple[str, Literal["PASSED", "REJECTED", "UNVERIFIED"], tuple[str, ...]]] = []
        for raw in cast(list[object], raw_items):
            if not isinstance(raw, list) or len(raw) != 3:
                raise ValueError("hard item must be [name, state, details]")
            name, state, details = raw
            if not isinstance(name, str) or state not in ("PASSED", "REJECTED", "UNVERIFIED"):
                raise ValueError("invalid hard item")
            if not isinstance(details, list) or not all(
                isinstance(part, str) for part in details
            ):
                raise ValueError("invalid hard item details")
            parsed.append(
                (
                    name,
                    cast(Literal["PASSED", "REJECTED", "UNVERIFIED"], state),
                    tuple(cast(list[str], details)),
                )
            )
        items = tuple(parsed)
    raw_catalog = data.get("catalog")
    catalog = None
    if raw_catalog is not None:
        if not isinstance(raw_catalog, list) or not all(
            isinstance(item, str) for item in raw_catalog
        ):
            raise ValueError("catalog must be a string array or null")
        catalog = tuple(cast(list[str], raw_catalog))
    return Verification(
        status=cast(Literal["VERIFIED", "UNVERIFIED", "INVALID"], status),
        reason=_str(data, "reason"),
        parent_digest=_opt_str(data, "parent_digest"),
        candidate_digest=_opt_str(data, "candidate_digest"),
        revision=_opt_str(data, "revision"),
        action_sha256=_opt_str(data, "action_sha256"),
        verification_id=_opt_str(data, "verification_id"),
        report_sha256=_opt_str(data, "report_sha256"),
        candidate_path=_opt_str(data, "candidate_path"),
        report_path=_opt_str(data, "report_path"),
        parent_verification_id=_opt_str(data, "parent_verification_id"),
        parent_report_sha256=_opt_str(data, "parent_report_sha256"),
        parent_gds_sha256=_opt_str(data, "parent_gds_sha256"),
        deck_sha256=_opt_str(data, "deck_sha256"),
        parent_deck_sha256=_opt_str(data, "parent_deck_sha256"),
        candidate_facts=facts_candidate,
        parent_facts=facts_parent,
        hard_status=(
            None
            if hard_status is None
            else cast(Literal["PASSED", "REJECTED", "UNVERIFIED"], hard_status)
        ),
        hard_items=items,
        catalog=catalog,
    )


# ---------------------------------------------------------------------------
# Runtime state records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Original:
    """Verified original image used when no candidate was accepted."""

    gds_path: str
    gds_sha256: str
    report_path: str | None
    report_sha256: str | None
    needs_repair: bool = True


@dataclass(frozen=True)
class Accepted:
    """One accepted candidate that advanced the parent pointer."""

    event_id: str
    parent_before: str
    parent_after: str
    revision: str
    revision_after: str
    candidate_digest: str
    candidate_path: str
    report_sha256: str | None
    report_path: str | None
    verification_id: str | None
    action_sha256: str | None
    verdict_reason: str
    task_complete: bool


@dataclass(frozen=True)
class Failure:
    """A refused, unverified, unrequested or conflicting submission kept for audit."""

    event_id: str
    status: ReceiptStatus
    reason: str
    request_digest: str | None
    revision: str | None
    candidate_digest: str | None


@dataclass(frozen=True)
class SubmitRequest:
    """A top-level submit request. Programs may not call submit themselves."""

    event_id: str
    submit: bool
    verification: Verification
    source: Literal["runtime", "program"] = "runtime"


@dataclass(frozen=True)
class Receipt:
    """Settlement of one submit request; repeated identical requests return it."""

    status: ReceiptStatus
    event_id: str
    request_digest: str
    committed: bool
    parent_digest: str
    previous_parent: str | None
    candidate_digest: str | None
    revision: str | None
    reason: str
    exploration: bool = False


def accepted_to_json(value: Accepted) -> dict[str, object]:
    return {
        "event_id": value.event_id,
        "parent_before": value.parent_before,
        "parent_after": value.parent_after,
        "revision": value.revision,
        "revision_after": value.revision_after,
        "candidate_digest": value.candidate_digest,
        "candidate_path": value.candidate_path,
        "report_sha256": value.report_sha256,
        "report_path": value.report_path,
        "verification_id": value.verification_id,
        "action_sha256": value.action_sha256,
        "verdict_reason": value.verdict_reason,
        "task_complete": value.task_complete,
    }


def failure_to_json(value: Failure) -> dict[str, object]:
    return {
        "event_id": value.event_id,
        "status": value.status,
        "reason": value.reason,
        "request_digest": value.request_digest,
        "revision": value.revision,
        "candidate_digest": value.candidate_digest,
    }


def receipt_to_json(value: Receipt) -> dict[str, object]:
    return {
        "status": value.status,
        "event_id": value.event_id,
        "request_digest": value.request_digest,
        "committed": value.committed,
        "parent_digest": value.parent_digest,
        "previous_parent": value.previous_parent,
        "candidate_digest": value.candidate_digest,
        "revision": value.revision,
        "reason": value.reason,
        "exploration": value.exploration,
    }


def original_to_json(value: Original) -> dict[str, object]:
    return {
        "gds_path": value.gds_path,
        "gds_sha256": value.gds_sha256,
        "report_path": value.report_path,
        "report_sha256": value.report_sha256,
        "needs_repair": value.needs_repair,
    }


def file_digest(path: Path) -> str | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def request_digest(request: SubmitRequest) -> str:
    verification = request.verification
    payload = {
        "event_id": request.event_id,
        "submit": request.submit,
        "source": request.source,
        "verification_status": verification.status,
        "parent_digest": verification.parent_digest,
        "candidate_digest": verification.candidate_digest,
        "revision": verification.revision,
        "report_sha256": verification.report_sha256,
        "action_sha256": verification.action_sha256,
        "verification_id": verification.verification_id,
        "lock_digest": verification.lock_digest,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def submit_data(request: SubmitRequest, digest: str) -> dict[str, object]:
    """Archive exactly the request evaluated by runtime and replay."""
    return {
        "event_id": request.event_id,
        "submit": request.submit,
        "source": request.source,
        "request_digest": digest,
        "verification": verification_to_json(request.verification),
    }


def artifact_problem(verification: Verification) -> tuple[ReceiptStatus, str] | None:
    pairs = (
        (verification.candidate_path, verification.candidate_digest, "candidate"),
        (verification.report_path, verification.report_sha256, "report"),
    )
    for path_value, expected, label in pairs:
        if not isinstance(path_value, str) or not path_value.strip():
            return "UNVERIFIED", f"missing {label} artifact reference"
        if not isinstance(expected, str) or not _DIGEST.fullmatch(expected):
            return "UNVERIFIED", f"missing {label} artifact digest"
        digest = file_digest(Path(path_value))
        if digest is None:
            return "UNVERIFIED", f"missing {label} artifact"
        if digest != expected:
            return "INVALID", f"{label} artifact changed"
    return None



@dataclass(frozen=True)
class RepairStep:
    """One registered target and the two physical roles projected into its draft."""

    case: PairCase
    location: Location
    roles: tuple[str, str]


def step_action(step: RepairStep, draft: DraftState) -> ActionRecord:
    """Describe the actual physical role, not the projected pair's placeholder."""
    dx = draft.geometry.right.x0 - draft.accepted_parent.right.x0
    inputs = json.dumps({"role": step.roles[1], "action": "translate_x", "dx": dx},
                        sort_keys=True)
    return ActionRecord(draft.accepted_digest, draft.revision, inputs)


def validate_steps(steps: tuple[RepairStep, ...], draft: DraftState, policy: Policy) -> None:
    """Freeze the two independent M20 pairs in their preassigned order."""
    if not isinstance(steps, tuple) or len(steps) != 2:
        raise ValueError("invalid repair plan size")
    first, second = steps
    if (first.case != draft.origin or first.case.task != second.case.task
            or first.case.target.target_id == second.case.target.target_id
            or first.location == second.location
            or any(step.case.target.rule != step.location.rule for step in steps)
            or any(not isinstance(step.roles, tuple) or len(step.roles) != 2 for step in steps)):
        raise ValueError("invalid repair plan identity")
    roles = [role for step in steps for role in step.roles]
    if not all(isinstance(r, str) and r.strip() for r in roles) or len(set(roles)) != 4:
        raise ValueError("repair plan needs four distinct roles")
    if policy.strategy == "target_strict" and (
        set(policy.targets) != {first.location, second.location}
        or policy.assigned != (first.location,)
    ):
        raise ValueError("strict policy does not match repair plan")


def step_to_json(step: RepairStep) -> dict[str, object]:
    return {"case": case_to_json(step.case), "location": location_to_json(step.location),
            "roles": list(step.roles)}


def step_from_json(value: object) -> RepairStep:
    data = _dict(value, "step")
    roles = _list(data, "roles")
    if len(roles) != 2 or not all(isinstance(role, str) for role in roles):
        raise ValueError("invalid repair plan roles")
    return RepairStep(case_from_json(data["case"]), location_from_json(data["location"]),
                      (roles[0], roles[1]))


@dataclass(frozen=True)
class SubmitOutcome:
    """Pure submit decision shared by the runtime and offline replay."""

    receipt: Receipt
    keep_receipt: bool
    failed: bool
    new_draft: DraftState | None = None
    accepted: Accepted | None = None
    next_policy: Policy | None = None


def _parent_problem(parent: Original | Accepted, proof: Verification) -> tuple[ReceiptStatus, str] | None:
    if isinstance(parent, Original):
        path, digest = parent.gds_path, parent.gds_sha256
    else:
        path, digest = parent.candidate_path, parent.candidate_digest
        if proof.parent_verification_id != parent.verification_id:
            return "INVALID", "wrong parent verification"
    if proof.parent_verification_id is not None and proof.parent_verification_id == proof.verification_id:
        return "INVALID", "reused parent verification"
    for label, expected, declared, filename in (
        ("GDS", digest, proof.parent_gds_sha256, path),
        ("report", parent.report_sha256, proof.parent_report_sha256, parent.report_path),
    ):
        if not filename or not expected:
            return "UNVERIFIED", f"missing parent {label} binding"
        actual = file_digest(Path(filename))
        if actual is None:
            return "UNVERIFIED", f"missing parent {label}"
        if actual != expected or (declared is not None and declared != expected):
            return "INVALID", f"parent {label} mismatch"
    return None


def evaluate_submit(
    draft: DraftState,
    policy: Policy,
    mode: Mode,
    request: SubmitRequest,
    digest: str,
    existing: Receipt | None,
    *,
    accepted_parent: Original | Accepted | None = None,
    steps: tuple[RepairStep, ...] = (),
    binding_digest: str | None = None,
    event_conflict: bool = False,
    require_binding: bool = False,
) -> SubmitOutcome:
    """Decide one submit request without touching storage or the parent pointer.

    ``require_binding`` is set by live runtime writes so every VERIFIED request,
    planned or single-pair, must carry evidence re-issued by this state. Leaving
    it unset keeps read-only replay of historical archives that predate runtime
    bindings; those archives report incomplete evidence.
    """
    parent = draft.accepted_digest
    verification = request.verification

    def make(
        status: ReceiptStatus,
        reason: str,
        *,
        committed: bool = False,
        previous_parent: str | None = None,
        parent_value: str | None = None,
        exploration: bool | None = None,
    ) -> Receipt:
        return Receipt(
            status=status,
            event_id=request.event_id,
            request_digest=digest,
            committed=committed,
            parent_digest=parent if parent_value is None else parent_value,
            previous_parent=previous_parent,
            candidate_digest=verification.candidate_digest,
            revision=verification.revision,
            reason=reason,
            exploration=(mode == "exploration" if exploration is None else exploration),
        )

    def outcome(
        receipt: Receipt,
        *,
        keep: bool = True,
        failed: bool = False,
        new_draft: DraftState | None = None,
        accepted: Accepted | None = None,
    ) -> SubmitOutcome:
        return SubmitOutcome(receipt, keep, failed, new_draft, accepted)

    if event_conflict:
        return outcome(make("REJECTED", "event id reused with different kind"), keep=False, failed=True)
    if existing is not None:
        if existing.request_digest == digest:
            return outcome(existing, keep=False)
        return outcome(
            make("REJECTED", "event id reused with different content"),
            keep=False,
            failed=True,
        )
    if request.source == "program":
        return outcome(make("REJECTED", "program cannot submit"), failed=True)
    if not request.submit:
        return outcome(make("NOT_REQUESTED", "commit not requested"), failed=True)
    if verification.status != "VERIFIED":
        early = judge(verification, policy)
        if mode == "exploration":
            return outcome(
                make(
                    "SIMULATED",
                    f"simulated {early.decision}: {early.reason}",
                    exploration=True,
                ),
                failed=False,
            )
        status: ReceiptStatus = (
            "UNVERIFIED" if early.decision == "UNVERIFIED" else "INVALID"
        )
        return outcome(make(status, early.reason or verification.reason), failed=True)
    if verification.parent_digest != parent:
        return outcome(make("REJECTED", "stale parent"), failed=True)
    if verification.revision != draft.revision:
        return outcome(make("REJECTED", "draft edited after verification"), failed=True)
    problem = artifact_problem(verification)
    if problem is not None:
        return outcome(make(problem[0], problem[1]), failed=True)

    def decline(code: ReceiptStatus, reason: str) -> SubmitOutcome:
        if mode == "exploration":
            return outcome(make("SIMULATED", f"simulated {code}: {reason}"))
        return outcome(make(code, reason), failed=True)

    require_checks = bool(steps) or require_binding
    if require_checks:
        if accepted_parent is None:
            return decline("UNVERIFIED", "missing parent binding")
        problem = _parent_problem(accepted_parent, verification)
        if problem is not None:
            return decline(*problem)
        if binding_digest != verification.lock_digest:
            reason = "missing runtime binding" if binding_digest is None else "changed runtime binding"
            return decline("UNVERIFIED", reason)
    verdict = judge(verification, policy)
    if verdict.decision != "ADVANCE":
        status = (
            "UNVERIFIED"
            if verdict.decision == "UNVERIFIED"
            else "INVALID"
            if verdict.decision == "INVALID"
            else "REJECTED"
        )
        return decline(status, verdict.reason)
    if not require_checks and not steps and accepted_parent is not None:
        problem = _parent_problem(accepted_parent, verification)
        if problem is not None:
            return decline(*problem)
    try:
        new_draft = revise_draft(
            draft, EditOperation(kind="reparent", geometry=draft.geometry)
        )
    except EditRejected as exc:
        return decline("REJECTED", f"reparent rejected: {exc}")
    next_policy = None
    if steps and not verdict.task_complete and draft.origin == steps[0].case:
        following = steps[1]
        retained = sum(f.multiplicity for f in verification.candidate_facts or ()
                       if (f.rule, f.key) == (following.location.rule, following.location.key))
        if retained != 1:
            return decline("INVALID", "next target is not uniquely retained")
        new_draft = start(following.case, parent_digest=new_draft.accepted_digest,
                          xor_limit_dbu2=draft.xor_limit_dbu2)
        if policy.strategy == "target_strict":
            next_policy = replace(policy, assigned=(following.location,))
    if mode == "exploration":
        return outcome(make("SIMULATED", f"simulated ADVANCE: {verdict.reason}"))
    receipt = make(
        "ACCEPTED",
        verdict.reason,
        committed=True,
        previous_parent=parent,
        parent_value=new_draft.accepted_digest,
        exploration=False,
    )
    record = Accepted(
        event_id=request.event_id,
        parent_before=parent,
        parent_after=new_draft.accepted_digest,
        revision=verification.revision or draft.revision,
        revision_after=new_draft.revision,
        candidate_digest=verification.candidate_digest or "",
        candidate_path=verification.candidate_path or "",
        report_sha256=verification.report_sha256,
        report_path=verification.report_path,
        verification_id=verification.verification_id,
        action_sha256=verification.action_sha256,
        verdict_reason=verdict.reason,
        task_complete=verdict.task_complete,
    )
    return SubmitOutcome(receipt, True, False, new_draft, record, next_policy)


def _validate_verification(verification: object) -> None:
    """Refuse records the archive decoder could not read back."""
    if not isinstance(verification, Verification):
        raise ValueError("expected a Verification record")
    if verification.status not in ("VERIFIED", "UNVERIFIED", "INVALID"):
        raise ValueError("unknown verification status")
    try:
        verification_from_json(verification_to_json(verification))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid verification record: {exc}") from exc


def revise_external(draft: DraftState, operation: EditOperation) -> DraftState:
    """Only a successful submit may replace the accepted parent."""
    if operation.kind == "reparent":
        raise EditRejected("reparent requires submit", draft)
    return revise_draft(draft, operation)


class LayoutState:
    """Single-writer repair/exploration state persisted as an ordered archive."""

    def __init__(
        self,
        root: Path,
        *,
        mode: Mode,
        policy: Policy,
        draft: DraftState,
        original: Original,
        metadata: Mapping[str, object] | None = None,
        steps: tuple[RepairStep, ...] = (),
    ) -> None:
        if mode not in ("repair", "exploration"):
            raise ValueError("unknown layout mode")
        if not isinstance(root, Path):
            raise ValueError("root must be a Path")
        if not isinstance(draft, DraftState) or not isinstance(policy, Policy):
            raise ValueError("expected draft state and policy")
        if steps:
            validate_steps(steps, draft, policy)
        self._steps = steps
        self._bindings: dict[str, tuple[Candidate, EvidenceSet]] = {}
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (root / "manifest.json").exists():
            raise FileExistsError("archive already initialized")
        self._lock = Lock()
        self._root = root
        self._events = root / "events"
        self._events.mkdir(mode=0o700)
        self._mode = mode
        self._policy = policy
        self._draft = draft
        self._original = original
        self._metadata = dict(metadata or {})
        self._accepted: list[Accepted] = []
        self._failures: list[Failure] = []
        self._receipts: dict[str, Receipt] = {}
        self._seq = 0
        self._event_kinds: dict[str, str] = {}
        manifest = {
            "schema": _ARCHIVE_SCHEMA,
            "mode": mode,
            "policy": policy_to_json(policy),
            "origin": case_to_json(draft.origin),
            "original": original_to_json(original),
            "xor_limit_dbu2": draft.xor_limit_dbu2,
            "draft": {
                "accepted_parent": pair_to_json(draft.accepted_parent),
                "accepted_digest": draft.accepted_digest,
                "geometry": pair_to_json(draft.geometry),
                "history": [move_to_json(move) for move in draft.history],
                "actions": [move_to_json(move) for move in draft.actions],
                "sequence": draft.sequence,
                "revision": draft.revision,
                "log": list(draft.log),
                "rejections": list(draft.rejections),
            },
            "metadata": self._metadata,
        }
        if steps:
            manifest["steps"] = [step_to_json(step) for step in steps]
        self._atomic(root / "manifest.json", manifest)
        self._write_state(draft, [], [], 0)

    # -- read-only properties ------------------------------------------------

    @property
    def root(self) -> Path:
        return self._root

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def policy(self) -> Policy:
        return self._policy

    @property
    def draft(self) -> DraftState:
        return self._draft

    @property
    def original(self) -> Original:
        return self._original

    @property
    def parent_digest(self) -> str:
        return self._draft.accepted_digest

    @property
    def accepted(self) -> tuple[Accepted, ...]:
        return tuple(self._accepted)

    @property
    def failures(self) -> tuple[Failure, ...]:
        return tuple(self._failures)

    @property
    def receipts(self) -> Mapping[str, Receipt]:
        return dict(self._receipts)

    @property
    def metadata(self) -> Mapping[str, object]:
        return dict(self._metadata)

    # -- persistence ---------------------------------------------------------

    def _atomic(self, path: Path, payload: object) -> None:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode() + b"\n"
        temp = path.with_name(f".{path.name}.tmp")
        with temp.open("wb") as stream:
            stream.write(raw)
        os.replace(temp, path)

    def _state_payload(
        self,
        draft: DraftState,
        accepted: list[Accepted],
        failures: list[Failure],
        seq: int,
    ) -> dict[str, object]:
        return {
            "schema": _STATE_SCHEMA,
            "parent_digest": draft.accepted_digest,
            "revision": draft.revision,
            "sequence": draft.sequence,
            "accepted": [accepted_to_json(item) for item in accepted],
            "failures": [failure_to_json(item) for item in failures],
            "events": seq,
        }

    def _write_state(
        self,
        draft: DraftState,
        accepted: list[Accepted],
        failures: list[Failure],
        seq: int,
    ) -> None:
        self._atomic(
            self._root / "state.json",
            self._state_payload(draft, accepted, failures, seq),
        )

    def _transaction(
        self,
        *,
        event_id: str,
        kind: str,
        data: dict[str, object],
        recorded: dict[str, object],
        draft: DraftState,
        accepted: list[Accepted],
        failures: list[Failure],
    ) -> int:
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event id must be a nonblank string")
        if kind != "submit" and event_id in self._event_kinds:
            raise ValueError("event id already used")
        seq = self._seq + 1
        event = {
            "seq": seq,
            "event_id": event_id,
            "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": data,
            "recorded": recorded,
        }
        event_path = self._events / f"{seq:04d}.json"
        temp_event = self._root / f".{seq:04d}.json.tmp"
        temp_state = self._root / ".state.json.tmp"
        state_raw = (
            json.dumps(
                self._state_payload(draft, accepted, failures, seq),
                sort_keys=True,
                allow_nan=False,
            ).encode()
            + b"\n"
        )
        event_raw = (
            json.dumps(event, sort_keys=True, allow_nan=False).encode() + b"\n"
        )
        replaced = False
        try:
            with temp_event.open("wb") as stream:
                stream.write(event_raw)
            with temp_state.open("wb") as stream:
                stream.write(state_raw)
            os.replace(temp_event, event_path)
            replaced = True
            os.replace(temp_state, self._root / "state.json")
        except OSError:
            for leftover in (temp_event, temp_state):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            if replaced:
                try:
                    event_path.unlink()
                except OSError:
                    pass
            raise
        self._seq = seq
        self._event_kinds.setdefault(event_id, kind)
        return seq

    def record_event(
        self,
        kind: str,
        event_id: str,
        data: Mapping[str, object],
        recorded: Mapping[str, object],
    ) -> int:
        """Append an orchestrator event (admission, fees, scene) to the archive."""
        if kind not in ("admission", "scene", "budget"):
            raise ValueError("unsupported orchestrator event kind")
        with self._lock:
            seq = self._transaction(
                event_id=event_id,
                kind=kind,
                data=dict(data),
                recorded=dict(recorded),
                draft=self._draft,
                accepted=list(self._accepted),
                failures=list(self._failures),
            )
            return seq

    # -- draft revisions -----------------------------------------------------

    def revise(self, operation: EditOperation, *, event_id: str) -> DraftState:
        """Apply one tool-level draft operation and record it in the archive."""
        with self._lock:
            try:
                new_draft = revise_external(self._draft, operation)
            except EditRejected as exc:
                failure = Failure(
                    event_id=event_id,
                    status="REJECTED",
                    reason=f"edit rejected: {exc}",
                    request_digest=None,
                    revision=self._draft.revision,
                    candidate_digest=None,
                )
                failures = [*self._failures, failure]
                recorded = {
                    "accepted": False,
                    "reason": str(exc),
                    "revision": self._draft.revision,
                    "accepted_digest": self._draft.accepted_digest,
                    "sequence": self._draft.sequence,
                }
                self._transaction(
                    event_id=event_id,
                    kind="draft",
                    data={
                        "operation": edit_operation_to_json(operation),
                        "before_revision": self._draft.revision,
                    },
                    recorded=recorded,
                    draft=self._draft,
                    accepted=list(self._accepted),
                    failures=failures,
                )
                self._failures = failures
                raise EditRejected(str(exc), exc.state) from exc
            recorded = {
                "accepted": True,
                "revision": new_draft.revision,
                "accepted_digest": new_draft.accepted_digest,
                "sequence": new_draft.sequence,
            }
            self._transaction(
                event_id=event_id,
                kind="draft",
                data={
                    "operation": edit_operation_to_json(operation),
                    "before_revision": self._draft.revision,
                    "geometry": pair_to_json(new_draft.geometry),
                },
                recorded=recorded,
                draft=new_draft,
                accepted=list(self._accepted),
                failures=list(self._failures),
            )
            self._draft = new_draft
            self._bindings.clear()
            return new_draft

    def verify(self, candidate: Candidate, evidence: EvidenceSet) -> Verification:
        """Bind this draft and retain its inputs for the submit-time recheck."""
        with self._lock:
            result = bind(candidate, evidence)
            if not result.issued:
                return result
            if not self._draft.permits(result):
                return replace(result, status="INVALID", reason="wrong draft or parent")
            if self._steps:
                if not self._matches_step(candidate, evidence):
                    return replace(result, status="INVALID", reason="wrong repair step")
            elif not self._matches_draft(candidate, evidence):
                return replace(result, status="INVALID", reason="wrong draft geometry")
            if result.lock_digest in self._bindings:
                return result
            parent, report = evidence.parent_report, evidence.report
            if parent is None or report is None:
                return replace(result, status="UNVERIFIED", reason="missing binding reports")
            self._transaction(
                event_id=f"verify-{result.lock_digest}",
                kind="verify",
                data={
                    "target_id": self._draft.origin.target.target_id,
                    "action_inputs": candidate.action.inputs,
                    "parent_gds": str(parent.gds.path),
                    "parent_report": str(parent.report),
                    "parent_command": list(parent.command),
                    "parent_run": run_to_json(parent),
                    "run": run_to_json(report),
                    "command": list(report.command),
                    "verification": verification_to_json(result),
                },
                recorded={"lock_digest": result.lock_digest},
                draft=self._draft,
                accepted=list(self._accepted),
                failures=list(self._failures),
            )
            self._bindings[result.lock_digest] = (candidate, evidence)
            return result

    def _matches_step(self, candidate: Candidate, evidence: EvidenceSet) -> bool:
        draft = self._draft
        if not draft.history or evidence.parent_report is None:
            return False
        current, other = self._steps
        if draft.origin != current.case:
            current, other = other, current
        if draft.origin != current.case:
            return False
        before = evidence.parent_report.gds.layout.objects
        after = candidate.gds.layout.objects
        left, right = current.roles
        if (set(before) != set(current.roles + other.roles) or set(before) != set(after)
                or (before[left], before[right]) != (draft.accepted_parent.left, draft.accepted_parent.right)
                or (after[left], after[right]) != (draft.geometry.left, draft.geometry.right)):
            return False
        if current == self._steps[0]:
            if (after[other.roles[0]], after[other.roles[1]]) != (
                other.case.initial.left, other.case.initial.right
            ):
                return False
        return candidate.action == step_action(current, draft)

    def _matches_draft(self, candidate: Candidate, evidence: EvidenceSet) -> bool:
        """Single-pair verification must describe the actual edited draft."""
        draft = self._draft
        if not draft.history or evidence.parent_report is None:
            return False
        left_role, right_role = draft.origin.target.object_roles
        if left_role == right_role:
            return False
        before = evidence.parent_report.gds.layout.objects
        after = candidate.gds.layout.objects
        if (set(before) != set(after) or left_role not in before or right_role not in before
                or (before[left_role], before[right_role])
                != (draft.accepted_parent.left, draft.accepted_parent.right)
                or (after[left_role], after[right_role])
                != (draft.geometry.left, draft.geometry.right)):
            return False
        return all(
            before[role] == after[role]
            for role in set(before) - {left_role, right_role}
        )

    # -- submission ----------------------------------------------------------

    def _interrupted(
        self, request: SubmitRequest, digest: str, exc: OSError
    ) -> Receipt:
        return Receipt(
            status="INVALID",
            event_id=request.event_id,
            request_digest=digest,
            committed=False,
            parent_digest=self._draft.accepted_digest,
            previous_parent=None,
            candidate_digest=request.verification.candidate_digest,
            revision=request.verification.revision,
            reason=f"commit interrupted: {exc}",
            exploration=self._mode == "exploration",
        )

    def _settle(
        self,
        request: SubmitRequest,
        receipt: Receipt,
        *,
        failure: Failure | None,
        keep_receipt: bool,
    ) -> Receipt:
        """Persist one outcome, then update in-memory settlement state."""
        failures = (
            list(self._failures)
            if failure is None
            else [*self._failures, failure]
        )
        receipts = dict(self._receipts)
        if keep_receipt:
            receipts[request.event_id] = receipt
        try:
            self._transaction(
                event_id=request.event_id,
                kind="submit",
                data=submit_data(request, receipt.request_digest),
                recorded=receipt_to_json(receipt),
                draft=self._draft,
                accepted=list(self._accepted),
                failures=failures,
            )
        except OSError as exc:
            return self._interrupted(request, receipt.request_digest, exc)
        self._failures = failures
        self._receipts = receipts
        return receipt

    def _submit(self, request: SubmitRequest) -> Receipt:
        with self._lock:
            if not isinstance(request.event_id, str) or not request.event_id.strip():
                raise ValueError("event_id must be a nonblank string")
            if type(request.submit) is not bool:
                raise ValueError("submit must be a boolean")
            if request.source not in ("runtime", "program"):
                raise ValueError("unknown submit source")
            _validate_verification(request.verification)
            digest = request_digest(request)
            existing = self._receipts.get(request.event_id)
            binding_digest = None
            if existing is None:
                binding = self._bindings.get(request.verification.lock_digest)
                if binding is not None:
                    matches = (
                        self._matches_step(*binding)
                        if self._steps
                        else self._matches_draft(*binding)
                    )
                    binding_digest = bind(*binding).lock_digest if matches else ""
            outcome = evaluate_submit(
                self._draft, self._policy, self._mode, request, digest, existing,
                accepted_parent=self._accepted[-1] if self._accepted else self._original,
                steps=self._steps, binding_digest=binding_digest,
                event_conflict=self._event_kinds.get(request.event_id, "submit") != "submit",
                require_binding=True,
            )
            receipt = outcome.receipt
            verification = request.verification
            if existing is not None and existing.request_digest == digest:
                return receipt
            if outcome.new_draft is not None and outcome.accepted is not None:
                new_draft = outcome.new_draft
                accepted_so_far = [*self._accepted, outcome.accepted]
                try:
                    self._transaction(
                        event_id=request.event_id,
                        kind="submit",
                        data=submit_data(request, digest),
                        recorded=receipt_to_json(receipt),
                        draft=new_draft,
                        accepted=accepted_so_far,
                        failures=list(self._failures),
                    )
                except OSError as exc:
                    return self._interrupted(request, digest, exc)
                self._draft = new_draft
                if outcome.next_policy is not None:
                    self._policy = outcome.next_policy
                self._bindings.clear()
                self._accepted = accepted_so_far
                self._receipts = {**self._receipts, request.event_id: receipt}
                return receipt
            failure = None
            if outcome.failed:
                failure = Failure(
                    event_id=request.event_id,
                    status=receipt.status,
                    reason=receipt.reason,
                    request_digest=digest,
                    revision=verification.revision,
                    candidate_digest=verification.candidate_digest,
                )
            return self._settle(
                request, receipt, failure=failure, keep_receipt=outcome.keep_receipt
            )


def submit(state: LayoutState, request: SubmitRequest) -> Receipt:
    """Validate and atomically apply one top-level submit request."""
    if not isinstance(state, LayoutState) or not isinstance(request, SubmitRequest):
        raise ValueError("expected LayoutState and SubmitRequest")
    return state._submit(request)
