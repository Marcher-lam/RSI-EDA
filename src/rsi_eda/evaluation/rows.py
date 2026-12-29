"""Reconstruct one evaluation attempt from its sealed repair, reports and score."""
from __future__ import annotations

import json
import re
from hashlib import sha256
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from math import isfinite
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any

from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.dispatch import Attempt
from rsi_eda.evaluation.manifest import FrozenPlan, checked_path
from rsi_eda.evaluation.native_rsi_eda import file_digest
from rsi_eda.gates.locations import Location, RuleCounts, diff
from rsi_eda.core.geometry import Rect
from rsi_eda.repair.initial import Assignment, TaskTarget, classify_task


@dataclass(frozen=True)
class Evidence:
    original: Path
    parser: Path
    key: Callable[[dict[str, object]], str]


@dataclass(frozen=True)
class Step:
    event: str
    parent: str
    gds: str
    verification: str
    report: str
    count: int


@dataclass(frozen=True)
class Rule:
    rule: str
    removed: int
    added: int
    retained: int
    remaining: int


@dataclass(frozen=True)
class Reference:
    path: Path
    sha256: str


@dataclass(frozen=True)
class ResultRow:
    attempt: Attempt
    evidence: Evidence | None
    experiment_id: str
    manifest_digest: str
    system: str
    arm: str
    block: str
    input_digest: str
    repeat: int
    seed: int
    budget_mode: str
    memory_view_digest: str
    policy: str
    pair_id: str
    service: str | None
    technical_attempt: int
    cost: Resources | None
    validity: str
    stop_reason: str
    task_result: str
    accepted_steps: tuple[Step, ...] | None = None
    initial_count: int | None = None
    removed_locations: int | None = None
    added_locations: int | None = None
    retained: int | None = None
    final_count: int | None = None
    net: int | None = None
    last_step: int | None = None
    by_rule: tuple[Rule, ...] | None = None
    successful_targets: int | None = None
    partial: bool | None = None
    cleared: bool | None = None
    final_gds_digest: str | None = None
    runtime_seconds: float | None = None
    model_calls: int | None = None
    replays: int | None = None
    scoring: str = "unverified"
    score_ref: Reference | None = None
    score: float | None = None

    @property
    def api_calls(self) -> int | None:
        return self.cost.api if self.cost else None

    @property
    def attempts(self) -> int | None:
        return self.cost.attempts if self.cost else None

    @property
    def previews(self) -> int | None:
        return self.cost.preview if self.cost else None

    @property
    def drc_charged(self) -> int | None:
        return self.cost.drc if self.cost else None

    @property
    def drc_completed(self) -> int | None:
        return self.cost.drc_completed if self.cost else None

    @property
    def sanity_calls(self) -> int | None:
        return self.cost.sanity if self.cost else None

    def payload(self) -> bytes:
        row = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name not in ("attempt", "evidence")}
        for key in ("api_calls", "attempts", "previews", "drc_charged", "drc_completed", "sanity_calls"):
            row[key] = getattr(self, key)
        row.update(drc_started=self.cost.drc_started if self.cost else None,
                   measurements=self.cost.measure if self.cost else None)
        row.update(session=self.attempt.scope.session, archive=str(self.attempt.archive))
        return json.dumps(row, sort_keys=True, allow_nan=False,
                          default=lambda v: str(v) if isinstance(v, Path) else asdict(v)).encode()

    def verify(self, plan: FrozenPlan) -> None:
        if build_row(plan, self.attempt, self.evidence).payload() != self.payload():
            raise ValueError("row no longer matches the raw attempt")


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(items)) != len(items):
        raise ValueError("ambiguous JSON record")
    return dict(items)


def _read(path: Path) -> dict[str, Any]:
    record = json.loads(checked_path(path).read_bytes(), object_pairs_hook=_unique)
    if not isinstance(record, dict):
        raise ValueError("missing object record")
    return record


def _check_key(row: ResultRow, evidence: Evidence) -> None:
    # Only inspect the installed function. Never import or execute a script from a row.
    scope = row.attempt.scope
    parser = checked_path(evidence.parser)
    files = _read(scope.root / "rsi-eda-handoff.json")["files"]
    digest = scope.frozen.profile.physical.parser
    if (files.get(str(parser)) != digest or files.get(str(evidence.original)) != scope.data.report
            or file_digest(evidence.original) != scope.data.report):
        raise ValueError("unregistered parser or report")
    source = parser.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError("changed parser source")
    key = evidence.key
    name = "_violation_dedupe_key"
    if (not isinstance(key, FunctionType) or key.__name__ != name
            or key.__globals__.get(name) is not key or key.__globals__.get("__file__") != str(parser)
            or key.__code__.co_filename != str(parser) or key.__closure__
            or key.__defaults__ or key.__kwdefaults__):
        raise ValueError("unregistered position key")
    module = compile(source, str(parser), "exec", dont_inherit=True)
    versions = [c for c in module.co_consts if isinstance(c, CodeType) and c.co_name == name]
    if versions != [key.__code__]:
        raise ValueError("wrong position implementation")


def _official(path: Path, key: Callable[[dict[str, object]], str]
              ) -> tuple[tuple[str, ...], Counter[Location]]:
    report = _read(path)
    if report.get("rules") == {} and report.get("total_violations") == 0:
        return (), Counter()
    if not isinstance(report["rules"], dict) or not report["rules"]:
        raise ValueError("missing rule coverage")
    positions: Counter[Location] = Counter()
    for rule, info in report["rules"].items():
        items = info["violations"]
        count = info["violation_count"]
        if (not rule.strip() or type(count) is not int or not isinstance(items, list)
                or count != len(items)):
            raise ValueError("wrong rule count")
        for violation in items:
            if not isinstance(violation, dict):
                raise ValueError("invalid marker")
            positions[Location(rule, key(violation))] += 1
    _compare(report, {"total_violations": positions.total(), "violation_count": positions.total()})
    return tuple(sorted(report["rules"])), positions


def _compare(data: dict[str, Any], expected: dict[str, object]) -> None:
    for name, value in expected.items():
        if name in data and (type(data[name]) is not type(value) or data[name] != value):
            raise ValueError("contradictory evidence: " + name)


def _positions(items: list[list[Any]]) -> Counter[Location]:
    result: Counter[Location] = Counter()
    for rule, key, n, *_ in items:
        if type(n) is not int or n < 1:
            raise ValueError("invalid position multiplicity")
        result[Location(rule, key)] += n
    return result


@dataclass(frozen=True)
class _Image:
    sha256: str


@dataclass(frozen=True)
class _Marker:
    rule: str
    key: str
    multiplicity: int
    bounds: Rect | None
    layer: int | None
    datatype: int | None


@dataclass(frozen=True)
class _Start:
    verification_id: str
    report_sha256: str
    status: str
    reason: str
    markers: tuple[_Marker, ...]


def _targets(trace: dict[str, Any], final: Counter[Location]) -> int:
    data = trace["start"]
    markers = tuple(_Marker(r, k, n, Rect(*box) if box is not None else None, layer, dtype)
                    for r, k, n, box, layer, dtype in data["markers"])
    report = _Start(data["verification_id"], data["report"], data["status"], data["reason"], markers)
    assignment = trace["binding"]["assignment"]
    targets = tuple(TaskTarget(name, rule, Rect(*box) if box is not None else None, count)
                    for name, rule, box, count in assignment["targets"])
    if (len({t.target_id for t in targets}) != len(targets)
            or any(not t.target_id.strip() or not t.rule.strip()
                   or type(t.count) is not int or t.count < 1 for t in targets)):
        raise ValueError("invalid or duplicate target")
    start = classify_task(_Image(data["parent"]), report, Assignment(
        experience="empty", strategy=assignment["strategy"], targets=targets))
    if start.status not in ("READY", "NO_REPAIR") or start.status != trace["task"]["status"]:
        raise ValueError("unresolved initial targets")
    return sum(all(not final[p] for p in t.locations) for t in start.targets)


def _lineage(row: ResultRow, trace: dict[str, Any], original: Counter[Location],
             final: Counter[Location]) -> tuple[Step, ...]:
    scope, run = row.attempt.scope, row.attempt.run
    if not run or not run.delivery:
        raise ValueError("missing final candidate")
    case = scope.output / row.block
    history = json.loads(checked_path(case / "accepted.json").read_bytes())
    start = trace["start"]
    initial = _read(case / "initial.json")
    parent = scope.data.baseline
    if (initial["status"] != "VERIFIED" or start["parent"] != parent
            or initial["verification_id"] != start["verification_id"]
            or initial["report_sha256"] != start["report"]
            or original != _positions(initial["positions"])
            or original != _positions(start["markers"])):
        raise ValueError("official original and verified start differ")
    events = trace["events"]
    checks = {e["round"]: e for e in events if e["kind"] == "check"}
    accepted = [e for e in events if e["kind"] == "accept"]
    steps: list[Step] = []
    images = {parent, scope.data.gds}
    previous = original
    verification = initial["verification_id"]
    report = initial["report_sha256"]
    ids = {verification}
    assignment = trace["binding"]["assignment"]
    strategy = assignment.get("strategy") if isinstance(assignment, dict) else None
    for event, item, read in zip(run.accepted, history, accepted, strict=True):
        check = checks[read["round"]]
        proof = check["evidence"]
        current = _positions(item["positions"])
        progress = (sum(diff(previous, current).removed.values()) > 0
                    if strategy == "repair_progress" else current < previous)
        if (not event.strip() or not item["verification"].strip() or item["verification"] in ids
                or not re.fullmatch("[a-f0-9]{64}", item["gds"]) or item["gds"] in images
                or not re.fullmatch("[a-f0-9]{64}", item["report"])
                or (item["parent"], check["parent"], proof["parent_digest"]) != (parent,) * 3
                or check["decision"] != "ADVANCE" or proof["hard_status"] != "PASSED"
                or item["gds"] != read["parent"] or item["report"] != read["report"]
                or item["verification"] != read["verification_id"]
                or previous != _positions(proof["parent_facts"])
                or current != _positions(proof["candidate_facts"])
                or current != _positions(read["markers"]) or not progress):
            raise ValueError("unbound candidate or invalid block progress")
        verification, report = item["verification"], item["report"]
        steps.append(Step(event, parent, item["gds"], verification, report, current.total()))
        parent, previous = item["gds"], current
        images.add(parent)
        ids.add(verification)
    handoff = _read(case / "handoff.json")
    result = trace["result"]
    if (len(set(run.accepted)) != len(steps) or len(steps) != result["accepted"]
            or len(steps) > result["formal_checks"] or parent != run.delivery.gds
            or parent != result["parent"] or report != result["report"]
            or handoff["event_id"] != (steps[-1].event if steps else None)
            or handoff["verification_id"] != verification or handoff["baseline"] != (not steps)
            or handoff["final_gds_sha256"] != parent or handoff["final_drc_sha256"] != run.delivery.report
            or steps and handoff["parent_digest"] != steps[-1].parent
            or not steps and initial["official_digest"] != run.delivery.report or final != previous):
        raise ValueError("unverified final position or candidate reference")
    return tuple(steps)


def _physical(row: ResultRow, evidence: Evidence) -> ResultRow:
    attempt = row.attempt
    scope, run = attempt.scope, attempt.run
    if not run or not run.delivery:
        raise ValueError("missing repair delivery")
    delivery = run.delivery
    root = scope.output
    case = root / row.block
    trace = _read(case / "repair/repair-record.json")
    _check_key(row, evidence)
    catalog, original = _official(evidence.original, evidence.key)
    last_catalog, final = _official(root / "final.drc.json", evidence.key)
    # The official processed report lists only rules with at least one
    # violation, so a repaired rule disappears from it and a newly violated
    # rule appears; the report rule universe is the union of both.
    delta = diff(original, final)
    steps = _lineage(row, trace, original, final)
    parent = steps[-2].count if len(steps) > 1 else original.total()
    targets = _targets(trace, final)
    counts = dict.fromkeys(sorted(set(catalog) | set(last_catalog)),
                           RuleCounts(0, 0, 0))
    counts.update(delta.by_rule)
    rules = tuple(Rule(name, v.removed, v.added, v.retained, v.added + v.retained)
                  for name, v in counts.items())
    return replace(row, initial_count=original.total(), final_count=final.total(),
                   net=original.total() - final.total(), accepted_steps=steps,
                   last_step=parent - final.total() if steps else None, by_rule=rules,
                   removed_locations=delta.removed.total(), retained=delta.retained.total(),
                   added_locations=delta.added.total(), successful_targets=targets,
                   partial=bool(steps and final), cleared=bool(steps and not final),
                   model_calls=trace["cost"]["model_calls"], replays=trace["cost"]["replays"],
                   final_gds_digest=delivery.gds, runtime_seconds=delivery.verify(scope))


def _scored(row: ResultRow, evidence: Evidence) -> ResultRow:
    scope, run = row.attempt.scope, row.attempt.run
    if not run or not run.delivery:
        raise ValueError("missing score")
    delivery = run.delivery
    root = scope.output
    proof = _read(root / "score/score_audit.json")
    handoff = _read(root / row.block / "handoff.json")
    ref = Reference(delivery.score_ref, delivery.score)
    source = dict(path=str(ref.path), sha256=ref.sha256)
    inputs = dict(original_drc=scope.data.report, new_drc=delivery.report,
                  agent_meta=delivery.meta, score_script=scope.frozen.profile.physical.scorer)
    args = ["--original-drc", str(evidence.original), "--new-drc", str(root / "final.drc.json"),
            "--agent-meta", str(root / "agent_meta.json"), "--output", str(ref.path)]
    if (proof["status"] != "SCORED" or proof["exit_code"] != 0 or proof["inputs"] != inputs
            or proof["command"][2:] != args or proof["score_ref"] != source
            or proof["official_score_path"] != str(ref.path)
            or proof["official_score_sha256"] != ref.sha256):
        raise ValueError("inconsistent score input or reference")
    for path in (root / "result.json", root / "score/result.json"):
        result = _read(path)
        if result["run_valid"] is not True or result["score_ref"] != source:
            raise ValueError("unbound score result")
    raw = _read(ref.path)
    score = raw.get("score")
    if score is None or type(score) not in (float, int) or not isfinite(score):
        raise ValueError("missing finite official score")
    # The official scorer counts removed/new violations per rule (count drops
    # against the original report), not by shifted location key.
    rule_rows = row.by_rule or ()
    removed_rules = sum(max(0, item.removed - item.added) for item in rule_rows)
    new_rules = sum(max(0, item.added - item.removed) for item in rule_rows)
    _compare(raw, dict(original_violations=row.initial_count, final_violations=row.final_count,
                       removed_violations=removed_rules, new_violations=new_rules,
                       successful_targets=row.successful_targets, final_gds_digest=delivery.gds,
                       final_gds_sha256=delivery.gds, final_drc_sha256=delivery.report,
                       verification_id=handoff["verification_id"], event_id=handoff["event_id"],
                       score_ref=source, block=row.block, input_digest=row.input_digest))
    row.attempt.verify()
    return replace(row, score_ref=ref, score=score, scoring="scored", validity="valid")


def build_row(plan: FrozenPlan, run: Attempt, evidence: Evidence | None) -> ResultRow:
    scope = run.scope
    pair = scope.pair
    if plan != scope.frozen:
        raise ValueError("foreign manifest")
    row = ResultRow(run, evidence, plan.plan.experiment, plan.ref.digest, scope.arm.system,
                    scope.arm.arm, pair.block, pair.input_digest, pair.repeat, pair.seed,
                    plan.plan.allocation.mode, scope.memory.view_digest, scope.arm.policy,
                    pair.pair_id, run.run.service if run.run else None, scope.technical_attempt,
                    run.cost, "invalid", run.reason, run.status)
    try:
        if checked_path(run.pin).read_bytes() != sha256(run.payload()).hexdigest().encode():
            return replace(row, cost=None, stop_reason="unregistered attempt data")
    except (OSError, ValueError, TypeError):
        return replace(row, cost=None, stop_reason="missing attempt receipt")
    try:
        run.verify()
        if run.status in ("invalid", "infrastructure"):
            return row
        if not evidence:
            raise ValueError("missing evidence")
        row = _physical(row, evidence)
        return _scored(row, evidence)
    except Exception as exc:
        return replace(row, stop_reason=str(exc) or type(exc).__name__)
