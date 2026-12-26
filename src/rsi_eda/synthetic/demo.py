"""One fixed-action, open pair trial from a trusted Runtime registration."""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any, TypeVar

from rsi_eda.core.geometry import Interval, Rect, gap
from rsi_eda.gates.g1 import Admission, Scenario, admit_initial
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location, diff
from rsi_eda.gates.pair_checks import Endpoint, HardChecks, inspect_pair
from rsi_eda.gates.target import Marker, Match
from rsi_eda.physical.full_drc import DockerConfig, DrcEvidence, check
from rsi_eda.physical.pair_gds import BoundGds, PairLayout, round_trip
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.binding import (
    ActionRecord, Candidate, EvidenceSet, Verification, bind,
)
from rsi_eda.runtime.budget import (
    Balance, BudgetExhausted, Charge, Event, Ledger, Permit, Resource, reserve,
)
from rsi_eda.runtime.draft import Move, translate
from rsi_eda.synthetic.pair import (
    Budget, Grant, Grid, Pair, PairCase, PairProfile, PairSpec, Task, resolve,
)
from rsi_eda.synthetic.reference import Qualification
from rsi_eda.synthetic.signature import Generation, GridPolicy, SceneRegistry

_T = TypeVar("_T")
_RESOURCES: tuple[Resource, ...] = ("drc", "program", "measure", "api", "preview", "sanity")
_STAGES = ("baseline", "initial", "candidate")


def _encode(value: object) -> object:
    # Read-only PairLayout.objects cannot be deep-copied by asdict.
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (Path, Decimal)):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, frozenset):
        return sorted(value)
    raise TypeError(f"unsupported record: {type(value)}")


def _json(value: object) -> str:
    return json.dumps(value, default=_encode, sort_keys=True, allow_nan=False) + "\n"


@dataclass(frozen=True)
class _Registration:
    registration: str
    attempt_id: int
    acceptance: str
    snapshot: str
    process: Preflight
    catalog: tuple[str, ...]
    grid_policy: GridPolicy
    pair: PairCase
    move: Move
    endpoints: tuple[Endpoint, ...]
    xor_limit_dbu2: int
    docker: DockerConfig | None

    def validate(self) -> None:
        case, env = self.pair, self.process
        profile, approved = case.profile, env.profile
        grid, edit = profile.grid, self.move
        if self.registration not in ("M09", "M09-offline"):
            raise _Rejected("not an M09 registration")
        if (self.acceptance, self.snapshot) != (case.acceptance, case.snapshot):
            raise _Rejected("M09 requires target_strict and empty experience")
        if (case.target.min_count, case.target.max_count) != (1, 1):
            raise _Rejected("M09 requires exactly one target marker")
        if (edit.role not in profile.grant.placements or edit.action != profile.grant.action
                or type(edit.dx) is not int or not 0 < abs(edit.dx) <= profile.max_dx
                or edit.dx % grid.step):
            raise _Rejected("invalid fixed move")
        if type(self.attempt_id) is not int or self.attempt_id < 0:
            raise _Rejected("invalid attempt_id")
        if type(self.xor_limit_dbu2) is not int or self.xor_limit_dbu2 < 0:
            raise _Rejected("invalid XOR limit in DBU squared")
        if any(key.startswith("mismatch.") for key in env.gaps):
            raise _Invalid(f"preflight: {env.gaps}")
        if not env.runnable:
            raise ValueError(f"preflight: {env.gaps}")
        if (approved.top_cell, approved.layer, approved.datatype, approved.spacing_rule,
            approved.grid_dbu, approved.grid_origin_dbu, approved.dbu_nm) != (
                profile.top, profile.layer, profile.datatype, profile.rule,
                grid.step, (grid.origin_x, grid.origin_y), Decimal(grid.dbu_pm) / 1000):
            raise _Invalid("process and pair registration mismatch")
        if bool(env.actual.image_digest) != (self.docker is not None):
            raise ValueError("Docker binding mismatch")
        if (any(not isinstance(name, str) or not name.strip() for name in self.catalog)
                or len(set(self.catalog)) != len(self.catalog)
                or any(name not in self.catalog for name, _, _ in env.actual.spacing_rules)):
            raise ValueError("invalid full rule catalog")
        if not self.endpoints or any(
            point.role not in case.target.object_roles
            or type(point.x) is not int or type(point.y) is not int
            for point in self.endpoints
        ):
            raise ValueError("missing or invalid fixed endpoints")


def _finite_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"non-finite JSON number: {value}")
    return number


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate profile field")
    return data


def parse_pair_json(raw: bytes) -> dict[str, Any]:
    """Decode the entire registration before passing any nested profile on."""
    data = json.loads(raw, object_pairs_hook=_unique, parse_float=_finite_float,
                      parse_constant=_finite_float)
    if not isinstance(data, dict):
        raise ValueError("profile must be an object")
    return data


def _docker(data: dict[str, Any] | None) -> DockerConfig | None:
    if data is None:
        return None
    if (not all(type(data[key]) is int and data[key] > 0 for key in ("cpus", "memory_bytes"))
            or not isinstance(data["platform"], str) or not data["platform"].strip()
            or not Path(data["deck"]).is_absolute() or not Path(data["executable"]).is_absolute()):
        raise ValueError("Docker requires explicit limits, platform and absolute host paths")
    return DockerConfig(deck=Path(data.pop("deck")), **data)


def _resolve_pair(pair: dict[str, Any], task: Task) -> PairCase:
    profile = pair.pop("profile")
    grant = profile.pop("grant")
    if not isinstance(grant["placements"], list) or not isinstance(profile["partitions"], list):
        raise _Rejected("placements and partitions must be arrays")
    grant["placements"] = tuple(grant["placements"])
    profile["partitions"] = tuple(profile["partitions"])
    if profile.pop("allowed_incidental") != []:
        raise _Rejected("M09 requires an empty incidental list")
    profile["allowed_incidental"] = ()
    spec = PairSpec(
        task=task, left=Rect(**pair.pop("left")),
        right=Rect(**pair.pop("right")), window=Rect(**pair.pop("window")),
        interval=Interval(**pair.pop("interval")),
        profile=PairProfile(
            grid=Grid(**profile.pop("grid")), grant=Grant(**grant),
            budget=Budget(**profile.pop("budget")), bounds=Rect(**profile.pop("bounds")),
            **profile,
        ),
        move_role=pair.pop("move_role"), dx=pair.pop("dx"), target_id=pair.pop("target_id"),
        min_count=pair.pop("min_count"), max_count=pair.pop("max_count"),
    )
    if pair:
        raise _Rejected(f"unregistered pair fields: {sorted(pair)}")
    return resolve(spec)


def _load(data: dict[str, Any], task: Task) -> _Registration:
    try:
        case = _resolve_pair(data.pop("pair"), task)
    except ValueError as exc:
        raise _Rejected(str(exc)) from exc
    process = data.pop("process")
    observed = process.pop("observed")
    observed["spacing_rules"] = frozenset(tuple(row) for row in observed["spacing_rules"])
    if not isinstance(process["dbu_nm"], str):
        raise ValueError("dbu_nm requires an exact decimal string")
    process["dbu_nm"] = Decimal(process["dbu_nm"])
    process["grid_origin_dbu"] = tuple(process["grid_origin_dbu"])
    if not isinstance(data["catalog"], list) or not data["catalog"]:
        raise ValueError("missing complete rule catalog")
    if "action" not in data["move"]:
        raise ValueError("missing fixed action")
    return _Registration(
        pair=case, grid_policy=GridPolicy(**data.pop("grid_policy")),
        process=probe(ProcessProfile(observed=ProbeRecord(**observed), **process)),
        catalog=tuple(data.pop("catalog")), move=Move(**data.pop("move")),
        endpoints=tuple(Endpoint(**point) for point in data.pop("endpoints")),
        docker=_docker(data.pop("docker")),
        **data,
    )


@dataclass
class Trial:
    registration: str
    command: list[str]
    profile_sha256: str
    task: Task | None = None
    attempt_id: int | None = None
    elapsed_seconds: float = 0
    generation_cost: int = 0
    g1_reason: str = ""
    g2_reason: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    g1: str = "NOT_RUN"
    g2: str = "NOT_RUN"
    outcome: str = "UNVERIFIED"
    validity: str = "UNVERIFIED"
    invalid_reason: str = ""
    reason: str = ""
    commit: str = "NOT_REQUESTED"
    checks: dict[str, dict[str, object]] = field(default_factory=dict)
    parent_digest: str | None = None
    draft_revision: str | None = None
    marker_keys: tuple[str, ...] = ()
    admission: Admission | None = None
    verification: Verification | None = None
    delta: dict[str, object] | None = None
    hard_checks: HardChecks | None = None
    xor_dbu2: int | None = None
    fees: dict[str, Balance] = field(default_factory=dict)
    charges: tuple[Event, ...] = ()

    def verify_result(self, out: Path) -> None:
        """Check the settled trial and the inputs it binds."""
        self.verify_artifacts(out)
        path = out / "result.json"
        if path.is_symlink() or not path.is_file() or path.read_bytes() != _json(self).encode():
            raise _Invalid(f"result mismatch: {out.name}")

    def verify_artifacts(self, out: Path) -> None:
        """Confirm all material previously bound by this trial is intact."""
        for name, digest in self.artifacts.items():
            path = out / name
            if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                raise _Invalid(f"evidence mismatch: {out.name}/{name}")


def _positions(markers: tuple[Marker, ...]) -> Counter[Location]:
    counts: Counter[Location] = Counter()
    for marker in markers:
        counts[Location(marker.rule, marker.key)] += marker.multiplicity
    return counts


def _rows(counts: Counter[Location]) -> list[dict[str, object]]:
    return [dict(rule=loc.rule, key=loc.key, count=n) for loc, n in counts.items()]


class _Invalid(ValueError):
    """Observed environment or artifact contradicts its registration."""


class _Rejected(Exception):
    """Positive evidence of a contract or geometry violation."""


class _Run:
    def __init__(self, config: _Registration, out: Path, trial: Trial):
        self.config = config
        self.out = out
        self.trial = trial
        self.case = config.pair
        budget = self.case.profile.budget
        self.ledger = Ledger(
            "M09", {"drc": budget.max_drc, "program": 1, "measure": len(_STAGES)},
            seconds=budget.timeout_s,
        )
        self.permits: dict[str, Permit] = {}
        self.runs: dict[str, tuple[BoundGds, DrcEvidence]] = {}
        self.log = bytearray()

    def bind(self, path: Path, digest: str) -> None:
        self.trial.artifacts[str(path.relative_to(self.out))] = digest

    def save(self, path: Path, record: object) -> None:
        raw = _json(record).encode()
        with path.open("xb") as stream:
            stream.write(raw)
        self.bind(path, sha256(raw).hexdigest())

    def verify(self) -> None:
        self.trial.verify_artifacts(self.out)

    def event(self, kind: str, event_id: str, **facts: object) -> None:
        task = self.case.task
        record = dict(
            timestamp=datetime.now(timezone.utc), run_id=task.run_id, batch_id=task.batch_id,
            task_id=task.task_id, revision=task.revision, attempt_id=self.config.attempt_id,
            event_id=event_id, kind=kind, mode="exploration", snapshot=self.case.snapshot,
            acceptance=self.case.acceptance, rule_bundle=self.case.profile.rule_bundle,
            parent_digest=self.trial.parent_digest, draft_revision=self.trial.draft_revision,
            profile_sha256=self.trial.profile_sha256, registration=self.config.registration,
            tool_version=self.config.process.actual.klayout_version, used_experience=[], **facts,
        )
        # Keep our own bytes across external calls. Never append to a substituted file.
        path = self.out / "events.jsonl"
        changed = path.is_symlink() or (
            path.read_bytes() != self.log if path.is_file() else bool(self.log)
        )
        if changed and (path.exists() or path.is_symlink()):
            path.rename(self.out / "damaged-events.jsonl")
        raw = _json(record).encode()
        with path.open("xb" if changed or not self.log else "ab") as stream:
            if changed:
                stream.write(self.log)
            stream.write(raw)
        self.log.extend(raw)
        self.bind(path, sha256(self.log).hexdigest())
        if changed:
            raise _Invalid("evidence mismatch: events.jsonl")

    def permit(self, resource: Resource, name: str) -> Permit:
        task = self.case.task
        request = Charge(resource, task.run_id, task.task_id, task.revision,
                         self.config.attempt_id, name, name, batch_id=task.batch_id)
        return reserve(self.ledger, request)

    def internal(self, resource: Resource, name: str, operation: Callable[[], _T]) -> _T:
        permit = self.permit(resource, name)
        permit.start(lambda _: None)
        try:
            value = operation()
        except BaseException as exc:
            permit.fail(str(exc))
            raise
        permit.complete()
        return value

    def reserve_all(self) -> None:
        for stage in _STAGES:
            self.permits[stage] = self.permit("drc", stage)

    def inspect(self, stage: str, geometry: Pair) -> tuple[BoundGds, tuple[Marker, ...]]:
        folder = self.out / stage
        folder.mkdir()
        profile = self.case.profile
        layout = PairLayout(profile.top, profile.grid.dbu_pm / 1_000_000,
                            profile.layer, profile.datatype,
                            {"left_route": geometry.left, "right_route": geometry.right})
        gds = round_trip(layout, folder / "layout.gds")
        distance = self.internal("measure", f"gap-{stage}",
                                 lambda: gap(geometry.left, geometry.right, self.case.target.interval))
        run = check(gds, self.config.process, folder, permit=self.permits.pop(stage),
                    docker=self.config.docker)
        self.runs[stage] = (gds, run)
        return gds, self.archive(stage, run, distance)

    def archive(self, stage: str, run: DrcEvidence, distance: int) -> tuple[Marker, ...]:
        """Preserve M04 originals, then check scope before exposing a count to the gates."""
        folder, gds = self.out / stage, run.gds
        self.bind(gds.path, gds.sha256)
        self.save(folder / "binding.json", run)
        reason = run.reason
        if run.markers is not None and sorted(run.categories) != sorted(self.config.catalog):
            reason = "incomplete or unexpected full catalog"
        summary: dict[str, object] = dict(
            verification_id=run.verification_id, gds_sha256=gds.sha256,
            report_sha256=run.report_sha256,
            count=None if reason or run.markers is None else sum(m.multiplicity for m in run.markers),
            gap_dbu=distance,
            status="UNVERIFIED" if reason else run.status, reason=reason, command=run.command,
            elapsed_seconds=run.elapsed_seconds,
        )
        self.trial.checks[stage] = summary
        self.event("check", stage, stage=stage, **summary)
        if run.markers is None or not run.report_sha256 or not run.env.actual.deck_sha256:
            if "mismatch" in run.reason or "changed while parsing" in run.reason:
                raise _Invalid(run.reason)
            raise ValueError(run.reason or "incomplete check binding")
        self.bind(run.directory / "input.gds", gds.sha256)
        self.bind(run.directory / "deck.lydrc", run.env.actual.deck_sha256)
        self.bind(run.report, run.report_sha256)
        report = folder / "report.lyrdb"
        with report.open("xb") as stream:
            stream.write(run.report.read_bytes())
        self.bind(report, run.report_sha256)
        self.verify()
        if reason:
            raise ValueError(reason)
        return tuple(Marker(key=m.key, rule=m.rule, layer=m.layer, datatype=m.datatype,
                            role_pairs=m.role_pairs, bounds=m.bounds, projection=m.projection,
                            multiplicity=m.multiplicity) for m in run.markers)

    def record_generation(self, generation: Generation) -> None:
        self.trial.generation_cost = generation.generation_cost
        self.event("generation", "generation", status=generation.status, record=generation)

    def execute(
        self, registry: SceneRegistry, before_action: Callable[[Trial, Scenario], Qualification] | None,
    ) -> None:
        case, trial = self.case, self.trial
        self.config.validate()
        try:
            generation = registry.screen(
                case, self.config.grid_policy, attempt_id=self.config.attempt_id,
                event_id="generation", generation_cost=1, on_unique=lambda _: self.reserve_all(),
            )
        except BudgetExhausted:
            # M19 already recorded this generation before invoking the callback.
            self.record_generation(registry.records[-1])
            raise
        self.record_generation(generation)
        if generation.status == "REJECTED":
            raise _Rejected("duplicate")
        _, baseline = self.inspect("baseline", case.baseline)
        if baseline:
            raise _Rejected("dirty_baseline")
        # M02 and M19 need the proposed geometry. Only now materialize it.
        self.save(self.out / "case.json", case)
        initial_gds, initial = self.inspect("initial", case.initial)
        original = inspect_pair(case, initial_gds.layout, endpoints=self.config.endpoints)
        trial.parent_digest = original.parent_digest
        if original.status != "PASSED":
            raise ValueError(f"initial reachability: {original.reachability.details}")
        scenario = Scenario(
            targets=(case.target,),
            grant=case.profile.grant,
            max_dx=case.profile.max_dx,
            fixed_roles=case.fixed_roles,
            bounds=case.profile.bounds,
            solvability=case.solvability,
        )
        admission = admit_initial(scenario, self.runs["initial"][1])
        if admission.status == "UNVERIFIED":
            raise ValueError(admission.reason)
        if admission.status != "ADMITTED":
            raise _Rejected(admission.reason)
        marker_key = admission.goals[0].marker_keys[0]
        trial.admission = admission
        trial.marker_keys = (marker_key,)
        if before_action is not None:
            decision = before_action(trial, scenario)
            self.event("gate", "qualification", status=decision.status, actor_view=decision.actor_view)
            if decision.status == "REJECTED":
                raise _Rejected(decision.reason)
            if decision.status == "INVALID":
                raise _Invalid(decision.reason)
            if (decision.status != "ADMITTED" or not decision.solvable or decision.verdict is None
                    or not decision.verdict.advance or not decision.verdict.task_complete):
                raise ValueError(f"reference qualification failed: {decision.reason}")
            self.verify()
        trial.g1 = "ADMITTED"
        trial.g1_reason = "unique_target"
        match = Match(case.target.target_id, (marker_key,))
        self.event("gate", "g1", status=trial.g1, target=match, reason=trial.g1_reason)
        self.repair(initial, Location(case.target.rule, marker_key))

    def repair(self, initial: tuple[Marker, ...], target: Location) -> None:
        case, trial = self.case, self.trial
        try:
            draft = self.internal("program", "action", lambda: translate(case, self.config.move))
        except ValueError as exc:
            raise _Rejected(str(exc)) from exc
        if draft.parent_digest != trial.parent_digest:
            raise _Invalid("draft parent mismatch")
        trial.draft_revision = draft.revision
        self.event("action", "action", move=draft.edit, source="profile.json", draft=draft)
        candidate_gds, candidate = self.inspect("candidate", draft.geometry)
        layout = candidate_gds.layout
        delta = diff(_positions(initial), _positions(candidate))
        trial.delta = dict(removed=_rows(delta.removed), added=_rows(delta.added),
                           retained=_rows(delta.retained), by_rule=delta.by_rule)
        hard = inspect_pair(case, layout, endpoints=self.config.endpoints)
        trial.hard_checks = hard
        # Only one rigid horizontal shift. Disjoint positions cap XOR at twice the area.
        before, after = case.initial.right, layout.objects["right_route"]
        width = min(abs(after.x0 - before.x0), before.x1 - before.x0)
        trial.xor_dbu2 = 2 * width * (before.y1 - before.y0)
        if hard.parent_digest != trial.parent_digest:
            raise ValueError("missing or unbound hard checks")
        initial_gds, initial_run = self.runs["initial"]
        candidate_run = self.runs["candidate"][1]
        action = ActionRecord(
            parent_digest=trial.parent_digest,
            revision=draft.revision,
            inputs=json.dumps(
                {"role": draft.edit.role, "action": draft.edit.action, "dx": draft.edit.dx},
                sort_keys=True,
            ),
        )
        locked = Candidate(
            parent_digest=trial.parent_digest,
            revision=draft.revision,
            action=action,
            gds=candidate_gds,
        )
        evidence = EvidenceSet(
            parent_digest=trial.parent_digest,
            parent_gds_sha256=initial_gds.sha256,
            parent_report=initial_run,
            report=candidate_run,
            hard_checks=hard,
            catalog=self.config.catalog,
        )
        verification = bind(locked, evidence)
        if verification.status == "UNVERIFIED":
            raise ValueError(verification.reason)
        if verification.status == "INVALID":
            raise _Invalid(verification.reason)
        trial.verification = verification
        if trial.xor_dbu2 > self.config.xor_limit_dbu2:
            raise _Rejected("xor_limit")
        verdict = judge(verification, Policy("target_strict", targets=(target,)))
        if verdict.decision == "UNVERIFIED":
            raise ValueError(verdict.reason)
        if verdict.decision == "INVALID":
            raise _Invalid(verdict.reason)
        if verdict.decision != "ADVANCE":
            raise _Rejected(verdict.reason)
        trial.g2 = "PASSED"
        trial.outcome = "REPAIRED"
        trial.g2_reason = trial.reason = verdict.reason
        self.event("gate", "g2", status=trial.g2, reason=trial.reason)


def _settle(run: _Run | None, trial: Trial, out: Path, start: float) -> None:
    """Keep completed charges and release only permits not handed off to M04."""
    if run:
        for permit in run.permits.values():
            permit.cancel(trial.reason)
    if trial.outcome in ("REPAIRED", "REJECTED"):
        trial.validity = "VALID"
    trial.elapsed_seconds = monotonic() - start
    if run:
        trial.fees = {r: run.ledger.balance(r) for r in _RESOURCES}
        trial.charges = run.ledger.events
        run.event("settlement", "settlement", fees=trial.fees, charges=trial.charges,
                  elapsed_seconds=trial.elapsed_seconds, outcome=trial.outcome, commit=trial.commit,
                  validity=trial.validity, invalid_reason=trial.invalid_reason)
    else:
        task = trial.task
        (out / "events.jsonl").write_text(_json(dict(
            timestamp=datetime.now(timezone.utc), event_id="configuration", kind="stop",
            run_id=task.run_id if task else None, task_id=task.task_id if task else None,
            revision=task.revision if task else None, attempt_id=trial.attempt_id,
            profile_sha256=trial.profile_sha256, reason=trial.reason, outcome=trial.outcome,
        )))
    with (out / "result.json").open("x") as stream:
        stream.write(_json(trial))


def run_pair(
    spec: Path, out: Path, *, registry: SceneRegistry | None = None,
    before_action: Callable[[Trial, Scenario], Qualification] | None = None,
) -> Trial:
    """Read a trusted single-task profile. Pass the same registry for one stream."""
    start = monotonic()
    out = out.absolute()
    out.mkdir(mode=0o700)
    command = [sys.executable, "-m", "rsi_eda.synthetic.demo",
               "--profile", str(spec.absolute()), "--out", str(out)]
    trial = Trial("unknown", command, "", fees={r: Balance(0) for r in _RESOURCES})
    run = None
    try:
        raw = spec.read_bytes()
        (out / "profile.json").write_bytes(raw)
        trial.profile_sha256 = sha256(raw).hexdigest()
        try:
            data = parse_pair_json(raw)
            trial.registration = data["registration"]
            trial.task = Task(**data["pair"].pop("task"))
            trial.attempt_id = data["attempt_id"]
            config = _load(data, trial.task)
        except (TypeError, KeyError, AttributeError, InvalidOperation) as exc:
            raise ValueError(f"incomplete profile: {exc}") from exc
        run = _Run(config, out, trial)
        run.bind(out / "profile.json", trial.profile_sha256)
        run.execute(registry or SceneRegistry(), before_action)
    except BaseException as exc:
        # M04 settles even on interruption. Persist that ledger before re-raising.
        trial.outcome = "REJECTED" if isinstance(exc, _Rejected) else "UNVERIFIED"
        trial.reason = str(exc) or type(exc).__name__
        if isinstance(exc, _Invalid):
            trial.validity = "INVALID"
            trial.invalid_reason = trial.reason
        if trial.g1 == "ADMITTED":
            trial.g2 = trial.outcome
            trial.g2_reason = trial.reason
        else:
            trial.g1 = trial.outcome
            trial.g1_reason = trial.reason
        if run:
            run.event("stop", "stop", status=trial.outcome, reason=trial.reason)
        if not isinstance(exc, (_Rejected, ValueError, BudgetExhausted, OSError,
                                OverflowError, RuntimeError)):
            raise
    finally:
        _settle(run, trial, out, start)
    return trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_pair(args.profile, args.out)
    print(_json(result), end="")
    sys.exit(0 if result.outcome == "REPAIRED" else 1)
