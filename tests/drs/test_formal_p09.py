"""Formal P09 old/new binding retrieval, isolation, rescore and Learn/G3 offline."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest

from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import FormalVerdict
from rsi_eda.drs.formal_run import (
    close_formal,
    replay_formal,
    restore_formal,
    run_formal_drs,
)
from rsi_eda.drs.formal_runtime import FormalStageResult
from rsi_eda.drs.formal_settlement import FormalLearn, settle_formal
from rsi_eda.drs.formal_source import registration_digest
from rsi_eda.drs.formal_validation import (
    FixedFormalRetrieval,
    FormalIndependentCase,
    FormalP09Anchor,
    FormalP09Plan,
    FormalRetrievalQuery,
    FormalScope,
    FormalSnapshotPin,
    IndependentCase,
    IndependentRow,
    MemoryFormalRetrieval,
    RescoreRequest,
    RescoreResult,
    check_formal_independent,
    check_independent,
    formal_p09_anchor,
    formal_scope,
)
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import SealedSource
from rsi_eda.memory.evidence import EvidenceArchive
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import Observation
from rsi_eda.memory.snapshot import SnapshotRef
from .test_formal_p99 import (
    _ARTIFACTS,
    _SeededFormal,
    _booking,
    _seeded_formal,
    _validation,
)

EVIDENCE = "e" * 64


@dataclass(frozen=True)
class P09World:
    seeded: _SeededFormal
    result: Any
    old_binding: Binding
    new_binding: Binding
    query: FormalRetrievalQuery
    scope: FormalScope
    reg_digest: str
    source_memory: Path
    private_memory: Path
    anchor: FormalP09Anchor


def _p09_world(root: Path) -> P09World:
    root.mkdir(parents=True, exist_ok=True)
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    source_memory = Path(str(world.prefix.prefix.state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    reg_digest = registration_digest(world.registration)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=world.freeze, learn=world.learn,
        validation=_validation(reg_digest), published=("evt-1",))
    assert result.published and result.receipt is not None
    private_memory = world.output / "memory"
    new_pointer = read_pointer(ObjectStore(private_memory))
    registry = world.learn.policy.registry
    old_pin = FormalSnapshotPin(
        source_memory, old_pointer.commit_id, old_pointer.snapshot_id,
        old_pointer.sha256, registry)
    new_pin = FormalSnapshotPin(
        private_memory, new_pointer.commit_id, new_pointer.snapshot_id,
        new_pointer.sha256, registry)
    query = FormalRetrievalQuery(old_pin, new_pin)
    scope = formal_scope(world.claim, world.design)
    state = world.prefix.prefix.state
    anchor = formal_p09_anchor(
        world.claim, world.design, old_store_root=source_memory,
        old_commit_id=str(state["commit"]),
        old_snapshot_id=str(state["snapshot"]["snapshot_id"]),
        old_snapshot_sha256=str(state["snapshot"]["sha256"]),
        frozen_evidence=EVIDENCE)
    old_binding, new_binding = MemoryFormalRetrieval().bind(query)
    assert old_binding.status == "LOADED" and new_binding.status == "LOADED"
    return P09World(world, result, old_binding, new_binding, query, scope,
                    reg_digest, source_memory, private_memory, anchor)


def _anchor_for(world: _SeededFormal, *, evidence: str = EVIDENCE
                ) -> FormalP09Anchor:
    state = world.prefix.prefix.state
    return formal_p09_anchor(
        world.claim, world.design,
        old_store_root=Path(str(state["memory"])),
        old_commit_id=str(state["commit"]),
        old_snapshot_id=str(state["snapshot"]["snapshot_id"]),
        old_snapshot_sha256=str(state["snapshot"]["sha256"]),
        frozen_evidence=evidence)


def _case(name: str, margin: int | None, retain: bool, *,
          registration: str, family: str | None = None,
          required: tuple[str, ...] = ("margin",),
          observations: tuple[str, ...] = ("margin",),
          aliases: tuple[str, ...] = (),
          near: tuple[str, ...] = (),
          material_id: str | None = None,
          source: SealedSource | None = None,
          evidence: str = EVIDENCE) -> FormalIndependentCase:
    parent = canonical_digest(("case-parent", name))
    report = canonical_digest(("case-report", name))
    target = Target(parent, report, 1, "target", (0, 10), "SPACE")
    values: dict[str, int] = {} if margin is None else {"margin": margin}
    facts = LocalFacts(
        revision=1, parent_digest=parent, report_digest=report,
        rule_bundle="controlled", rule_id="SPACE", dbu=1000,
        registered_dbu={"controlled": 1000}, compatible_bundles=frozenset(),
        source_permitted=True, physical_relation="spacing", topology="via",
        target_net="b", contributors=(), protected=False,
        remote_protected=False, placements_modifiable=True, values=values)
    seal = source if source is not None else SealedSource(
        f"seal-{name}", "acceptance", "acceptance", True, reserved=True)
    return FormalIndependentCase(
        name=name, retain=retain,
        family=family if family is not None else f"fam-{name}",
        target=target, facts=facts, source=seal, registration=registration,
        evidence_digest=evidence, required_observations=required,
        observations=observations, aliases=aliases, near_duplicates=near,
        material_id=(material_id if material_id is not None
                     else canonical_digest(("material", name))),
        artifact_digest=canonical_digest(("artifact", name)))


def _plan(world: P09World, cases: tuple[FormalIndependentCase, ...], *,
          retrieval: Any = None, rescorer: Any = None,
          evidence: str = EVIDENCE, touched_identities: tuple[str, ...] = (),
          permits: tuple[Any, ...] = ()) -> FormalP09Plan:
    return FormalP09Plan(
        scope=world.scope, query=world.query,
        retrieval=retrieval if retrieval is not None
        else MemoryFormalRetrieval(),
        cases=cases, frozen_evidence=evidence,
        touched_identities=touched_identities, permits=tuple(permits),
        rescorer=rescorer)


def _check(world: P09World, plan: FormalP09Plan, *,
           published: tuple[str, ...] = ("evt-1",),
           touched_families: tuple[str, ...] = ("devfam",),
           frozen_digest: str | None = None, rescore: Any = None,
           anchor: FormalP09Anchor | None = None,
           claim: Any = None, design: Any = None) -> Any:
    return check_formal_independent(
        plan, registration_digest=world.reg_digest,
        frozen_digest=(world.reg_digest if frozen_digest is None
                       else frozen_digest),
        published=published, touched_families=touched_families, rescore=rescore,
        anchor=world.anchor if anchor is None else anchor,
        claim=world.seeded.claim if claim is None else claim,
        design=world.seeded.design if design is None else design)


def _synthetic_query_bindings(world: _SeededFormal
                              ) -> tuple[FormalRetrievalQuery, FixedFormalRetrieval]:
    source_memory = Path(str(world.prefix.prefix.state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    request = BindingRequest(
        "repair", world.learn.policy.registry,
        snapshot_ref=SnapshotRef(old_pointer.snapshot_id, old_pointer.sha256),
        expected_commit=old_pointer.commit_id)
    old_binding = bind(request, ObjectStore(source_memory), None)
    assert old_binding.status == "LOADED"
    scope = formal_scope(world.claim, world.design)
    old_entry = next(
        entry for entry in old_binding.entries
        if entry.experience_id == scope.experience_id
        and entry.revision == scope.old_revision)
    new_entry = replace(
        old_entry, revision=scope.new_revision,
        previous_revision=scope.old_revision,
        match=replace(old_entry.match,
                      required_observations=scope.new_observations))
    new_commit = canonical_digest(("formal-p09-new-commit",
                                   old_pointer.commit_id, scope.new_revision))
    new_snapshot_id = canonical_digest(("formal-p09-new-snapshot",
                                        old_pointer.sha256, scope.new_revision))
    new_snapshot_sha = canonical_digest(("formal-p09-new-sha", new_snapshot_id))
    new_binding = Binding(
        "repair", new_commit, new_snapshot_id, new_snapshot_sha, None, None,
        "rank-v1", (new_entry,), "LOADED", "")
    old_commit = old_binding.commit_id or ""
    old_snapshot_id = old_binding.snapshot_id or ""
    old_snapshot_sha = old_binding.snapshot_sha256 or ""
    assert old_commit and old_snapshot_id and old_snapshot_sha
    old_pin = FormalSnapshotPin(
        source_memory, old_commit, old_snapshot_id, old_snapshot_sha,
        world.learn.policy.registry)
    new_pin = FormalSnapshotPin(
        source_memory, new_commit, new_snapshot_id, new_snapshot_sha,
        world.learn.policy.registry)
    return (FormalRetrievalQuery(old_pin, new_pin),
            FixedFormalRetrieval(old_binding, new_binding))


def test_formal_p09_real_retrieval_old_new_hits_and_exclusions(
        tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    plan = _plan(world, (hold, excluded))
    check = _check(world, plan)
    assert check.passed and check.rescore == "not_applicable"
    assert check.rescore_audit == ""
    assert [row.keep for row in check.rows] == [True, False]
    assert [row.hit for row in check.rows] == [True, True]
    assert [row.excluded for row in check.rows] == [False, True]
    assert all(row.reason == "" for row in check.rows)
    fixed = FixedFormalRetrieval(world.old_binding, world.new_binding)
    plan_fixed = _plan(world, (hold, excluded), retrieval=fixed)
    check_fixed = _check(world, plan_fixed)
    assert check_fixed.passed and fixed.queries == [world.query]
    wrong_pin = replace(world.query.new, commit_id="0" * 64)
    check_wrong = _check(world, replace(plan, query=FormalRetrievalQuery(
        world.query.old, wrong_pin)))
    assert not check_wrong.passed
    assert all(row.reason == "scope not reproduced" for row in check_wrong.rows)
    changed = replace(
        world.new_binding,
        entries=tuple(
            replace(entry, guidance=replace(entry.guidance, claim="unrelated"))
            if entry.revision == world.scope.new_revision else entry
            for entry in world.new_binding.entries))
    altered = _plan(world, (hold, excluded),
                    retrieval=FixedFormalRetrieval(world.old_binding, changed))
    altered_check = _check(world, altered)
    assert not altered_check.passed
    assert all(row.reason == "scope not reproduced"
               for row in altered_check.rows)


def test_formal_p09_isolation_alias_and_near_duplicate(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    touched = _check(world, _plan(
        world, (replace(hold, family="devfam"), excluded)))
    assert not touched.passed and touched.rows[0].reason == "not independent"
    alias = _check(world, _plan(
        world, (replace(hold, aliases=("devfam",)), excluded)))
    assert not alias.passed and alias.rows[0].reason == "not independent"
    shared_family = _check(world, _plan(
        world, (hold, replace(excluded, family="fam-hold"))))
    assert not shared_family.passed
    assert shared_family.rows[1].reason == "not independent"
    shared_alias = _check(world, _plan(
        world, (hold, replace(excluded, aliases=("fam-hold",)))))
    assert not shared_alias.passed
    assert shared_alias.rows[1].reason == "not independent"
    near = "near-duplicate-material"
    touched_near = _check(world, _plan(
        world, (replace(hold, near_duplicates=(near,)), excluded),
        touched_identities=(near,)))
    assert not touched_near.passed
    assert touched_near.rows[0].reason == "not independent"
    shared_material = _check(world, _plan(
        world, (hold, replace(excluded, material_id=hold.material_id))))
    assert not shared_material.passed
    assert shared_material.rows[1].reason == "not independent"
    shared_near = _check(world, _plan(
        world, (replace(hold, near_duplicates=("dup-id",)),
                replace(excluded, near_duplicates=("dup-id",)))))
    assert not shared_near.passed
    assert shared_near.rows[1].reason == "not independent"
    bad_source = SealedSource("seal-bad", "drs", "development", True)
    bad = _check(world, _plan(
        world, (replace(hold, source=bad_source), excluded)))
    assert not bad.passed and bad.rows[0].reason == "not independent"
    development_split = SealedSource(
        "seal-dev", "acceptance", "development", True, reserved=True)
    dev_check = _check(world, _plan(
        world, (replace(hold, source=development_split), excluded)))
    assert not dev_check.passed and dev_check.rows[0].reason == "not independent"
    duplicate_name = _check(world, _plan(world, (hold, replace(excluded, name="hold"))))
    assert not duplicate_name.passed
    assert "duplicate or empty case name" in duplicate_name.rows[1].reason
    missing_family = _check(world, _plan(
        world, (replace(hold, family=""), excluded)))
    assert not missing_family.passed and missing_family.rows[0].reason == "missing family"
    shared_target = replace(excluded, target=replace(
        excluded.target, parent_digest=hold.target.parent_digest))
    check = _check(world, _plan(world, (hold, shared_target)))
    assert not check.passed and check.rows[1].reason == "not independent"
    shared_facts = replace(excluded, facts=replace(
        excluded.facts, report_digest=hold.facts.report_digest))
    check = _check(world, _plan(world, (hold, shared_facts)))
    assert not check.passed and check.rows[1].reason == "not independent"
    shared_seal = replace(excluded, source=SealedSource(
        "seal-hold", "acceptance", "acceptance", True, reserved=True))
    check = _check(world, _plan(world, (hold, shared_seal)))
    assert not check.passed and check.rows[1].reason == "not independent"


def test_formal_p09_observations_registration_evidence_and_publication(
        tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    missing_obs = _case("hold", 7, True, registration=world.reg_digest,
                        observations=())
    check = _check(world, _plan(world, (missing_obs, excluded)))
    assert not check.passed and check.rows[0].reason == "observations incomplete"
    missing_value = _case("hold", None, True, registration=world.reg_digest)
    check = _check(world, _plan(world, (missing_value, excluded)))
    assert not check.passed and check.rows[0].reason == "observations incomplete"
    wrong_reg = _case("hold", 7, True, registration="c" * 64)
    check = _check(world, _plan(world, (wrong_reg, excluded)))
    assert not check.passed and check.rows[0].reason == "case registration mismatch"
    check = _check(world, _plan(world, (hold, excluded)), frozen_digest="b" * 64)
    assert not check.passed
    assert all(row.reason == "registration digest changed" for row in check.rows)
    wrong_evidence = _case("hold", 7, True, registration=world.reg_digest,
                           evidence="f" * 64)
    check = _check(world, _plan(world, (wrong_evidence, excluded)))
    assert not check.passed and check.rows[0].reason == "case evidence mismatch"
    check = _check(world, _plan(world, (hold, excluded), evidence=""))
    assert not check.passed
    assert all(row.reason == "missing frozen evidence digest" for row in check.rows)
    for published in (("evt-1", "evt-1"), ("evt-1", "evt-2")):
        check = _check(world, _plan(world, (hold, excluded)), published=published)
        assert not check.passed
        assert all(row.reason == "duplicate publication" for row in check.rows)
    only_retain = _check(world, _plan(world, (hold,)))
    assert not only_retain.passed


class RecordingScorer:
    def __init__(self, result: object) -> None:
        self.result = result
        self.requests: list[RescoreRequest] = []

    def score(self, request: RescoreRequest) -> RescoreResult:
        self.requests.append(request)
        if isinstance(self.result, BaseException):
            raise self.result
        return cast(RescoreResult, self.result)


def test_formal_p09_rescore_interface_and_failures(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    scorer = RecordingScorer(RescoreResult("ok", "0.875", "a" * 64))
    check = _check(world, _plan(world, (hold, excluded), rescorer=scorer))
    assert check.passed and check.rescore == "0.875"
    assert check.rescore_audit == "a" * 64
    assert len(scorer.requests) == 1
    request = scorer.requests[0]
    assert len(request.rows) == 2
    assert request.old_commit == world.query.old.commit_id
    assert request.new_commit == world.query.new.commit_id
    assert request.registration_digest == world.reg_digest
    assert request.frozen_digest == world.reg_digest
    assert request.evidence_digest == EVIDENCE
    assert request.cases == (
        ("hold", canonical_digest(("artifact", "hold"))),
        ("excluded", canonical_digest(("artifact", "excluded"))))
    for status in ("failed", "conflict", "missing"):
        scorer_bad = RecordingScorer(
            RescoreResult(status, score="", audit_digest="b" * 64,
                          reason="score unavailable"))
        bad = _check(world, _plan(world, (hold, excluded),
                                  rescorer=scorer_bad))
        assert not bad.passed
        assert bad.rescore.startswith(f"error: rescore {status}:")
        assert bad.rescore_audit == "b" * 64
    error_scorer = RecordingScorer(RuntimeError("score down"))
    failed = _check(world, _plan(world, (hold, excluded),
                                 rescorer=error_scorer))
    assert not failed.passed
    assert "RuntimeError: score down" in failed.rescore
    assert failed.rescore_audit == ""
    invalid = RecordingScorer(object())
    bad = _check(world, _plan(world, (hold, excluded), rescorer=invalid))
    assert not bad.passed and "invalid rescore result" in bad.rescore
    for result in (RescoreResult("ok", "", "a" * 64),
                   RescoreResult("ok", "0.9", "")):
        bad = _check(world, _plan(world, (hold, excluded),
                                  rescorer=RecordingScorer(result)))
        assert not bad.passed and "invalid rescore result" in bad.rescore
    for value in ("0.75", "", None, 0.75,
                  RescoreResult("ok", "0.9", "short"),
                  RescoreResult(cast(Any, "bogus"), "0.9", "a" * 64),
                  RescoreResult("ok", "0.9", "a" * 64, cast(Any, None))):
        bad = _check(world, _plan(world, (hold, excluded),
                                  rescorer=RecordingScorer(value)))
        assert not bad.passed and "invalid rescore result" in bad.rescore
    interrupt = RecordingScorer(KeyboardInterrupt("stop"))
    with pytest.raises(KeyboardInterrupt):
        _check(world, _plan(world, (hold, excluded), rescorer=interrupt))
    override = _check(world, _plan(world, (hold, excluded), rescorer=scorer),
                      rescore=lambda rows: f"override:{len(rows)}")
    assert override.passed and override.rescore == "override:2"
    legacy_cases = (
        IndependentCase("hold", True, True, True, False, True, True,
                        family="fam-hold", registration=world.reg_digest,
                        evidence=EVIDENCE),
        IndependentCase("excluded", False, True, False, True, True, True,
                        family="fam-excluded", registration=world.reg_digest,
                        evidence=EVIDENCE))

    def legacy(rows: tuple[IndependentRow, ...]) -> str:
        return f"legacy:{len(rows)}"

    def malformed(rows: tuple[IndependentRow, ...]) -> Any:
        return 42

    accepted = check_independent(
        legacy_cases, registration_digest=world.reg_digest,
        frozen_digest=world.reg_digest, published=("evt-1",),
        rescore=legacy, evidence_digest=EVIDENCE, require_evidence=True)
    assert accepted.passed and accepted.rescore == "legacy:2"
    rejected = check_independent(
        legacy_cases, registration_digest=world.reg_digest,
        frozen_digest=world.reg_digest, published=("evt-1",),
        rescore=malformed, evidence_digest=EVIDENCE, require_evidence=True)
    assert not rejected.passed and "invalid rescore result" in rejected.rescore


def test_formal_p09_plan_anchor_scope_pin_and_evidence(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    fixed = FixedFormalRetrieval(world.old_binding, world.new_binding)
    base = _plan(world, (hold, excluded), retrieval=fixed)
    wrong_scope = replace(world.scope, experience_id="exp-999999",
                          claim="unrelated proposition text for probe")
    bad_scope = _check(world, replace(base, scope=wrong_scope))
    assert not bad_scope.passed and fixed.queries == []
    assert all(row.reason == "P09 scope mismatch" for row in bad_scope.rows)
    wide_scope = replace(world.scope, new_observations=(
        Observation("margin", "gte", 1, "dbu"),
        Observation("margin", "lte", 9, "dbu")))
    bad_wide = _check(world, replace(base, scope=wide_scope))
    assert not bad_wide.passed and fixed.queries == []
    assert all("scope is not a narrowing" in row.reason
               for row in bad_wide.rows)
    non_adjacent = replace(world.scope,
                           new_revision=world.scope.old_revision + 2)
    bad_adjacent = _check(world, replace(base, scope=non_adjacent))
    assert not bad_adjacent.passed and fixed.queries == []
    assert all("scope revisions must be adjacent" in row.reason
               for row in bad_adjacent.rows)
    claim_other = replace(world.seeded.claim, experience_id="exp-other")
    anchor_other = formal_p09_anchor(
        claim_other, world.seeded.design, old_store_root=world.source_memory,
        old_commit_id=world.query.old.commit_id,
        old_snapshot_id=world.query.old.snapshot_id,
        old_snapshot_sha256=world.query.old.snapshot_sha256,
        frozen_evidence=EVIDENCE)
    bad_anchor = _check(world, base, anchor=anchor_other)
    assert not bad_anchor.passed and fixed.queries == []
    assert all("anchor scope mismatch" in row.reason
               for row in bad_anchor.rows)
    for pin, needle in (
        (replace(world.query.old, commit_id="1" * 64),
         "P09 old snapshot mismatch"),
        (replace(world.query.old, snapshot_id="snap-other"),
         "P09 old snapshot mismatch"),
        (replace(world.query.old, snapshot_sha256="2" * 64),
         "P09 old snapshot mismatch"),
        (replace(world.query.old, store_root=tmp_path / "other-memory"),
         "P09 old snapshot store mismatch"),
    ):
        bad_pin = _check(world, replace(
            base, query=FormalRetrievalQuery(pin, world.query.new)))
        assert not bad_pin.passed and fixed.queries == []
        assert all(row.reason == needle for row in bad_pin.rows)
    bad_evidence = _check(world, replace(base, frozen_evidence="f" * 64))
    assert not bad_evidence.passed and fixed.queries == []
    assert all(row.reason == "P09 evidence mismatch"
               for row in bad_evidence.rows)
    anchor_ev = _anchor_for(world.seeded, evidence="f" * 64)
    bad_anchor_ev = _check(world, base, anchor=anchor_ev)
    assert not bad_anchor_ev.passed and fixed.queries == []
    assert all(row.reason == "P09 evidence mismatch"
               for row in bad_anchor_ev.rows)
    repair_view = replace(world.query.old, view_id="view-1",
                          view_sha256="a" * 64)
    bad_view = _check(world, replace(
        base, query=FormalRetrievalQuery(repair_view, world.query.new)))
    assert not bad_view.passed and fixed.queries == []
    assert all("repair snapshot pin must not carry a view" in row.reason
               for row in bad_view.rows)
    accept_no_view = replace(world.query.old, mode="acceptance")
    bad_accept = _check(world, replace(
        base, query=FormalRetrievalQuery(accept_no_view, world.query.new)))
    assert not bad_accept.passed and fixed.queries == []
    assert all("acceptance/evaluation snapshot pin needs view pins" in row.reason
               for row in bad_accept.rows)
    accept_pin = replace(world.query.old, mode="acceptance",
                         view_id="view-1", view_sha256="a" * 64)
    bad_mode = _check(world, replace(
        base, query=FormalRetrievalQuery(accept_pin, world.query.new)))
    assert not bad_mode.passed
    assert all(row.reason == "scope not reproduced" for row in bad_mode.rows)
    bogus_pin = replace(world.query.old, mode=cast(Any, "bogus"))
    fresh = FixedFormalRetrieval(world.old_binding, world.new_binding)
    bad_enum = _check(world, replace(
        base, query=FormalRetrievalQuery(bogus_pin, world.query.new),
        retrieval=fresh))
    assert not bad_enum.passed and fresh.queries == []
    assert all("invalid snapshot pin mode" in row.reason
               for row in bad_enum.rows)
    bad_registry = replace(world.query.old, registry=cast(Any, object()))
    fresh_reg = FixedFormalRetrieval(world.old_binding, world.new_binding)
    bad_reg = _check(world, replace(
        base, query=FormalRetrievalQuery(bad_registry, world.query.new),
        retrieval=fresh_reg))
    assert not bad_reg.passed and fresh_reg.queries == []
    assert all("invalid snapshot pin registry" in row.reason
               for row in bad_reg.rows)
    no_anchor = check_formal_independent(
        base, registration_digest=world.reg_digest,
        frozen_digest=world.reg_digest, published=("evt-1",),
        touched_families=("devfam",), claim=world.seeded.claim,
        design=world.seeded.design)
    assert not no_anchor.passed
    assert all(row.reason == "missing formal P09 anchor"
               for row in no_anchor.rows)
    no_claim = check_formal_independent(
        base, registration_digest=world.reg_digest,
        frozen_digest=world.reg_digest, published=("evt-1",),
        touched_families=("devfam",), anchor=world.anchor)
    assert not no_claim.passed
    assert all(row.reason == "claim and design are required"
               for row in no_claim.rows)


def test_formal_p09_malformed_plan_and_cases_fail_closed(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    base = _plan(world, (hold, excluded))
    for bad_case, needle in (
        (replace(hold, name=cast(Any, None)), "invalid independent case name"),
        (replace(hold, aliases=cast(Any, None)),
         "invalid independent case aliases"),
        (replace(hold, near_duplicates=cast(Any, None)),
         "invalid independent case near duplicates"),
        (replace(hold, target=cast(Any, None)), "invalid independent case target"),
        (replace(hold, facts=cast(Any, None)), "invalid independent case facts"),
        (replace(hold, source=cast(Any, None)), "invalid independent case source"),
        (replace(hold, required_observations=cast(Any, None)),
         "invalid independent case required observations"),
    ):
        check = _check(world, replace(base, cases=(bad_case, excluded)))
        assert not check.passed
        assert check.rows
        assert all(needle in row.reason for row in check.rows)
    for plan_bad, needle in (
        (replace(base, query=cast(Any, None)), "invalid P09 query"),
        (replace(base, scope=cast(Any, None)), "invalid P09 scope"),
        (replace(base, cases=cast(Any, None)), "invalid P09 cases"),
        (replace(base, touched_identities=cast(Any, None)),
         "invalid P09 touched identities"),
        (replace(base, permits=cast(Any, None)), "invalid P09 permits"),
        (replace(base, rescorer=cast(Any, object())), "invalid P09 rescorer"),
        (replace(base, retrieval=cast(Any, object())), "invalid P09 retrieval"),
        (replace(base, cases=(cast(Any, None), hold)),
         "invalid independent case"),
    ):
        check = _check(world, plan_bad)
        assert not check.passed
        if plan_bad.cases:
            assert check.rows
            assert all(needle in row.reason for row in check.rows)
    bad_query = FormalRetrievalQuery(cast(Any, object()), world.query.new)
    check = _check(world, replace(base, query=bad_query))
    assert not check.passed and check.rows
    assert all("invalid old snapshot pin" in row.reason for row in check.rows)
    with pytest.raises(ValueError, match="invalid formal P09 plan"):
        check_formal_independent(
            cast(Any, object()), registration_digest=world.reg_digest,
            frozen_digest=world.reg_digest, published=("evt-1",),
            anchor=world.anchor, claim=world.seeded.claim,
            design=world.seeded.design)


class _RaisingRetrieval(MemoryFormalRetrieval):
    def bind(self, query: FormalRetrievalQuery) -> tuple[Binding, Binding]:
        raise RuntimeError("bind down")


def test_formal_p09_retrieval_exceptions_fail_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    bind_bad = _check(world, _plan(world, (hold, excluded),
                                   retrieval=_RaisingRetrieval()))
    assert not bind_bad.passed and bind_bad.rows
    assert all(row.reason == "retrieval failed: RuntimeError: bind down"
               for row in bind_bad.rows)
    import rsi_eda.drs.formal_validation as formal_validation
    from rsi_eda.drs.validation import retrieval_scope as original_scope

    def boom(old: Binding, new: Binding, target: Target, facts: LocalFacts, *,
             experience_id: str, old_revision: int, new_revision: int,
             claim: str, retain: bool, budget: int = 1) -> Any:
        if target.parent_digest == hold.target.parent_digest:
            raise RuntimeError("match boom")
        return original_scope(old, new, target, facts,
                              experience_id=experience_id,
                              old_revision=old_revision,
                              new_revision=new_revision,
                              claim=claim, retain=retain, budget=budget)

    monkeypatch.setattr(formal_validation, "retrieval_scope", boom)
    check = _check(world, _plan(world, (hold, excluded)))
    assert not check.passed
    assert check.rows[0].reason == "retrieval failed: RuntimeError: match boom"
    assert check.rows[1].reason == ""


def test_formal_p09_retrieval_failure_seals_and_replays(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _seeded_formal(tmp_path / "world",
                           outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    plan = _run_plan(world)

    def bind_down(self: MemoryFormalRetrieval,
                  query: FormalRetrievalQuery) -> tuple[Binding, Binding]:
        raise RuntimeError("bind down")

    monkeypatch.setattr(MemoryFormalRetrieval, "bind", bind_down)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=replace(world.freeze, p09_evidence=EVIDENCE),
        learn=world.learn, p09=plan, published=("evt-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.check is not None
    assert not result.check.passed
    assert result.pending == "independent validation failed or missing"
    assert (world.output / "memory").exists()
    assert len(result.p09_plan_digest) == 64
    close_formal(world.output, world.prefix)
    anchor_path = world.output / "anchor.json"
    restored = restore_formal(anchor_path, world.prefix)
    assert restored.p09_plan_digest == result.p09_plan_digest
    assert replay_formal(anchor_path, world.prefix).ok


def test_formal_p09_run_rejects_unanchored_plan_before_runtime(
        tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path / "world",
                           outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    source = ObjectStore(Path(str(world.prefix.prefix.state["memory"])))
    before = read_pointer(source)
    plan = _run_plan(world)
    freeze = replace(world.freeze, p09_evidence=EVIDENCE)
    bad_props = (
        replace(plan, scope=replace(
            plan.scope, experience_id="exp-999999",
            claim="unrelated proposition text for probe")),
        replace(plan, query=FormalRetrievalQuery(
            replace(plan.query.old, commit_id="1" * 64), plan.query.new)),
        replace(plan, query=FormalRetrievalQuery(
            replace(plan.query.old, store_root=tmp_path / "other-memory"),
            plan.query.new)),
        replace(plan, query=FormalRetrievalQuery(
            replace(plan.query.old, snapshot_id="snap-other"),
            plan.query.new)),
        replace(plan, query=FormalRetrievalQuery(
            replace(plan.query.old, snapshot_sha256="2" * 64),
            plan.query.new)),
        replace(plan, frozen_evidence="f" * 64),
    )
    for bad in bad_props:
        with pytest.raises(ValueError, match="formal P09 plan mismatch"):
            run_formal_drs(
                world.prefix, world.registration, world.design, world.booking,
                world.manifest, world.policy, world.runtime, FormalLedger(10),
                world.output, freeze=freeze, learn=world.learn, p09=bad,
                published=("evt-1",))
        assert world.runtime.calls == []
        assert not world.output.exists()
        assert read_pointer(source) == before
    for bad_freeze, pattern in (
        (replace(world.freeze, p09_evidence=""), "formal P09 anchor"),
        (replace(world.freeze, p09_evidence="f" * 64),
         "formal P09 plan mismatch"),
    ):
        with pytest.raises(ValueError, match=pattern):
            run_formal_drs(
                world.prefix, world.registration, world.design, world.booking,
                world.manifest, world.policy, world.runtime, FormalLedger(10),
                world.output, freeze=bad_freeze, learn=world.learn, p09=plan,
                published=("evt-1",))
        assert world.runtime.calls == []
        assert not world.output.exists()
        assert read_pointer(source) == before


def _run_plan(world: _SeededFormal, *, rescorer: Any = None
              ) -> FormalP09Plan:
    state = world.prefix.prefix.state
    source_memory = Path(str(state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    old_pin = FormalSnapshotPin(
        source_memory, old_pointer.commit_id, old_pointer.snapshot_id,
        old_pointer.sha256, world.learn.policy.registry)
    new_pin = FormalSnapshotPin(
        (world.output / "memory").resolve(), "", "", "",
        world.learn.policy.registry)
    query = FormalRetrievalQuery(old_pin, new_pin)
    reg_digest = registration_digest(world.registration)
    cases = (
        _case("hold", 7, True, registration=reg_digest),
        _case("excluded", 4, False, registration=reg_digest),
    )
    return FormalP09Plan(
        scope=formal_scope(world.claim, world.design), query=query,
        retrieval=MemoryFormalRetrieval(), cases=cases,
        frozen_evidence=EVIDENCE, rescorer=rescorer, post_publish=True)


def test_formal_p09_run_integration_refuted_supported_and_failures(
        tmp_path: Path) -> None:
    root = tmp_path / "refuted"
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    scorer = RecordingScorer(RescoreResult("ok", "0.9", "c" * 64))
    plan = _run_plan(world, rescorer=scorer)
    freeze = replace(world.freeze, p09_evidence=EVIDENCE)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=freeze, learn=world.learn, p09=plan,
        published=("evt-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.pending == ""
    assert result.check is not None and result.check.passed
    assert result.check.rescore == "0.9" and result.check.rescore_audit == "c" * 64
    assert result.hits == ("hold",) and result.excluded == ("excluded",)
    assert result.supported_policy == ""
    assert len(result.p09_plan_digest) == 64
    row = json.loads(result.index.read_bytes())
    assert row["learn"]["published"] is True
    assert row["learn"]["replay"]["ok"] is True
    assert row["supported_policy"] == ""
    assert row["p09"]["plan_digest"] == result.p09_plan_digest
    assert row["p09"]["evidence"] == EVIDENCE
    assert row["check"]["plan_digest"] == result.p09_plan_digest
    assert row["check"]["evidence_digest"] == EVIDENCE
    state = world.prefix.prefix.state
    assert (Path(row["p09"]["query"]["old"]["store_root"]).resolve()
            == Path(str(state["memory"])).resolve())
    close_formal(world.output, world.prefix)
    anchor_path = world.output / "anchor.json"
    restored = restore_formal(anchor_path, world.prefix)
    assert restored.p09_plan_digest == result.p09_plan_digest
    replay = replay_formal(anchor_path, world.prefix)
    assert replay.ok and "p09" in replay.checked
    original_index = result.index.read_bytes()
    original_anchor = anchor_path.read_bytes()
    node = json.loads(original_index)
    node["p09"]["evidence"] = "f" * 64
    result.index.write_bytes(json.dumps(
        node, sort_keys=True, separators=(",", ":")).encode())
    anchor_node = json.loads(original_anchor)
    anchor_node["index_sha"] = sha256(result.index.read_bytes()).hexdigest()
    anchor_path.write_bytes(json.dumps(
        anchor_node, sort_keys=True, separators=(",", ":")).encode())
    tampered = replay_formal(anchor_path, world.prefix)
    assert not tampered.ok and "P09 evidence digest mismatch" in tampered.detail
    with pytest.raises(ValueError, match="P09 evidence digest mismatch"):
        restore_formal(anchor_path, world.prefix)
    result.index.write_bytes(original_index)
    anchor_path.write_bytes(original_anchor)
    assert replay_formal(anchor_path, world.prefix).ok
    fail_root = tmp_path / "refuted-fail"
    world_fail = _seeded_formal(fail_root, outcomes=("violation", "violation"),
                                g2s=("ADVANCE", "REJECTED"))
    plan_fail = _run_plan(world_fail)
    plan_fail = replace(plan_fail, cases=(
        _case("hold", 7, True,
              registration=registration_digest(world_fail.registration)),))
    failed = run_formal_drs(
        world_fail.prefix, world_fail.registration, world_fail.design,
        world_fail.booking, world_fail.manifest, world_fail.policy,
        world_fail.runtime, FormalLedger(10), world_fail.output,
        freeze=replace(world_fail.freeze, p09_evidence=EVIDENCE),
        learn=world_fail.learn, p09=plan_fail, published=("evt-1",))
    assert failed.refuted == 1 and failed.receipt is not None
    assert failed.published is True
    assert failed.pending == "independent validation failed or missing"
    assert failed.check is not None and not failed.check.passed
    assert (world_fail.output / "memory").exists()
    support_root = tmp_path / "supported"
    world_sup = _seeded_formal(support_root, outcomes=("violation", "clean"),
                               g2s=("ADVANCE", "ADVANCE"))
    plan_sup = _run_plan(world_sup)
    supported = run_formal_drs(
        world_sup.prefix, world_sup.registration, world_sup.design,
        world_sup.booking, world_sup.manifest, world_sup.policy,
        world_sup.runtime, FormalLedger(10), world_sup.output,
        freeze=replace(world_sup.freeze, p09_evidence=EVIDENCE),
        learn=world_sup.learn, p09=plan_sup)
    assert supported.supported == 1 and supported.receipt is None
    assert supported.published is False
    assert supported.supported_policy == "no_widen_no_append"
    assert not (world_sup.output / "memory").exists()
    row_sup = json.loads(supported.index.read_bytes())
    assert row_sup["supported_policy"] == "no_widen_no_append"
    assert row_sup["learn"] is None
    append_root = tmp_path / "append"
    world_append = _seeded_formal(append_root,
                                  outcomes=("violation", "clean"),
                                  g2s=("ADVANCE", "ADVANCE"))
    with pytest.raises(ValueError, match="SUPPORTED evidence append"):
        run_formal_drs(
            world_append.prefix, world_append.registration, world_append.design,
            world_append.booking, world_append.manifest, world_append.policy,
            world_append.runtime, FormalLedger(10), world_append.output,
            freeze=world_append.freeze, learn=world_append.learn,
            append_supported=True)
    assert world_append.runtime.calls == []
    assert not world_append.output.exists()
    conflict_root = tmp_path / "conflict"
    world_conflict = _seeded_formal(conflict_root,
                                    outcomes=("violation", "violation"),
                                    g2s=("ADVANCE", "REJECTED"))
    with pytest.raises(ValueError, match="choose either formal P09"):
        run_formal_drs(
            world_conflict.prefix, world_conflict.registration,
            world_conflict.design, world_conflict.booking,
            world_conflict.manifest, world_conflict.policy,
            world_conflict.runtime, FormalLedger(10), world_conflict.output,
            freeze=world_conflict.freeze,
            validation=_validation(registration_digest(
                world_conflict.registration)),
            p09=_run_plan(world_conflict))
    assert world_conflict.runtime.calls == []



def _legacy_run_plan(world: _SeededFormal) -> FormalP09Plan:
    query, retrieval = _synthetic_query_bindings(world)
    reg_digest = registration_digest(world.registration)
    cases = (
        _case("hold", 7, True, registration=reg_digest),
        _case("excluded", 4, False, registration=reg_digest),
    )
    return FormalP09Plan(
        scope=formal_scope(world.claim, world.design), query=query,
        retrieval=retrieval, cases=cases, frozen_evidence=EVIDENCE)


def test_formal_p09_pre_publish_default_plan_keeps_validation_gate(
        tmp_path: Path) -> None:
    root = tmp_path / "legacy-pass"
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    plan = _legacy_run_plan(world)
    assert plan.post_publish is False
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=replace(world.freeze, p09_evidence=EVIDENCE),
        learn=world.learn, p09=plan, published=("evt-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.pending == ""
    assert result.check is not None and result.check.passed
    row = json.loads(result.index.read_bytes())
    assert row["p09"]["post_publish"] is False
    close_formal(world.output, world.prefix)
    assert replay_formal(world.output / "anchor.json", world.prefix).ok
    fail_root = tmp_path / "legacy-fail"
    world_fail = _seeded_formal(fail_root, outcomes=("violation", "violation"),
                                g2s=("ADVANCE", "REJECTED"))
    plan_fail = replace(
        _legacy_run_plan(world_fail),
        cases=(_case("hold", 7, True,
                     registration=registration_digest(
                         world_fail.registration)),))
    failed = run_formal_drs(
        world_fail.prefix, world_fail.registration, world_fail.design,
        world_fail.booking, world_fail.manifest, world_fail.policy,
        world_fail.runtime, FormalLedger(10), world_fail.output,
        freeze=replace(world_fail.freeze, p09_evidence=EVIDENCE),
        learn=world_fail.learn, p09=plan_fail, published=("evt-1",))
    assert failed.refuted == 1 and failed.published is False
    assert failed.receipt is None
    assert failed.pending == "independent validation failed or missing"
    assert failed.check is not None and not failed.check.passed
    assert not (world_fail.output / "memory").exists()


def test_formal_p09_post_publish_wrong_store_and_retrieval_rejected_early(
        tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path / "probe", outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    base = _run_plan(world)
    source = ObjectStore(Path(str(world.prefix.prefix.state["memory"])))
    before = read_pointer(source)
    freeze = replace(world.freeze, p09_evidence=EVIDENCE)
    wrong_store = replace(base, query=FormalRetrievalQuery(
        base.query.old,
        replace(base.query.new,
                store_root=(tmp_path / "other-memory").resolve())))
    ledger = FormalLedger(10)
    with pytest.raises(ValueError, match="new store must be output memory"):
        run_formal_drs(
            world.prefix, world.registration, world.design, world.booking,
            world.manifest, world.policy, world.runtime, ledger, world.output,
            freeze=freeze, learn=world.learn, p09=wrong_store,
            published=("evt-1",))
    assert world.runtime.calls == [] and ledger.spent == 0 and ledger.held == 0
    assert not world.output.exists() and read_pointer(source) == before
    _, fixed = _synthetic_query_bindings(world)
    bad_retrieval = replace(base, retrieval=fixed)
    ledger2 = FormalLedger(10)
    with pytest.raises(ValueError, match="requires memory retrieval"):
        run_formal_drs(
            world.prefix, world.registration, world.design, world.booking,
            world.manifest, world.policy, world.runtime, ledger2, world.output,
            freeze=freeze, learn=world.learn, p09=bad_retrieval,
            published=("evt-1",))
    assert world.runtime.calls == [] and ledger2.spent == 0 and ledger2.held == 0
    assert not world.output.exists()

    class Forged(MemoryFormalRetrieval):
        def bind(self, query: FormalRetrievalQuery) -> tuple[Binding, Binding]:
            return fixed.bind(query)

    forged = replace(base, retrieval=Forged())
    ledger3 = FormalLedger(10)
    with pytest.raises(ValueError, match="requires memory retrieval"):
        run_formal_drs(
            world.prefix, world.registration, world.design, world.booking,
            world.manifest, world.policy, world.runtime, ledger3, world.output,
            freeze=freeze, learn=world.learn, p09=forged,
            published=("evt-1",))
    assert world.runtime.calls == [] and ledger3.spent == 0 and ledger3.held == 0
    assert not world.output.exists()

def _stages() -> tuple[tuple[FormalStageResult, FormalStageResult],
                       tuple[FormalStageResult, FormalStageResult]]:
    return (
        (FormalStageResult("C", "initial", "ADMITTED", "r", "g"),
         FormalStageResult("C", "final", "REPORTED", "r2", "g2",
                           hard_status="PASSED")),
        (FormalStageResult("T", "initial", "ADMITTED", "r3", "g3"),
         FormalStageResult("T", "final", "REPORTED", "r4", "g4",
                           hard_status="PASSED")),
    )


def test_formal_settlement_audit_protocol_and_policy_edges(
        tmp_path: Path) -> None:
    world_root = tmp_path / "world"
    p09 = _p09_world(world_root)
    assert p09.result.published and p09.result.receipt is not None
    row = json.loads(p09.result.index.read_bytes())
    audit_relative = row["learn"]["audit"]
    assert isinstance(audit_relative, str) and audit_relative.startswith(
        "audit/formal-drs/")
    audit_path = p09.private_memory / audit_relative
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_bytes())
    assert isinstance(audit, list) and len(audit) == 8
    protocol = audit[3]
    assert isinstance(protocol, dict) and len(protocol["arms"]) == 2
    assert {arm["arm"] for arm in protocol["arms"]} == {
        "control", "experimental"}
    assert audit[4]["status"] == "REFUTED"
    settlement_record = (
        p09.private_memory / "audit" / "settlements"
        / f"{p09.result.receipt.event_id}.json")
    assert settlement_record.is_file()
    record = json.loads(settlement_record.read_bytes())
    assert record["format_version"] == 1
    assert record["sealed_task"]["origin"] == "drs"
    assert record["sealed_task"]["split"] == "development"
    assert record["proposal"]["operation"] == "refine"
    assert record["proposal"]["claims"][0]["kind"] == "counterexample"
    assert record["g3"]["outcome"] == "publish"
    assert record["g3"]["publishable"] is True
    assert record["g3"]["verdicts"][0]["status"] == "verified_counterexample"
    assert isinstance(record["protocol_digest"], str)
    assert record["revision"]["revision"] == 2
    world = _seeded_formal(tmp_path / "edges",
                           outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    source_denied = replace(world.claim, origin="acceptance")
    denied = settle_formal(
        world.prefix, source_denied, world.design, world.booking, "plan",
        FormalVerdict("REFUTED"), _stages(), world.learn,
        tmp_path / "out-denied", world.freeze, world.manifest)
    assert denied.receipt is None and not denied.published
    assert "learn source not permitted" in denied.pending
    add_claim = replace(world.claim, opening_revision=None, experience_id=None)
    add = settle_formal(
        world.prefix, add_claim, world.design, world.booking, "plan",
        FormalVerdict("REFUTED"), _stages(), world.learn,
        tmp_path / "out-add", world.freeze, world.manifest)
    assert add.receipt is None and "add path" in add.pending
    with pytest.raises(ValueError, match="formal learn archive differs"):
        settle_formal(
            world.prefix, world.claim, world.design, world.booking, "plan",
            FormalVerdict("REFUTED"), _stages(),
            FormalLearn(EvidenceArchive(tmp_path / "other-archive"),
                        world.learn.policy, world.learn.refs,
                        world.learn.revision),
            tmp_path / "out-archive", world.freeze, world.manifest)
    bad_design = replace(world.design, scope=replace(
        world.design.scope, hi=9))
    with pytest.raises(ValueError, match="claim and design are not aligned"):
        settle_formal(
            world.prefix, world.claim, bad_design, world.booking, "plan",
            FormalVerdict("REFUTED"), _stages(), world.learn,
            tmp_path / "out-align", world.freeze, world.manifest)
    no_scope = replace(world.claim, opening_revision=None, experience_id=None)
    add_scope = formal_scope(no_scope, world.design)
    assert add_scope.add and add_scope.old_revision == 0
    assert add_scope.new_revision == 1
    assert add_scope.experience_id.startswith("exp-")
