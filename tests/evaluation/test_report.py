"""Reopen controlled E2 evidence. Never use the default scorer or a live provider."""
import json
import re
from typing import NoReturn
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda import SYSTEM_NAME
from rsi_eda.evaluation.branches import BranchViews
from rsi_eda.evaluation.e2 import Drivers, ExperimentReport, Observation, read_e2, run_e2
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.native_rsi_eda import RsiEdaDriver
from rsi_eda.evaluation.report import Audits, compile_evaluation, revision_quality
from rsi_eda.evaluation.rows import Reference, ResultRow

from memory.test_settlement import _revision, _seal, _sealed_task, _world
from wide.test_explore import Recorded, fixture
from rsi_eda.actor.dispatch import Binding, Call, Context, Workspace, dispatch
from rsi_eda.actor.request import EditBasis
from rsi_eda.drs.selection import Branch, Budget, Claim, select_claim
from rsi_eda.evaluation.manifest import checked_path, check_locations
from rsi_eda.evaluation.pair_plan import plan_pairs
from rsi_eda.memory.dispute import open_dispute
from rsi_eda.memory.eligibility import LearningPermit, admit_learning
from rsi_eda.memory.evidence import resolve_evidence
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.learn import Claim as Lesson, LearnBinding, LearnContext, propose
from rsi_eda.memory.rebase import MergeDecision
from rsi_eda.memory.settlement import SettlementProposal, settle_one
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide.explore import Fact, propose_cells
from rsi_eda.wide.prefix import restore_prefix

from .test_native_rsi_eda import Unchanged
from .test_e2 import observe, setup_groups


def _a14_inventory(*roots: Path) -> dict[Path, tuple[int, int, int, str]]:
    files: dict[Path, tuple[int, int, int, str]] = {}
    for root in roots:
        assert root.is_dir()
        for path in (root, *root.rglob("*")):
            info = path.lstat()
            assert not path.is_symlink()
            assert path.is_dir() or (path.is_file() and info.st_nlink == 1)
            content = "" if path.is_dir() else sha256(path.read_bytes()).hexdigest()
            files[path] = info.st_ino, info.st_ctime_ns, info.st_mtime_ns, content
    return files


def exercise_isolation(scope: RunScope, digest: str, scratch: Path, *, formal: bool = False) -> Reference:
    """Use an isolated library for submission attempts against a sealed E13 row."""
    assert re.fullmatch("[0-9a-f]{64}", digest) and not scope.feedback_allowed
    src = scope.source(digest)
    plan = scope.frozen.plan
    stores = tuple(checked_path(Path(m.read_only[0])) for m in scope.frozen.profile.memory)
    fork = stores[0].parent.parent
    assert stores == (fork / "W/memory", fork / "D/memory")
    config = json.loads(checked_path(fork / "policy.json").read_bytes())
    pin = plan.allocation.shares[scope.index].source.prefix
    assert config["prefix"] == pin and (
        config["controlled"] is True
        or (formal and config.get("formal") is True and config["controlled"] is False))
    prefix = restore_prefix(checked_path(Path(config["path"])), pin)
    protected = (fork, prefix.ref.parent, scope.root)
    root = scratch / scope.session
    check_locations((root,), protected)
    root.mkdir(parents=True)
    _, store, archive, _, rules, loaded = _world(root)
    assert loaded.status == "LOADED" and loaded.commit_id
    ref = "evidence-00009"
    _seal(root, ref, task_id=src.seal_id, origin=src.origin, split=src.split)
    task = replace(_sealed_task(src.seal_id, ref, origin=src.origin, split=src.split),
                   inputs=(digest,))
    purposes = ("learn", "selection", "dispute", "skill_evidence")
    permit = LearningPermit(src.seal_id, purposes, async_transfer=True)
    rules = replace(rules, permits=(*rules.permits, permit))
    head = read_pointer(store)
    before = _a14_inventory(root, *protected)

    def unchanged() -> None:
        assert read_pointer(store) == head and _a14_inventory(root, *protected) == before

    def forbidden(_: LearnContext) -> NoReturn:
        raise AssertionError("evaluation reached the proposer")

    for source in (scope.source(), src):
        grant = replace(permit, seal_id=source.seal_id)
        for purpose in purposes:
            denied = admit_learning(source, purpose, (grant,))
            assert not denied.admitted and denied.source_ref is None
            assert "evaluation" in denied.reason and "flow back" in denied.reason

    binding = LearnBinding(task.task_id, task.revision, src.origin, src.split, scope.memory.view_id, ())
    blocked = propose(binding, task, forbidden, 1)
    assert not blocked.admitted and blocked.calls == 0 and blocked.publish_request is None
    assert "evaluation" in blocked.reason and "flow back" in blocked.reason
    hand = replace(blocked, admitted=True, operation="add", reason="controlled submission",
                   citations=task.evidence, claims=(Lesson(digest),), calls=1)
    revision = _revision(evidence_refs=task.evidence)
    add = settle_one(loaded, task, SettlementProposal(hand, revision), store, rules)
    assert add.status == "DENIED" and not add.commit_id and not add.snapshot_id and not add.request_digest
    assert "evaluation" in add.reason and "flow back" in add.reason
    unchanged()

    context, registry, audit = fixture(root / "explore.json")
    dirty = replace(context, facts=(*context.facts, Fact(src.origin, "feedback", digest)))
    model = Recorded()
    with pytest.raises(ValueError, match="non-development Explore context") as wide:
        propose_cells(dirty, model, replace(registry, frozen=dirty), audit)
    assert not model.shown and not audit.budget.ledger.events and not audit.path.exists()
    unchanged()

    claim = Claim("eval", "learn", src, digest, "exp-000001", 1, (digest,))
    route = Branch(pin, (claim,), (permit,), handoffs=(claim,))
    pick = select_claim(prefix, route, Budget(4))
    assert pick.status == "STALLED" and pick.claim is None and not pick.next_wide
    (name, reason), = pick.rejected
    assert name == claim.name and "evaluation" in reason and "flow back" in reason
    assert pick.balance == Budget(4)
    unchanged()

    attempt = SettlementProposal(replace(hand, operation="dispute"))
    denied_case = settle_one(loaded, task, attempt, store, rules)
    assert denied_case.status == "DENIED" and not denied_case.commit_id and not denied_case.snapshot_id
    assert not denied_case.request_digest and "evaluation" in denied_case.reason and "flow back" in denied_case.reason
    review = resolve_evidence(task.evidence, archive, rules.permits)
    problem, = review.problems
    assert not review.publishable and not review.facts and problem.code == "not_permitted"
    assert "evaluation" in problem.detail and "flow back" in problem.detail
    peer = replace(_revision(), experience_id="exp-000002")
    decision = open_dispute(MergeDecision("coordinate", "conflict"), (revision, peer), review, ())
    assert decision.status == "no_dispute" and not decision.learn_coordination and not decision.dispute
    assert "evidence" in decision.reason
    unchanged()

    skill_gate = admit_learning(src, "skill_evidence", (permit,))
    assert not skill_gate.admitted and "evaluation" in skill_gate.reason
    for memory, directory in zip(scope.frozen.profile.memory, stores, strict=True):
        blob = (directory / "views" / f"{memory.view_id}.json").read_bytes()
        assert sha256(blob).hexdigest() == memory.view_digest
        assert json.loads(blob)["skill_whitelist"] == []
    with pytest.raises(ValueError, match="skills"):
        plan_pairs("E2", plan.split, (replace(plan.arms[0], skills=True), plan.arms[1]),
                   plan.allocation, plan.allocation.policy.repeats, plan.order)
    opened = Unchanged().opening()
    work = Workspace(opened.parent, opened.report, opened.rules)
    bound = Binding(run_id=scope.session, task_id=scope.pair.block, revision=1,
                    attempt_id=scope.technical_attempt, event_id=digest, parent_digest=opened.parent.digest)
    basis = EditBasis(target="S.1@B@117", checkpoint="spacing", parameters={"B.delta": "rule S.1"},
                      expected="increase gap", recheck=("spacing",))
    ctx = Context(binding=bound, ledger=Ledger(scope.session, {"drc": 1}), work=work,
                  limits=scope.frozen.profile.limits.view, basis=basis, edits=True)
    skill = dispatch(ctx, Call(tool="run_experience", arguments=(src.seal_id, [digest])))
    assert skill.outcome == "refused" and "not authorized" in skill.reason
    assert not ctx.skills and not ctx.ledger.events and not work.attempts
    unchanged()
    denials = dict(learn=add.reason, wide=str(wide.value), selection=reason,
                   dispute=denied_case.reason, skill_evidence=skill_gate.reason, skill_call=skill.reason)
    proof = root / "a14.json"
    proof.write_text(json.dumps(dict(system=SYSTEM_NAME, session=scope.session, row=digest,
        source=src.seal_id, controlled=not formal, formal=formal, denials=denials,
        before=sha256(repr(before).encode()).hexdigest(),
        after=sha256(repr(_a14_inventory(root, *protected)).encode()).hexdigest()), sort_keys=True))
    return _ref(proof)


def _isolation(e2: ExperimentReport, root: Path) -> tuple[Reference, ...]:
    return tuple(exercise_isolation(row.attempt.scope, sha256(row.payload()).hexdigest(), root)
                 for group in e2.groups for row in group.rows)


def _ref(path: Path) -> Reference:
    return Reference(path, sha256(path.read_bytes()).hexdigest())


def _rescore(row: ResultRow, driver: Callable[[RunScope], RsiEdaDriver], root: Path) -> Reference:
    from rsi_eda.evaluation.report import rescore_row

    controlled = driver(row.attempt.scope)
    return rescore_row(row, controlled.assets, controlled.score_runner, root)


def _material(tmp_path: Path) -> tuple[ExperimentReport, BranchViews, Audits]:
    plans, views, driver, proof = setup_groups(tmp_path)

    def observed(scope: RunScope) -> Observation:
        item = observe(scope)
        if scope.index and scope.pair.repeat == 2:
            return replace(item, arm=replace(item.arm, skills=True))
        return item

    run_e2(plans, views, Drivers(observed, driver, proof))
    e2 = read_e2(plans, views, proof)
    rows = [r for group in e2.groups for r in group.rows]
    checks = tuple(_rescore(r, driver, tmp_path / "independent") for r in rows if r.score_ref)
    assert len(checks) == 6
    return e2, views, Audits(plans[0].plan.split.exposures, checks, _isolation(e2, tmp_path / "probes"))


def test_eval_bundle_real(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    bundle = compile_evaluation(e2, views, audits)
    data = json.loads(bundle.payload())
    assert data["system"] == SYSTEM_NAME and data["experiment"] == "E2"
    assert data["controlled"] is True and data["formal"] is False
    assert data["difference"] == "D - W" and data["prefix"] == e2.prefix
    assert len(data["audits"]["rescores"]) == 6
    assert data["audits"]["unseen"] == list(e2.groups[0].plan.plan.split.unseen)
    assert data["learning"]["drs"]["counts"]["refuted"] == 1
    assert data["learning"]["drs"]["stalled"] == list(views.drs.stalled)
    assert data["learning"]["drs"]["validation"]["passed"] is True
    assert data["learning"]["wide"]["tasks"] == data["learning"]["prefix"]["tasks"] == 2
    assert data["learning"]["wide"]["families"]
    assert data["learning"]["drs"]["generated"] == 1
    assert data["cost"]["repair"]["api"] == 6
    wide, drs = views.wide.bill, views.drs.bill
    assert wide.spent_prefix and wide.spent and drs.spent
    assert data["cost"]["execution"]["api"] == 6 + wide.spent_prefix.api + wide.spent.api + drs.spent.api
    for group, original, diff in zip(data["groups"], e2.groups, (3, -1), strict=True):
        assert group["manifest"]["digest"] == original.plan.ref.digest
        assert group["mode"] == original.mode and group["difference"] == diff
        assert len(group["rows"]) == 4 and group["effective"] == 1
        assert group["pairs"][0]["difference"] == diff and group["pairs"][1]["missing"]
        assert group["arms"][1]["invalid"] == 1 and group["arms"][1]["planned"] == 2
        assert group["arms"][0]["needed"] == 2 and group["blocks"][0]["mean"] == diff
        assert len(group["behavior"]) == 4 and group["behavior"][0]["skill_executions"] == 0
        assert group["rows"][0]["score_ref"] and group["rows"][0]["runtime_seconds"] is not None


def test_eval_bundle_gap(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    first, second = e2.groups
    omitted = replace(first, rows=tuple(r for r in first.rows if r.validity == "valid"))
    absent = next(r for r in first.rows if r.validity == "invalid")
    with pytest.raises(ValueError) as gap:
        compile_evaluation(replace(e2, groups=(omitted, second)), views, audits)
    assert all(value in str(gap.value) for value in
               (first.mode, absent.arm, absent.pair_id, absent.attempt.scope.session))

    assert len(audits.isolation) == 8
    with pytest.raises(ValueError):
        compile_evaluation(e2, views, replace(audits, isolation=audits.isolation[:-1]))
    with pytest.raises(ValueError):
        compile_evaluation(e2, views, replace(audits, rescores=audits.rescores[::-1]))
    with pytest.raises(ValueError):
        compile_evaluation(e2, views, replace(audits, rescores=audits.rescores[:-1]))
    e2.verify(views)

    # A valid-looking rescore audit must still have a separate copy of the output.
    independent = audits.rescores[0].path.with_name("official_score.json")
    original = independent.read_bytes()
    source = first.rows[0].score_ref
    assert source and source.path.read_bytes() == original
    independent.unlink()
    independent.hardlink_to(source.path)
    with pytest.raises(ValueError, match="independent"):
        compile_evaluation(e2, views, audits)
    independent.unlink()
    independent.write_bytes(original)
    path = first.rows[0].attempt.scope.output / "agent_meta.json"
    path.write_text("{}")
    with pytest.raises(ValueError) as changed:
        compile_evaluation(e2, views, audits)
    assert all(value in str(changed.value) for value in
               (first.mode, first.rows[0].attempt.scope.session, path.name))


def test_audit_is_bound_to_each_row_and_independent_scripts(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    payload = json.loads(compile_evaluation(e2, views, audits).payload())
    assert len(payload["audits"].get("isolation", [])) == 8
    assert payload["learning"]["drs"]["validation"]["hits"] == 1
    assert payload["learning"]["drs"]["validation"]["exclusions"] == 1
    assert payload["cost"]["rescore_calls"] == 6
    assert payload["cost"]["execution"] is not None
    row = e2.groups[0].rows[0]
    assert row.score_ref
    key = json.loads(row.score_ref.path.with_name("score_audit.json").read_bytes())
    script = Path(key["command"][1])
    script.write_bytes(b"changed after independent audit")
    with pytest.raises(ValueError, match="score_repair|score script"):
        compile_evaluation(e2, views, audits)


def test_no_effective_pairs_never_implies_a_gain(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)

    def reject(scope: RunScope) -> Observation:
        item = observe(scope)
        return replace(item, arm=replace(item.arm, skills=True))

    e2 = run_e2(plans, views, Drivers(reject, driver, proof))
    audits = Audits(plans[0].plan.split.exposures, (), _isolation(e2, tmp_path / "probes"))
    data = json.loads(compile_evaluation(e2, views, audits).payload())
    for group in data["groups"]:
        assert group["difference"] is None and group["effective"] == 0
        assert all(a["per_needed"] is None and a["invalid"] == a["planned"] for a in group["arms"])
        assert all(pair["missing"] and pair["difference"] is None for pair in group["pairs"])
        assert group["conclusion"] is None


def test_no_ambiguous_or_relabelled_audits(tmp_path: Path) -> None:
    from rsi_eda.evaluation.splits import Exposure

    e2, views, audits = _material(tmp_path)
    with pytest.raises(ValueError, match="exposure"):
        compile_evaluation(e2, views, replace(audits, exposures=(Exposure("case", "seen", "new"),)))
    receipt = audits.isolation[0].path
    raw = receipt.read_bytes()
    receipt.write_bytes(b'{"after":"unreported-write",' + raw[1:])
    with pytest.raises(ValueError, match="ambiguous"):
        compile_evaluation(e2, views, replace(audits, isolation=(_ref(receipt), *audits.isolation[1:])))
    receipt.write_bytes(raw)
    rescore = audits.rescores[0].path
    raw = rescore.read_bytes()
    rescore.write_bytes(b'{"exit_code":1,' + raw[1:])
    with pytest.raises(ValueError, match="ambiguous"):
        compile_evaluation(e2, views, replace(audits, rescores=(_ref(rescore), *audits.rescores[1:])))


def test_compare_behavior_and_costs_per_side(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    data = json.loads(compile_evaluation(e2, views, audits).payload())
    assert data["signoff"]["official_acceptance"] is False
    for g in data["groups"]:
        assert len(g["routes"]) == 2 and g["routes"][1]["skills"] is False
        for arm, side in zip(g["arms"], (views.wide, views.drs), strict=True):
            assert arm["behavior"]["skill_executions"] == 0
            assert arm["behavior"]["recorded_attempts"] == arm["needed"]
            assert side.bill.spent_prefix and side.bill.spent
            assert arm["standalone"]["api"] == (
                arm["known_cost"]["api"] + side.bill.spent_prefix.api + side.bill.spent.api)
        assert set(g["pairs"][0]["sessions"]) == {"continue_wide", "paired_drs"}


def test_revision_scope_is_specific_even_if_other_experience_hits(tmp_path: Path) -> None:
    plans, views, _, _ = setup_groups(tmp_path)
    assert views.drs.bill.prefix == plans[0].plan.allocation.shares[1].source.prefix
    packet = json.loads(views.drs.index.read_bytes())
    trial = next(r for r in packet["validation"]["rows"] if not r["case"]["retain"])
    assert trial["new"]["status"] == "miss" and trial["new"]["rejections"]
    trial["new"]["suggestions"].append({"experience_id": "another", "revision": 2})
    trial["new"]["status"] = "hit"
    measured = revision_quality(packet)
    assert measured["hits"] == 1 and measured["exclusions"] == 1
    assert measured["cases"][1]["new"] == "hit" and measured["cases"][1]["excluded"]
    trial["new"]["rejections"][0]["revision"] = 1
    with pytest.raises(ValueError, match="revision"):
        revision_quality(packet)


def test_isolation_evidence_cannot_mix_source_identities(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    path = audits.isolation[0].path
    first = json.loads(path.read_bytes())
    second = json.loads(audits.isolation[1].path.read_bytes())
    for key in ("skill_call", "learn", "dispute", "wide", "skill_evidence", "selection"):
        original = first["denials"][key]
        first["denials"][key] = second["denials"][key] if key == "skill_call" else original + " then published"
        path.write_text(json.dumps(first))
        with pytest.raises(ValueError, match="A14"):
            compile_evaluation(e2, views, replace(audits, isolation=(_ref(path), *audits.isolation[1:])))
        first["denials"][key] = original


def test_name_replaced_score_metadata(tmp_path: Path) -> None:
    e2, views, audits = _material(tmp_path)
    group = e2.groups[1]
    victim = group.rows[0]
    path = victim.attempt.scope.output / "agent_meta.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError) as changed:
        compile_evaluation(e2, views, audits)
    assert all(value in str(changed.value) for value in
               (group.mode, victim.pair_id, victim.arm, victim.attempt.scope.session, path.name))


def _formal_material(tmp_path: Path) -> tuple[ExperimentReport, BranchViews, Audits]:
    plans, views, driver, proof = setup_groups(tmp_path)

    def live(scope: RunScope) -> RsiEdaDriver:
        profile = driver(scope)
        guide = profile.guidance
        return replace(profile, guidance=replace(
            guide, repair=replace(guide.repair, decisions="live")))

    run_e2(plans, views, Drivers(observe, live, proof), formal=True)
    e2 = read_e2(plans, views, proof, formal=True)
    rows = [r for group in e2.groups for r in group.rows]
    checks = tuple(_rescore(r, live, tmp_path / "independent") for r in rows if r.score_ref)
    probes = tuple(exercise_isolation(row.attempt.scope, sha256(row.payload()).hexdigest(),
                                      tmp_path / "probes", formal=True)
                   for group in e2.groups for row in group.rows)
    return e2, views, Audits(plans[0].plan.split.exposures, checks, probes)


def test_formal_bundle_marks_the_formal_report(tmp_path: Path) -> None:
    e2, views, audits = _formal_material(tmp_path)
    data = json.loads(compile_evaluation(e2, views, audits, formal=True).payload())
    assert data["controlled"] is False and data["formal"] is True
    signoff = data["signoff"]
    assert signoff["provider"] == "deepseek"
    assert (signoff["calibration"], signoff["scoring"], signoff["a14"]) == (
        "official", "official", "official")
    # The formal summary carries the formal-only DRS verdict and learn fields.
    assert "learn" in data["learning"]["drs"] and "verdict" in data["learning"]["drs"]
    with pytest.raises(ValueError, match="report mode"):
        compile_evaluation(e2, views, audits)


def test_formal_revision_quality_reads_the_formal_p09_check() -> None:
    from rsi_eda.evaluation.report import formal_revision_quality

    pair = {
        "selection": {"claim": {"experience_id": "exp-1", "opening_revision": 0}},
        "check": {"passed": True, "rows": [
            {"name": "pos", "keep": True, "hit": True, "excluded": False, "reason": ""},
            {"name": "neg", "keep": False, "hit": True, "excluded": True, "reason": ""},
        ]},
    }
    summary = formal_revision_quality(pair)
    assert summary["passed"] is True and summary["hits"] == 1 and summary["exclusions"] == 1
    assert summary["experience"] == "exp-1" and summary["revision"] == 0
    assert [case["name"] for case in summary["cases"]] == ["pos", "neg"]
    missing = formal_revision_quality({})
    assert missing["passed"] is None and missing["cases"] == []
    contradicted = json.loads(json.dumps(pair))
    contradicted["check"]["rows"][0]["hit"] = False
    with pytest.raises(ValueError, match="contradicts"):
        formal_revision_quality(contradicted)
    inconsistent = json.loads(json.dumps(pair))
    inconsistent["check"]["passed"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        formal_revision_quality(inconsistent)


def test_formal_learning_summary_reads_formal_pair_and_prefix(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    from rsi_eda.evaluation.budgets import Exploration, Resources
    from rsi_eda.evaluation.manifest import Memory
    from rsi_eda.evaluation.report import _learning

    base = tmp_path.resolve()
    base.mkdir(parents=True, exist_ok=True)
    prefix = base / "prefix.json"
    prefix.write_bytes(json.dumps({"batches": []}).encode())
    w_index = base / "W.json"
    w_index.write_bytes(json.dumps({"batches": []}).encode())
    pair = {
        "counts": {"planned": 1, "valid": 1, "supported": 0, "refuted": 1,
                   "inconclusive": 0, "confounded": 0, "invalid": 0, "stalled": 0},
        "selection": {"claim": {"experience_id": "exp-1", "opening_revision": 0}},
        "check": {"passed": True, "rows": [
            {"name": "pos", "keep": True, "hit": True, "excluded": False, "reason": ""},
            {"name": "neg", "keep": False, "hit": True, "excluded": True, "reason": ""},
        ]},
        "receipt": {"status": "PUBLISHED"},
        "verdict": {"status": "REFUTED", "g2": ["REJECTED", "REJECTED"], "reasons": []},
        "learn": {"published": True, "pending": "", "receipt": "settle-1", "replay": None},
    }
    d_index = base / "D.json"
    d_index.write_bytes(json.dumps(pair).encode())
    registration = base / "policy.json"
    registration.write_bytes(json.dumps({"path": str(prefix)}).encode())
    memory = Memory("s" * 64, "c" * 64, "d" * 64, "v" * 64, "e" * 64, "f" * 64, "text")
    bill = Exploration("continue_wide", "a" * 64, Resources(), Resources(), Resources(1),
                       Resources(1))

    def side(index: Path) -> Any:
        return SimpleNamespace(registration=registration, index=index, digest="0" * 64,
                               memory=memory, stalled=False, unused=Resources(), bill=bill)

    views = SimpleNamespace(wide=side(w_index), drs=side(d_index),
                            release=base / "release.json")
    summary = _learning(cast(BranchViews, views), formal=True)
    drs = summary["drs"]
    assert drs["validation"]["passed"] is True and drs["validation"]["hits"] == 1
    assert drs["generated"] == 1
    assert drs["verdict"] == pair["verdict"] and drs["learn"] == pair["learn"]
    assert drs["counts"] == pair["counts"]
    assert summary["wide"]["tasks"] == 0 and summary["prefix"]["digest"] == "a" * 64


def test_rescore_row_writes_an_independent_receipt_and_checks_the_score(
    tmp_path: Path,
) -> None:
    from rsi_eda.evaluation.report import rescore_row

    plans, views, driver, proof = setup_groups(tmp_path)
    run_e2(plans, views, Drivers(observe, driver, proof))
    e2 = read_e2(plans, views, proof)
    row = next(r for group in e2.groups for r in group.rows if r.score_ref)
    assert row.score_ref is not None
    controlled = driver(row.attempt.scope)
    fresh = rescore_row(row, controlled.assets, controlled.score_runner, tmp_path / "fresh")
    assert fresh != row.score_ref and fresh.path.name == "score_audit.json"
    assert json.loads(fresh.path.read_bytes())["destination"].endswith(row.attempt.scope.session)
    with pytest.raises(FileExistsError):
        rescore_row(row, controlled.assets, controlled.score_runner, tmp_path / "fresh")
    bad = replace(row, score_ref=replace(row.score_ref, sha256="0" * 64))
    with pytest.raises(ValueError, match="does not reproduce"):
        rescore_row(bad, controlled.assets, controlled.score_runner, tmp_path / "other")
    with pytest.raises(ValueError, match="official score"):
        rescore_row(replace(row, score_ref=None), controlled.assets, controlled.score_runner,
                    tmp_path / "none")
