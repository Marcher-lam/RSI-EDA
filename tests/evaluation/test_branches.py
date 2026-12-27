"""Controlled W99 and P99 recordings, never physical acceptance."""
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from drs.test_intervention import POINTS, recorded as markers
from drs.test_settlement import world
from drs.test_validation import BASE, cases
from wide.test_coverage import seal
from wide.test_run import digest, recorded, recording

from rsi_eda.drs.run import Trial
from rsi_eda.drs.selection import Branch
from rsi_eda.evaluation.branches import ForkPolicy, fork_e2
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.memory.binding import bind
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.wide.allocation import Previous, plan_batch
from rsi_eda.wide.explore import CellProposals
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.wide.workers import WorkerFunds


INCREMENT = Resources(6, 0, 9, 2, 2, 4)


def scenario(root: Path) -> tuple[Prefix, ForkPolicy]:
    _, experiment, _, rules, revision = world(root)
    pick = experiment.plan.selection
    p = restore_prefix(root / "offline/controlled-prefix.json", pick.prefix_digest)
    assert pick.claim
    trial = Trial(pick.claim, experiment.plan.design, BASE, POINTS, markers,
                  cases(), experiment.refs, revision)
    branch = Branch(p.digest, (pick.claim,), rules.permits)
    batch, _, _ = recording(root / "template")
    folder = root / "continuation"
    folder.mkdir()
    demands = tuple(replace(d, cell=replace(d.cell, rule="LOCAL.S.4"))
                    for d in batch.plan.policy.demands)
    cells = tuple(d.cell for d in demands)
    proposal = seal(folder / "proposal.json",
                    dict(controlled=True, approved=[asdict(c) for c in cells], pending=[]))
    choices = CellProposals(cells, (), proposal)
    prior = Previous((p.digest,), tuple((c["cell"], len(c["families"]))
                                       for c in p.state["batches"][0]["cells"]), (),
                     p.state["commit"], p.state["snapshot"]["sha256"])
    config = replace(batch.plan.policy, demands=demands, batch_id="next")
    plan = replace(plan_batch(prior, choices, config, batch.plan.remaining), spent=WorkerFunds())
    tasks = tuple(recorded(folder, plan, i, p.state["snapshot"]["snapshot_id"]) for i in range(2))
    batch = replace(batch, plan=plan, cells=choices, tasks=tasks)
    return p, ForkPolicy(root / "fork", batch, digest(batch), branch, trial, rules)


def test_eval_equal_forks(tmp_path: Path) -> None:
    p, config = scenario(tmp_path)
    source = ObjectStore(Path(p.state["memory"]))
    before = read_pointer(source)
    forks = fork_e2(p.ref, p.digest, INCREMENT, config)
    w, d = forks.wide, forks.drs
    assert w.bill.prefix == d.bill.prefix == p.digest
    assert w.bill.increment == d.bill.increment == INCREMENT
    assert w.session != d.session and w.store != d.store
    assert w.bill.spent == Resources(4, 0, 7, 2, drc_started=7, drc_completed=7)
    assert d.bill.spent and d.bill.spent.drc == 4
    assert w.memory.revisions == (("exp-000001", 1),)
    assert d.memory.revisions == (("exp-000001", 2),)
    for side in (w, d):
        side.verify()
        assert side.memory.kind == "text" and side.memory.visible_digest
        assert bind(side.request, ObjectStore(side.store), None).status == "LOADED"
    assert read_pointer(source) == before
    with pytest.raises(ValueError):
        fork_e2(p.ref, "0" * 64, INCREMENT, replace(config, output=tmp_path / "bad"))
    with pytest.raises(FileExistsError):
        fork_e2(p.ref, p.digest, INCREMENT, config)
    original = d.index.read_bytes()
    d.index.write_bytes(b"changed")
    with pytest.raises(ValueError):
        d.verify()
    d.index.write_bytes(original)


def test_eval_drs_stall(tmp_path: Path) -> None:
    p, config = scenario(tmp_path)
    for i, (branch, amount, reason) in enumerate((
        (replace(config.branch, candidates=()), INCREMENT, "eligible claim"),
        (config.branch, replace(INCREMENT, drc=3), "drc:1"),
    )):
        out = tmp_path / str(i)
        d = fork_e2(p.ref, p.digest, amount, replace(config, output=out, branch=branch)).drs
        assert d.bill.stalled and reason in d.stalled and d.unused == amount
        assert d.memory.commit == p.state["commit"] and d.bill.spent == Resources()
        assert not (out / "D/pair").exists()
        d.verify()
    after = fork_e2(p.ref, p.digest, INCREMENT, config).drs
    assert after.bill.stalled and "eligible claim" in after.stalled
    assert after.unused.drc == 5 and after.memory.revisions == (("exp-000001", 2),)


def test_branch_cannot_release_pending_revision(tmp_path: Path) -> None:
    p, config = scenario(tmp_path)
    trial = replace(config.trial, refs=())
    with pytest.raises(ValueError, match="settlement|release"):
        fork_e2(p.ref, p.digest, INCREMENT, replace(config, trial=trial))
    assert not (config.output / "D/branch.json").exists()


def test_prefix_rejects_repackaged_history(tmp_path: Path) -> None:
    import json
    from hashlib import sha256

    p, config = scenario(tmp_path)
    state = p.state
    state["batches"][0]["decisions"].clear()
    state["batches"][0]["samples"][0]["key"]["digest"] = "0" * 64
    raw = json.dumps(state).encode()
    p.ref.write_bytes(raw)
    new = sha256(raw).hexdigest()
    prior = replace(config.wide.plan.previous, facts=(new,))
    plan = replace(config.wide.plan, previous=prior)
    wide = replace(config.wide, plan=plan)
    with pytest.raises(ValueError, match="history"):
        fork_e2(p.ref, new, INCREMENT, replace(config, wide=wide, recording_digest=digest(wide),
                                               branch=replace(config.branch, prefix_digest=new)))
    assert not config.output.exists()


def test_no_rebinding_or_policy_replacement(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker

    p, config = scenario(tmp_path)
    forks = fork_e2(p.ref, p.digest, INCREMENT, config)
    side = forks.drs
    with pytest.raises(ValueError):
        replace(side, request=replace(side.request, mode="repair")).verify()
    out = tmp_path / "changed"

    def changed(event: Event) -> tuple[Marker, ...] | None:
        path = out / "policy.json"
        path.write_bytes(path.read_bytes() + b" ")
        return markers(event)

    with pytest.raises(ValueError, match="changed"):
        fork_e2(p.ref, p.digest, INCREMENT, replace(
            config, output=out, trial=replace(config.trial, recording=changed)))


def test_missing_recording_is_charged_but_not_completed(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker

    def missing(event: Event) -> tuple[Marker, ...] | None:
        return None if event.stage == "final" and event.side == "T" else markers(event)

    p, config = scenario(tmp_path)
    d = fork_e2(p.ref, p.digest, INCREMENT, replace(
        config, trial=replace(config.trial, recording=missing))).drs
    assert d.bill.spent == Resources(drc=4, drc_started=4, drc_completed=3)
    assert d.memory.commit == p.state["commit"] and d.unused.drc == 5


def test_prefix_cannot_hide_spend(tmp_path: Path) -> None:
    import json
    from hashlib import sha256

    p, config = scenario(tmp_path)
    state = p.state
    first = state["batches"][0]
    first["remaining"] = first["plan"]["remaining"]
    raw = json.dumps(state).encode()
    p.ref.write_bytes(raw)
    new = sha256(raw).hexdigest()
    batch = config.wide
    prior = replace(batch.plan.previous, facts=(new,))
    plan = replace(batch.plan, previous=prior)
    wide = replace(batch, plan=plan)
    with pytest.raises(ValueError, match="spend") as failure:
        fork_e2(p.ref, new, replace(INCREMENT, drc=3),
                replace(config, wide=wide, recording_digest=digest(wide),
                        branch=replace(config.branch, prefix_digest=new)))
    assert "stop policy" in str(failure.value)
    assert isinstance(failure.value.__cause__, ValueError)
    assert not config.output.exists()


def test_missing_settlement_proofs(tmp_path: Path) -> None:
    import json
    from hashlib import sha256

    p, cfg = scenario(tmp_path)
    for case in ("receipts", "closed", "learn", "interactions"):
        state = p.state
        batch = state["batches"][0]
        if case == "receipts":
            batch["receipts"] = [{}, {}]
        elif case == "interactions":
            batch["queues"]["interactions"] = []
        elif case == "closed":
            state["evidence"] = {k: v for k, v in state["evidence"].items()
                                 if not k.endswith((".terminal", ".closed"))}
        else:
            batch["learn"][0] = 0
            batch["remaining"]["settlement"] += 1
        raw = json.dumps(state).encode()
        p.ref.write_bytes(raw)
        digest_value = sha256(raw).hexdigest()
        prior = replace(cfg.wide.plan.previous, facts=(digest_value,))
        wide = replace(cfg.wide, plan=replace(cfg.wide.plan, previous=prior))
        with pytest.raises(ValueError, match="settlement"):
            fork_e2(p.ref, digest_value, replace(INCREMENT, drc=3),
                    replace(cfg, wide=wide, recording_digest=digest(wide),
                            branch=replace(cfg.branch, prefix_digest=digest_value)))
        assert not cfg.output.exists()
    p.ref.write_bytes(p.raw)


def test_continuation_checks_permission_revision_and_balance(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.memory.eligibility import LearningPermit
    from rsi_eda.physical.full_drc import Marker

    prefix, config = scenario(tmp_path)
    first, = config.branch.candidates
    valid = replace(first, name="second")
    stale = replace(first, name="stale", revision=2)

    def missing(event: Event) -> tuple[Marker, ...] | None:
        return None if event.stage == "final" and event.side == "T" else markers(event)

    trial = replace(config.trial, recording=missing)
    for claim in (valid, stale):
        folder = tmp_path / claim.name
        branch = replace(config.branch, candidates=(first, claim))
        policy = replace(config, output=folder, branch=branch, trial=trial)
        if claim == valid:
            with pytest.raises(ValueError, match="additional eligible"):
                fork_e2(prefix.ref, prefix.digest, INCREMENT, policy)
            assert not (folder / "release.json").exists()
        else:
            side = fork_e2(prefix.ref, prefix.digest, INCREMENT, policy).drs
            assert any("revision" in reason for reason in side.stalled)
            assert side.bill.spent == Resources(drc=4, drc_started=4, drc_completed=3)
            assert side.unused.drc == 5
    permits = config.branch.permits + (LearningPermit("unapproved", ("selection",), True),)
    expanded = replace(config, branch=replace(config.branch, permits=permits))
    with pytest.raises(ValueError, match="permission"):
        fork_e2(prefix.ref, prefix.digest, INCREMENT, expanded)
    assert not config.output.exists()


@pytest.mark.parametrize("fault", ["repeated_sample", "started", "exchange", "learn_bool",
                                   "opening", "recording", "output_alias", "drc_quota"])
def test_prefix_cannot_reassign_or_omit_material(tmp_path: Path, fault: str) -> None:
    import json
    from hashlib import sha256

    p, cfg = scenario(tmp_path)
    state = p.state
    batch = state["batches"][0]
    if fault == "repeated_sample":
        batch["samples"].append(batch["samples"][0])
    elif fault == "started":
        state["evidence"] = {k: v for k, v in state["evidence"].items() if not k.endswith(".started")}
    elif fault == "exchange":
        batch["remaining"]["initial"] -= 1
        batch["remaining"]["candidate"] += 1
    elif fault == "learn_bool":
        batch["learn"][0] = True
    elif fault == "opening":
        batch["plan"]["previous"]["snapshot_digest"] = "0" * 64
    raw = json.dumps(state).encode()
    p.ref.write_bytes(raw)
    new = sha256(raw).hexdigest()
    prior = replace(cfg.wide.plan.previous, facts=(new,))
    wide = replace(cfg.wide, plan=replace(cfg.wide.plan, previous=prior))
    cfg = replace(cfg, wide=wide, recording_digest="0" * 64 if fault == "recording" else digest(wide),
                  branch=replace(cfg.branch, prefix_digest=new))
    if fault == "output_alias":
        target = tmp_path / "elsewhere"
        target.mkdir()
        (tmp_path / "linked").symlink_to(target, target_is_directory=True)
        cfg = replace(cfg, output=tmp_path / "linked" / "fork")
    increment = replace(INCREMENT, drc=3, drc_completed=int(fault == "drc_quota"))
    with pytest.raises(ValueError):
        fork_e2(p.ref, new, increment, cfg)
    assert not cfg.output.exists()


def test_previously_charged_report_cannot_be_relabelled(tmp_path: Path) -> None:
    import json

    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker

    p, config = scenario(tmp_path)

    def swap(event: Event) -> tuple[Marker, ...] | None:
        if event.stage == "final" and event.side == "T":
            prior = next((config.output / "D/pair").glob("*/controlled-report.json"))
            data = json.loads(prior.read_bytes())
            data["event"]["side"] = "unknown"
            prior.write_text(json.dumps(data))
        return markers(event)

    with pytest.raises(ValueError, match="evidence|report|release|charge"):
        fork_e2(p.ref, p.digest, INCREMENT,
                replace(config, trial=replace(config.trial, recording=swap)))
    assert (config.output / "D/index.json").exists()
    assert not (config.output / "release.json").exists()


def test_strict_branch_release_and_read_only_sources(tmp_path: Path) -> None:
    from rsi_eda.evaluation.budgets import Policy, allocate_budget

    p, cfg = scenario(tmp_path)
    first = fork_e2(p.ref, p.digest, INCREMENT, cfg)
    second = fork_e2(p.ref, p.digest, INCREMENT, replace(cfg, output=tmp_path / "second"))
    assert (cfg.output / "release.json").is_file()
    first.verify()
    with pytest.raises(ValueError):
        replace(first, drs=second.drs).verify()
    for side in (first.wide, first.drs):
        assert str(side.store) in side.memory.read_only
        reg = side.request.registry
        drift = replace(reg, rule_bundles=reg.rule_bundles | {"extra"})
        with pytest.raises(ValueError):
            replace(side, request=replace(side.request, registry=drift)).verify()
    bills = first.wide.bill, first.drs.bill
    for mode in ("equal_total", "equal_repair"):
        ledger = allocate_budget(mode, bills, ("case",), Policy(Resources(24, 40, 24, 20, 20, 20, 20)))
        assert bills[0].spent_prefix and bills[0].spent and bills[1].spent
        assert ledger.execution_actual == bills[0].spent_prefix + bills[0].spent + bills[1].spent
    (cfg.output / "release.json").write_text("changed")
    with pytest.raises(ValueError):
        first.verify()


def test_wrong_registry_cannot_be_used_on_a_released_view(tmp_path: Path) -> None:
    p, cfg = scenario(tmp_path)
    side = fork_e2(p.ref, p.digest, INCREMENT, cfg).drs
    registry = side.request.registry
    changed = replace(registry, rule_bundles=registry.rule_bundles | {"extra"})
    with pytest.raises(ValueError):
        replace(side, request=replace(side.request, registry=changed)).verify()


@pytest.mark.parametrize("fault", ["proposition", "stop_policy", "overlap"])
def test_controlled_preflight_must_match_intake_even_if_short(tmp_path: Path, fault: str) -> None:
    import json
    from hashlib import sha256

    p, cfg = scenario(tmp_path)
    state = p.state
    prior = cfg.wide.plan.previous
    if fault == "proposition":
        prior = replace(prior, propositions=("invented",))
    elif fault == "stop_policy":
        state["batches"][0]["policy"]["target"] = 3
    else:
        cfg = replace(cfg, output=Path(state["memory"]) / "bad")
    raw = json.dumps(state).encode()
    p.ref.write_bytes(raw)
    new = sha256(raw).hexdigest()
    wide = replace(cfg.wide, plan=replace(cfg.wide.plan, previous=replace(prior, facts=(new,))))
    cfg = replace(cfg, wide=wide, recording_digest=digest(wide),
                  branch=replace(cfg.branch, prefix_digest=new))
    with pytest.raises(ValueError):
        fork_e2(p.ref, new, replace(INCREMENT, drc=3), cfg)
    assert not cfg.output.exists()


@pytest.mark.parametrize("fault", ["unfinished", "pending", "receipt"])
def test_prefix_must_have_closed_with_unmodified_receipts(tmp_path: Path, fault: str) -> None:
    import json
    from hashlib import sha256

    p, cfg = scenario(tmp_path)
    state = p.state
    batch = state["batches"][0]
    if fault == "unfinished":
        batch["policy"].update(target=3, max_batches=2, required={})
        batch["reasons"] = []
    elif fault == "pending":
        pending = next(Path(k).with_suffix(".pending") for k in state["evidence"] if k.endswith(".terminal"))
        pending.write_bytes(b"pending")
    else:
        batch["receipts"][0]["reason"] = "different"
    raw = json.dumps(state).encode()
    p.ref.write_bytes(raw)
    new = sha256(raw).hexdigest()
    prior = replace(cfg.wide.plan.previous, facts=(new,))
    wide = replace(cfg.wide, plan=replace(cfg.wide.plan, previous=prior))
    cfg = replace(cfg, wide=wide, recording_digest=digest(wide),
                  branch=replace(cfg.branch, prefix_digest=new))
    with pytest.raises(ValueError):
        fork_e2(p.ref, new, replace(INCREMENT, drc=3), cfg)
    assert not cfg.output.exists()


def test_prior_signatures_cannot_be_reissued_in_a_later_batch(tmp_path: Path) -> None:
    p, cfg = scenario(tmp_path)
    template, _, _ = recording(tmp_path / "repeat")
    batch = cfg.wide
    demands = tuple(replace(d, base=2, goal=2) for d in template.plan.policy.demands)
    cells = tuple(d.cell for d in demands)
    folder = tmp_path / "reissued"
    folder.mkdir()
    proposal = seal(folder / "proposal.json",
                    dict(controlled=True, approved=[asdict(c) for c in cells], pending=[]))
    choices = CellProposals(cells, (), proposal)
    policy = replace(batch.plan.policy, demands=demands)
    plan = replace(plan_batch(batch.plan.previous, choices, policy, batch.plan.remaining),
                   spent=WorkerFunds())
    tasks = tuple(recorded(folder, plan, i, p.state["snapshot"]["snapshot_id"]) for i in range(2))
    wide = replace(batch, plan=plan, cells=choices, tasks=tasks)
    with pytest.raises(ValueError, match="duplicate"):
        fork_e2(p.ref, p.digest, INCREMENT, replace(cfg, wide=wide, recording_digest=digest(wide)))
    assert not cfg.output.exists()


def test_released_revision_governs_future_claims(tmp_path: Path) -> None:
    p, cfg = scenario(tmp_path)
    claim, = cfg.branch.candidates
    branch = replace(cfg.branch, candidates=(claim, replace(claim, name="stale-after-publish")))
    side = fork_e2(p.ref, p.digest, INCREMENT, replace(cfg, branch=branch)).drs
    assert side.memory.revisions == (("exp-000001", 2),)
    assert any("revision" in reason for reason in side.stalled)
    assert side.bill.spent == Resources(api=1, drc=4, drc_started=4, drc_completed=4)
    assert side.unused.api == 5


def test_logical_learn_calls_require_credit(tmp_path: Path) -> None:
    p, cfg = scenario(tmp_path)
    side = fork_e2(p.ref, p.digest, replace(INCREMENT, api=0), cfg).drs
    assert "api:1" in side.stalled and side.bill.spent == Resources()
    assert side.unused.drc == 9 and side.memory.commit == p.state["commit"]
    assert not (cfg.output / "D/pair").exists()


@pytest.mark.parametrize("during", [True, False])
@pytest.mark.parametrize("branch", ["prefix", "wide"])
def test_late_pending_revokes_joint_eligibility(tmp_path: Path, during: bool, branch: str) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker

    p, cfg = scenario(tmp_path)
    root = Path(p.state["memory"]) if branch == "prefix" else cfg.output / "W/memory"

    def conflict() -> None:
        proof = next((root / "audit/wide").glob("*.terminal"))
        proof.with_suffix(".pending").write_bytes(b"unresolved")

    if during:
        def late(event: Event) -> tuple[Marker, ...] | None:
            if event.side == "T" and event.stage == "final":
                conflict()
            return markers(event)

        with pytest.raises(ValueError, match="settlement|pending"):
            fork_e2(p.ref, p.digest, INCREMENT,
                    replace(cfg, trial=replace(cfg.trial, recording=late)))
        assert not (cfg.output / "release.json").exists()
        assert (cfg.output / "D/index.json").exists()
    else:
        views = fork_e2(p.ref, p.digest, INCREMENT, cfg)
        conflict()
        with pytest.raises(ValueError, match="settlement|pending"):
            views.verify()
