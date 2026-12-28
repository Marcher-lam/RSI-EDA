"""Read-only, controlled RSI-EDA E2 reporting."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import AssetSet
from rsi_eda.block.handoff import SealedHandoff
from rsi_eda.block.scoring import ScoreRunner, score_handoff
from rsi_eda.memory.eligibility import LearningPermit, admit_learning
from rsi_eda.evaluation.manifest import check_locations, checked_path
from rsi_eda.wide.coverage import rate

from rsi_eda.evaluation.branches import BranchViews
from rsi_eda.evaluation.e2 import ExperimentReport, GroupReport
from rsi_eda.evaluation.rows import Reference, ResultRow
from rsi_eda.evaluation.splits import Exposure


@dataclass(frozen=True)
class Audits:
    exposures: tuple[Exposure, ...]
    rescores: tuple[Reference, ...]
    isolation: tuple[Reference, ...]


@dataclass(frozen=True)
class EvaluationBundle:
    data: bytes

    def payload(self) -> bytes:
        return self.data


def _bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(items) != len(dict(items)):
        raise ValueError("ambiguous audit data")
    return dict(items)


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(checked_path(path).read_bytes(), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"missing record at {path}")
    return data


def _wide(state: dict[str, Any]) -> dict[str, Any]:
    """Pool E11-verified W11 originals. Retries are not extra tasks."""
    batches = state["batches"]
    tasks = [t for b in batches for t in b["tasks"]]
    steps = [s for t in tasks for s in t["steps"]]
    admitted = [t for t in tasks if t["steps"][-1]["status"] == "ADMITTED"]
    judged = [s for s in steps if s["judged"]]
    checks = [t["reference"] for t in tasks if t["reference"] is not None]
    cells = {c["cell"] for b in batches for c in b["cells"]}
    families = {c: len({t["family"] for t in admitted if t["cell"] == c}) for c in cells}
    seen: set[str] = set()
    repeats = issued = 0
    for s in steps:
        if s["signature"] and not s["attempt_id"]:
            repeats += int(s["reason"] == "duplicate" or s["signature"] in seen)
            seen.add(s["signature"])
            issued += 1
    return dict(
        tasks=len(tasks), admitted=len(admitted), admission=rate(len(admitted), len(tasks)),
        first_admission=rate(sum(t["steps"][0]["status"] == "ADMITTED" for t in tasks), len(tasks)),
        target_hit=rate(sum(len(s["hits"]) for s in judged), sum(len(s["targets"]) for s in judged)),
        unverified=sum(s["status"] == "UNVERIFIED" for s in steps),
        ambiguous=sum(s["ambiguous"] for s in steps), signature_repeat=rate(repeats, issued),
        coverage=rate(sum(bool(n) for n in families.values()), len(cells)), families=families,
        sent=rate(sum(t["sent"] for t in admitted), len(admitted)),
        reference_pass=rate(sum(checks), len(checks)),
        generated=sum(r["status"] == "PUBLISHED" for b in batches for r in b["receipts"]),
        learn_calls=sum(sum(b["learn"]) for b in batches))


def revision_quality(pair: dict[str, Any]) -> dict[str, Any]:
    """Follow P09 for the selected revision, even when another suggestion ranks first."""
    validation = pair["validation"]
    if validation is None:
        return dict(passed=None, cases=[], hits=0, exclusions=0)
    claim = pair["selection"]["claim"]
    key = claim["experience"], claim["revision"] + 1
    cases = []
    for row in validation["rows"]:
        retain = row["case"]["retain"]
        before = any((item["experience_id"], item["revision"], item["claim"]) ==
                     (key[0], claim["revision"], claim["proposition"])
                     for item in row["old"]["suggestions"])
        new = row["new"]
        hit = any((item["experience_id"], item["revision"]) == key for item in new["suggestions"])
        excluded = not hit and any((item["experience_id"], item["revision"]) == key
                                   and item["reasons"] == ["condition not met: margin"]
                                   for item in new["rejections"])
        if not row["reason"] and (not before or not (hit if retain else excluded)):
            raise ValueError("independent case contradicts selected revision")
        cases.append(dict(name=row["case"]["name"], retain=retain, source=row["source"],
                          old=row["old"]["status"], new=new["status"], reason=row["reason"],
                          before=before, hit=hit, excluded=excluded))
    passed = {c["retain"] for c in cases} == {True, False} and not any(c["reason"] for c in cases)
    if validation["passed"] is not passed:
        raise ValueError("inconsistent revision decision")
    return dict(experience=key[0], revision=key[1], passed=passed, cases=cases,
                hits=sum(c["retain"] and c["hit"] and not c["reason"] for c in cases),
                exclusions=sum(not c["retain"] and c["excluded"] and not c["reason"] for c in cases))


def formal_revision_quality(pair: dict[str, Any]) -> dict[str, Any]:
    """Formal P09 independent validation rows for the selected claim.

    The formal DRS index carries the reduced ``check`` (P09) instead of the
    controlled per-suggestion validation rows; the summary keys match the
    controlled ``revision_quality`` so E99 reads one shape.
    """
    check = pair.get("check")
    if check is None:
        return dict(experience=None, revision=None, passed=None, cases=[], hits=0, exclusions=0)
    if not isinstance(check, dict) or not isinstance(check.get("rows"), list):
        raise ValueError("invalid formal validation rows")
    selection = pair.get("selection")
    claim = selection.get("claim") if isinstance(selection, dict) else None
    claim = claim if isinstance(claim, dict) else {}
    cases = []
    for row in check["rows"]:
        if (not isinstance(row, dict) or type(row.get("keep")) is not bool
                or type(row.get("hit")) is not bool or type(row.get("excluded")) is not bool
                or not isinstance(row.get("reason"), str)
                or not isinstance(row.get("name"), str)):
            raise ValueError("invalid formal validation row")
        retain, hit, excluded = row["keep"], row["hit"], row["excluded"]
        reason = row["reason"]
        if not reason and (retain and not hit or not retain and not excluded):
            raise ValueError("independent case contradicts selected revision")
        cases.append(dict(name=row["name"], retain=retain, hit=hit, excluded=excluded,
                          reason=reason))
    passed = {c["retain"] for c in cases} == {True, False} and not any(c["reason"] for c in cases)
    if check.get("passed") is not passed:
        raise ValueError("inconsistent revision decision")
    return dict(experience=claim.get("experience_id"), revision=claim.get("opening_revision"),
                passed=passed, cases=cases,
                hits=sum(c["retain"] and c["hit"] and not c["reason"] for c in cases),
                exclusions=sum(not c["retain"] and c["excluded"] and not c["reason"] for c in cases))


def _learning(views: BranchViews, *, formal: bool = False) -> dict[str, Any]:
    w, d = views.wide, views.drs
    prefix = Path(_read(w.registration)["path"])
    wide = _wide({"batches": []} if w.stalled else _read(w.index))
    pair = _read(d.index)
    validation = formal_revision_quality(pair) if formal else revision_quality(pair)
    drs: dict[str, Any] = dict(
        counts=pair["counts"], validation=validation,
        generated=int((pair.get("receipt") or {}).get("status") == "PUBLISHED"),
        per_pair=[asdict(d.bill.spent)] if pair["counts"]["planned"] and d.bill.spent else [])
    if formal:
        drs["verdict"] = pair.get("verdict")
        drs["learn"] = pair.get("learn")
    for item, side in ((wide, w), (drs, d)):
        item.update(index=str(side.index), digest=side.digest, memory=asdict(side.memory),
                    stalled=side.stalled, unused=asdict(side.unused), ledger=asdict(side.bill))
    return dict(prefix=dict(_wide(_read(prefix)), path=str(prefix), digest=w.bill.prefix),
                registration=str(w.registration), release=str(views.release), wide=wide, drs=drs)


def _behavior(row: ResultRow) -> dict[str, Any]:
    scope = row.attempt.scope
    result: dict[str, Any] = dict(session=scope.session, pair=row.pair_id, arm=row.arm,
                                 attempt=row.technical_attempt, available=False)
    directory = scope.output / row.block / "repair"
    if not (directory / "guidance.json").exists():
        if row.validity == "valid":
            raise ValueError("missing repair guidance")
        return result
    guide = _read(directory / "guidance.json")
    events = _read(directory / "repair-record.json")["events"]
    turns = guide["turns"]
    programs = {e["round"]: e for e in events if e["kind"] == "program"}
    checks = {e["round"]: e for e in events if e["kind"] == "check"}
    asks = {e["event_id"]: e["round"] for e in events if e["kind"] == "ask"}
    ordered = []
    for turn in turns:
        n = asks[turn["event_id"]]
        g2 = checks.get(n)
        basis = programs.get(n, {}).get("basis") or {}
        ordered.append(dict(
            round=n, query=turn["query"], marker=turn["marker"], edits=turn["edits"],
            recheck=basis.get("recheck", []), accepted=turn["accepted"],
            citations=turn["cited"] + turn.get("submit_cited", []),
            g2=None if not g2 else {k: g2[k] for k in ("decision", "reason", "removed", "added", "retained")}))
    result.update(available=True, turns=ordered, queries=guide["queries_used"],
                  hits=sum((t["query"] or {}).get("status") == "hit" for t in turns),
                  citations=sum(len(t["citations"]) for t in ordered),
                  skill_executions=sum(len(t["skills"]) for t in turns))
    return result


def _group(group: GroupReport) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(group.payload())
    summary = group.paired
    if summary is None:
        raise ValueError("no sealed group")
    data.update(conclusion="paired scores" if summary.effective else None,
                archive=str(group.archive), pin=str(group.pin), paired_rate=summary.paired_rate,
                behavior=[_behavior(r) for r in group.rows], primary=group.plan.profile.primary,
                aggregate=group.plan.profile.aggregate, order=asdict(group.plan.plan.order))
    data["routes"] = [asdict(arm) for arm in group.plan.plan.arms]
    data["profile"] = asdict(group.plan.profile)
    for pair, result in zip(data["pairs"], summary.pairs, strict=True):
        pair["sessions"] = {slot.arm: [r.attempt.scope.session for r in slot.attempts]
                            for slot in result.slots}
    for a, arm, share in zip(data["arms"], summary.arms, group.plan.plan.allocation.shares, strict=True):
        rows = [r for r in data["behavior"] if r["arm"] == arm.arm and r["available"]]
        behavior = {k: sum(r[k] for r in rows) if rows else None
                    for k in ("queries", "hits", "citations", "skill_executions")}
        behavior["recorded_attempts"] = len(rows)
        standalone = None if arm.unknown or share.actual is None else asdict(arm.known_cost + share.actual)
        a.update(needed_rate=arm.needed_rate, failure_rate=arm.failure_rate, standalone=standalone,
                 no_repair_rate=arm.no_repair_rate, behavior=behavior)
    return data


def rescore_row(row: ResultRow, assets: AssetSet, score_runner: ScoreRunner,
                root: Path) -> Reference:
    """Independently rescore one sealed E2 row in a fresh output directory.

    Rebuilds the sealed handoff from the row's own ``handoff.json`` and runs
    the official scorer against the supplied assets and runner; the returned
    receipt is the entry ``compile_evaluation`` expects in ``Audits.rescores``.
    """
    scope = row.attempt.scope
    before = row.score_ref
    if before is None:
        raise ValueError("row has no official score to rescore")
    handoff_path = checked_path(scope.output / row.block / "handoff.json")
    raw = handoff_path.read_bytes()
    item = json.loads(raw)
    refs = item["references"]
    handoff = SealedHandoff(
        "SEALED", "", str(handoff_path), sha256(raw).hexdigest(),
        refs["final_gds"]["path"], item["final_gds_sha256"],
        refs["final_drc"]["path"], item["final_drc_sha256"],
        item["verification_id"], item["parent_digest"], item["event_id"], item["baseline"],
        (), item["dependencies"],
    )
    destination = checked_path(root) / scope.session
    audit = score_handoff(assets, handoff, destination, run=score_runner)
    if audit.status != "SCORED" or not audit.audit_path or not audit.official_score_path:
        raise ValueError(f"independent rescore failed: {audit.reason}")
    if (audit.official_score_sha256 != before.sha256
            or checked_path(Path(audit.official_score_path)) == before.path):
        raise ValueError("rescore does not reproduce the official score")
    path = checked_path(Path(audit.audit_path))
    return Reference(path, sha256(path.read_bytes()).hexdigest())


def _audit(row: ResultRow, ref: Reference) -> dict[str, Any]:
    scope = row.attempt.scope
    root = ref.path.parent
    if not row.score_ref or root.name != scope.session or ref.path.name != "score_audit.json":
        raise ValueError("foreign rescore")
    for path in (ref.path, root / "official_score.json", root / "score.log", root / "result.json"):
        if not checked_path(path).is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"missing or non-independent rescore file {path}")
    if sha256(checked_path(ref.path).read_bytes()).hexdigest() != ref.sha256:
        raise ValueError("changed rescore receipt")
    audit = _read(ref.path)
    original = _read(scope.output / "score/score_audit.json")
    script = checked_path(Path(original["command"][1]))
    if not script.is_file() or sha256(script.read_bytes()).hexdigest() != original["inputs"]["score_script"]:
        raise ValueError("score script changed")
    output = root / "official_score.json"
    log = root / "score.log"
    expected = dict(original, destination=str(root), log_path=str(log),
                    log_sha256=sha256(checked_path(log).read_bytes()).hexdigest(),
                    command=[*original["command"][:-1], str(output)], official_score_path=str(output))
    repeat = dict(path=str(output), sha256=row.score_ref.sha256)
    result = dict(_read(scope.output / "result.json"), audit_score_ref=repeat)
    if (_bytes(audit) != _bytes(expected) or _bytes(_read(root / "result.json")) != _bytes(result)
            or checked_path(output).read_bytes() != checked_path(row.score_ref.path).read_bytes()):
        raise ValueError("rescore evidence differs")
    return dict(session=scope.session, receipt=asdict(ref), **audit)


def _isolation(row: ResultRow, ref: Reference, *, formal: bool = False) -> dict[str, Any]:
    scope = row.attempt.scope
    digest = sha256(row.payload()).hexdigest()
    src = scope.source(digest)
    path = checked_path(ref.path)
    if (not path.is_file() or path.stat().st_nlink != 1 or path.parent.name != scope.session
            or path.name != "a14.json" or sha256(path.read_bytes()).hexdigest() != ref.sha256):
        raise ValueError("unregistered isolation evidence")
    record = _read(path)
    problems = record["denials"]
    expected = {"learn", "wide", "selection", "dispute", "skill_evidence", "skill_call"}
    if (not isinstance(problems, dict) or set(problems) != expected
            or not all(isinstance(value, str) for value in problems.values())):
        raise ValueError("incomplete isolation checks")
    if (record["system"] != SYSTEM_NAME
            or (record["controlled"], record["formal"]) != ((False, True) if formal else (True, False))
            or record["session"] != scope.session or record["row"] != digest or record["source"] != src.seal_id
            or record["before"] != record["after"] or not re.fullmatch("[0-9a-f]{64}", record["before"])
            or problems["wide"] != "invalid or non-development Explore context"
            or problems["skill_call"] != f"skill {src.seal_id!r} is not authorized for this run"):
        raise ValueError("inconsistent A14 evidence")
    purposes = ("learn", "selection", "dispute", "skill_evidence")
    for source in (scope.source(), src):
        permit = LearningPermit(source.seal_id, purposes, async_transfer=True)
        for purpose in purposes:
            decision = admit_learning(source, purpose, (permit,))
            context = "source cannot flow back: " if purpose in ("learn", "dispute") else ""
            if decision.admitted or decision.source_ref or problems[purpose] != context + decision.reason:
                raise ValueError(f"A14 provenance mismatch for {purpose}")
    return dict(receipt=asdict(ref), **record)


def _locate(group: GroupReport) -> str:
    """Read only registered paths. Never use the damaged summary to locate a file."""
    plan = group.plan
    plan.audit()
    base = plan.registry.archive / plan.ref.key
    pins = plan.registry.pins / (plan.ref.key + ".attempts")
    reported = {r.attempt.scope.session: r for r in group.rows}
    for pin in sorted(checked_path(pins).iterdir()):
        session = pin.name
        if not re.fullmatch("[0-9a-f]{64}", session):
            return f"unexpected attempt {session}"
        entry = base / "attempts" / session
        if not checked_path(entry).is_file():
            return f"missing attempt {session}"
        raw = entry.read_bytes()
        if checked_path(pin).read_bytes() != sha256(raw).hexdigest().encode():
            return f"changed attempt {session}"
        proof = json.loads(raw)
        label = f"{proof['pair']} {proof['arm']} #{proof['number']} {session}"
        if session not in reported:
            return f"missing row {label}"
        scope = reported[session].attempt.scope
        if scope.frozen != plan:
            return f"foreign row {label}"
        scope.verify()
        for name, digest in proof["files"]:
            path = scope.output / name
            if (not path.is_relative_to(scope.output) or ".." in path.parts
                    or not checked_path(path).is_file() or sha256(path.read_bytes()).hexdigest() != digest):
                return f"missing or changed {name} at {label}"
        try:
            reported[session].verify(plan)
        except (ValueError, OSError, LookupError, TypeError) as exc:
            return f"{label} {exc}"
    return "group registration or summary"


def _verify(e2: ExperimentReport, views: BranchViews) -> None:
    try:
        e2.verify(views)
    except (ValueError, OSError, LookupError, TypeError) as exc:
        for group in e2.groups:
            try:
                group.verify(views)
            except (ValueError, OSError, LookupError, TypeError) as cause:
                try:
                    location = _locate(group)
                except (ValueError, OSError, LookupError, TypeError) as failure:
                    location = str(failure)
                raise ValueError(f"{group.mode} {location} ({cause})") from exc
        raise ValueError(f"invalid E2 registration ({exc})") from exc


def compile_evaluation(e2: ExperimentReport, learning: BranchViews, audits: Audits,
                       *, formal: bool = False) -> EvaluationBundle:
    _verify(e2, learning)
    if e2.formal is not formal or e2.controlled is formal:
        raise ValueError("experiment registration differs from the report mode")
    split = e2.groups[0].plan.plan.split
    if audits.exposures != split.exposures:
        raise ValueError("missing exposure disclosure")
    rows = [r for g in e2.groups for r in g.rows]
    valid = [r for r in rows if r.validity == "valid"]
    protected = tuple(p for g in e2.groups for p in (g.plan.registry.archive, g.plan.registry.pins))
    prefix = Path(_read(learning.wide.registration)["path"])
    inputs = tuple(p for g in e2.groups for p in g.plan.registry.protected)
    check_locations(tuple(r.path.parent for r in (*audits.rescores, *audits.isolation)),
                    (*protected, *inputs, learning.release.parent, prefix.parent, Path(_read(prefix)["memory"])))
    isolation = [_isolation(r, ref, formal=formal) for r, ref in zip(rows, audits.isolation, strict=True)]
    checks = [_audit(r, ref) for r, ref in zip(valid, audits.rescores, strict=True)]
    first, second = e2.groups
    learning_paid = first.plan.plan.allocation.execution_actual
    if not learning_paid:
        raise ValueError("missing development charges")
    repair = first.paid + second.paid
    unknown = sum(a.unknown for g in e2.groups for a in g.accounts)
    mode = "official" if formal else "controlled"
    data = dict(system=SYSTEM_NAME, experiment="E2", controlled=not formal, formal=formal, prefix=e2.prefix,
                signoff=dict(official_acceptance=False,
                             provider="deepseek" if formal else "recorded", skills=False,
                             calibration=mode, scoring=mode, a14=mode,
                             manifests=[asdict(g.plan.ref) for g in e2.groups],
                             learning_registration=learning.wide.policy_digest),
                difference="D - W", groups=[_group(g) for g in e2.groups],
                learning=_learning(learning, formal=formal),
                audits=dict(exposures=[asdict(e) for e in split.exposures], contacts=split.contacts,
                            unseen=split.unseen, rescores=checks, isolation=isolation),
                cost=dict(rescore_calls=len(checks), repair=asdict(repair), unknown=unknown, learning=asdict(learning_paid),
                          execution=asdict(learning_paid + repair) if not unknown else None))
    return EvaluationBundle(_bytes(data))
