"""L99: settle one textual experience and replay it offline."""

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast

from rsi_eda.memory.binding import Binding
from rsi_eda.memory.commit import CommitRequest, Settlement
from rsi_eda.memory.coordinator import CoordinatorPolicy, coordinate
from rsi_eda.memory.eligibility import (
    LearningPermit,
    SealedSource,
    admit_learning,
    provenance_problem,
)
from rsi_eda.memory.evidence import (
    EvidenceArchive,
    EvidenceFact,
    EvidenceProblem,
    EvidenceReview,
    resolve_evidence,
)
from rsi_eda.memory.g3 import ExperimentProtocol, G3Decision, review_claims
from rsi_eda.memory.learn import (
    Claim,
    ClaimKind,
    Operation,
    Proposal,
    SealedTask,
)
from rsi_eda.memory.objects import ObjectError, ObjectStore, safe_path
from rsi_eda.memory.request import canonical_bytes, canonical_digest, identify_request
from rsi_eda.memory.revision import (
    FactRegistry,
    Revision,
    revision_to_bytes,
    revision_to_json,
    validate_revision,
)
from rsi_eda.memory.writer import WriterPolicy

_EVENT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_OPERATIONS = frozenset({"add", "refine", "merge", "dispute", "no_update"})
_CLAIM_KINDS = frozenset(
    {"positive", "negative", "counterexample", "general_fix", "causal"}
)


@dataclass(frozen=True)
class SettlementPolicy:
    publisher: str
    writer: WriterPolicy
    coordinator: CoordinatorPolicy
    registry: FactRegistry
    archive: EvidenceArchive
    permits: tuple[LearningPermit, ...] = ()
    protocol: ExperimentProtocol | None = None


@dataclass(frozen=True)
class SettlementProposal:
    proposal: Proposal
    revision: Revision | None = None


@dataclass(frozen=True)
class ReplayContext:
    archive: EvidenceArchive
    permits: tuple[LearningPermit, ...]
    registry: FactRegistry
    protocol: ExperimentProtocol | None = None


@dataclass(frozen=True)
class ReplayReport:
    ok: bool
    event_id: str
    first_mismatch: str
    checked: tuple[str, ...]


def _event_id(sealed_task: SealedTask, proposal: Proposal) -> str:
    payload = {
        "task_id": sealed_task.task_id,
        "run_id": sealed_task.run_id,
        "revision": sealed_task.revision,
        "operation": proposal.operation,
        "reason": proposal.reason,
        "citations": list(proposal.citations),
        "claims": [
            {
                "text": claim.text,
                "kind": claim.kind,
                "scope": claim.scope,
                "uses_deletion": claim.uses_deletion,
                "uses_fixed_coordinate": claim.uses_fixed_coordinate,
                "causal_without_control": claim.causal_without_control,
            }
            for claim in proposal.claims
        ],
    }
    return "settle-" + canonical_digest(payload)[:16]


def _record_path(root: Path, event_id: str) -> Path:
    if not _EVENT_ID.fullmatch(event_id):
        raise ValueError(f"invalid event id {event_id!r}")
    return safe_path(root, f"audit/settlements/{event_id}.json")


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_record(root: Path, event_id: str, payload: dict[str, object]) -> None:
    path = _record_path(root, event_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _record_path(root, event_id)
    raw = canonical_bytes(payload)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(
                f"settlement record {event_id!r} already exists with different bytes"
            )
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(
                f"settlement record {event_id!r} already exists with different bytes"
            ) from None
        return
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.read_bytes() != raw:
        raise ValueError("settlement record read-back mismatch")
    _fsync_dir(path.parent)


def _proposal_json(proposal: Proposal) -> dict[str, object]:
    return {
        "admitted": proposal.admitted,
        "operation": proposal.operation,
        "reason": proposal.reason,
        "task_id": proposal.task_id,
        "run_id": proposal.run_id,
        "revision": proposal.revision,
        "scope": proposal.scope,
        "prohibitions": list(proposal.prohibitions),
        "recheck": list(proposal.recheck),
        "citations": list(proposal.citations),
        "claims": [
            {
                "text": claim.text,
                "kind": claim.kind,
                "scope": claim.scope,
                "uses_deletion": claim.uses_deletion,
                "uses_fixed_coordinate": claim.uses_fixed_coordinate,
                "causal_without_control": claim.causal_without_control,
            }
            for claim in proposal.claims
        ],
        "calls": proposal.calls,
        "budget": proposal.budget,
        "view_id": proposal.view_id,
    }


def _review_json(review: EvidenceReview) -> dict[str, object]:
    return {
        "facts": [
            {
                "evidence_id": fact.evidence_id,
                "run_id": fact.run_id,
                "task_id": fact.task_id,
                "revision": fact.revision,
                "attempt_id": fact.attempt_id,
                "outcome": fact.outcome,
                "hard_status": fact.hard_status,
                "action": fact.action,
                "interval": None if fact.interval is None else list(fact.interval),
                "unit": fact.unit,
                "rule_bundle": fact.rule_bundle,
                "input_sha256": fact.input_sha256,
                "candidate_sha256": fact.candidate_sha256,
                "report_sha256": fact.report_sha256,
            }
            for fact in review.facts
        ],
        "problems": [
            {"ref": item.ref, "code": item.code, "detail": item.detail}
            for item in review.problems
        ],
        "publishable": review.publishable,
    }


def _record_payload(
    event_id: str,
    request: CommitRequest,
    sealed_task: SealedTask,
    evidence: EvidenceReview,
    decision: G3Decision,
    revision: Revision | None,
    policy: SettlementPolicy,
) -> dict[str, object]:
    return {
        "format_version": 1,
        "event_id": event_id,
        "request_digest": request.identity.request_digest,
        "original_base": request.identity.original_base,
        "sealed_task": {
            "task_id": sealed_task.task_id,
            "run_id": sealed_task.run_id,
            "revision": sealed_task.revision,
            "origin": sealed_task.origin,
            "split": sealed_task.split,
            "sealed": sealed_task.sealed,
            "evidence": list(sealed_task.evidence),
        },
        "proposal": _proposal_json(request.proposal),
        "evidence": _review_json(evidence),
        "g3": json.loads(canonical_bytes(decision)),
        "protocol_digest": canonical_digest(policy.protocol),
        "revision": None if revision is None else revision_to_json(revision),
        "revision_digest": (
            None
            if revision is None
            else sha256(revision_to_bytes(revision)).hexdigest()
        ),
    }


def _denied(
    event_id: str,
    binding: Binding,
    reason: str,
    candidate_digest: str | None = None,
) -> Settlement:
    return Settlement(
        status="DENIED",
        event_id=event_id,
        request_digest="",
        commit_id=None,
        snapshot_id=None,
        replayed=False,
        reason=reason,
        base_commit=binding.commit_id,
        candidate_digest=candidate_digest,
        attempt=1,
    )


def _proposal_binding_problem(
    sealed_task: SealedTask, proposal: Proposal
) -> str | None:
    if not sealed_task.sealed or sealed_task.terminal is None:
        return "task terminal is not sealed; runtime cannot settle it"
    if not proposal.admitted:
        return "learn proposal is not admitted"
    if proposal.operation not in _OPERATIONS:
        return "learn proposal operation is unknown"
    if any(claim.kind not in _CLAIM_KINDS for claim in proposal.claims):
        return "learn proposal claim kind is unknown"
    if proposal.task_id != sealed_task.task_id or proposal.revision != sealed_task.revision:
        return "learn proposal is not bound to the sealed task and revision"
    if proposal.run_id != sealed_task.run_id:
        return "learn proposal run does not match the sealed task"
    if any(ref not in sealed_task.evidence for ref in proposal.citations):
        return "learn proposal cites evidence outside the sealed task"
    return None


def _evidence_binding_problem(
    sealed_task: SealedTask, evidence: EvidenceReview
) -> str | None:
    for fact in evidence.facts:
        if (
            fact.task_id != sealed_task.task_id
            or fact.run_id != sealed_task.run_id
            or fact.revision != sealed_task.revision
        ):
            return (
                f"evidence {fact.evidence_id} is not bound to sealed task "
                f"{sealed_task.task_id}"
            )
    return None


def settle_one(
    binding: Binding,
    sealed_task: SealedTask,
    proposal: SettlementProposal,
    store: ObjectStore,
    policy: SettlementPolicy,
) -> Settlement:
    learn_proposal = proposal.proposal
    event_id = _event_id(sealed_task, learn_proposal)
    revision = proposal.revision
    candidate_digest = (
        None
        if revision is None
        else sha256(revision_to_bytes(revision)).hexdigest()
    )
    if binding.status != "LOADED" or binding.commit_id is None:
        return _denied(
            event_id,
            binding,
            "binding is not loaded with a commit; nothing can be settled",
            candidate_digest,
        )
    source = SealedSource(
        seal_id=sealed_task.task_id,
        origin=sealed_task.origin,
        split=sealed_task.split,
        sealed=sealed_task.sealed,
    )
    problem = provenance_problem(source)
    if problem is not None:
        return _denied(
            event_id, binding, f"source cannot flow back: {problem}", candidate_digest
        )
    purpose = "dispute" if learn_proposal.operation == "dispute" else "learn"
    admitted = admit_learning(source, purpose, policy.permits)
    if not admitted.admitted:
        return _denied(
            event_id,
            binding,
            f"source is not permitted for {purpose}: {admitted.reason}",
            candidate_digest,
        )
    if not learn_proposal.admitted:
        return Settlement(
            status="REJECTED",
            event_id=event_id,
            request_digest="",
            commit_id=None,
            snapshot_id=None,
            replayed=False,
            reason="learn proposal is not admitted",
            base_commit=binding.commit_id,
            candidate_digest=candidate_digest,
            attempt=1,
        )
    binding_problem = _proposal_binding_problem(sealed_task, learn_proposal)
    if binding_problem is not None:
        return Settlement(
            status="REJECTED",
            event_id=event_id,
            request_digest="",
            commit_id=None,
            snapshot_id=None,
            replayed=False,
            reason=binding_problem,
            base_commit=binding.commit_id,
            candidate_digest=candidate_digest,
            attempt=1,
        )
    evidence = resolve_evidence(sealed_task.evidence, policy.archive, policy.permits)
    evidence_problem = _evidence_binding_problem(sealed_task, evidence)
    if evidence_problem is not None:
        return Settlement(
            status="REJECTED",
            event_id=event_id,
            request_digest="",
            commit_id=None,
            snapshot_id=None,
            replayed=False,
            reason=evidence_problem,
            base_commit=binding.commit_id,
            candidate_digest=candidate_digest,
            attempt=1,
        )
    decision = review_claims(learn_proposal, evidence, policy.protocol)
    identity = identify_request(
        event_id, learn_proposal, binding.commit_id, evidence
    )
    request = CommitRequest(
        identity=identity,
        publisher=policy.publisher,
        policy=policy.writer,
        registry=policy.registry,
        proposal=learn_proposal,
        evidence=evidence,
        revision=revision,
        candidate_digest=candidate_digest or "",
    )
    _write_record(
        store.root,
        event_id,
        _record_payload(
            event_id, request, sealed_task, evidence, decision, revision, policy
        ),
    )
    return coordinate(
        store,
        request,
        decision,
        policy.coordinator,
        archive=policy.archive,
        permits=policy.permits,
    )


def _str(data: dict[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _int(data: dict[str, object], key: str) -> int:
    value = data.get(key)
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _str_list(data: dict[str, object], key: str) -> tuple[str, ...]:
    value = data.get(key)
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in cast(list[object], value)
    ):
        raise ValueError(f"{key} must be a string array")
    return tuple(cast(list[str], value))


def _proposal_from_json(data: dict[str, object]) -> Proposal:
    operation = _str(data, "operation")
    if operation not in _OPERATIONS:
        raise ValueError("unknown operation")
    raw_claims = data.get("claims")
    if not isinstance(raw_claims, list):
        raise ValueError("claims must be an array")
    claims: list[Claim] = []
    for item in cast(list[object], raw_claims):
        if not isinstance(item, dict):
            raise ValueError("claim must be an object")
        claim = cast(dict[str, object], item)
        kind = _str(claim, "kind")
        if kind not in _CLAIM_KINDS:
            raise ValueError("unknown claim kind")
        uses_deletion = claim.get("uses_deletion")
        uses_fixed = claim.get("uses_fixed_coordinate")
        causal = claim.get("causal_without_control")
        if (
            type(uses_deletion) is not bool
            or type(uses_fixed) is not bool
            or type(causal) is not bool
        ):
            raise ValueError("claim flags must be boolean")
        claims.append(
            Claim(
                text=_str(claim, "text"),
                kind=cast(ClaimKind, kind),
                scope=_str(claim, "scope"),
                uses_deletion=uses_deletion,
                uses_fixed_coordinate=uses_fixed,
                causal_without_control=causal,
            )
        )
    admitted = data.get("admitted")
    if type(admitted) is not bool:
        raise ValueError("admitted must be boolean")
    return Proposal(
        admitted=admitted,
        operation=cast(Operation, operation),
        reason=_str(data, "reason"),
        task_id=_str(data, "task_id"),
        run_id=_str(data, "run_id"),
        revision=_int(data, "revision"),
        scope=_str(data, "scope"),
        prohibitions=_str_list(data, "prohibitions"),
        recheck=_str_list(data, "recheck"),
        citations=_str_list(data, "citations"),
        claims=tuple(claims),
        calls=_int(data, "calls"),
        budget=_int(data, "budget"),
        view_id=_str(data, "view_id"),
    )


def _review_from_json(data: dict[str, object]) -> EvidenceReview:
    raw_facts = data.get("facts")
    raw_problems = data.get("problems")
    publishable = data.get("publishable")
    if (
        not isinstance(raw_facts, list)
        or not isinstance(raw_problems, list)
        or type(publishable) is not bool
    ):
        raise ValueError("evidence record is malformed")
    facts: list[EvidenceFact] = []
    for item in cast(list[object], raw_facts):
        if not isinstance(item, dict):
            raise ValueError("fact must be an object")
        fact = cast(dict[str, object], item)
        raw_interval = fact.get("interval")
        interval: tuple[int, int] | None = None
        if raw_interval is not None:
            if (
                not isinstance(raw_interval, list)
                or len(raw_interval) != 2
                or type(raw_interval[0]) is not int
                or type(raw_interval[1]) is not int
            ):
                raise ValueError("fact interval is invalid")
            interval = (raw_interval[0], raw_interval[1])
        raw_input_sha = fact.get("input_sha256", "")
        raw_candidate_sha = fact.get("candidate_sha256", "")
        raw_report_sha = fact.get("report_sha256")
        if (
            not isinstance(raw_input_sha, str)
            or not isinstance(raw_candidate_sha, str)
            or (raw_report_sha is not None and not isinstance(raw_report_sha, str))
        ):
            raise ValueError("fact digest fields are invalid")
        facts.append(
            EvidenceFact(
                evidence_id=_str(fact, "evidence_id"),
                run_id=_str(fact, "run_id"),
                task_id=_str(fact, "task_id"),
                revision=_int(fact, "revision"),
                attempt_id=_int(fact, "attempt_id"),
                outcome=_str(fact, "outcome"),
                hard_status=_str(fact, "hard_status"),
                action=_str(fact, "action"),
                interval=interval,
                unit=_str(fact, "unit"),
                rule_bundle=_str(fact, "rule_bundle"),
                input_sha256=raw_input_sha,
                candidate_sha256=raw_candidate_sha,
                report_sha256=raw_report_sha,
            )
        )
    problems: list[EvidenceProblem] = []
    for item in cast(list[object], raw_problems):
        if not isinstance(item, dict):
            raise ValueError("problem must be an object")
        problem = cast(dict[str, object], item)
        problems.append(
            EvidenceProblem(
                ref=_str(problem, "ref"),
                code=_str(problem, "code"),
                detail=_str(problem, "detail"),
            )
        )
    return EvidenceReview(
        facts=tuple(facts),
        problems=tuple(problems),
        publishable=publishable,
    )


def _mismatch(event_id: str, detail: str, checked: list[str]) -> ReplayReport:
    return ReplayReport(
        ok=False, event_id=event_id, first_mismatch=detail, checked=tuple(checked)
    )


def replay_settlement(
    store: ObjectStore,
    event_id: str,
    context: ReplayContext,
) -> ReplayReport:
    checked: list[str] = []
    if not _EVENT_ID.fullmatch(event_id):
        return ReplayReport(
            ok=False,
            event_id=event_id,
            first_mismatch="settlement record is missing or unreadable",
            checked=(),
        )
    try:
        raw = store.read_path(f"audit/settlements/{event_id}.json")
    except (ObjectError, ValueError, OSError):
        return ReplayReport(
            ok=False,
            event_id=event_id,
            first_mismatch="settlement record is missing or unreadable",
            checked=(),
        )
    try:
        parsed_record = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        return _mismatch(event_id, f"settlement record JSON is invalid: {exc}", checked)
    if not isinstance(parsed_record, dict):
        return _mismatch(event_id, "settlement record must be an object", checked)
    record = cast(dict[str, object], parsed_record)
    if record.get("format_version") != 1:
        return _mismatch(event_id, "settlement record format is unsupported", checked)
    if record.get("event_id") != event_id:
        return _mismatch(event_id, "settlement record event id does not match", checked)
    try:
        task_data = cast(dict[str, object], record["sealed_task"])
        proposal_data = cast(dict[str, object], record["proposal"])
        evidence_data = cast(dict[str, object], record["evidence"])
        if not (
            isinstance(task_data, dict)
            and isinstance(proposal_data, dict)
            and isinstance(evidence_data, dict)
        ):
            raise ValueError("record sections must be objects")
        proposal = _proposal_from_json(proposal_data)
        recorded_review = _review_from_json(evidence_data)
    except (KeyError, TypeError, ValueError) as exc:
        return _mismatch(event_id, f"settlement record is malformed: {exc}", checked)

    checked.append("source")
    task_id = ""
    task_run_id = ""
    task_revision = 0
    try:
        sealed_raw = task_data.get("sealed")
        if type(sealed_raw) is not bool:
            raise ValueError("sealed must be boolean")
        task_id = _str(task_data, "task_id")
        task_run_id = _str(task_data, "run_id")
        task_revision = _int(task_data, "revision")
        source = SealedSource(
            seal_id=task_id,
            origin=_str(task_data, "origin"),
            split=_str(task_data, "split"),
            sealed=sealed_raw,
        )
    except ValueError as exc:
        return _mismatch(event_id, f"source: {exc}", checked)
    problem = provenance_problem(source)
    if problem is not None:
        return _mismatch(event_id, f"source: {problem}", checked)
    purpose = "dispute" if proposal.operation == "dispute" else "learn"
    admitted = admit_learning(source, purpose, context.permits)
    if not admitted.admitted:
        return _mismatch(
            event_id, f"source permit: {admitted.reason}", checked
        )

    checked.append("evidence")
    try:
        evidence_refs = _str_list(task_data, "evidence")
    except ValueError as exc:
        return _mismatch(event_id, f"evidence refs invalid: {exc}", checked)
    recomputed_review = resolve_evidence(
        evidence_refs, context.archive, context.permits
    )
    for fact in recomputed_review.facts:
        if (
            fact.task_id != task_id
            or fact.run_id != task_run_id
            or fact.revision != task_revision
        ):
            return _mismatch(
                event_id,
                f"evidence {fact.evidence_id} is not bound to the recorded task",
                checked,
            )
    recomputed_plain = _review_json(recomputed_review)
    recorded_plain = _review_json(recorded_review)
    if recomputed_plain != recorded_plain:
        recorded_problems = cast(list[dict[str, object]], recorded_plain["problems"])
        recomputed_problems = cast(list[dict[str, object]], recomputed_plain["problems"])
        if recomputed_problems != recorded_problems:
            first = (
                recomputed_problems[0]
                if recomputed_problems
                else recorded_problems[0]
            )
            return _mismatch(
                event_id,
                f"evidence {first['ref']}: {first['code']}: {first['detail']}",
                checked,
            )
        recorded_facts = cast(list[dict[str, object]], recorded_plain["facts"])
        recomputed_facts = cast(list[dict[str, object]], recomputed_plain["facts"])
        if len(recorded_facts) != len(recomputed_facts):
            return _mismatch(
                event_id,
                f"evidence fact count differs: recorded {len(recorded_facts)}, "
                f"recomputed {len(recomputed_facts)}",
                checked,
            )
        for index, (left, right) in enumerate(zip(recorded_facts, recomputed_facts)):
            if left != right:
                return _mismatch(
                    event_id,
                    f"evidence fact[{index}]: {left.get('evidence_id')} differs",
                    checked,
                )
        return _mismatch(event_id, "evidence publishable state differs", checked)

    checked.append("protocol")
    recorded_protocol = record.get("protocol_digest")
    if recorded_protocol != canonical_digest(context.protocol):
        return _mismatch(event_id, "protocol digest differs", checked)

    checked.append("g3")
    recomputed_decision = review_claims(proposal, recomputed_review, context.protocol)
    recomputed_g3 = json.loads(canonical_bytes(recomputed_decision))
    recorded_g3 = record.get("g3")
    if recomputed_g3 != recorded_g3:
        if not isinstance(recorded_g3, dict):
            return _mismatch(event_id, "g3 field missing or malformed", checked)
        recorded_map = cast(dict[str, object], recorded_g3)
        recomputed_map = cast(dict[str, object], recomputed_g3)
        for field in ("outcome", "publishable", "verdicts", "g2_decisions", "reasons"):
            if recorded_map.get(field) != recomputed_map.get(field):
                return _mismatch(event_id, f"g3 field {field} differs", checked)
        return _mismatch(event_id, "g3 decision differs", checked)

    checked.append("revision")
    raw_revision = record.get("revision")
    if raw_revision is not None:
        if not isinstance(raw_revision, dict):
            return _mismatch(event_id, "revision record is malformed", checked)
        try:
            revision = validate_revision(
                cast(dict[str, object], raw_revision), context.registry, None
            )
        except ValueError as exc:
            return _mismatch(event_id, f"revision invalid: {exc}", checked)
        if (
            sha256(revision_to_bytes(revision)).hexdigest()
            != record.get("revision_digest")
        ):
            return _mismatch(event_id, "revision digest differs", checked)
        review_ids = {fact.evidence_id for fact in recomputed_review.facts}
        if not set(revision.evidence_refs) <= review_ids:
            return _mismatch(
                event_id,
                "revision cites evidence outside the recorded review",
                checked,
            )

    checked.append("request")
    original_base = record.get("original_base")
    if not isinstance(original_base, str):
        return _mismatch(event_id, "request: original base missing", checked)
    identity = identify_request(
        event_id, proposal, original_base, recomputed_review
    )
    if identity.request_digest != record.get("request_digest"):
        return _mismatch(event_id, "request digest differs", checked)

    return ReplayReport(
        ok=True, event_id=event_id, first_mismatch="", checked=tuple(checked)
    )
