"""Formal P prefix loading, frozen claim registration and claim selection.

Only accepted P prefixes (``prefix.json`` + ``index.json`` pins) are read via the
main-line restore API.  No live memory pointer is copied or advanced here, and
no claim means an honest STALLED with the unused balance preserved.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    ClaimSource,
    FormalClaim,
    FormalDesign,
    FormalEvidence,
    FormalPolicy,
    PrefixBinding,
    add_authorized,
    is_digest,
    proposition_problem,
)
from rsi_eda.memory.eligibility import LearningPermit, SealedSource, admit_learning
from rsi_eda.memory.request import canonical_digest
from rsi_eda.wide.prefix import Prefix, restore_prefix

_CLAIM_KEYS = frozenset({
    "claim_id", "origin", "prefix", "source", "proposition", "metric", "rule_bundle",
    "layer", "roles", "scope", "action", "expected", "opening_revision", "evidence",
    "permits", "authorization", "experience_id",
})


@dataclass(frozen=True)
class FormalPrefix:
    ref: Path
    index: Path
    index_sha: str
    prefix: Prefix

    def state(self) -> dict[str, Any]:
        return self.prefix.state

    def binding(self) -> PrefixBinding:
        state = self.prefix.state
        return PrefixBinding(self.prefix.digest, self.index_sha,
                             str(state["commit"]), str(state["snapshot"]["sha256"]))


@dataclass(frozen=True)
class FormalSelection:
    claim: FormalClaim | None
    rejected: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]
    status: Literal["SELECTED", "STALLED"]
    prefix_digest: str
    index_sha: str
    commit: str
    snapshot: str

    @property
    def formal(self) -> Literal[True]:
        return True

    @property
    def controlled(self) -> Literal[False]:
        return False


def _read_json(raw: bytes, label: str) -> object:
    try:
        return json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError(f"invalid {label} JSON") from None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate key")
    return data


def _dict(value: object, keys: frozenset[str], label: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"invalid {label} fields")
    return {str(key): item for key, item in value.items()}


def _str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def _bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def load_formal_prefix(ref: Path, expected_digest: str, index_sha: str) -> FormalPrefix:
    """Read an accepted P through ``restore_prefix`` with an independently frozen index pin."""
    if (not isinstance(ref, Path) or not ref.is_absolute() or ref.name != "prefix.json"
            or ref.is_symlink() or ref.resolve() != ref
            or not is_digest(expected_digest) or not is_digest(index_sha)):
        raise ValueError("formal prefix requires an absolute prefix.json and frozen digests")
    index = ref.parent / "index.json"
    if not index.is_file() or index.is_symlink() or index.resolve() != index:
        raise ValueError("missing formal P index")
    raw = index.read_bytes()
    if sha256(raw).hexdigest() != index_sha:
        raise ValueError("formal P index differs from its pin")
    data = _read_json(raw, "formal P index")
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("unsupported formal P index")
    stored_prefix = data.get("prefix")
    if (not isinstance(stored_prefix, str)
            or Path(stored_prefix).resolve() != ref.resolve()):
        raise ValueError("formal P index names another prefix")
    if data.get("digest") != expected_digest:
        raise ValueError("formal P prefix digest mismatch")
    prefix = restore_prefix(ref, expected_digest)
    state = prefix.state
    commit, snapshot = state.get("commit"), state.get("snapshot")
    if (not isinstance(commit, str) or not commit
            or not isinstance(snapshot, dict) or not isinstance(snapshot.get("sha256"), str)
            or not snapshot.get("sha256")):
        raise ValueError("incomplete formal P state")
    return FormalPrefix(ref, index, index_sha, prefix)


def prefix_claim_facts(prefix: FormalPrefix) -> dict[str, int]:
    """Count every visible claim source in P; v8-shaped P has only empty claim queues."""
    state = prefix.prefix.state
    batches = state.get("batches")
    if not isinstance(batches, list):
        raise ValueError("invalid formal P batches")
    counts = {"queues_claims": 0, "queues_disputes": 0, "queues_interactions": 0,
              "proposal_claims": 0}
    for batch in batches:
        if not isinstance(batch, dict) or not isinstance(batch.get("queues"), dict):
            raise ValueError("invalid formal P queues")
        queues = batch["queues"]
        for key, name in (("claims", "queues_claims"), ("disputes", "queues_disputes"),
                          ("interactions", "queues_interactions")):
            rows = queues.get(key, [])
            if not isinstance(rows, list):
                raise ValueError("invalid formal P queues")
            counts[name] += len(rows)
    try:
        index = _read_json(prefix.index.read_bytes(), "formal P index")
    except ValueError:
        raise
    if not isinstance(index, dict):
        raise ValueError("invalid formal P index")
    proposals = index.get("proposals", {})
    if not isinstance(proposals, dict):
        raise ValueError("invalid formal P proposals")
    for item in proposals.values():
        if isinstance(item, dict) and isinstance(item.get("claims"), list):
            counts["proposal_claims"] += len(item["claims"])
    return counts


def verify_claim_evidence(claim: FormalClaim) -> str:
    """Re-hash every frozen evidence artifact before run, selection or sealing."""
    if not claim.evidence:
        return "no frozen evidence"
    for item in claim.evidence:
        path = Path(item.path)
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            return f"evidence missing: {item.path}"
        try:
            raw = path.read_bytes()
        except OSError as exc:
            return f"evidence unreadable: {item.path}: {exc}"
        if sha256(raw).hexdigest() != item.sha256:
            return f"evidence changed: {item.path}"
    return ""


def _prefix_binding(item: object) -> PrefixBinding:
    data = _dict(item, frozenset({"digest", "index_sha", "commit", "snapshot"}),
                 "claim prefix binding")
    binding = PrefixBinding(
        _str(data["digest"], "prefix digest"),
        _str(data["index_sha"], "prefix index sha"),
        _str(data["commit"], "prefix commit"),
        _str(data["snapshot"], "prefix snapshot"),
    )
    binding.validate()
    return binding


def _source(item: object) -> ClaimSource:
    data = _dict(item, frozenset({"seal_id", "task_id", "input_digest", "split", "sealed"}),
                 "claim source")
    source = ClaimSource(
        _str(data["seal_id"], "source seal"),
        _str(data["task_id"], "source task"),
        _str(data["input_digest"], "source input digest"),
        _str(data["split"], "source split"),
        _bool(data["sealed"], "source sealed"),
    )
    source.validate()
    return source


def _scope(item: object) -> Interval:
    data = _dict(item, frozenset({"lo", "hi"}), "claim scope")
    low, high = _int(data["lo"], "scope lo"), _int(data["hi"], "scope hi")
    if low > high:
        raise ValueError("invalid claim scope")
    return Interval(low, high)


def _strings(item: object, count: int, label: str) -> tuple[str, ...]:
    rows = _list(item, label)
    if len(rows) != count or any(not isinstance(row, str) or not row for row in rows):
        raise ValueError(f"{label} must contain {count} strings")
    return tuple(str(row) for row in rows)


def _evidence(item: object) -> tuple[FormalEvidence, ...]:
    rows = _list(item, "claim evidence")
    if not rows:
        raise ValueError("formal claim needs frozen evidence digests")
    out: list[FormalEvidence] = []
    for row in rows:
        data = _dict(row, frozenset({"path", "sha256"}), "claim evidence")
        out.append(FormalEvidence(_str(data["path"], "evidence path"),
                                  _str(data["sha256"], "evidence sha256")))
    return tuple(out)


def _permits(item: object) -> tuple[LearningPermit, ...]:
    rows = _list(item, "claim permits")
    if not rows:
        raise ValueError("formal claim needs learning permits")
    out: list[LearningPermit] = []
    for row in rows:
        data = _dict(row, frozenset({"seal_id", "purposes", "async_transfer"}),
                     "claim permit")
        purposes = _strings(data["purposes"], len(_list(data["purposes"], "permit purposes")),
                            "permit purposes")
        out.append(LearningPermit(_str(data["seal_id"], "permit seal"), purposes,
                                  _bool(data["async_transfer"], "permit async transfer")))
    return tuple(out)


def _pair(values: tuple[str, ...]) -> tuple[str, str]:
    return (values[0], values[1])


def _claim(item: object, prefix: FormalPrefix, policy: FormalPolicy) -> FormalClaim:
    data = _dict(item, _CLAIM_KEYS, "formal claim")
    opening = data["opening_revision"]
    if opening is not None:
        opening = _int(opening, "opening revision")
    experience = data["experience_id"]
    if experience is not None:
        experience = _str(experience, "experience id")
    claim = FormalClaim(
        claim_id=_str(data["claim_id"], "claim id"),
        origin=_str(data["origin"], "claim origin"),
        prefix=_prefix_binding(data["prefix"]),
        source=_source(data["source"]),
        proposition=_str(data["proposition"], "claim proposition"),
        metric=_str(data["metric"], "claim metric"),
        rule_bundle=_str(data["rule_bundle"], "claim rule bundle"),
        layer=_int(data["layer"], "claim layer"),
        roles=_pair(_strings(data["roles"], 2, "claim roles")),
        scope=_scope(data["scope"]),
        action=_str(data["action"], "claim action"),
        expected=_pair(_strings(data["expected"], 2, "claim expected")),
        opening_revision=opening,
        evidence=_evidence(data["evidence"]),
        permits=_permits(data["permits"]),
        authorization=_str(data["authorization"], "claim authorization"),
        experience_id=experience,
    )
    claim.validate_static()
    if claim.roles[0] == claim.roles[1]:
        raise ValueError("claim roles must be distinct")
    if claim.expected not in (("clean", "clean"), ("clean", "violation"),
                              ("violation", "clean"), ("violation", "violation")):
        raise ValueError("invalid claim expected outcomes")
    if not claim.source.sealed:
        raise ValueError("claim source is not sealed")
    if claim.prefix != prefix.binding():
        raise ValueError("claim prefix binding mismatch")
    if claim.opening_revision is None and not (policy.allow_add
                                             and add_authorized(claim.authorization)):
        raise ValueError("opening revision required for non-add formal claim")
    decision = admit_learning(
        SealedSource(claim.source.seal_id, claim.origin, claim.source.split,
                     claim.source.sealed),
        "selection", claim.permits)
    if not decision.admitted:
        raise ValueError("claim source not permitted: " + decision.reason)
    problem = verify_claim_evidence(claim)
    if problem:
        raise ValueError(problem)
    return claim


def load_claim_registration(path: Path, prefix: FormalPrefix,
                            policy: FormalPolicy, *,
                            expected_sha256: str | None = None) -> ClaimRegistration:
    """Strictly parse one frozen pre-run claim registration bound to this P."""
    policy.validate()
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.resolve() != path):
        raise ValueError("formal claim registration must be an absolute file")
    raw = path.read_bytes()
    if expected_sha256 is not None:
        if not is_digest(expected_sha256) or sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("claim registration differs from its frozen pin")
    data = _read_json(raw, "claim registration")
    outer = _dict(data, frozenset({"version", "claims"}), "claim registration")
    version = _int(outer["version"], "registration version")
    if version != 1:
        raise ValueError("unsupported claim registration version")
    rows = _list(outer["claims"], "claim registration")
    claims = tuple(_claim(row, prefix, policy) for row in rows)
    registration = ClaimRegistration(version, claims)
    registration.validate()
    return registration


def select_formal_claim(prefix: FormalPrefix, registration: ClaimRegistration | None,
                        policy: FormalPolicy,
                        design: FormalDesign | None = None, *,
                        permits: tuple[LearningPermit, ...] | None = None,
                        authorization: str | None = None) -> FormalSelection:
    """Pick the first fully licensed claim that matches the registered design."""
    policy.validate()
    if design is not None:
        design.validate()
    rejected: list[tuple[str, str]] = []
    chosen: FormalClaim | None = None
    claims = registration.claims if registration is not None else ()
    if registration is not None:
        registration.validate()
    for claim in claims:
        reasons: list[str] = []
        if claim.prefix != prefix.binding():
            reasons.append("prefix binding mismatch")
        if not claim.source.sealed:
            reasons.append("source is not sealed")
        if permits is not None and any(permit not in permits for permit in claim.permits):
            reasons.append("claim permit not approved")
        if authorization is not None and claim.authorization != authorization:
            reasons.append("authorization mismatch")
        decision = admit_learning(
            SealedSource(claim.source.seal_id, claim.origin, claim.source.split,
                         claim.source.sealed),
            "selection", claim.permits if permits is None else permits)
        if not decision.admitted:
            reasons.append(decision.reason)
        problem = proposition_problem(claim.proposition)
        if problem:
            reasons.append(problem)
        evidence_problem = verify_claim_evidence(claim)
        if evidence_problem:
            reasons.append(evidence_problem)
        if claim.opening_revision is None and not (
                policy.allow_add and add_authorized(claim.authorization)):
            reasons.append("opening revision required")
        if design is not None:
            if claim.metric != design.metric:
                reasons.append("claim metric differs from design")
            if claim.action not in design.actions or claim.action != design.action:
                reasons.append("claim action not registered in design")
            if claim.expected != design.expected:
                reasons.append("claim expected outcomes differ from design")
            if claim.rule_bundle != design.rule_bundle:
                reasons.append("claim rule bundle differs from design")
            if design.budget_drc != policy.required_drc:
                reasons.append("design budget differs from policy")
            if not (claim.scope.lo <= design.scope.lo <= design.scope.hi <= claim.scope.hi):
                reasons.append("claim scope does not cover both registered arms")
        if reasons:
            rejected.append((claim.claim_id, "; ".join(reasons)))
        elif chosen is None:
            chosen = claim
    state = prefix.prefix.state
    snapshot = str(state["snapshot"]["sha256"])
    commit = str(state["commit"])
    if chosen is not None:
        return FormalSelection(chosen, tuple(rejected), (), "SELECTED",
                               prefix.prefix.digest, prefix.index_sha, commit, snapshot)
    facts = prefix_claim_facts(prefix)
    count = len(claims)
    missing = [
        "eligible claim",
        f"registered claims: {count}",
        "prefix claims: "
        f"queues={facts['queues_claims']} disputes={facts['queues_disputes']} "
        f"proposals={facts['proposal_claims']}",
    ]
    missing.extend(f"{claim_id}: {reason}" for claim_id, reason in rejected)
    return FormalSelection(None, tuple(rejected), tuple(missing), "STALLED",
                           prefix.prefix.digest, prefix.index_sha, commit, snapshot)


def claim_digest(claim: FormalClaim) -> str:
    return canonical_digest(claim)


def registration_digest(registration: ClaimRegistration) -> str:
    return canonical_digest(registration)
