"""Bind one locked candidate to coherent evidence, or refuse a verification."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol

from rsi_eda.physical.full_drc import BoundData, DrcEvidence, LayoutData

Status = Literal["VERIFIED", "UNVERIFIED", "INVALID"]
CheckStatus = Literal["PASSED", "REJECTED", "UNVERIFIED"]
_DIGEST = re.compile("[0-9a-f]{64}")


class CheckItem(Protocol):
    @property
    def status(self) -> CheckStatus: ...

    @property
    def details(self) -> tuple[str, ...]: ...


class HardChecksView(Protocol):
    """Structural view of hard checks for two- or multi-object layouts."""

    @property
    def parent_digest(self) -> str: ...

    @property
    def candidate(self) -> LayoutData: ...

    @property
    def objects(self) -> CheckItem: ...

    @property
    def authorization(self) -> CheckItem: ...

    @property
    def protection(self) -> CheckItem: ...

    @property
    def reachability(self) -> CheckItem: ...

    @property
    def partitions(self) -> CheckItem: ...

    @property
    def no_shorts(self) -> CheckItem: ...

    @property
    def status(self) -> CheckStatus: ...


@dataclass(frozen=True)
class MarkerFact:
    """A normalized position count extracted from a verified report."""

    rule: str
    key: str
    multiplicity: int


@dataclass(frozen=True)
class ActionRecord:
    """What produced the candidate.

    Synthetic samples bind their construction inputs. Block samples must bind
    the actual script bytes instead.
    """

    parent_digest: str
    revision: str
    inputs: str
    script_path: str | None = None
    script_sha256: str | None = None
    kind: Literal["synthetic", "block"] = "synthetic"

    @property
    def sha256(self) -> str:
        body = json.dumps(
            {
                "kind": self.kind,
                "parent_digest": self.parent_digest,
                "revision": self.revision,
                "inputs": self.inputs,
                "script_path": self.script_path,
                "script_sha256": self.script_sha256,
            },
            sort_keys=True,
        ).encode()
        return sha256(body).hexdigest()


@dataclass(frozen=True)
class Candidate:
    """The one candidate version whose bytes a verification may name."""

    parent_digest: str
    revision: str
    action: ActionRecord
    gds: BoundData


@dataclass(frozen=True)
class EvidenceSet:
    """Same-source evidence offered for one candidate and one accepted parent."""

    parent_digest: str
    parent_gds_sha256: str
    parent_report: DrcEvidence | None
    report: DrcEvidence | None
    hard_checks: HardChecksView | None
    catalog: tuple[str, ...]


@dataclass(frozen=True)
class Verification:
    """A verification record bound to one candidate byte digest and parent version.

    ``status`` describes whether this evidence set is coherent and readable.
    ``hard_status`` and ``hard_items`` carry M08's observed hard checks; the
    G2 decision (M12) consumes both without treating them as a commit permit.
    """

    status: Status
    reason: str
    parent_digest: str | None = None
    candidate_digest: str | None = None
    revision: str | None = None
    action_sha256: str | None = None
    verification_id: str | None = None
    report_sha256: str | None = None
    candidate_path: str | None = None
    report_path: str | None = None
    parent_verification_id: str | None = None
    parent_report_sha256: str | None = None
    parent_gds_sha256: str | None = None
    deck_sha256: str | None = None
    parent_deck_sha256: str | None = None
    candidate_facts: tuple[MarkerFact, ...] | None = None
    parent_facts: tuple[MarkerFact, ...] | None = None
    hard_status: CheckStatus | None = None
    hard_items: tuple[tuple[str, CheckStatus, tuple[str, ...]], ...] | None = None
    catalog: tuple[str, ...] | None = None

    @property
    def issued(self) -> bool:
        return self.status == "VERIFIED"

    @property
    def lock_digest(self) -> str:
        """Content identity covering every bound identity and evidence digest."""
        body = json.dumps(
            {
                "status": self.status,
                "reason": self.reason,
                "parent_digest": self.parent_digest,
                "candidate_digest": self.candidate_digest,
                "revision": self.revision,
                "action_sha256": self.action_sha256,
                "verification_id": self.verification_id,
                "report_sha256": self.report_sha256,
                "candidate_path": self.candidate_path,
                "report_path": self.report_path,
                "parent_verification_id": self.parent_verification_id,
                "parent_report_sha256": self.parent_report_sha256,
                "parent_gds_sha256": self.parent_gds_sha256,
                "deck_sha256": self.deck_sha256,
                "parent_deck_sha256": self.parent_deck_sha256,
                "candidate_facts": _facts(self.candidate_facts),
                "parent_facts": _facts(self.parent_facts),
                "hard_status": self.hard_status,
                "hard_items": (
                    None
                    if self.hard_items is None
                    else [
                        [name, state, list(details)]
                        for name, state, details in self.hard_items
                    ]
                ),
                "catalog": None if self.catalog is None else list(self.catalog),
            },
            sort_keys=True,
        ).encode()
        return sha256(body).hexdigest()


def _facts(items: tuple[MarkerFact, ...] | None) -> list[list[object]] | None:
    if items is None:
        return None
    return [[item.rule, item.key, item.multiplicity] for item in items]


def _same_layout(left: LayoutData, right: LayoutData) -> bool:
    return (
        left.top_cell == right.top_cell
        and left.dbu == right.dbu
        and left.layer == right.layer
        and left.datatype == right.datatype
        and dict(left.objects) == dict(right.objects)
    )


def _file_digest(path: Path) -> str | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _script_gap(action: ActionRecord) -> tuple[Status, str] | None:
    if not isinstance(action.kind, str) or action.kind not in ("synthetic", "block"):
        return "INVALID", "unknown action record kind"
    if action.kind == "block":
        if action.script_sha256 is None:
            return "UNVERIFIED", "missing script"
        if not isinstance(action.script_sha256, str) or not _DIGEST.fullmatch(
            action.script_sha256
        ):
            return "INVALID", "invalid script digest"
        if action.script_path is None or not action.script_path.strip():
            return "UNVERIFIED", "missing script"
        digest = _file_digest(Path(action.script_path))
        if digest is None:
            return "UNVERIFIED", "missing script"
        if digest != action.script_sha256:
            return "INVALID", "script digest mismatch"
        return None
    if action.script_sha256 is not None or action.script_path is not None:
        return "INVALID", "synthetic sample must bind construction inputs"
    if not isinstance(action.inputs, str) or not action.inputs.strip():
        return "INVALID", "missing construction inputs"
    return None


@dataclass(frozen=True)
class _ReportOutcome:
    status: Status
    reason: str
    verification_id: str | None = None
    report_sha256: str | None = None
    report_path: str | None = None
    facts: tuple[MarkerFact, ...] | None = None
    gds_sha256: str | None = None
    deck_sha256: str | None = None


def _verify_report(
    report: DrcEvidence | None,
    *,
    role: str,
    expected_gds: BoundData | None,
    expected_gds_sha256: str | None,
    catalog: tuple[str, ...],
) -> _ReportOutcome:
    if report is None:
        return _ReportOutcome("UNVERIFIED", f"missing {role} report")
    gds_digest = _file_digest(report.gds.path)
    if gds_digest is None:
        return _ReportOutcome("UNVERIFIED", f"missing {role} GDS")
    if gds_digest != report.gds.sha256:
        return _ReportOutcome("INVALID", f"{role} GDS bytes changed")
    if expected_gds is not None:
        if report.gds.sha256 != expected_gds.sha256:
            return _ReportOutcome("INVALID", f"{role} report bound to different GDS")
        if not _same_layout(report.gds.layout, expected_gds.layout):
            return _ReportOutcome("INVALID", f"{role} report layout differs from candidate")
    if expected_gds_sha256 is not None:
        if not isinstance(expected_gds_sha256, str) or not _DIGEST.fullmatch(
            expected_gds_sha256
        ):
            return _ReportOutcome("INVALID", f"invalid {role} GDS binding")
        if report.gds.sha256 != expected_gds_sha256:
            return _ReportOutcome("INVALID", f"{role} report bound to different GDS")
    if report.markers is None or report.status != "VERIFIED":
        return _ReportOutcome(
            "UNVERIFIED", f"{role} report unverified: {report.reason or 'missing markers'}"
        )
    if not isinstance(report.verification_id, str) or not report.verification_id.strip():
        return _ReportOutcome("UNVERIFIED", f"missing {role} verification id")
    report_sha256 = report.report_sha256
    if not isinstance(report_sha256, str) or not _DIGEST.fullmatch(report_sha256):
        return _ReportOutcome("UNVERIFIED", f"missing {role} report digest")
    path = report.report
    report_digest = _file_digest(path)
    if report_digest is None:
        return _ReportOutcome("UNVERIFIED", f"missing {role} report file")
    if report_digest != report_sha256:
        return _ReportOutcome("INVALID", f"{role} report changed")
    env = report.env
    if env.profile.scope != "full":
        return _ReportOutcome("UNVERIFIED", f"{role} scope insufficient")
    if not env.runnable:
        return _ReportOutcome("UNVERIFIED", f"{role} preflight incomplete: {env.gaps}")
    actual = env.actual
    deck_sha256 = actual.deck_sha256
    if not isinstance(deck_sha256, str) or not _DIGEST.fullmatch(deck_sha256):
        return _ReportOutcome("UNVERIFIED", f"missing {role} deck digest")
    if report.docker is not None:
        deck = report.docker.deck
    elif actual.deck_path:
        deck = Path(actual.deck_path)
    else:
        return _ReportOutcome("UNVERIFIED", f"missing {role} deck")
    deck_digest = _file_digest(deck)
    if deck_digest is None:
        return _ReportOutcome("UNVERIFIED", f"missing {role} deck")
    if deck_digest != deck_sha256:
        return _ReportOutcome("INVALID", f"{role} deck changed")
    if sorted(report.categories) != sorted(catalog):
        return _ReportOutcome("UNVERIFIED", f"incomplete or unexpected full catalog for {role}")
    facts = tuple(
        MarkerFact(marker.rule, marker.key, marker.multiplicity) for marker in report.markers
    )
    return _ReportOutcome(
        "VERIFIED",
        "",
        verification_id=report.verification_id,
        report_sha256=report_sha256,
        report_path=str(path),
        facts=facts,
        gds_sha256=report.gds.sha256,
        deck_sha256=deck_sha256,
    )


def bind(candidate: Candidate, evidence: EvidenceSet) -> Verification:
    """Issue a verification for one candidate only when all evidence is coherent."""
    verification_id: str | None = None
    report_sha256: str | None = None
    report_path: str | None = None
    parent_verification_id: str | None = None
    parent_report_sha256: str | None = None
    parent_gds_sha256: str | None = None
    deck_sha256: str | None = None
    parent_deck_sha256: str | None = None
    candidate_facts: tuple[MarkerFact, ...] | None = None
    parent_facts: tuple[MarkerFact, ...] | None = None
    hard_status: CheckStatus | None = None
    hard_items: tuple[tuple[str, CheckStatus, tuple[str, ...]], ...] | None = None
    catalog: tuple[str, ...] | None = None

    def refuse(status: Status, reason: str) -> Verification:
        return Verification(
            status=status,
            reason=reason,
            parent_digest=candidate.parent_digest,
            candidate_digest=candidate.gds.sha256,
            revision=candidate.revision,
            action_sha256=candidate.action.sha256,
            verification_id=verification_id,
            report_sha256=report_sha256,
            candidate_path=str(candidate.gds.path),
            report_path=report_path,
            parent_verification_id=parent_verification_id,
            parent_report_sha256=parent_report_sha256,
            parent_gds_sha256=parent_gds_sha256,
            deck_sha256=deck_sha256,
            parent_deck_sha256=parent_deck_sha256,
            candidate_facts=candidate_facts,
            parent_facts=parent_facts,
            hard_status=hard_status,
            hard_items=hard_items,
            catalog=catalog,
        )

    action = candidate.action
    if (
        not isinstance(action, ActionRecord)
        or not isinstance(candidate.parent_digest, str)
        or not candidate.parent_digest.strip()
        or not isinstance(candidate.revision, str)
        or not candidate.revision.strip()
        or not isinstance(action.parent_digest, str)
        or not isinstance(action.revision, str)
        or action.parent_digest != candidate.parent_digest
        or action.revision != candidate.revision
    ):
        return refuse("INVALID", "action record does not belong to candidate revision or parent")
    gap = _script_gap(action)
    if gap is not None:
        return refuse(gap[0], gap[1])

    gds_digest = _file_digest(Path(candidate.gds.path))
    if gds_digest is None:
        return refuse("UNVERIFIED", "missing candidate GDS")
    if gds_digest != candidate.gds.sha256:
        return refuse("INVALID", "candidate GDS bytes changed")

    if evidence.parent_digest != candidate.parent_digest:
        return refuse("INVALID", "parent version mismatch")

    raw_catalog = evidence.catalog
    if (
        not isinstance(raw_catalog, tuple)
        or not raw_catalog
        or any(not isinstance(name, str) or not name.strip() for name in raw_catalog)
        or len(set(raw_catalog)) != len(raw_catalog)
    ):
        return refuse("INVALID", "invalid rule catalog")
    catalog = raw_catalog

    cand = _verify_report(
        evidence.report,
        role="candidate",
        expected_gds=candidate.gds,
        expected_gds_sha256=None,
        catalog=catalog,
    )
    verification_id = cand.verification_id
    report_sha256 = cand.report_sha256
    report_path = cand.report_path
    candidate_facts = cand.facts
    deck_sha256 = cand.deck_sha256
    if cand.status != "VERIFIED":
        return refuse(cand.status, cand.reason)

    parent = _verify_report(
        evidence.parent_report,
        role="parent",
        expected_gds=None,
        expected_gds_sha256=evidence.parent_gds_sha256,
        catalog=catalog,
    )
    parent_verification_id = parent.verification_id
    parent_report_sha256 = parent.report_sha256
    parent_gds_sha256 = parent.gds_sha256
    parent_facts = parent.facts
    parent_deck_sha256 = parent.deck_sha256
    if parent.status != "VERIFIED":
        return refuse(parent.status, parent.reason)
    if parent.verification_id == cand.verification_id:
        return refuse("INVALID", "verification id reused across reports")

    hard = evidence.hard_checks
    if hard is None:
        return refuse("UNVERIFIED", "missing hard checks")
    if hard.parent_digest != candidate.parent_digest:
        return refuse("INVALID", "hard checks bound to another parent")
    if not _same_layout(hard.candidate, candidate.gds.layout):
        return refuse("INVALID", "hard checks bound to another candidate")
    items = (
        ("objects", hard.objects),
        ("authorization", hard.authorization),
        ("protection", hard.protection),
        ("reachability", hard.reachability),
        ("partitions", hard.partitions),
        ("no_shorts", hard.no_shorts),
    )
    hard_status = hard.status
    hard_items = tuple(
        (name, item.status, tuple(item.details)) for name, item in items
    )
    if hard_status == "UNVERIFIED":
        failed = [name for name, item in items if item.status == "UNVERIFIED"]
        detail = next(
            (item.details[0] for _, item in items
             if item.status == "UNVERIFIED" and item.details),
            "",
        )
        reason = "hard checks UNVERIFIED: " + ", ".join(failed)
        if detail:
            reason += f" ({detail})"
        return refuse("UNVERIFIED", reason)

    return Verification(
        status="VERIFIED",
        reason="",
        parent_digest=candidate.parent_digest,
        candidate_digest=candidate.gds.sha256,
        revision=candidate.revision,
        action_sha256=candidate.action.sha256,
        verification_id=verification_id,
        report_sha256=report_sha256,
        candidate_path=str(candidate.gds.path),
        report_path=report_path,
        parent_verification_id=parent_verification_id,
        parent_report_sha256=parent_report_sha256,
        parent_gds_sha256=parent_gds_sha256,
        deck_sha256=deck_sha256,
        parent_deck_sha256=parent_deck_sha256,
        candidate_facts=candidate_facts,
        parent_facts=parent_facts,
        hard_status=hard_status,
        hard_items=hard_items,
        catalog=catalog,
    )
