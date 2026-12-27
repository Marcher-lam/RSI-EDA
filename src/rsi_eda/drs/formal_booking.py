"""Formal pair booking, repeat numbers, exclusive output and DRC reservation.

The ledger is in-process and offline.  Booking never starts a runtime or a
tool: a duplicate, misaligned or underfunded pair becomes a STALLED row with
zero reservation while the planned count and balance stay visible.  A STALLED
pair id stays recorded (no retry of the same registration).  One ledger serves
one registration digest; mixing registrations is refused.  After a publication
no further pair is booked against the same old P base (fail-closed barrier).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    FormalManifest,
    FormalPolicy,
    PairBooking,
)
from rsi_eda.drs.formal_source import FormalPrefix, registration_digest
from rsi_eda.memory.request import canonical_digest

_RESOURCES = ("drc", "api", "program", "preview", "measure", "sanity",
              "baseline", "rebuilds", "retries")


@dataclass
class FormalLedger:
    limit: int
    spent: int = 0
    held: int = 0
    registration: str = ""
    pairs: dict[str, str] = field(default_factory=dict)
    repeats: dict[str, tuple[int, ...]] = field(default_factory=dict)
    published: dict[str, str] = field(default_factory=dict)
    charges: list[dict[str, object]] = field(default_factory=list)
    rows: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("invalid formal DRC budget")

    @property
    def remaining(self) -> int:
        """Spendable balance: limit minus spent and outstanding held reserve."""
        return self.limit - self.spent - self.held

    def charge(self, amount: int = 1, *, side: str = "", stage: str = "",
               pair_id: str = "") -> None:
        if type(amount) is not int or amount <= 0 or amount > self.held:
            raise ValueError("formal DRC budget exhausted")
        self.held -= amount
        self.spent += amount
        self.charges.append(dict(resource="drc", side=side, stage=stage,
                                 pair_id=pair_id, amount=amount))

    def release_unused(self) -> None:
        """Return the unused reserve after a completed decision; held becomes 0."""
        self.held = 0

    def record_publication(self, pair_id: str, commit_id: str) -> None:
        if not pair_id or not commit_id:
            raise ValueError("invalid formal publication")
        self.published[pair_id] = commit_id

    def resources(self) -> dict[str, int]:
        values = {name: 0 for name in _RESOURCES}
        values["drc"] = self.spent
        return values

    def snapshot(self) -> dict[str, object]:
        by_stage = Counter(str(row["stage"]) for row in self.charges)
        by_side = Counter(str(row["side"]) for row in self.charges)
        resources = self.resources()
        return dict(
            limit=self.limit, spent=self.spent, held=self.held,
            remaining=self.remaining, registration=self.registration,
            pairs=dict(self.pairs),
            repeats={key: list(value) for key, value in self.repeats.items()},
            published=dict(self.published),
            resources=resources, by_stage=dict(by_stage), by_side=dict(by_side),
            charges=[dict(row) for row in self.charges],
            rows=[dict(row) for row in self.rows])


@dataclass(frozen=True)
class BookingResult:
    booking: PairBooking
    status: Literal["RESERVED", "STALLED"]
    reserved: int
    reason: str
    identity: str


def book_pair(registration: ClaimRegistration, booking: PairBooking,
              manifest: FormalManifest | None, policy: FormalPolicy,
              ledger: FormalLedger, prefix: FormalPrefix | None = None) -> BookingResult:
    """Validate the frozen manifest, repeat, exclusivity and balance, then reserve."""
    policy.validate()
    booking.validate()
    registration.validate()
    if ledger.remaining < 0 or ledger.spent < 0 or ledger.held < 0:
        raise ValueError("corrupt formal ledger")
    reg_digest = registration_digest(registration)

    def stalled(reason: str) -> BookingResult:
        identity = canonical_digest(
            (reg_digest, asdict(booking), manifest.digest if manifest is not None else "",
             0, reason))
        ledger.pairs.setdefault(booking.pair_id, identity)
        ledger.rows.append(dict(pair_id=booking.pair_id, claim_id=booking.claim_id,
                                repeat=booking.repeat, status="STALLED",
                                reserved=0, reason=reason, identity=identity))
        return BookingResult(booking, "STALLED", 0, reason, identity)

    claim = next((c for c in registration.claims if c.claim_id == booking.claim_id), None)
    if claim is None:
        return stalled("unknown claim")
    if ledger.registration and ledger.registration != reg_digest:
        return stalled("mixed formal registrations")
    if ledger.published:
        return stalled("prior publication requires a new accepted P")
    if manifest is None:
        return stalled("missing formal manifest")
    try:
        manifest.verify()
    except ValueError as exc:
        return stalled(f"invalid formal manifest: {exc}")
    if booking.manifest != manifest.digest:
        return stalled("manifest mismatch")
    if (manifest.prefix_digest != claim.prefix.digest
            or manifest.index_sha != claim.prefix.index_sha
            or manifest.registration_sha256 != reg_digest):
        return stalled("manifest binding mismatch")
    if booking.required_drc != policy.required_drc:
        return stalled("budget rule mismatch")
    if prefix is not None:
        if claim.prefix != prefix.binding():
            return stalled("prefix binding mismatch")
        state = prefix.prefix.state
        if (booking.base_commit != state["commit"]
                or booking.base_snapshot != state["snapshot"]["sha256"]):
            return stalled("base version mismatch")
        memory = Path(str(state["memory"])).resolve()
        if Path(booking.output).resolve().is_relative_to(memory):
            return stalled("output overlaps input memory")
    output = Path(booking.output)
    if output.exists() or output.is_symlink():
        return stalled("output not exclusive")
    if booking.pair_id in ledger.pairs:
        return stalled("duplicate pair")
    if booking.repeat > policy.max_repeats:
        return stalled("repeat exceeds policy")
    used = ledger.repeats.get(booking.claim_id, ())
    if booking.repeat in used:
        return stalled("duplicate repeat")
    required = policy.required_drc
    short = required - ledger.remaining
    if short > 0:
        return stalled(f"drc:{short}")
    identity = canonical_digest(
        (reg_digest, asdict(booking), manifest.digest, required, ""))
    ledger.registration = reg_digest
    ledger.pairs[booking.pair_id] = identity
    ledger.repeats[booking.claim_id] = (*used, booking.repeat)
    ledger.held += required
    ledger.rows.append(dict(pair_id=booking.pair_id, claim_id=booking.claim_id,
                            repeat=booking.repeat, status="RESERVED",
                            reserved=required, reason="", identity=identity))
    return BookingResult(booking, "RESERVED", required, "", identity)
