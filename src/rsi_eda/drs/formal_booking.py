"""Formal pair booking, repeat numbers, exclusive output and DRC reservation.

The ledger is in-process and offline.  Booking never starts a runtime or a
tool: a duplicate, misaligned or underfunded pair becomes a STALLED row with
zero reservation while the planned count and balance stay visible.
"""
from __future__ import annotations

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


@dataclass
class FormalLedger:
    limit: int
    spent: int = 0
    held: int = 0
    registration: str = ""
    pairs: dict[str, str] = field(default_factory=dict)
    repeats: dict[str, tuple[int, ...]] = field(default_factory=dict)
    rows: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("invalid formal DRC budget")

    @property
    def remaining(self) -> int:
        return self.limit - self.spent - self.held

    def charge(self, amount: int = 1) -> None:
        if type(amount) is not int or amount <= 0 or amount > self.held:
            raise ValueError("formal DRC budget exhausted")
        self.held -= amount
        self.spent += amount

    def snapshot(self) -> dict[str, object]:
        return dict(limit=self.limit, spent=self.spent, held=self.held,
                    reserved=self.spent + self.held, remaining=self.limit - self.spent,
                    registration=self.registration, pairs=dict(self.pairs),
                    repeats={key: list(value) for key, value in self.repeats.items()},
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

    def stalled(reason: str) -> BookingResult:
        identity = canonical_digest(
            (registration_digest(registration), asdict(booking),
             manifest.digest if manifest is not None else "", 0, reason))
        ledger.pairs.setdefault(booking.pair_id, identity)
        ledger.rows.append(dict(pair_id=booking.pair_id, claim_id=booking.claim_id,
                                repeat=booking.repeat, status="STALLED",
                                reserved=0, reason=reason, identity=identity))
        return BookingResult(booking, "STALLED", 0, reason, identity)

    claim = next((c for c in registration.claims if c.claim_id == booking.claim_id), None)
    if claim is None:
        return stalled("unknown claim")
    if manifest is None:
        return stalled("missing formal manifest")
    try:
        manifest.verify()
    except ValueError as exc:
        return stalled(f"invalid formal manifest: {exc}")
    if booking.manifest != manifest.digest:
        return stalled("manifest mismatch")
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
        (registration_digest(registration), asdict(booking), manifest.digest,
         required, ""))
    ledger.registration = identity
    ledger.pairs[booking.pair_id] = identity
    ledger.repeats[booking.claim_id] = (*used, booking.repeat)
    ledger.held += required
    ledger.rows.append(dict(pair_id=booking.pair_id, claim_id=booking.claim_id,
                            repeat=booking.repeat, status="RESERVED",
                            reserved=required, reason="", identity=identity))
    return BookingResult(booking, "RESERVED", required, "", identity)
