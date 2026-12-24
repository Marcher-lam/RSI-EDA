"""Draft revision history: apply, undo, reset and reparent with cumulative limits."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from typing import Literal

from rsi_eda.core.geometry import Rect
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.draft import Move, translate
from rsi_eda.synthetic.pair import Pair, PairCase

OperationKind = Literal["apply", "undo", "reset", "reparent"]


@dataclass(frozen=True)
class EditOperation:
    """One history operation. Edits carry a move; reparent carries a geometry."""

    kind: OperationKind
    move: Move | None = None
    geometry: Pair | None = None


@dataclass(frozen=True)
class DraftState:
    """One editable draft lineage with a locked accepted parent and origin.

    ``history`` holds the active edit steps since the accepted parent.
    ``actions`` keeps every applied move ever made, including undone moves and
    moves made before a reset or reparent. ``log`` records the accepted
    operation sequence and ``rejections`` keeps refused attempts.
    """

    origin: PairCase
    accepted_parent: Pair
    accepted_digest: str
    geometry: Pair
    history: tuple[Move, ...]
    actions: tuple[Move, ...]
    sequence: int
    revision: str
    xor_limit_dbu2: int
    log: tuple[str, ...] = ()
    rejections: tuple[str, ...] = ()

    def permits(self, verification: Verification) -> bool:
        """True only for a verified record bound to this exact revision and parent."""
        return (
            verification.issued
            and verification.revision == self.revision
            and verification.parent_digest == self.accepted_digest
        )


class EditRejected(ValueError):
    """A refused edit operation, carrying the state with the attempt recorded."""

    def __init__(self, reason: str, state: DraftState) -> None:
        super().__init__(reason)
        self.state = state


def _rect(value: Rect) -> dict[str, int]:
    return {"x0": value.x0, "y0": value.y0, "x1": value.x1, "y1": value.y1}


def _pair(value: Pair) -> dict[str, dict[str, int]]:
    return {"left": _rect(value.left), "right": _rect(value.right)}


def _move(value: Move) -> dict[str, object]:
    return {"role": value.role, "dx": value.dx, "action": value.action}


def _hash_json(payload: dict[str, object]) -> str:
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _case_digest(case: PairCase) -> str:
    return _hash_json(asdict(case))


def _revision(
    origin_digest: str,
    accepted_digest: str,
    geometry: Pair,
    history: tuple[Move, ...],
    sequence: int,
) -> str:
    return _hash_json(
        {
            "origin": origin_digest,
            "parent": accepted_digest,
            "geometry": _pair(geometry),
            "history": [_move(move) for move in history],
            "sequence": sequence,
        }
    )


def start(
    origin: PairCase, *, xor_limit_dbu2: int, parent_digest: str | None = None
) -> DraftState:
    """Create the first draft state for an immutable repair origin.

    ``parent_digest`` lets an enclosing multi-object fixture supply the
    shared accepted-parent identity; by default it is the origin case digest.
    """
    if type(xor_limit_dbu2) is not int or xor_limit_dbu2 < 0:
        raise ValueError("xor_limit_dbu2 must be a nonnegative integer")
    origin_digest = _case_digest(origin)
    if parent_digest is not None and (
        not isinstance(parent_digest, str) or not parent_digest.strip()
    ):
        raise ValueError("parent_digest must be a nonblank string")
    accepted_digest = origin_digest if parent_digest is None else parent_digest
    geometry = origin.initial
    return DraftState(
        origin=origin,
        accepted_parent=geometry,
        accepted_digest=accepted_digest,
        geometry=geometry,
        history=(),
        actions=(),
        sequence=0,
        revision=_revision(origin_digest, accepted_digest, geometry, (), 0),
        xor_limit_dbu2=xor_limit_dbu2,
    )


def _replay(origin: PairCase, accepted_parent: Pair, moves: tuple[Move, ...]) -> Pair:
    geometry = accepted_parent
    for move in moves:
        draft = translate(replace(origin, initial=geometry), move)
        geometry = draft.geometry
    return geometry


def _xor_area(left: Rect, right: Rect) -> int:
    overlap_x = min(left.x1, right.x1) - max(left.x0, right.x0)
    overlap_y = min(left.y1, right.y1) - max(left.y0, right.y0)
    overlap = max(0, overlap_x) * max(0, overlap_y)
    area_left = (left.x1 - left.x0) * (left.y1 - left.y0)
    area_right = (right.x1 - right.x0) * (right.y1 - right.y0)
    return area_left + area_right - 2 * overlap


def _check_limits(state: DraftState, geometry: Pair) -> None:
    origin = state.origin
    base = origin.initial
    moved = geometry.right
    if geometry.left != base.left:
        raise ValueError("protected geometry changed")
    if (
        moved.y0 != base.right.y0
        or moved.y1 != base.right.y1
        or moved.x1 - moved.x0 != base.right.x1 - base.right.x0
    ):
        raise ValueError("deformed geometry")
    total_dx = moved.x0 - base.right.x0
    if abs(total_dx) > origin.profile.max_dx:
        raise ValueError("cumulative displacement exceeds max_dx")
    if _xor_area(base.right, moved) > state.xor_limit_dbu2:
        raise ValueError("cumulative XOR exceeds limit")


def _validate_reparent(state: DraftState, geometry: Pair) -> None:
    origin = state.origin
    _check_limits(state, geometry)
    moved = geometry.right
    origin.profile.grid.check_rect("right", moved)
    bounds = origin.profile.bounds
    if not (
        bounds.x0 <= moved.x0
        and moved.x1 <= bounds.x1
        and bounds.y0 <= moved.y0
        and moved.y1 <= bounds.y1
    ):
        raise ValueError("reparent geometry outside bounds")
    if moved.x0 <= origin.initial.left.x1:
        raise ValueError("reparent must keep separation")


def _apply(state: DraftState, operation: EditOperation) -> DraftState:
    origin_digest = _case_digest(state.origin)
    sequence = state.sequence + 1
    accepted_parent = state.accepted_parent
    accepted_digest = state.accepted_digest
    if operation.kind == "apply":
        if not isinstance(operation.move, Move):
            raise ValueError("apply requires a Move")
        move = operation.move
        draft = translate(replace(state.origin, initial=state.geometry), move)
        geometry = draft.geometry
        _check_limits(state, geometry)
        history = state.history + (move,)
        actions = state.actions + (move,)
        entry = f"apply:{move.role}:{move.dx}"
    elif operation.kind == "undo":
        if not state.history:
            raise ValueError("nothing to undo")
        history = state.history[:-1]
        geometry = _replay(state.origin, state.accepted_parent, history)
        actions = state.actions
        entry = "undo"
    elif operation.kind == "reset":
        geometry = state.accepted_parent
        history = ()
        actions = state.actions
        entry = "reset"
    elif operation.kind == "reparent":
        if not isinstance(operation.geometry, Pair):
            raise ValueError("reparent requires a geometry")
        geometry = operation.geometry
        _validate_reparent(state, geometry)
        accepted_parent = geometry
        accepted_digest = _hash_json(
            {
                "parent": state.accepted_digest,
                "geometry": _pair(geometry),
                "sequence": sequence,
            }
        )
        history = ()
        actions = state.actions
        entry = "reparent"
    else:
        raise ValueError(f"unsupported edit operation: {operation.kind}")
    return DraftState(
        origin=state.origin,
        accepted_parent=accepted_parent,
        accepted_digest=accepted_digest,
        geometry=geometry,
        history=history,
        actions=actions,
        sequence=sequence,
        revision=_revision(origin_digest, accepted_digest, geometry, history, sequence),
        xor_limit_dbu2=state.xor_limit_dbu2,
        log=state.log + (entry,),
        rejections=state.rejections,
    )


def revise(state: DraftState, operation: EditOperation) -> DraftState:
    """Apply one edit, undo, reset or reparent operation to a draft state."""
    if not isinstance(state, DraftState) or not isinstance(operation, EditOperation):
        raise ValueError("expected a DraftState and an EditOperation")
    try:
        return _apply(state, operation)
    except ValueError as exc:
        rejected = replace(
            state, rejections=state.rejections + (f"{operation.kind}: {exc}",)
        )
        raise EditRejected(str(exc), rejected) from exc
