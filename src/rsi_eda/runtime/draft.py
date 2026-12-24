"""One isolated horizontal edit of a resolved flat spacing case."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from rsi_eda.core.geometry import Rect
from rsi_eda.synthetic.pair import Grant, Pair, PairCase, PairSpec, resolve


@dataclass(frozen=True, slots=True, kw_only=True)
class Move:
    """A requested offset in integer DBU. Only rigid translation is supported."""

    role: str
    dx: int
    action: str = "translate_x"


@dataclass(frozen=True, slots=True, kw_only=True)
class Draft:
    """Unverified geometry and the bounding rectangle of the swept area."""

    parent_digest: str
    edit: Move
    grant: Grant
    geometry: Pair
    affected: Rect

    @property
    def revision(self) -> str:
        """Content identity of this edit, distinct from the task revision."""
        return _digest(self)


def _digest(value: PairCase | Draft) -> str:
    return sha256(json.dumps(asdict(value), sort_keys=True).encode()).hexdigest()


def _translated_pair(parent: PairCase, edit: Move) -> Pair:
    target = parent.target
    # M02 checks the full grant, action budget, displacement, grid and bounds
    # for both states. Start from the repair input, never the clean baseline.
    spec = PairSpec(
        task=parent.task,
        profile=parent.profile,
        left=parent.initial.left,
        right=parent.initial.right,
        move_role=edit.role,
        dx=edit.dx,
        target_id=target.target_id,
        window=target.window,
        interval=target.interval,
        min_count=target.min_count,
        max_count=target.max_count,
    )
    trial = resolve(spec)
    if target != trial.target:
        raise ValueError("target does not match the registered pair")
    return trial.initial


def translate(parent: PairCase, edit: Move) -> Draft:
    """Apply one authorized move from a resolved parent or raise ValueError."""
    if type(edit) is not Move or type(edit.role) is not str or type(edit.action) is not str:
        raise ValueError("expected a Move with a role and action")
    if edit.action != "translate_x" or edit.role != "right_route":
        raise ValueError("only right_route translate_x is permitted")
    if edit.role in parent.fixed_roles:
        raise ValueError("the task protects this role")

    geometry = _translated_pair(parent, edit)
    right, moved = parent.initial.right, geometry.right
    return Draft(
        parent_digest=_digest(parent),
        edit=edit,
        grant=parent.profile.grant,
        geometry=geometry,
        affected=Rect(min(right.x0, moved.x0), right.y0, max(right.x1, moved.x1), right.y1),
    )
