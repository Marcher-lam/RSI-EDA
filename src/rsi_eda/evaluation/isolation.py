"""Per-attempt evaluation scopes. Only the native entry creates output."""
from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.manifest import FrozenPlan, Input, Memory, checked_path, create_record
from rsi_eda.evaluation.pair_plan import Arm, Pair
from rsi_eda.memory.eligibility import SealedSource


@dataclass(frozen=True)
class RunScope:
    frozen: FrozenPlan
    pair: Pair
    index: int
    technical_attempt: int
    session: str
    root: Path
    spent: Resources

    @property
    def arm(self) -> Arm:
        return self.frozen.plan.arms[self.index]

    @property
    def memory(self) -> Memory:
        return self.frozen.profile.memory[self.index]

    @property
    def limit(self) -> Resources:
        return self.frozen.plan.allocation.shares[self.index].per_block

    @property
    def budget(self) -> Resources:
        """Only the unspent part of this position can be issued to its next attempt."""
        return self.limit if self.spent == Resources() else self.limit - self.spent

    @property
    def data(self) -> Input:
        return next(i for i in self.frozen.profile.inputs if i.block == self.pair.block)

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def feedback_allowed(self) -> bool:
        return False

    def source(self, derived: str = "") -> SealedSource:
        self.verify()
        seal = self.session + ("/" + derived if derived else "")
        return SealedSource(seal, "evaluation", "evaluation", sealed=True, reserved=True,
                            derived_from=("evaluation",) if derived else ())

    def verify(self) -> None:
        if type(self.index) is not int or self.index not in (0, 1):
            raise ValueError("invalid position")
        locked = isolate_arm(self.frozen, self.pair.pair_id, self.arm.system,
                             self.arm.arm, self.technical_attempt, resume=True, spent=self.spent)
        if locked != self:
            raise ValueError("wrong attempt binding")


def _private_tree(root: Path, binding: bytes) -> None:
    """A correct owner marker alone does not rule out shared history files."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid session directory")
    pending = [root]
    while pending:
        for entry in pending.pop().iterdir():
            info = entry.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(entry)
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("non-private session content")
    owner = root / ".owner"
    if not owner.is_file() or owner.read_bytes() != binding + root.name.encode():
        raise ValueError("invalid session owner")


def isolate_arm(plan: FrozenPlan, pair_id: str, system: str, arm: str,
                technical_attempt: int, *, resume: bool = False,
                spent: Resources | None = None) -> RunScope:
    plan.audit()
    if type(resume) is not bool or (spent is not None and type(spent) is not Resources):
        raise ValueError("invalid resume parameters")
    pair = next((p for p in plan.plan.pairs if p.pair_id == pair_id), None)
    indexes = [i for i, a in enumerate(plan.plan.arms) if (a.system, a.arm) == (system, arm)]
    if (pair is None or len(indexes) != 1 or type(technical_attempt) is not int
            or not 1 <= technical_attempt <= 1 + plan.profile.retries):
        raise ValueError("unregistered attempt")
    index = indexes[0]
    identity = [plan.ref.key, plan.ref.digest, pair_id, system, arm, technical_attempt,
                plan.profile.memory[index].view_digest]
    session = sha256(json.dumps(identity).encode()).hexdigest()
    parent = plan.registry.archive / plan.ref.key / "sessions"
    root = parent / session
    checked_path(root / "output")
    pin = checked_path(plan.registry.pins / (plan.ref.key + ".sessions") / session)
    expected = b""
    if resume:
        try:
            expected = pin.read_bytes()
            if spent is None:
                spent = Resources(*json.loads(expected)[-1])
        except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid session registration") from exc
    prior = spent if spent is not None else Resources()
    prior.check_drc()
    if technical_attempt == 1 and prior != Resources():
        raise ValueError("unexpected prior charges")
    scope = RunScope(plan, pair, index, technical_attempt, session, root, prior)
    if any(x > y for x, y in zip(prior.quotas(), scope.limit.quotas())):
        raise ValueError("session charges exceed allocation")
    binding = json.dumps([*identity, prior.units()]).encode()
    record = root / "binding.json"
    private = tuple(root / name for name in ("cache", "history", "drafts"))
    if resume:
        if (binding != expected or record.is_symlink() or not record.is_file()
                or record.stat().st_nlink != 1 or record.read_bytes() != binding):
            raise ValueError("invalid session")
        for directory in private:
            _private_tree(directory, binding)
    else:
        if root.exists():
            raise FileExistsError(root)
        create_record(pin, binding)
        create_record(record, binding)
        for directory in private:
            create_record(directory / ".owner", binding + directory.name.encode())
    return scope
