"""R09: route each call of a program to a tool, checked call by call.

A program of the Actor's (R08) reaches the Runtime's tools only through a
channel, and every call is checked here before it runs: that the tool
exists, that the program is still bound to the accepted parent, that the
edit stage is open, that the program holds the basis for an edit and that
edits are enabled at all, that a cursor was made on what is being looked at
now, and that the task can pay for the call. What a tool answers goes back
as plain data with no verdict in it: ``verify`` locks the draft as a
candidate for the Runtime to verify and tells the program only that.

Nothing here submits, scores or runs a formal check. Skills are off unless
the Runtime authorizes them for the run, and so are a model's edits until
process isolation has been demonstrated (§5.2). A call the task pays for
is booked in its ledger: an explicit preview, the preview inside ``verify``
and a measurement. Inspecting and reading a rule are not booked, nor is an
edit, the ledger having no quota for them.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from hashlib import sha256
from threading import Lock
from types import MappingProxyType
from typing import Any, Protocol, cast

from rsi_eda.actor.interpreter import Answer, Channel, Reply
from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.isolated_worker import Execution, active_worker, execute_isolated
from rsi_eda.actor.request import EditBasis, Program
from rsi_eda.synthetic.pair import Grant, Grid
from rsi_eda.block.permissions import BlockAction, BlockPolicy, authorize_block
from rsi_eda.block.placement import EdgeRef, PlacementMap
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.locations import Location
from rsi_eda.repair.initial import InitialReport
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger, Permit, Resource, reserve
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.inspect import Context as InspectionContext
from rsi_eda.tools.inspect import Cursor, ObjectView, inspect
from rsi_eda.tools.measure import measure
from rsi_eda.tools.preview import (
    Draft,
    Limits,
    Parent,
    PreviewResult,
    draft_identity,
    may_edit,
    preview,
)
from rsi_eda.tools.rules import RuleBundle, rule

# The tools, each by what it takes, in order. Four take nothing: ``preview``
# looks, ``undo`` and ``reset`` walk back, and ``verify`` locks.
_PARAMETERS: Mapping[str, tuple[str, ...]] = {
    "inspect": ("ref", "offset"),
    "rule": ("rule_id",),
    "measure": ("kind", "interval", "targets"),
    "preview": (),
    "edit": ("id", "side", "delta"),
    "undo": (),
    "reset": (),
    "run_experience": ("id", "targets"),
    "verify": (),
}
_OPTIONAL: Mapping[str, tuple[str, ...]] = {"inspect": ("ref", "offset")}
# What may be in a reply, as in the interpreter's audit of what it may index.
_DATA = (bool, int, float, str, type(None))
# The calls that need the edit stage open: the four that change a draft, and
# the one that ends the stage.
_EDITS = frozenset({"edit", "undo", "reset", "run_experience"})
_CLOSING = _EDITS | {"verify"}
# How far a move to a side shifts a shape, per DBU.
_STEPS: Mapping[str, int] = {"left": -1, "right": 1}
_HOW_OFFSET = "offset is a page number, or the cursor an inspect call answered"
_NOT_A_MOVE = "an edit moves a shape left or right by a whole number of DBU"
_STAGE_CLOSED = "the edit stage of this program is closed: verify ended it"
_LOCKED = (
    "a candidate is locked for the Runtime's decision: nothing changes until "
    "it is accepted or turned down"
)
_EDITS_OFF = (
    "edits are not enabled for this run: a model's program may not change a "
    "draft until its process isolation has been shown"
)
_NO_BASIS = "the program was sent with no edit basis: an edit states what it changes"


def _said(wrong: BaseException) -> str:
    """A tool's exception, named. A broken ``__str__`` must not hide it."""
    try:
        message = str(wrong)
    except Exception:
        message = ""
    return f"{type(wrong).__name__}: {message}"


@dataclass(frozen=True, kw_only=True)
class Call:
    """One call as the program made it: a tool by name, and what it passed."""

    tool: str
    arguments: tuple[object, ...] = ()
    keywords: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", tuple(self.arguments))
        object.__setattr__(self, "keywords", MappingProxyType(dict(self.keywords)))


@dataclass(frozen=True, kw_only=True)
class ToolReply:
    """What the dispatcher answers: a value, a refusal, or a failure.

    ``value`` is plain data—numbers, strings, None, lists and dicts of the
    same, all the way down—because that is all a program can index. A
    ``refused`` call did not run and ``reason`` says what stopped it; a
    ``failed`` call is a tool that broke, and ``reason`` names the stage
    inside the tool. Neither names the tool: the reply is to its call.
    """

    outcome: Answer
    value: object = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.outcome not in ("done", "refused", "failed"):
            raise ValueError("a reply is done, refused or failed")
        if type(self.reason) is not str:
            raise ValueError("a reply says why in text")


# Checked at compile time: the interpreter of R08 reads it as a reply.
_A_REPLY: Reply = cast(ToolReply, None)


@dataclass(frozen=True, kw_only=True)
class Binding:
    """What one program is bound to: its task, its attempt and its parent.

    ``revision`` and ``attempt_id`` are the task's. ``event_id`` is the id of
    the program's own event; a call the task pays for is booked under it,
    with the call's number. Each program gets a binding of its own, so the
    bookings of two programs are never confused.
    """

    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    event_id: str
    parent_digest: str
    batch_id: str | None = None
    snapshot: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "task_id", "event_id", "parent_digest"):
            if _text(getattr(self, name)) is None:
                raise ValueError(f"the binding's {name} is a nonblank string")
        for name in ("revision", "attempt_id"):
            number = getattr(self, name)
            if type(number) is not int or number < 0:
                raise ValueError(f"the binding's {name} is a nonnegative integer")


def _text(value: object) -> str | None:
    """``value`` if it is a nonblank string, else None."""
    return value if type(value) is str and value.strip() else None


class Skill(Protocol):
    """A skill the Runtime authorized for one run. A skill can only repair."""

    def repair(self, targets: object) -> object: ...


class Workspace:
    """What one task's edits are made on.

    ``parent`` is the accepted parent with its ``report`` and the ``rules``
    bound to the task. ``bounds`` is where a draft may place a shape. Every
    draft made since the parent was accepted is in ``attempts``, undone ones
    too. ``history`` is the path of drafts from the parent to the ``draft``,
    which is what ``undo`` walks back. Once ``verify`` locks a draft as a
    candidate it is the ``locked`` candidate, with the ``lineage`` that
    produced it, for the Runtime to accept or turn down.
    """

    def __init__(
        self,
        parent: Parent,
        report: InitialReport,
        rules: RuleBundle,
        *,
        bounds: Rect | None = None,
    ) -> None:
        self.parent = parent
        self.report = report
        self.rules = rules
        self.bounds = bounds
        self.locked: Candidate | None = None
        self.lineage: tuple[Draft, ...] = ()
        self._drafts: list[Draft] = []
        self._attempts: list[Draft] = []
        self._edits = 0

    @property
    def attempts(self) -> tuple[Draft, ...]:
        """Every draft made since the parent was accepted, oldest first."""
        return tuple(self._attempts)

    @property
    def history(self) -> tuple[Draft, ...]:
        """The drafts that lead from the parent to the ``draft``, oldest first."""
        return tuple(self._drafts)

    @property
    def draft(self) -> Draft | None:
        """The draft as it stands, or None while it is still the parent."""
        return self._drafts[-1] if self._drafts else None

    @property
    def objects(self) -> Mapping[str, ObjectView]:
        """The shapes as they stand: the draft's, or the parent's."""
        draft = self.draft
        return self.parent.objects if draft is None else draft.objects

    def accept(self, parent: Parent, report: InitialReport) -> None:
        """The Runtime accepted the locked candidate: ``parent`` is it, as read back."""
        self._release()
        self.parent, self.report = parent, report
        self._drafts.clear()
        self._attempts.clear()
        self._edits = 0

    def reopen(self) -> None:
        """The Runtime turned the locked candidate down: editing may go on."""
        self._release()

    def _lock(self, candidate: Candidate) -> None:
        """Hold ``candidate`` for the Runtime, with the drafts that produced it."""
        self.locked = candidate
        self.lineage = tuple(self._drafts)

    def _release(self) -> None:
        """Let go of the locked candidate and its lineage. There must be one."""
        if self.locked is None:
            raise ValueError("no candidate is locked")
        self.locked, self.lineage = None, ()

    def _push(self, objects: Mapping[str, ObjectView]) -> Draft:
        """Add the draft that ``objects`` are, bound to the parent, and return it."""
        self._edits += 1
        draft = Draft(
            parent_digest=self.parent.digest,
            revision=str(self._edits),
            objects=objects,
            bounds=self.bounds,
        )
        self._attempts.append(draft)
        self._drafts.append(draft)
        return draft

    def _back(self) -> bool:
        """Take the last draft off the path; False when the path is empty."""
        if not self._drafts:
            return False
        self._drafts.pop()
        return True

    def _to_parent(self) -> None:
        """Take every draft off the path. The drafts made stay in ``attempts``."""
        self._drafts.clear()


class Context:
    """What one program's calls are checked against. Make one per program.

    ``basis`` is the edit basis the Actor stated for the program (R07).
    ``edits`` is off by default: a model's program may not change a draft
    until a low-privilege process of its own has been demonstrated (§5.2).
    ``skills`` names the skills authorized for this run, none by default.
    ``ledger`` is the task's, where the calls it pays for are booked, and
    ``limits`` is the view its inspections and previews look through.

    A context is not a record to be copied: the stage it closed stays
    closed, so the next program makes a context of its own.
    """

    def __init__(
        self,
        *,
        binding: Binding,
        ledger: Ledger,
        work: Workspace,
        limits: Limits,
        basis: EditBasis | None = None,
        edits: bool = False,
        skills: Mapping[str, Skill] | None = None,
    ) -> None:
        self.binding = binding
        self.ledger = ledger
        self.work = work
        self.limits = limits
        self.basis = basis
        self.edits = edits
        self.skills: Mapping[str, Skill] = {} if skills is None else dict(skills)
        self.closed = False
        self.calls = 0


class ToolChannel:
    """The interpreter's channel: each call a program makes is dispatched."""

    def __init__(self, context: Context) -> None:
        self.context = context

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> ToolReply:
        return dispatch(
            self.context, Call(tool=name, arguments=arguments, keywords=keywords)
        )


# Checked at compile time: the interpreter of R08 uses it as the channel.
_A_CHANNEL: Channel = cast(ToolChannel, None)


def _plain(value: object) -> object:
    """What a tool found, as data a program can index."""
    if isinstance(value, _DATA):
        return value
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Rect):
        return [value.x0, value.y0, value.x1, value.y1]
    if isinstance(value, Interval):
        return [value.lo, value.hi]
    if isinstance(value, Location):
        return f"{value.rule}@{value.key}"
    if is_dataclass(value) and not isinstance(value, type):
        return {entry.name: _plain(getattr(value, entry.name)) for entry in fields(value)}
    raise TypeError(f"{type(value).__name__} is not plain data")


def _broke(stage: str, wrong: BaseException) -> ToolReply:
    """The reply for a tool that broke: it says where, and nothing about the geometry.

    ``stage`` is where in the tool it broke, as ``"in the preview"``; empty
    when the tool is the stage. The tool itself is not named: the reply is
    to its call.
    """
    at = f"{stage}: " if stage else ""
    return ToolReply(outcome="failed", reason=f"{at}{_said(wrong)}")


def _data(found: object) -> ToolReply:
    """A tool's finding, as the program may index it."""
    return ToolReply(outcome="done", value=_plain(found))


def _settled(
    stage: str, answer: Callable[[object], ToolReply], found: object
) -> ToolReply:
    """Answer a call that ran with what it found; a reply that cannot be made says where."""
    try:
        return answer(found)
    except Exception as wrong:
        return _broke(stage, wrong)


def _tried(
    stage: str,
    run: Callable[[], object],
    answer: Callable[[object], ToolReply] = _data,
) -> ToolReply:
    """Run one call the task does not pay for, and answer with it."""
    try:
        found = run()
    # A tool's way out that is not an Exception, as SystemExit, ends here too.
    except (Exception, SystemExit) as wrong:
        return _broke(stage, wrong)
    return _settled(stage, answer, found)


def _looked_at(work: Workspace, limits: Limits) -> str:
    """Identity of what a booked call looked at: the geometry as it stands and the view.

    So a booking can be told from one made on another draft, or through
    another view, and matched back to the candidate it belongs to.
    """
    draft = work.draft
    standing = work.parent.digest if draft is None else draft_identity(draft)
    return sha256(f"{standing} {limits.digest}".encode()).hexdigest()


def _charge(context: Context, resource: Resource, purpose: str) -> Charge:
    binding = context.binding
    return Charge(
        resource=resource, run_id=binding.run_id, task_id=binding.task_id,
        batch_id=binding.batch_id, revision=binding.revision, attempt_id=binding.attempt_id,
        event_id=f"{binding.event_id}#{context.calls}", purpose=purpose,
        input_digest=_looked_at(context.work, context.limits),
    )


def _paid(
    context: Context,
    purpose: str,
    resource: Resource,
    run: Callable[[], object],
    *,
    stage: str = "",
    answer: Callable[[object], ToolReply] = _data,
) -> ToolReply:
    """Book one call against the task's ledger, run it, and answer with it.

    The task pays for the call when it is booked. If its time runs out
    before the call starts, the booking is cancelled and nothing is charged;
    if it runs out while the tool runs, the call failed.
    """
    try:
        permit = reserve(context.ledger, _charge(context, resource, purpose))
    except BudgetExhausted as exc:
        return ToolReply(
            outcome="refused", reason=f"the task cannot pay for this call: {exc}"
        )
    except Exception as wrong:
        # A draft whose identity cannot be computed is not booked either.
        return _broke(stage, wrong)
    try:
        found = permit.start(lambda timeout: run())
    except BudgetExhausted as exc:
        return ToolReply(
            outcome="refused", reason=f"the task ran out of time before this call: {exc}"
        )
    except (Exception, SystemExit) as wrong:
        # The ledger holds the call as charged and never started.
        return _broke(stage, wrong)
    try:
        permit.complete()
    except BudgetExhausted as exc:
        where = f" {stage}" if stage else ""
        return ToolReply(outcome="failed", reason=f"ran out of time{where}: {exc}")
    return _settled(stage, answer, found)


def _measure(context: Context, given: Mapping[str, Any]) -> ToolReply:
    draft = context.work.draft

    def answered(found: object) -> ToolReply:
        # A measurement of a draft is a fact about that draft, with its revision (§7.1).
        return ToolReply(
            outcome="done",
            value={
                **cast(dict[str, object], _plain(found)),
                "revision": None if draft is None else draft.revision,
                "parent_digest": context.work.parent.digest,
            },
        )

    return _paid(
        context,
        "measure",
        "measure",
        lambda: measure(
            given["kind"],
            context.work.objects,
            Interval(*given["interval"]),
            tuple(tuple(group) for group in given["targets"]),
        ),
        answer=answered,
    )


def _named(basis: EditBasis | None, name: str) -> bool:
    """Whether the basis names ``name`` as an object to change."""
    return basis is not None and any(
        key == name or key.startswith(name + ".") for key in basis.parameters
    )


def _edit(context: Context, given: Mapping[str, Any]) -> ToolReply:
    work = context.work
    name, side, delta = given["id"], given["side"], given["delta"]
    objects = work.objects
    if type(name) is not str or name not in objects:
        return ToolReply(outcome="refused", reason=f"no shape is named {name!r}")
    if not _named(context.basis, name):
        return ToolReply(outcome="refused", reason=f"the edit basis does not name {name}")
    shape = objects[name]
    if not may_edit(shape):
        return ToolReply(outcome="refused", reason=f"{name} may not be edited")
    step = _STEPS[side] if type(side) is str and side in _STEPS else 0
    if not step or type(delta) is not int or delta <= 0:
        return ToolReply(outcome="refused", reason=_NOT_A_MOVE)
    movers = sorted(
        key
        for key, other in objects.items()
        if key == name or (shape.source is not None and other.source == shape.source)
    )
    for other in movers:
        if not may_edit(objects[other]):
            return ToolReply(
                outcome="refused",
                reason=f"{other} shares {name}'s definition and may not be edited",
            )
    moved = {key: _shifted(objects[key], step * delta) for key in movers}
    draft = work._push({**objects, **moved})
    return ToolReply(outcome="done", value={"revision": draft.revision, "moved": movers})


def _shifted(shape: ObjectView, by: int) -> ObjectView:
    """The same shape, moved ``by`` DBU along x."""
    bounds = shape.bounds
    return replace(shape, bounds=Rect(bounds.x0 + by, bounds.y0, bounds.x1 + by, bounds.y1))


def _walk(context: Context, tool: str) -> ToolReply:
    """``undo`` takes the last draft off the path; ``reset`` takes them all off."""
    work = context.work
    if tool == "undo":
        if not work._back():
            return ToolReply(
                outcome="refused", reason="nothing to undo: the draft is the parent"
            )
    else:
        work._to_parent()
    draft = work.draft
    return ToolReply(
        outcome="done", value={"revision": None if draft is None else draft.revision}
    )


def _verify(context: Context, given: Mapping[str, Any],
            channel: "_WideChannel | None" = None) -> ToolReply:
    work = context.work
    draft = work.draft
    if draft is None:
        return ToolReply(
            outcome="refused", reason="nothing to verify: no edit was made on this parent"
        )
    parent = work.parent

    def locked(found: object) -> ToolReply:
        # The candidate is what the Runtime verifies. The program is told that
        # its draft is locked, and nothing of what the preview saw.
        if channel and (not channel.live() or work.draft is not draft or work.parent is not parent):
            return ToolReply(outcome="refused", reason="expired candidate")
        work._lock(Candidate(parent, draft, cast(PreviewResult, found)))
        context.closed = True
        return ToolReply(
            outcome="done",
            value={
                "locked": draft_identity(draft),
                "revision": draft.revision,
                "parent_digest": parent.digest,
            },
            reason="locked for the Runtime to verify",
        )

    if channel:
        return channel.paid_preview(parent, draft, locked)
    return _paid(
        context,
        "verify",
        "preview",
        lambda: preview(parent, draft, context.limits),
        stage="in the preview",
        answer=locked,
    )


def _skill(context: Context, given: Mapping[str, Any]) -> ToolReply:
    name = given["id"]
    skill = context.skills.get(name) if type(name) is str else None
    if skill is None:
        return ToolReply(
            outcome="refused", reason=f"skill {name!r} is not authorized for this run"
        )
    return _tried(f"in {name}", lambda: skill.repair(given["targets"]))


def _location(named: object) -> Location | str:
    """The violation a program named, as ``"rule@key"`` or ``[rule, key]``.

    Or why what it named is not one.
    """
    parts: tuple[object, ...] = ()
    if type(named) is str:
        parts = tuple(named.partition("@")[::2])
    elif isinstance(named, (list, tuple)):
        parts = tuple(named)
    how = "ref names a violation as 'rule@key' or [rule, key]"
    if len(parts) != 2 or not all(_text(part) for part in parts):
        return how
    return Location(cast(str, parts[0]), cast(str, parts[1]))


def _cursor(
    given: object, version: str, sha: str | None, ref: Location | None
) -> Cursor | str:
    """The cursor a program sent back, checked against what is being looked at now."""
    how = _HOW_OFFSET
    if (
        not isinstance(given, Mapping)
        or set(given) != {"geometry_version", "report_sha256", "ref", "offset"}
    ):
        return how
    named = _location(given["ref"])
    offset = given["offset"]
    if isinstance(named, str) or type(offset) is not int or offset < 1:
        return how
    version_now, sha_now = given["geometry_version"], given["report_sha256"]
    if not _text(version_now) or not (sha_now is None or type(sha_now) is str):
        return how
    cursor = Cursor(cast(str, version_now), sha_now, named, offset)
    if (cursor.geometry_version, cursor.report_sha256, cursor.ref) != (version, sha, ref):
        return "the cursor was made on another draft, report or violation: inspect again"
    return cursor


def _inspect(context: Context, given: Mapping[str, Any]) -> ToolReply:
    ref: Location | None = None
    if "ref" in given:
        named = _location(given["ref"])
        if isinstance(named, str):
            return ToolReply(outcome="refused", reason=named)
        ref = named
    offset: object = given.get("offset", 0)
    if not isinstance(offset, Mapping) and type(offset) is not int:
        return ToolReply(outcome="refused", reason=_HOW_OFFSET)

    def looked() -> object:
        work = context.work
        draft = work.draft
        # The report was made on the parent. On a draft it is an old report,
        # and the geometry is that draft's.
        version = work.parent.digest if draft is None else draft_identity(draft)
        page: int | Cursor = 0
        if isinstance(offset, Mapping):
            sent = _cursor(offset, version, work.report.report_sha256, ref)
            if isinstance(sent, str):
                return ToolReply(outcome="refused", reason=sent)
            page = sent
        elif type(offset) is int:
            page = offset
        # Inspect looks through the same view as a preview: as far out, and
        # as many shapes to a page, as the run's limits say.
        view = InspectionContext(
            report=work.report,
            objects=work.objects,
            geometry_version=version,
            report_geometry_version=work.parent.digest,
            page_size=context.limits.objects,
            neighborhood_dbu=context.limits.neighborhood_dbu,
        )
        return inspect(view, ref, page)

    # Naming the draft can fail too, on a draft too large to digest: that is
    # this tool failing, not an exception out of the channel.
    return _tried("", looked, _looked)


def _looked(found: object) -> ToolReply:
    """The reply to an inspect call: its refusal, or what it saw as data."""
    return found if isinstance(found, ToolReply) else _data(found)


def _rule(context: Context, given: Mapping[str, Any]) -> ToolReply:
    return _tried("", lambda: rule(context.work.rules, given["rule_id"]))


def _preview(context: Context, given: Mapping[str, Any]) -> ToolReply:
    draft = context.work.draft
    if draft is None:
        return ToolReply(
            outcome="refused", reason="nothing to preview: no edit was made on this parent"
        )
    return _paid(
        context,
        "preview",
        "preview",
        lambda: preview(context.work.parent, draft, context.limits),
    )


def _bind(tool: str, call: Call) -> dict[str, Any] | str:
    """The call's arguments by parameter name, or why they do not fit the tool."""
    names = _PARAMETERS[tool]
    if len(call.arguments) > len(names):
        if not names:
            return f"{tool} takes no arguments"
        return f"{tool} takes at most {len(names)} arguments: {', '.join(names)}"
    given: dict[str, Any] = dict(zip(names, call.arguments))
    for name, value in call.keywords.items():
        if name not in names:
            return f"{tool} has no parameter {name}"
        if name in given:
            return f"{tool} was given {name} twice"
        given[name] = value
    optional = _OPTIONAL.get(tool, ())
    missing = [name for name in names if name not in given and name not in optional]
    if missing:
        return f"{tool} is missing {', '.join(missing)}"
    return given


def dispatch(context: Context, call: Call) -> ToolReply:
    """Check one call, run it if it may, and answer."""
    context.calls += 1
    tool = call.tool
    if tool not in _HANDLERS:
        return ToolReply(outcome="refused", reason=f"{tool} is not a tool")
    bound, standing = context.binding.parent_digest, context.work.parent.digest
    if bound != standing:
        return ToolReply(
            outcome="refused",
            reason=f"stale parent: the program is bound to {bound}, "
            f"the accepted parent is {standing}",
        )
    if tool in _CLOSING:
        if context.binding.batch_id is not None or context.binding.snapshot is not None:
            return ToolReply(outcome="refused", reason="Wide requires a live isolated channel")
        if context.closed:
            return ToolReply(outcome="refused", reason=_STAGE_CLOSED)
        if context.work.locked is not None:
            return ToolReply(outcome="refused", reason=_LOCKED)
    if tool in _EDITS:
        if not context.edits:
            return ToolReply(outcome="refused", reason=_EDITS_OFF)
        if context.basis is None:
            return ToolReply(outcome="refused", reason=_NO_BASIS)
    given = _bind(tool, call)
    if isinstance(given, str):
        return ToolReply(outcome="refused", reason=given)
    return _HANDLERS[tool](context, given)


_HANDLERS: Mapping[str, Callable[[Context, Mapping[str, Any]], ToolReply]] = {
    "inspect": _inspect,
    "rule": _rule,
    "preview": _preview,
    "measure": _measure,
    "edit": _edit,
    "undo": lambda context, given: _walk(context, "undo"),
    "reset": lambda context, given: _walk(context, "reset"),
    "run_experience": _skill,
    "verify": _verify,
}


@dataclass(frozen=True)
class EditScope:
    """Runtime intersection of template and task grants for one Wide attempt."""
    binding: Binding
    targets: tuple[str, ...]
    grants: tuple[Grant, ...]
    max_delta: int
    grid: Grid
    flat: tuple[tuple[str, str, str], ...] = ()
    placements: PlacementMap | None = None
    policy: BlockPolicy | None = None
    policy_source: str = ""


@dataclass(frozen=True)
class EditLock:
    binding: Binding
    worker_id: str
    grant: Grant
    role: str
    kind: str
    delta: int
    draft: str


@dataclass(frozen=True)
class EditRun:
    execution: Execution
    lock: EditLock | None


def _project(scope: EditScope, work: Workspace, role: str, kind: str,
             delta: int) -> tuple[Grant, dict[str, ObjectView]]:
    obj = work.objects[role]
    group = {k: v for k, v in work.objects.items()
             if k == role or (obj.source and obj.source == v.source)}
    action = "move_edge" if scope.placements else kind
    grants = [g for g in scope.grants if g.action == action and len(g.placements) == len(group)
              and set(g.placements) == set(group)
              and (g.layer, g.datatype) == (obj.layer, obj.datatype)]
    if len(grants) != 1 or any(not may_edit(v) or v.polygon for v in group.values()):
        raise ValueError("no complete placement grant")
    grant = grants[0]
    if kind not in ("translate_x", "move_right", "move_left"):
        raise ValueError("unknown action")
    moved: dict[str, ObjectView] = {}
    r = obj.bounds
    if scope.placements is None:
        if (role, grant.owner, grant.definition) not in scope.flat:
            raise ValueError("wrong material identity")
        if len(group) != 1 or obj.instance is not None:
            raise ValueError("shared edits require a placement map")
        new = Rect(r.x0 + (0 if kind == "move_right" else delta), r.y0,
                   r.x1 + (0 if kind == "move_left" else delta), r.y1)
        moved[role] = replace(obj, bounds=new)
    else:
        if kind == "translate_x" or obj.source != f"{grant.owner}/{grant.definition}":
            raise ValueError("wrong definition or action")
        x = r.x0 if kind == "move_left" else r.x1
        edge = EdgeRef(obj.layer, obj.datatype, "x", x, r.y0, r.y1)
        before = scope.placements.inverse_edge(edge)
        if not scope.policy:
            raise ValueError("missing source policy")
        after = authorize_block(BlockAction("move_edge", edge=edge, delta=delta),
                                scope.placements, scope.policy, scope.policy_source)
        if (not before.source or after.source != before.source or not after.allowed
                or (before.source.cell, before.source.polygon) != (grant.owner, grant.definition)
                or len(after.affected) != len(group)):
            raise ValueError("stale or ambiguous source edge")
        for old, new_edge in zip(before.affected, after.affected, strict=True):
            names = [k for k, v in group.items() if v.instance == old.instance]
            if len(names) != 1 or old.instance != new_edge.instance or names[0] in moved:
                raise ValueError("ambiguous placement")
            key = names[0]
            item = group[key]
            bounds = item.bounds
            originals = [p for p in scope.placements.projections
                         if (p.instance, p.cell, p.polygon, p.layer, p.datatype)
                         == (item.instance, grant.owner, grant.definition, item.layer, item.datatype)]
            corners = {(x, y) for x in (bounds.x0, bounds.x1) for y in (bounds.y0, bounds.y1)}
            if len(originals) != 1 or len(originals[0].vertices) != 4 or set(originals[0].vertices) != corners:
                raise ValueError("stale placement geometry")
            prev, now = old.edge, new_edge.edge
            axis = prev.axis
            low, high = (bounds.x0, bounds.x1) if axis == "x" else (bounds.y0, bounds.y1)
            span = (bounds.y0, bounds.y1) if axis == "x" else (bounds.x0, bounds.x1)
            if ((prev.layer, prev.datatype) != (item.layer, item.datatype)
                    or (prev.lo, prev.hi) != span or prev.coord not in (low, high)
                    or (role == key and (prev != edge or now.coord != x + delta))):
                raise ValueError("placement mismatch")
            side = axis + ("0" if prev.coord == low else "1")
            moved[key] = replace(item, bounds=replace(bounds, **{side: now.coord}))
    scope.grid.validate()
    for key, value in moved.items():
        scope.grid.check_rect(key, value.bounds)
    area = work.bounds
    if area and any(not (area.x0 <= v.bounds.x0 < v.bounds.x1 <= area.x1
                         and area.y0 <= v.bounds.y0 < v.bounds.y1 <= area.y1) for v in moved.values()):
        raise ValueError("outside edit bounds")
    return grant, moved


class _WideChannel:
    """One edit and one paid lock. Neither the Python program nor a bool grants authority."""

    def __init__(self, ctx: Context, scope: EditScope, program: Program) -> None:
        self.ctx, self.scope, self.program = ctx, scope, program
        self.action: EditLock | None = None
        self._guard = Lock()
        self._closed = False
        self._pending: Permit | None = None

    def close(self) -> None:
        # A slow host preview may outlive its worker. Seal its fee before W10 can archive.
        with self._guard:
            self._closed = True
            if self._pending:
                self._pending.fail("worker expired during preview")
                self._pending = None

    def paid_preview(self, parent: Parent, draft: Draft,
                     answer: Callable[[object], ToolReply]) -> ToolReply:
        ctx = self.ctx
        charge = _charge(ctx, "preview", "verify")
        with self._guard:
            if self._closed or not self.live() or self._pending:
                return ToolReply(outcome="refused", reason="no live preview grant")
            try:
                permit = reserve(ctx.ledger, charge)
                run = permit.start(lambda _: preview)
            except BudgetExhausted as exc:
                return ToolReply(outcome="refused", reason=str(exc))
            self._pending = permit
        try:
            found = run(parent, draft, ctx.limits)
        except (Exception, SystemExit) as exc:
            with self._guard:
                if self._pending is permit:
                    permit.fail(type(exc).__name__)
                    self._pending = None
            return _broke("in the preview", exc)
        with self._guard:
            if self._pending is not permit:
                return ToolReply(outcome="failed", reason="preview already expired")
            self._pending = None
            if not self.live():
                permit.fail("expired preview")
                return ToolReply(outcome="failed", reason="expired preview")
            try:
                permit.complete()
            except BudgetExhausted as exc:
                return ToolReply(outcome="failed", reason=str(exc))
            return _settled("in the preview", answer, found)

    def live(self) -> bool:
        binding = self.ctx.binding
        return bool(self.ctx.ledger.remaining_seconds > 0 and active_worker(self, self.program.source)
                    and binding == self.scope.binding and binding.batch_id and binding.batch_id.strip()
                    and binding.snapshot and len(binding.snapshot) == 64
                    and all(c in "0123456789abcdef" for c in binding.snapshot)
                    and binding.parent_digest == self.ctx.work.parent.digest)

    def call(self, name: str, arguments: tuple[object, ...],
             keywords: Mapping[str, object]) -> ToolReply:
        ctx, work = self.ctx, self.ctx.work
        ctx.calls += 1
        if not self.live():
            return ToolReply(outcome="refused", reason="no live worker for this task")
        if ctx.closed or work.locked or (name == "edit" and (work.draft or self.action)):
            return ToolReply(outcome="refused", reason=_STAGE_CLOSED if ctx.closed else _LOCKED)
        if name not in ("edit", "verify"):
            return ToolReply(outcome="refused", reason="tool not granted in this phase")
        given = _bind(name, Call(tool=name, arguments=arguments, keywords=keywords))
        if isinstance(given, str):
            return ToolReply(outcome="refused", reason=given)
        if name == "verify":
            if (not self.action or not work.draft or draft_identity(work.draft) != self.action.draft
                    or self.action.worker_id != active_worker(self, self.program.source)):
                return ToolReply(outcome="refused", reason="no matching isolated draft")
            return _verify(ctx, given, self)
        basis = self.program.basis
        role, kind, dx = given["id"], given["side"], given["delta"]
        shape = work.objects.get(role) if type(role) is str else None
        if (not shape or not may_edit(shape) or not basis or ctx.basis != basis
                or basis.target not in self.scope.targets or role + ".delta" not in basis.parameters
                or type(dx) is not int or not 0 < abs(dx) <= self.scope.max_delta):
            return ToolReply(outcome="refused", reason="outside declared edit")
        try:
            grant, moved = _project(self.scope, work, role, kind, dx)
        except ValueError as exc:
            return ToolReply(outcome="refused", reason=str(exc))
        worker = active_worker(self, self.program.source)
        if not worker or not self.live():
            return ToolReply(outcome="refused", reason="no live grant")
        draft = work._push({**work.objects, **moved})
        self.action = EditLock(ctx.binding, worker, grant, role, kind, dx, draft_identity(draft))
        return ToolReply(outcome="done", value={"revision": draft.revision, "moved": sorted(moved)})


def run_bound_edit(ctx: Context, scope: EditScope, program: Program, limits: ProgramLimits) -> EditRun:
    """Only a completed isolated program can return a candidate to the Wide backend."""
    channel = _WideChannel(ctx, scope, program)
    try:
        ran = execute_isolated(program.source, limits, channel)
    finally:
        channel.close()
    locked, action = ctx.work.locked, channel.action
    if (ran.program.outcome != "COMPLETED" or not ran.isolation or not ran.isolation.reaped
            or not locked or not action or ran.isolation.worker_id != action.worker_id
            or action.draft != draft_identity(locked.draft)):
        return EditRun(ran, None)
    return EditRun(ran, action)
