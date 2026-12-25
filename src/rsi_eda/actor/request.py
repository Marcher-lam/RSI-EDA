"""R07: decode what the Actor returned into a request the Runtime can check.

The Actor answers in JSON. In the ``act`` phase a response is a stop with a
reason, or a program with an optional ``edit`` basis, ``references`` and
``submit``; in the ``submit`` phase it is a submit decision or a stop::

    {"stop": "目标已全部消除"}
    {"program": "gap = measure(kind='spacing')\\n", "references": ["E7"]}
    {"program": "edit(id='B', side='right', delta=4)\\n",
     "edit": {"target": "R@10", "checkpoint": "B right edge at 207",
              "parameters": {"B.delta": "rule M1.S.1 minimum 27"},
              "expected": "spacing at R@10 becomes 27",
              "recheck": ["spacing to R at B's new right edge"]},
     "submit": true}

``program`` is source for the restricted interpreter (R08), which reaches the
Runtime's tools through a channel the dispatcher checks call by call (R09).
It is read here, never run. A program that calls ``submit`` is refused. One
that calls ``edit``, ``undo``, ``reset`` or a skill (a skill can only
repair, §9.2.3) holds the basis the Actor stated for it, which makes the
request an ``edit``; any other program makes a ``query``, meaning the Actor
sent no basis. The name of an edit tool, bare or on an object, may appear
only to call it, so an edit cannot be reached through another name. A name
brought in by an import or fetched from a string, as in ``globals()['edit']``,
is for the interpreter's whitelist to refuse.
"""

import ast
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

Kind = Literal["stop", "query", "edit", "submit", "refused"]
Part = Literal["response", "stop", "program", "edit basis", "references", "submit"]
Phase = Literal["act", "submit"]

# The calls that make a program an edit, as §5.1 names them; a skill is one
# too, since it can only implement a repair (§9.2.3). Of these, edit and a
# skill change an object's parameter; undo and reset do not.
_EDITS = frozenset({"edit", "undo", "reset", "run_experience"})
_CHANGES = frozenset({"edit", "run_experience"})
_BASIS_PARTS = ("target", "checkpoint", "parameters", "expected", "recheck")
_PHASE_FIELDS = {
    "act": frozenset({"stop", "program", "edit", "references", "submit"}),
    "submit": frozenset({"stop", "references", "submit"}),
}
# For each kind of request: what it holds, and what else it may hold.
_HOLDINGS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "refused": (frozenset({"part", "reason"}), frozenset()),
    "stop": (frozenset({"reason"}), frozenset({"references"})),
    "submit": (frozenset(), frozenset({"submit", "references"})),
    "query": (frozenset({"program"}), frozenset({"submit", "references"})),
    "edit": (frozenset({"program", "edits"}), frozenset({"submit", "references"})),
}
# What a response holds in each phase when it neither stops nor runs a program.
_NOTHING = {
    "act": "a response in the act phase stops or runs a program",
    "submit": "a response in the submit phase decides a submit or stops",
}
# What reading a hostile program can raise, as in the interpreter's audit:
# syntax it cannot use; a lone surrogate, and on 3.10 a null byte too, as
# ValueError (later ones say SyntaxError); and from 3.11 on, an expression
# too deep for the parser's stack, which may also say MemoryError.
_UNREADABLE = (MemoryError, RecursionError, SyntaxError, ValueError)


class Refused(ValueError):
    """What the Runtime cannot take: the ``part`` that was wrong, and why.

    Raised by ``decode`` for a malformed response, by ``Program`` and by
    ``EditBasis`` for what they cannot hold; ``decode`` turns every one of
    them into a refused request. ``ProgramRequest`` itself raises a plain
    ``ValueError`` for a shape no response produces, there being no part of
    a response to name.
    """

    def __init__(self, part: Part, reason: str) -> None:
        super().__init__(reason)
        self.part = part
        self.reason = reason


@dataclass(frozen=True, kw_only=True)
class EditBasis:
    """What a program that edits states before it is run.

    ``target`` is the violation to clear and ``checkpoint`` the measured
    fact the decision rests on; ``expected`` is the change to look for and
    ``recheck`` the relations to measure again afterwards. ``parameters``
    names each object to change and where the value for it comes from.
    """

    target: str
    checkpoint: str
    parameters: Mapping[str, str]
    expected: str
    recheck: tuple[str, ...]

    def __post_init__(self) -> None:
        blank = [
            name
            for name in ("target", "checkpoint", "expected")
            if _text(getattr(self, name)) is None
        ]
        if blank:
            raise Refused(
                "edit basis", "the edit basis has a blank " + " or ".join(blank)
            )
        sources = _sources(self.parameters)
        if sources is None:
            raise Refused(
                "edit basis",
                "the edit basis parameters name each object to change and where "
                "its value comes from",
            )
        recheck = _names(self.recheck)
        if recheck is None:
            raise Refused(
                "edit basis", "the edit basis recheck is a list of nonblank names"
            )
        object.__setattr__(self, "parameters", MappingProxyType(sources))
        object.__setattr__(self, "recheck", recheck)


@dataclass(frozen=True, kw_only=True)
class Program:
    """A program the Actor sent: its source, the names it calls, its basis if it edits.

    ``calls`` holds every name the program calls anywhere in its source, in
    a branch taken or not. It is read off the source's syntax tree when the
    record is made, so it always matches the source. A program that calls an
    edit tool must hold the basis the Actor stated for it, and only such a
    program may hold one. A call to ``edit`` or a skill changes an object, so
    that basis names an object with its parameter source and a relation to
    recheck; undo and reset change no object's parameter and may leave both
    empty.
    """

    source: str
    basis: EditBasis | None = None
    calls: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        if _text(self.source) is None:
            raise Refused("program", "a program is a nonblank string of Python")
        object.__setattr__(self, "calls", _called(self.source))
        edits = sorted(self.calls & _EDITS)
        if not edits:
            if self.basis is not None:
                raise Refused(
                    "edit basis", "the edit basis is given for a program with no edit call"
                )
            return
        if self.basis is None:
            raise Refused("edit basis", f"a program that calls {edits[0]} needs its basis")
        if self.calls & _CHANGES and not (self.basis.parameters and self.basis.recheck):
            raise Refused(
                "edit basis",
                "an edit call changes an object: the basis needs parameters and a recheck",
            )


@dataclass(frozen=True, kw_only=True)
class ProgramRequest:
    """What the Actor asked for.

    ``kind`` is a ``stop`` with its ``reason``; a program without a basis
    (``query``); a program with one (``edit``); a submit decision (``submit``:
    True asks, False declines); or a ``refused`` response, which names the
    ``part`` that was wrong, says why in ``reason``, and carries nothing that
    could run or advance. A ``query`` promises no edit, not that nothing
    happens: it may still call ``verify``. ``submit`` beside a program is
    only the application: whether a candidate passed or was accepted is
    decided elsewhere and never recorded here. ``references`` is the advice
    the model cited; a skill the program may run is a call in
    ``program.calls``, a different thing. Frozen. A request that holds an
    editing program cannot be hashed; a digest of a request is taken from the
    raw response elsewhere.
    """

    kind: Kind
    part: Part | None
    reason: str
    program: Program | None
    references: tuple[str, ...]
    submit: bool

    def __post_init__(self) -> None:
        references = _names(self.references)
        if references is None:
            raise ValueError("references is a list of nonblank names")
        object.__setattr__(self, "references", references)
        edits = self.program is not None and self.program.basis is not None
        held = {
            name
            for name, value in (
                ("part", _text(self.part)),
                ("reason", _text(self.reason)),
                ("program", self.program is not None),
                ("edits", edits),
                ("references", references),
                ("submit", self.submit),
            )
            if value
        }
        if self.kind not in _HOLDINGS:
            raise ValueError(f"unknown kind: {self.kind}")
        required, optional = _HOLDINGS[self.kind]
        if not required <= held <= required | optional:
            raise ValueError(
                f"the {self.kind} request holds {sorted(required)} and at most "
                f"{sorted(optional)}, not {sorted(held)}"
            )


def _mapping(value: object) -> dict[str, object] | None:
    """A JSON object: a dict whose keys are all strings, or None.

    Only a dict, that being all a decoded response holds. ``_names`` and
    ``_sources`` are looser because they serve the records as well.
    """
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        return None
    return value


def _text(value: object) -> str | None:
    """A nonblank string, kept as written, or None."""
    return value if type(value) is str and value.strip() else None


def _names(value: object) -> tuple[str, ...] | None:
    """A list of nonblank strings, kept as written, or None.

    A tuple is taken too, and a list is kept as a tuple: a record rebuilt by
    ``replace`` hands back the tuple the record kept.
    """
    if not isinstance(value, (list, tuple)) or any(_text(item) is None for item in value):
        return None
    return tuple(cast(str, item) for item in value)


def _sources(value: object) -> dict[str, str] | None:
    """For each object to change, where the value for it comes from, or None.

    Any mapping is taken, since a rebuilt record hands back the frozen one.
    """
    if not isinstance(value, Mapping):
        return None
    sources: dict[str, str] = {}
    for name, source in value.items():
        origin = _text(source)
        if _text(name) is None or origin is None:
            return None
        sources[cast(str, name)] = origin
    return sources


def _spelled(node: ast.AST) -> str | None:
    """The name a node spells: a bare ``name`` or an attribute ``...name``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _callee(call: ast.Call) -> str | None:
    """The name a call is made under: ``name(...)`` or ``...name(...)``."""
    return _spelled(call.func)


def _called(program: str) -> frozenset[str]:
    """The names a program calls, read off its syntax tree. Nothing is run.

    Refuses source the parser cannot read, a program that calls ``submit``,
    and one that uses the name of an edit tool for anything but calling it.
    """
    with warnings.catch_warnings():
        # An obsolete escape in a string is for the interpreter to judge when
        # the program runs: 3.12 warns of it as SyntaxWarning, 3.10 and 3.11
        # as DeprecationWarning. This read neither refuses it nor passes it on.
        warnings.simplefilter("ignore", (SyntaxWarning, DeprecationWarning))
        try:
            tree = ast.parse(program)
        except _UNREADABLE as wrong:
            place = (
                f" ({wrong.msg}, line {wrong.lineno})"
                if isinstance(wrong, SyntaxError)
                else ""
            )
            raise Refused(
                "program", "the program is not Python the Runtime can read" + place
            ) from wrong
    called: set[str] = set()
    call_sites: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_sites.add(id(node.func))
            name = _callee(node)
            if name is not None:
                called.add(name)
    # A name is judged only once every call site is known, so the tree is
    # walked a second time.
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        named = _spelled(node)
        if named in _EDITS and id(node) not in call_sites:
            raise Refused(
                "program",
                f"{named} is an edit tool: it is only ever called by that written name "
                f"(line {node.lineno})",
            )
    if "submit" in called:
        raise Refused(
            "program",
            "submit is not a tool: it is a boolean field of the response, "
            "beside the program",
        )
    return frozenset(called)


def _basis(value: object) -> EditBasis:
    body = _mapping(value)
    if body is None:
        raise Refused("edit basis", "the edit basis is an object")
    missing = [name for name in _BASIS_PARTS if name not in body]
    if missing:
        raise Refused("edit basis", "the edit basis is missing " + ", ".join(missing))
    extra = sorted(set(body) - set(_BASIS_PARTS))
    if extra:
        named = ", ".join(_explained(name) for name in extra)
        raise Refused("edit basis", "unknown fields in the edit basis: " + named)
    return EditBasis(
        target=cast(str, body["target"]),
        checkpoint=cast(str, body["checkpoint"]),
        parameters=cast(Mapping[str, str], body["parameters"]),
        expected=cast(str, body["expected"]),
        recheck=cast(tuple[str, ...], body["recheck"]),
    )


def _explained(name: str, phase: Phase = "act") -> str:
    """An unknown field's name, saying where it belongs; in the submit phase nowhere."""
    if phase == "submit":
        return f"{name} (the submit phase takes only a submit decision or a stop)"
    if name in _BASIS_PARTS:
        return (
            f"{name} (it belongs in the edit basis, "
            "which only a program that edits carries)"
        )
    if name == "advice":
        return f"{name} (advice the model cited belongs in the response's references)"
    return name


def _decode(response: object, phase: Phase) -> ProgramRequest:
    body = _mapping(response)
    if body is None:
        raise Refused("response", "response is not an object")
    extra = sorted(set(body) - _PHASE_FIELDS[phase])
    if extra:
        named = ", ".join(_explained(name, phase) for name in extra)
        raise Refused("response", "unknown fields: " + named)
    references = _names(body.get("references", []))
    if references is None:
        raise Refused("references", "references is a list of advice names")
    submit = False
    if "submit" in body:
        if type(body["submit"]) is not bool:
            raise Refused("submit", "submit must be a boolean")
        submit = body["submit"]
    stopping, running = "stop" in body, "program" in body
    if stopping and running:
        raise Refused("response", "a response stops or runs a program, not both")
    if stopping:
        stray = [name for name in ("edit", "submit") if name in body]
        if stray:
            raise Refused(
                "response", "a stop only gives a reason, not " + " or ".join(stray)
            )
        reason = _text(body["stop"])
        if reason is None:
            raise Refused("stop", "stop needs a reason")
        return ProgramRequest(
            kind="stop",
            part=None,
            reason=reason,
            program=None,
            references=references,
            submit=False,
        )
    if running:
        basis = _basis(body["edit"]) if "edit" in body else None
        program = Program(source=cast(str, body["program"]), basis=basis)
        return ProgramRequest(
            kind="edit" if program.basis is not None else "query",
            part=None,
            reason="",
            program=program,
            references=references,
            submit=submit,
        )
    if phase == "act" or "submit" not in body:
        raise Refused("response", _NOTHING[phase])
    return ProgramRequest(
        kind="submit",
        part=None,
        reason="",
        program=None,
        references=references,
        submit=submit,
    )


def decode(response: object, phase: Phase) -> ProgramRequest:
    """Turn what the Actor returned into a request, or a refusal that advances nothing.

    In the ``act`` phase the response stops with a reason or runs a program,
    possibly beside a submit application. In the ``submit`` phase it decides
    a submit or stops; a submit decision on its own belongs there, so the
    Runtime asks for it in that phase. The phase is what the Runtime is
    asking for, not the edit stage of a draft, which the dispatcher closes.
    Anything else is refused with the part that was wrong; nothing the model
    returns makes this raise.
    """
    if phase not in _PHASE_FIELDS:
        raise ValueError(f"unknown phase: {phase}")
    try:
        return _decode(response, phase)
    except Refused as refused:
        return ProgramRequest(
            kind="refused",
            part=refused.part,
            reason=refused.reason,
            program=None,
            references=(),
            submit=False,
        )
