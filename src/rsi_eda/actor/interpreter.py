"""R08: run one of the Actor's programs inside a whitelisted subset of Python.

``execute`` never hands the source to ``eval``, ``exec`` or ``compile``: it
walks the syntax tree itself. A program may assign, branch, loop, define
plain functions and call tools; anything else in its tree is refused before
a step runs. Nothing in the subset reaches a file, the network, the scorer
or an object's attributes: a program's only way out is the channel, which
the dispatcher checks call by call (R09). Tools are not values, so a tool is
reached only by being called under its written name. What crosses the
channel is copied both ways, so a program can change nothing the Runtime
holds, and nothing it made can change the record afterwards.

``Limits`` cap steps, depth, tool calls, allocation and wall-clock time.
They count what a program does; they are not a process's CPU and memory
limits. Use execute_isolated for model programs (§5.2). The plain
in-process execute is for trusted local checks and the worker itself.
"""

import ast
import math
import operator
import re
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, Protocol, Sized, cast

from .isolated_worker import execute_isolated as execute_isolated

Outcome = Literal["COMPLETED", "DENIED", "EXHAUSTED", "REFUSED", "FAILED"]
Answer = Literal["done", "refused", "failed"]

# The interpreter recurses on its own host stack, a few frames for every
# level a program nests, so depth has a ceiling whatever the limits ask for:
# 64 levels stay near a quarter of Python's default limit of 1000 frames. A
# host that lowered that limit is caught in ``_Run.run``.
_CEILING = 64
_NAMED = ("source_bytes", "nodes", "steps", "depth", "calls", "values", "seconds")
# What a program may write as a literal and what a tool may answer: data and
# nothing else. Lists, tuples and dicts of the same are taken too.
_DATA = (bool, int, float, str, type(None))
# A float written out in full, with its digits grouped, runs to a few hundred
# characters at most.
_FLOAT_AT_MOST = 600
# What reading a hostile program can raise: syntax it cannot use, nesting or a
# unary chain past the parser's stack, a null byte or a lone surrogate.
_UNREADABLE = (MemoryError, RecursionError, SyntaxError, ValueError)


class Reply(Protocol):
    """What the channel answers a call with: a value, a refusal, or a failure.

    The value is plain data—numbers, strings, None, lists, tuples and dicts
    of the same, all the way down—because that is all a program can index.
    Anything else fails the call. The reply is read once and not kept: the
    record keeps its own copy, ``Answered``.
    """

    @property
    def outcome(self) -> Answer: ...

    @property
    def value(self) -> object: ...

    @property
    def reason(self) -> str: ...


class Channel(Protocol):
    """The only way out of a program: each call reaches the dispatcher through it.

    It receives copies of what the program passed, and what it answers is
    copied before the program sees it, so neither side can change the other's.
    """

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> Reply: ...


@dataclass(frozen=True, kw_only=True)
class Limits:
    """What one program may use.

    ``source_bytes`` and ``nodes`` bound the program before it runs.
    ``steps`` counts every statement run and expression evaluated, which
    bounds loops. ``depth`` bounds nested statements, nested expressions,
    nested calls and nested comprehensions together, recursion with them.
    ``calls`` bounds calls through the channel. ``values`` bounds allocation,
    counted in characters, items, entries and bits, in everything the program
    creates or is handed, put together; a size that can be told beforehand is
    checked before anything is created. ``seconds`` is wall-clock time from
    the start.
    """

    source_bytes: int
    nodes: int
    steps: int
    depth: int
    calls: int
    values: int
    seconds: float

    def __post_init__(self) -> None:
        for name in _NAMED:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} is a positive limit")
        if self.depth > _CEILING:
            raise ValueError(f"depth is at most {_CEILING}: the interpreter nests as deep")


@dataclass(frozen=True, kw_only=True)
class Answered:
    """The record's copy of what a call brought back.

    For an answer, its value as it was at the call. For a call that brought
    none back, no value and why in ``reason``: the channel raised, refused or
    failed, or what it answered was not data, could not be copied, or was
    past the budget.
    """

    outcome: Answer
    value: object = None
    reason: str = ""


@dataclass(frozen=True, kw_only=True)
class Exchange:
    """One call a program made through the channel, and what came back.

    Both sides are copies taken at the call, so later changes on either side
    leave the record as it was.
    """

    tool: str
    arguments: tuple[object, ...]
    keywords: Mapping[str, object]
    reply: Answered

    def __post_init__(self) -> None:
        object.__setattr__(self, "keywords", MappingProxyType(dict(self.keywords)))


@dataclass(frozen=True, kw_only=True)
class ProgramResult:
    """How a program ended, and what it used.

    ``outcome`` is ``COMPLETED`` when the program ran to its end; ``DENIED``
    when its source was outside the subset or over a size limit, in which
    case not a step ran; ``EXHAUSTED`` when a limit stopped it; ``REFUSED``
    when the channel refused a call; ``FAILED`` on an error of the program's
    own or of a tool. ``reason`` says which, for everything but a completed
    program. ``seconds`` is wall-clock time from the start, and
    ``exchanges`` lists the calls in the order made. What the program worked
    out for itself is not in here: it leaves the program only as an argument
    of a call.
    """

    outcome: Outcome
    reason: str
    source_bytes: int
    nodes: int
    steps: int
    calls: int
    seconds: float
    exchanges: tuple[Exchange, ...]

    def __post_init__(self) -> None:
        if self.calls != len(self.exchanges):
            raise ValueError("calls counts the exchanges")
        if min(self.source_bytes, self.nodes, self.steps, self.calls, self.seconds) < 0:
            raise ValueError("what a program used is counted, and not below zero")
        if self.outcome == "DENIED" and (self.steps or self.calls):
            raise ValueError("a denied program never ran")


# What a program may be written with. Everything else in its tree is refused.
_SUBSET = frozenset(
    {
        # statements
        ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.While,
        ast.FunctionDef, ast.Pass, ast.Break, ast.Continue, ast.Return,
        # expressions
        ast.Constant, ast.Name, ast.Tuple, ast.List, ast.Dict, ast.IfExp, ast.BinOp,
        ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call, ast.keyword, ast.Subscript,
        ast.Slice, ast.ListComp, ast.comprehension, ast.JoinedStr, ast.FormattedValue,
        # what holds the tree together
        ast.Load, ast.Store, ast.arguments, ast.arg,
        # operators
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
        ast.Is, ast.IsNot,
    }
)
# Only what is pure: nothing here reads, writes, imports, reflects or reaches a
# file. ``range`` is not here: ``_Run.ranged`` makes it the list of its numbers.
# What would be lazy is a list too, so a program holds nothing but plain data.
_BUILTINS: Mapping[str, Callable[..., object]] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": lambda *items, **options: list(enumerate(*items, **options)),
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
    "round": round, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": lambda *items, **options: list(zip(*items, **options)),
}
_BINARY: Mapping[type[ast.operator], Callable[..., object]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: Mapping[type[ast.unaryop], Callable[..., object]] = {
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_COMPARE: Mapping[type[ast.cmpop], Callable[..., object]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b, ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
_NUMBERS = re.compile(r"\d+")
_BOXES = (list, tuple, dict)
_NOT_TEXT = "a list, tuple or dict is passed on as it is, not turned into text"
_RANGE = cast(Callable[..., range], range)


class _Sent(NamedTuple):
    """What a program passed to a call, copied before the channel saw it."""

    arguments: tuple[object, ...]
    keywords: dict[str, object]


class _Stopped(Exception):
    """Why a program stopped before its end."""

    def __init__(self, outcome: Outcome, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason


class _Returned(Exception):
    def __init__(self, value: object) -> None:
        super().__init__("return")
        self.value = value


class _Leaving(Exception):
    """A ``break`` (not ``again``) or a ``continue`` leaving the innermost loop."""

    def __init__(self, again: bool) -> None:
        super().__init__("continue" if again else "break")
        self.again = again


def _at(node: ast.AST) -> str:
    """Where a node is written, when it has a line of its own."""
    line = getattr(node, "lineno", None)
    return f" (line {line})" if line is not None else ""


def _describe(wrong: Exception) -> str:
    return f"{type(wrong).__name__}: {wrong}"


def _audit(value: object) -> int | None:
    """How much of the budget a tool's answer holds, or None if it is not data.

    The answer is walked all the way down. A structure that contains itself
    is walked once, and one met twice is charged its own slots both times:
    that errs on the side of counting more, never less.
    """
    size = 0
    seen: set[int] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        kind = type(item)
        if kind is int:
            size += cast(int, item).bit_length()
        elif kind is str:
            size += len(cast(str, item))
        elif kind is list or kind is tuple:
            members = cast(Sequence[object], item)
            size += len(members)
            if id(item) not in seen:
                seen.add(id(item))
                stack.extend(members)
        elif kind is dict:
            table = cast(dict[object, object], item)
            size += len(table)
            if id(item) not in seen:
                seen.add(id(item))
                stack.extend(table.keys())
                stack.extend(table.values())
        elif kind not in _DATA:
            return None
    return size


def _widest(spec: str, value: object) -> int:
    """An upper bound on how long ``format(value, spec)`` can come out.

    The numbers written in the spec are its width and its precision. What
    they apply to adds no more than its own length: a string's, an integer's
    digits in any base (twice its bits, and sixteen for a sign, a prefix and
    grouping), or a float written out in full.
    """
    numbers = sum(int(run) for run in _NUMBERS.findall(spec))
    if type(value) is int:
        return numbers + 2 * value.bit_length() + 16
    if type(value) is float:
        return numbers + _FLOAT_AT_MOST
    if type(value) is str:
        return numbers + len(value) + 16
    return numbers + 16


def _fancy(definition: ast.FunctionDef) -> bool:
    """Whether a ``def`` is more than plain positional parameters and a body."""
    arguments = definition.args
    return bool(
        definition.decorator_list
        or definition.returns
        or arguments.defaults
        or arguments.vararg
        or arguments.kwarg
        or arguments.kwonlyargs
        or arguments.posonlyargs
        or any(parameter.annotation for parameter in arguments.args)
    )


def _outside(tree: ast.Module) -> str | None:
    """Why a tree is not inside the subset, or None when all of it is."""
    for node in ast.walk(tree):
        if type(node) not in _SUBSET:
            return f"{type(node).__name__} is not in the subset{_at(node)}"
        if isinstance(node, ast.Constant) and type(node.value) not in _DATA:
            named = type(node.value).__name__
            return f"a {named} constant is not in the subset{_at(node)}"
        if isinstance(node, ast.Call) and any(kw.arg is None for kw in node.keywords):
            return f"**arguments are not in the subset{_at(node)}"
        if isinstance(node, ast.Dict) and any(key is None for key in node.keys):
            return f"**unpacking is not in the subset{_at(node)}"
        if isinstance(node, ast.comprehension) and node.is_async:
            return f"async comprehensions are not in the subset{_at(node)}"
        if isinstance(node, ast.FunctionDef) and _fancy(node):
            return (
                f"a def with decorators, defaults or annotations is not in the subset"
                f"{_at(node)}"
            )
    return None


def _power_size(base: int, exponent: int) -> int:
    """An upper bound, to within a few bits, on the size of ``base ** exponent``.

    Up to a trillion the float logarithm is that exact. Past it no float
    holds the exponent, so its size times the base's bits stands in: an
    overshoot, and such a power is past any budget anyway.
    """
    if base in (0, 1, -1):
        return 2
    if exponent.bit_length() > 40:
        return exponent * base.bit_length()
    return int(exponent * math.log2(abs(base))) + 4


def _extent(kind: type[ast.operator], left: object, right: object) -> int | None:
    """How much an operation will create, when that can be told before it runs."""
    sequences = (str, list, tuple)
    if kind is ast.Add and isinstance(left, sequences) and type(left) is type(right):
        return len(left) + len(cast(Sized, right))
    if kind is ast.Mult and isinstance(left, sequences) and type(right) is int:
        return len(left) * right
    if kind is ast.Mult and type(left) is int and isinstance(right, sequences):
        return len(right) * left
    if kind is ast.Pow and type(left) is int and type(right) is int and right >= 0:
        return _power_size(left, right)
    return None


def _failed(wrong: Exception) -> _Stopped:
    """The stop owed to an error of the program's own."""
    return _Stopped("FAILED", _describe(wrong))


def _getitem(container: object, index: object) -> object:
    """``container[index]``; what the program gets wrong is its own error."""
    try:
        return operator.getitem(cast(Any, container), index)
    except Exception as wrong:
        raise _failed(wrong) from wrong


def _setitem(container: object, index: object, value: object) -> None:
    """``container[index] = value``; what the program gets wrong is its own error."""
    try:
        operator.setitem(cast(Any, container), index, value)
    except Exception as wrong:
        raise _failed(wrong) from wrong


def _iterate(value: object) -> Iterator[object]:
    """Step through ``value``; a step that fails is an error of the program's."""
    try:
        items = iter(cast(Any, value))
    except Exception as wrong:
        raise _failed(wrong) from wrong
    while True:
        try:
            yield next(items)
        except StopIteration:
            return
        except Exception as wrong:
            raise _failed(wrong) from wrong


def _builtin(
    name: str, arguments: tuple[object, ...], keywords: dict[str, object]
) -> object:
    """A pure function of the subset; what the program gets wrong is its own error."""
    try:
        return _BUILTINS[name](*arguments, **keywords)
    except Exception as wrong:
        raise _failed(wrong) from wrong


class _Run:
    """One program's run: its counters, its scopes and the walk of its tree.

    ``statement`` and ``evaluate`` count a step and a level of depth around
    the node they hand to ``perform`` and ``value``, which only dispatch.
    The ``try`` blocks around single operations are narrow on purpose: a
    limit stopping the program raises ``_Stopped`` from outside them, so a
    limit is never mistaken for an error of the program's.
    """

    def __init__(
        self, limits: Limits, channel: Channel, clock: Callable[[], float]
    ) -> None:
        self.limits = limits
        self.channel = channel
        self.clock = clock
        self.started = clock()
        self.steps = 0
        self.depth = 0
        self.allocated = 0
        self.source_bytes = 0
        self.nodes = 0
        self.exchanges: list[Exchange] = []
        self.scopes: list[dict[str, object]] = [{}]
        self.functions: dict[str, ast.FunctionDef] = {}

    def run(self, program: str) -> ProgramResult:
        outcome: Outcome = "COMPLETED"
        reason = ""
        try:
            tree = self.admitted(program)
            self.block(tree.body)
            self.on_time()
        except _Stopped as stopped:
            outcome, reason = stopped.outcome, stopped.reason
        except _Returned:
            outcome, reason = "FAILED", "'return' outside a function"
        except _Leaving:
            outcome, reason = "FAILED", "'break' or 'continue' outside a loop"
        except RecursionError:
            outcome, reason = "EXHAUSTED", "the program nested past what the host holds"
        return ProgramResult(
            outcome=outcome,
            reason=reason,
            source_bytes=self.source_bytes,
            nodes=self.nodes,
            steps=self.steps,
            calls=len(self.exchanges),
            seconds=self.clock() - self.started,
            exchanges=tuple(self.exchanges),
        )

    def admitted(self, program: str) -> ast.Module:
        """The tree of a program inside the subset, or why it is not."""
        self.source_bytes = len(program.encode("utf-8", "surrogatepass"))
        if self.source_bytes > self.limits.source_bytes:
            raise _Stopped(
                "DENIED",
                f"the program is {self.source_bytes} bytes, "
                f"over {self.limits.source_bytes}",
            )
        with warnings.catch_warnings():
            # An obsolete escape in a string is read here once and for all:
            # this module is the interpreter, and it passes no warning on.
            warnings.simplefilter("ignore", (SyntaxWarning, DeprecationWarning))
            try:
                tree = ast.parse(program)
            except _UNREADABLE as wrong:
                raise _Stopped(
                    "DENIED",
                    f"the program is not Python the Runtime can read: "
                    f"{_describe(wrong)}",
                ) from wrong
        self.nodes = sum(1 for _ in ast.walk(tree))
        if self.nodes > self.limits.nodes:
            raise _Stopped(
                "DENIED", f"the program has {self.nodes} nodes, over {self.limits.nodes}"
            )
        outside = _outside(tree)
        if outside is not None:
            raise _Stopped("DENIED", outside)
        return tree

    # -- counting

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.limits.steps:
            raise _Stopped(
                "EXHAUSTED", f"the program used more than {self.limits.steps} steps"
            )
        self.on_time()

    def on_time(self) -> None:
        if self.clock() - self.started > self.limits.seconds:
            raise _Stopped(
                "EXHAUSTED", f"the program ran past {self.limits.seconds} seconds"
            )

    def enter(self) -> None:
        self.depth += 1
        if self.depth > self.limits.depth:
            raise _Stopped("EXHAUSTED", f"the program nested past {self.limits.depth}")

    def fits(self, size: int) -> bool:
        """Whether ``size`` more can be created; charge nothing."""
        return self.allocated + max(size, 0) <= self.limits.values

    def past_budget(self) -> _Stopped:
        """The stop owed to a program that would create more than it may."""
        return _Stopped(
            "EXHAUSTED", f"the program allocated more than {self.limits.values} values"
        )

    def allocate(self, size: int) -> None:
        """Charge ``size`` against the budget, and stop when it is gone."""
        self.allocated += max(size, 0)
        if not self.fits(0):
            raise self.past_budget()

    def sized(self, value: object) -> object:
        """Charge what an operation or a builtin created, then hand it on."""
        size: int | None = None
        if type(value) is int:
            size = value.bit_length()
        elif isinstance(value, (str, list, tuple, dict)):
            size = len(value)
        if size is not None:
            self.allocate(size)
        return value

    # -- statements

    def block(self, body: Sequence[ast.stmt]) -> None:
        for statement in body:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        self.tick()
        self.enter()
        try:
            self.perform(statement)
        finally:
            self.depth -= 1

    def perform(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Expr):
            self.evaluate(statement.value)
        elif isinstance(statement, ast.Assign):
            value = self.evaluate(statement.value)
            for target in statement.targets:
                self.bind(target, value)
        elif isinstance(statement, ast.AugAssign):
            self.augment(statement)
        elif isinstance(statement, ast.If):
            branch = statement.body if self.evaluate(statement.test) else statement.orelse
            self.block(branch)
        elif isinstance(statement, ast.For):
            self.for_loop(statement)
        elif isinstance(statement, ast.While):
            self.while_loop(statement)
        elif isinstance(statement, ast.FunctionDef):
            self.functions[statement.name] = statement
        elif isinstance(statement, ast.Pass):
            pass
        elif isinstance(statement, ast.Return):
            value = None if statement.value is None else self.evaluate(statement.value)
            raise _Returned(value)
        elif isinstance(statement, ast.Break):
            raise _Leaving(again=False)
        elif isinstance(statement, ast.Continue):
            raise _Leaving(again=True)
        else:
            # ``_outside`` has been over the whole tree, so this is not reached.
            raise _Stopped("FAILED", f"{type(statement).__name__} is not in the subset")

    def for_loop(self, statement: ast.For) -> None:
        for item in _iterate(self.evaluate(statement.iter)):
            self.bind(statement.target, item)
            try:
                self.block(statement.body)
            except _Leaving as leaving:
                if not leaving.again:
                    break
        else:
            self.block(statement.orelse)

    def while_loop(self, statement: ast.While) -> None:
        while self.evaluate(statement.test):
            try:
                self.block(statement.body)
            except _Leaving as leaving:
                if not leaving.again:
                    break
        else:
            self.block(statement.orelse)

    def augment(self, statement: ast.AugAssign) -> None:
        value = self.evaluate(statement.value)
        target = statement.target
        if isinstance(target, ast.Name):
            self.scopes[-1][target.id] = self.combine(
                type(statement.op), self.load(target), value
            )
        elif isinstance(target, ast.Subscript):
            container = self.evaluate(target.value)
            index = self.evaluate(target.slice)
            current = _getitem(container, index)
            _setitem(container, index, self.combine(type(statement.op), current, value))
        else:
            # ``_outside`` has been over the whole tree, so this is not reached.
            raise _Stopped("FAILED", f"{type(target).__name__} is not in the subset")

    def bind(self, target: ast.expr, value: object) -> None:
        if isinstance(target, ast.Name):
            self.scopes[-1][target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            self.unpack(target, value)
        elif isinstance(target, ast.Subscript):
            container = self.evaluate(target.value)
            index = self.evaluate(target.slice)
            if type(index) is slice:
                self.growth(container, index, value)
            _setitem(container, index, value)
        else:
            # ``_outside`` has been over the whole tree, so this is not reached.
            raise _Stopped("FAILED", f"{type(target).__name__} is not in the subset")

    def growth(self, container: object, index: slice, value: object) -> None:
        """Charge what assigning ``value`` to a slice adds, before it is added."""
        try:
            first, last, stride = index.indices(len(cast(Sized, container)))
            wider = len(cast(Sized, value)) - len(range(first, last, stride))
        except Exception as wrong:
            raise _failed(wrong) from wrong
        self.allocate(max(wider, 0))

    def unpack(self, target: ast.Tuple | ast.List, value: object) -> None:
        try:
            items = cast(list[object], list(cast(Any, value)))
        except Exception as wrong:
            raise _failed(wrong) from wrong
        self.allocate(len(items))
        if len(items) != len(target.elts):
            raise _Stopped(
                "FAILED", f"ValueError: {len(target.elts)} targets, {len(items)} values"
            )
        for element, item in zip(target.elts, items):
            self.bind(element, item)

    def load(self, name: ast.Name) -> object:
        for scope in reversed(self.scopes):
            if name.id in scope:
                return scope[name.id]
        raise _Stopped(
            "FAILED", f"NameError: name '{name.id}' is not defined{_at(name)}"
        )

    # -- expressions

    def evaluate(self, expression: ast.expr) -> object:
        self.tick()
        self.enter()
        try:
            return self.value(expression)
        finally:
            self.depth -= 1

    def value(self, expression: ast.expr) -> object:
        if isinstance(expression, ast.Constant):
            return expression.value
        if isinstance(expression, ast.Name):
            return self.load(expression)
        if isinstance(expression, ast.BinOp):
            return self.combine(
                type(expression.op),
                self.evaluate(expression.left),
                self.evaluate(expression.right),
            )
        if isinstance(expression, ast.Call):
            return self.call(expression)
        if isinstance(expression, ast.Compare):
            return self.compare(expression)
        if isinstance(expression, ast.BoolOp):
            return self.choose(expression)
        if isinstance(expression, ast.UnaryOp):
            return self.unary(expression)
        if isinstance(expression, ast.IfExp):
            taken = self.evaluate(expression.test)
            chosen = expression.body if taken else expression.orelse
            return self.evaluate(chosen)
        if isinstance(expression, ast.Subscript):
            container = self.evaluate(expression.value)
            index = self.evaluate(expression.slice)
            taken = _getitem(container, index)
            # A slice makes something new; an index only hands over what was there.
            return self.sized(taken) if type(index) is slice else taken
        if isinstance(expression, ast.Slice):
            return self.slice(expression)
        if isinstance(expression, ast.Tuple):
            packed = tuple(self.evaluate(element) for element in expression.elts)
            return self.sized(packed)
        if isinstance(expression, ast.List):
            listed = [self.evaluate(element) for element in expression.elts]
            return self.sized(listed)
        if isinstance(expression, ast.Dict):
            keys = [self.evaluate(cast(ast.expr, key)) for key in expression.keys]
            values = [self.evaluate(element) for element in expression.values]
            try:
                table = dict(zip(keys, values))
            except Exception as wrong:
                raise _failed(wrong) from wrong
            return self.sized(table)
        if isinstance(expression, ast.ListComp):
            collected: list[object] = []
            self.collect(expression, 0, collected)
            return self.sized(collected)
        if isinstance(expression, ast.JoinedStr):
            # The whole string is charged once, as it is joined; its pieces are not.
            parts = [cast(str, self.evaluate(part)) for part in expression.values]
            self.allocate(sum(len(part) for part in parts))
            return "".join(parts)
        if isinstance(expression, ast.FormattedValue):
            return self.formatted(expression)
        # ``_outside`` has been over the whole tree, so this is not reached.
        raise _Stopped("FAILED", f"{type(expression).__name__} is not in the subset")

    def slice(self, expression: ast.Slice) -> object:
        lower = None if expression.lower is None else self.evaluate(expression.lower)
        upper = None if expression.upper is None else self.evaluate(expression.upper)
        step = None if expression.step is None else self.evaluate(expression.step)
        return slice(lower, upper, step)

    def combine(self, kind: type[ast.operator], left: object, right: object) -> object:
        if kind is ast.Mod and type(left) is str:
            raise _Stopped(
                "FAILED", "'%' formatting of a string is not in the subset: use an f-string"
            )
        size = _extent(kind, left, right)
        if size is not None:
            # Told beforehand and charged here, the result is not charged again.
            self.allocate(size)
        try:
            value = _BINARY[kind](left, right)
        except Exception as wrong:
            raise _failed(wrong) from wrong
        return value if size is not None else self.sized(value)

    def unary(self, expression: ast.UnaryOp) -> object:
        operand = self.evaluate(expression.operand)
        if isinstance(expression.op, ast.Not):
            return not operand
        try:
            value = _UNARY[type(expression.op)](operand)
        except Exception as wrong:
            raise _failed(wrong) from wrong
        return self.sized(value)

    def choose(self, expression: ast.BoolOp) -> object:
        want = isinstance(expression.op, ast.And)
        for item in expression.values[:-1]:
            value = self.evaluate(item)
            if bool(value) != want:
                return value
        return self.evaluate(expression.values[-1])

    def compare(self, expression: ast.Compare) -> object:
        left = self.evaluate(expression.left)
        for kind, comparator in zip(expression.ops, expression.comparators):
            right = self.evaluate(comparator)
            try:
                holds = bool(_COMPARE[type(kind)](left, right))
            except Exception as wrong:
                raise _failed(wrong) from wrong
            if not holds:
                return False
            left = right
        return True

    def formatted(self, expression: ast.FormattedValue) -> str:
        value = self.evaluate(expression.value)
        if type(value) in _BOXES:
            # Text of a structure that shares its parts grows with every sharing.
            raise _Stopped("FAILED", _NOT_TEXT)
        try:
            if expression.conversion == ord("r"):
                value = repr(value)
            elif expression.conversion == ord("a"):
                value = ascii(value)
        except Exception as wrong:
            raise _failed(wrong) from wrong
        spec = (
            ""
            if expression.format_spec is None
            else cast(str, self.evaluate(expression.format_spec))
        )
        if spec:
            # A width or a precision can come from a tool's answer, so the
            # size of the result is bounded before the result is made. Without
            # one there is nothing to bound: a number or a string is charged,
            # and its text is no longer than itself.
            try:
                widest = _widest(spec, value)
            except Exception as wrong:
                raise _failed(wrong) from wrong
            if not self.fits(widest):
                raise self.past_budget()
        try:
            return format(value, spec)
        except Exception as wrong:
            raise _failed(wrong) from wrong

    def collect(self, expression: ast.ListComp, index: int, items: list[object]) -> None:
        if index == len(expression.generators):
            items.append(self.evaluate(expression.elt))
            return
        generator = expression.generators[index]
        self.enter()
        self.scopes.append({})
        try:
            for item in _iterate(self.evaluate(generator.iter)):
                self.bind(generator.target, item)
                if all(self.evaluate(test) for test in generator.ifs):
                    self.collect(expression, index + 1, items)
        finally:
            self.scopes.pop()
            self.depth -= 1

    # -- calls

    def call(self, expression: ast.Call) -> object:
        function = expression.func
        if not isinstance(function, ast.Name):
            raise _Stopped(
                "FAILED", f"a call is made by name in this subset{_at(expression)}"
            )
        arguments = tuple(self.evaluate(item) for item in expression.args)
        keywords: dict[str, object] = {}
        for keyword in expression.keywords:
            if keyword.arg is not None:
                keywords[keyword.arg] = self.evaluate(keyword.value)
        name = function.id
        if name in self.functions:
            return self.invoke(self.functions[name], arguments, keywords)
        if name == "range":
            return self.ranged(arguments, keywords)
        if name == "enumerate":
            self.pairs(2, arguments)
        elif name == "zip":
            self.pairs(len(arguments), arguments)
        if name == "str" and arguments and type(arguments[0]) in _BOXES:
            raise _Stopped("FAILED", _NOT_TEXT)
        if name in _BUILTINS:
            made = _builtin(name, arguments, keywords)
            # ``min`` and ``max`` hand over an element already charged for.
            return made if name in ("min", "max") else self.sized(made)
        return self.tool(name, arguments, keywords)

    def pairs(self, columns: int, arguments: tuple[object, ...]) -> None:
        """Charge the tuples ``zip`` and ``enumerate`` make, before they exist."""
        # There are as many as the shortest sequence holds; the start that
        # ``enumerate`` may be given is an integer, not a sequence.
        try:
            widths = [len(cast(Sized, item)) for item in arguments if type(item) is not int]
        except Exception as wrong:
            raise _failed(wrong) from wrong
        self.allocate((min(widths) if widths else 0) * columns)

    def ranged(self, arguments: tuple[object, ...], keywords: dict[str, object]) -> object:
        """``range(...)`` as the list of its numbers, charged before they exist."""
        try:
            span = _RANGE(*arguments, **keywords)
        except Exception as wrong:
            raise _failed(wrong) from wrong
        # A number's bits grow with its absolute value, and the ends of the
        # span are its extremes: the widest of them bounds every number in it.
        bounds = (span.start, span.stop)
        self.allocate(len(span) * max(bound.bit_length() for bound in bounds))
        return list(span)

    def invoke(
        self,
        definition: ast.FunctionDef,
        arguments: tuple[object, ...],
        keywords: dict[str, object],
    ) -> object:
        names = [parameter.arg for parameter in definition.args.args]
        frame: dict[str, object] = {}
        for parameter, value in zip(names, arguments):
            frame[parameter] = value
        for parameter, value in keywords.items():
            if parameter not in names or parameter in frame:
                raise _Stopped(
                    "FAILED",
                    f"TypeError: {definition.name}() got an unexpected argument "
                    f"'{parameter}'",
                )
            frame[parameter] = value
        if len(frame) != len(names):
            raise _Stopped(
                "FAILED", f"TypeError: {definition.name}() is missing an argument"
            )
        self.scopes.append(frame)
        try:
            self.block(definition.body)
            return None
        except _Returned as returned:
            return returned.value
        except _Leaving:
            raise _Stopped("FAILED", "'break' or 'continue' outside a loop") from None
        finally:
            self.scopes.pop()

    def record(self, name: str, sent: _Sent, answered: Answered) -> None:
        """Put a call in the record with what it brought back."""
        self.exchanges.append(
            Exchange(
                tool=name,
                arguments=sent.arguments,
                keywords=sent.keywords,
                reply=answered,
            )
        )

    def tool(
        self, name: str, arguments: tuple[object, ...], keywords: dict[str, object]
    ) -> object:
        """Call through the channel, copying what crosses it both ways."""
        if len(self.exchanges) >= self.limits.calls:
            raise _Stopped(
                "EXHAUSTED", f"the program made more than {self.limits.calls} calls"
            )
        try:
            sent = _Sent(deepcopy(arguments), deepcopy(keywords))
        except Exception as wrong:
            raise _Stopped(
                "FAILED", f"{name} was not called: {_describe(wrong)}"
            ) from wrong
        try:
            reply = self.channel.call(
                name, deepcopy(arguments), deepcopy(keywords)
            )
            # Read once: what is checked is what is copied and recorded.
            outcome, reason, value = reply.outcome, reply.reason, reply.value
        except Exception as wrong:
            self.record(
                name,
                sent,
                Answered(
                    outcome="failed", reason=f"the channel raised {type(wrong).__name__}"
                ),
            )
            raise _Stopped("FAILED", f"{name} failed: {type(wrong).__name__}") from wrong
        if type(reason) is not str:
            self.record(
                name,
                sent,
                Answered(outcome="failed", reason="the channel did not say why in text"),
            )
            raise _Stopped("FAILED", f"{name} did not say why in text")
        if outcome != "done":
            self.record(name, sent, Answered(outcome=outcome, reason=reason))
            raise _Stopped(
                "REFUSED" if outcome == "refused" else "FAILED",
                f"{name} {outcome}: {reason}",
            )
        held = _audit(value)
        if held is None:
            self.record(
                name,
                sent,
                Answered(
                    outcome="failed",
                    reason="the tool answered something that is not data",
                ),
            )
            raise _Stopped("FAILED", f"{name} answered something that is not plain data")
        if not self.fits(held):
            self.record(
                name,
                sent,
                Answered(outcome="failed", reason="the answer was past the budget"),
            )
            raise self.past_budget()
        try:
            answer = deepcopy(value)
        except Exception as wrong:
            self.record(
                name,
                sent,
                Answered(outcome="failed", reason="the answer could not be copied"),
            )
            raise _Stopped(
                "FAILED", f"{name} answered a value that could not be handed over"
            ) from wrong
        self.record(name, sent, Answered(outcome="done", value=answer, reason=reason))
        self.allocate(held)
        return deepcopy(answer)


def execute(
    program: str,
    limits: Limits,
    channel: Channel,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ProgramResult:
    """Run ``program`` under ``limits``, every tool call going through ``channel``.

    Nothing the program does reaches further than the channel, and nothing
    the model wrote makes this raise: every way of stopping is in the result.
    """
    return _Run(limits, channel, clock).run(program)
