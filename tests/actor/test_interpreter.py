"""R08: run a bounded program of the Actor's in a whitelisted subset of Python."""

import signal
import subprocess
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from itertools import chain, count, repeat
from pathlib import Path
from types import FrameType
from typing import Any, Literal, cast

import pytest

from rsi_eda.actor.interpreter import (
    Channel,
    Exchange,
    Limits,
    ProgramResult,
    Reply,
    Answered,
    execute,
)

_SOURCE = (
    "gap = measure(kind='spacing')\n"
    "rule_text = rule(rule_id='M1.S.1')\n"
    "need = 27 - gap\n"
    "if need > 0:\n"
    "    inspect(ref='R@10', offset=need)\n"
    "need\n"
)
_ANSWERS: Mapping[str, object] = {
    "measure": 23,
    "rule": "minimum 27",
    "inspect": {"items": ["R@10"]},
}
_LIMITS = Limits(
    source_bytes=4096, nodes=1000, steps=500, depth=16, calls=8, values=1000, seconds=60.0
)
_TIGHT = Limits(
    source_bytes=4096, nodes=1000, steps=60, depth=6, calls=2, values=200, seconds=1000.0
)
_KEPT = {"digest": "the parent"}


@dataclass(frozen=True, kw_only=True)
class _Reply:
    """What the stand-in channel answers."""

    outcome: Literal["done", "refused", "failed"] = "done"
    value: object = None
    reason: str = ""


Seen = tuple[str, tuple[object, ...], dict[str, object]]


@dataclass
class _Channel:
    """A stand-in for the dispatcher: answers each call as told and remembers it.

    A name in ``answers`` is answered with its value, a name in ``failures``
    is answered with a failure, a name in ``breakdowns`` makes the backend
    raise, and any other name is refused as no tool; ``delay`` is how long
    a call takes. It stands on the Runtime's side of the channel, so what it
    holds—a stand-in for the parent image—must come through every program
    untouched.
    """

    answers: Mapping[str, object]
    failures: frozenset[str] = frozenset()
    breakdowns: frozenset[str] = frozenset()
    delay: float = 0.0
    parent: dict[str, str] = field(default_factory=lambda: dict(_KEPT))
    seen: list[Seen] = field(default_factory=list)

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> Reply:
        self.seen.append((name, arguments, dict(keywords)))
        if self.delay:
            time.sleep(self.delay)
        if name in self.breakdowns:
            raise RuntimeError("the backend is down")
        if name in self.failures:
            return _Reply(outcome="failed", reason="the backend is down")
        if name not in self.answers:
            return _Reply(outcome="refused", reason=f"{name} is not a tool")
        return _Reply(outcome="done", value=self.answers[name])


# 编译期核对：替身通道满足解释器认的通道协议，R09 的 dispatch 也照这个形状接。
_A_CHANNEL: Channel = _Channel(answers={})


def _clock() -> Callable[[], float]:
    """A clock that reads 1.0 at the start and 3.0 from then on."""
    ticks = chain([1.0], repeat(3.0))
    return lambda: next(ticks)


def _late(after: float) -> Callable[[], float]:
    """A clock that reads 0.0 at the start and ``after`` from then on."""
    ticks = chain([0.0], repeat(after))
    return lambda: next(ticks)


def _ticking() -> Callable[[], float]:
    """A clock that reads 0.0 at the start and one more second every read.

    A program that nothing else stops is stopped by its time limit, so a test
    never hangs while it shows that something else should have stopped it.
    """
    ticks = count()
    return lambda: float(next(ticks))


def _ran(
    source: str,
    limits: Limits = _LIMITS,
    channel: _Channel | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[ProgramResult, _Channel]:
    """Run ``source`` on a fresh stand-in channel unless one is given."""
    standing = _Channel(answers=_ANSWERS) if channel is None else channel
    return execute(source, limits, standing, clock=clock or _clock()), standing


def test_bounded_program() -> None:
    # 一段有界的只读程序：三次工具调用经通道拿到结果，
    # 后面的计算用得上前面的结果。
    channel = _Channel(answers=_ANSWERS)

    result = execute(_SOURCE, _LIMITS, channel, clock=_clock())

    assert result == ProgramResult(
        outcome="COMPLETED",
        reason="",
        source_bytes=len(_SOURCE.encode()),
        # 节点是树里的每一个：读写上下文、运算符、关键字参数节点也算。
        # 模块 1，两条带工具调用的赋值各 8，第三条赋值 8，if 连同比较 6，
        # 带两个关键字参数的调用 9，最后一行 3。
        nodes=43,
        # 六条语句，十四个表达式的求值：3 + 3 + 4 + 4 + 4 + 2。
        steps=20,
        calls=3,
        seconds=2.0,
        exchanges=(
            Exchange(
                tool="measure",
                arguments=(),
                keywords={"kind": "spacing"},
                reply=Answered(outcome="done", value=23),
            ),
            Exchange(
                tool="rule",
                arguments=(),
                keywords={"rule_id": "M1.S.1"},
                reply=Answered(outcome="done", value="minimum 27"),
            ),
            Exchange(
                tool="inspect",
                arguments=(),
                keywords={"ref": "R@10", "offset": 4},
                reply=Answered(outcome="done", value={"items": ["R@10"]}),
            ),
        ),
    )
    assert channel.seen == [
        ("measure", (), {"kind": "spacing"}),
        ("rule", (), {"rule_id": "M1.S.1"}),
        ("inspect", (), {"ref": "R@10", "offset": 4}),
    ]
    # 通道那一侧的东西原样没动。
    assert channel.parent == _KEPT


def test_denied_access(tmp_path: Path) -> None:
    # 不在子集里的写法：一步都没跑就拒绝，点名是哪种写法、在哪一行；
    # 后面的调用不会发生。
    for source, named in (
        ("import os\nos.system('touch x')\n", "Import"),
        ("from os import system\n", "ImportFrom"),
        ("inspect(ref=path.name)\n", "Attribute"),
        ("socket.create_connection(('host', 80))\n", "Attribute"),
        ("data = open('/etc/passwd').read()\n", "Attribute"),
        ("inspect(ref='R@10')\nimport os\n", "Import"),
    ):
        result, channel = _ran(source)

        assert (result.outcome, result.steps, result.calls) == ("DENIED", 0, 0), source
        assert named in result.reason, (source, result.reason)
        assert channel.parent == _KEPT

    # 子集里没有文件、网络和评分：这些名字不是工具，到了通道就被拒，什么都没发生。
    canary = tmp_path / "touched"
    for source, tool in (
        (f"open('{canary}', 'w')\n", "open"),
        ("score(path='candidate.gds')\n", "score"),
    ):
        result, channel = _ran(source)

        assert result.outcome == "REFUSED", (source, result)
        assert tool in result.reason, (source, result.reason)
        assert [seen[0] for seen in channel.seen] == [tool]
    assert not canary.exists()

    # 工具不是值：改图工具的名字拿去赋值，程序自己出错，调用一次都没发出去。
    result, channel = _ran("f = edit\nf(id='B')\n")
    assert result.outcome == "FAILED", result
    assert "NameError" in result.reason and "'edit'" in result.reason, result.reason
    assert channel.seen == []

    # 循环、递归、CPU、内存、墙钟：每一项都停得下来，停在哪儿说得清，
    # 停下之后不再有调用。
    for source, clock, named, made in (
        ("while True:\n    inspect(ref='R@10')\n", _ticking(), "calls", 2),
        ("x = 0\nwhile x < 10000:\n    x = x + 1\n", _ticking(), "steps", 0),
        ("def f(n):\n    return f(n + 1)\n\nf(0)\n", _ticking(), "nested", 0),
        ("x = 'a' * 100000000\n", _ticking(), "values", 0),
        ("xs = [0] * 150\nys = xs + xs\n", _ticking(), "values", 0),
        ("while True:\n    pass\n", _late(1001.0), "seconds", 0),
    ):
        result, channel = _ran(source, _TIGHT, clock=clock)

        assert result.outcome == "EXHAUSTED", (source, result)
        assert named in result.reason, (source, result.reason)
        assert result.steps <= _TIGHT.steps + 1, (source, result)
        assert len(channel.seen) == made, (source, channel.seen)
        assert channel.parent == _KEPT


_LANGUAGE = (
    "def widen(gap, minimum):\n"
    "    if gap < minimum:\n"
    "        return minimum - gap\n"
    "    return 0\n"
    "gaps = [23, 29, 31]\n"
    "a = b = 7\n"
    "a += 2\n"
    "b *= 3\n"
    "mod = 7 % 4\n"
    "needs = [widen(gap, 27) for gap in gaps if gap != 29]\n"
    "kept = [gap for gap in gaps if gap != 29]\n"
    "later = [gap for gap in gaps if gap != 29 if gap > 23]\n"
    "pairs = [(x, y) for x in (1, 2) for y in (3, 4)]\n"
    "table = {'worst': min(gaps), 'count': len(gaps)}\n"
    "table['at'] = list(enumerate(gaps))[1]\n"
    "xs = [1, 2]\n"
    "xs[0] += 10\n"
    "first, second = xs\n"
    "left, (mid, right) = (1, (2, 3))\n"
    "order = sorted(gaps, reverse=True)[0]\n"
    "kind = 'wide' if order > 27 else 'narrow'\n"
    "other = 'wide' if order < 27 else 'narrow'\n"
    "back = gaps[-1:0:-1]\n"
    "pair = (1, 2)\n"
    "is_pair = pair == (1, 2)\n"
    "flag = not 0\n"
    "chained = 1 < 3 > 2\n"
    "shown = f'{kind!r}'\n"
    "text = f'R@10 needs {needs[0]:02d} of {sum(needs)}'\n"
    "inspect(ref=text, worst=table['worst'], top=order, at=table['at'], tail=gaps[1:],\n"
    "        a=a, b=b, pairs=pairs, xs=xs, first=first, second=second,\n"
    "        parts=(left, mid, right), kind=kind, back=back, is_pair=is_pair,\n"
    "        flag=flag, chained=chained, shown=shown, kept=kept, later=later, mod=mod,\n"
    "        other=other)\n"
)
_LOOPING = (
    "found = -1\n"
    "for gap in (23, 29, 31):\n"
    "    if gap == 29:\n"
    "        found = gap\n"
    "        break\n"
    "else:\n"
    "    found = 0\n"
    "even = 0\n"
    "for gap in (23, 30, 31):\n"
    "    if gap % 2:\n"
    "        continue\n"
    "    even = even + 1\n"
    "untouched = 0\n"
    "for gap in (23, 29, 31):\n"
    "    pass\n"
    "else:\n"
    "    untouched = 5\n"
    "n = 9\n"
    "while n > 0:\n"
    "    n = n - 4\n"
    "m = 9\n"
    "while True:\n"
    "    m = m - 4\n"
    "    if m < 0:\n"
    "        break\n"
    "we = 0\n"
    "while we < 2:\n"
    "    we = we + 1\n"
    "else:\n"
    "    we = 5\n"
    "wb = 0\n"
    "while True:\n"
    "    break\n"
    "else:\n"
    "    wb = 5\n"
    "inspect(ref='R@10', found=found, even=even, untouched=untouched, n=n, m=m,\n"
    "        we=we, wb=wb)\n"
)
_FUNCTIONS = (
    "x = 1\n"
    "def add(a, b):\n"
    "    return a + b\n"
    "def fact(n):\n"
    "    if n < 2:\n"
    "        return 1\n"
    "    return n * fact(n - 1)\n"
    "def shadow(x):\n"
    "    return x\n"
    "def reads():\n"
    "    return x\n"
    "inspect(ref='R@10', sum=add(b=2, a=1), fact=fact(3), "
    "shadow=shadow(5), reads=reads())\n"
)


@pytest.mark.parametrize(
    "source, carried",
    (
        pytest.param(
            _LANGUAGE,
            {
                "ref": "R@10 needs 04 of 4",
                "worst": 23,
                "top": 31,
                "at": (1, 29),
                "tail": [29, 31],
                "a": 9,
                "b": 21,
                "pairs": [(1, 3), (1, 4), (2, 3), (2, 4)],
                "xs": [11, 2],
                "first": 11,
                "second": 2,
                "parts": (1, 2, 3),
                "kind": "wide",
                "back": [31, 29],
                "is_pair": True,
                "flag": True,
                "chained": True,
                "shown": "'wide'",
                "kept": [23, 31],
                "later": [31],
                "other": "narrow",
                "mod": 3,
            },
            id="expressions",
        ),
        pytest.param(
            _LOOPING,
            {
                "ref": "R@10",
                "found": 29,
                "even": 1,
                "untouched": 5,
                "n": -3,
                "m": -3,
                "we": 5,
                "wb": 0,
            },
            id="loops",
        ),
        pytest.param(
            _FUNCTIONS,
            {"ref": "R@10", "sum": 3, "fact": 6, "shadow": 5, "reads": 1},
            id="functions",
        ),
    ),
)
def test_the_subset_runs(source: str, carried: Mapping[str, object]) -> None:
    # 子集本身算得对：算出来的值经最后一次调用带出来看。
    result, channel = _ran(source)

    assert (result.outcome, result.reason) == ("COMPLETED", ""), result
    assert channel.seen == [("inspect", (), carried)], channel.seen


@pytest.mark.parametrize(
    "source, named",
    (
        pytest.param("1 / 0\n", "ZeroDivisionError", id="division"),
        pytest.param("'a' + 1\n", "TypeError", id="types"),
        pytest.param("{}['k']\n", "KeyError", id="key"),
        pytest.param("[1][5]\n", "IndexError", id="index"),
        pytest.param("y = x + 1\n", "NameError", id="undefined-name"),
        pytest.param("y = x + 1\n", "'x'", id="which-name"),
        pytest.param("[1][0](3)\n", "made by name", id="calling-a-value"),
        pytest.param("a, b = (1, 2, 3)\n", "2 targets, 3 values", id="unpacking"),
        pytest.param("int('x')\n", "ValueError", id="builtin"),
        pytest.param("len(3)\n", "TypeError", id="builtin-types"),
        pytest.param("x = {[1]: 2}\n", "TypeError", id="unhashable-key"),
        pytest.param("xs = [1]\nxs[5] = 2\n", "IndexError", id="assignment-index"),
        pytest.param("xs = range(1, 5, 0)\n", "ValueError", id="zero-step"),
        pytest.param("for x in 5:\n    pass\n", "TypeError", id="uniterable"),
        pytest.param("return 1\n", "'return' outside a function", id="return"),
        pytest.param("break\n", "'break' or 'continue' outside a loop", id="break"),
        pytest.param(
            "def f():\n    break\n\nfor i in range(2):\n    f()\n",
            "'break' or 'continue' outside a loop",
            id="break-inside-a-function",
        ),
        pytest.param("def f(a):\n    return a\n\nf()\n", "missing an argument", id="arity"),
        pytest.param(
            "def f(a):\n    return a\n\nf(1, a=2)\n", "unexpected argument", id="repeated"
        ),
        pytest.param(
            "def f(a):\n    return a\n\nf(1, b=2)\n",
            "unexpected argument 'b'",
            id="keyword",
        ),
    ),
)
def test_a_program_of_its_own_errors_fails(source: str, named: str) -> None:
    result, channel = _ran(source)

    assert result.outcome == "FAILED", (source, result)
    assert named in result.reason, (source, result.reason)
    assert channel.seen == [], (source, channel.seen)


@pytest.mark.parametrize(
    "source, named",
    (
        pytest.param("f = lambda a: a\n", "Lambda", id="lambda"),
        pytest.param(
            "def g(a, b=1):\n    return a\n", "decorators, defaults", id="default-value"
        ),
        pytest.param(
            "def g(a, /, b):\n    return a\n", "decorators, defaults", id="positional-only"
        ),
        pytest.param("def g(*a):\n    return a\n", "decorators, defaults", id="varargs"),
        pytest.param("def g(**a):\n    return a\n", "decorators, defaults", id="kwargs"),
        pytest.param("@dec\ndef g():\n    pass\n", "decorators, defaults", id="decorator"),
        pytest.param(
            "def g(a: int):\n    return a\n", "decorators, defaults", id="parameter-hint"
        ),
        pytest.param(
            "def g(a) -> int:\n    return a\n", "decorators, defaults", id="return-hint"
        ),
        pytest.param(
            "def g(a, *, b):\n    return a\n", "decorators, defaults", id="keyword-only"
        ),
        pytest.param("x: int = 1\n", "AnnAssign", id="annotation"),
        pytest.param("del x\n", "Delete", id="delete"),
        pytest.param("try:\n    pass\nexcept Exception:\n    pass\n", "Try", id="try"),
        pytest.param("with open('x') as f:\n    pass\n", "With", id="with"),
        pytest.param("raise ValueError('x')\n", "Raise", id="raise"),
        pytest.param("def g():\n    yield 1\n", "Yield", id="yield"),
        pytest.param("async def h():\n    pass\n", "AsyncFunctionDef", id="async-def"),
        pytest.param("if (y := 5):\n    pass\n", "NamedExpr", id="walrus"),
        pytest.param("s = {1, 2}\n", "Set", id="set"),
        pytest.param("xs = [*range(3)]\n", "Starred", id="starred"),
        pytest.param("f(*[1], **{'a': 1})\n", "**arguments", id="star-args"),
        pytest.param("d = {**{'a': 1}}\n", "**unpacking", id="star-dict"),
        pytest.param(
            "xs = [x async for x in range(3)]\n", "async comprehensions", id="async-for"
        ),
        pytest.param("b = b'abc'\n", "bytes constant", id="bytes"),
        pytest.param("c = 1j\n", "complex constant", id="complex"),
        pytest.param("v = ...\n", "ellipsis constant", id="ellipsis"),
        pytest.param("x = 1 @ 2\n", "MatMult", id="matmul"),
        pytest.param("(1).__class__\n", "Attribute", id="dunder"),
        pytest.param("x = 1; import os\n", "Import", id="import-after-a-step"),
        pytest.param("if True\n", "not Python", id="unreadable"),
        pytest.param("x = 1\n\x00\n", "not Python", id="null-byte"),
        pytest.param("x = '\ud800'\n", "not Python", id="lone-surrogate"),
    ),
)
def test_what_is_outside_the_subset_is_denied(source: str, named: str) -> None:
    # 白名单之外的写法，连同读不了的源码：一步都没跑，点名是哪一种。
    result, channel = _ran(source)

    stopped = (result.outcome, result.steps, result.calls) == ("DENIED", 0, 0)

    assert stopped, (source, result)
    assert named in result.reason, (source, result.reason)
    assert channel.seen == []


def test_a_program_too_large_is_denied() -> None:
    long_source = "x = 1\n" * 60

    for limits, named in (
        (replace(_LIMITS, source_bytes=100), "bytes"),
        (replace(_LIMITS, nodes=100), "nodes"),
    ):
        result, _ = _ran(long_source, limits)

        assert result.outcome == "DENIED", (named, result)
        assert named in result.reason, (named, result.reason)
    fits, _ = _ran(long_source, replace(_LIMITS, nodes=300))
    assert fits.outcome == "COMPLETED", fits


@pytest.mark.parametrize(
    "source, limits, named",
    (
        pytest.param("x = 'a' * 100000000\n", _TIGHT, "values", id="string-repeat"),
        pytest.param("x = [0] * 100000000\n", _TIGHT, "values", id="list-repeat"),
        pytest.param("x = 2 ** 100000\n", _TIGHT, "values", id="power"),
        pytest.param("x = 2 ** 200\n", _TIGHT, "values", id="integer-bits"),
        pytest.param("r = range(1000)\n", _TIGHT, "values", id="range"),
        pytest.param(
            "xs = [0] * 100\nys = sorted(xs)\n", _TIGHT, "values", id="builtin-result"
        ),
        pytest.param("a = 'x' * 150\nb = f'{a}{a}'\n", _TIGHT, "values", id="f-string"),
        pytest.param("a = [0] * 120\nb = [0] * 120\n", _TIGHT, "values", id="all-together"),
        pytest.param(
            "x = 'a' * -1000\ny = 'b' * 250\n", _TIGHT, "values", id="nothing-back"
        ),
        pytest.param(
            "x = [0] * 10000000000000000000\n", _TIGHT, "values", id="list-repeat-overflow"
        ),
        pytest.param(
            "x = 10000000000000000000 * 'a'\n",
            _TIGHT,
            "values",
            id="number-first",
        ),
        pytest.param("x = 1" + " + 1" * 20 + "\n", _LIMITS, "nested", id="deep-expression"),
    ),
)
def test_what_a_program_may_allocate_is_bounded(
    source: str, limits: Limits, named: str
) -> None:
    # 一步吃光内存的写法在动手之前就停下；零零碎碎攒出来的也计入总数。
    result, _ = _ran(source, limits)

    assert result.outcome == "EXHAUSTED", (source, result)
    assert named in result.reason, (source, result.reason)
    assert result.seconds == pytest.approx(2.0), result


def test_an_integer_is_bounded_as_it_grows() -> None:
    grown = "x = 100000000000000000000\nfor i in range(80):\n    x = x * x\n"
    # range(80) 按 80 × 7 位记 560（字面量不计）；第二次翻倍到 266 位，合计 959，过 700。
    roomy = replace(_TIGHT, values=700)

    result, _ = _ran(grown, roomy)

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason


@pytest.mark.parametrize(
    "standing, outcome, named",
    (
        pytest.param(
            _Channel(answers=_ANSWERS),
            "REFUSED",
            "edit refused: edit is not a tool",
            id="refused",
        ),
        pytest.param(
            _Channel(answers=_ANSWERS, failures=frozenset({"edit"})),
            "FAILED",
            "edit failed: the backend is down",
            id="failed",
        ),
        pytest.param(
            _Channel(answers=_ANSWERS, breakdowns=frozenset({"edit"})),
            "FAILED",
            "edit failed: RuntimeError",
            id="raised",
        ),
    ),
)
def test_a_tool_refusal_or_failure_stops_the_program(
    standing: _Channel, outcome: str, named: str
) -> None:
    # 通道说不、工具自己失败、或后端抛了异常：程序停在那一次调用上，说清是哪一个；
    # 抛异常的那一次也留在记录里。
    source = (
        "gap = measure(kind='spacing')\n"
        "edit(id='B', delta=gap)\n"
        "rule(rule_id='M1.S.1')\n"
    )

    result, _ = _ran(source, channel=standing)

    assert result.outcome == outcome, (named, result)
    assert named in result.reason, (named, result.reason)
    assert [exchange.tool for exchange in result.exchanges] == ["measure", "edit"], named
    if named.endswith("RuntimeError"):
        kept = result.exchanges[1].reply
        assert (kept.outcome, kept.reason) == (
            "failed",
            "the channel raised RuntimeError",
        )


def test_nothing_of_the_runtime_is_shared_with_a_program() -> None:
    # 通道那边的值到了程序手里是副本，程序的值到了通道和记录里也是副本：
    # 程序改不了 Runtime 的东西，事后也改不了记录。
    held: dict[str, object] = {"items": [1, 2]}
    source = (
        "d = inspect(ref='R@10')\n"
        "d['items'] = [99]\n"
        "xs = [1]\n"
        "inspect(ref='R@10', items=xs, seen=d)\n"
        "xs[0] = 99\n"
    )

    result, channel = _ran(source, channel=_Channel(answers={"inspect": held}))

    assert result.outcome == "COMPLETED", result
    assert held == {"items": [1, 2]}
    first, second = result.exchanges
    assert first.reply.value == {"items": [1, 2]}
    assert second.keywords == {"ref": "R@10", "items": [1], "seen": {"items": [99]}}
    assert channel.seen[1][2]["items"] == [1]
    # Runtime 事后改自己那份，记录也不跟着变；记录里的关键字参数改不动。
    cast(list[object], held["items"]).append(7)
    assert first.reply.value == {"items": [1, 2]}
    with pytest.raises(TypeError):
        cast(dict[str, object], second.keywords)["items"] = []


def test_limits_have_a_ceiling() -> None:
    # 上限得是正数；深度还有一个宿主栈撑得住的最高值。
    for changes, named in (
        ({"steps": 0}, "steps is a positive limit"),
        ({"seconds": -1.0}, "seconds is a positive limit"),
        ({"depth": 65}, "depth is at most 64"),
    ):
        with pytest.raises(ValueError, match=named):
            replace(_LIMITS, **cast(dict[str, Any], changes))
    assert replace(_LIMITS, depth=64).depth == 64


def test_a_result_keeps_its_invariants() -> None:
    done, _ = _ran(_SOURCE)

    assert done.outcome == "COMPLETED"
    for broken, named in (
        ({"calls": 9}, "calls counts"),
        ({"steps": -1}, "not below zero"),
        ({"seconds": -1.0}, "not below zero"),
        ({"outcome": "DENIED", "reason": "x"}, "never ran"),
    ):
        with pytest.raises(ValueError, match=named):
            replace(done, **cast(dict[str, Any], broken))


def test_arguments_and_operands_are_passed_as_written() -> None:
    # 位置参数、关键字参数原样送到通道；操作数从左到右求值，调用也就按这个次序发生。
    source = (
        "gap = measure('spacing')\n"
        "rule_text = rule(rule_id='M1.S.1', value=gap)\n"
        "both = (measure('a') - measure('b'), rule(rule_id='c'))\n"
        "inspect(ref='R@10', both=both)\n"
    )

    result, channel = _ran(source)

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [
        ("measure", ("spacing",), {}),
        ("rule", (), {"rule_id": "M1.S.1", "value": 23}),
        ("measure", ("a",), {}),
        ("measure", ("b",), {}),
        ("rule", (), {"rule_id": "c"}),
        ("inspect", (), {"ref": "R@10", "both": (0, "minimum 27")}),
    ]


def test_boolean_operators_stop_early() -> None:
    # and 的左边不成立、or 的左边成立，右边不再求值：那两次调用没有发生。
    source = (
        "x = 0 and inspect(ref='R@10')\n"
        "y = 1 or inspect(ref='R@10')\n"
        "inspect(ref='R@10', x=x, y=y)\n"
    )

    result, channel = _ran(source)

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [("inspect", (), {"ref": "R@10", "x": 0, "y": 1})]


def test_a_comprehension_keeps_its_variables_to_itself() -> None:
    result, _ = _ran("ys = [g for g in (1, 2)]\ninspect(ref='R@10', last=g)\n")

    assert result.outcome == "FAILED", result
    assert "'g'" in result.reason, result.reason


def test_a_denial_says_which_line() -> None:
    result, _ = _ran("inspect(ref='R@10')\nx = os.path\n")

    assert result.reason == "Attribute is not in the subset (line 2)", result.reason


def test_limits_are_reached_not_overrun() -> None:
    # 用到上限正好算用完；多一步、多一瞬才算超。
    exactly = replace(_LIMITS, steps=20, seconds=2.0)

    fits, _ = _ran(_SOURCE, exactly)

    assert (fits.outcome, fits.steps, fits.seconds) == ("COMPLETED", 20, 2.0), fits
    short, _ = _ran(_SOURCE, replace(exactly, steps=19))
    assert (short.outcome, short.steps) == ("EXHAUSTED", 20), short
    assert "steps" in short.reason, short.reason
    overdue, _ = _ran(_SOURCE, replace(exactly, seconds=1.9))
    assert overdue.outcome == "EXHAUSTED" and "seconds" in overdue.reason, overdue


def test_nested_statements_count_toward_the_depth() -> None:
    def nested(levels: int) -> str:
        opened = "".join("    " * level + "if True:\n" for level in range(levels))
        return opened + "    " * levels + "pass\n"

    deep, _ = _ran(nested(20))
    shallow, _ = _ran(nested(10))

    assert deep.outcome == "EXHAUSTED" and "nested" in deep.reason, deep
    assert shallow.outcome == "COMPLETED", shallow


def test_an_obsolete_escape_is_left_to_the_program() -> None:
    # 字符串里过时的转义在读语法树时一次读完：本卡就是解释器，不拒绝，也不告警。
    with warnings.catch_warnings():
        warnings.simplefilter("error", (SyntaxWarning, DeprecationWarning))
        result, channel = _ran("note = '\\d'\ninspect(ref='R@10', note=note)\n")

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [("inspect", (), {"ref": "R@10", "note": "\\d"})]


def test_a_program_may_use_the_whole_budget() -> None:
    # 预算之内随便用，一次创建只计一回；正好用完不算超。
    # 120 个字符、1 项的字面量再重复成 40 项，加上两个长度整数的位：174，在 200 以内。
    source = "x = 'a' * 120\ny = [0] * 40\ninspect(ref='R@10', n=len(x), m=len(y))\n"

    result, channel = _ran(source, _TIGHT)

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [("inspect", (), {"ref": "R@10", "n": 120, "m": 40})]


def test_what_would_be_lazy_is_a_list_in_a_programs_hands() -> None:
    # enumerate、zip、range 直接给名单：程序手里只有纯数据，
    # 送到通道和记录里的才能是副本。
    source = (
        "gaps = [23, 29, 31]\n"
        "at = enumerate(gaps, 5)\n"
        "zipped = zip(gaps, 'abc')\n"
        "spans = range(3)\n"
        "inspect(ref='R@10', at=at, zipped=zipped, spans=spans)\n"
    )

    result, channel = _ran(source)

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [
        (
            "inspect",
            (),
            {
                "ref": "R@10",
                "at": [(5, 23), (6, 29), (7, 31)],
                "zipped": [(23, "a"), (29, "b"), (31, "c")],
                "spans": [0, 1, 2],
            },
        )
    ]


_ROOMY = replace(_LIMITS, source_bytes=65536, nodes=10000, steps=5000, values=100000)
_TEN_MB = 10_000_000
_ELSEWHERE = (
    "import resource, sys\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (5, 5))\n"
    "from rsi_eda.actor.interpreter import Limits, execute\n"
    "class Silent:\n"
    "    def call(self, name, arguments, keywords):\n"
    "        raise AssertionError('no tool is expected')\n"
    "limits = Limits(source_bytes=65536, nodes=200000, steps=200000, depth=16,\n"
    "                 calls=8, values=int(sys.argv[2]), seconds=60.0)\n"
    "result = execute(sys.argv[1], limits, Silent())\n"
    "print(result.outcome, result.reason)\n"
)


def _elsewhere(source: str, values: int) -> str:
    """Run one program in a fresh interpreter with five seconds of CPU.

    What the child printed is reported. A power that no guard stops cannot be
    computed in a test's lifetime: the child is cut off, and this fails
    instead of hanging.
    """
    done = subprocess.run(
        [sys.executable, "-c", _ELSEWHERE, source, str(values)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    return done.stdout


def _peaked(
    source: str, limits: Limits = _LIMITS, channel: _Channel | None = None
) -> tuple[ProgramResult, float]:
    """Run ``source`` and report how much memory it took at its peak."""
    already = tracemalloc.is_tracing()
    if not already:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        result, _ = _ran(source, limits, channel=channel)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        if not already:
            tracemalloc.stop()
    return result, peak


def test_what_a_program_nests_or_iterates_stays_bounded() -> None:
    # 评审里打出来的两处，结果都得落在 ProgramResult 里、execute 自己不抛：
    # 推导式的 for 从句一层层递归，计入深度；取下一步出错算程序的错。
    clauses = " for ".join(f"v{number} in (1,)" for number in range(1500))

    deep, _ = _ran(f"xs = [v0{clauses}]", _ROOMY)

    assert (deep.outcome, deep.reason) == ("EXHAUSTED", "the program nested past 16"), deep
    # 一层层递归出去之后深度要还回来：接连的推导式不互相累积。
    successive = "".join(f"xs{n} = [i for i in (1,)]\n" for n in range(20))
    apart, _ = _ran(successive, _ROOMY)
    assert apart.outcome == "COMPLETED", apart

    # 边迭代边改被迭代的东西：是程序的错，不是解释器的。
    changed, _ = _ran("d = {'a': 1}\nfor k in d:\n    d['b'] = 2\n", _ROOMY)
    assert changed.outcome == "FAILED" and "RuntimeError" in changed.reason, changed
    nested, _ = _ran("xs = [[1, 2]]\nys = [x for row in xs for x in row]\n", _ROOMY)
    assert nested.outcome == "COMPLETED", nested


def test_a_value_too_deep_to_copy_fails_the_call() -> None:
    # 程序攥着一个太深、拷不动的值去调用：调用失败，说得出原因，也没发出去。
    # 深过宿主自己的递归上限：拷贝必然中途放弃。
    grown = f"xs = [0]\nfor i in range({sys.getrecursionlimit()}):\n    xs = [xs]\n"
    grown += "inspect(ref='R@10', x=xs)\n"

    deep_value, _ = _ran(grown, _ROOMY)

    assert deep_value.outcome == "FAILED", deep_value
    assert "RecursionError" in deep_value.reason, deep_value.reason
    assert deep_value.calls == 0


def test_a_wide_format_is_refused_before_it_is_made() -> None:
    # 宽度可以来自工具的回答：先估出结果有多大，超了就不做那一大步。
    source = "n = measure(kind='spacing')\ntext = f'{1:-^{n}}'\n"

    result, peak = _peaked(source, channel=_Channel(answers={"measure": 50_000_000}))

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason
    assert peak < _TEN_MB, peak

    # 千分位分组写全的浮点数最长四百多字符，估得上。
    longest, channel = _ran("t = f'{1e308:,f}'\ninspect(ref='R@10', t=len(t))\n")
    assert (longest.outcome, channel.seen[0][2]["t"]) == ("COMPLETED", 418), longest


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("n = measure(kind='spacing')\ntext = '%*d' % (n, 1)\n", id="width"),
        pytest.param(
            "n = measure(kind='spacing')\ntext = '%.*f' % (n, 1.5)\n", id="precision"
        ),
        pytest.param("text = '%40000000d' % 1\n", id="literal"),
    ),
)
def test_percent_formatting_of_a_string_is_not_in_the_subset(source: str) -> None:
    # % 格式化的宽度和精度没法事先估：字符串的 % 不进子集，格式化用 f 字符串。
    result, peak = _peaked(source, channel=_Channel(answers={"measure": 50_000_000}))

    assert result.outcome == "FAILED", result
    assert "%" in result.reason, result.reason
    assert peak < _TEN_MB, peak


def test_a_parse_that_overflows_is_denied() -> None:
    # 解析器自己也会撑不住：收成读不了，不逃出去。
    overflowing = "x = " + "-" * 6181 + "1\n"

    result, _ = _ran(overflowing, _ROOMY)

    assert result.outcome == "DENIED", result
    assert "not Python" in result.reason, result.reason


def test_a_cyclic_answer_does_not_hang() -> None:
    cyclic: list[object] = [1]
    cyclic[0] = cyclic

    def interrupt(number: int, frame: object) -> None:
        raise TimeoutError("the run did not come back")

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.alarm(5)
    try:
        standing = _Channel(answers={"inspect": cyclic})
        result, _ = _ran("d = inspect(ref='R@10')\n", channel=standing)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.outcome == "COMPLETED", result


def test_slices_and_range_results_are_charged() -> None:
    # 切片造出新东西，按长度计；range 当场成为一串整数，按位数之和的上界先计。
    sliced, peak = _peaked(
        "s = 'a' * 200000\nys = [s[1:] for i in range(400)]\n",
        replace(_LIMITS, values=500000, depth=8),
    )
    assert sliced.outcome == "EXHAUSTED" and "values" in sliced.reason, sliced
    assert peak < _TEN_MB, peak

    big = "p = 2 ** 20000\nxs = list(range(p, p + 20000))\n"
    ranged, peak = _peaked(big, replace(_LIMITS, values=150000))
    assert ranged.outcome == "EXHAUSTED" and "values" in ranged.reason, ranged
    assert peak < _TEN_MB, peak

    few = "xs = list(range(2 ** 2000, 2 ** 2000 + 50))\n"
    small, _ = _ran(few, replace(_LIMITS, values=150000))
    assert small.outcome == "COMPLETED", small


class _Deaf:
    """A channel whose reply cannot be read."""

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> "_Unreadable":
        return _Unreadable()


class _Unreadable:
    @property
    def outcome(self) -> Literal["done", "refused", "failed"]:
        raise OSError("the reply is unreadable")

    @property
    def value(self) -> object:
        raise OSError("the reply is unreadable")

    @property
    def reason(self) -> str:
        raise OSError("the reply is unreadable")


def test_an_unreadable_or_uncopyable_answer_fails_the_call() -> None:
    # 读不出的回答算通道那一侧出错；读得出却拷不动的，记录里不说通道抛了异常。
    source = "d = inspect(ref='R@10')\n"

    deaf = execute(source, _LIMITS, _Deaf(), clock=_clock())
    assert deaf.outcome == "FAILED" and "OSError" in deaf.reason, deaf
    assert deaf.exchanges[0].reply.reason == "the channel raised OSError"

    deep: list[object] = [0]
    for _ in range(600):
        deep = [deep]
    bulky, _ = _ran(source, channel=_Channel(answers={"inspect": deep}))
    assert bulky.outcome == "FAILED" and "handed over" in bulky.reason, bulky
    assert bulky.exchanges[0].reply.reason == "the answer could not be copied"


def test_a_slow_last_call_is_still_over_time() -> None:
    # 墙钟在两步之间查；最后一步是慢的工具调用，跑完再看一次表。
    standing = _Channel(answers=_ANSWERS, delay=0.05)

    result, _ = _ran(
        "d = inspect(ref='R@10')\n",
        replace(_LIMITS, seconds=0.01),
        channel=standing,
        clock=time.monotonic,
    )

    assert result.outcome == "EXHAUSTED", result
    assert "seconds" in result.reason, result.reason
    assert result.seconds >= 0.05, result


def test_a_tools_answer_is_charged_and_must_be_plain_data() -> None:
    # 工具的回答整个计入程序的预算；不是纯数据的回答，调用失败。
    source = "d = inspect(ref='R@10')\n"

    # 长度、整数的位数、嵌套在里面的、字典里的，都算。
    answers: tuple[object, ...] = (
        [None] * 500,
        2 ** 5000,
        [[0] for _ in range(60)],
        {"key": "x" * 500},
    )
    for answer in answers:
        standing = _Channel(answers={"inspect": answer})
        bulky, _ = _ran(source, replace(_LIMITS, values=100), channel=standing)
        assert bulky.outcome == "EXHAUSTED", (answer, bulky)
        assert "values" in bulky.reason, (answer, bulky.reason)

    # 容器的格子本身也算：键和值都不花预算的字典，按它的项数计。
    slotted = {0: None, "": None, None: None, True: None, (): None}
    tight = replace(_LIMITS, values=4)
    crowded, _ = _ran(source, tight, channel=_Channel(answers={"inspect": slotted}))
    assert crowded.outcome == "EXHAUSTED", crowded

    for oddity in (object(), [1, object()]):
        odd, _ = _ran(source, channel=_Channel(answers={"inspect": oddity}))
        assert odd.outcome == "FAILED" and "plain data" in odd.reason, odd
        assert [exchange.tool for exchange in odd.exchanges] == ["inspect"]
        kept = odd.exchanges[0].reply
        assert (kept.outcome, kept.value) == ("failed", None)
        assert kept.reason == "the tool answered something that is not data"


@pytest.mark.parametrize(
    "name",
    ("__import__", "eval", "exec", "getattr", "globals", "open", "score", "compile"),
)
def test_a_dangerous_name_reaches_the_channel_verbatim(name: str) -> None:
    # 子集里没有这些名字：原样送到通道，由那一边拒绝；这里不解析、不替换。
    result, channel = _ran(f"{name}('os')\n")

    assert result.outcome == "REFUSED", result
    assert channel.seen == [(name, ("os",), {})]
    assert result.exchanges[0].arguments == ("os",)


def test_a_recursion_error_on_the_host_is_exhausted() -> None:
    # 宿主只剩二十来层栈可用：嵌套到那里也收成「宿主栈放不下」，不逃出去。
    depth = 0
    frame: FrameType | None = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    original = sys.getrecursionlimit()
    sys.setrecursionlimit(depth + 20)
    try:
        result, _ = _ran("x = 1" + " + 1" * 64 + "\n", replace(_LIMITS, depth=64))
    finally:
        sys.setrecursionlimit(original)

    assert (result.outcome, result.reason) == (
        "EXHAUSTED",
        "the program nested past what the host holds",
    ), result


@pytest.mark.parametrize(
    "source, values",
    (
        pytest.param("x = 10 ** 400\n", 1000, id="wide"),
        # 指数本身大得放不进浮点数：位数不能靠浮点乘法去估。
        pytest.param("x = 2 ** 1" + "0" * 309 + "\n", 1000, id="exponent-past-a-float"),
        pytest.param("x = 10 ** 400\ny = 2 ** x\n", 2000, id="computed-exponent"),
    ),
)
def test_a_huge_power_is_exhausted_not_raised(source: str, values: int) -> None:
    reported = _elsewhere(source, values)

    assert reported.startswith("EXHAUSTED"), reported
    assert "values" in reported, reported


def test_powers_within_the_budget_are_computed() -> None:
    result, channel = _ran("x = 2 ** 400\ny = 3 ** 200\ninspect(ref='R@10', at=x > y)\n")

    assert result.outcome == "COMPLETED", result
    assert channel.seen == [("inspect", (), {"ref": "R@10", "at": True})]


def test_a_growing_slice_assignment_is_refused_first() -> None:
    # 给切片赋值会让名单长大：长出来的那部分先计，再动手。
    source = "xs = [0] * 8\nfor i in range(22):\n    xs[len(xs):] = xs\n"

    result, peak = _peaked(source, replace(_LIMITS, values=1000))

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason
    assert peak < _TEN_MB, peak

    # 不长不短的切片赋值照常成立，也不多计。
    kept, channel = _ran("xs = [0, 0, 0]\nxs[1:] = [7, 8]\ninspect(ref='R@10', at=xs)\n")
    assert kept.outcome == "COMPLETED", kept
    assert channel.seen == [("inspect", (), {"ref": "R@10", "at": [0, 7, 8]})]
    # 原地换掉同样多项不算长：只按长出来的部分计。
    same, _ = _ran("xs = [0] * 100\nxs[:] = xs\n", replace(_LIMITS, values=150))
    assert same.outcome == "COMPLETED", same


def test_the_tuples_zip_and_enumerate_make_are_charged() -> None:
    zipped = "a = [0] * 2000\nz = zip(" + "a," * 2000 + ")\n"

    result, peak = _peaked(zipped, replace(_ROOMY, values=10000))

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason
    assert peak < _TEN_MB, peak

    counted, peak = _peaked(
        "a = [None] * 200000\nat = enumerate(a)\n", replace(_LIMITS, values=600000)
    )
    assert (counted.outcome, peak < _TEN_MB) == ("EXHAUSTED", True), (counted, peak)


class _Changing(_Channel):
    """A stand-in channel whose answer to ``reply`` changes every time it is read."""

    def __init__(self, first: object, later: object) -> None:
        super().__init__(answers=_ANSWERS)
        self.reads = 0
        self.first, self.later = first, later

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> Reply:
        if name != "reply":
            return super().call(name, arguments, keywords)
        self.seen.append((name, arguments, dict(keywords)))
        return self

    @property
    def outcome(self) -> Literal["done", "refused", "failed"]:
        return "done"

    @property
    def reason(self) -> str:
        return ""

    @property
    def value(self) -> object:
        self.reads += 1
        return self.first if self.reads == 1 else self.later


def test_an_answer_is_read_once() -> None:
    # 回答只读一次：查过的那一份就是程序拿到、记录留下的那一份。
    standing = _Changing([0] * 10, [0] * 5_000_000)
    source = "d = reply(ref='R@10')\ninspect(ref='R@10', n=len(d))\n"

    result, _ = _ran(source, replace(_LIMITS, values=100), channel=standing)

    assert result.outcome == "COMPLETED", result
    assert standing.reads == 1, standing.reads
    assert result.exchanges[0].reply.value == [0] * 10
    assert standing.seen[-1][2] == {"ref": "R@10", "n": 10}

    # 第一次读到的就不是数据：调用失败，不逃出去。
    odd = _Changing(object(), [0])
    refused, _ = _ran("d = reply(ref='R@10')\n", channel=odd)
    assert (refused.outcome, "plain data" in refused.reason) == ("FAILED", True), refused


def test_min_and_max_hand_over_what_was_there() -> None:
    # min、max 交出来的是名单里原有的元素，不重复计费。
    source = "xs = ['a' * 100]\nleast = min(xs)\nmost = max(xs)\nagain = min(xs)\n"

    result, _ = _ran(source, replace(_LIMITS, values=350))

    assert result.outcome == "COMPLETED", result


def test_a_container_is_not_turned_into_text() -> None:
    # 共享子结构的名单一旦转成文字就成倍展开：名单、元组、字典不转文字，原样传递。
    shared = "x = [123]\nfor i in range(25):\n    x = [x, x]\n"
    for ending in ("t = str(x)\n", "t = f'{x}'\n", "t = f'{x!r}'\n"):
        result, peak = _peaked(shared + ending, replace(_LIMITS, depth=30, values=200))
        assert result.outcome == "FAILED", (ending, result)
        assert "not turned into text" in result.reason, (ending, result.reason)
        assert peak < _TEN_MB, (ending, peak)

    # 数字、浮点、None 照常格式化；名单本身可以作为参数原样送出去。
    scalar, channel = _ran("t = f'gap {27} {1.5!r} {None}'\ninspect(ref=t, at=[1, 2])\n")
    assert (scalar.outcome, channel.seen[-1][2]) == (
        "COMPLETED",
        {"ref": "gap 27 1.5 None", "at": [1, 2]},
    ), scalar


def test_an_answer_past_the_budget_is_not_copied() -> None:
    # 回答比预算还大：不拷、不整份记下，只记一句「过了预算」。
    source = "d = inspect(ref='R@10')\n"

    standing = _Channel(answers={"inspect": list(range(5000))})
    result, _ = _ran(source, replace(_LIMITS, values=100), channel=standing)

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason
    assert result.exchanges[0].reply == Answered(
        outcome="failed", reason="the answer was past the budget"
    )

    # 预算之内的回答计入累计：第二次就过了。
    answered = {"key": "x" * 300}
    standing = _Channel(answers={"inspect": answered})
    twice, _ = _ran(
        "a = inspect(ref='R@10')\nb = inspect(ref='R@11')\n",
        replace(_LIMITS, values=500),
        channel=standing,
    )
    assert (twice.outcome, twice.calls) == ("EXHAUSTED", 2), twice


class _Refusal:
    """A refusal that carries whatever it was handed as its reason, text or not."""

    def __init__(self, reason: object) -> None:
        self.handled = reason

    @property
    def outcome(self) -> Literal["done", "refused", "failed"]:
        return "refused"

    @property
    def value(self) -> object:
        return None

    @property
    def reason(self) -> str:
        # The channel broke its protocol; the type is bent on purpose.
        return cast(str, self.handled)


class _Mumbling(_Channel):
    """A stand-in channel that refuses ``measure`` with a reason it was handed."""

    def __init__(self, reason: object) -> None:
        super().__init__(answers=_ANSWERS)
        self.handled = reason

    def call(
        self, name: str, arguments: tuple[object, ...], keywords: Mapping[str, object]
    ) -> Reply:
        if name != "measure":
            return super().call(name, arguments, keywords)
        self.seen.append((name, arguments, dict(keywords)))
        return _Refusal(self.handled)


def test_a_reason_that_is_not_text_is_not_kept() -> None:
    # 通道给的理由不是文字：不让它进了记录再被改。
    mutable: list[object] = []
    standing = _Mumbling(mutable)

    result, _ = _ran("gap = measure(kind='spacing')\n", channel=standing)

    assert result.outcome == "FAILED", result
    mutable.append("changed afterwards")
    assert result.exchanges[0].reply == Answered(
        outcome="failed", reason="the channel did not say why in text"
    )


def test_unpacking_charges_the_list() -> None:
    # 解包先把值摊成一份名单：那份名单按长度计。
    result, _ = _ran("s = 'a' * 1000\na, b = s\n", replace(_LIMITS, values=1500))

    assert result.outcome == "EXHAUSTED", result
    assert "values" in result.reason, result.reason


@pytest.fixture(scope="module")
def local_worker() -> None:
    from rsi_eda.actor.isolated_worker import IMAGE, worker_available

    if not worker_available():
        pytest.skip(f"external isolation evidence requires local Docker and {IMAGE}")


@pytest.mark.usefixtures("local_worker")
def test_isolated_readonly() -> None:
    from rsi_eda.actor import interpreter as runtime

    channel = _Channel(answers=_ANSWERS)
    reference = execute(_SOURCE, _LIMITS, _Channel(answers=_ANSWERS))
    result = runtime.execute_isolated(_SOURCE, _LIMITS, channel)
    print(result)
    assert result.program.outcome == "COMPLETED"
    assert replace(result.program, seconds=reference.seconds) == reference
    assert channel.parent == _KEPT and len(channel.seen) == 3
    proof = result.isolation
    assert proof and proof.uid == 65534 and proof.capabilities == 0
    assert proof.cpu_seconds == 2 and proof.memory_bytes == 96 * 1024**2
    assert proof.scratch == "/scratch" and proof.readonly and proof.no_network
    assert proof.reaped and proof.worker_id and proof.elapsed > 0


@pytest.mark.usefixtures("local_worker")
def test_isolated_denials_and_limits(tmp_path: Path) -> None:
    from rsi_eda.actor.interpreter import execute_isolated

    kept = tmp_path / "parent.gds"
    kept.write_bytes(b"immutable")
    channel = _Channel(answers={**_ANSWERS, "open": 1, "score": 7, "socket": 0})
    for text in ("import os", f"open({str(kept)!r})", "socket()", "score()"):
        denied = execute_isolated(text, _LIMITS, channel)
        assert denied.program.outcome in ("DENIED", "REFUSED"), denied
        assert denied.isolation and denied.isolation.reaped
    assert channel.seen == []
    busy = "while True: pass"
    for source, seconds, reason in (
        (busy, 10, "CPU"),
        ("x = 'a' * 150000000", 10, "memory"),
        (busy, 0.15, "wall"),
    ):
        limits = replace(_LIMITS, seconds=seconds, steps=10**9, values=200_000_000)
        result = execute_isolated(source, limits, channel)
        print(result)
        assert result.program.outcome == "EXHAUSTED" and reason in result.program.reason
        proof = result.isolation
        assert proof and proof.reaped and proof.elapsed < seconds + 5
        assert kept.read_bytes() == b"immutable" and channel.parent == _KEPT
        assert channel.seen == []


@pytest.mark.usefixtures("local_worker")
def test_isolated_typed_channel_and_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.actor.interpreter import execute_isolated

    channel = _Channel(answers={"inspect": {1: ("a", "b")}, "rule": "ok"})
    code = "rule(rule_id=inspect()[1])"
    result = execute_isolated(code, _LIMITS, channel)
    assert result.program.outcome == "COMPLETED", result
    assert channel.seen[-1] == ("rule", (), {"rule_id": ("a", "b")})
    assert result.program.exchanges[0].reply.value == {1: ("a", "b")}
    monkeypatch.setenv("PATH", "")
    denied = execute_isolated("inspect()", _LIMITS, channel)
    assert denied.program.outcome == "FAILED" and denied.isolation is None
    assert len(channel.seen) == 2


@pytest.mark.usefixtures("local_worker")
def test_isolated_exchange_failure_and_copy() -> None:
    from rsi_eda.actor.interpreter import execute_isolated

    mutable = ["first"]
    channel = _Channel(answers={"inspect": mutable}, breakdowns=frozenset({"rule"}))
    result = execute_isolated("inspect()\nrule()", _LIMITS, channel)
    mutable.append("changed")
    assert result.isolation and result.isolation.reaped
    assert result.program.outcome == "FAILED" and result.program.calls == 2
    assert result.program.exchanges[0].reply.value == ["first"]
    assert "RuntimeError" in result.program.exchanges[1].reply.reason

    for n in (5_000, 300_000):
        too_big = _Channel(answers={"inspect": ["x"] * n})
        ran = execute_isolated("inspect()", replace(_LIMITS, values=100), too_big)
        assert ran.program.calls == 1 and ran.program.exchanges[0].reply.outcome == "failed"
        assert ran.program.exchanges[0].reply.value is None
        if n == 5_000:
            assert ran.program.outcome == "EXHAUSTED"
    ok = execute_isolated("inspect()", _LIMITS, channel)
    mutable.clear()
    assert ok.program.exchanges[0].reply.value == ["first", "changed"]


@pytest.mark.usefixtures("local_worker")
def test_isolated_slow_channel_revoked() -> None:
    from threading import Event
    from rsi_eda.actor.interpreter import execute_isolated
    from rsi_eda.actor.isolated_worker import active_worker

    gate, done = Event(), Event()
    grants: list[str | None] = []

    class Slow:
        def call(self, name: str, arguments: tuple[object, ...],
                 keywords: Mapping[str, object]) -> Reply:
            grants.append(active_worker(self, "inspect()"))
            gate.wait(4)
            grants.append(active_worker(self, "inspect()"))
            done.set()
            return _Reply()

    result = execute_isolated("inspect()", replace(_LIMITS, seconds=0.25), Slow())
    gate.set()
    assert done.wait(1)
    assert result.isolation and result.isolation.reaped and result.isolation.elapsed < 3
    assert grants == [result.isolation.worker_id, None]
    assert result.program.outcome == "EXHAUSTED" and result.program.calls == 1
    assert result.program.exchanges[0].reply.outcome == "failed"


@pytest.mark.usefixtures("local_worker")
def test_isolated_oversized_request_keeps_completed_calls() -> None:
    from rsi_eda.actor.interpreter import execute_isolated

    channel = _Channel(answers={"inspect": "before"})
    ran = execute_isolated("inspect()\nrule('x' * 300000)", replace(_LIMITS, values=400000), channel)
    assert ran.program.outcome == "FAILED" and ran.program.calls == 1
    assert channel.seen == [("inspect", (), {})]
    assert ran.program.exchanges[0].reply == Answered(outcome="done", value="before")
