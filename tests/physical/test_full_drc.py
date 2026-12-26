"""Offline M04 contract. Only the external batch program is a stand-in."""

import json
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from select import select
from time import sleep
from typing import IO, Any

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.physical.full_drc import DockerConfig, check
from rsi_eda.physical.pair_gds import BoundGds, PairLayout, round_trip
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.budget import Charge, Ledger, Permit, reserve


def _pair(tmp_path: Path) -> BoundGds:
    layout = PairLayout("PAIR", 0.001, 71, 3, {
        "left_route": Rect(-3, -1, 10, 8), "right_route": Rect(14, 1, 24, 9),
    })
    return round_trip(layout, tmp_path / "source.gds")


def _report(tmp_path: Path, *, marked: bool = False) -> bytes:
    # Real KLayout serialization, no process rules or DRC.
    database = rdb.ReportDatabase("controlled")
    database.top_cell_name = "PAIR"
    cell = database.create_cell("PAIR")
    primary = database.create_category("TEST.S.1")
    other = database.create_category("TEST.S.2")
    if marked:
        left = db.DEdge(0.010, 0.008, 0.010, 0.001)
        right = db.DEdge(0.014, 0.001, 0.014, 0.008)
        for rule in (primary, primary, other):
            database.create_item(cell, rule).add_value(db.DEdgePair(left, right))
    path = tmp_path / "controlled.lyrdb"
    database.save(str(path))
    return path.read_bytes()


def _environment(tmp_path: Path, body: str) -> Preflight:
    deck = tmp_path / "controlled.lydrc"
    deck.write_bytes(b"controlled deck\n")
    tool = tmp_path / "batch"
    tool.write_text(f"""#!{sys.executable}
import sys, time
from pathlib import Path
if sys.argv[1:] == ["-v"]:
    print("KLayout 0.30.14")
    sys.exit(0)
_, batch, run, deck, rd, source, rd2, target = sys.argv
assert (batch, run, rd, rd2) == ("-b", "-r", "-rd", "-rd")
assert source.startswith("in_gds=") and target.startswith("report_file=")
gds, deck, report = Path(source[7:]), Path(deck), Path(target[12:])
assert not report.exists()
assert gds.stat().st_mode & 0o222 == deck.stat().st_mode & 0o222 == 0
assert gds.read_bytes() == Path({str(tmp_path / "source.gds")!r}).read_bytes()
assert deck.read_bytes() == b"controlled deck\\n"
print("controlled batch", flush=True)
{body}
""")
    tool.chmod(0o700)
    digest = "9f420620b37565e2c20f56563019c7f3b3929b3f44f2983e5c901a1d5c53fc5c"
    observed = ProbeRecord(
        source="fixture/probe", klayout_path=str(tool), klayout_version="0.30.14",
        deck_path=str(deck), deck_sha256=digest,
        spacing_rules=frozenset({("TEST.S.1", 71, 3), ("TEST.S.2", 71, 3)}),
    )
    return probe(ProcessProfile(
        observed=observed, approval_source="fixture/policy", permission_source="fixture/grant",
        klayout_path=str(tool), klayout_version="0.30.14", deck_sha256=digest,
        top_cell="PAIR", layer=71, datatype=3, dbu_nm=Decimal("1"),
        grid_dbu=1, grid_origin_dbu=(0, 0), spacing_rule="TEST.S.1", scope="full",
    ))


def _reserve(ledger: Ledger, gds: BoundGds, event: str = "initial") -> Permit:
    return reserve(ledger, Charge("drc", "run", "task", 1, 1, event, "initial", gds.sha256))


def test_clean_report(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    out = tmp_path / "out with spaces"
    ledger = Ledger("task", {"drc": 2}, seconds=10)
    permit = _reserve(ledger, gds)
    result = check(gds, env, out, permit=permit)
    assert result is not None
    assert result.status == "VERIFIED"
    assert result.markers == ()
    assert result.categories == ("TEST.S.1", "TEST.S.2")
    assert result.gds == gds and result.env == env and result.request == permit.request
    assert result.env.profile.scope == "full"
    assert result.exit_code == 0 and result.elapsed_seconds > 0
    folder = out / result.verification_id
    assert result.report == folder / "report.lyrdb"
    assert result.report.read_bytes() == raw
    assert result.report_sha256 == sha256(raw).hexdigest()
    assert result.command == (
        str(tmp_path / "batch"), "-b", "-r", str(folder / "deck.lydrc"),
        "-rd", f"in_gds={folder / 'input.gds'}", "-rd", f"report_file={result.report}",
    )
    assert (folder / "batch.log").read_text().strip() == "controlled batch"
    second = check(gds, env, out, permit=_reserve(ledger, gds, "repeat"))
    assert second.verification_id != result.verification_id
    assert second.status == "VERIFIED" and result.report.read_bytes() == raw
    assert ledger.balance("drc").completed == 2


def test_marker_positions_and_multiplicity(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path, marked=True).replace(
        b"<multiplicity>1", b"<multiplicity>2", 1
    )
    env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "VERIFIED" and result.markers is not None
    assert [(m.rule, m.multiplicity) for m in result.markers] == [
        ("TEST.S.1", 2), ("TEST.S.1", 1), ("TEST.S.2", 1),
    ]
    first, second, _ = result.markers
    assert first.position == "edge-pair: (0.01,0.008;0.01,0.001)/(0.014,0.001;0.014,0.008)"
    assert first.key == second.key
    assert (first.layer, first.datatype) == (71, 3)
    assert first.decidable and first.role_pairs == (("left_route", "right_route"),)
    assert first.bounds == Rect(10, 1, 14, 8) and first.projection == Interval(1, 8)
    assert result.report.read_bytes() == raw


def _batch_case(tmp_path: Path, case: str, raw: bytes) -> tuple[bytes, str]:
    invalid = {
        "truncated": raw[:-24],
        "no-items": raw[:raw.index(b"<items>")] + b"</report-database>",
        "no-rules": raw.replace(b"TEST.S.1", b"OTHER"),
        "incomplete-catalog": raw.replace(b"TEST.S.2", b"TEST.S.3"),
        "wrong-top": raw.replace(b"<top-cell>PAIR", b"<top-cell>BLOCK"),
        "wrong-cell": raw.replace(b"<cell>PAIR", b"<cell>BLOCK"),
        "unknown-rule": raw.replace(b"'TEST.S.1'", b"'UNKNOWN'", 1),
        "empty-values": raw.replace(b"<values>", b"<values/><lost>", 1)
                           .replace(b"</values>", b"</lost>", 1),
        "broken-value": raw.replace(b"</values>", b"<value>bad</value></values>", 1),
        "invalid-count": raw.replace(b"<multiplicity>1", b"<multiplicity>0", 1),
    }
    payload = invalid.get(case, raw)
    if case == "missing":
        return payload, "pass"
    after_write = {
        "nonzero": "sys.exit(7)",
        "timeout": "time.sleep(3)",
        "input-changed": f"Path({str(tmp_path / 'source.gds')!r}).write_bytes(b'changed')",
        "deck-changed": f"Path({str(tmp_path / 'controlled.lydrc')!r}).write_bytes(b'changed')",
        "copy-changed": "gds.chmod(0o600)\ngds.write_bytes(b'changed')",
    }
    return payload, f"report.write_bytes({payload!r})\n{after_write.get(case, '')}"


def _before_launch(tmp_path: Path, gds: BoundGds, env: Preflight, case: str) -> Preflight:
    if case == "scope":
        env = probe(replace(env.profile, scope="window"))
    if case == "unsigned":
        env = probe(replace(env.profile, approval_source=None))
    if case == "input-before":
        gds.path.write_bytes(b"stale")
    if case == "deck-before":
        (tmp_path / "controlled.lydrc").write_bytes(b"stale")
    if case == "wrong-layer":
        env = probe(replace(env.profile, datatype=5, observed=replace(
            env.actual, spacing_rules=frozenset({("TEST.S.1", 71, 5)})
        )))
    if case == "wrong-units":
        env = probe(replace(env.profile, dbu_nm=Decimal("0.001")))
    if case == "failed-launch":
        (tmp_path / "batch").unlink()
    return env


@pytest.mark.parametrize(("case", "terminal"), [
    *[pytest.param(case, "failed", id=case) for case in (
        "missing", "truncated", "no-items", "no-rules", "incomplete-catalog",
        "wrong-top", "wrong-cell", "unknown-rule", "empty-values", "broken-value",
        "invalid-count", "nonzero", "timeout", "input-changed", "deck-changed",
        "copy-changed",
    )],
    *[pytest.param(case, "cancelled", id=case) for case in (
        "scope", "unsigned", "input-before", "deck-before",
        "wrong-layer", "wrong-units", "wrong-ticket",
    )],
    pytest.param("failed-launch", "not_started", id="failed-launch"),
])
def test_missing_report(tmp_path: Path, case: str, terminal: str) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path, marked=True)
    payload, body = _batch_case(tmp_path, case, raw)
    env = _before_launch(tmp_path, gds, _environment(tmp_path, body), case)
    out = tmp_path / "out"
    out.mkdir()
    old = out / "report.lyrdb"
    old.write_bytes(raw)
    seconds = 10.0
    if case == "timeout":
        # Warm up the test interpreter before metering a timeout in the batch.
        subprocess.run([tmp_path / "batch", "-v"], check=True, capture_output=True)
        seconds = 0.6
    ledger = Ledger("task", {"drc": 1}, seconds=seconds)
    permit = _reserve(ledger, replace(gds, sha256="a" * 64) if case == "wrong-ticket" else gds)
    result = check(gds, env, out, permit=permit)
    assert result.status == "UNVERIFIED" and result.reason
    assert result.markers is None
    assert old.read_bytes() == raw and result.report != old
    balance = ledger.balance("drc")
    assert balance.completed == balance.reserved == 0
    assert ledger.events[-1].state == terminal
    if terminal == "cancelled":
        assert balance.charged == 0
        assert result.exit_code is None and not result.report.exists()
    elif terminal == "not_started":
        assert balance.not_started == 1 and balance.started == 0
    else:
        assert balance.started == balance.failed == 1
        if case == "timeout":
            assert "timeout" in result.reason and result.elapsed_seconds < 2.5
        else:
            assert result.exit_code == (7 if case == "nonzero" else 0)
        if case == "missing":
            assert result.report_sha256 is None and not result.report.exists()
        else:
            assert result.report.read_bytes() == payload
            assert result.report_sha256 == sha256(payload).hexdigest()


@pytest.mark.parametrize("damage", [
    "misplaced-item", "junk-items", "partial-value", "bad-category", "bad-count",
    "wrong-file", "unknown-encoding", "fake-catalog", "orphan-value", "hardlink",
    "namespaced-items", "unquoted-rule", "padded-cell", "overflow",
    "nested-original", "mixed-root",
])
def test_inconsistent_database(tmp_path: Path, damage: str) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path, marked=True)
    changes = {
        "misplaced-item": (b"<items>", b"<items/><tags>"),
        "junk-items": (b"<items>", b"<items>lost markers"),
        "partial-value": (b"</value>", b" garbage</value>"),
        "bad-category": (b"'TEST.S.1'", b"'TEST.S.1"),
        "bad-count": (b"<multiplicity>1", b"<multiplicity>1_2"),
        "wrong-file": (b"<original-file/>", b"<original-file>/other.gds</original-file>"),
        "unknown-encoding": (b"utf-8", b"bad-encoding"),
        "fake-catalog": (b"<category>", b"<fake>"),
        "orphan-value": (b"</values>", b"</values><value>lost</value>"),
        "nested-original": (b"<original-file/>", b"<original-file><path>/wrong.gds</path></original-file>"),
        "mixed-root": (b"</items>", b"</items>lost markers"),
        "namespaced-items": (b"<items>", b'<items/><items xmlns="other">'),
        "unquoted-rule": (b"'TEST.S.1'", b"TEST.S.1"),
        "padded-cell": (b"<cell>PAIR</cell>", b"<cell> PAIR </cell>"),
        "overflow": (b"<multiplicity>1", b"<multiplicity>999999999999999999999999"),
    }
    if damage == "hardlink":
        body = f"report.hardlink_to({str(tmp_path / 'controlled.lyrdb')!r})"
    else:
        payload = raw.replace(*changes[damage], 1)
        if damage == "misplaced-item":
            payload = payload.replace(b"</items>", b"</tags>")
        if damage == "fake-catalog":
            payload = payload.replace(b"</category>", b"</fake>", 1)
        assert payload != raw
        body = f"report.write_bytes({payload!r})"
    env = _environment(tmp_path, body)
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and result.markers is None
    assert result.reason and result.exit_code == 0
    assert ledger.balance("drc").failed == 1


def test_changed_installation(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, f"report.write_bytes({_report(tmp_path)!r})")
    tool = tmp_path / "batch"
    tool.write_text(tool.read_text().replace("0.30.14", "0.30.13"))
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and "version" in result.reason
    assert not result.report.exists() and ledger.balance("drc").started == 0


@pytest.mark.parametrize("failure", [FileNotFoundError, KeyboardInterrupt])
def test_unavailable_output_cancels_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException],
) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, "pass")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    permit = _reserve(ledger, gds)
    error = failure("cannot resolve current directory")
    out = Path("relative-output")
    absolute = Path.absolute

    def unavailable(path: Path) -> Path:
        if path == out:
            raise error
        return absolute(path)

    monkeypatch.setattr(Path, "absolute", unavailable)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt) as caught:
            check(gds, env, out, permit=permit)
        assert caught.value is error
    else:
        result = check(gds, env, out, permit=permit)
        assert result.status == "UNVERIFIED" and result.reason == str(error)
    assert [e.state for e in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("drc").remaining == 1


@pytest.mark.parametrize("source", ["source.gds", "controlled.lydrc"])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError], ids=["interrupt", "error"])
def test_copy_failure_cancels_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, failure: type[BaseException],
) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, "pass")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    permit = _reserve(ledger, gds)
    error = failure(f"copy interrupted at {source}")
    read_bytes = Path.read_bytes
    reads: list[Path] = []

    def interrupt(path: Path) -> bytes:
        if path == tmp_path / source:
            reads.append(path)
            raise error
        return read_bytes(path)

    def unexpected_launch(*args: object, **kwargs: object) -> None:
        pytest.fail("started a tool during input preparation")

    monkeypatch.setattr(Path, "read_bytes", interrupt)
    monkeypatch.setattr(subprocess, "Popen", unexpected_launch)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt) as caught:
            check(gds, env, tmp_path / "out", permit=permit)
        assert caught.value is error
    else:
        result = check(gds, env, tmp_path / "out", permit=permit)
        assert result.status == "UNVERIFIED" and result.reason == str(error)
        assert result.exit_code is None and not result.report.exists()
    assert reads == [tmp_path / source]
    assert [e.state for e in ledger.events] == ["reserved", "cancelled"]
    assert ledger.events[-1].reason == str(error)
    balance = ledger.balance("drc")
    assert balance.started == balance.charged == balance.reserved == 0
    assert balance.remaining == 1


def test_no_reservation_or_spent_reservation(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, f"report.write_bytes({_report(tmp_path)!r})")
    out = tmp_path / "out"
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    spent = _reserve(ledger, gds)
    first = check(gds, env, out, permit=spent)
    assert first.status == "VERIFIED"
    for result in (check(gds, env, out), check(gds, env, out, permit=spent)):
        assert result.status == "UNVERIFIED" and result.reason
        assert not result.report.exists() and result.exit_code is None
    assert ledger.balance("drc").started == ledger.balance("drc").charged == 1


def test_one_item_cannot_be_counted_twice(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    database = rdb.ReportDatabase("controlled")
    database.top_cell_name = "PAIR"
    cell = database.create_cell("PAIR")
    rule = database.create_category("TEST.S.1")
    database.create_category("TEST.S.2")
    item = database.create_item(cell, rule)
    left = db.DEdge(0.010, 0.008, 0.010, 0.001)
    item.add_value(db.DEdgePair(left, db.DEdge(0.014, 0.001, 0.014, 0.008)))
    item.add_value(db.DEdgePair(left, db.DEdge(0.018, 0.001, 0.018, 0.008)))
    assert database.num_items() == 1
    path = tmp_path / "two-positions.lyrdb"
    database.save(str(path))
    raw = path.read_bytes()
    env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and result.markers is None
    assert result.report.read_bytes() == raw and ledger.balance("drc").failed == 1


@pytest.mark.parametrize(("field", "value"), [
    ("layout-name", "OTHER"), ("variant", "VAR"),
    ("layout-name", " PAIR "), ("variant", " "),
])
def test_wrong_cell_identity(tmp_path: Path, field: str, value: str) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    changed = raw.replace(f"<{field}/>".encode(), f"<{field}>{value}</{field}>".encode())
    assert raw != changed
    env = _environment(tmp_path, f"report.write_bytes({changed!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and result.markers is None
    assert ledger.balance("drc").failed == 1


def test_dbu_is_exact_under_limited_precision(tmp_path: Path) -> None:
    layout = replace(_pair(tmp_path).layout, dbu=0.000249)
    gds = round_trip(layout, tmp_path / "fine.gds")
    env = _environment(tmp_path, "pass")
    env = probe(replace(env.profile, dbu_nm=Decimal("0.25")))
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    with localcontext() as context:
        context.prec = 2
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and result.exit_code is None
    assert ledger.balance("drc").charged == 0


class _BrokenMessage(RuntimeError):
    def __str__(self) -> str:
        raise RuntimeError("formatter failed")


class _BrokenInterrupt(KeyboardInterrupt):
    def __str__(self) -> str:
        raise RuntimeError("formatter failed")


@pytest.mark.parametrize(("error", "exited"), [
    pytest.param(OSError(), False, id="empty-oserror"),
    pytest.param(InterruptedError(), False, id="empty-interrupted"),
    pytest.param(TimeoutError(), True, id="empty-timeout-after-exit"),
    pytest.param(_BrokenMessage(), True, id="broken-message"),
    pytest.param(_BrokenInterrupt(), False, id="broken-interrupt"),
])
def test_wait_failure_after_empty_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, exited: bool,
) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    ready = tmp_path / "ready"
    env = _environment(tmp_path, f"""
report.write_bytes({raw!r})
Path({str(ready)!r}).touch()
{'pass' if exited else 'time.sleep(15)'}
""")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    out = tmp_path / "out"
    wait = subprocess.Popen.wait
    leaders: list[subprocess.Popen[bytes]] = []

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        if isinstance(process.args, (list, tuple)) and "-b" in process.args and not leaders:
            leaders.append(process)
            if exited:
                assert wait(process, timeout=5) == 0
            else:
                for _ in range(500):
                    if ready.exists():
                        break
                    sleep(0.01)
            assert ready.exists()
            raise error
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    permit = _reserve(ledger, gds)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt) as caught:
            check(gds, env, out, permit=permit)
        assert caught.value is error
    else:
        result = check(gds, env, out, permit=permit)
        assert result.status == "UNVERIFIED" and result.markers is None
        assert type(error).__name__ in result.reason
        assert result.exit_code == (0 if exited else -signal.SIGKILL)
        assert result.report_sha256 == sha256(raw).hexdigest()
    assert [p.read_bytes() for p in out.glob("*/report.lyrdb")] == [raw]
    assert [p.returncode for p in leaders] == [0 if exited else -signal.SIGKILL]
    assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
    assert type(error).__name__ in ledger.events[-1].reason


@pytest.mark.parametrize("mode", ["ignored", "external-handler"])
@pytest.mark.parametrize("code", [-9, 7])
def test_unowned_child_status_cancels_before_launch(tmp_path: Path, mode: str, code: int) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    ending = "os.kill(os.getpid(), signal.SIGKILL)" if code == -9 else "sys.exit(7)"
    env = _environment(tmp_path, f"import os, signal\nreport.write_bytes({raw!r})\n{ending}")
    ledger = Ledger("task", {"drc": 1}, seconds=10)

    def external_handler(signum: int, frame: object) -> None:
        # The host owns child notifications. Do not reap unrelated pytest children.
        pass

    handler = signal.SIG_IGN if mode == "ignored" else external_handler
    previous = signal.signal(signal.SIGCHLD, handler)
    try:
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
        assert signal.getsignal(signal.SIGCHLD) == handler
    finally:
        signal.signal(signal.SIGCHLD, previous)
    assert result.status == "UNVERIFIED" and result.markers is None
    assert "SIGCHLD" in result.reason and result.exit_code is None
    assert not result.report.exists() and not (result.directory / "batch.log").exists()
    assert [e.state for e in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("drc").remaining == 1


def test_child_status_lost_during_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    release = tmp_path / "release"
    env = _environment(tmp_path, f"""
import os, signal
for _ in range(500):
    if Path({str(release)!r}).exists():
        report.write_bytes({raw!r})
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.01)
sys.exit(99)
""")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    wait = subprocess.Popen.wait
    previous = signal.getsignal(signal.SIGCHLD)
    assert previous == signal.SIG_DFL

    def lose_status(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        if isinstance(process.args, (list, tuple)) and "-b" in process.args:
            signal.signal(signal.SIGCHLD, signal.SIG_IGN)
            release.touch()
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", lose_status)
    try:
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
        assert signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    assert result.report.read_bytes() == raw
    assert result.status == "UNVERIFIED" and result.markers is None
    assert "SIGCHLD" in result.reason and result.exit_code is None
    assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]


def test_wait_error_reaps_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, "time.sleep(5)")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    wait = subprocess.Popen.wait
    children: list[subprocess.Popen[bytes]] = []

    def interrupt(child: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        if isinstance(child.args, (list, tuple)) and "-b" in child.args and not children:
            children.append(child)
            raise OSError("wait failed")
        return wait(child, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    try:
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
        assert result.status == "UNVERIFIED" and "wait failed" in result.reason
        assert ledger.balance("drc").started == ledger.balance("drc").failed == 1
        assert len(children) == 1 and children[0].returncode is not None
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                wait(child)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt], ids=["error", "interrupt"])
@pytest.mark.parametrize("leader_exited", [False, True], ids=["running", "exited"])
def test_wait_failure_stops_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException], leader_exited: bool,
) -> None:
    gds = _pair(tmp_path)
    fifo = tmp_path / "descendant.pipe"
    release = tmp_path / "release"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    descendant = f"""
import sys, time
from pathlib import Path
with Path({str(fifo)!r}).open("wb", buffering=0) as pipe:
    pipe.write(b"ready")
    while not Path({str(release)!r}).exists():
        time.sleep(0.01)
    Path(sys.argv[1]).write_text("late report")
    pipe.write(b"written")
"""
    env = _environment(tmp_path, f"""
import subprocess
subprocess.Popen([sys.executable, "-c", {descendant!r}, str(report)])
{'pass' if leader_exited else 'time.sleep(30)'}
""")
    out = tmp_path / "out"
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    wait = subprocess.Popen.wait
    leaders: list[subprocess.Popen[bytes]] = []
    descendant_closed = False
    error = failure("controlled wait failure")

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        if isinstance(process.args, (list, tuple)) and "-b" in process.args and not leaders:
            leaders.append(process)
            assert select([reader], [], [], 5)[0], "descendant did not become ready"
            assert os.read(reader, 5) == b"ready"
            if leader_exited:
                assert wait(process, timeout=5) == 0
            raise error
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    try:
        if failure is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt) as caught:
                check(gds, env, out, permit=_reserve(ledger, gds))
            assert caught.value is error
        else:
            result = check(gds, env, out, permit=_reserve(ledger, gds))
            assert result.status == "UNVERIFIED" and result.markers is None
            assert result.reason == "controlled wait failure"
        assert len(leaders) == 1
        assert leaders[0].returncode == (0 if leader_exited else -signal.SIGKILL)
        assert [event.state for event in ledger.events] == [
            "reserved", "charged", "started", "failed",
        ]
        assert ledger.events[-1].reason == "controlled wait failure"
        balance = ledger.balance("drc")
        assert balance.charged == balance.started == balance.failed == 1
        assert balance.reserved == balance.completed == balance.not_started == 0
        assert not list(out.glob("*/report.lyrdb"))
        # A surviving descendant writes only AFTER check finishes. EOF proves
        # its writer closed; no timing-based sleep can hide a late write.
        release.touch()
        assert select([reader], [], [], 5)[0], "descendant is still running"
        notice = os.read(reader, 64)
        descendant_closed = notice == b""
        assert not list(out.glob("*/report.lyrdb")), "descendant wrote after check finished"
        assert notice == b""
    finally:
        # Clean up the intentionally failing Red cases as well.
        try:
            for process in leaders:
                if process.returncode is None or not descendant_closed:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                wait(process, timeout=5)
        finally:
            os.close(reader)


@pytest.mark.parametrize(("code", "transient_denial"), [
    pytest.param(0, False, id="0"),
    pytest.param(7, False, id="7"),
    pytest.param(0, True, id="transient-eperm"),
])
def test_normal_exit_stops_report_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, transient_denial: bool,
) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    marked = _report(tmp_path, marked=True)
    assert marked.count(b"<item>") == 3
    ready, release = tmp_path / "ready", tmp_path / "release"
    fifo = tmp_path / "writer.pipe"
    os.mkfifo(fifo)
    writer = f"""
import os, sys, time
from pathlib import Path
assert os.getpgrp() == int(sys.argv[2])
with Path({str(fifo)!r}).open("wb", buffering=0) as pipe:
    Path({str(ready)!r}).touch()
    for _ in range(1500):
        if Path({str(release)!r}).exists():
            Path(sys.argv[1]).write_bytes({marked!r})
            pipe.write(b"rewritten")
            break
        time.sleep(0.01)
"""
    env = _environment(tmp_path, f"""
import os, subprocess
assert os.getpgrp() == os.getpid()
report.write_bytes({raw!r})
subprocess.Popen([sys.executable, "-c", {writer!r}, str(report), str(os.getpgrp())])
for _ in range(500):
    if Path({str(ready)!r}).exists():
        sys.exit({code})
    time.sleep(0.01)
sys.exit(99)
""")
    killpg = os.killpg
    signalled: int | None = None
    injected = False

    def observe_group(pid: int, sig: int) -> None:
        nonlocal signalled, injected
        if sig == 0 and pid == signalled and not injected:
            injected = True
            raise PermissionError("group is exiting")
        killpg(pid, sig)
        if sig == signal.SIGKILL:
            signalled = pid

    if transient_denial:
        monkeypatch.setattr(os, "killpg", observe_group)
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
        assert injected == transient_denial
        assert ready.exists() and result.exit_code == code
        assert result.report.read_bytes() == raw
        release.touch()  # Only a writer surviving check() can replace the report.
        assert select([reader], [], [], 5)[0], "writer still owns its pipe"
        notice = os.read(reader, 64)
        assert result.report.read_bytes() == raw, "late write replaced the empty report"
        assert notice == b""
        assert result.report_sha256 == sha256(raw).hexdigest()
        assert result.status == "UNVERIFIED" and result.markers is None and result.reason
        assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
    finally:
        release.touch()
        os.close(reader)


@pytest.mark.parametrize("wait_error", [False, True], ids=["normal-wait", "failed-wait"])
def test_unconfirmed_group_cleanup_prevents_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_error: bool,
) -> None:
    gds = _pair(tmp_path)
    raw = _report(tmp_path)
    env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=10)

    def denied(pid: int, sig: int) -> None:
        raise PermissionError("cannot check process group")

    wait = subprocess.Popen.wait
    injected = False

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        nonlocal injected
        code = wait(process, timeout)
        if wait_error and not injected and isinstance(process.args, (tuple, list)) and "-b" in process.args:
            injected = True
            raise InterruptedError()
        return code

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    monkeypatch.setattr(os, "killpg", denied)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert result.status == "UNVERIFIED" and result.markers is None
    assert "cannot check process group" in result.reason
    if wait_error:
        assert injected and "InterruptedError" in result.reason
    assert result.report.read_bytes() == raw and result.report_sha256 is None
    assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]


# Docker's external JSON/CLI boundary, based on the version-only API probe.
# No real Docker daemon or process deck is used by ordinary pytest.
_DOCKER_CLIENT = r'''
import hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
root = Path(__file__).parent
args = sys.argv[1:]
with (root / "docker-calls.jsonl").open("a") as stream:
    stream.write(json.dumps(args) + "\n")
state_file = root / "docker-state.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {}
case = (root / "docker-case").read_text()
def save():
    state_file.write_text(json.dumps(state))
if args[:2] == ["image", "inspect"]:
    print("sha256:" + ("e" if case == "image" else "d") * 64)
elif args[0] == "create":
    name = args[args.index("--name") + 1]
    entry = args.index("--entrypoint")
    command = [args[entry + 1], *args[entry + 3:]]
    cid = ("1" if "probe" in name else "2") * 64
    mounts = []
    for i, word in enumerate(args):
        if word == "--mount":
            fields = dict(v.split("=", 1) if "=" in v else (v, True)
                          for v in args[i + 1].split(","))
            mounts.append({"Type": "bind", "Source": fields["src"],
                           "Destination": fields["dst"], "RW": not fields.get("readonly", False)})
    assert args[args.index("--pull") + 1] == "never"
    assert args[args.index("--network") + 1] == "none" and "--read-only" in args
    assert args[args.index("--cpus") + 1] == "2"
    assert args[args.index("--memory") + 1] == "2147483648"
    state[cid] = {"Id": cid, "Name": "/" + name, "Image": args[entry + 2],
        "Path": command[0], "Args": command[1:], "Mounts": mounts,
        "Config": {"User": f"{os.getuid()}:{os.getgid()}"},
        "HostConfig": {"NetworkMode": "none", "ReadonlyRootfs": True,
            "NanoCpus": 2000000000, "Memory": 2147483648, "MemorySwap": 2147483648,
            "PidsLimit": 128, "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"]},
        "State": {"Status": "created", "Running": False, "OOMKilled": False,
            "Dead": False, "ExitCode": 0, "Error": "", "StartedAt": "0001-01-01T00:00:00Z"}}
    save()
    if case == "partial-create":
        print("lost create acknowledgement", file=sys.stderr)
        sys.exit(1)
    print(cid)
elif args[0] == "inspect":
    obj = state[args[-1]]
    if "probe" not in obj["Name"]:
        if case == "container-image": obj["Image"] = "sha256:" + "e" * 64
        if case == "container-id": obj["Id"] = "f" * 64
        if case == "mount-source": obj["Mounts"][0]["Source"] += ".other"
        if case == "mount-writable": obj["Mounts"][0]["RW"] = True
        if case == "command": obj["Args"] = ["-v"]
        if case == "resources": obj["HostConfig"]["NanoCpus"] = 4000000000
        if case == "user": obj["Config"]["User"] = "0:0"
    print(json.dumps([obj]))
elif args[0] == "start":
    obj = state[args[-1]]
    obj["State"].update(Status="exited", Running=False, StartedAt="2026-12-24T00:00:00Z")
    save()
    if "probe" in obj["Name"]:
        print("KLayout 0.0" if case == "probe-version" else "KLayout 0.30.14")
        for mount in obj["Mounts"]:
            if mount["Destination"].startswith("/inputs/"):
                digest = hashlib.sha256(Path(mount["Source"]).read_bytes()).hexdigest()
                print("0" * 64 if case == "probe-input" else digest, mount["Destination"])
    else:
        output = next(Path(m["Source"]) for m in obj["Mounts"] if m["Destination"] == "/out")
        raw = (root / "docker-report.lyrdb").read_bytes()
        if case != "missing":
            (output / "report.lyrdb").write_bytes(raw[:-24] if case == "truncated" else raw)
        if case == "input-changed":
            source = Path(obj["Mounts"][0]["Source"])
            source.chmod(0o600)
            source.write_bytes(b"changed")
        if case == "running": obj["State"].update(Status="running", Running=True)
        if case == "oom": obj["State"]["OOMKilled"] = True
        if case == "state-error": obj["State"]["Error"] = "tool failed"
        if case == "not-started": obj["State"]["StartedAt"] = "0001-01-01T00:00:00Z"
        if case == "exit-code": obj["State"]["ExitCode"] = 7
        if case in ("wait-error", "wait-interrupt", "wait-timeout", "client-exit", "interrupt-remove-error"):
            obj["State"].update(Status="running", Running=True)
            worker = ''' + 'r"""' + '''
import time, sys
from pathlib import Path
root, report = Path(sys.argv[1]), Path(sys.argv[2])
while not (root / "worker-go").exists(): time.sleep(0.01)
with (root / "docker-worker.pipe").open("wb", buffering=0) as pipe:
    pipe.write(b"ready")
    while not (root / "worker-release").exists(): time.sleep(0.01)
    report.write_bytes(b"late container report")
    (root / "late-container-write").touch()
    pipe.write(b"written")
''' + '"""' + '''
            child = subprocess.Popen([sys.executable, "-c", worker, str(root), str(output / "report.lyrdb")],
                                     start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            obj["WorkerPid"] = child.pid
            save()
            (root / "worker-go").touch()
            if case != "client-exit": time.sleep(30)
        save()
        print("controlled container")
elif args[0] == "logs":
    print("controlled container")
elif args[:2] == ["rm", "--force"]:
    target = args[-1]
    keys = [k for k, v in state.items() if k == target or v["Name"] == "/" + target]
    for key in keys:
        if case == "remove-probe-failed" or (case == "remove-failed" and "probe" not in state[key]["Name"]):
            print("cleanup unavailable", file=sys.stderr)
            sys.exit(1)
        if case == "interrupt-remove-error" and "probe" not in state[key]["Name"]:
            once = root / "remove-failed-once"
            if not once.exists():
                once.touch()
                print("temporary cleanup failure", file=sys.stderr)
                sys.exit(1)
        if "WorkerPid" in state[key]:
            try: os.killpg(state[key]["WorkerPid"], signal.SIGKILL)
            except ProcessLookupError: pass
        del state[key]
    save()
    print(target)
else:
    raise AssertionError(args)
'''


def _docker_environment(tmp_path: Path, case: str = "clean") -> tuple[Preflight, DockerConfig]:
    env = _environment(tmp_path, "pass")
    raw = _report(tmp_path).replace(b"<original-file/>", b"<original-file>/inputs/input.gds</original-file>")
    (tmp_path / "docker-report.lyrdb").write_bytes(raw)
    (tmp_path / "docker-case").write_text(case)
    client = tmp_path / "docker"
    client.write_text(f"#!{sys.executable}\n" + _DOCKER_CLIENT)
    client.chmod(0o700)
    actual = replace(env.actual, klayout_path="/usr/bin/klayout", deck_path="/inputs/deck.lydrc",
                     image_digest="sha256:" + "d" * 64)
    env = probe(replace(env.profile, observed=actual, klayout_path=actual.klayout_path,
                        image_digest=actual.image_digest))
    assert env.runnable
    return env, DockerConfig(str(client), tmp_path / "controlled.lydrc")


@pytest.mark.parametrize("docker_mode", [False, True], ids=["local", "docker"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_log_close_after_launch_settles_started_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docker_mode: bool, failure: type[BaseException],
) -> None:
    gds = _pair(tmp_path)
    if docker_mode:
        env, docker = _docker_environment(tmp_path)
    else:
        env = _environment(tmp_path, "time.sleep(15)")
        docker = None
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    permit = _reserve(ledger, gds)
    error = failure("batch log close failed")
    original_open = Path.open
    popen = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []

    @contextmanager
    def fail_close(path: Path, *args: Any, **kwargs: Any) -> Iterator[IO[Any]]:
        with original_open(path, *args, **kwargs) as stream:
            yield stream
        if path.name == "batch.log":
            raise error

    def capture(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        child: subprocess.Popen[bytes] = popen(*args, **kwargs)
        if isinstance(child.args, (tuple, list)) and (
            "-b" in child.args[:2] or tuple(child.args[1:]) == ("start", "--attach", "2" * 64)
        ):
            children.append(child)
        return child

    monkeypatch.setattr(Path, "open", fail_close)
    monkeypatch.setattr(subprocess, "Popen", capture)
    try:
        if failure is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt) as caught:
                check(gds, env, tmp_path / "out", permit=permit, docker=docker)
            assert caught.value is error
        else:
            result = check(gds, env, tmp_path / "out", permit=permit, docker=docker)
            assert result.status == "UNVERIFIED" and result.reason == str(error)
        assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
        assert len(children) == 1 and children[0].returncode is not None
        if docker_mode:
            assert json.loads((tmp_path / "docker-state.json").read_text()) == {}
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


def test_docker_clean_report(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    result = check(gds, env, tmp_path / "out with spaces", permit=_reserve(ledger, gds), docker=docker)
    assert result.status == "VERIFIED", result.reason
    assert result.markers == () and result.exit_code == 0
    assert result.docker == docker and result.container_id == "2" * 64
    assert result.command == (
        "/usr/bin/klayout", "-b", "-r", "/inputs/deck.lydrc",
        "-rd", "in_gds=/inputs/input.gds", "-rd", "report_file=/out/report.lyrdb",
    )
    assert result.report.read_bytes() == (tmp_path / "docker-report.lyrdb").read_bytes()
    assert result.report_sha256 == sha256(result.report.read_bytes()).hexdigest()
    assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "completed"]
    assert json.loads((tmp_path / "docker-state.json").read_text()) == {}


@pytest.mark.parametrize(("case", "terminal"), [
    *[(name, "not_started") for name in ("probe-version", "probe-input", "partial-create",
                                         "image", "container-image", "container-id", "mount-source",
                                         "mount-writable", "command", "resources", "user")],
    *[(name, "failed") for name in ("running", "oom", "state-error", "not-started", "exit-code",
                                    "missing", "truncated", "input-changed")],
])
def test_docker_inconsistent_run(tmp_path: Path, case: str, terminal: str) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path, case)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
    assert result.status == "UNVERIFIED" and result.markers is None
    assert result.reason and ledger.events[-1].state == terminal
    assert ledger.balance("drc").charged == 1 and ledger.balance("drc").completed == 0
    state = tmp_path / "docker-state.json"
    assert not state.exists() or json.loads(state.read_text()) == {}
    if terminal == "not_started":
        calls = [json.loads(line) for line in (tmp_path / "docker-calls.jsonl").read_text().splitlines()]
        assert ["start", "--attach", "2" * 64] not in calls


@pytest.mark.parametrize("case", ["wait-error", "wait-interrupt", "wait-timeout", "client-exit",
                                  "interrupt-remove-error"])
def test_docker_wait_failure_cleans_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path, case)
    fifo = tmp_path / "docker-worker.pipe"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    wait = subprocess.Popen.wait
    clients: list[subprocess.Popen[bytes]] = []
    interrupted = KeyboardInterrupt("controlled Docker interruption")

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        if isinstance(process.args, (list, tuple)) and tuple(process.args[1:]) == (
            "start", "--attach", "2" * 64,
        ) and not clients:
            clients.append(process)
            assert select([reader], [], [], 5)[0], "container worker did not start"
            assert os.read(reader, 5) == b"ready"
            if case in ("wait-interrupt", "interrupt-remove-error"):
                raise interrupted
            if case == "wait-error":
                raise RuntimeError("controlled Docker wait failure")
            if case == "wait-timeout":
                assert timeout is not None
                raise subprocess.TimeoutExpired(process.args, timeout)
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    try:
        if case in ("wait-interrupt", "interrupt-remove-error"):
            with pytest.raises(KeyboardInterrupt) as caught:
                check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
            assert caught.value is interrupted
        else:
            result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
            assert result.status == "UNVERIFIED" and result.markers is None
            assert result.container_id == "2" * 64
        assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
        assert clients[0].returncode is not None
        assert json.loads((tmp_path / "docker-state.json").read_text()) == {}
        (tmp_path / "worker-release").touch()
        assert select([reader], [], [], 5)[0], "container is still running"
        assert os.read(reader, 64) == b""
        assert not (tmp_path / "late-container-write").exists()
    finally:
        # The stand-in worker models a daemon-owned process outside the CLI group.
        try:
            state_file = tmp_path / "docker-state.json"
            if state_file.exists():
                for item in json.loads(state_file.read_text()).values():
                    if "WorkerPid" in item:
                        try:
                            os.killpg(item["WorkerPid"], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            for client in clients:
                if client.poll() is None:
                    client.kill()
                    wait(client)
        finally:
            os.close(reader)


def test_docker_cleanup_error_is_unverified(tmp_path: Path) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path, "remove-failed")
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    try:
        result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
        assert result.status == "UNVERIFIED" and result.markers is None
        assert result.container_id == "2" * 64 and "cleanup" in result.reason
        assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
        assert (result.directory / "cleanup-errors.json").is_file()
    finally:
        (tmp_path / "docker-case").write_text("clean")
        subprocess.run([docker.executable, "rm", "--force", "2" * 64], check=True, capture_output=True)


def test_docker_probe_cancellation_survives_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path, "remove-probe-failed")
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    wait = subprocess.Popen.wait
    injected = False
    interruption = KeyboardInterrupt("probe interrupted")

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        nonlocal injected
        if isinstance(process.args, (tuple, list)) and tuple(process.args[1:]) == (
            "start", "--attach", "1" * 64,
        ) and not injected:
            injected = True
            raise interruption
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
        assert caught.value is interruption
        assert [e.state for e in ledger.events] == ["reserved", "charged", "not_started"]
        calls = [json.loads(line) for line in (tmp_path / "docker-calls.jsonl").read_text().splitlines()]
        assert ["start", "--attach", "2" * 64] not in calls
    finally:
        (tmp_path / "docker-case").write_text("clean")
        subprocess.run([docker.executable, "rm", "--force", "1" * 64], check=True, capture_output=True)


def test_local_log_open_cannot_start_past_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gds = _pair(tmp_path)
    env = _environment(tmp_path, "pass")
    now = 0.0
    ledger = Ledger("task", {"drc": 1}, seconds=5, clock=lambda: now)
    original_open = Path.open
    popen = subprocess.Popen
    starts: list[float] = []

    @contextmanager
    def slow_open(path: Path, *args: Any, **kwargs: Any) -> Iterator[IO[Any]]:
        nonlocal now
        with original_open(path, *args, **kwargs) as stream:
            if path.name == "batch.log":
                now = 5.1
            yield stream

    def observe(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        if "-b" in args[0]:
            starts.append(ledger.remaining_seconds)
        return popen(*args, **kwargs)

    monkeypatch.setattr("rsi_eda.physical.full_drc.monotonic", lambda: now)
    monkeypatch.setattr(Path, "open", slow_open)
    monkeypatch.setattr(subprocess, "Popen", observe)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds))
    assert now == 5.1 and starts == []
    assert result.status == "UNVERIFIED" and result.exit_code is None
    assert [e.state for e in ledger.events] == ["reserved", "charged", "not_started"]


def test_docker_inspection_cannot_start_past_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path)
    now = 0.0
    ledger = Ledger("task", {"drc": 1}, seconds=30, clock=lambda: now)
    monkeypatch.setattr("rsi_eda.physical.full_drc.monotonic", lambda: now)
    wait = subprocess.Popen.wait
    start_waits: list[float] = []
    inspect_timeouts: list[float | None] = []

    def advance(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        nonlocal now
        args = tuple(process.args[1:]) if isinstance(process.args, (tuple, list)) else ()
        if args == ("start", "--attach", "2" * 64):
            start_waits.append(ledger.remaining_seconds)
        code = wait(process, timeout)
        if args and args[0] == "create" and "/bin/sh" not in args:
            now = 28  # Creation used most of the reserved time.
        if args == ("inspect", "2" * 64):
            inspect_timeouts.append(timeout)
            now = 31  # The reservation expires immediately after inspection.
        return code

    monkeypatch.setattr(subprocess.Popen, "wait", advance)
    result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
    assert start_waits == [], "DRC requested after the reservation expired"
    assert inspect_timeouts and all(t is not None and t <= 2 for t in inspect_timeouts)
    assert result.status == "UNVERIFIED"
    assert [e.state for e in ledger.events] == ["reserved", "charged", "not_started"]
    assert json.loads((tmp_path / "docker-state.json").read_text()) == {}


@pytest.mark.parametrize("mode", ["error", "interrupt", "broken-wait"])
def test_docker_diagnostic_failure_still_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path, "remove-failed")
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    write_text = Path.write_text
    wait = subprocess.Popen.wait
    interruption = KeyboardInterrupt("original batch cancellation")
    injected = False

    def disk_full(path: Path, data: str, encoding: str | None = None,
                  errors: str | None = None, newline: str | None = None) -> int:
        if path.name == "cleanup-errors.json":
            raise OSError(28, "controlled diagnostic volume full")
        return write_text(path, data, encoding=encoding, errors=errors, newline=newline)

    def interrupt(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        nonlocal injected
        code = wait(process, timeout)
        if mode != "error" and not injected and isinstance(process.args, (tuple, list)) and tuple(
            process.args[1:]
        ) == ("start", "--attach", "2" * 64):
            injected = True
            if mode == "broken-wait":
                assert code == 0
                raise _BrokenMessage()
            raise interruption
        return code

    monkeypatch.setattr(Path, "write_text", disk_full)
    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    try:
        if mode == "interrupt":
            with pytest.raises(KeyboardInterrupt) as caught:
                check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
            assert caught.value is interruption
        else:
            result = check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
            assert result.status == "UNVERIFIED"
        assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
        assert ledger.balance("drc").charged == ledger.balance("drc").failed == 1
        assert "cleanup unavailable" in ledger.events[-1].reason
        assert "diagnostic volume full" in ledger.events[-1].reason
        if mode == "broken-wait":
            assert injected and "_BrokenMessage" in ledger.events[-1].reason
    finally:
        (tmp_path / "docker-case").write_text("clean")
        subprocess.run([docker.executable, "rm", "--force", "2" * 64], check=True, capture_output=True)


@pytest.mark.parametrize("cleanup_step", ["signal", "reap"])
def test_docker_client_cleanup_preserves_probe_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_step: str,
) -> None:
    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    communicate = subprocess.Popen.communicate
    wait = subprocess.Popen.wait
    killpg = os.killpg
    clients: list[subprocess.Popen[bytes]] = []
    interruption = KeyboardInterrupt("original probe cancellation")
    cleanup_error = OSError("controlled probe cleanup failure")
    injected = False
    reaped_after_signal_error = False

    def interrupt(process: subprocess.Popen[bytes], input: bytes | None = None,
                  timeout: float | None = None) -> tuple[bytes, bytes]:
        output = communicate(process, input=input, timeout=timeout)
        if not clients and isinstance(process.args, (tuple, list)) and tuple(
            process.args[1:]
        ) == ("start", "--attach", "1" * 64):
            clients.append(process)
            raise interruption
        return output

    def fail_signal(pid: int, sig: int) -> None:
        nonlocal injected
        if cleanup_step == "signal" and clients and pid == clients[0].pid and not injected:
            injected = True
            raise cleanup_error
        killpg(pid, sig)

    def fail_reap(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        nonlocal injected, reaped_after_signal_error
        if cleanup_step == "signal" and process in clients and injected:
            reaped_after_signal_error = True
        if cleanup_step == "reap" and process in clients and not injected:
            injected = True
            raise cleanup_error
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupt)
    monkeypatch.setattr(subprocess.Popen, "wait", fail_reap)
    monkeypatch.setattr(os, "killpg", fail_signal)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            check(gds, env, tmp_path / "out", permit=_reserve(ledger, gds), docker=docker)
        assert caught.value is interruption and caught.value.__cause__ is cleanup_error
        assert injected and clients[0].returncode is not None
        assert cleanup_step != "signal" or reaped_after_signal_error
        assert [e.state for e in ledger.events] == ["reserved", "charged", "not_started"]
        assert json.loads((tmp_path / "docker-state.json").read_text()) == {}
    finally:
        for client in clients:
            if client.poll() is None:
                client.kill()
            wait(client)


@pytest.mark.parametrize("docker_mode", [False, True])
def test_clean_report_reread_from_preserved_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docker_mode: bool,
) -> None:
    from rsi_eda.physical.full_drc import reread_report

    gds = _pair(tmp_path)
    docker = None
    if docker_mode:
        env, docker = _docker_environment(tmp_path)
    else:
        raw = _report(tmp_path)
        env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    run = check(gds, env, tmp_path / "reports", permit=_reserve(ledger, gds), docker=docker)
    assert run.status == "VERIFIED" and run.markers == ()
    files = {p: p.read_bytes() for p in run.directory.rglob("*") if p.is_file()}

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("reading evidence cannot execute a process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    rebuilt = reread_report(replace(run, categories=("OTHER",), markers=None))
    assert rebuilt == run
    assert ledger.balance("drc").charged == 1
    assert files == {p: p.read_bytes() for p in run.directory.rglob("*") if p.is_file()}


def test_missing_report_local_reread_rejects_unbound_inputs(tmp_path: Path) -> None:
    from rsi_eda.physical.full_drc import reread_report

    gds = _pair(tmp_path)
    raw = _report(tmp_path, marked=True)
    env = _environment(tmp_path, f"report.write_bytes({raw!r})")
    ledger = Ledger("task", {"drc": 1}, seconds=10)
    run = check(gds, env, tmp_path / "checks", permit=_reserve(ledger, gds))
    assert run.markers and reread_report(replace(run, markers=())) == run
    for altered in (
        replace(run, verification_id="other"),
        replace(run, request=None),
        replace(run, client_exit_code=0),
        replace(run, exit_code=False),
        replace(run, env=probe(replace(env.profile, scope="window"))),
        replace(run, command=("/other",)),
        replace(run, report_sha256="0" * 64),
    ):
        result = reread_report(altered)
        assert result.status == "UNVERIFIED" and result.reason and result.markers is None
    run.report.unlink()
    assert reread_report(run).status == "UNVERIFIED"
    assert ledger.balance("drc").charged == 1


@pytest.mark.parametrize("damage", [
    "probe", "mount", "probe_command", "creation", "start", "exit", "isolation",
    "client", "logs", "version", "image", "orphan_probe", "missing_trace",
    "only_inspects", "probe_start", "truncate", "wrong_create", "missing_remove",
    "broken_retry", "extra_call", "wrong_image",
])
def test_missing_report_container_reread(tmp_path: Path, damage: str) -> None:
    from rsi_eda.physical.full_drc import reread_report

    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    run = check(gds, env, tmp_path / "checks", permit=_reserve(ledger, gds), docker=docker)
    assert run.status == "VERIFIED" and run.markers == ()
    root = run.directory
    if damage == "probe":
        (root / "probe-created.json").unlink()
    elif damage == "client":
        run = replace(run, client_exit_code=None)
    elif damage == "missing_trace":
        (root / "docker.jsonl").unlink()
    elif damage in ("only_inspects", "probe_start", "truncate", "wrong_create",
                    "missing_remove", "broken_retry", "extra_call", "wrong_image"):
        trace = root / "docker.jsonl"
        calls = [json.loads(line) for line in trace.read_bytes().splitlines()]
        if damage == "only_inspects":
            calls = [row for row in calls if row["command"][1] == "inspect"]
        elif damage == "probe_start":
            calls[3]["exit_code"] = 1
        elif damage == "truncate":
            (root / "container.log").write_text("partial")
            (root / "batch.log").write_text("partial")
        elif damage == "wrong_create":
            calls[5]["output"] = "b" * 64
        elif damage == "wrong_image":
            calls[0]["output"] = "other"
        elif damage == "extra_call":
            calls.append(calls[3])
        elif damage == "missing_remove":
            calls.pop()
        else:
            calls[-1]["exit_code"] = 1
            calls[-1]["output"] = "transient failure"
            calls.append(calls[-1])
        trace.write_text("".join(json.dumps(row) + "\n" for row in calls))
    elif damage == "orphan_probe":
        file = root / "probe-created.json"
        info, = json.loads(file.read_bytes())
        info["Id"] = "f" * 64
        file.write_text(json.dumps([info]))
    elif damage in ("logs", "version", "image"):
        name = {"logs": "container.log", "version": "probe.log", "image": "image-id.txt"}
        (root / name[damage]).write_text("tampered")
    else:
        file = (root / "probe-created.json" if damage in ("mount", "probe_command")
                else root / "container-created.json" if damage == "creation"
                else root / "container-exited.json")
        info, = json.loads(file.read_bytes())
        if damage == "mount":
            info["Mounts"][0]["RW"] = True
        elif damage == "probe_command":
            info["Args"] = []
        elif damage == "creation":
            info["Id"] = "1" * 64
        elif damage == "start":
            info["State"]["StartedAt"] = "0001-01-01T00:00:00Z"
        elif damage == "exit":
            info["State"]["ExitCode"] = 1
        else:
            info["HostConfig"]["CapDrop"] = []
        file.write_text(json.dumps([info]))
        trace = root / "docker.jsonl"
        calls = [json.loads(line) for line in trace.read_bytes().splitlines()]
        calls[{"probe-created": 2, "container-created": 6, "container-exited": 7}[file.stem]][
            "output"] = file.read_text()
        trace.write_text("".join(json.dumps(row) + "\n" for row in calls))
    outcome = reread_report(run)
    assert outcome.status == "UNVERIFIED" and outcome.reason and outcome.markers is None
    assert ledger.balance("drc").charged == 1


def test_clean_report_reread_with_cleanup_retry(tmp_path: Path) -> None:
    from rsi_eda.physical.full_drc import reread_report

    gds = _pair(tmp_path)
    env, docker = _docker_environment(tmp_path)
    ledger = Ledger("task", {"drc": 1}, seconds=15)
    run = check(gds, env, tmp_path / "checks", permit=_reserve(ledger, gds), docker=docker)
    assert run.status == "VERIFIED"
    trace = run.directory / "docker.jsonl"
    calls = [json.loads(line) for line in trace.read_bytes().splitlines()]
    calls.insert(4, dict(calls[4], exit_code=1, output="temporary failure"))
    calls[-1].update(exit_code=1, output="No such container")
    trace.write_text("".join(json.dumps(row) + "\n" for row in calls))
    assert reread_report(run) == run
    assert ledger.balance("drc").charged == 1
