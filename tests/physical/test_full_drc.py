"""Offline M04 contract. Only the external batch program is a stand-in."""

import os
import signal
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from select import select

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.physical.full_drc import check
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
