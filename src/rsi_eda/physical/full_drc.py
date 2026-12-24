"""One full-layout KLayout check for a synthetic pair."""

import os
import re
import signal
import subprocess
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import uuid4
from xml.etree import ElementTree as ET

import klayout.rdb as rdb

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.physical.pair_gds import BoundGds, PairLayout
from rsi_eda.physical.preflight import Preflight
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Permit


@dataclass(frozen=True)
class Marker:
    """One original spacing position. Keep repeated rows and their counts."""

    rule: str
    layer: int
    datatype: int
    position: str
    key: str
    bounds: Rect
    projection: Interval
    role_pairs: tuple[tuple[str, str], ...]
    multiplicity: int

    @property
    def decidable(self) -> bool:
        return len(self.role_pairs) == 1


_COORD = r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d{1,3})?)"
_EDGE = rf"\({_COORD},{_COORD};{_COORD},{_COORD}\)"
_PAIR = re.compile(rf"edge-pair: {_EDGE}/{_EDGE}")


def _marker(rule: str, value: str, count: int, layout: PairLayout) -> Marker:
    # KLayout writes edge-pair coordinates in micrometres. Never round to a DBU.
    match = _PAIR.fullmatch(value)
    if not match:
        raise ValueError("expected a complete spacing edge pair")
    dbu = Fraction(str(layout.dbu))
    coords = [Fraction(v) / dbu for v in match.groups()]
    if any(v.denominator != 1 for v in coords):
        raise ValueError("non-integral DBU")
    x1, y1, x2, y2, x3, y3, x4, y4 = map(int, coords)
    if x1 != x2 or x3 != x4:
        raise ValueError("expected vertical spacing edges")
    left, right = sorted(((x1, min(y1, y2), max(y1, y2)), (x3, min(y3, y4), max(y3, y4))))
    lx, bottom_l, top_l = left
    rx, bottom_r, top_r = right
    bounds = Rect(lx, min(bottom_l, bottom_r), rx, max(top_l, top_r))
    projection = Interval(max(bottom_l, bottom_r), min(top_l, top_r))
    pairs = tuple(
        (left_role, right_role)
        for left_role, lhs in layout.objects.items()
        for right_role, rhs in layout.objects.items()
        if left_role != right_role and lhs.x1 == lx and rhs.x0 == rx
        and lhs.y0 <= bottom_l and top_l <= lhs.y1
        and rhs.y0 <= bottom_r and top_r <= rhs.y1
    )
    return Marker(
        rule, layout.layer, layout.datatype, value, repr((left, right)),
        bounds, projection, pairs, count,
    )


@dataclass(frozen=True)
class DrcEvidence:
    """A report binding, not a G1 or G2 decision. None means no valid count."""

    verification_id: str
    gds: BoundGds
    env: Preflight
    request: Charge | None
    command: tuple[str, ...]
    report: Path
    exit_code: int | None = None
    elapsed_seconds: float = 0
    report_sha256: str | None = None
    categories: tuple[str, ...] = ()
    markers: tuple[Marker, ...] | None = None
    reason: str = ""

    @property
    def status(self) -> Literal["VERIFIED", "UNVERIFIED"]:
        return "VERIFIED" if self.markers is not None else "UNVERIFIED"


def _one(parent: ET.Element, name: str) -> ET.Element:
    matches = parent.findall(name)
    if len(matches) != 1:
        raise ValueError(f"expected one {name}")
    return matches[0]


def _text(parent: ET.Element, name: str) -> str:
    node = _one(parent, name)
    if len(node) or not node.text or not node.text.strip():
        raise ValueError(f"invalid {name}")
    return node.text


def _children(parent: ET.Element, name: str, tag: str) -> ET.Element:
    node = _one(parent, name)
    if (node.text or "").strip() or any(
        child.tag != tag or (child.tail or "").strip() for child in node
    ):
        raise ValueError(f"unexpected contents of {name}")
    return node


def _catalog(root: ET.Element, evidence: DrcEvidence) -> tuple[str, ...]:
    layout = evidence.gds.layout
    if root.tag != "report-database" or _text(root, "top-cell") != layout.top_cell:
        raise ValueError("invalid database or top cell")
    # Unsupported XML must never disappear through a namespace-blind lookup.
    if any(node.tag.startswith("{") or (node.tail or "").strip()
           or (len(node) and (node.text or "").strip()) for node in root.iter()):
        raise ValueError("unexpected namespace or mixed content")
    if root.find("original-file") is not None:
        original = _one(root, "original-file")
        folder = evidence.report.parent
        if len(original) or (original.text and folder / original.text != folder / "input.gds"):
            raise ValueError("wrong original file")
    cell = _one(_children(root, "cells", "cell"), "cell")
    if _text(cell, "name") != layout.top_cell:
        raise ValueError("wrong cell")
    for field in ("variant", "layout-name", "references"):
        if cell.find(field) is not None:
            node = _one(cell, field)
            text = node.text or ""
            if field == "references":
                text = text.strip()
            if len(node) or (text and (field != "layout-name" or text != layout.top_cell)):
                raise ValueError(f"unexpected {field} in flat cell")
    catalog = _children(root, "categories", "category")
    if catalog.findall(".//category") != list(catalog):
        raise ValueError("expected a flat rule catalog")
    categories = tuple(_text(node, "name") for node in catalog)
    registered = evidence.env.actual.spacing_rules
    if len(set(categories)) != len(categories) or not all(
        name in categories for name, _, _ in registered
    ):
        raise ValueError("incomplete or ambiguous rule catalog")
    return categories


def _rule_paths(
    evidence: DrcEvidence, categories: tuple[str, ...], count: int
) -> dict[str, str]:
    # Confirm KLayout itself accepts cell references, quoted category paths
    # and integer ranges. It can tolerate missing sections, so check both views.
    database = rdb.ReportDatabase("full DRC")
    try:
        database.load(str(evidence.report))
    except RuntimeError as exc:
        raise ValueError(f"invalid KLayout report: {exc}") from exc
    if sha256(evidence.report.read_bytes()).hexdigest() != evidence.report_sha256:
        raise ValueError("report changed while parsing")
    names = {c.path(): c.name() for c in database.each_category()}
    if set(names.values()) != set(categories) or database.num_items() != count:
        raise ValueError("KLayout catalog or item count mismatch")
    return names


def _parse(raw: bytes, evidence: DrcEvidence) -> DrcEvidence:
    root = ET.fromstring(raw)
    categories = _catalog(root, evidence)
    layout = evidence.gds.layout
    registered = evidence.env.actual.spacing_rules
    markers = []
    items = _children(root, "items", "item")
    if root.findall(".//item") != list(items) or (
        root.findall(".//value") != items.findall("item/values/value")
    ):
        raise ValueError("misplaced items or values")
    paths = _rule_paths(evidence, categories, len(items))
    for item in items:
        if _text(item, "cell") != layout.top_cell:
            raise ValueError("unexpected item or cell")
        rule = paths.get(_text(item, "category"))
        if rule is None or (rule, layout.layer, layout.datatype) not in registered:
            raise ValueError("unregistered item category")
        count = _text(item, "multiplicity")
        values = _children(item, "values", "value")
        if not re.fullmatch("[1-9][0-9]*", count):
            raise ValueError("invalid multiplicity")
        # A KLayout item is one marker, even when it carries several values.
        # This synthetic rule has no policy for multi-position items.
        position = _text(values, "value")
        markers.append(_marker(rule, position, int(count), layout))
    return replace(evidence, categories=categories, markers=tuple(markers))


def _verify_files(evidence: DrcEvidence) -> None:
    folder = evidence.report.parent
    actual, gds = evidence.env.actual, evidence.gds
    if not actual.deck_path:
        raise ValueError("missing deck")
    for path, digest in (
        (gds.path, gds.sha256), (folder / "input.gds", gds.sha256),
        (Path(actual.deck_path), actual.deck_sha256), (folder / "deck.lydrc", actual.deck_sha256),
    ):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"digest mismatch: {path.name}")


def _prepare(evidence: DrcEvidence) -> None:
    gds, env, request = evidence.gds, evidence.env, evidence.request
    profile, actual = env.profile, env.actual
    if not env.runnable or not actual.deck_path:
        raise ValueError(f"preflight: {env.gaps}")
    if actual.image_digest:
        raise ValueError("cannot attest a container from a local process")
    if (request is None or request.resource != "drc"
            or request.input_digest not in (None, gds.sha256)):
        raise ValueError("wrong DRC reservation")
    layout = gds.layout
    if (layout.top_cell, layout.layer, layout.datatype) != (
        profile.top_cell, profile.layer, profile.datatype
    ):
        raise ValueError("layout does not match approved profile")
    if profile.dbu_nm is None or Fraction(str(layout.dbu)) * 1000 != Fraction(profile.dbu_nm):
        raise ValueError("layout DBU does not match approved profile")
    folder = evidence.report.parent
    folder.mkdir(mode=0o700, parents=True)
    for path, name in ((gds.path, "input.gds"), (Path(actual.deck_path), "deck.lydrc")):
        target = folder / name
        with target.open("xb") as stream:
            stream.write(path.read_bytes())
        target.chmod(0o400)
    _verify_files(evidence)


def _launch(evidence: DrcEvidence, timeout: float | None) -> tuple[subprocess.Popen[bytes], float]:
    if timeout is None:
        raise ValueError("missing DRC deadline")
    deadline = monotonic() + timeout
    folder = evidence.report.parent
    version = subprocess.run(
        [evidence.command[0], "-v"], cwd=folder, capture_output=True, timeout=timeout,
    )
    expected = f"KLayout {evidence.env.actual.klayout_version}".encode()
    if version.returncode or version.stdout.strip() != expected:
        raise ValueError("KLayout version mismatch")
    if os.path.lexists(evidence.report):
        raise ValueError("report exists before launch")
    _verify_files(evidence)
    if monotonic() >= deadline:
        raise BudgetExhausted("timeout before DRC")
    with (folder / "batch.log").open("xb") as log:
        process = subprocess.Popen(
            evidence.command, cwd=folder, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    return process, deadline


def _terminate(process: subprocess.Popen[bytes]) -> int:
    # The leader may already be reaped while its descendants still own outputs.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The whole group has already exited.
    return process.wait()


def _wait(process: subprocess.Popen[bytes], deadline: float, run: DrcEvidence) -> DrcEvidence:
    try:
        code = process.wait(timeout=max(0, deadline - monotonic()))
    except (subprocess.TimeoutExpired, OSError) as exc:
        reason = "batch timeout" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        return replace(run, exit_code=_terminate(process), reason=reason)
    return replace(run, exit_code=code, reason=f"batch exit {code}" if code else "")


def _collect(run: DrcEvidence) -> DrcEvidence:
    report = run.report
    try:
        if report.is_symlink() or not report.is_file() or report.stat().st_nlink != 1:
            raise ValueError("missing regular report")
        raw = report.read_bytes()
        run = replace(run, report_sha256=sha256(raw).hexdigest())
        if run.reason:
            return run
        _verify_files(run)
        return _parse(raw, run)
    except (OSError, ValueError, ET.ParseError, LookupError) as exc:
        return replace(run, reason=run.reason or str(exc))


def _execute(run: DrcEvidence, permit: Permit) -> DrcEvidence:
    try:
        _prepare(run)
    except (OSError, ValueError) as exc:
        permit.cancel(str(exc))
        return replace(run, reason=str(exc))

    # Permit.start settles a failed launch itself. Only a started process
    # may be marked failed or completed by this caller.
    process, deadline = permit.start(lambda timeout: _launch(run, timeout))
    try:
        result = _collect(_wait(process, deadline, run))
    except BaseException as exc:
        # Even an interrupted wait or failure to reap must settle the charge.
        try:
            _terminate(process)
        finally:
            permit.fail(str(exc) or type(exc).__name__)
        raise
    if result.markers is None:
        permit.fail(result.reason)
    else:
        try:
            permit.complete()
        except BudgetExhausted as exc:
            # M10 already recorded the missed deadline.
            return replace(result, reason=str(exc), markers=None)
    return result


def check(
    gds: BoundGds, env: Preflight, out: Path, *, permit: Permit | None = None
) -> DrcEvidence:
    """Check M03 bytes with a local M01 installation and a timed M10 reservation.

    Caller supplies a trusted preflight and binding. No permit means no launch.
    Every attempt uses a fresh directory. Only a complete report yields markers.
    """
    start = monotonic()
    folder = out.absolute() / uuid4().hex
    report = folder / "report.lyrdb"
    command = (
        env.actual.klayout_path or "", "-b", "-r", str(folder / "deck.lydrc"),
        "-rd", f"in_gds={folder / 'input.gds'}", "-rd", f"report_file={report}",
    )
    request = None if permit is None else permit.request
    run = DrcEvidence(folder.name, gds, env, request, command, report)
    if permit is None:
        return replace(run, reason="missing DRC reservation")
    try:
        result = _execute(run, permit)
    except (OSError, ValueError, RuntimeError, BudgetExhausted, subprocess.TimeoutExpired) as exc:
        result = replace(run, reason=str(exc))
    return replace(result, elapsed_seconds=monotonic() - start)
