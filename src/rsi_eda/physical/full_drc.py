"""One full-layout KLayout check for a synthetic pair."""

import json
import os
import re
import signal
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from typing import Literal, Protocol, cast
from uuid import uuid4
from xml.etree import ElementTree as ET

import klayout.rdb as rdb

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.physical.preflight import Preflight
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Permit


class LayoutData(Protocol):
    """Read-only flat layout facts needed by a full check.

    M03's two-object PairLayout satisfies this view. Multi-object repair
    layouts may supply the same fields without weakening M03's contract.
    """

    @property
    def top_cell(self) -> str: ...

    @property
    def dbu(self) -> float: ...

    @property
    def layer(self) -> int: ...

    @property
    def datatype(self) -> int: ...

    @property
    def objects(self) -> Mapping[str, Rect]: ...


class BoundData(Protocol):
    """File bytes and the layout that was read back from exactly those bytes."""

    @property
    def path(self) -> Path: ...

    @property
    def sha256(self) -> str: ...

    @property
    def layout(self) -> LayoutData: ...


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


def _marker(rule: str, value: str, count: int, layout: LayoutData) -> Marker:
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
class DockerConfig:
    """Host-side binding and frozen limits for an approved container image."""

    executable: str
    deck: Path
    cpus: int = 2
    memory_bytes: int = 2 * 1024 ** 3
    platform: str = "linux/amd64"


@dataclass(frozen=True)
class DrcEvidence:
    """A report binding, not a G1 or G2 decision. None means no valid count."""

    verification_id: str
    gds: BoundData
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
    docker: DockerConfig | None = None
    container_id: str | None = None
    client_exit_code: int | None = None

    @property
    def directory(self) -> Path:
        return self.report.parent if self.docker is None else self.report.parent.parent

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
        folder = Path("/inputs") if evidence.docker else evidence.directory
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
    folder = evidence.directory
    actual, gds = evidence.env.actual, evidence.gds
    if not actual.deck_path:
        raise ValueError("missing deck")
    for path, digest in (
        (gds.path, gds.sha256), (folder / "input.gds", gds.sha256),
        (evidence.docker.deck if evidence.docker else Path(actual.deck_path), actual.deck_sha256),
        (folder / "deck.lydrc", actual.deck_sha256),
    ):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"digest mismatch: {path.name}")


def _require_child_status() -> None:
    # With SIGCHLD ignored or owned by another reaper, Popen.wait can translate
    # a lost child status (ECHILD) into 0. Never change the host's signal policy.
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise ValueError("DRC requires the default SIGCHLD disposition")


def _validate_binding(evidence: DrcEvidence) -> None:
    gds, env, request = evidence.gds, evidence.env, evidence.request
    profile, actual = env.profile, env.actual
    if not env.runnable or not actual.deck_path:
        raise ValueError(f"preflight: {env.gaps}")
    if bool(actual.image_digest) != (evidence.docker is not None):
        raise ValueError("container image and Docker binding must be supplied together")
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


def _prepare(evidence: DrcEvidence) -> None:
    _require_child_status()
    _validate_binding(evidence)
    gds, actual = evidence.gds, evidence.env.actual
    assert actual.deck_path
    folder = evidence.directory
    folder.mkdir(mode=0o700, parents=True)
    if evidence.docker:
        evidence.report.parent.mkdir(mode=0o700)
    deck = evidence.docker.deck if evidence.docker else Path(actual.deck_path)
    for path, name in ((gds.path, "input.gds"), (deck, "deck.lydrc")):
        target = folder / name
        with target.open("xb") as stream:
            stream.write(path.read_bytes())
        target.chmod(0o400)
    _verify_files(evidence)


def _launch(
    evidence: DrcEvidence, timeout: float | None, logs: ExitStack,
) -> tuple[subprocess.Popen[bytes], float]:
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
    log = logs.enter_context((folder / "batch.log").open("xb"))
    if monotonic() >= deadline:
        raise BudgetExhausted("timeout before DRC")
    process = subprocess.Popen(
        evidence.command, cwd=folder, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    return process, deadline


def _diagnostic(exc: BaseException) -> str:
    """A missing or broken error message must never prevent settlement."""
    try:
        return str(exc) or type(exc).__name__
    except BaseException:
        return type(exc).__name__


def _group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _confirm_group_exit(pgid: int) -> None:
    # SIGKILL is asynchronous. Never snapshot a report while writers may remain.
    for _ in range(100):
        try:
            if not _group_exists(pgid):
                return
        except PermissionError:
            # macOS can report EPERM briefly between SIGKILL and ESRCH.
            # Only ESRCH confirms exit. Propagate a persistent denial below.
            pass
        sleep(0.01)
    if _group_exists(pgid):
        raise RuntimeError("batch process group did not exit")


def _terminate(process: subprocess.Popen[bytes]) -> int:
    # The leader may already be reaped while its descendants still own outputs.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The whole group has already exited.
    except OSError:
        # Still attempt to stop and reap our child if group signalling fails.
        # Preserve the group error: killing the leader alone proves no cleanup
        # of its descendants. A failed kill must not cause an unbounded wait.
        try:
            process.kill()
        finally:
            process.wait(timeout=5)
        raise
    code = process.wait(timeout=5)
    _confirm_group_exit(process.pid)
    return code


@contextmanager
def _cleanup_on_error(cleanup: Callable[[], object]) -> Iterator[None]:
    """Keep cancellation as the primary exception if resource cleanup also fails."""
    try:
        yield
    except BaseException as error:
        try:
            cleanup()
        except BaseException as secondary:
            raise error from secondary
        raise


def _docker(run: DrcEvidence, args: tuple[str, ...], timeout: float) -> bytes:
    assert run.docker is not None
    if timeout <= 0:
        raise BudgetExhausted("timeout before Docker command")
    command = (run.docker.executable, *args)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    with _cleanup_on_error(lambda: _terminate(process)):
        output, _ = process.communicate(timeout=timeout)
    with (run.directory / "docker.jsonl").open("a") as log:
        log.write(json.dumps({"command": command, "exit_code": process.returncode,
                              "output": output.decode(errors="replace")}) + "\n")
    if process.returncode:
        raise RuntimeError(f"docker {args[0]} failed: {output.decode(errors='replace')}")
    return output


def _docker_remove(run: DrcEvidence, container: str) -> None:
    # Removal is idempotent. One bounded retry repairs a transient daemon error;
    # it never starts another DRC and a persistent error cannot yield VERIFIED.
    for attempt in range(2):
        try:
            _docker(run, ("rm", "--force", container), 5)
            return
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if "No such container" in _diagnostic(exc):
                return
            if attempt:
                raise


def _create_args(run: DrcEvidence, name: str, command: tuple[str, ...]) -> tuple[str, ...]:
    assert run.docker is not None and run.env.actual.image_digest is not None
    config, folder = run.docker, run.directory
    return (
        "create", "--name", name, "--pull", "never", "--platform", config.platform,
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--init", "--user", f"{os.getuid()}:{os.getgid()}",
        "--cpus", str(config.cpus), "--memory", str(config.memory_bytes),
        "--memory-swap", str(config.memory_bytes), "--pids-limit", "128",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
        "-e", "HOME=/tmp", "-e", "QT_QPA_PLATFORM=offscreen",
        "--mount", f"type=bind,src={folder / 'input.gds'},dst=/inputs/input.gds,readonly",
        "--mount", f"type=bind,src={folder / 'deck.lydrc'},dst=/inputs/deck.lydrc,readonly",
        "--mount", f"type=bind,src={run.report.parent},dst=/out",
        "--entrypoint", command[0], run.env.actual.image_digest, *command[1:],
    )


def _docker_create(
    run: DrcEvidence, name: str, command: tuple[str, ...], deadline: float,
) -> str:
    args = _create_args(run, name, command)
    raw = _docker(run, args, max(0, deadline - monotonic()))
    container = raw.decode().strip()
    if not re.fullmatch("[0-9a-f]{64}", container):
        raise ValueError("invalid container identity")
    return container


def _docker_inspect(
    run: DrcEvidence, container: str, stage: str, command: tuple[str, ...],
    timeout: float = 5,
) -> dict[str, object]:
    assert run.docker is not None
    raw = _docker(run, ("inspect", container), timeout)
    (run.directory / f"{stage}.json").write_bytes(raw)
    return _validate_inspection(run, container, command, raw)


def _validate_inspection(
    run: DrcEvidence, container: str, command: tuple[str, ...], raw: bytes,
) -> dict[str, object]:
    assert run.docker is not None
    data: object = json.loads(raw)
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("invalid container inspection")
    item = cast(dict[str, object], data[0])
    if (item.get("Id") != container or item.get("Image") != run.env.actual.image_digest
            or item.get("Path") != command[0] or item.get("Args") != list(command[1:])):
        raise ValueError("container identity or command mismatch")
    mounts = item.get("Mounts")
    expected = {
        (str(run.directory / "input.gds"), "/inputs/input.gds", False),
        (str(run.directory / "deck.lydrc"), "/inputs/deck.lydrc", False),
        (str(run.report.parent), "/out", True),
    }
    if not isinstance(mounts, list) or len(mounts) != 3:
        raise ValueError("container mount mismatch")
    observed = set()
    for mount in mounts:
        if (not isinstance(mount, dict) or mount.get("Type") != "bind"
                or not isinstance(mount.get("Source"), str)
                or not isinstance(mount.get("Destination"), str) or type(mount.get("RW")) is not bool):
            raise ValueError("invalid container mount")
        observed.add((mount["Source"], mount["Destination"], mount["RW"]))
    if observed != expected:
        raise ValueError("container mount mismatch")
    config, limits = item.get("Config"), item.get("HostConfig")
    expected_limits = {
        "NetworkMode": "none", "ReadonlyRootfs": True,
        "NanoCpus": run.docker.cpus * 1000000000, "Memory": run.docker.memory_bytes,
        "MemorySwap": run.docker.memory_bytes, "PidsLimit": 128,
        "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"],
    }
    if (not isinstance(config, dict) or config.get("User") != f"{os.getuid()}:{os.getgid()}"
            or not isinstance(limits, dict)
            or any(limits.get(k) != v for k, v in expected_limits.items())):
        raise ValueError("container isolation or limits mismatch")
    return item


def _probe_command(run: DrcEvidence) -> tuple[str, ...]:
    actual = run.env.actual
    return ("/bin/sh", "-ec", '"$1" -v; sha256sum /inputs/input.gds /inputs/deck.lydrc',
            "--", actual.klayout_path or "")


def _check_probe(run: DrcEvidence, observed: bytes) -> None:
    actual = run.env.actual
    lines = observed.decode().splitlines()
    if (len(lines) != 3 or lines[0] != f"KLayout {actual.klayout_version}"
            or lines[1].split() != [run.gds.sha256, "/inputs/input.gds"]
            or lines[2].split() != [actual.deck_sha256, "/inputs/deck.lydrc"]):
        raise ValueError("container version or mounted input digest mismatch")


def _launch_docker(
    run: DrcEvidence, timeout: float | None, logs: ExitStack,
) -> tuple[subprocess.Popen[bytes], float, DrcEvidence]:
    assert run.docker is not None and run.env.actual.image_digest is not None
    if timeout is None:
        raise ValueError("missing DRC deadline")
    deadline = monotonic() + timeout
    actual = run.env.actual
    assert actual.image_digest is not None
    image = _docker(run, ("image", "inspect", "--format", "{{.Id}}", actual.image_digest),
                    max(0, deadline - monotonic()))
    (run.directory / "image-id.txt").write_bytes(image)
    if image.decode().strip() != actual.image_digest:
        raise ValueError("resolved container image mismatch")
    probe_name = f"m04-probe-{run.verification_id}"
    with _cleanup_on_error(lambda: _docker_remove(run, probe_name)):
        command = _probe_command(run)
        probe_id = _docker_create(run, probe_name, command, deadline)
        _docker_inspect(run, probe_id, "probe-created", command, min(5, deadline - monotonic()))
        observed = _docker(run, ("start", "--attach", probe_id), max(0, deadline - monotonic()))
        (run.directory / "probe.log").write_bytes(observed)
        _check_probe(run, observed)
    _docker_remove(run, probe_name)
    _verify_files(run)
    if os.path.lexists(run.report):
        raise ValueError("report exists before launch")
    if monotonic() >= deadline:
        raise BudgetExhausted("timeout before DRC")
    name = f"m04-{run.verification_id}"
    with _cleanup_on_error(lambda: _docker_remove(run, name)):
        container = _docker_create(run, name, run.command, deadline)
        _docker_inspect(run, container, "container-created", run.command,
                        min(5, deadline - monotonic()))
        log = logs.enter_context((run.directory / "batch.log").open("xb"))
        bound = replace(run, container_id=container)
        if monotonic() >= deadline:
            raise BudgetExhausted("timeout before DRC")
        process = subprocess.Popen((run.docker.executable, "start", "--attach", container),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        return process, deadline, bound


def _valid_exit(state: dict[str, object]) -> bool:
    started = state.get("StartedAt")
    return (state.get("Status") == "exited" and state.get("Running") is False
            and state.get("Dead") is False and state.get("OOMKilled") is False
            and state.get("Error") == "" and isinstance(started, str)
            and bool(started) and not started.startswith("0001-"))


def _finish_docker(run: DrcEvidence) -> DrcEvidence:
    assert run.container_id is not None
    metadata = _docker_inspect(run, run.container_id, "container-exited", run.command)
    state = metadata.get("State")
    if not isinstance(state, dict) or type(state.get("ExitCode")) is not int:
        raise ValueError("invalid container exit status")
    code = state["ExitCode"]
    (run.directory / "container.log").write_bytes(_docker(run, ("logs", run.container_id), 5))
    _docker_remove(run, run.container_id)
    if not _valid_exit(state):
        return replace(run, client_exit_code=run.exit_code, exit_code=None,
                       reason=run.reason or "container did not finish a valid run")
    return replace(run, client_exit_code=run.exit_code, exit_code=code,
                   reason=run.reason or (f"container exit {code}" if code else ""))


def _wait(
    process: subprocess.Popen[bytes], deadline: float, run: DrcEvidence,
) -> tuple[DrcEvidence, bool]:
    """Return the observed exit and whether the whole group finished normally."""
    try:
        code = process.wait(timeout=max(0, deadline - monotonic()))
    except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
        reason = "batch timeout" if isinstance(exc, subprocess.TimeoutExpired) else _diagnostic(exc)
        return replace(run, reason=reason), False
    _require_child_status()
    if _group_exists(process.pid):
        return replace(run, exit_code=code, reason="batch left descendants running"), False
    return replace(run, exit_code=code, reason=f"batch exit {code}" if code else ""), True


def _collect(run: DrcEvidence, *, batch_ok: bool) -> DrcEvidence:
    report = run.report
    try:
        if report.is_symlink() or not report.is_file() or report.stat().st_nlink != 1:
            raise ValueError("missing regular report")
        raw = report.read_bytes()
        run = replace(run, report_sha256=sha256(raw).hexdigest())
        if not batch_ok or run.exit_code != 0:
            return run
        _verify_files(run)
        return _parse(raw, run)
    except (OSError, ValueError, ET.ParseError, LookupError) as exc:
        return replace(run, reason=run.reason or _diagnostic(exc))


def _abort(
    run: DrcEvidence, process: subprocess.Popen[bytes], exc: BaseException,
) -> str:
    """Stop local and daemon-owned writers, keeping the original failure first."""
    reason = _diagnostic(exc)
    if run.reason:
        reason = f"{run.reason}; {reason}"
    cleanup_errors = []
    try:
        _terminate(process)
    except BaseException as cleanup:
        cleanup_errors.append(_diagnostic(cleanup))
    if run.container_id:
        try:
            _docker_remove(run, run.container_id)
        except BaseException as cleanup:
            cleanup_errors.append(_diagnostic(cleanup))
    if cleanup_errors:
        reason += "; cleanup failed: " + "; ".join(cleanup_errors)
        try:
            (run.directory / "cleanup-errors.json").write_text(json.dumps(cleanup_errors))
        except BaseException as diagnostic:
            # An audit write must not strand the charge or mask cancellation.
            reason += "; diagnostic failed: " + _diagnostic(diagnostic)
    return reason


def _execute(run: DrcEvidence, permit: Permit) -> DrcEvidence:
    # Permit.start settles a failed launch itself. Only a started process
    # may be marked failed or completed by this caller.
    logs = ExitStack()
    with _cleanup_on_error(logs.close):
        if run.docker is None:
            process, deadline = permit.start(lambda timeout: _launch(run, timeout, logs))
        else:
            process, deadline, run = permit.start(lambda timeout: _launch_docker(run, timeout, logs))
    result = run
    try:
        # Closing the parent's log can fail after Popen has returned a live child.
        # The permit must already be started and the handle available for cleanup.
        logs.close()
        result, finished = _wait(process, deadline, run)
        if not finished:
            # Preserve the wait failure even if reaping reports zero or itself fails.
            result = replace(result, exit_code=_terminate(process))
        batch_ok = finished and result.exit_code == 0
        if run.docker:
            result = _finish_docker(result)
        result = _collect(result, batch_ok=batch_ok)
    except BaseException as exc:
        # Even an interrupted wait or failure to reap must settle the charge.
        reason = _abort(result, process, exc)
        permit.fail(reason)
        if isinstance(exc, (OSError, ValueError, RuntimeError, BudgetExhausted, subprocess.TimeoutExpired)):
            return replace(run, reason=reason)
        raise
    if result.markers is None:
        permit.fail(result.reason)
    else:
        try:
            permit.complete()
        except BudgetExhausted as exc:
            # M10 already recorded the missed deadline.
            return replace(result, reason=_diagnostic(exc), markers=None)
    return result


def _batch_command(
    folder: Path, report: Path, env: Preflight, docker: DockerConfig | None,
) -> tuple[str, ...]:
    tool_folder = Path("/inputs") if docker else folder
    return (
        env.actual.klayout_path or "", "-b", "-r", str(tool_folder / "deck.lydrc"),
        "-rd", f"in_gds={tool_folder / 'input.gds'}", "-rd",
        f"report_file={'/out/report.lyrdb' if docker else report}",
    )


def _binding(
    gds: BoundData, env: Preflight, out: Path, permit: Permit | None, docker: DockerConfig | None,
) -> DrcEvidence:
    folder = out / uuid4().hex
    report = (folder / "output" if docker else folder) / "report.lyrdb"
    command = _batch_command(folder, report, env, docker)
    request = None if permit is None else permit.request
    return DrcEvidence(folder.name, gds, env, request, command, report, docker=docker)


def check(
    gds: BoundData, env: Preflight, out: Path, *, permit: Permit | None = None,
    docker: DockerConfig | None = None,
) -> DrcEvidence:
    """Check layout bytes with an approved M01 tool and a timed M10 reservation.

    Caller supplies a trusted preflight and binding. No permit means no launch.
    Container profiles require a Docker binding to the host's approved deck.
    Every attempt uses a fresh directory. Only a complete report yields markers.
    """
    start = monotonic()
    run = None
    try:
        run = _binding(gds, env, out.absolute(), permit, docker)
        if permit is None:
            return replace(run, reason="missing DRC reservation")
        _prepare(run)
    except BaseException as exc:
        reason = _diagnostic(exc)
        if permit is not None:
            permit.cancel(reason)
        if not isinstance(exc, (OSError, ValueError, RuntimeError)):
            raise
        # If even the working directory is unavailable, retain the requested
        # relative destination for diagnostics only. Never launch from it.
        if run is None:
            run = _binding(gds, env, out, permit, docker)
        return replace(run, reason=reason, elapsed_seconds=monotonic() - start)
    try:
        result = _execute(run, permit)
    except (OSError, ValueError, RuntimeError, BudgetExhausted, subprocess.TimeoutExpired) as exc:
        result = replace(run, reason=_diagnostic(exc))
    return replace(result, elapsed_seconds=monotonic() - start)


def _read_container_files(run: DrcEvidence) -> None:
    """Check the archived probe and inspection records as at launch and exit."""
    folder = run.directory
    if (not run.container_id or type(run.client_exit_code) is not int
            or run.client_exit_code != 0):
        raise ValueError("missing successful container client")
    if (folder / "image-id.txt").read_text().strip() != run.env.actual.image_digest:
        raise ValueError("archived image mismatch")
    _check_probe(run, (folder / "probe.log").read_bytes())
    if (folder / "batch.log").read_bytes() != (folder / "container.log").read_bytes():
        raise ValueError("container logs differ")
    assert run.docker is not None and run.env.actual.image_digest is not None
    executable = run.docker.executable
    calls = iter((folder / "docker.jsonl").read_bytes().splitlines())

    def read_call(*args: str, cleanup: bool = False) -> str:
        for _ in range(2 if cleanup else 1):
            call = json.loads(next(calls, b""))
            if (not isinstance(call, dict) or call.get("command") != [executable, *args]
                    or type(call.get("exit_code")) is not int
                    or not isinstance(call.get("output"), str)):
                raise ValueError("invalid archived Docker command")
            output: str = call["output"]
            if call["exit_code"] == 0 or (cleanup and "No such container" in output):
                return output
        raise ValueError("failed archived Docker command")

    def match_file(filename: str, *args: str) -> bytes:
        raw = (folder / filename).read_bytes()
        if read_call(*args) != raw.decode(errors="replace"):
            raise ValueError("archived output disagrees with Docker command log")
        return raw

    match_file("image-id.txt", "image", "inspect", "--format", "{{.Id}}",
               run.env.actual.image_digest)
    for stage in ("probe-created", "container-created", "container-exited"):
        probe = stage == "probe-created"
        name = f"m04-{'probe-' if probe else ''}{run.verification_id}"
        command = _probe_command(run) if probe else run.command
        container = run.container_id
        if stage != "container-exited":
            created = read_call(*_create_args(run, name, command)).strip()
            if (not re.fullmatch("[0-9a-f]{64}", created)
                    or (created == run.container_id) == probe):
                raise ValueError("invalid archived container identity")
            container = created
        raw = match_file(f"{stage}.json", "inspect", container)
        item = _validate_inspection(run, container, command, raw)
        if item.get("Name") != "/" + name:
            raise ValueError("wrong archived container")
        state = item.get("State")
        if not isinstance(state, dict):
            raise ValueError("missing container state")
        if stage == "container-exited":
            if (not _valid_exit(state) or type(state.get("ExitCode")) is not int
                    or state["ExitCode"] != run.exit_code):
                raise ValueError("container exit mismatch")
        elif state.get("Status") != "created":
            raise ValueError("missing container creation")
        if probe:
            match_file("probe.log", "start", "--attach", container)
            read_call("rm", "--force", name, cleanup=True)
    match_file("container.log", "logs", run.container_id)
    read_call("rm", "--force", run.container_id, cleanup=True)
    if next(calls, None) is not None:
        raise ValueError("unexpected extra Docker command")


def reread_report(run: DrcEvidence) -> DrcEvidence:
    """Read a finished M04 batch from disk without launching or charging a tool.

    The caller supplies the trusted original binding and measured execution
    facts. Cached categories and markers never establish the outcome.
    """
    source = replace(run, markers=None, categories=())
    if source.reason or type(source.exit_code) is not int or source.exit_code != 0:
        return replace(source, reason=source.reason or "missing successful batch exit")
    try:
        _validate_binding(source)
        folder = source.directory
        output = folder / "output" if source.docker else folder
        if (folder.name != source.verification_id
                or source.report != output / "report.lyrdb"
                or source.report.is_symlink() or not source.report.is_file()
                or source.report.stat().st_nlink != 1
                or source.command != _batch_command(folder, source.report, source.env, source.docker)):
            raise ValueError("archived batch binding mismatch")
        if source.docker:
            _read_container_files(source)
        elif source.container_id is not None or source.client_exit_code is not None:
            raise ValueError("unexpected container identity on local run")
        _verify_files(source)
        raw = source.report.read_bytes()
        if sha256(raw).hexdigest() != source.report_sha256:
            raise ValueError("archived report digest mismatch")
        return _parse(raw, source)
    except (OSError, ValueError, ET.ParseError, LookupError, RuntimeError, TypeError) as exc:
        return replace(source, reason=_diagnostic(exc))
