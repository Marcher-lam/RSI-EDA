"""R99: the real Block5 Backend for the repair loop, on D-series evidence.

The physical side of a real Block5 repair: the ObjectViews of the block's
top-cell rectangles, a report normalised from a real KLayout DRC, a formal
check bound through D10's ``verify_block``, and the delivery of what stands.
Two pieces of the evidence are easy to fake and are not:

``sanity`` is booked on the M10 ledger before it is launched—reserved and
charged atomically, then completed, failed or cancelled (released) as it
actually ran—and D10 refuses a verification whose ledger has no sanity
charge. ``connectivity`` follows the frozen requirement for the task:
routing partitions and the official sanity; LVS is required only where the
task declares it, and a sanity text is never passed off as an LVS result.
"""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import Protocol, TypeVar

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import AssetSet
from rsi_eda.block.connectivity import (
    Extraction,
    RouteCheck,
    compare_routes,
    route_layout,
)
from rsi_eda.block.environment import (
    InstallCheck,
    Installation,
    InstallProfile,
    check_install,
    install_problem as install_problem,
)
from rsi_eda.block.materialize import BlockCandidate
from rsi_eda.block.normalize import OfficialReport, ReportParser, normalize_block
from rsi_eda.block.permissions import BLOCK_METAL_LAYERS
from rsi_eda.block.placement import project_shapes
from rsi_eda.block.sanity import ProcessResult, SanityCandidate, SanityCheck, run_sanity
from rsi_eda.block.script import ScriptIndex, parse_script
from rsi_eda.block.verify import (
    BlockContext,
    BlockDrcEvidence,
    BlockParent,
    verify_block,
)
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.repair.diagnose import Opening
from rsi_eda.repair.initial import InitialReport
from rsi_eda.repair.run import Delivered, Delivery
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger, Permit, reserve
from rsi_eda.tools.expand import Candidate, Condition
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import Parent, draft_identity, may_edit


class BlockRuntime(Protocol):
    """The real container calls, injected so the backend can be tested offline."""

    def render(self, script: Path, gds: Path) -> tuple[int, str]: ...

    def start_drc(
        self, gds: Path, out_dir: Path, timeout: float | None
    ) -> Callable[[], tuple[Path, int]]: ...

    def start_sanity(
        self, command: tuple[str, ...], timeout: float | None
    ) -> Callable[[], ProcessResult]: ...


def run_drc(
    runtime: BlockRuntime, permit: Permit, gds: Path, out_dir: Path
) -> Path:
    """One M10 launch and wait for either the baseline or the candidate."""
    wait = permit.start(lambda timeout: runtime.start_drc(gds, out_dir, timeout))
    try:
        report, rc = wait()
        if rc != 0 or not report.is_file():
            raise RuntimeError(f"drc exit {rc}, report present={report.is_file()}")
    except BaseException as wrong:
        permit.fail(_named(wrong))
        raise
    permit.complete()
    return report


def install_checks(
    assets: AssetSet,
    expected: Installation,
    measured: Mapping[str, Installation],
) -> tuple[InstallCheck, ...]:
    """D02's check of the measured installation before and after the run."""
    profile = InstallProfile(expected=expected, measured=measured)
    return tuple(
        check_install(assets, profile, SYSTEM_NAME, phase) for phase in ("before", "after")
    )


@dataclass(frozen=True)
class RouteRequirement:
    """The frozen connectivity requirement for one task.

    Routing partitions and the official sanity cover connectivity for DAC26
    tasks (design L227); LVS is required only where the task declares it, and
    then only an independent LVS result is evidence for it.
    """

    require_lvs: bool = False
    lvs_evidence: str | None = None

    def extraction(self) -> Extraction:
        """The extraction this requirement asks the route comparison to use."""
        if self.require_lvs:
            return Extraction(require_lvs=True, lvs_evidence=self.lvs_evidence)
        return Extraction(require_lvs=False, lvs_evidence=None)


BLOCK5_ROUTES = RouteRequirement()


def route_check(
    reference: ScriptIndex, candidate: ScriptIndex, requirement: RouteRequirement
) -> RouteCheck:
    """Compare routing partitions under the task's frozen connectivity requirement."""
    return compare_routes(
        route_layout(reference), route_layout(candidate), requirement.extraction()
    )


@dataclass(frozen=True)
class SanityOutcome:
    """One sanity check as booked on the ledger, and why it did not run."""

    check: SanityCheck | None
    problem: str = ""


def _named(wrong: BaseException) -> str:
    try:
        message = str(wrong)
    except BaseException:
        message = ""
    return f"{type(wrong).__name__}: {message}"


T = TypeVar("T")


class SanityLaunch:
    """Put the M10 start boundary around process creation, before waiting."""

    def __init__(self, permit: Permit) -> None:
        self._permit = permit
        self.attempted = False
        self.started = False

    def __call__(self, launch: Callable[[float | None], Callable[[], T]]) -> T:
        self.attempted = True
        wait = self._permit.start(launch)
        self.started = True
        return wait()


def booked_sanity(
    ledger: Ledger,
    charge: Charge,
    *,
    event_id: str,
    input_digest: str,
    call: Callable[[SanityLaunch], SanityCheck],
    ready: Callable[[], str] | None = None,
) -> SanityOutcome:
    """Run one sanity check inside one M10 ``sanity`` permit.

    The slot is reserved (atomically, against the frozen quota) before
    anything is launched; the launch records the charge and the start; the
    close records completion on ``PASSED`` or failure on any other answer.
    A check that cannot be launched is cancelled (its reservation released);
    one the quota cannot hold is denied and nothing is launched.
    """
    request = replace(
        charge,
        resource="sanity",
        purpose="sanity",
        event_id=event_id,
        input_digest=input_digest,
    )
    try:
        permit = reserve(ledger, request)
    except BudgetExhausted as exc:
        return SanityOutcome(None, f"sanity was not booked: {exc}")
    if ready is not None:
        try:
            why = ready()
        except BaseException as wrong:
            permit.cancel(f"the launch check failed: {_named(wrong)}")
            if not isinstance(wrong, (Exception, SystemExit)):
                raise
            return SanityOutcome(None, f"sanity was not launched: {_named(wrong)}")
        if why:
            permit.cancel(why)
            return SanityOutcome(None, f"sanity was not launched: {why}")
    start = SanityLaunch(permit)
    try:
        check = call(start)
    except BaseException as wrong:
        reason = _named(wrong)
        if start.started:
            permit.fail(reason)
        elif not start.attempted:
            permit.cancel(reason)
        if not isinstance(wrong, (Exception, SystemExit)):
            raise
        phase = "failed after launch" if start.started else "did not start"
        return SanityOutcome(None, f"sanity {phase}: {reason}")
    if not start.started:
        if not start.attempted:
            permit.cancel(check.reason or "no process")
        return SanityOutcome(None, "sanity did not start: " + check.reason)
    if check.status != "PASSED":
        permit.fail(check.reason or check.status)
        return SanityOutcome(check, "")
    try:
        permit.complete()
    except BudgetExhausted as exc:
        # The ledger closed the call as failed (time exhausted): the answer is
        # not evidence the permit left in good standing.
        return SanityOutcome(None, f"sanity ran out of the task's time: {exc}")
    return SanityOutcome(check, "")


def _draft_tag(parent_digest: str, revision: str) -> str:
    return f"r{revision}.p{parent_digest}"


def _sanity_id(charge: Charge, parent_digest: str, revision: str) -> str:
    return f"{charge.event_id}.{_draft_tag(parent_digest, revision)}.sanity"


def formal_verification(
    parent: BlockParent, candidate: BlockCandidate, context: BlockContext, charge: Charge,
) -> Verification:
    """D10's evidence gate: the verification the loop sees, checked, not hand-built."""
    result = verify_block(parent, candidate, context).verification
    if result.status == "VERIFIED" and context.sanity.status == "PASSED":
        # D10 checks aggregate charges. Repeated GDS bytes do not transfer
        # payment from another attempt, task or draft.
        expected = replace(
            charge, resource="sanity", purpose="sanity",
            event_id=_sanity_id(charge, candidate.parent_digest, candidate.revision),
            input_digest=candidate.gds_sha256,
        )
        if not any(
            event.request == expected and event.state == "completed"
            for event in context.ledger.events
        ):
            return Verification(
                status="UNVERIFIED", reason="missing candidate sanity accounting",
                parent_digest=parent.digest, revision=candidate.revision,
                parent_facts=result.parent_facts, candidate_facts=None,
            )
    return result


@dataclass(frozen=True)
class _Marker:
    rule: str
    key: str
    multiplicity: int
    bounds: Rect | None = None
    layer: int | None = None
    datatype: int | None = None


@dataclass(frozen=True)
class _Report:
    status: str
    reason: str
    verification_id: str
    report_sha256: str | None
    markers: tuple[_Marker, ...] | None


def initial_report(
    official: OfficialReport,
    verification_id: str,
    layers: Mapping[str, tuple[int, int]] | None = None,
) -> InitialReport:
    """The task report the loop reads, from a normalised official report.

    Markers carry the violation bbox from ``official.violations`` and, when
    the caller supplies a rule-prefix to (layer, datatype) map, that checked
    layer. Without the map the layer stays unknown; inspect still needs the
    bbox to return a violation's neighbourhood.  A degenerate (zero width or
    height) edge bbox has no rectangle, so its bounds stay unknown rather
    than refusing the whole report.
    """
    ok = official.status == "OK"
    by_key = {(entry.rule, entry.key): entry for entry in official.violations}

    def marker(rule: str, key: str, multiplicity: int) -> _Marker:
        entry = by_key.get((rule, key))
        bounds = None
        if (entry is not None and entry.bbox is not None
                and entry.bbox[0] < entry.bbox[2] and entry.bbox[1] < entry.bbox[3]):
            bounds = Rect(entry.bbox[0], entry.bbox[1], entry.bbox[2], entry.bbox[3])
        layer: int | None = None
        datatype: int | None = None
        if layers is not None:
            found = layers.get(rule.split(".", 1)[0])
            if found is not None:
                layer, datatype = found
        return _Marker(rule, key, multiplicity, bounds, layer, datatype)

    return _Report(
        status="VERIFIED" if ok else official.status,
        reason="" if ok else official.reason,
        verification_id=verification_id,
        report_sha256=official.raw_sha256,
        markers=tuple(marker(rule, key, mult) for rule, key, mult in official.positions)
        if ok
        else None,
    )


def block_objects(
    index: ScriptIndex, locked: frozenset[tuple[int, int]]
) -> dict[str, ObjectView]:
    """The top-cell rectangles of a block as the ObjectViews the loop edits.

    Only the top cell's own rectangles are taken: the R04/R05 tools measure
    rectangles, and a rectangle projection keeps its place and size. Shapes
    inside placed cells and non-rectangular polygons are not objects here.
    """
    objects: dict[str, ObjectView] = {}
    for projection in project_shapes(index):
        if projection.cell != index.top_cell:
            continue
        xs = [x for x, _ in projection.vertices]
        ys = [y for _, y in projection.vertices]
        if len(projection.vertices) != 4 or len(set(xs)) != 2 or len(set(ys)) != 2:
            raise ValueError(
                f"top-cell polygon {projection.polygon} is not a rectangle"
            )
        if projection.polygon in objects:
            raise ValueError(f"duplicate top-cell polygon {projection.polygon}")
        editable = (
            projection.datatype == 0
            and projection.layer in BLOCK_METAL_LAYERS
            and (projection.layer, projection.datatype) not in locked
        )
        objects[projection.polygon] = ObjectView(
            object_id=projection.polygon,
            layer=projection.layer,
            datatype=projection.datatype,
            bounds=Rect(min(xs), min(ys), max(xs), max(ys)),
            editable=editable,
            protected=projection.datatype == 251,
        )
    return objects


@dataclass
class _ParentState:
    parent: Parent
    index: ScriptIndex
    script_text: str
    block_parent: BlockParent


@dataclass(frozen=True)
class BlockEvidence:
    """One attempted draft, including calls that stopped before D10."""

    draft_digest: str
    script_sha256: str | None
    gds_sha256: str | None
    integrity: bool
    sanity: SanityCheck | None
    sanity_problem: str
    routes: RouteCheck | None
    official: OfficialReport | None
    verification: Verification | None
    failures: tuple[str, ...]


@dataclass
class _Prepared:
    key: str = ""
    name: str = ""
    dx: int = 0
    authorized: bool = False
    integrity: bool = False
    settled: frozenset[Condition] = field(default_factory=frozenset)
    failures: list[str] = field(default_factory=list)
    script_path: Path | None = None
    gds_path: Path | None = None
    script_sha: str | None = None
    gds_sha: str | None = None
    official: OfficialReport | None = None
    report: InitialReport | None = None
    verification: Verification | None = None
    sanity: SanityCheck | None = None
    sanity_problem: str = ""
    routes: RouteCheck | None = None


def _sha(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


class BlockBackend:
    """The real Backend for Block5: R11's Tools plus R99's ``deliver``."""

    def __init__(
        self,
        *,
        assets: AssetSet,
        index: ScriptIndex,
        script_text: str,
        parser: ReportParser,
        opening: Opening,
        official_open: OfficialReport,
        catalog: tuple[str, ...],
        ledger: Ledger,
        charge: Charge,
        orig_gds: Path,
        orig_gds_sha: str,
        deck_sha: str,
        installs: Sequence[InstallCheck],
        policy: Policy,
        routes: RouteRequirement,
        runtime: BlockRuntime,
        work_root: Path,
        prefix: str = "verify",
        layers: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        problem = install_problem(installs)
        if problem:
            raise ValueError("the measured installation is not the frozen one: " + problem)
        self.assets = assets
        self.index = index
        self.script_text = script_text
        self.parser = parser
        self._opening = opening
        self.official_open = official_open
        self.catalog = catalog
        self.ledger = ledger
        self.charge = charge
        self.orig_gds = orig_gds
        self.orig_gds_sha = orig_gds_sha
        self.deck_sha = deck_sha
        self.installs = tuple(installs)
        self.policy = policy
        self.routes_requirement = routes
        self.runtime = runtime
        self.work_root = work_root
        self.layers = layers
        self._prefix = prefix
        original = BlockParent(
            digest=orig_gds_sha,
            gds_sha256=orig_gds_sha,
            script_sha256=assets.entries["layout_script"].sha256,
            verification_id=opening.report.verification_id,
            report=official_open,
        )
        self.opening_calls = 0
        self._prepared: dict[str, _Prepared] = {}
        self._gds_by_sha: dict[str, Path] = {}
        self._parents: dict[str, _ParentState] = {
            orig_gds_sha: _ParentState(
                parent=opening.parent,
                index=index,
                script_text=script_text,
                block_parent=original,
            )
        }

    def evidence(self) -> tuple[BlockEvidence, ...]:
        """Snapshot without triggering any further tool calls."""
        return tuple(
            BlockEvidence(
                item.key, item.script_sha, item.gds_sha, item.integrity,
                item.sanity, item.sanity_problem, item.routes, item.official,
                item.verification, tuple(item.failures),
            )
            for item in self._prepared.values()
        )

    # -- R11's Tools ----------------------------------------------------
    def opening(self) -> Opening:
        self.opening_calls += 1
        return self._opening

    def settles(self, candidate: Candidate) -> frozenset[Condition]:
        return self._prepare(candidate).settled

    def check(self, candidate: Candidate) -> Verification:
        """Standalone callers book their own check. R11 already holds its slot."""
        prepared = self._prepare(candidate)
        if prepared.verification is not None:
            return prepared.verification
        prepared.verification = self._formal(candidate, prepared, None)
        return prepared.verification

    def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
        key = draft_identity(candidate.draft)
        request = permit.request
        expected = replace(
            self.charge, resource="drc", purpose="formal", input_digest=key,
            event_id=request.event_id,
        )
        if request != expected or not permit.belongs_to(self.ledger):
            permit.cancel("foreign DRC request")
            raise ValueError("wrong ledger, task or draft in DRC request")
        prepared = self._prepared.get(key)
        if prepared is None or self._bound_parent(candidate) is None:
            permit.cancel("no prepared draft")
            raise ValueError("formal check before preparation")
        if prepared.verification is not None:
            permit.cancel("already checked")
            return prepared.verification
        result = self._formal(candidate, prepared, permit)
        prepared.verification = result
        return result

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        prepared = self._prepared.get(draft_identity(candidate.draft))
        if (
            prepared is None
            or self._bound_parent(candidate) is None
            or verification != prepared.verification
            or verification.status != "VERIFIED"
            or verification.hard_status != "PASSED"
            or verification.parent_digest != candidate.parent.digest
            or prepared.report is None
            or prepared.gds_path is None
            or prepared.gds_sha is None
            or prepared.official is None
            or prepared.script_path is None
            or prepared.script_sha is None
            or _sha(prepared.gds_path) != prepared.gds_sha
            or _sha(prepared.script_path) != prepared.script_sha
            or not verification.report_path
            or _sha(Path(verification.report_path)) != prepared.report.report_sha256
        ):
            raise RuntimeError("the candidate does not match its verification")
        report = prepared.report
        self._gds_by_sha[prepared.gds_sha] = prepared.gds_path
        parent = Parent(prepared.gds_sha, candidate.draft.objects)
        text = prepared.script_path.read_text()
        self._parents.setdefault(
            prepared.gds_sha,
            _ParentState(
                parent=parent,
                index=parse_script(text),
                script_text=text,
                block_parent=BlockParent(
                    digest=prepared.gds_sha,
                    gds_sha256=prepared.gds_sha,
                    script_sha256=prepared.script_sha,
                    verification_id=report.verification_id,
                    report=prepared.official,
                ),
            ),
        )
        return Opening(
            parent=parent,
            report=report,
            rules=self._opening.rules,
            bounds=None,
        )

    # -- R99's deliver --------------------------------------------------
    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        status: Delivery
        if parent.digest == self.orig_gds_sha:
            source, status = self.orig_gds, "ORIGINAL"
        else:
            known = self._gds_by_sha.get(parent.digest)
            if known is None:
                return Delivered(
                    status="INVALID",
                    digest="",
                    report_sha256=None,
                    reason="no image is known for this parent",
                )
            source, status = known, "DELIVERED"
        state = self._parents.get(parent.digest)
        data = source.read_bytes()
        if (
            state is None or state.parent != parent
            or report.verification_id != state.block_parent.verification_id
            or report.report_sha256 != state.block_parent.report.raw_sha256
            or sha256(data).hexdigest() != parent.digest
        ):
            return Delivered(
                status="INVALID", digest="", report_sha256=None,
                reason="the parent, report and image do not agree",
            )
        out.mkdir(parents=True, exist_ok=True)
        target = out / "final.gds"
        target.write_bytes(data)
        return Delivered(
            status=status,
            digest=_sha(target),
            report_sha256=report.report_sha256,
            reason="",
        )

    # -- preparation: authorized edit, render, read-back, booked sanity, routes
    def _bound_parent(self, candidate: Candidate) -> _ParentState | None:
        state = self._parents.get(candidate.draft.parent_digest)
        return state if state is not None and state.parent == candidate.parent else None

    def _prepare(self, candidate: Candidate) -> _Prepared:
        key = draft_identity(candidate.draft)
        state = self._bound_parent(candidate)
        if state is None:
            return _Prepared(key=key, failures=["unknown or mismatched parent"])
        if key in self._prepared:
            return self._prepared[key]
        prepared = _Prepared(key=key)
        self._prepared[key] = prepared
        if self.ledger.balance("sanity").remaining <= 0:
            prepared.failures.append("no sanity budget before render")
            return prepared
        if self.ledger.balance("drc").remaining <= 0 or self.ledger.remaining_seconds <= 0:
            prepared.failures.append("no formal budget before render")
            return prepared
        parent_objects = state.parent.objects
        draft_objects = candidate.draft.objects
        changed = [
            name
            for name in sorted(parent_objects)
            if draft_objects.get(name) != parent_objects[name]
        ]
        added = sorted(set(draft_objects) - set(parent_objects))
        removed = sorted(set(parent_objects) - set(draft_objects))
        if added or removed or len(changed) != 1:
            prepared.failures.append(
                f"changed={changed} added={added} removed={removed}"
            )
            return prepared
        name = changed[0]
        old, new = parent_objects[name], draft_objects[name]
        dx = new.bounds.x0 - old.bounds.x0
        prepared.name, prepared.dx = name, dx
        prepared.authorized = (
            may_edit(old)
            and replace(old, bounds=new.bounds) == new
            and (new.bounds.x1 - new.bounds.x0) == (old.bounds.x1 - old.bounds.x0)
            and (new.bounds.y0, new.bounds.y1) == (old.bounds.y0, old.bounds.y1)
            and dx != 0
        )
        if not prepared.authorized:
            prepared.failures.append("the edit is not an authorized horizontal move")
            return prepared
        try:
            self._materialize(candidate, prepared, old, state)
        except Exception as exc:
            prepared.failures.append(f"{type(exc).__name__}: {exc}")
        return prepared

    def _materialize(
        self,
        candidate: Candidate,
        prepared: _Prepared,
        old: ObjectView,
        state: _ParentState,
    ) -> None:
        index = state.index
        top = index.cells.get(index.top_cell or "")
        if top is None:
            prepared.failures.append("no top cell in the script")
            return
        poly = next((one for one in top.polygons if one.name == prepared.name), None)
        if poly is None:
            prepared.failures.append("no such polygon in the top cell")
            return
        xs = [x for x, _ in poly.points]
        ys = [y for _, y in poly.points]
        if (min(xs), min(ys), max(xs), max(ys)) != (
            old.bounds.x0,
            old.bounds.y0,
            old.bounds.x1,
            old.bounds.y1,
        ):
            prepared.failures.append("the polygon does not match its object view")
            return
        points = [(x + prepared.dx, y) for x, y in poly.points]
        expression = (
            "pya.Polygon(["
            + ", ".join(f"pya.Point({px}, {py})" for px, py in points)
            + "])"
        )
        write_span = index.write_span
        if write_span is None:
            prepared.failures.append("the script has no write statement")
            return
        workdir = self.work_root / _draft_tag(
            candidate.draft.parent_digest, candidate.draft.revision
        )
        if workdir.exists():
            prepared.failures.append("candidate directory exists")
            return
        workdir.mkdir(parents=True)
        script_path = workdir / "layout.py"
        gds_path = workdir / "layout.gds"
        spans = [
            (poly.expr_span.start, poly.expr_span.end, expression),
            (
                write_span.start,
                write_span.end,
                f"layout.write({json.dumps(str(gds_path))})",
            ),
        ]
        text = state.script_text
        for start, end, value in sorted(spans, reverse=True):
            text = text[:start] + value + text[end:]
        script_path.write_text(text)
        prepared.script_path = script_path
        prepared.script_sha = _sha(script_path)
        rc, _log = self.runtime.render(script_path, gds_path)
        if rc != 0 or not gds_path.is_file():
            prepared.failures.append(f"render failed: exit {rc}")
            return
        prepared.gds_path = gds_path
        prepared.gds_sha = _sha(gds_path)
        readback_ok = self._top_boxes(gds_path, index) == Counter(
            (
                shape.layer,
                shape.datatype,
                shape.bounds.x0,
                shape.bounds.y0,
                shape.bounds.x1,
                shape.bounds.y1,
            )
            for shape in candidate.draft.objects.values()
        )
        if not readback_ok:
            prepared.failures.append("the rendered GDS does not match the draft")
            return
        outcome = booked_sanity(
            self.ledger,
            self.charge,
            event_id=_sanity_id(
                self.charge, candidate.draft.parent_digest, candidate.draft.revision
            ),
            input_digest=prepared.gds_sha,
            call=lambda start: run_sanity(
                self.assets,
                SanityCandidate(script_path, gds_path),
                workdir / "sanity",
                run=lambda command: start(
                    lambda timeout: self.runtime.start_sanity(command, timeout)
                ),
            ),
            ready=lambda: ""
            if script_path.is_file() and gds_path.is_file()
            else "missing candidate inputs",
        )
        prepared.sanity = outcome.check
        prepared.sanity_problem = outcome.problem
        prepared.integrity = True
        prepared.settled = frozenset({"authorization", "integrity"})
        if outcome.check is None or outcome.check.status != "PASSED" or outcome.problem:
            return
        prepared.settled |= {"protection"}
        candidate_index = parse_script(script_path.read_text())
        if self.ledger.remaining_seconds <= 0:
            prepared.failures.append("no time for route comparison")
            return
        routes = route_check(index, candidate_index, self.routes_requirement)
        prepared.routes = routes
        if routes.commit_allowed:
            prepared.settled |= {"connectivity"}

    @staticmethod
    def _top_boxes(gds_path: Path, index: ScriptIndex) -> Counter[tuple[int, int, int, int, int, int]]:
        import klayout.db as db

        layout = db.Layout()
        layout.read(str(gds_path))
        top = layout.top_cell()
        if top.name != index.top_cell or layout.dbu != index.dbu:
            raise ValueError("the GDS top cell or DBU differs from the script")
        boxes: Counter[tuple[int, int, int, int, int, int]] = Counter()
        for li in layout.layer_indexes():
            info = layout.get_info(li)
            for shape in top.shapes(li).each():
                if shape.is_box():
                    box = shape.box
                    boxes[
                        (
                            info.layer,
                            info.datatype,
                            box.left,
                            box.bottom,
                            box.right,
                            box.top,
                        )
                    ] += 1
        return boxes

    # -- the formal check: through D10's verify_block, never hand-built ---
    def _formal(
        self, candidate: Candidate, prepared: _Prepared, permit: Permit | None
    ) -> Verification:
        revision = candidate.draft.revision
        state = self._bound_parent(candidate)
        parent_facts = None if state is None else tuple(
            MarkerFact(*position) for position in state.block_parent.report.positions
        )

        def unverified(reason: str) -> Verification:
            if permit is not None:
                permit.cancel(reason)
            return Verification(
                status="UNVERIFIED",
                reason=reason,
                parent_digest=candidate.parent.digest,
                revision=revision,
                candidate_facts=None,
                parent_facts=parent_facts,
            )

        if state is None:
            return unverified(f"unknown parent: {candidate.parent.digest}")
        if (
            prepared.script_path is None
            or prepared.gds_path is None
            or not prepared.integrity
        ):
            return unverified(
                "the candidate was not materialized: " + "; ".join(prepared.failures)
            )
        sanity = prepared.sanity
        if sanity is None:
            return unverified(f"missing sanity accounting: {prepared.sanity_problem}")
        routes = prepared.routes
        if routes is None:
            return unverified("missing route evidence")
        if not routes.commit_allowed or sanity.status != "PASSED":
            return unverified(sanity.reason or routes.reason or "missing hard checks")
        workdir = prepared.script_path.parent
        if permit is None:
            request = replace(
                self.charge, resource="drc", purpose="formal",
                event_id=(
                    f"{self.charge.event_id}."
                    f"{_draft_tag(candidate.parent.digest, revision)}.drc"
                ),
                input_digest=draft_identity(candidate.draft),
            )
            try:
                permit = reserve(self.ledger, request)
            except BudgetExhausted as exc:
                return unverified(str(exc))
        report_path = run_drc(self.runtime, permit, prepared.gds_path, workdir / "drc")
        official = normalize_block(
            report_path, prepared.script_path, self.assets.case, self.parser
        )
        prepared.official = official
        if official.status != "OK":
            return Verification(
                status="UNVERIFIED" if official.status == "UNVERIFIED" else "INVALID",
                reason=f"official normalization failed: {official.reason}",
                parent_digest=candidate.parent.digest,
                revision=revision,
                candidate_facts=None,
                parent_facts=parent_facts,
            )
        assert prepared.gds_sha is not None and prepared.script_sha is not None
        verification_id = (
            f"{self._prefix}-check-{prepared.gds_sha[:12]}-"
            f"{_draft_tag(candidate.draft.parent_digest, revision)}"
        )
        prepared.report = initial_report(official, verification_id, self.layers)
        block_candidate = BlockCandidate(
            status="LOCKED",
            reason="",
            parent_digest=candidate.parent.digest,
            revision=revision,
            script_path=str(prepared.script_path),
            script_sha256=prepared.script_sha,
            gds_path=str(prepared.gds_path),
            gds_sha256=prepared.gds_sha,
            differences=(),
            readback=None,
        )
        context = BlockContext(
            assets=self.assets,
            installs=self.installs,
            drc=BlockDrcEvidence(
                verification_id=verification_id,
                status="VERIFIED",
                gds_sha256=prepared.gds_sha,
                deck_sha256=self.deck_sha,
                report_path=str(report_path),
                report_sha256=_sha(report_path),
            ),
            official=official,
            sanity=sanity,
            routes=routes,
            policy=self.policy,
            catalog=self.catalog,
            ledger=self.ledger,
            extraction=self.routes_requirement.extraction(),
        )
        return formal_verification(state.block_parent, block_candidate, context, self.charge)
