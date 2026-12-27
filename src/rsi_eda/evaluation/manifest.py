"""Immutable experiment records and a separately administered expectation store."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize
from uuid import uuid4

from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.block.baseline import FallbackMode
from rsi_eda.tools.preview import Limits as PreviewLimits
from rsi_eda.evaluation.pair_plan import PairPlan, plan_pairs


@dataclass(frozen=True)
class Input:
    block: str
    bundle: str
    gds: str
    script: str
    report: str
    top: str
    rendered_gds: str
    calibration_id: str
    fallback: FallbackMode = "script_reexport"

    @property
    def baseline(self) -> str:
        return self.gds if self.fallback == "original_bytes" else self.rendered_gds


@dataclass(frozen=True)
class Physical:
    klayout: str
    image: str
    deck: str
    dbu_pm: int
    layers: str
    permissions: str
    parser: str
    sanity: str
    scorer: str
    dependencies: str


@dataclass(frozen=True)
class Memory:
    snapshot: str
    commit: str
    source_digest: str
    view_id: str
    view_digest: str
    visible_digest: str
    kind: str
    revisions: tuple[tuple[str, int], ...] = ()
    read_only: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepairLimits:
    program: ProgramLimits
    view: PreviewLimits
    reach_dbu: int
    step_dbu: int
    edits: bool


@dataclass(frozen=True)
class Profile:
    inputs: tuple[Input, ...]
    physical: Physical
    memory: tuple[Memory, Memory]
    adapters: tuple[str, str]
    route: str
    effort: str
    prompt: str
    history: str
    tools: str
    protections: str
    connections: str
    marker_key: str
    timeout: int
    retries: int
    primary: str
    limits: RepairLimits
    actor_frozen: str
    actor_rules: str
    direction: str = "right-left"
    aggregate: str = "block_mean"
    timing: str = "load_to_meta"
    invalid: str = "retain"
    concurrency: int = 1
    feedback_allowed: bool = False


@dataclass(frozen=True)
class Registry:
    pins: Path
    archive: Path
    diagnostics: Path | None = None
    protected: tuple[Path, ...] = ()


@dataclass(frozen=True)
class ManifestRef:
    key: str
    digest: str
    locations: str

    def pin(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()


def checked_path(path: Path) -> Path:
    """Use canonical absolute paths throughout, including not-yet-created leaves."""
    try:
        resolved = path.resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError("cannot resolve registered path") from exc
    if not path.is_absolute() or path.is_symlink() or resolved != path:
        raise ValueError("noncanonical or aliased path")
    return path


def check_locations(outputs: tuple[Path, ...], protected: tuple[Path, ...]) -> None:
    """Disallow nesting in either direction, including aliases on macOS."""
    paths = [Path(normalize("NFD", str(checked_path(p))).casefold()) for p in outputs + protected]
    for i, root in enumerate(paths[:len(outputs)]):
        for other in paths[i + 1:]:
            if root.is_relative_to(other) or other.is_relative_to(root):
                raise ValueError("overlapping output or protected path")


def _check_structure(p: Profile) -> None:
    # Lists and dictionaries may encode identically to the registered frozen
    # records. Check the live types before inspecting any caller-supplied path.
    if (type(p) is not Profile or type(p.physical) is not Physical
            or type(p.limits) is not RepairLimits or type(p.limits.program) is not ProgramLimits
            or type(p.limits.view) is not PreviewLimits):
        raise ValueError("typed physical and repair settings required")
    groups = (p.inputs, p.adapters, p.memory, p.limits.view.further)
    if any(type(group) is not tuple for group in groups):
        raise ValueError("immutable manifest entries required")
    if (any(type(item) is not Input for item in p.inputs)
            or any(type(mem) is not Memory for mem in p.memory)):
        raise ValueError("typed input and memory records required")
    if any(type(mem.read_only) is not tuple or type(mem.revisions) is not tuple
           or any(type(entry) is not tuple for entry in mem.revisions) for mem in p.memory):
        raise ValueError("immutable manifest entries required")
    try:
        hash(p)
    except TypeError as exc:
        raise ValueError("immutable fields required") from exc


def _locations(registry: Registry, profile: Profile) -> str:
    _check_structure(profile)
    if type(registry.protected) is not tuple:
        raise ValueError("immutable protected paths required")
    outputs: tuple[Path, ...] = (registry.archive, registry.pins)
    if registry.diagnostics is not None:
        outputs += (registry.diagnostics,)
    memories = tuple(tuple(Path(name) for name in m.read_only) for m in profile.memory)
    protected = registry.protected + tuple(path for group in memories for path in group)
    check_locations(outputs, protected)
    if any(not p.exists() for p in protected):
        raise ValueError("missing protected path")
    roots = [list(map(str, group)) for group in (outputs, registry.protected, *memories)]
    return sha256(json.dumps(roots, separators=(",", ":")).encode()).hexdigest()


def _bytes(plan: PairPlan, profile: Profile, locations: str) -> bytes:
    public = asdict(plan)
    audit = json.dumps(public.pop("split"), sort_keys=True, allow_nan=False).encode()
    public["split_sha256"] = sha256(audit).hexdigest()
    public["unseen"] = plan.split.unseen
    config = asdict(profile)
    for memory in config["memory"]:
        del memory["read_only"]
    record = {"version": 2, "locations": locations, "plan": public, "profile": config,
              "denominator": plan.denominator}
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def create_record(path: Path, content: bytes) -> Path:
    """Create once, without following a directory swapped for a symlink."""
    checked_path(path)
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, directory)
    try:
        for name in path.parts[1:-1]:
            try:
                child = os.open(name, directory, dir_fd=parent)
            except FileNotFoundError:
                os.mkdir(name, mode=0o700, dir_fd=parent)
                child = os.open(name, directory, dir_fd=parent)
            os.close(parent)
            parent = child
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(path.name, flags, 0o600, dir_fd=parent), "wb") as stream:
            stream.write(content)
    finally:
        os.close(parent)
    return path


@dataclass(frozen=True)
class FrozenPlan:
    ref: ManifestRef
    registry: Registry
    plan: PairPlan
    profile: Profile

    def check_registration(self) -> None:
        ref, registry, actual = self.ref, self.registry, self.profile
        if not re.fullmatch("[0-9a-f]{32}", ref.key):
            raise ValueError("invalid manifest key")
        if _locations(registry, actual) != ref.locations:
            raise ValueError("unregistered manifest path")
        if checked_path(registry.pins / ref.key).read_bytes() != ref.pin():
            raise ValueError("independent registration mismatch")

    def audit(self) -> None:
        """Compare sealed inputs without appending an invalid-run record."""
        self.check_registration()
        ref, registry, plan, actual = self.ref, self.registry, self.plan, self.profile
        root = registry.archive / ref.key
        blob = checked_path(root / "manifest.json").read_bytes()
        if sha256(blob).hexdigest() != ref.digest:
            raise ValueError("manifest mismatch")
        _validate(plan, actual)
        if blob != _bytes(plan, actual, ref.locations):
            raise ValueError("observed dependencies differ from registration")

    def verify(self) -> None:
        resolve_manifest(self.ref, self.registry, self.plan, self.profile)

    def append(self, name: str, content: bytes) -> Path:
        self.verify()
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("bad result identity")
        return create_record(self.registry.archive / self.ref.key / "results" / name, content)


def _validate(plan: PairPlan, p: Profile) -> None:
    if plan_pairs(plan.experiment, plan.split, plan.arms, plan.allocation,
                  plan.allocation.policy.repeats, plan.order) != plan:
        raise ValueError("plan changed")
    if (p.feedback_allowed is not False or p.invalid != "retain"
            or p.direction != "right-left"
            or p.aggregate != "block_mean" or p.timing != "load_to_meta"
            or type(p.concurrency) is not int or p.concurrency != 1
            or type(p.limits.edits) is not bool
            or type(p.limits.step_dbu) is not int or p.limits.step_dbu < 1
            or type(p.limits.reach_dbu) is not int or p.limits.reach_dbu < 0
            or len(p.adapters) != 2 or len(p.memory) != 2
            or any(type(n) is not int or n < 0 for n in (p.retries, p.timeout))
            or type(p.physical.dbu_pm) is not int or p.physical.dbu_pm <= 0):
        raise ValueError("unsupported policy")
    expected = tuple((b.name, b.material.input_digest)
                     for b in plan.split.materials if b.split == "evaluation")
    if tuple((i.block, i.bundle) for i in p.inputs) != expected:
        raise ValueError("input mismatch")
    env = p.physical
    digests = [env.image, env.deck, env.layers, env.permissions, env.parser, env.sanity,
               env.scorer, env.dependencies, p.prompt, p.history, p.tools, p.protections,
               p.connections, p.actor_frozen, p.actor_rules]
    for item in p.inputs:
        if item.fallback not in ("script_reexport", "original_bytes"):
            raise ValueError("unknown baseline policy")
        digests.extend((item.bundle, item.gds, item.script, item.report, item.rendered_gds))
    for mem, share in zip(p.memory, plan.allocation.shares):
        if share.source.prefix:
            digests.append(share.source.prefix)
        digests.extend((mem.source_digest, mem.view_digest, mem.visible_digest))
        kinds = ("text", "empty")
        if (mem.kind not in kinds or (mem.kind != "text" and mem.revisions)
                or (share.source.empty and mem.kind == "text")
                or any(type(name) is not str or not name or type(n) is not int or n <= 0
                       for name, n in mem.revisions)
                or len({name for name, _ in mem.revisions}) != len(mem.revisions)):
            raise ValueError("invalid memory entry")
    if p.adapters[0] != p.adapters[1]:
        raise ValueError("adapter conflict")
    if not all(re.fullmatch("[a-f0-9]{64}", d) for d in digests):
        raise ValueError("missing or malformed digest")
    # Configuration fields are logical identifiers, never command lines or URLs.
    identifiers = [*p.adapters, env.klayout, p.primary, p.effort, p.route, p.marker_key,
                   plan.order.benchmark, plan.order.service]
    for item in p.inputs:
        identifiers.extend((item.block, item.top, item.calibration_id))
    for arm, mem in zip(plan.arms, p.memory):
        identifiers.extend(name for name, _ in mem.revisions)
        identifiers.extend((arm.actor, arm.backend, arm.policy, arm.retrieval, mem.view_id,
                            mem.commit, mem.snapshot))
    if any(type(v) is not str or v.casefold() in (".", "..", "tbd", "todo", "placeholder", "unresolved")
           or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", v)
           or v.lower().startswith(("sk-", "bearer", "secret-")) for v in identifiers):
        raise ValueError("invalid logical identifier")
    if re.search(rb"[<>]|\$[{]|(?:token|password|api[_-]?key)[:=]", _bytes(plan, p, ""), re.I):
        raise ValueError("unresolved or secret configuration")


def freeze_manifest(plan: PairPlan, profile: Profile, registry: Registry) -> ManifestRef:
    locations = _locations(registry, profile)
    _validate(plan, profile)
    blob = _bytes(plan, profile, locations)
    ref = ManifestRef(uuid4().hex, sha256(blob).hexdigest(), locations)
    create_record(registry.archive / ref.key / "manifest.json", blob)
    _locations(registry, profile)
    create_record(registry.pins / ref.key, ref.pin())
    return ref


def resolve_manifest(ref: ManifestRef, registry: Registry, plan: PairPlan,
                     actual: Profile, *, record_invalid: bool = False) -> FrozenPlan:
    if not re.fullmatch("[0-9a-f]{32}", ref.key):
        raise ValueError("invalid manifest key")
    try:
        frozen = FrozenPlan(ref, registry, plan, actual)
        frozen.audit()
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if record_invalid is True and registry.diagnostics is not None:
            try:
                frozen.check_registration()
            except (OSError, ValueError, TypeError, AttributeError):
                # An unverified registry cannot authorize even a diagnostic write.
                pass
            else:
                create_record(registry.diagnostics / ref.key / uuid4().hex, reason.encode())
        raise ValueError(f"invalid manifest: {reason}") from exc
    return frozen
