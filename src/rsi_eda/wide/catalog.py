"""Declarative Wide registrations. Runtime supplies the independent allowlists."""
import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256

from rsi_eda.synthetic.pair import Budget, Grant, Grid


@dataclass(frozen=True, slots=True)
class Domain:
    name: str
    lo: int
    hi: int


@dataclass(frozen=True, slots=True)
class Reference:
    digest: str
    actions: tuple[Grant, ...]


@dataclass(frozen=True, slots=True)
class Template:
    name: str
    version: str
    kind: str
    complexity: str
    solvability: str
    roles: tuple[str, ...]
    domains: tuple[Domain, ...]
    actions: tuple[Grant, ...]
    grid: Grid
    limits: Budget
    reference: Reference | None = None


@dataclass(frozen=True, slots=True)
class Provenance:
    source: str
    family_id: str
    material_digest: str
    origin: str
    license_id: str


@dataclass(frozen=True, slots=True)
class Permissions:
    development: tuple[Provenance, ...]
    grants: tuple[Grant, ...]
    limits: Budget


@dataclass(frozen=True, slots=True)
class TemplateRef:
    spec: Template
    source: Provenance
    digest: str

    @property
    def reference_pending(self) -> bool:
        return self.spec.reference is not None


def _name(value: str) -> None:
    if type(value) is not str or not re.fullmatch(r"[\w-]+", value):
        raise ValueError("expected a registered identifier")


def _digest(value: str) -> None:
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid digest")


def _validate_grants(actions: tuple[Grant, ...], roles: tuple[str, ...], permissions: Permissions) -> None:
    for action in actions:
        if type(action) is not Grant or action not in permissions.grants:
            raise ValueError("not a backend grant")
        for name in (action.owner, action.definition, action.action):
            _name(name)
        if any(type(x) is not int or x < 0 for x in (action.layer, action.datatype)):
            raise ValueError("invalid layer")
        if (type(action.placements) is not tuple or not action.placements
                or not set(action.placements).issubset(roles)
                or len(set(action.placements)) != len(action.placements)):
            raise ValueError("unbound placement")


def _validate_actions(spec: Template, permissions: Permissions) -> None:
    _validate_grants(spec.actions, spec.roles, permissions)
    ref = spec.reference
    if spec.solvability == "solvable":
        if (type(ref) is not Reference or type(ref.actions) is not tuple
                or ref.actions != spec.actions):
            raise ValueError("same-permission reference required")
        _digest(ref.digest)
        try:
            _validate_grants(ref.actions, spec.roles, permissions)
        except ValueError as error:
            raise ValueError("invalid reference grant") from error
    elif spec.solvability != "open" or ref is not None:
        raise ValueError("unexpected solvability or reference")


def register_template(spec: Template, provenance: Provenance, permissions: Permissions) -> TemplateRef:
    if (type(provenance) is not Provenance or provenance.origin != "development"
            or provenance not in permissions.development):
        raise ValueError("development source not authorized")
    for name in (provenance.source, provenance.family_id, provenance.license_id):
        _name(name)
    _digest(provenance.material_digest)
    if type(spec) is not Template or type(spec.grid) is not Grid or type(spec.limits) is not Budget:
        raise ValueError("invalid template")
    for name in (spec.name, spec.version, spec.complexity):
        _name(name)
    if spec.kind not in ("mechanism", "transfer"):
        raise ValueError("unknown template kind")
    spec.grid.validate()
    if any(type(xs) is not tuple or not xs for xs in (spec.roles, spec.domains, spec.actions)):
        raise ValueError("expected nonempty frozen declarations")
    for role in spec.roles:
        _name(role)
    for domain in spec.domains:
        if type(domain) is not Domain or type(domain.lo) is not int or type(domain.hi) is not int:
            raise ValueError("integer domain required")
        _name(domain.name)
        if domain.lo > domain.hi:
            raise ValueError("inverted domain")
    _validate_actions(spec, permissions)
    if (len(set(spec.roles)) != len(spec.roles)
            or len({d.name for d in spec.domains}) != len(spec.domains)
            or len(set(spec.actions)) != len(spec.actions)):
        raise ValueError("duplicate declaration")
    limits = asdict(permissions.limits)
    for key, value in asdict(spec.limits).items():
        if type(value) is not int or not 0 < value <= limits[key]:
            raise ValueError("resource cap")
    data = json.dumps([asdict(spec), asdict(provenance)], sort_keys=True, separators=(",", ":"))
    return TemplateRef(spec, provenance, sha256(data.encode()).hexdigest())
