"""Source and geometric isolation, evaluated before an expensive G1 check."""
import re
from collections import deque
from dataclasses import dataclass, field

from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.signature import Point, Scene, SceneKey, scene_signature


@dataclass(frozen=True)
class Material:
    source: Provenance
    scene: Scene
    input_digest: str
    generation_cost: int


@dataclass(frozen=True)
class Use:
    purpose: str
    split: str
    input_digest: str
    original_digest: str


@dataclass(frozen=True)
class Placement:
    sample: Material
    key: SceneKey
    split: str
    purpose: str
    family_id: str
    allowed: bool
    independent: bool
    reason: str
    charge_id: int


@dataclass
class Registry:
    grid: GridPolicy
    version: str
    near_dbu: int
    sources: tuple[Provenance, ...]
    contacts: tuple[str, ...] = ()
    uses: tuple[Use, ...] = ()
    history: list[Placement] = field(default_factory=list, init=False)

    @property
    def independent_count(self) -> int:
        return sum(row.independent for row in self.history)


def _perfect(edges: list[list[int]]) -> bool:
    """Find an augmenting path for each left vertex, without relying on order."""
    owner: dict[int, int] = {}
    mate: dict[int, int] = {}
    for start in range(len(edges)):
        queue = deque([start])
        parent: dict[int, int] = {}
        free: int | None = None
        while queue and free is None:
            left = queue.popleft()
            for right in edges[left]:
                if right in parent:
                    continue
                parent[right] = left
                if right in owner:
                    queue.append(owner[right])
                    continue
                free = right
                break
        if free is None:
            return False
        # Flip the discovered path back to the unmatched start.
        while free is not None:
            node = parent[free]
            owner[free] = node
            previous = mate.get(node)
            mate[node] = free
            free = previous
    return True


Cloud = tuple[int, int, set[Point]]


def _geometry(scene: Scene) -> list[Cloud]:
    """Family screening ignores labels and order, unlike an exact scene key."""
    x = min(u for f in scene.features for u, _ in f.points)
    y = min(v for f in scene.features for _, v in f.points)
    return [(f.layer, f.datatype, {(u - x, v - y) for u, v in f.points}) for f in scene.features]


def _near(left: Scene, right: Scene, tolerance: int) -> bool:
    if left.dbu_pm != right.dbu_pm or len(left.features) != len(right.features):
        return False

    def compatible(a: Cloud, b: Cloud) -> bool:
        if a[:2] != b[:2] or len(a[2]) != len(b[2]):
            return False
        return _perfect([
            [j for j, (u, v) in enumerate(b[2]) if max(abs(x-u), abs(y-v)) <= tolerance]
            for x, y in a[2]
        ])

    candidates = _geometry(right)
    return _perfect([
        [j for j, b in enumerate(candidates) if compatible(a, b)] for a in _geometry(left)
    ])


def place_family(sample: Material, split: str, purpose: str, registry: Registry) -> Placement:
    if any(type(x) is not int or x < 0 for x in (sample.generation_cost, registry.near_dbu)):
        raise ValueError("invalid generation cost or near-duplicate tolerance")
    source = sample.source
    key = scene_signature(sample.scene, registry.grid, registry.version)
    related = [
        row for row in registry.history if row.allowed and (
            source.family_id in (row.family_id, row.sample.source.family_id)
            or source.material_digest == row.sample.source.material_digest
            or key == row.key or _near(sample.scene, row.sample.scene, registry.near_dbu)
        )
    ]
    family = related[0].family_id if related else source.family_id

    def record(reason: str, allow: bool = False) -> Placement:
        row = Placement(sample, key, split, purpose, family, allow,
                        allow and not related, reason, len(registry.history) + 1)
        registry.history.append(row)
        return row

    if (split not in ("development", "acceptance", "evaluation")
            or source.origin != split or source not in registry.sources
            or not all((source.source, source.family_id, source.license_id))
            or not all(re.fullmatch("[0-9a-f]{64}", d)
                       for d in (sample.input_digest, source.material_digest))):
        return record("unapproved_source")
    if split != "development" and any(
        old.source in registry.contacts and (
            source.source == old.source or source.family_id == old.family_id
            or source.material_digest == old.material_digest
        ) for old in registry.sources
    ):
        return record("development_contact")
    for conflict in related:
        if conflict.split != split:
            family = conflict.family_id
            return record("split_conflict")
    if len({row.family_id for row in related}) > 1:
        return record("ambiguous_family")
    if any(row.allowed and row.split != split and row.sample.source.source == source.source
           for row in registry.history):
        return record("source_conflict")
    matching = [row for row in registry.history if row.allowed
                and row.sample.input_digest == sample.input_digest]
    if any(row.key != key or row.sample.source != source for row in matching):
        return record("changed_input")
    duplicate = any(row.key == key for row in related)
    if purpose == "new":
        if duplicate:
            return record("duplicate")
        return record("family_match" if related else "new_family", True)
    if purpose in ("replay", "prefix", "ablation") and matching:
        if Use(purpose, split, sample.input_digest, sample.input_digest) in registry.uses:
            return record("registered_reuse", True)
    if purpose == "pair" and not duplicate and any(
        Use("pair", split, sample.input_digest, row.sample.input_digest) in registry.uses
        for row in related
    ):
        return record("paired_difference", True)
    return record("unregistered_use")
