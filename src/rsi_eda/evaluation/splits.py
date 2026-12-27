"""Independent review of frozen W04 material allocations and contact logs."""
from dataclasses import dataclass, replace

from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.partition import Material, Placement, Registry, Use, place_family


@dataclass(frozen=True)
class Block:
    name: str
    split: str
    material: Material


@dataclass(frozen=True)
class Exposure:
    block: str
    kind: str
    reference: str


@dataclass(frozen=True)
class SplitAudit:
    materials: tuple[Block, ...]
    exposures: tuple[Exposure, ...]
    unseen: tuple[str, ...]
    conflicts: tuple[tuple[str, str], ...]
    grid: GridPolicy
    registry_version: str
    near_dbu: int
    contacts: tuple[str, ...]
    sources: tuple[Provenance, ...]
    prior: tuple[Placement, ...]
    uses: tuple[Use, ...] = ()

    def verify(self) -> None:
        """Replay the audit from its frozen inputs, not a mutable W04 registry."""
        registry = Registry(self.grid, self.registry_version, self.near_dbu,
                            self.sources, self.contacts, self.uses)
        registry.history.extend(self.prior)
        if audit_splits(self.materials, registry, self.exposures) != self:
            raise ValueError("split audit changed")

    @property
    def allowed(self) -> bool:
        return not self.conflicts


def _replay(families: Registry, prior: tuple[Placement, ...]) -> Registry:
    """Recompute historical assignments under the frozen grid and tolerance."""
    replay = replace(families, contacts=())
    for row in prior:
        # Current contacts may have been logged after a placement. A recorded
        # contact refusal still applies even if its source was later unlisted.
        replay.contacts = (row.sample.source.source,) if row.reason == "development_contact" else ()
        rebuilt = place_family(row.sample, row.split, row.purpose, replay)
        if rebuilt != row:
            raise ValueError("family history differs under frozen policy")
    replay.contacts = ()
    return replay


def _source_groups(sources: tuple[Provenance, ...]) -> dict[Provenance, int]:
    """Include unallocated aliases when linking source, family and content IDs."""
    links: dict[tuple[int, str], set[Provenance]] = {}
    for source in sources:
        for field, value in enumerate((source.source, source.family_id, source.material_digest)):
            if value:
                links.setdefault((field, value), set()).add(source)
    groups: dict[Provenance, int] = {}
    for number, root in enumerate(sources):
        pending = {root}
        while pending:
            source = pending.pop()
            if source in groups:
                continue
            groups[source] = number
            for field, value in enumerate((source.source, source.family_id, source.material_digest)):
                pending.update(links.pop((field, value), set()))
    return groups


def audit_splits(materials: tuple[Block, ...], families: Registry,
                 exposures: tuple[Exposure, ...]) -> SplitAudit:
    names = {b.name for b in materials}
    if len(names) != len(materials) or any(not n.strip() for n in names):
        raise ValueError("duplicate or empty block")
    seen: set[str] = set()
    for event in exposures:
        if event.block not in names or not event.reference.strip():
            raise ValueError("unbound contact")
        if event.kind == "preflight":
            if event.reference not in ("compliant", "noncompliant"):
                raise ValueError("preflight must disclose compliance only")
        elif event.kind in ("report", "patch", "debug"):
            seen.add(event.block)
        else:
            raise ValueError("unknown contact")
    # Replay the ordered family assignment as well as every pair. A rejected
    # placement disappears from W04 comparisons but must still disclose its links.
    conflicts: list[tuple[str, str]] = []
    prior = tuple(families.history)
    previous = tuple(Block(p.sample.source.source, p.split, p.sample) for p in prior)
    past = len(previous)
    blocks = (*previous, *materials)
    related = [set[int]() for _ in blocks]
    # Past refusals are evidence of contact, never permission to assign a family.
    cumulative = _replay(families, prior)
    exposed = {i for i, b in enumerate(materials, past) if b.name in seen}
    exposed.update(i for i, placement in enumerate(prior) if placement.reason == "development_contact")
    groups = _source_groups(families.sources)
    contacted = {groups[s] for s in families.sources if s.source in families.contacts}
    for i, item in enumerate(blocks):
        single = place_family(item.material, item.split, "new", replace(families))
        if not single.allowed and single.reason != "development_contact":
            raise ValueError(single.reason)
        group = groups[item.material.source]
        if group in contacted:
            exposed.add(i)
        assignment = (place_family(item.material, item.split, "new", cumulative)
                      if i >= past else None)
        for index, other in enumerate(blocks[:i]):
            probe = replace(families, contacts=())
            first = place_family(other.material, other.split, "new", probe)
            second = place_family(item.material, item.split, "new", probe)
            linked = group == groups[other.material.source]
            if not second.independent or linked:
                related[index].add(i)
                related[i].add(index)
            # Contact can spread through a refused placement, but a refusal
            # cannot create an allocation on either side of a conflict.
            if (index < past and not prior[index].allowed) or (i < past and not prior[i].allowed):
                continue
            if linked and item.split != other.split:
                conflicts.append((other.name, item.name))
                continue
            if assignment is None:
                continue  # Historical reuse has already been checked by _replay.
            replay = index < past and other.split == item.split and other.material == item.material
            ambiguous = assignment.reason == "ambiguous_family" and not second.independent
            if not replay and (ambiguous or not first.allowed or not second.allowed):
                conflicts.append((other.name, item.name))
    pending = list(exposed)
    while pending:
        for alias in related[pending.pop()] - exposed:
            pending.append(alias)
            exposed.add(alias)
    unseen = tuple(b.name for i, b in enumerate(materials, past) if b.split == "evaluation" and i not in exposed)
    return SplitAudit(
        materials=materials, exposures=exposures, unseen=unseen, conflicts=tuple(conflicts),
        grid=families.grid, registry_version=families.version, near_dbu=families.near_dbu,
        contacts=families.contacts, sources=families.sources, prior=prior, uses=families.uses,
    )
