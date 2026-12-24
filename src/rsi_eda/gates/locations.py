"""Compare marker multiplicities at normalized, rule-specific locations."""

from collections import Counter
from dataclasses import dataclass
from itertools import chain


@dataclass(frozen=True)
class Location:
    """A rule and its stable position key, already normalized by the caller."""

    rule: str
    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.rule, str) or not self.rule.strip():
            raise ValueError("a rule name is required")
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("a normalized position key is required")


@dataclass(frozen=True)
class RuleCounts:
    removed: int
    added: int
    retained: int


def _count_by_rule(locations: Counter[Location]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for location, count in locations.items():
        counts[location.rule] += count
    return counts


@dataclass(frozen=True)
class Delta:
    """Location multisets for the two differences and the intersection."""

    removed: Counter[Location]
    added: Counter[Location]
    retained: Counter[Location]

    @property
    def by_rule(self) -> dict[str, RuleCounts]:
        """Aggregate after matching so moves within a rule stay visible."""
        removed = _count_by_rule(self.removed)
        added = _count_by_rule(self.added)
        retained = _count_by_rule(self.retained)
        return {
            rule: RuleCounts(
                removed=removed[rule], added=added[rule], retained=retained[rule]
            )
            for rule in removed.keys() | added.keys() | retained.keys()
        }


def diff(parent: Counter[Location], candidate: Counter[Location]) -> Delta:
    """Compare two complete normalized reports without making a G2 decision."""
    for location, count in chain(parent.items(), candidate.items()):
        if not isinstance(location, Location):
            raise ValueError("every marker needs a normalized location")
        if type(count) is not int or count < 0:
            raise ValueError("marker counts must be nonnegative integers")

    return Delta(
        removed=parent - candidate,
        added=candidate - parent,
        retained=parent & candidate,
    )
