"""R03: read one rule's original text from the frozen rule bundle."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

_DIGEST = re.compile("[0-9a-f]{64}")
_NAME = re.compile(r"[\w-]+(?:\.[\w-]+)*")
_DECK_OR_SCRIPT = (".lydrc", ".drc", ".lym", ".rb", ".py", ".pyw", ".tcl", ".sh")


@dataclass(frozen=True)
class RuleEntry:
    """One rule as the frozen package states it."""

    text: str
    unit: str


@dataclass(frozen=True)
class RuleBundle:
    """The rule package a task is bound to, identified by digest and version.

    It carries no path, and it does not change after binding.
    """

    bundle_sha256: str
    version: str
    entries: Mapping[str, RuleEntry]

    def __post_init__(self) -> None:
        if type(self.bundle_sha256) is not str or not _DIGEST.fullmatch(
            self.bundle_sha256
        ):
            raise ValueError("bundle_sha256 must be a SHA-256 hex digest")
        if type(self.version) is not str or not self.version.strip():
            raise ValueError("version must be a nonblank string")
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))


@dataclass(frozen=True)
class RuleText:
    """What a rule query returns: the rule, its unit and the package version.

    ``entry`` is None for a rule the package does not register. Nothing here
    names a file or grants a permission.
    """

    rule_id: str
    entry: RuleEntry | None
    bundle_sha256: str
    version: str

    @property
    def registered(self) -> bool:
        return self.entry is not None


def _is_rule_id(value: object) -> bool:
    if type(value) is not str or not _NAME.fullmatch(value):
        return False
    return not value.lower().endswith(_DECK_OR_SCRIPT)


def rule(bundle: RuleBundle, rule_id: str) -> RuleText:
    """Read one rule of the bound package.

    Only a rule id may be offered here: a path, a deck or script file name, a
    deck-qualified name, or anything that is not a rule id is refused.
    """
    if not _is_rule_id(rule_id):
        raise ValueError("a rule id is required: no path or deck may be offered")
    entry = bundle.entries.get(rule_id)
    return RuleText(rule_id, entry, bundle.bundle_sha256, bundle.version)
