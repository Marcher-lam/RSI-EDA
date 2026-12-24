"""Bind a synthetic pair's process sign-off to a recorded installation probe."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import PurePosixPath
from typing import TypeGuard


@dataclass(frozen=True, kw_only=True)
class ProbeRecord:
    """Runtime evidence from one installation, independent of its approval.

    Paths are absolute in the tool's namespace. Record the actual mounted
    deck's byte SHA-256 and its available (rule, layer, datatype) entries.
    A container must also report its resolved sha256: digest.
    """

    source: str | None = None
    klayout_path: str | None = None
    klayout_version: str | None = None
    image_digest: str | None = None
    deck_path: str | None = None
    deck_sha256: str | None = None
    spacing_rules: frozenset[tuple[str, int, int]] = frozenset()


@dataclass(frozen=True, kw_only=True)
class ProcessProfile:
    """Signed inputs for one synthetic pair, with no inherited process values.

    approval_source identifies a versioned trusted registration covering the
    configuration. permission_source identifies its applicable policy.
    An image pin can replace the expected binary path and version.
    """

    observed: ProbeRecord
    approval_source: str | None = None
    permission_source: str | None = None
    klayout_path: str | None = None
    klayout_version: str | None = None
    image_digest: str | None = None
    deck_sha256: str | None = None
    top_cell: str | None = None
    layer: int | None = None
    datatype: int | None = None
    dbu_nm: Decimal | None = None
    grid_dbu: int | None = None
    grid_origin_dbu: tuple[int, int] | None = None
    spacing_rule: str | None = None
    scope: str | None = None


@dataclass(frozen=True)
class Preflight:
    profile: ProcessProfile
    gaps: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        # A copied result with a different profile must be checked afresh.
        profile = self.profile
        gaps = (*_identity_gaps(profile), *_signoff_gaps(profile), *_rule_gaps(profile))
        object.__setattr__(self, "gaps", gaps)

    @property
    def actual(self) -> ProbeRecord:
        return self.profile.observed

    @property
    def runnable(self) -> bool:
        return not self.gaps


def _present(text: str | None) -> TypeGuard[str]:
    return text is not None and bool(text.strip())


def _compare(
    field: str, expected: str | None, measured: str | None, *, required: bool = True
) -> Iterator[str]:
    if required and not _present(expected):
        yield f"unsigned.{field}"
    if not _present(measured):
        yield f"missing.{field}"
    elif _present(expected) and expected != measured:
        yield f"mismatch.{field}"


def _identity_gaps(profile: ProcessProfile) -> Iterator[str]:
    actual = profile.observed
    if not _present(actual.source):
        yield "missing.source"
    if not _present(actual.deck_path):
        yield "missing.deck_path"
    elif not PurePosixPath(actual.deck_path).is_absolute():
        yield "invalid.deck_path"

    path = actual.klayout_path
    deck_sha256 = actual.deck_sha256
    image_digest = actual.image_digest
    in_container = profile.image_digest is not None or image_digest is not None
    if in_container:
        yield from _compare("image_digest", profile.image_digest, image_digest)
    yield from _compare(
        "klayout_path", profile.klayout_path, path, required=not in_container
    )
    yield from _compare(
        "klayout_version",
        profile.klayout_version,
        actual.klayout_version,
        required=not in_container,
    )
    yield from _compare("deck_sha256", profile.deck_sha256, deck_sha256)

    if _present(path) and not PurePosixPath(path).is_absolute():
        yield "invalid.klayout_path"
    if _present(deck_sha256) and not re.fullmatch("[0-9a-f]{64}", deck_sha256):
        yield "invalid.deck_sha256"
    if _present(image_digest) and not re.fullmatch("sha256:[0-9a-f]{64}", image_digest):
        yield "invalid.image_digest"


def _valid_layer_number(value: int | None) -> bool:
    return type(value) is int and value >= 0


def _rule_gaps(profile: ProcessProfile) -> list[str]:
    gaps: list[str] = []
    rules = profile.observed.spacing_rules
    if not rules:
        gaps.append("missing.spacing_rules")
    elif any(
        not _present(name)
        or not _valid_layer_number(layer)
        or not _valid_layer_number(datatype)
        for name, layer, datatype in rules
    ):
        gaps.append("invalid.spacing_rules")

    if not _present(profile.spacing_rule):
        gaps.append("unsigned.spacing_rule")
    for field, value in (("layer", profile.layer), ("datatype", profile.datatype)):
        if value is None:
            gaps.append(f"unsigned.{field}")
        elif not _valid_layer_number(value):
            gaps.append(f"invalid.{field}")

    target = (profile.spacing_rule, profile.layer, profile.datatype)
    if not gaps and target not in rules:
        gaps.append("mismatch.spacing_rule")
    return gaps


def _signoff_gaps(profile: ProcessProfile) -> Iterator[str]:
    for field, text in (
        ("approval_source", profile.approval_source),
        ("permission_source", profile.permission_source),
        ("top_cell", profile.top_cell),
        ("scope", profile.scope),
    ):
        if not _present(text):
            yield f"unsigned.{field}"
    if _present(profile.scope) and profile.scope != "full":
        yield "invalid.scope"

    dbu = profile.dbu_nm
    if dbu is None:
        yield "unsigned.dbu_nm"
    elif not isinstance(dbu, Decimal) or not dbu.is_finite() or dbu <= 0:
        yield "invalid.dbu_nm"
    grid = profile.grid_dbu
    if grid is None:
        yield "unsigned.grid_dbu"
    elif type(grid) is not int or grid <= 0:
        yield "invalid.grid_dbu"
    origin = profile.grid_origin_dbu
    if origin is None:
        yield "unsigned.grid_origin_dbu"
    elif len(origin) != 2 or any(type(v) is not int for v in origin):
        yield "invalid.grid_origin_dbu"


def probe(profile: ProcessProfile) -> Preflight:
    """Check recorded evidence only. Never invoke a physical check.

    missing = absent measurement, unsigned = absent approval,
    mismatch = conflicting values, invalid = unusable value or scope.
    """
    return Preflight(profile)
