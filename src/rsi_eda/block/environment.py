"""D02: compare measured installations of B and H with one registration."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from rsi_eda.block.assets import AssetSet


@dataclass(frozen=True)
class Installation:
    """One recorded installation observation, expected or measured.

    ``benchmark_arg`` and ``fixed_install`` are B's two entries into the same
    read-only benchmark install. ``participant`` holds B-owned dependency
    digests that are never mixed into the official dependency list.
    """

    image_tag: str
    image_digest: str
    klayout_version: str
    python_version: str
    dependencies: tuple[tuple[str, str], ...]
    benchmark_arg: str
    fixed_install: str
    fixed_deck_sha256: str
    read_only: bool
    network_disabled: bool
    participant: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class InstallProfile:
    expected: Installation
    measured: Mapping[str, Installation]


@dataclass(frozen=True)
class InstallCheck:
    system: str
    phase: str
    valid: bool
    issues: tuple[str, ...]
    versions: Mapping[str, str]
    dependencies: Mapping[str, str]
    participant_dependencies: Mapping[str, str]


def _same_path(left: str, right: str) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def check_install(
    assets: AssetSet, profile: InstallProfile, system: str, phase: str
) -> InstallCheck:
    key = f"{system}:{phase}"
    measured = profile.measured.get(key)
    expected = profile.expected
    if measured is None:
        return InstallCheck(
            system,
            phase,
            False,
            (f"missing_measurement@{phase}",),
            MappingProxyType({}),
            MappingProxyType({}),
            MappingProxyType({}),
        )

    issues: list[str] = []
    if not assets.runnable:
        issues.append(f"missing_assets@{phase}")
        issues.extend(f"missing_asset.{name}@{phase}" for name in assets.missing)
    for field in (
        "image_tag",
        "image_digest",
        "klayout_version",
        "python_version",
    ):
        if getattr(measured, field) != getattr(expected, field):
            issues.append(f"mismatch.{field}@{phase}")
    deps = dict(measured.dependencies)
    if deps != dict(expected.dependencies):
        issues.append(f"mismatch.dependencies@{phase}")
    participant = dict(measured.participant)
    if participant != dict(expected.participant):
        issues.append(f"mismatch.participant@{phase}")

    if not measured.read_only:
        issues.append(f"not_read_only@{phase}")
    if not measured.network_disabled:
        issues.append(f"network_enabled@{phase}")
    if not _same_path(measured.benchmark_arg, measured.fixed_install):
        issues.append(f"mismatch.install_roots@{phase}")
    if not _same_path(measured.fixed_install, str(assets.root)):
        issues.append(f"mismatch.install_root@{phase}")
    if not _same_path(measured.benchmark_arg, expected.benchmark_arg):
        issues.append(f"mismatch.install_roots@{phase}")
    if not _same_path(measured.fixed_install, expected.fixed_install):
        issues.append(f"mismatch.install_root@{phase}")
    if (
        measured.fixed_deck_sha256 != expected.fixed_deck_sha256
        or measured.fixed_deck_sha256 != assets.entries["deck"].sha256
    ):
        issues.append(f"mismatch.deck_sha256@{phase}")

    if phase == "after":
        before = profile.measured.get(f"{system}:before")
        if before is not None:
            if (
                before.image_tag == measured.image_tag
                and before.image_digest != measured.image_digest
            ):
                issues.append(f"drift.image_tag_repointed@{phase}")
            if before.fixed_deck_sha256 != measured.fixed_deck_sha256:
                issues.append(f"drift.deck_sha256@{phase}")

    return InstallCheck(
        system,
        phase,
        not issues,
        tuple(issues),
        MappingProxyType(
            {"klayout": measured.klayout_version, "python": measured.python_version}
        ),
        MappingProxyType(deps),
        MappingProxyType(participant),
    )
