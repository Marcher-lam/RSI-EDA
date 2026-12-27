"""D02: verify the RSI-EDA installation against its frozen DAC26 registration."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import AssetSet


@dataclass(frozen=True)
class Installation:
    """One recorded installation observation, expected or measured.

    All assets come from benchmark_arg. When the runtime reports the
    mounted root, it is evidence for the same benchmark, never a fallback.
    """

    image_tag: str
    image_digest: str
    klayout_version: str
    python_version: str
    dependencies: tuple[tuple[str, str], ...]
    benchmark_arg: str
    mounted_root: str | None = None
    fixed_deck_sha256: str = ""
    read_only: bool = False
    network_disabled: bool = False


@dataclass(frozen=True)
class InstallProfile:
    """Registered installation and measurements keyed by system:phase."""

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


def _same_path(left: str, right: str) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def check_install(
    assets: AssetSet, profile: InstallProfile, system: str, phase: str
) -> InstallCheck:
    def invalid(reason: str) -> InstallCheck:
        return InstallCheck(
            system,
            phase,
            False,
            (f"{reason}@{phase}",),
            MappingProxyType({}),
            MappingProxyType({}),
        )

    if system != SYSTEM_NAME or phase not in ("before", "after"):
        return invalid("unexpected_installation")
    measured = profile.measured.get(f"{system}:{phase}")
    if measured is None:
        return invalid("missing_measurement")
    expected = profile.expected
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

    if not expected.read_only or not measured.read_only:
        issues.append(f"not_read_only@{phase}")
    if not expected.network_disabled or not measured.network_disabled:
        issues.append(f"network_enabled@{phase}")
    if any(
        not _same_path(item.benchmark_arg, str(assets.root))
        or (item.mounted_root is not None and not _same_path(item.mounted_root, str(assets.root)))
        for item in (expected, measured)
    ):
        issues.append(f"mismatch.install_root@{phase}")
    if (
        not expected.fixed_deck_sha256
        or measured.fixed_deck_sha256 != expected.fixed_deck_sha256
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
    )


def install_problem(checks: Sequence[InstallCheck]) -> str:
    """Why the measured installation is not the frozen one, or "" when it is."""
    if not checks:
        return "no installation was measured"
    if tuple((item.system, item.phase) for item in checks) not in (
        ((SYSTEM_NAME, "before"),),
        ((SYSTEM_NAME, "before"), (SYSTEM_NAME, "after")),
    ):
        return "expected a repair installation measurement before running"
    issues = [
        f"{check.system}:{check.phase} {issue}"
        for check in checks
        if not check.valid
        for issue in (check.issues or ("not valid",))
    ]
    return "; ".join(issues)
