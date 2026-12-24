"""D01: inventory the official DAC26 block inputs from one read-only bench."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

BLOCKS: tuple[str, ...] = tuple(f"Block{i}" for i in range(1, 8))
BLOCK_MATERIALS: tuple[str, ...] = ("layout_script", "gds", "drc_report")
COMMON_DEPENDENCIES: tuple[str, ...] = (
    "deck",
    "process_klayout_reports",
    "sanity_check",
    "score_repair",
)


@dataclass(frozen=True)
class Asset:
    name: str
    path: Path
    sha256: str | None


@dataclass(frozen=True)
class AssetSet:
    root: Path
    case: str
    entries: Mapping[str, Asset]
    missing: tuple[str, ...]

    @property
    def bench(self) -> Path:
        return self.root

    @property
    def runnable(self) -> bool:
        return not self.missing

    @property
    def block_materials(self) -> tuple[Asset, ...]:
        return tuple(self.entries[name] for name in BLOCK_MATERIALS)

    @property
    def common_dependencies(self) -> tuple[Asset, ...]:
        return tuple(self.entries[name] for name in COMMON_DEPENDENCIES)


class AssetMissing(ValueError):
    def __init__(self, missing: tuple[str, ...]) -> None:
        super().__init__("missing official assets: " + ", ".join(missing))
        self.missing = missing


def _relative_paths(case: str) -> dict[str, str]:
    block = f"testcase/asap7/block"
    return {
        "layout_script": f"{block}/layout_script/{case}.py",
        "gds": f"{block}/gds/{case}.gds",
        "drc_report": f"{block}/drc_report/{case}.drc.json",
        "deck": "testcase/asap7/asap7.lydrc",
        "process_klayout_reports": "evaluator/process_klayout_reports.py",
        "sanity_check": "evaluator/sanity_check.py",
        "score_repair": "evaluator/score_repair.py",
    }


def _inside(root: Path, path: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError):
        return False
    return resolved.is_file()


def inventory(bench: Path, case: str) -> AssetSet:
    """Resolve the seven official inputs from one read-only bench root."""
    if not isinstance(case, str) or case not in BLOCKS:
        raise ValueError(f"unregistered block: {case!r}")
    root = Path(bench).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("bench root must be a directory")

    entries: dict[str, Asset] = {}
    missing: list[str] = []
    for name, relative in _relative_paths(case).items():
        path = root / relative
        if not _inside(root, path):
            missing.append(name)
            entries[name] = Asset(name, path, None)
            continue
        entries[name] = Asset(name, path, sha256(path.read_bytes()).hexdigest())
    return AssetSet(root, case, MappingProxyType(entries), tuple(missing))


def require(assets: AssetSet) -> AssetSet:
    if assets.missing:
        raise AssetMissing(assets.missing)
    return assets
