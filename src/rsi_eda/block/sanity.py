"""D09: run the frozen official sanity check and separate gaps from violations."""

import json
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Literal, Mapping

from rsi_eda.block.assets import AssetSet


@dataclass(frozen=True)
class SanityCandidate:
    script_path: Path
    gds_path: Path


@dataclass(frozen=True)
class ProcessResult:
    exit_code: int
    log: str


SanityRunner = Callable[[tuple[str, ...]], ProcessResult]


@dataclass(frozen=True)
class SanityCheck:
    status: Literal["PASSED", "REJECTED", "UNVERIFIED"]
    reason: str
    command: tuple[str, ...]
    exit_code: int | None
    log_path: str | None
    log_sha256: str | None
    json_path: str | None
    json_sha256: str | None
    inputs: Mapping[str, str]
    passed: bool | None
    connectivity_preserved: bool | None
    seeds_checked: int | None
    details: str


def _default_run(command: tuple[str, ...]) -> ProcessResult:
    process = subprocess.run(command, capture_output=True, text=True, timeout=600)
    return ProcessResult(process.returncode, process.stdout + process.stderr)


def _digest(path: Path) -> str | None:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_sanity(
    assets: AssetSet,
    candidate: SanityCandidate,
    out: Path,
    *,
    run: SanityRunner | None = None,
) -> SanityCheck:
    inputs: dict[str, str] = {}
    original_gds = assets.entries["gds"].path
    original_script = assets.entries["layout_script"].path
    candidate_gds = Path(candidate.gds_path)
    candidate_script = Path(candidate.script_path)
    for name, path in (
        ("original_gds", original_gds),
        ("original_script", original_script),
        ("candidate_gds", candidate_gds),
        ("candidate_script", candidate_script),
    ):
        digest = _digest(path)
        if digest is not None:
            inputs[name] = digest

    def early(reason: str) -> SanityCheck:
        return SanityCheck(
            "UNVERIFIED",
            reason,
            (),
            None,
            None,
            None,
            None,
            None,
            MappingProxyType(inputs),
            None,
            None,
            None,
            "",
        )

    if not assets.runnable:
        return early("missing assets: " + ", ".join(assets.missing))
    if len(inputs) != 4:
        return early("missing candidate inputs")

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=False)
    json_path = out_path / "sanity.json"
    log_path = out_path / "sanity.log"
    command = (
        "klayout",
        "-b",
        "-r",
        str(assets.entries["sanity_check"].path),
        "-rd",
        f"original_gds_path={original_gds}",
        "-rd",
        f"modified_gds_path={candidate_gds}",
        "-rd",
        f"original_script_path={original_script}",
        "-rd",
        f"modified_script_path={candidate_script}",
        "-rd",
        "design_type=block",
        "-rd",
        f"sanity_json_out={json_path}",
    )
    result = (run or _default_run)(command)
    log_path.write_text(result.log)
    log_sha = sha256(log_path.read_bytes()).hexdigest()

    def make(
        status: Literal["PASSED", "REJECTED", "UNVERIFIED"],
        reason: str,
        *,
        json_sha256: str | None = None,
        shown_json: bool = False,
        passed: bool | None = None,
        connectivity: bool | None = None,
        seeds: int | None = None,
        details: str = "",
    ) -> SanityCheck:
        return SanityCheck(
            status,
            reason,
            command,
            result.exit_code,
            str(log_path),
            log_sha,
            str(json_path) if shown_json else None,
            json_sha256,
            MappingProxyType(inputs),
            passed,
            connectivity,
            seeds,
            details,
        )

    if result.exit_code not in (0, 1):
        return make("UNVERIFIED", f"abnormal exit {result.exit_code}")
    if not json_path.is_file():
        return make("UNVERIFIED", "missing sanity json")
    json_sha = sha256(json_path.read_bytes()).hexdigest()
    try:
        data: object = json.loads(json_path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return make(
            "UNVERIFIED",
            f"unreadable sanity json: {exc}",
            json_sha256=json_sha,
            shown_json=True,
        )
    if not isinstance(data, dict):
        return make(
            "UNVERIFIED",
            "unreadable sanity json: unexpected structure",
            json_sha256=json_sha,
            shown_json=True,
        )
    raw_passed = data.get("passed")
    passed = raw_passed if isinstance(raw_passed, bool) else None
    raw_connectivity = data.get("connectivity_preserved")
    connectivity = (
        raw_connectivity if isinstance(raw_connectivity, bool) else None
    )
    raw_seeds = data.get("seeds_checked")
    seeds = raw_seeds if type(raw_seeds) is int else None
    if seeds is None or seeds <= 0:
        return make(
            "UNVERIFIED",
            "missing seeds_checked record",
            json_sha256=json_sha,
            shown_json=True,
            passed=passed,
            connectivity=connectivity,
            seeds=seeds,
        )
    if connectivity is None:
        return make(
            "UNVERIFIED",
            "missing connectivity_preserved",
            json_sha256=json_sha,
            shown_json=True,
            passed=passed,
            seeds=seeds,
        )
    if passed is None:
        return make(
            "UNVERIFIED",
            "missing passed flag",
            json_sha256=json_sha,
            shown_json=True,
            connectivity=connectivity,
            seeds=seeds,
        )
    details = str(data.get("details", ""))
    if (result.exit_code == 0) != passed:
        return make(
            "UNVERIFIED",
            "inconsistent exit status",
            json_sha256=json_sha,
            shown_json=True,
            passed=passed,
            connectivity=connectivity,
            seeds=seeds,
            details=details,
        )
    if passed and connectivity:
        return make(
            "PASSED",
            "",
            json_sha256=json_sha,
            shown_json=True,
            passed=passed,
            connectivity=connectivity,
            seeds=seeds,
            details=details,
        )
    if not connectivity:
        return make(
            "REJECTED",
            f"connectivity not preserved: {details}",
            json_sha256=json_sha,
            shown_json=True,
            passed=passed,
            connectivity=connectivity,
            seeds=seeds,
            details=details,
        )
    return make(
        "REJECTED",
        f"sanity failed: {details}",
        json_sha256=json_sha,
        shown_json=True,
        passed=passed,
        connectivity=connectivity,
        seeds=seeds,
        details=details,
    )
