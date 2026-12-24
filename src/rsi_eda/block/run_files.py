"""D13: create the exclusive output root, timer and official file contract."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

Clock = Callable[[], float]

_REDACT_KEYS = (
    "key",
    "token",
    "secret",
    "authorization",
    "credential",
    "password",
    "cookie",
)


def _redact(value: object) -> object:
    if isinstance(value, Mapping):
        redacted: dict[str, object] = {}
        for key, item in value.items():
            name = str(key)
            if any(word in name.lower() for word in _REDACT_KEYS):
                redacted[name] = "[REDACTED]"
            else:
                redacted[name] = _redact(item)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


class RunFiles:
    """One run's exclusive output root, timer and persisted records."""

    def __init__(self, root: Path, case: str, clock: Clock, started_at: float) -> None:
        self.root = root
        self.case = case
        self._clock = clock
        self.started_at = started_at
        self._stopped_at: float | None = None
        self.stages: list[tuple[str, float]] = []
        self.frozen_path = root / "frozen.json"
        self.model_log_path = root / "model.jsonl"
        self.agent_meta_path = root / "agent_meta.json"
        self.invalid_path = root / "invalid.json"
        self.result_path = root / "result.json"

    @property
    def case_dir(self) -> Path:
        return self.root / self.case

    def mark(self, stage: str) -> float:
        now = self._clock()
        self.stages.append((stage, now))
        return max(0.0, now - self.started_at)

    def elapsed(self) -> float:
        now = self._stopped_at if self._stopped_at is not None else self._clock()
        return max(0.0, now - self.started_at)

    def _stop(self) -> float:
        if self._stopped_at is None:
            self._stopped_at = self._clock()
        return self.elapsed()

    def finish(
        self,
        *,
        agent_status: str = "success",
        tokens: Mapping[str, int] | None = None,
    ) -> dict[str, object]:
        elapsed = self._stop()
        meta: dict[str, object] = {
            "agent_status": agent_status,
            "agent_runtime_seconds": elapsed,
        }
        if tokens is not None:
            meta["tokens"] = dict(tokens)
        with self.agent_meta_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        return meta

    def fail(
        self,
        stage: str,
        reason: str,
        *,
        costs: Mapping[str, object] | None = None,
        recoverable: bool = True,
        recover_to: str | None = None,
    ) -> dict[str, object]:
        """Record a failed stage with its costs and recoverable state."""
        elapsed = self._stop()
        payload: dict[str, object] = {
            "case": self.case,
            "stage": stage,
            "reason": reason,
            "costs": dict(costs or {}),
            "recoverable": recoverable,
            "recover_to": recover_to,
            "agent_runtime_seconds": elapsed,
        }
        raw = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        for target in (self.invalid_path, self.case_dir / "invalid.json"):
            with target.open("x", encoding="utf-8") as stream:
                stream.write(raw)
        return payload

    def log_model(self, entry: Mapping[str, object]) -> None:
        payload = _redact(entry)
        line = json.dumps(payload, sort_keys=True, allow_nan=False)
        with self.model_log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def preview_dir(self, seq: int) -> Path:
        if type(seq) is not int or seq < 1:
            raise ValueError("preview sequence must be a positive integer")
        path = self.case_dir / "geometry" / f"preview-{seq:03d}"
        path.mkdir(parents=True, exist_ok=False)
        return path

    def drc_dir(self, seq: int) -> Path:
        if type(seq) is not int or seq < 1:
            raise ValueError("drc sequence must be a positive integer")
        path = self.case_dir / "geometry" / f"drc-{seq:03d}"
        path.mkdir(parents=True, exist_ok=False)
        return path


def open_run(out: Path, frozen: Mapping[str, object], clock: Clock) -> RunFiles:
    """Create a never-used output root and start the monotonic timer."""
    case = frozen.get("case")
    if not isinstance(case, str) or not case.strip():
        raise ValueError("frozen view requires a case name")
    payload = json.dumps(frozen, sort_keys=True, allow_nan=False).encode() + b"\n"
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    started_at = clock()
    with (root / "frozen.json").open("xb") as stream:
        stream.write(payload)
    with (root / "model.jsonl").open("xb"):
        pass
    (root / case).mkdir()
    return RunFiles(root, case.strip(), clock, started_at)
