"""Stable Wide task slots. The encoding matches synthetic.pair's sampling contract."""
import json
from hashlib import sha256
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Slot:
    number: int
    purpose: str
    revision: int = 0


@dataclass(frozen=True)
class Sample:
    task_id: str
    revision: int
    purpose: str
    seed: int


@dataclass(frozen=True)
class SeedTable:
    root: int
    sampler_version: str
    batch_id: str
    rows: tuple[Sample, ...]
    algorithm: str = "json-utf8-sha256-be64-v1"


def assign(plan: Iterable[Slot], root: int, sampler_version: str, batch_id: str) -> SeedTable:
    """Number by frozen plan slot, so even a single slot can be dispatched again."""
    if type(root) is not int or root < 0:
        raise ValueError("invalid root")
    if not all(isinstance(s, str) and s.strip() for s in (sampler_version, batch_id)):
        raise ValueError("empty seed context")
    by_slot: dict[int, Sample] = {}
    for slot in plan:
        if type(slot.number) is not int or not 1 <= slot.number <= 999999 or slot.number in by_slot:
            raise ValueError("expected unique six-digit slots")
        if not isinstance(slot.purpose, str) or not slot.purpose.strip():
            raise ValueError("empty purpose")
        if type(slot.revision) is not int or slot.revision < 0:
            raise ValueError("invalid revision")
        task_id = f"w-{slot.number:06d}"
        parts = (root, sampler_version, batch_id, task_id, slot.revision, slot.purpose)
        encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        seed = int.from_bytes(sha256(encoded).digest()[:8], "big")
        by_slot[slot.number] = Sample(task_id, slot.revision, slot.purpose, seed)
    return SeedTable(root, sampler_version, batch_id, tuple(by_slot[i] for i in sorted(by_slot)))
