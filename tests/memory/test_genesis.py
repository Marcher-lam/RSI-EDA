"""L12: explicit genesis of an empty library with verifiable identity."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.memory.genesis import Binding, GenesisError, initialize
from rsi_eda.memory.history import read_history, read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot


def _registry() -> FactRegistry:
    return FactRegistry(facts={}, rule_bundles=frozenset({"asap7-config-a"}))


def test_genesis_publish(tmp_path: Path) -> None:
    root = tmp_path / "library"
    registry = _registry()

    binding = initialize(root, "runtime-publisher", registry)

    assert isinstance(binding, Binding)
    assert binding.publisher == "runtime-publisher"
    store = ObjectStore(root)
    pointer = read_pointer(store)
    assert pointer.commit_id == binding.genesis_commit_id
    assert pointer.snapshot_id == binding.snapshot_id
    assert pointer.sha256 == binding.snapshot_sha256
    assert (
        sha256((root / "current.json").read_bytes()).hexdigest()
        == binding.pointer_sha256
    )

    chain = read_history(store, pointer)
    assert len(chain.commits) == 1
    genesis = chain.head
    assert genesis.operation == "publish"
    assert genesis.parent_commit_id is None
    assert genesis.commit_id == binding.genesis_commit_id

    snapshot = verify_snapshot(
        store, SnapshotRef(pointer.snapshot_id, pointer.sha256), registry
    )
    assert snapshot.entries == ()
    assert snapshot.parent_snapshot_id is None

    assert len(list((root / "snapshots").glob("*.json"))) == 1
    assert len(list((root / "commits").glob("*.json"))) == 1
    binding_doc = json.loads((root / "binding.json").read_bytes())
    assert binding_doc["library_id"] == binding.library_id
    assert binding_doc["genesis_commit_id"] == binding.genesis_commit_id
    assert binding_doc["publisher"] == "runtime-publisher"


def test_lost_pointer(tmp_path: Path) -> None:
    root = tmp_path / "library"
    registry = _registry()
    initial = initialize(root, "runtime-publisher", registry)
    commits_before = sorted(path.name for path in (root / "commits").glob("*.json"))
    snapshots_before = sorted(
        path.name for path in (root / "snapshots").glob("*.json")
    )
    (root / "current.json").unlink()

    with pytest.raises(GenesisError) as info:
        initialize(root, "runtime-publisher", registry)
    message = str(info.value).lower()
    assert "pointer" in message
    assert "missing" in message or "corrupt" in message
    assert sorted(path.name for path in (root / "commits").glob("*.json")) == commits_before
    assert (
        sorted(path.name for path in (root / "snapshots").glob("*.json"))
        == snapshots_before
    )
    assert not (root / "current.json").exists()
    binding_doc = json.loads((root / "binding.json").read_bytes())
    assert binding_doc["genesis_commit_id"] == initial.genesis_commit_id

    weird = tmp_path / "weird"
    weird.write_bytes(b"not a directory")
    with pytest.raises(GenesisError):
        initialize(weird, "runtime-publisher", registry)
    assert weird.read_bytes() == b"not a directory"
