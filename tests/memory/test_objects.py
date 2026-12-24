"""L07: immutable object storage path safety and byte roundtrip."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.memory.objects import (
    ObjectConflict,
    ObjectIdentity,
    ObjectPathError,
    ObjectRef,
    ObjectStore,
    store_immutable,
)


def test_bytes_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    payload = json.dumps(
        {
            "experience_id": "exp-000001",
            "revision": 1,
            "claim": "退让单片金属不保证合并后的有效边等量退让。",
        },
        ensure_ascii=False,
    ).encode()
    identity = ObjectIdentity(kind="experience", key="exp-000001", revision=1)

    ref = store_immutable(root, identity, payload)

    assert isinstance(ref, ObjectRef)
    assert ref.relative_path == "experiences/exp-000001/rev-1.json"
    assert ref.sha256 == sha256(payload).hexdigest()
    assert ref.size == len(payload)
    path = root / "experiences" / "exp-000001" / "rev-1.json"
    assert path.read_bytes() == payload

    store = ObjectStore(root)
    assert store.read(ref) == payload
    assert store.read_path(ref.relative_path, ref.sha256) == payload

    again = store_immutable(root, identity, payload)
    assert again == ref


def test_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_bytes(b"keep me")

    with pytest.raises(ObjectPathError):
        store_immutable(
            root,
            ObjectIdentity(kind="experience", key="../../outside", revision=1),
            b"escape attempt",
        )
    assert victim.read_bytes() == b"keep me"
    assert not (outside / "rev-1.json").exists()

    (root / "experiences").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ObjectPathError):
        store_immutable(
            root,
            ObjectIdentity(kind="experience", key="exp-000001", revision=1),
            b"through symlink",
        )
    assert victim.read_bytes() == b"keep me"
    assert not (outside / "exp-000001").exists()
    store = ObjectStore(root)
    with pytest.raises(ObjectPathError):
        store.read_path("experiences/exp-000001/rev-1.json")

    root2 = tmp_path / "memory2"
    first = store_immutable(
        root2,
        ObjectIdentity(kind="experience", key="exp-000001", revision=1),
        b"first bytes",
    )
    with pytest.raises(ObjectConflict):
        store_immutable(
            root2,
            ObjectIdentity(kind="experience", key="exp-000001", revision=1),
            b"second bytes",
        )
    assert (root2 / first.relative_path).read_bytes() == b"first bytes"
    assert victim.read_bytes() == b"keep me"
