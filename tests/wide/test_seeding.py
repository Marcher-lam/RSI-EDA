from concurrent.futures import ThreadPoolExecutor

import pytest

from rsi_eda.wide.seeding import Sample, Slot, assign

PLAN = (Slot(1, "open_spacing"), Slot(2, "迁移"))


def test_wide_seed_order() -> None:
    forward = assign(PLAN, 19, "v2", "b1")
    assert forward.rows == (
        Sample("w-000001", 0, "open_spacing", 0xB67801CC3BF38137),
        Sample("w-000002", 0, "迁移", 0x07D5CD877FCD950C),
    )
    assert assign(reversed(PLAN), 19, "v2", "b1") == forward
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(assign, [item], 19, "v2", "b1") for item in reversed(PLAN)]
        assert tuple(job.result().rows[0] for job in reversed(jobs)) == forward.rows
    with pytest.raises(ValueError):
        assign([PLAN[0], PLAN[0]], 19, "v2", "b1")


def test_wide_seed_revision() -> None:
    first, second = assign(PLAN, 19, "v2", "b1").rows
    sibling, revised = assign([PLAN[0], Slot(2, "迁移", 1)], 19, "v2", "b1").rows
    assert revised.seed == 0x8DA3836A67B445EB and revised.seed != second.seed
    assert revised.revision == 1 and revised.task_id == second.task_id
    assert sibling == first and sibling.seed % 17 == 7
    for bad in (-1, True):
        with pytest.raises(ValueError):
            assign([Slot(1, "x", bad)], 19, "v2", "b1")
