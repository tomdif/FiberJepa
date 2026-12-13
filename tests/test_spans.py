"""Check schedules for stored midpoint predictions and the independent goals."""

import pytest

from experiments.shared.choose_interval import metadata
from experiments.shared.spans_report import expected
from experiments.shared.transfer_lock import lock
from experiments.shared.turn_return import read_cases
from fiber.spans import OPTIONS, window


def test_new_draw_is_disjoint():
    data, digest = read_cases("independent")
    assert (
        len(data) == 1024
        and digest == "2bec3bbc9d68c262654e5351a45f2033b5f885218d1cb88708a5d4cbcdd208bb"
    )
    assert len(set(q["frames"][0] for q in data)) == 1024


def test_sparse_windows():
    assert window(30) == (5, 4, 2)
    assert window(25) == (5, 3, 1)
    assert window(60) == (5, 5, 5, 5, 4, 2)
    with pytest.raises(ValueError):
        window(14)
    assert len(OPTIONS) == 16
    reg, _ = lock()
    for k, v in OPTIONS.items():
        assert v.predict and len(v.stages) == 9
        cfg = expected(reg, "archived", "tasks", 42, k, v)
        assert cfg["commit"] == 10 and cfg["policy"]["phases"] == list(v.stages)
        if k == "rolling":
            assert cfg["policy"] == metadata(reg["policies"]["42"], "rolling")
