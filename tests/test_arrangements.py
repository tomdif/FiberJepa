from copy import deepcopy

import numpy as np
import pytest

from experiments.shared.arrangements import GROUPS, accept, gap, plan, read_cases, validate


def test_holdout_geometry():
    cases = read_cases("practice")
    held = read_cases("new")
    assert len(cases) == 256 and len(held) == 1024
    assert len({tuple(r["initial"]) for r in cases + held}) == 1280
    assert len({r["frames"][0] for r in cases + held}) == 1280
    modified = deepcopy(cases)
    modified[0]["goal"] = modified[0]["initial"]
    with pytest.raises(ValueError):
        validate(modified, "practice")
    held[-1]["path"][0][0] = 1.1
    with pytest.raises(ValueError):
        validate(held, "new")


def test_task_definitions():
    a = np.array([0, 0, 0, 0, 2 * np.pi - 0.03, 0, 0])
    b = np.array([300, 1, 0, 0, 0.03, 0, 0])
    assert np.isclose(gap(a, b)[2], np.degrees(0.06))
    assert not accept("rotate", a, b)
    for j, kind in enumerate(GROUPS):
        rng = np.random.default_rng([519, j])
        while (case := plan(rng, kind)) is None:
            pass
        s, u = case
        assert s.shape == (7,) and u.shape == (25, 2)
        assert u.dtype == np.float32 and np.max(np.abs(u)) <= 1
        if kind == "return":
            np.testing.assert_allclose(u.sum(0), 0, atol=2e-6)
