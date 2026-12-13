"""Selection inference should never rule out the path that produced a command."""

import numpy as np
import pytest

from experiments.behavior.motion import HOME, bounds, candidates
from experiments.behavior.reach_pairs import READY, decode, identify, signature


@pytest.mark.parametrize(("arm", "side", "start"), [("left", 1, 7), ("right", -1, 15)])
def test_reconstruct_path(arm, side, start):
    rng = np.random.default_rng(49)
    gain = rng.uniform(0.31, 0.46, 10)
    weights = {arm + "_gain": gain}
    ready, _ = signature(arm, gain)
    lo, hi = bounds(side)
    for j in range(4):
        q = rng.uniform(lo, hi, (4, 10))
        if j == 0:
            q[2] = lo
        paths = candidates(q[0], [ready, *q[1:]], gain, 32, side)
        for which, path in enumerate(paths):
            u = HOME.astype(np.float32)
            u[3:6] = path[READY - 1, :3]
            u[start : start + 7] = path[READY - 1, 3:]
            selected, possible = decode(u, weights)
            assert arm == selected
            assert which in possible
            if which == 0:
                assert len(possible) == 32


def test_no_reach_and_short_reach():
    row = dict(instance=301, policy="fiber", first_reach_before=-1, steps=333)
    assert identify(row, [], {})["index"] == ""
    row.update(first_reach_before=6, steps=50)
    assert identify(row, [{}, {"frame": "a"}], {})["arm"] == ""
