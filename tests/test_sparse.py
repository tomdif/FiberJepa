"""The serial ten-action adapter uses the exact registered policy clock."""

from pathlib import Path

import numpy as np
import pytest
import torch

from fiber.accelerated import Captured
from fiber.sparse import METHOD, PHASES, Session, SparseGraph, controller


def test_graph_clock_retains_control_and_reuse_branches():
    for t in range(0, 2500, 10):
        c = SparseGraph.clock(t)
        assert c % 25 == t % 25 and c % 90 == t % 90 and 0 <= c < 500
        assert (c >= 35) == (t >= 35) and (c >= 45) == (t >= 45)
        assert SparseGraph.length(c) == 5 * PHASES[(t // 10) % 9]
        keep = max(0, 5 * PHASES[(t // 10 - 1) % 9] - 10) if t else 0
        assert SparseGraph.carry_count(c) == keep
        assert Captured.length(t) == 25 - t % 25
        assert Captured.carry_count(t) == (25 - t % 25 if t % 25 else 0)
    for t in (-10, 5, 21):
        with pytest.raises(ValueError):
            SparseGraph.clock(t)


def test_memory_is_independent_of_returned_block_and_other_episodes():
    class Probe:
        step = 10

        def recurrent(self, obs, state):
            if obs.replan:
                assert state == [1] and (obs.history == 0.5).all()
            else:
                assert state == [None] and not obs.history.any()
            plan = np.zeros((1, 10, 2), np.float32)
            plan[:, 5:] = 0.5
            return plan, [1]

    p = Probe()
    g = np.zeros((3, 3, 3), np.uint8)
    a, b = Session(p, g, 2), Session(p, g, 2)
    a.advance(g)[:] = 0
    assert b.memory is None and b.advance(g).shape == (10, 2)
    assert a.advance(g).sum() == 5
    assert METHOD == "rolling"
    with pytest.raises(ValueError):
        Session(p, g, 6)
    with pytest.raises(ValueError):
        Session(object(), g, 2)


@pytest.mark.checkpoints
def test_sparse_checkpoint_eager_covers_all_phases():
    file = Path("models/shared/prior_0.pt")
    if not file.exists():
        pytest.skip("Download shared-proposals")
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        m = controller(file)
        x, g = np.random.default_rng(87).integers(256, size=(2, 112, 112, 3), dtype=np.uint8)
        ep = Session(m, g, 2)
        for t in range(0, 110, 10):
            a = ep.advance(x)
            assert ep.memory[0] == t + 10
            assert ep.memory[2].shape == (SparseGraph.carry_count(t + 10), 5)
            assert a.shape == (10, 2) and np.abs(a).max() <= 1.000001
    finally:
        torch.set_num_threads(old)
