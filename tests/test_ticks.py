"""Only the last ten commands permit an extra update."""

from types import SimpleNamespace

import numpy as np

from experiments.shared.ticks import FinalLook, calls


def test_consults_policy_only_at_specified_updates():
    for limit in (30, 90, 210):

        def step(n):
            def plan(x, memory):
                seen.append(x)
                assert memory == [None if x == 0 else x]
                return np.full((1, n, 2), x), [x + n]

            return plan

        seen = []
        toy = SimpleNamespace(meta={}, actor=SimpleNamespace(recurrent=step(5)), recurrent=step(10))
        who = FinalLook(toy, limit)
        state = [None]
        for t in range(0, limit, 5):
            u, state = who.recurrent(t, state)
            assert u.shape == (1, 5, 2) and (u == seen[-1]).all()
        assert calls(limit) == seen == list(range(0, limit, 10)) + [limit - 5]
