"""Hold five-command outputs until the next real image on the reference clock."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.shared import combined_repeat as grid
from experiments.shared import v2_repeat as later
from experiments.shared.ticks import FinalLook, calls


def test_earlier_grid_and_output_identity():
    jobs = grid.grid()
    assert len(jobs) == 168 and sum(b.n for b, s in jobs) == 53850
    assert len({later.OUT / b.filename(s) for b, s in jobs}) == len(jobs)
    assert later.OUT != grid.OUT
    assert sum(b.n for b, s in jobs if b.clock == "final") == 3522


@pytest.mark.parametrize("budget", [50, 90, 210])
def test_reference_clock_skips_unused_midpoints(budget):
    observed = []

    class Agent:
        meta = {}

        def __init__(self, n):
            self.n = n

        def recurrent(self, obs, history):
            observed.append(obs.t)
            assert history[0] in (None, obs.t)
            return np.arange(obs.t, obs.t + self.n)[None, :, None], [obs.t + self.n]

    ten = Agent(10)
    ten.actor = Agent(5)
    model = FinalLook(ten, budget)
    state = [None]
    for t in range(0, budget, 5):
        out, state = model.recurrent(SimpleNamespace(t=t), state)
        assert np.array_equal(out[0, :, 0], np.arange(t, t + 5))
    assert observed == calls(budget)
    assert observed[-2:] == [budget - 10, budget - 5]


def test_response_state_retained_during_last_split(monkeypatch):
    from types import SimpleNamespace as Data

    estimator = "both"
    steps = []
    five = Data(step=5)

    def build(actor, rule):
        assert actor is five and rule == estimator
        return Data(step=5, device="cpu", meta={})

    monkeypatch.setattr(later.adaptation, "wrap", build)
    ten = Data(
        policy=Data(policy=Data(actor=five)),
        step=10,
        meta=dict(v2_spec=dict(estimator=estimator)),
        recurrent=steps.append,
    )
    model = later.last_look(ten, 90)
    assert model.ten.actor.step == 5
    assert model.meta["decisions_after"] == calls(90)
