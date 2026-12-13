"""Thread order, frame assignment and trace fidelity on CPU."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from fiber.tempo.host import _HostSolver, trace_cpu


def test_host_backends_use_all_orders_equally():
    pytest.importorskip("cv2")
    from experiments.tempo.host_timing import MODES, schedule

    plan = schedule()
    for order in itertools.permutations(MODES):
        assert plan.count(list(order)) == 5
    with pytest.raises(ValueError):
        schedule(44)


def test_all_deadlines_include_the_complete_batch():
    pytest.importorskip("cv2")
    from experiments.tempo.latency import summarize

    timing = summarize([dict(act_us=[40000] * 24 + [100000], reset_us=5000)])
    assert timing["median_ms"] == 40 and timing["worst_ms"] == 100
    assert timing["under_100ms"] == 24 and timing["n"] == 25
    with pytest.raises(ValueError):
        summarize([dict(act_us=[1] * 24, reset_us=3)])


class Tiny:
    def __init__(self):
        self.left = torch.tensor(12.0)
        self.m = SimpleNamespace(
            offset=torch.tensor(2.0), radius=torch.tensor(3.0), rim=torch.tensor(5.0)
        )
        self.keep, self.h, self.scale = 8, 14, 30.0

    def __call__(self, x, g, warm, scale):
        value = self.left + self.m.offset + self.m.radius + self.m.rim
        return torch.rand_like(warm) * value, scale + value + x[:, 0] + g[:, 0]


def test_trace_uses_live_geometry_and_deadline():
    search = Tiny()
    with torch.random.fork_rng(devices=[]):
        solver = _HostSolver(search, 1)
    args = torch.zeros(1, 15), torch.zeros(1, 6), torch.zeros(1, 8, 14, 2), torch.full((1,), 3.0)
    for value in (1.0, 3.0, 7.0):
        search.left.fill_(value)
        search.m.offset.fill_(value * 2)
        search.m.radius.fill_(value * 3)
        search.m.rim.fill_(value * 4)
        seed = torch.get_rng_state()
        actual = solver.solve(*args)
        rng = torch.get_rng_state()
        torch.set_rng_state(seed)
        expected = search(*args)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(ValueError):
        solver.solve(torch.zeros(2, 15), *args[1:])
    with pytest.raises(ValueError):
        trace_cpu(None)
