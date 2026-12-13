from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.replication.design import Body, validate
from experiments.tempo.corner_report import comparison
from experiments.tempo.corner_set import COUNT, GROUPS, clearance, suite
from experiments.tempo.corner_trial import RULES, trial
from experiments.transfer.design import planar
from fiber.tempo.sweep import Release


def test_trapped_initial_state():
    settings, rows = suite()
    validate(settings, rows, GROUPS)
    for spec, table in zip(settings, rows, strict=True):
        b = Body(**spec["body"])
        post = table[:, 0, 2:].copy()
        post[:, :2] -= planar(b.com, post[:, 2])
        dist = clearance(b, post)
        assert dist.min() > 2.999 and dist.max() < 16.001
        assert dist.shape == (COUNT,)


def test_release_runs_base_and_suppresses_stale_warm_starts():
    class Base:
        n = 2
        device = "cpu"

        def reset(self, goal):
            self.tick = 0
            self.goal = goal
            self.model = SimpleNamespace(kernel=None)
            self.xyz = None
            self.geometry = torch.zeros(self.n, 11)
            self.braking = torch.tensor([False, True])

        def act(self, rgb):
            self.tick += 1
            self.warm = torch.ones(2, 8, 14, 2)
            self.u = torch.zeros(2, 2)
            return self.u

    class Fixed:
        def command(self, x, g, boxes, kernel, base, brake):
            return torch.where(brake[:, None], base, 1.0), ~brake

    b = Base()
    p = Release(b, lambda n, device: Fixed(), prefix=16)
    p.reset(None)
    for t in range(80):
        action = p.act(None)
        assert b.entry == (16 if t < 16 else min(t + 14, 71))
        assert torch.equal(b.u, action)
        assert p.override.tolist() == [t >= 16, False]
        assert b.warm[0].eq(1 if t < 16 else 0).all() and b.warm[1].eq(1).all()
    with pytest.raises(RuntimeError):
        p.act(None)
    p.reset(None)
    assert not p.override.any()
    for name, options in RULES.items():
        check = trial(b, *options)
        check.reset(None)
        assert (check.rule is None) == (name == "renew")


def test_paired_corner_estimand_resamples_whole_groups():
    a = np.full((64, 3, 40), -1)
    b = a.copy()
    a[:, :, 20:] = 80
    b[:, :, :20] = 75
    comp = comparison(a, b, bootstrap=True)
    assert comp["won"] == comp["lost"] == 3840
    assert comp["ci95_pp"] == [0.0, 0.0]
