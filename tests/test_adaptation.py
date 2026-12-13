"""Test an online 2-D calibration with and without an independent direction."""

import numpy as np
import pytest
import torch

from experiments.shared.adapt_practice import apply
from fiber import response
from fiber.adaptation import TRIALS, Update, adapt, retain, turn


def sample():
    x = torch.tensor([[0.4, 0.0], [0.0, -0.3], [0.1, 0.1]])
    y = x @ torch.tensor([[1.0, 0.2], [-0.2, 1.0]])
    g = torch.zeros(3, 2, 2)
    return g, g.clone(), x, y, torch.ones(3)


def test_quarter_turn_preserves_conjugation():
    a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    j = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    torch.testing.assert_close(turn(a), j.T @ a @ j)
    assert torch.equal(turn(turn(a)), a)


def test_preference_keeps_real_evidence():
    a, b, c = adapt(*sample(), TRIALS["sensitive"])
    x, y, z = adapt(*sample(), TRIALS["perpendicular"])
    assert torch.equal(a, x) and torch.equal(b, y)
    assert c[0, 1, 0] == 0 and z[0, 1, 0] < 0 and z[0, 0, 1] > 0
    assert torch.equal(turn(x)[0], torch.diag(torch.tensor([0.0, x[0, 0, 0]])))


def test_discount_requires_supported_direction_and_reliable_observation():
    g, c, x, y, trust = sample()
    spec = TRIALS["recent"].settings()
    g, c, _ = response.learn(g, c, x, y, trust, spec)
    assert (retain(g, c, x, y, trust, spec) == 1).all()
    assert (retain(g, c, x, 2 * x - y, trust, spec) < 1).all()
    assert (retain(g, c, x, 2 * x - y, trust * 0, spec) == 1).all()
    assert (retain(g, c, x, -x, trust, spec) == 1).all()
    assert (retain(g, c, 0 * x, 0 * x, trust, spec) == 1).all()


def test_equal_default_and_bound_after_many_changes():
    g, c, x, y, v = sample()
    a = adapt(g, c, x, y, v, Update())
    b = response.learn(g, c, x, y, v, response.TRIALS["outgoing"])
    assert all(torch.equal(i, j) for i, j in zip(a, b, strict=True))
    for spec in TRIALS.values():
        gram, cross = g, c
        for t in range(10):
            gram, cross, e = adapt(gram, cross, x, y if t < 4 else x * 0.18, v, spec)
            assert torch.isfinite(e).all() and (e.flatten(1).norm(dim=1) <= 0.550001).all()
    with pytest.raises(ValueError):
        Update(0)


def test_drift_timing_signs_and_saturation():
    u = np.array([1.0, 0.0])
    assert apply(u, "drift", 0, 9).tolist() == [1, 0.25]
    assert apply(u, "drift", 0, 34).tolist() == [1, 0]
    assert apply(u, "drift", 0, 59).tolist() == [1, -0.25]
    assert apply(u, "drift", 1, 59).tolist() == [1, 0.25]
    assert apply(np.ones(2), "drift", 0, 0).tolist() == [1, 1]
    assert apply(u[::-1], "drift", 2, 9).tolist() == [-0.125, 1]
