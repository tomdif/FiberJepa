"""Diagnostics for the exploratory arrival-time and contact proposals."""

import numpy as np
import pytest
import torch

from experiments.tempo.arrival import EXTRA, Arrival, inputs, losses
from experiments.tempo.intercept import nearer
from experiments.tempo.refine import frontier
from fiber.pro.search import error
from fiber.tempo.features import features


def test_arrival_curve_is_valid_under_zero_distance_and_motion():
    z = torch.zeros(2, 5, 15)
    z[..., 4] = 1
    g = z[:, :1, :6].clone()
    x = inputs(z, g, torch.ones(2, 1, 8))
    assert x.shape == (2, 5, features() + EXTRA) and torch.isfinite(x).all()
    t = Arrival(width=8)(x)
    assert t.shape == (2, 5, 16) and ((t >= 0) & (t <= 1.000001)).all()
    assert (t.diff(dim=-1) >= -1.0e-7).all()


def test_observed_and_censored_entry_likelihoods():
    p = torch.tensor([[0.1, 0.3, 0.7, 0.9], [0.1, 0.3, 0.7, 0.9]])
    t = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    m = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    scores = losses(p, t, m)
    assert float(scores[0]) == pytest.approx(-np.log(0.4 * 0.7) / 2, abs=1.0e-6)
    p[1, 2:] = 1.0
    torch.testing.assert_close(losses(p, t, m), scores)


def test_near_goal_stays_inside_the_original_tolerance():
    x = torch.zeros(2, 15)
    x[:, 4] = 1
    g = x[:, :6].clone()
    g[1, 2:6] = torch.tensor([71.0, 165.0, 0.0, -1.0])
    h = nearer(x, g)
    d, a = error(h, g)
    assert torch.equal(h[0], g[0])
    assert (d < 8.25).all() and (a < 0.33).all()
    torch.testing.assert_close(h[:, 4:6].norm(dim=-1), torch.ones(2))


def test_frontier_retains_bounds_at_immediate_and_delayed_contact():
    x = torch.zeros(1, 15)
    state = torch.zeros(1, 3, 14, 15)
    state[:, 0, :, 2] = 5
    state[:, 1, 5:, 2] = 5
    u = torch.linspace(-1, 1, 28).reshape(1, 1, 14, 2).expand(1, 3, -1, -1).contiguous()
    v = frontier(torch.full((1, 3, 2), 0.5), u, state, x)
    assert v.shape == u.shape and torch.isfinite(v).all() and v.abs().max() <= 1
    torch.testing.assert_close(v[:, [0, 2]], u[:, [0, 2]])


def test_prefix_coordinates_hold_for_short_and_full_paths():
    from experiments.tempo.margins import pack, unpack
    from fiber.tempo.features import coordinates

    gen = torch.Generator().manual_seed(5214)
    v = torch.rand(4, 14, 2, generator=gen) * 2.0 - 1.0
    k = torch.tensor([1, 4, 13, 14])
    mask = (torch.arange(14)[None] < k[:, None])[..., None]
    axis = torch.tensor([[0.8, 0.6]]).expand(len(v), -1)
    mirror = torch.tensor([[1.0, -1.0]]).expand(len(v), -1)
    w = pack(coordinates(v, axis, mirror), k)
    torch.testing.assert_close(unpack(w, k, axis, mirror), v * mask, atol=3.0e-6, rtol=1.0e-5)
    w[:, 1:] *= 3
    other = unpack(w, k, axis, mirror)
    assert other.abs().max() <= 1 and torch.equal(other * mask, other)
    torch.testing.assert_close(other.sum(-2), (v * mask).sum(-2), atol=4.0e-6, rtol=1.0e-5)


def test_margin_goal_is_supported_by_an_actual_pose():
    from experiments.tempo.margins import margin

    gen = torch.Generator().manual_seed(63)
    states = torch.rand(144, 6, generator=gen)
    states[:, :4] *= 210
    states[:, 4:] = torch.nn.functional.normalize(states[:, 4:], dim=-1)
    observed = states.roll(1, 0)
    alt = margin(states, observed, torch.rand(144, 6, generator=gen))
    d, t = error(alt, observed)
    assert d.max() < 8.25 and t.max() < 0.33
