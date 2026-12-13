"""Regression tests for truncated backpropagation through the contact model."""

import pytest
import torch

from experiments.shared.rollout_loss import forecast
from fiber.shared.interaction import SHAPE
from fiber.shared.local import Local


def example():
    rng = torch.Generator().manual_seed(701)
    steps = 0.03 * torch.randn(4, 25, 2, generator=rng)
    measured = 0.1 * torch.randn(4, 25, 6, generator=rng)
    measured[..., 4] = 1
    ctx = torch.rand(4, SHAPE, generator=rng)
    ctx[:, 0] = 0.21
    return measured, ctx, steps


def test_continuous_is_ordinary_forward_and_blind_to_future():
    model = Local().eval()
    z, c, u = example()
    expected = model.rollout(z[:, 0], c, z[:, :1, :2] + u.cumsum(1), training=True)
    actual = forecast(model, z, c, u, True)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    z[:, 1:] = float("nan")
    repeat = forecast(model, z, c, u, True)
    assert all(torch.equal(a, b) for a, b in zip(actual, repeat, strict=True))
    with pytest.raises(ValueError):
        forecast(model, z[:, :23], c, u, True)


def test_gradient_stops_after_five_but_values_continue():
    class Sum:
        def step(self, z, c, x, v):
            out = z.clone()
            out[:, 2] = z[:, 2] + v[:, 0] + 1
            return out, v + 1, out[:, :3]

    z, c, u = example()
    z = z.requires_grad_()
    path, _ = forecast(Sum(), z, c, u, True)
    assert torch.allclose(path[:, -1, 2], z[:, 0, 2] + sum(range(1, 26)))
    early = torch.autograd.grad(path[:, 4, 2].sum(), z, retain_graph=True)[0]
    late = torch.autograd.grad(path[:, 5:, 2].sum(), z)[0]
    assert early[:, 0, 2].eq(1).all()
    assert late.eq(0).all()


def test_restart_matches_five_independent_sequences():
    model = Local().eval()
    z, c, u = example()
    predicted, _ = forecast(model, z, c, u, False)
    for j in range(0, 25, 5):
        xy = z[:, j : j + 1, :2] + u[:, j : j + 5].cumsum(1)
        a = model.rollout(z[:, j], c, xy, training=True)[0]
        torch.testing.assert_close(predicted[:, j : j + 5], a, atol=3e-6, rtol=1e-5)
