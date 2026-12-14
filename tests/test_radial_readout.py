"""The local correction is common across inputs, with no lookup by stream ID."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.multimodal import radial_world as world
from fiberjepa.radial import RadialHeading


def demo():
    y = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
    return RadialHeading(
        torch.eye(2, dtype=y.dtype), torch.zeros(2, dtype=y.dtype), 4 * y, y, 4.0, 0.25
    )


def test_stationary_map_is_the_explicit_gaussian_weighted_sum():
    h = demo()
    z = torch.tensor([[1.0, 2.0], [4.0, 0.0], [-10.0, 1.0]], dtype=torch.float64)
    r = torch.exp((h.radius2 - (z[:, None] - h.centers).square().sum(-1)) / (2 * h.variance))
    expect = (z + r @ h.directions) / (1 + r.sum(-1, keepdim=True))
    torch.testing.assert_close(h(z), expect)
    torch.testing.assert_close(h(z[-1]), z[-1], atol=1e-7, rtol=0)
    torch.testing.assert_close(h(z[1]), z.new_tensor([1.0, 0.0]), atol=0.002, rtol=0)
    assert h.mixture(h.project(z)[1]).sum(-1).allclose(z.new_ones(3))
    torch.testing.assert_close(h(z.view(1, 3, 2))[0], expect)


def test_permute_anchor_pairs_and_change_global_coordinates():
    rule = demo()
    z = torch.randn(11, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(807))
    p = [1, 0, 3, 2]
    other = replace(rule, centers=rule.centers[p], directions=rule.directions[p])
    torch.testing.assert_close(rule(z), other(z))
    r = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    t = torch.tensor([2.0, 3.0], dtype=r.dtype)
    rotated = replace(
        rule,
        centers=rule.centers @ r + t,
        weight=r.T @ rule.weight,
        bias=rule.bias - t @ r.T @ rule.weight,
    )
    torch.testing.assert_close(rule(z), rotated(z @ r + t))
    assert torch.isfinite(rule(torch.tensor([[600.0, -1000.0]], dtype=torch.float16))).all()


def test_development_statistics_and_continuity_across_radius():
    h = demo()
    u = h.directions
    x = torch.stack([torch.cat([u + eps, 4 * u], 0) for eps in (-0.25, 0.25)])
    head = RadialHeading.fit(x, u.repeat(2, 1), 4, sharpness=8)
    assert head.radius2 == pytest.approx((0.125 + 9) / 2)
    assert head.variance == pytest.approx(0.125 / 8)
    v = torch.tensor([[2.0, 0.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(h, v.unsqueeze(0))
    z = h.mixture(h.project(v)[1])
    torch.testing.assert_close(z[:, 0], z[:, 1])
    with pytest.raises(ValueError):
        RadialHeading.fit(x[:, :4], u, 4)
    with pytest.raises(ValueError):
        RadialHeading.fit(torch.cat((x[:, :4], x[:, :4]), 1), u.repeat(2, 1), 4)
    with pytest.raises(ValueError):
        replace(h, variance=float("nan"))
    with pytest.raises(ValueError):
        replace(h, directions=2 * u)
    with pytest.raises(ValueError):
        h(torch.ones(3, 4))


def test_shuffled_subsets_curves_and_rotations_are_identifiable():
    p = world.programs()
    np.testing.assert_array_equal(p[1, :, ::-1], p[2])
    u = world.headings()
    np.testing.assert_allclose(p[1].mean(1), 0.8 * u, atol=1e-6)
    np.testing.assert_allclose(p[2].mean(1), 0.8 * u, atol=1e-6)
    cases = list(world.cases())
    x = np.stack([q[1] for q in cases])
    assert len(np.unique(x, axis=0)) == world.COUNT
    d = dict(
        state=x,
        order=np.stack([q[-1] for q in cases]),
        trajectory=x[:, None, None, None] + 5 * p.cumsum(2),
    )
    for n in (16, 32):
        order, success = world.trials(d, n)
        assert order.shape == (len(x), n)
        np.testing.assert_array_equal(success.sum(-1), 1)
        np.testing.assert_array_equal(success.argmax(1), order // (32 // n))
