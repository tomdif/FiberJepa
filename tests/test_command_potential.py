"""Tiny checks for the geometry, correction and sensor readouts. No downloads."""

from copy import deepcopy

import pytest
import torch

from fiberjepa import integral, locations, moments, potential, tangent


def test_masked_spatial_and_signed_features():
    grid = moments.coordinates(2, 2)
    mask = torch.tensor([[True, True, True, True], [True, False, True, False], [False] * 4])
    x = torch.tensor(
        [[0.0, 1.0, 0.0, 1.0], [1.0, float("nan"), -1.0, float("nan")], [float("nan")] * 4]
    )[..., None]
    a = moments.moments(x, mask, grid)
    torch.testing.assert_close(
        a[:, :, 0], torch.tensor([[0.5, 0.5, 0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    )
    b = locations.centers(x, mask, 2, 2)
    assert b.shape == (3, 4) and torch.isfinite(b).all()
    assert b[0, 0] > 0 and b[1, 1] < 0
    torch.testing.assert_close(b[:, :2], -b[:, 2:])
    assert torch.count_nonzero(b[-1]) == 0
    torch.testing.assert_close(
        locations.centers(torch.ones_like(x), mask, 2, 2), torch.zeros_like(b)
    )
    with pytest.raises(ValueError):
        locations.centers(x, mask, 2, 3)
    with pytest.raises(ValueError):
        locations.centers(x, mask, 2, 2, gain=0)
    with pytest.raises(ValueError):
        moments.moments(x, mask.long(), grid)


def test_path_is_composable_without_an_absolute_origin():
    v = torch.randn(3, 9, 11, generator=torch.Generator().manual_seed(828))
    a, b, c = v
    chart = potential.Potential(11, axes=3, hidden=8)
    torch.testing.assert_close(chart.between(a, b) + chart.between(b, c), chart.between(a, c))
    torch.testing.assert_close(chart.between(a, b), -chart.between(b, a))
    x = chart(a)
    scores = chart.rank(x, torch.stack([x - 1, x, x + 1], 1))
    assert (scores.argmax(1) == 1).all()
    with pytest.raises(ValueError):
        chart(torch.ones(8))
    with pytest.raises(ValueError):
        potential.Potential(4, hidden=-1)


def test_first_moment_not_changed_by_static_background():
    g = torch.Generator().manual_seed(40)
    background = torch.randn(1, 9, 13, 3, generator=g, dtype=torch.float64)
    x = torch.zeros_like(background)
    x[:, 3, 5, 1] = 1.0
    y = torch.roll(x, (3, 2), (1, 2))
    m = integral.integrals
    delta = m(y) - m(x)
    torch.testing.assert_close(delta, m(y + background) - m(x + background))
    expected = torch.zeros_like(delta)
    expected[0, 4:6] = x.new_tensor([2 * 2 / 12, 3 * 2 / 8]) * (9 / (9 * 13)) ** 0.5
    torch.testing.assert_close(delta, expected)
    with pytest.raises(ValueError):
        m(y, permutation=torch.zeros(9 * 13, dtype=torch.long))
    z = m(torch.ones(2, 1, 7, 1))
    assert torch.equal(z, torch.tensor([[1.0, 0.0, 0.0] * 3] * 2))


def test_linear_robust_fit_and_repeated_rows():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
    y = x @ torch.tensor([[2.0, 1.0], [1.0, -2.0]])
    a, trace = integral.fit_map(x, y, (2, 2))
    x1 = torch.cat([x[:2].repeat(5, 1), x[2:]])
    y1 = torch.cat([y[:2].repeat(5, 1), y[2:]])
    b, _ = integral.fit_map(x1, y1, (10, 2))
    torch.testing.assert_close(a, b)
    assert (torch.diff(trace[:, 0]) <= 1.0e-10).all()
    torch.testing.assert_close(x.double() @ a, y.double(), atol=0.001, rtol=0)
    with pytest.raises(ValueError):
        integral.fit_map(x, y, (2, 3))


def test_folding_a_filter_preserves_predictions_and_dimensions():
    g = torch.Generator().manual_seed(7827)
    a = tangent.Transverse(12, 7, raw=3).double()
    x = torch.randn(22, 15, generator=g, dtype=torch.float64)
    z = tangent.homogeneous(x[:, :12])
    p = tangent.attenuator(z[:5], 1.0e-3)
    b = deepcopy(a)
    b.fold(p)
    torch.testing.assert_close(a(x, z @ p), b(x))
    torch.testing.assert_close(b(x[:11]) - b(x[11:]), b.between(x[11:], x[:11]))
    assert (z[:5] @ p).norm() < 0.01 * z[:5].norm()
    torch.testing.assert_close(p, p.T)
    with pytest.raises(ValueError):
        b.fold(torch.eye(5))
    with pytest.raises(ValueError):
        tangent.attenuator(x, -0.05)


def test_cross_view_gradients_use_both_predictions():
    data = [torch.randn(8, 2, requires_grad=True) for _ in range(4)]
    y = torch.ones(8, 2)
    paired, parts = potential.training_loss(*data, y, y)
    direct, baseline = potential.training_loss(*data, y, y, direct=True)
    torch.testing.assert_close(parts[::2], baseline[::2])
    assert not torch.isclose(paired, direct)
    linked = torch.autograd.grad(parts[1], data[1])[0]
    assert linked.abs().max() > 0
    assert torch.count_nonzero(torch.autograd.grad(baseline[1], data[1])[0]) == 0
