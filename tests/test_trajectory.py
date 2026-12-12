"""Check the offline DROID diagnostics and isolate changes to the XYZ path."""

import numpy as np
import pytest
import torch

from fiber.droid import RobotFiber, anchor_project
from fiber.trajectory import gated, groups, metrics, straight


def test_cartesian_projection_preserves_residual():
    z = torch.randn(3, 36, 7, dtype=torch.float64)
    end = torch.randn(3, 3, dtype=torch.float64)
    x = anchor_project(z, end)
    torch.testing.assert_close(x[:, :, :3].sum(1), end, atol=1e-12, rtol=0)
    torch.testing.assert_close(x[:, :, 3:], z[:, :, 3:])
    # The correction must be shared equally over steps.
    assert (x - z).std(1).amax() < 1e-12
    y = straight(x.numpy())
    np.testing.assert_allclose(y.sum(1), x.numpy().sum(1), atol=1e-12)
    np.testing.assert_array_equal(y[:, :, 3:], z.numpy()[:, :, 3:])
    np.testing.assert_allclose(y[:, :, :3].std(1), 0, atol=1e-12)
    assert not np.shares_memory(y, x.numpy())


def test_two_image_inference_does_not_depend_on_demonstration():
    m = RobotFiber().eval()
    pair = torch.randint(0, 256, (2, 2, 128, 128, 3), dtype=torch.uint8)
    with torch.no_grad():
        u = m.plan(pair)
        assert u.shape == (2, 36, 7) and torch.isfinite(u).all()
        torch.testing.assert_close(u, m.plan(pair, correction=0.0, shrink=1.0))
        assert not torch.equal(u, m.plan(pair.flip(1)))


def test_frechet_stationary_negative_and_undefined():
    a = np.zeros((5, 36, 7), dtype=np.float64)
    a[:, 0, 0] = [0, 2, 4, 0, 1]
    b = np.zeros_like(a)
    b[:, 0, 0] = [1, 2, 1, 0, 1e-9]
    scores = metrics(a, b)
    np.testing.assert_allclose(scores["skill"][:3], [0, 1, -2])
    assert np.isnan(scores["skill"][3:]).all()
    ids = np.zeros((5, 5), dtype=int)
    result = groups(scores, ids)["uniform"]
    assert result["skill"] == pytest.approx(-1 / 3)
    assert result["median"] == 0
    assert result["positive"] == 1 and result["n_defined"] == 3 and result["n"] == 5
    zeros = groups(metrics(b[3:4], b[3:4]), ids[3:4])["uniform"]
    assert zeros["skill"] is None and zeros["normalized"] is None


def test_frechet_distinguishes_shape_despite_matching_endpoint():
    b = np.zeros((1, 36, 7))
    b[0, 0, 0] = 1
    b[0, 1, 0] = -1
    a = straight(b)
    assert metrics(a, b)["end_l1"].item() == 0
    assert metrics(a, b)["skill"].item() == 0
    assert metrics(b, b)["skill"].item() == 1


def test_threshold_does_not_exclude_windows():
    a = np.ones((3, 36, 7), dtype=np.float32)
    out = gated(a, [0.0, 0.499, 0.5])
    np.testing.assert_array_equal(out[:2], 0)
    np.testing.assert_array_equal(out[2:], a[2:])
    assert a.min() == 1
    with pytest.raises(ValueError):
        gated(a, [0, 0, np.nan])
    with pytest.raises(ValueError):
        metrics(a, a[:, :-1])
