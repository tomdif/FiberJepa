"""Appearance symmetries, negative controls and command audit fixtures. No datasets."""

import numpy as np
import pytest
import torch

from experiments.multimodal import compose_eval as ev
from experiments.multimodal import compose_report as scores
from experiments.multimodal import compose_world as world
from experiments.multimodal import contrast_world as cw
from experiments.packing.supports import project
from fiberjepa import contrast, registration


def signal():
    torch.manual_seed(2)
    shape = (5, 2, 24, 24, 1)
    field = torch.zeros(*shape)
    field[:, 0, 5:10, 6:9] = 1.0
    field[:, 1, 7:12, 13:16] = 1.0
    origin = torch.rand(5, 3)
    axis = torch.rand(5, 3) * 2 - 1
    return field, origin, axis


def test_pair_invariants_and_symmetry():
    t, b, c = signal()
    x = contrast.restore(t, b, c)
    h, base, axis = contrast.encode(x)
    torch.testing.assert_close(h, t)
    torch.testing.assert_close(contrast.restore(h, base, axis), x)
    torch.testing.assert_close(contrast.encode(1 - x.flip(-1))[0], h)
    torch.testing.assert_close(contrast.encode(x * 0.38 + 0.52)[0], h)
    v = contrast.moments(h)
    assert (v > 0).all()
    torch.testing.assert_close(v[:, 0] / v[:, 1], torch.full((5,), 3.5))
    torch.testing.assert_close(contrast.moments(contrast.encode(x.flip(1))[0]), -v)
    mono = contrast.encode(x.mean(-1, keepdim=True))[0]
    torch.testing.assert_close(mono, t)
    assert all(v.shape == (3,) for v in contrast.calibration(b, c))


def test_static_and_invalid_fields():
    t, b, c = signal()
    assert not contrast.encode(t[:, 0:1].expand_as(t))[0].any()
    with pytest.raises(ValueError):
        contrast.coordinates(t[:, :1])
    with pytest.raises(ValueError):
        contrast.encode(t * float("nan"))
    with pytest.raises(ValueError):
        contrast.calibration(b, c * 0)
    with pytest.raises(ValueError):
        contrast.restore(t, b, c[:3])
    with pytest.raises(ValueError):
        contrast.moments(b)


def test_masked_registration():
    torch.manual_seed(8)
    a = torch.rand(4, 24, 20, 3)
    shifts = np.array([[1, 0], [0, 0], [-3, 2], [2, -1]])
    b = torch.from_numpy(cw.displace(a.numpy(), shifts))
    fixed, estimate = registration.stabilize(torch.stack([a, b], 1))
    torch.testing.assert_close(estimate, torch.from_numpy(shifts))
    torch.testing.assert_close(fixed[:, 0], fixed[:, 1])
    x = torch.ones_like(fixed)
    assert not registration.stabilize(x)[1].any()
    with pytest.raises(ValueError):
        registration.stabilize(x, radius=20)
    with pytest.raises(ValueError):
        registration.stabilize(x.byte())


def test_design_and_arms():
    w = world.design()
    y = w["commands"].mean(1)
    v = ev.AXES[np.arange(len(y)) % 4]
    q = ev.add(y, v)
    assert np.max(np.linalg.norm(q, axis=-1)) < world.MAX_SPEED
    np.testing.assert_allclose(q, y + v * world.OFFSET)
    np.testing.assert_allclose(ev.add(5 * v, v), v * world.MAX_SPEED)
    assert len(np.unique(w["permutation"])) == len(y)
    np.testing.assert_array_equal(ev.nearest(0.1 * v), v)
    assert set(ev.PRIMARY).issubset(ev.METHODS)


def test_paired_trials():
    g = np.array([0, 0, 0, 2])
    x = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], np.float64)
    ci = scores.paired(x, g, 391, draws=500)
    np.testing.assert_array_equal(ci, [[0, 1], [0, 1]])
    np.testing.assert_array_equal(scores.paired(x[:3], g[:3], 8, 200), [[1, 1], [0, 0]])


def test_supported_levels():
    x = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.06], [0.002, -0.001, 0.1], [0.003, 0.001, 0.17]])
    before = x.copy()
    y = project(x)
    np.testing.assert_array_equal(before, x)
    np.testing.assert_array_equal(y[:3], x[:3])
    np.testing.assert_allclose(y[-1], [0.003, 0.001, 0.14])
    np.testing.assert_array_equal(project(y), y)
    np.testing.assert_array_equal(project(x[::-1]), y[::-1])
    x[-1, 0] = 0.12
    np.testing.assert_array_equal(project(x), x)
    with pytest.raises(ValueError):
        project(x[:, 1:])
