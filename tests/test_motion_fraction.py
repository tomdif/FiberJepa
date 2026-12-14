"""Check symmetry, padding, sensory boundaries and the sparse observation schedule."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.packing import coupling_fit, height_fit, memory_study, object_memory
from fiberjepa import coupling


def test_arbitrary_horizontal_rigid_change_of_frame():
    g = torch.Generator().manual_seed(433)
    x = torch.randn(3, 4, generator=g)
    v = torch.randn(3, 11, 7, generator=g)
    n = torch.tensor([11, 7, 4])
    m = coupling.Coupling().eval()
    a = m(x, v, n)
    theta = 0.816
    c, s = math.cos(theta), math.sin(theta)
    r = torch.tensor([[c, s], [-s, c]])
    shift = torch.tensor([1.0, -1.5])
    x[:, :2] = x[:, :2] @ r + shift
    x[:, 3] += theta
    v[:, :, :2] = v[:, :, :2] @ r + shift
    v[:, :, 3:5] = v[:, :, 3:5] @ r
    b = m(x, v, n)
    torch.testing.assert_close(b.fraction, a.fraction)
    torch.testing.assert_close(b.pose[:, :2], a.pose[:, :2] @ r + shift)
    torch.testing.assert_close(b.pose[:, 2], a.pose[:, 2])
    torch.testing.assert_close(b.pose[:, 3], a.pose[:, 3] + theta)
    assert not b.fraction[2, 3:].any()
    for i, size in enumerate(n):
        out = m(x[i : i + 1], v[i : i + 1, :size], n[i : i + 1])
        torch.testing.assert_close(b.pose[i], out.pose[0])


def test_embedding_symmetric_and_static_motion():
    x = torch.rand(2, 4)
    a = coupling.embedding(x)
    y = x.clone()
    y[:, 3] += math.pi / 2
    torch.testing.assert_close(a, coupling.embedding(y))
    m = coupling.Coupling()
    path = torch.rand(2, 1, 7).expand(-1, 8, -1)
    torch.testing.assert_close(m(x, path, torch.tensor([8, 5])).pose, x)
    with pytest.raises(ValueError):
        m(x, path, torch.tensor([8, 1]))
    with pytest.raises(ValueError):
        coupling.wrist(torch.empty(7, 20))


def test_ablations_remove_only_the_requested_information():
    a = torch.rand(3, 7, 7)
    b = coupling_fit.inputs(a, "position")
    assert (b[..., 5] == 1.5).all() and not b[..., 6].any()
    torch.testing.assert_close(a[..., :5], b[..., :5])
    torch.testing.assert_close(coupling_fit.inputs(a, "no_touch")[..., :6], a[..., :6])
    torch.testing.assert_close(coupling_fit.inputs(a, "no_aperture")[..., 6], a[..., 6])
    assert coupling_fit.inputs(a, "full") is a


def test_missing_pose_and_grasp_controls():
    source = np.array([0.55, 0.22, 0.06, 0.1])
    goal = np.array([0.37, 0.1, 0.02, 0.2])
    np.testing.assert_array_equal(
        object_memory.predict("checked", source, None, goal, True), source
    )
    np.testing.assert_array_equal(object_memory.predict("intent", source, None, goal, True), goal)
    with patch.object(object_memory, "transfer", return_value=source) as fn:
        object_memory.predict("full", source, None, goal, True)
        fn.assert_called_once_with("full", source, None)
    memory = np.ones((8, 5))
    old = memory.copy()
    x = object_memory.update(np.zeros(1), 8, memory, 2, goal)
    np.testing.assert_array_equal(x[2, :4], goal)
    assert not x[:, 4].any()
    np.testing.assert_array_equal(memory, old)
    for confidence in (-1.0, 1.0):
        y = memory.copy()
        y[2, -1] = confidence
        with patch.object(object_memory.seams, "measure", return_value=y):
            z = object_memory.update(np.ones(1), 8, memory, 2, goal)
            np.testing.assert_array_equal(z[2, :4], old[2, :4])


def test_sampling_and_images():
    assert [i for i in range(-1, 12) if memory_study.schedule(i, 4)] == [-1, 0, 4, 8]
    x = torch.zeros(5, 4)
    y = x.clone()
    y[:, 2] = torch.tensor([1.0, -1.0, -1.0, 0.0, 0.0])
    ids = height_fit.groups(x, y)
    ix = height_fit.sample(ids, 96)
    assert [len(k) for k in height_fit.groups(x[ix], y[ix])] == [32] * 3
    with pytest.raises(ValueError):
        height_fit.sample(ids, 95)
    height_fit.verify()
