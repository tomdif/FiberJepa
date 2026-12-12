"""Simulator-free tests for the R1Pro public-data pilot."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.behavior.forecast import (
    coefficients,
    commanded,
    encode,
    estimate,
    features,
    observe,
    project_paths,
    response,
)
from experiments.behavior.geometry import depth_points, head_pose, project
from experiments.behavior.perception import handle, left
from experiments.behavior.response import forward

MODEL = json.loads(Path("benchmarks/behavior/response.json").read_text())


def test_camera_signs_roundtrip():
    s = np.zeros(61)
    s[53:56] = [1.025, -1.45, -0.47]
    pose = head_pose(s, MODEL)
    x = np.array([55, 614, 263])
    y = np.array([211, 520, 273])
    pts = depth_points(y, x, np.array([0.9, 0.7, 1.2]), pose)
    np.testing.assert_allclose(project(pts, pose), np.column_stack([x, y]), atol=1e-9)
    assert pose[1][2, 2] > 0


@pytest.mark.parametrize("arm", ["left", "right"])
def test_action_and_observation_agree(arm):
    s = np.arange(61)
    u = np.arange(23)
    q = observe(s, arm)
    np.testing.assert_array_equal(q[:3], [53, 54, 55])
    a = commanded(u, arm)
    np.testing.assert_array_equal(a[:3], [3, 4, 5])
    assert a[3] == (7 if arm == "left" else 15)
    assert q[3] == (3 if arm == "left" else 28)
    p, r = forward(np.stack([q, q]), MODEL[arm])
    np.testing.assert_allclose(np.linalg.det(r), 1)
    np.testing.assert_allclose(encode(q, MODEL[arm])[:3], p[0])


def test_projected_actuator_response():
    rng = np.random.default_rng(985)
    q = rng.normal(size=10)
    u = rng.normal(size=(32, 65, 10))
    a = rng.uniform(0.17, 0.8, size=10)
    selected = project_paths(u, u[0], a)
    end = response(q, selected, a)[:, -1]
    np.testing.assert_allclose(end, np.broadcast_to(end[0], end.shape), atol=2e-12)
    np.testing.assert_allclose(end[0], (coefficients(a, 65) * u[0]).sum(0) + q * (1 - a) ** 65)
    assert np.std(selected[:, 20, 0]) > 0.4


def test_prediction_does_not_read_later_commands():
    rng = np.random.default_rng(32)
    q = rng.normal(size=10)
    commands = rng.normal(size=(10, 10))
    a = rng.uniform(0.2, 0.7, size=10)
    h = features(q, commands, response(q, commands, a))
    assert h.shape == (10, 50)
    w = dict(left_gain=a)
    for i, (d, e) in enumerate([(50, 96), (96, 96), (96, 10)]):
        w[f"left_W{i}"] = rng.normal(0, 0.01, (d, e))
        w[f"left_b{i}"] = rng.normal(0, 0.1, e)
    before = estimate(q, commands, w, "left")
    commands[5:] = 0
    after = estimate(q, commands, w, "left")
    np.testing.assert_array_equal(before[:5], after[:5])
    assert not np.array_equal(before[5:], after[5:])


def test_ignore_floor_and_fit_handle():
    v = np.array([0.8, 0.6])
    c = np.array([0.72, 0.14])
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 40), np.linspace(-0.016, 0.016, 8))
    pt = c + x.reshape(-1, 1) * v + y.reshape(-1, 1) * left(v)
    full = np.vstack([np.c_[pt, np.full(len(pt), 0.65)], np.zeros((1800, 3))])
    center, n, extent, count = handle(full)
    np.testing.assert_allclose(center, c)
    np.testing.assert_allclose(extent, [0.2, 0.032])
    assert abs(n @ v) < 1e-10
    assert count == len(pt) and handle(full[-1800:]) is None
