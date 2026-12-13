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


def test_stance_memory_reprojects_while_the_edge_is_out_of_view():
    from experiments.behavior.perception import Radio
    from experiments.behavior.stance import Approach, frame

    target = Radio(np.array([1.10, 0.15]), np.array([-1.0, 0.0]), [0.196, 0.035], 44, None)
    points = target.center + np.array([[-0.45, 0.0], [-0.45, 0.27], [-0.45, -0.27]])
    nav = Approach()
    original = nav.update(points, target)
    assert original.shape == (3, 2)
    target.normal = np.array([0.0, -1.0])
    moved = nav.update(None, target)
    transform = frame(np.array([0.0, 1.0]))
    np.testing.assert_allclose(original @ transform.T, moved, atol=1e-12)
    # The handle is nearly symmetric. Flipping its estimated front should
    # not overwrite the table history, which uses an unoriented axis.
    target.normal *= -1
    np.testing.assert_allclose(nav.update(None, target), moved)


def test_stance_clearance_envelope_is_relative_to_the_radio():
    from experiments.behavior.stance import envelope

    pts = np.array([[-0.51, 0.0], [-0.3, 0.1], [0.0, -0.26]])
    direction = np.eye(2)
    np.testing.assert_allclose(envelope(pts, direction, 0.2), [0.71, 0.46])
    np.testing.assert_allclose(envelope(pts[:0], direction, 0.2), [0, 0])


def test_blocked_sidestep_uses_target_relative_progress():
    from experiments.behavior.perception import Radio
    from experiments.behavior.stance import Approach

    t = Radio(np.array([1.55, 0.0]), np.array([-0.62, -0.7846]), [0.19, 0.035], 44, None)
    xx, yy = np.mgrid[-1.3:0.1:0.04, -0.18:0.48:0.04]
    patch = np.stack((xx.ravel(), yy.ravel()), 1) + t.center
    nav = Approach()
    commands = []
    for i in range(15):
        commands.append(nav.navigate(patch, t, t.normal, 0, 6, lambda *v: None))
    assert nav.detours == 1 and nav.committed > 0
    assert commands[5][1] * commands[-1][1] < 0


def test_inaccessible_stationary_pose_triggers_sidestep():
    from experiments.behavior.perception import Radio
    from experiments.behavior.stance import Approach

    t = Radio(np.array([0.836, 0.0]), np.array([0.78, 0.62]), [0.19, 0.035], 44, None)
    xx, yy = np.mgrid[-0.5:0.60:0.04, -0.75:0.75:0.04]
    patch = np.stack((xx.ravel(), yy.ravel()), 1) + t.center
    nav = Approach()
    commands = [nav.navigate(patch, t, t.normal, 0, 6, lambda *v: None) for _ in range(15)]
    assert all(np.isfinite(a).all() for a in commands)
    assert nav.detours == 1 and abs(commands[-1][1]) > 0.19


def test_tilted_stance_tracks_the_arm_selected_from_each_side():
    from experiments.behavior.stance import angled_reach, reach

    table = Path("benchmarks/behavior")
    a = np.loadtxt(table / "tilted.csv", skiprows=1, delimiter=",")

    def extent(x):
        v = (x[:, 2] < 0.009) & (x[:, 3] > 0.1) & (x[:, 4] < 0.035) & (x[:, 5] > -0.15)
        return x[v, 1].max(initial=0.62)

    b = np.loadtxt(table / "reach.csv", skiprows=1, delimiter=",")
    assert len(a) == 850 and len(b) == 325
    for t in range(-180, 181, 15):
        phi = np.deg2rad(t)
        c, s = np.cos(phi), np.sin(phi)
        r, side = angled_reach(c, s)
        assert side in (-0.5, 0.5)
        grid = a[(a[:, 0] == t) & (a[:, 6] == side)]
        np.testing.assert_allclose(r, extent(grid))
        np.testing.assert_allclose(reach(c, s), extent(b[b[:, 0] == t]) - (0.025 if t == 60 else 0))
    assert angled_reach(-1.0, 0.0)[0] > 0.96


def test_oblique_approach_puts_a_shoulder_closer_to_the_button():
    pytest.importorskip("scipy")
    from experiments.behavior.motion import arm_side
    from experiments.behavior.perception import Radio
    from experiments.behavior.reach import check_pose

    centered = check_pose(150, 0.95)
    angled = check_pose(150, 0.95, 0.5)
    assert centered[2] > 0.025 and angled[2] < 0.009
    for side in (1, -1):
        r = Radio(np.array([0.85, 0.40 * side]), np.array([-1.0, -0.18 * side]), None, 0, None)
        assert arm_side(r) == side


def test_boundaries_and_response_of_actual_reach_candidates():
    pytest.importorskip("scipy")
    from experiments.behavior.motion import bounds, candidates, waypoints
    from experiments.behavior.perception import Radio
    from experiments.behavior.policy import HOME

    r = Radio(np.array([0.731, 0.0]), np.array([-0.8, 0.6]), None, 0, None)
    via = waypoints(MODEL["left"], r, 1, -0.0075)
    gains = np.linspace(0.08, 0.70, 10)
    start = commanded(HOME, "left")
    paths = candidates(start, via, gains, 32, 1)
    assert paths.shape == (32, 333, 10)
    lo, hi = bounds(1)
    assert (paths >= lo - 1.0e-8).all() and (paths <= hi + 1.0e-8).all()
    last = response(start, paths, gains)[:, -1]
    np.testing.assert_allclose(last, np.broadcast_to(last[0], last.shape), atol=1.0e-9)
    assert paths[:, 102].std(0).max() > 0.02


def test_policy_uses_the_requested_chunk_and_ignores_extra_observations():
    pytest.importorskip("websockets.asyncio.server")
    pytest.importorskip("msgpack")
    from experiments.behavior.server import CHUNK, HEAD, STATE, step

    class Mini:
        def act(self, state, rgb, depth, n):
            return np.broadcast_to(state[:1], (n, 23)) + np.arange(n)[:, None]

    obs = {
        STATE: np.zeros((3, 61)),
        HEAD + "rgb": np.zeros((3, 1)),
        HEAD + "depth_linear": np.zeros((3, 1)),
        CHUNK: 6,
        "task": object(),
        "instance_idx": object(),
    }
    out = step([Mini() for _ in range(3)], obs)
    assert out["action_chunk"].shape == (3, 6, 23)
    assert np.array_equal(out["action"], out["action_chunk"][:, 0])
    with pytest.raises(ValueError, match="chunk"):
        step([Mini() for _ in range(3)], dict(obs, **{CHUNK: 0}))


def test_soft_pitch_prior_is_only_an_option_at_longer_range():
    pytest.importorskip("scipy")
    from experiments.behavior.reach import check_pose
    from experiments.behavior.stance import relaxed_reach

    old, new = [check_pose(155, 1.07, 0.0, flex=k) for k in (False, True)]
    assert old[2] > 0.10 and new[2] < 0.002 and new[3] > 0.65
    table = Path("benchmarks/behavior/relaxed.csv")
    rows = np.loadtxt(table, delimiter=",", skiprows=1)
    for t in range(-180, 181, 15):
        _, d, e, s, b, c = rows[rows[:, 0] == t].T
        ok = (e < 0.006) & (b < 0.018) & (s > 0.29) & (c > 0.12)
        angle = np.deg2rad(t)
        used = relaxed_reach(np.cos(angle), np.sin(angle))
        assert 0.68 <= used <= min(1.17, d[ok].max()) + 1.0e-6
