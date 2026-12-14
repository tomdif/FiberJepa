"""Synthetic fixtures for the geometry experiments. No speech, simulator or weights required."""

from itertools import permutations

import numpy as np
import pytest
import torch

from experiments.multimodal import command_geometry as cg
from experiments.multimodal import command_transport as ct
from experiments.multimodal import compass, motor_plane, speech_world, turn_eval
from experiments.multimodal import compass_metrics as cm
from experiments.multimodal import parity_report as pr
from experiments.multimodal import transfer_eval as te
from experiments.multimodal import transfer_report as tr
from fiberjepa import compass as geom


def frame():
    rng = np.random.default_rng(11)
    q = np.linalg.qr(rng.normal(size=(19, 3)))[0]
    centers = np.column_stack((speech_world.AXES, [0.6, 0.6, -0.6, -0.6])) @ q.T + rng.normal(
        size=19
    )
    return centers, q[:, :2].T


def test_discover_without_word_names_or_fixed_origin():
    pts, act = frame()
    q = torch.from_numpy(pts)
    expected = q[list(turn_eval.ORDER[0])]
    for order in permutations(range(4)):
        c = geom.Compass.discover(pts[list(order)], act, dtype=torch.float64)
        torch.testing.assert_close(c.turn(q), expected)
        torch.testing.assert_close(c.turn(q, -1), q[list(turn_eval.ORDER[1])])
        torch.testing.assert_close(c.turn(q, 2), q[[1, 0, 3, 2]])
        assert not torch.allclose(c.turn(q, flip=False), expected)
        np.testing.assert_allclose(geom.areas(pts, act.T)[geom.CYCLES.index((0, 2, 1, 3))], 4)


def test_turn_group_and_untouched_complement():
    pts, act = frame()
    c = geom.Compass.discover(pts, act, dtype=torch.float64)
    q = torch.randn((3, 4, 19), generator=torch.Generator().manual_seed(15), dtype=torch.float64)
    for a in range(-4, 5):
        t = c.turn(q, a)
        torch.testing.assert_close(c.turn(t, -a), q, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(c.turn(t, 3), c.turn(q, a + 3))
        torch.testing.assert_close((t - c.center).norm(dim=-1), (q - c.center).norm(dim=-1))
        torch.testing.assert_close((c.encode(t) - c.encode(q)) @ c.frame.T, t - q)
    torch.testing.assert_close(c.turn(q, 2, flip=False), c.turn(q, 2))
    assert c.turn(q, 0).data_ptr() != q.data_ptr()


def test_invalid_frame_and_degenerate_measurements():
    pts, act = frame()
    with pytest.raises(ValueError, match="independent"):
        geom.anchors(pts[[1, 0, 0, 2]])
    with pytest.raises(ValueError, match="orientation"):
        geom.plane(pts, act[[0, 0]])
    with pytest.raises(ValueError, match="visit"):
        geom.Compass.ordered(pts, [0, 0, 2, 3])
    c = geom.Compass.discover(pts, act)
    with pytest.raises(ValueError, match="orthonormal"):
        geom.Compass(c.center, c.frame * 2)
    with pytest.raises(ValueError, match="width"):
        c.encode(torch.ones(20))
    with pytest.raises(ValueError, match="integer"):
        c.turn(torch.ones(19), True)


def test_interpolated_quarter_turns_are_exact_but_halves_do_not_compose():
    pts, act = frame()
    c = geom.Compass.discover(pts, act, dtype=torch.float64)
    z = torch.from_numpy(pts)
    dirs = torch.from_numpy(te.world.headings()).double()
    edited = te.interpolate(c, z, dirs)
    for i in range(4):
        torch.testing.assert_close(edited[:, 4 * i], c.turn(z, i))
    twice = te.interpolate(c, edited[:, 2], dirs)[:, 2]
    assert not torch.allclose(twice, edited[:, 4])
    torch.testing.assert_close(
        c.encode(twice)[:, :2], c.encode(edited[:, 4])[:, :2], atol=1e-6, rtol=1e-6
    )


def test_analogy_uses_only_three_others_and_direction_order():
    z = torch.tensor(speech_world.AXES)
    torch.testing.assert_close(compass.analogy(z), z)
    np.testing.assert_array_equal(cm.COMPLETE[0] @ z.numpy(), z.numpy())
    for j in range(4):
        changed = z.clone()
        changed[j] = 1000.0
        torch.testing.assert_close(compass.analogy(changed)[j], z[j])
    g = z.numpy() @ z.numpy().T
    assert cm.shape(cm.I, g)["closure"][0] == 0
    np.testing.assert_allclose(cm.shape(cm.I, g)["ratio"], 1)
    np.testing.assert_allclose(cm.shape(cm.I, g)["angle_cosine"], 0)


def test_dual_motor_projection_agrees_with_svd():
    rng = np.random.default_rng(655)
    obs = rng.normal(size=(28, 90))
    gram = obs @ obs.T
    selector = np.eye(28)[8:16]
    motor = selector @ obs
    _, s, v = np.linalg.svd(motor - motor.mean(0), full_matrices=False)
    for start in (0, 2):
        z, frac = motor_plane.project(gram, selector, start)
        y = obs @ v[start : start + 2].T
        np.testing.assert_allclose(z, y @ y.T, atol=1e-10)
        assert frac == pytest.approx((s[start : start + 2] ** 2).sum() / (s**2).sum())


def test_shuffled_program_uses_source_to_target_direction():
    order = np.array([4, 6, 3, 0, 1, 5, 7, 2])
    curves = np.repeat(speech_world.AXES, 2, axis=0)[order]
    motor = np.tile(curves, (2, 1, 1))
    masks = (speech_world.AXES[:2] @ curves.T) > 0
    world = dict(label=np.array([[0, 1]]), hit=np.tile(masks, (1, 2, 1, 1)))
    rules = te.DOOR
    v = np.empty((2, 3, 4, len(rules), 2))
    for i, perm in enumerate(turn_eval.ORDER):
        v[:, i] = speech_world.AXES[list(perm)][:, None]
    _, ok, cos = pr.doors(world, v, motor, rules)
    assert ok.all()
    np.testing.assert_allclose(cos, 1)
    # Opposite turn instructions alter both quarter-turn signs but not the half turn.
    v[:, [0, 1], :, 0] = v[:, [1, 0], :, 0]
    _, ok, _ = pr.doors(world, v, motor, rules)
    assert not ok[:, :, :2, :, 0].any()
    assert ok[:, :, 2, :, 0].all()


def test_rotated_ring_scoring_and_pixel_units():
    target = tr.target()
    headings = te.world.headings().astype(float)
    order = np.random.default_rng(4).permutation(16)
    cand = headings[order][None]
    world = dict(hit=np.eye(16, dtype=bool)[:, order][None])
    goal = headings[target][None, :, None, :, None, :]
    _, hit = tr.choices(world, goal, cand)
    assert hit.all() and hit.size == 64
    scale = np.array([2.0, 5.0])
    assert tr.angular_error(goal / scale, scale).max() < 1e-5
    np.testing.assert_array_equal(tr.angular_error(goal * 0, scale), 90)
    assert tr.BETWEEN.sum() == 12


def test_distances_remove_diagonal_preserve_negatives_and_include_identity():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(2, 6, 13))
    u, v = cg.PAIR
    delta = x[:, u] - x[:, v]
    d = cg.distances(x)
    np.testing.assert_allclose(d, (delta[0] * delta[1]).sum(-1))
    assert (d < 0).any()
    result = cg.compare(d, d)
    assert result["p"] == 1 / 720
    np.testing.assert_allclose(cg.holm([0.3, 0.04, 0.015]), [0.3, 0.08, 0.045])
    with pytest.raises(ValueError):
        cg.compare(d, np.ones(15))


def test_only_supported_landmark_directions_transfer():
    x = np.eye(6)[:5]
    y = x[:, ::-1].copy() * 3 + 0.7
    on = ct.rigid(x, y, x[3])
    assert len(on) == 120
    np.testing.assert_allclose(on[0], y[3], atol=1e-12)
    np.testing.assert_allclose(ct.rigid(x, y, x[3] + np.eye(6)[5] * 42), on, atol=1e-11)
    with pytest.raises(ValueError):
        ct.rigid(np.zeros_like(x), y, x[0])
