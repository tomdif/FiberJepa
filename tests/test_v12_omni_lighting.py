"""Physical and implementation checks for the self-supervised illumination experiments."""

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_day_color as color
from experiments.multimodal import omni_v12_illumination as enc
from experiments.multimodal import omni_v12_shadow_rays as rays
from experiments.multimodal import omni_v12_shadow_scenes as scenes
from experiments.multimodal.omni_v12_way_guide import Guide


def test_plane_vertical_step_and_rotations():
    h = np.zeros((31, 37))
    h[12:16, 11:15] = 4.0
    lit = rays.visible(h, 1.0)
    expected = np.ones_like(h, dtype=bool)
    expected[12:16, 15:19] = False
    np.testing.assert_array_equal(lit, expected)
    a = np.full((*h.shape, 3), 160.0)
    source = [(k, 45.0) for k in range(4)]
    r, f = rays.render(h, a, source, 5)
    np.testing.assert_array_equal(f[0, ..., 0] == 32, ~expected)
    for j, view in enumerate(f):
        np.testing.assert_array_equal(rays.rot(view[..., 0], j) == 160, rays.visible(rays.rot(h, j), 1))
    est = rays.infer(r, f, source, 4.0)
    assert est.shape == h.shape and est[12, 14] == pytest.approx(14.0)
    assert not np.any(est[h == 0])


def test_scale_is_explicit():
    h = np.zeros((31, 37))
    h[11:22, 15:17] = 7.0
    a = np.full((*h.shape, 3), 145.0)
    c = [(k, t) for k in range(4) for t in [24, 42, 64]]
    ref, f = rays.render(h, a, c, 10)
    x = rays.infer(ref, f, c, 2.0)
    assert x.max() > 0.0
    np.testing.assert_allclose(rays.infer(ref, f, c, 6.0), 3 * x, rtol=1e-7, atol=1e-7)
    assert not rays.infer(ref, np.broadcast_to(ref, f.shape), c, 2.0).any()
    with pytest.raises(ValueError):
        rays.infer(ref, f, c, 0.0)
    with pytest.raises(ValueError):
        rays.infer(ref, f[:-1], c, 4.0)
    for a in (-1, 0, 90, 91):
        with pytest.raises(ValueError):
            rays.slope(a)


def test_different_heights_identical_without_shadow():
    for kind in scenes.KINDS:
        target, a = scenes.produce(5, "uncast", kind)
        j, b = scenes.produce(5, "moving", kind)
        assert j == target and np.array_equal(a[:, 0], b[:, 0])
        assert np.all(a[1:] == a[1])
        assert not np.array_equal(b[1], b[-1])


def test_color_shift_keeps_clean_images_and_repeats():
    x = np.full((88, 112, 3), 123, np.uint8)
    assert color.disturb(x, "clean", 2, 4) is x
    for k in ["cast", "moving"]:
        y = color.disturb(x, k, 2, 4)
        assert not np.array_equal(x, y) and y.dtype == np.uint8 and y.shape == x.shape
        np.testing.assert_array_equal(y, color.disturb(x, k, 2, 4))
    assert not np.array_equal(color.disturb(x, "moving", 2, 4), color.disturb(x, "moving", 2, 14))
    with pytest.raises(ValueError):
        color.disturb(x, "unknown", 0, 0)


def test_pose_vectors_and_shape_guards():
    p = enc.directions([(k, 30.0) for k in range(4)])
    torch.testing.assert_close(torch.linalg.vector_norm(p, dim=1), torch.ones(4))
    torch.testing.assert_close(p[:, 2], torch.full((4,), 0.5))
    torch.testing.assert_close(p[0, :2], -p[2, :2])
    with pytest.raises(ValueError):
        enc.directions([(0, 90.0)])
    net = enc.Illuminate()
    with pytest.raises(ValueError):
        net.fuse(torch.empty(1, 2, 64, 8, 8), p[None])
    with pytest.raises(ValueError):
        net.forecast(torch.empty(1, 48, 8, 8), p)


def test_unordered_light_set_and_query_independence():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2884)
        net = enc.Illuminate().eval()
        views = torch.randn(2, 4, 64, 9, 9)
        p = enc.directions([(k, 39.0) for k in range(4)])[None].expand(2, -1, -1)
        z = net.fuse(views, p)
        assert z.shape == (2, 48, 9, 9)
        torch.testing.assert_close(z, net.fuse(views.flip(1), p.flip(1)))
        torch.testing.assert_close(z, net.fuse(views.repeat(1, 2, 1, 1, 1), p.repeat(1, 2, 1)))
        assert (net.fuse(views, p.flip(1)) - z).abs().max() > 1.0e-4
        old = z.detach().clone()
        a = net.forecast(z, p[:, 0])
        b = net.forecast(z, p[:, 1])
        torch.testing.assert_close(z, old)
        assert a.shape == (2, 64, 9, 9) and not torch.equal(a, b)
        torch.testing.assert_close(a, net(views, p, p[:, 0]))


def test_target_has_no_gradient_and_no_cross_view_leakage():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(118)
        net = enc.Illuminate()
        frozen = Guide().encoder.eval()
        r = torch.randint(40, 200, (1, 64, 64, 3), dtype=torch.uint8)
        f = torch.randint(30, 200, (1, 3, 64, 64, 3), dtype=torch.uint8)
        a = enc.features(frozen, r, f)
        assert a.shape == (1, 3, 64, 28, 28) and not a.requires_grad
        f[:, 2] = 0
        b = enc.features(frozen, r, f)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        assert not torch.equal(a[:, 2], b[:, 2])
        p = enc.directions([(i, 30.0) for i in range(3)])
        y = net(a[:, :2], p[None, :2], p[None, 2])
        (y - a[:, 2]).square().mean().backward()
        assert all(w.grad is None for w in frozen.parameters())
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
