"""Synthetic images and motions. No benchmark targets or learned weights needed."""

import numpy as np
import pytest
import torch

from experiments.orbit.fit import features, flip
from fiber.orbit.model import Contact
from fiber.orbit.planner import angle, distance, inverse, trigonometry
from fiber.orbit.vision import CENTERED, COM, LABELS, ORDER, PARTS, SIZE, Track, nearest
from fiber.pro.model import rot


def render(index, theta, position, point):
    row = np.arange(224)
    xy = (row + 0.5) * SIZE - 0.5
    pts = np.stack(np.meshgrid(xy, xy), -1)
    c, s = np.cos(theta), np.sin(theta)
    local = (pts - position) @ np.array([[c, -s], [s, c]])
    cover = (
        (np.abs(local[..., None, :] - PARTS[index, :, :2]) <= PARTS[index, :, 2:]).all(-1).any(-1)
    )
    out = np.full((224, 224, 3), 255, np.uint8)
    out[cover] = [119, 136, 153]
    out[np.linalg.norm(pts - point, axis=-1) <= 15] = [65, 105, 225]
    return out


@pytest.mark.parametrize("index", range(len(LABELS)))
def test_moments_and_symmetry(index):
    p = [82, 180]
    a, b = 1.65, -2.51
    first = render(index, a, [260, 235], p)
    last = render(index, b, [180, 220], p)
    obj = Track.start(first, last)
    assert obj.label == index
    assert abs(nearest(obj.phase, a, ORDER[index]) - a) < 0.035
    assert abs(nearest(obj.target, b, ORDER[index]) - b) < 0.035
    np.testing.assert_allclose(obj.point, p, atol=1.0)
    for theta in a + np.arange(1, 10) * 0.33:
        obj.update(render(index, theta, [260, 235], p), np.zeros(2))
        assert abs(nearest(obj.phase, a, ORDER[index]) - nearest(theta, a, ORDER[index])) < 0.05
    assert abs((obj.phase - nearest(a, obj.phase - 0.33 * 9, ORDER[index])) - 0.33 * 9) < 0.05


def test_path_saturation_and_recovery():
    r = torch.tensor([[0.3, 3.7], [0.03, -0.006]])
    x = torch.tensor([[250.0, 180.0, 210.0, 200.0, 1.0, 0.0, 0.0, 0.0]])
    path = torch.tensor(
        [
            [
                [255.0, 185.0],
                [259.0, 180.0],
                [470.0, 310.0],
                [269.0, 190.0],
                [267.0, 189.0],
                [263.0, 184.0],
            ]
        ]
    )
    cmd = inverse(path, x, r)
    p = x[:, :2]
    v = x[:, 6:8]
    assert cmd.abs().max() == 1.0
    for i in range(path.shape[1]):
        p = p + r[0, 0] * 100 * cmd[:, i] + r[1, 0] * v
        v = r[0, 1] * 100 * cmd[:, i] + r[1, 1] * v
        if i in (0, 1, 5):
            torch.testing.assert_close(path[:, i], p)


def test_origin_and_rotation():
    p = torch.tensor([[170.0, 130.0]], dtype=torch.float64)
    o = torch.tensor(COM[0:1])
    x = torch.cat((p, p + o, trigonometry(torch.zeros(1, dtype=torch.float64))), -1)
    t = trigonometry(torch.tensor([0.5], dtype=torch.float64))
    g = torch.cat((p, p + rot(o, t), t), -1)
    d, a, f = distance(x, g, o)
    assert d.item() == pytest.approx(0)
    assert a.item() == pytest.approx(0.5)
    assert f.item() == 0 and angle(t).item() == pytest.approx(0.5)


def test_motion_reflection_and_gate():
    m = Contact()
    m.response.copy_(torch.tensor([[0.3, 3.7], [0.03, -0.006]]))
    b = torch.tensor(CENTERED[:2], dtype=torch.float32)
    x = torch.tensor(
        [
            [20.0, 40.0, 225.0, 148.0, 0.8, 0.6, 55.0, -10.0],
            [360.0, 185.0, 324.0, 210.0, 0.6, 0.8, -25.0, 100.0],
        ]
    )
    u = torch.tensor([[0.3, 0.5], [-0.2, 0.6]])
    y, z, emb = m.advance(x, u, b)
    assert z.shape == emb.shape == (2, 24)
    torch.testing.assert_close(y[0, 2:6], x[0, 2:6])
    sign = x.new_tensor([1, -1])

    def mirror(a):
        offset = a.new_tensor([0, 511, 0, 511, 0, 0, 0, 0])
        return a * sign.repeat(4) + offset

    batch = (x, y, u, b)
    other = mirror(x), mirror(y), u * sign, b * x.new_tensor([1, -1, 1, 1])
    actual = features(m, other)
    for a, v in zip(actual, flip(features(m, batch)), strict=True):
        torch.testing.assert_close(a, v, rtol=1.0e-4, atol=1.0e-4)


def test_predicted_shape_overhang():
    from fiber.orbit.planner import Guarded

    model = Contact()
    k = Guarded(model)
    b = torch.tensor(CENTERED[4:5], dtype=torch.float32)
    y = (
        torch.tensor([[240.0, 105.0, 240.0, 115.0, 1, 0, 0, 0]])
        .reshape(1, 1, 1, 8)
        .repeat(1, 1, 3, 1)
    )
    assert (k.penalty(y, b) == 0).all()
    y[..., 3] = 75.0
    assert (k.penalty(y, b) > 0).all()
    y[..., 4:6] = torch.tensor([0.0, 1.0])
    assert (k.penalty(y, b) == 0).all()


def test_alternative_rotations_consume_checkpoints(monkeypatch):
    from fiber.orbit import planner
    from fiber.orbit.reposition import Rim

    m = Contact()
    m.response.copy_(torch.tensor([[0.3, 3.7], [0.03, -0.006]]))
    monkeypatch.setattr(planner, "load", lambda *args, **kwargs: m)
    imgs = np.stack([render(i, 0, [226.0, 250.0], [150.0, 350.0]) for i in range(len(LABELS))])
    for explore in (True, False):
        q = Rim(explore=explore)
        q.reset(imgs, imgs)
        for t in range(5):
            q.tick = t
            q.observe(imgs)
            assert np.all(q.offset == 0)
        q.tick = 5
        x, g = q.observe(imgs)
        assert np.all(q.offset == ((ORDER > 1) & explore))
        assert np.isfinite(g).all() and np.isfinite(x).all()
        q.reset(imgs, imgs)
        assert (q.offset == 0).all() and not q.move.any()


def test_audit_schedule():
    from collections import Counter

    from experiments.orbit.audit import schedule

    assert len(list(schedule(True))) == 1064
    counts = Counter(tag for _, tag, _, _ in schedule(False))
    assert counts == {"standard": 3150, "motion": 3150, "rim": 3150, "locked": 3150}
