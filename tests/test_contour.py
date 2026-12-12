"""Unit tests for the contact frame, deadline, RGB tracking and paired estimand."""

import numpy as np
import pytest
import torch

from experiments.contour.design import ARMS, PANELS, TESTS, index, load
from experiments.contour.statistics import LAST, LEVEL, describe
from fiber.contour.model import FrameJEPA, descriptor
from fiber.contour.pose import PhaseSensor
from fiber.contour.search import METHODS, DeadlineSearch, accelerate, bounded
from fiber.pro.model import initial, rot
from fiber.pro.optics import Moments


def predictor():
    torch.manual_seed(17)
    model = FrameJEPA()
    model.initialize_kernel(np.array([np.eye(2) * a for a in [12.5, 4.1, -0.03]]))
    return model


def test_moving_frame_and_latent_predictions_rotate_together():
    # Away from walls, with a rotationally symmetric free response.
    m = predictor()
    assert sum(p.numel() for p in m.parameters()) == 80741
    x = initial(torch.tensor([[99.0, 85.0, 108.0, 111.0, 1.0, 0.0]]))
    x[0, 6:8] = torch.tensor([0.2, 0.5])
    angle = torch.tensor(1.45)
    axis = torch.stack([angle.cos(), angle.sin()])
    u = torch.tensor([[0.45, 0.8]])

    def spun(x):
        y = x.clone()
        for idx in range(0, 14, 2):
            center = 111.5 if idx < 4 else 0.0
            y[:, idx : idx + 2] = rot(x[:, idx : idx + 2] - center, axis) + center
        return y

    j, z = m.step(x, u)
    assert j.shape == (1, 15) and z.shape == (1, 32)
    k, w = m.step(spun(x), rot(u, axis))
    torch.testing.assert_close(k, spun(j), rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(w, z, rtol=1e-5, atol=2e-5)


def test_per_episode_radii_survive_rollout_and_matching_is_a_separate_term():
    m = predictor()
    x = initial(torch.tensor([[90.0, 95.0, 105.0, 111.0, 1.0, 0.0]])).repeat(2, 1)
    boxes = torch.cat([m.offset, m.radius], -1).reshape(1, -1).repeat(2, 1)
    boxes[1, :] *= 0.72
    x = torch.cat([x, boxes], 1)
    u = torch.randn(2, 4, 2).clamp(-1, 1)
    obs = m.rollout(x, u)
    assert obs.shape == (2, 4, 23)
    torch.testing.assert_close(obs[..., 15:], boxes[:, None].expand(-1, 4, -1))
    assert not torch.allclose(m.code(x)[0], m.code(x)[1])
    batch = torch.cat([x[:, None], obs.detach()], 1)
    full, metrics = m.objective(batch, u)
    no, _ = m.objective(batch, u, match=False)
    torch.testing.assert_close(full - no, metrics[4] * 0.55)
    full.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    r = descriptor(torch.zeros(2, 2), torch.full((2, 2), 3.0))
    torch.testing.assert_close(r, torch.tensor([6.0**0.5]))


def test_redistribution_respects_causality_and_clipping():
    a = torch.zeros(2, 4, 14, 2)
    a[:, 0, 2, 0] = 2.45
    a[:, 1, 7:, 1] = -5
    a[:, 2, -1, 0] = 2.7
    v = bounded(a)
    assert v.abs().max() == 1.0
    assert torch.equal(v[:, :, :2], a[:, :, :2])
    torch.testing.assert_close(v[0, 0, :, 0].sum(), torch.tensor(2.45))
    assert torch.equal(v[:, 2, :-1], a[:, 2, :-1])
    assert torch.equal(v[:, 3], a[:, 3])
    t = torch.arange(1, 15, dtype=torch.float32)
    f = accelerate(torch.zeros(1, 2), t[None, None, :, None].repeat(1, 1, 1, 2), t)
    torch.testing.assert_close(f[0, 0, :, 0], (t * 1.51).clamp_max(14.0))


def test_proposals_share_random_stream_and_budget():
    m = predictor()
    x = initial(torch.tensor([[90.0, 95.0, 105.0, 111.0, 1.0, 0.0]]))
    g = torch.tensor([[0.0, 0.0, 111.0, 158.0, 0.0, 1.0]])
    batch = {}
    state = None
    for method in METHODS:
        engine = DeadlineSearch(m, method=method)
        assert engine.n * engine.iters == 384 and engine.h == 14 and engine.keep == 8
        torch.manual_seed(9837)
        batch[method] = engine.approach(x, g, 144)
        if state is None:
            state = torch.get_rng_state()
        assert torch.equal(state, torch.get_rng_state())
        assert batch[method].abs().max() <= 1.0
    torch.testing.assert_close(batch["chord"][..., -2:, :], batch["fiber"][..., -2:, :])
    torch.testing.assert_close(batch["chord"].sum(-2), batch["fiber"].sum(-2), atol=3e-6, rtol=1e-5)
    assert not torch.equal(batch["static"], batch["fiber"])


def images(count=2):
    im = torch.full((count, 224, 224, 3), 255, dtype=torch.uint8)
    for i in range(count):
        color = torch.tensor([92, 109, 133], dtype=torch.uint8)
        im[i, 90:104, 75:131] = color
        im[i, 104:139, 91 + 10 * i : 108 + 10 * i] = color
        im[i, 152:166, 70:84] = torch.tensor([50, 80, 163], dtype=torch.uint8)
    return im


def test_outline_and_quarter_turn_from_pixels():
    pytest.importorskip("cv2")
    from fiber.contour.outline import read

    im = images()
    geo = torch.from_numpy(read(im.numpy()))
    assert geo.shape == (2, 11)
    torch.testing.assert_close(
        geo[:, 4:6], torch.tensor([[28.0, 7.0], [28.0, 7.0]]), atol=0.6, rtol=0
    )
    assert geo[0, 6] - geo[0, 2] < 0 < geo[1, 6] - geo[1, 2]
    boxes = geo[:, 2:10].reshape(2, 2, 4)
    center = (boxes[:, :, :2] * boxes[:, :, 2:].prod(-1, keepdim=True)).sum(1)
    center = center / boxes[:, :, 2:].prod(-1).sum(1, keepdim=True)
    torch.testing.assert_close(center, torch.zeros_like(center), atol=2e-6, rtol=0)
    sensor = PhaseSensor(Moments("cpu", trim=42), "cpu")
    sensor.calibrate(im, geo)
    assert torch.allclose(sensor(im)[:, 4:6], geo[:, :2], atol=1e-5)
    for turn in (1, 2, 3):
        expected = rot(geo[:, :2], torch.tensor([[0.0, -1.0], [-1.0, 0.0], [0.0, 1.0]])[turn - 1])
        torch.testing.assert_close(
            sensor(torch.rot90(im, turn, (1, 2)))[:, 4:6], expected, atol=1e-4, rtol=0
        )
    with pytest.raises(ValueError, match="No object"):
        read(np.zeros_like(im.numpy()))


def test_controller_resets_geometry_and_history(tmp_path):
    pytest.importorskip("cv2")
    from fiber.contour.controller import ContourPolicy

    m = predictor()
    p = tmp_path / "dummy.pt"
    data = dict(model=m.state_dict(), config=m.cfg, step=0, steps=2)
    torch.save(data, p)
    with pytest.raises(ValueError, match="incomplete"):
        ContourPolicy(2, "cpu", p)
    torch.save(dict(data, step=1), p)
    policy = ContourPolicy(2, "cpu", p)
    im = images()
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(im)
    with pytest.raises(ValueError, match="uint8"):
        policy.reset(im.float())
    policy.reset(im)
    before = policy.model.offset.clone()
    output = policy.act(im)
    assert output.shape == (2, 2) and output.abs().max() <= 1
    assert policy.tick == 1 and policy.braking.all()
    policy.reset(im.flip(0))
    assert policy.tick == 0 and policy.xyz is None and not policy.warm.any()
    torch.testing.assert_close(policy.model.offset[:192], before[192:])


def test_frozen_sampling_and_accounting():
    settings, cases = load()
    assert len(settings) == 60 and cases.shape == (60, 40, 2, 5)
    assert index()["attempts"] == dict(fresh=79200, prior=28800)
    assert len(ARMS) == 11 and len(TESTS) == 12 and LEVEL == 1 - 0.05 / 12
    assert LAST == 16
    for panel, arms in PANELS.items():
        shape = (60, 40, 3, len(arms))
        e = np.full(shape, 16)
        h = np.full(shape, 25)
        h[0, :, :, 0] = -1
        e[0, :10, :, 0] = 17
        e[0, 10:20, :, 0] = -1
        stats = describe(panel, e, h)
        legacy = stats["arms"]["legacy"]
        assert legacy["never_entered"] == legacy["entered_late"] == 30
        assert legacy["entered_by_16_without_hold"] == 60
        if panel == "prior":
            assert "contrasts" not in stats
        else:
            assert len(stats["contrasts"]) == 12
            assert stats["contrasts"][0]["pair_wins"] == 1
            assert stats["contrasts"][0]["wins"] == 120
        h[0, 1, 0, 0] = 25
        with pytest.raises(ValueError, match="sustained"):
            describe(panel, e, h)
