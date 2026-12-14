"""Shared resolutions leave the fine representation available to the old interface."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from experiments.multimodal import focus_loss, resolution_lock, resolution_loss, spoken, spoken_data
from fiber.multimodal import Config, FiberJEPA, load_checkpoint
from fiber.multimodal.signals import Memory
from fiberjepa import resolution


def corpus():
    rng = np.random.default_rng(166)
    owner = np.repeat(np.arange(9), 3)
    x = spoken_data.encode([f"person walking with number {i}" for i in range(len(owner))])
    return spoken.Corpus(
        "train",
        owner,
        spoken.labels(x),
        np.zeros(len(owner), bool),
        rng.integers(256, size=(9, 80, 80, 3), dtype=np.uint8),
        x,
        rng.integers(256, size=(len(owner), 4, 64, 64), dtype=np.uint8),
    )


def model():
    c = Config(width=48, heads=3, depth=1, slots=4, latent=24, response=True, stereo=True)
    return resolution.add(FiberJEPA(c), 12)


def test_shared_metric_and_ordinary_loading(tmp_path):
    net = model()
    u = net.coarse(torch.randn(5, 24))
    torch.testing.assert_close(u.norm(dim=1), torch.ones(5))
    torch.testing.assert_close(torch.cdist(u, u).square(), 2 - 2 * (u @ u.T))
    with pytest.raises(ValueError):
        resolution.add(net, 8)
    with pytest.raises(ValueError):
        net.coarse(torch.randn(4, 12))
    with pytest.raises(ValueError):
        resolution.Resolution(12, 12)
    f = tmp_path / "test.pt"
    packet = dict(
        format="fiber-multimodal-v1",
        config=asdict(net.config),
        normalization={},
        step=5,
        steps=6,
        count=sum(p.numel() for p in net.parameters()) - net.coarse.weight.numel(),
        **resolution.state(net),
    )
    torch.save(packet, f)
    bundle = resolution.load(f)
    ordinary = load_checkpoint(f)
    assert bundle.info["count"] == sum(p.numel() for p in net.parameters())
    assert bundle.info["base_count"] == ordinary.info["count"]
    assert set(ordinary.model.state_dict()) == set(net.state_dict()) - {"coarse.weight"}
    for k, w in net.state_dict().items():
        torch.testing.assert_close(w, bundle.model.state_dict()[k])
    packet["scene_projection"][2, 0] = torch.nan
    torch.save(packet, f)
    with pytest.raises(ValueError):
        resolution.load(f)


def test_observation_choice_and_duplicate_words():
    owners = np.repeat([0, 1, 2], 3)
    phrases = np.array([0, 0, 3, 2, 2, 2, 5, 3, 3])
    rows = np.array([1, 4, 6])
    for seed in range(10):
        other, keep = resolution_loss.different(owners, phrases, rows, seed)
        np.testing.assert_array_equal(owners[other], owners[rows])
        assert keep.tolist() == [True, False, False]
        assert (phrases[other[keep]] != phrases[rows[keep]]).all()


@pytest.mark.parametrize("rule", resolution_loss.RULES)
def test_all_sensors_receive_gradient(rule):
    ds = corpus()
    inputs = resolution_loss.sample(ds, 6, 28, "cpu", rule)
    assert (inputs[1] is None) == (rule == "projection")
    net = model()
    loss, metrics = resolution_loss.caption(net, inputs, "rgb", rule)
    loss.backward()
    assert torch.isfinite(loss) and "joint_to_rgb" in metrics
    assert net.coarse.weight.grad.norm() > 0
    for sensor in spoken.MODALITIES:
        assert any(
            p.grad is not None and p.grad.norm() > 0
            for p in getattr(net.encoder.sensors, sensor).parameters()
        )


def test_reverse_scaling_is_forward_identity():
    x = torch.randn(2, 4, 20, requires_grad=True)
    m = Memory(x, torch.randn(2, 1, 16), torch.ones(2, 1, 16, dtype=torch.bool), torch.empty(2, 0))
    for factor in (0.0, 0.1, 1.0):
        y = focus_loss.scaled(m, factor)
        torch.testing.assert_close(y.slots, x, rtol=0, atol=0)
        g = torch.autograd.grad(y.slots.sum(), x)[0]
        torch.testing.assert_close(g, torch.full_like(x, factor))
    resolution_lock.validate_protocol()
