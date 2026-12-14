"""Compare actual forward and backward calls at every kind of sensor boundary."""

import pytest
import torch
from torch.nn import functional as F

from fiber.multimodal import Config, FiberJEPA, Signal
from fiber.multimodal.training import observe_chunked


def problem(paths="none", temporal=False, motion=True):
    torch.manual_seed(217)
    model = FiberJEPA(
        Config(
            width=48,
            heads=3,
            depth=1,
            slots=4,
            latent=24,
            motion=motion,
            response=motion,
            stereo=True,
            temporal=temporal,
            paths=paths,
        )
    )
    if paths != "none":
        torch.nn.init.normal_(model.encoder.paths.read[-1].weight, std=0.05)
    if temporal:
        torch.nn.init.normal_(model.encoder.temporal.encode[-1].weight, std=0.02)

    def seq(t, w):
        x = torch.randn(2, t, w)
        channels = torch.rand_like(x) > 0.2
        channels[1, :3] = False
        x[~channels] = torch.nan
        x.requires_grad_(True)
        p = torch.rand(2, t) > 0.3
        p[:, -1] = True
        times = -torch.rand(2, t).mul_(20).sort(1, descending=True).values
        times[0, -1] = 0
        return Signal(x, p, times, channels)

    def media(t, c):
        p = torch.ones(2, t, dtype=torch.bool)
        p[0, :] = False
        return Signal(torch.randint(256, (2, t, 64, 64, c), dtype=torch.uint8), p)

    obs = {
        "state": seq(69, 5),
        "touch": seq(9, 3),
        "action": seq(7, 2),
        "rgb": media(5, 3),
        "wrist": media(1, 3),
        "audio": media(4, 2),
        "text": Signal(
            torch.randint(1, 190, (2, 5, 19)), torch.tensor([[True] * 5, [False] * 4 + [True]])
        ),
    }
    return model, obs


def compute(m, obs, reader):
    plan = torch.linspace(-1, 1, 32).view(2, 8, 2).requires_grad_()
    memory = reader(m, obs)
    y = m.predict(memory, [("text", 0), ("state", 4), ("rgb", 8), ("touch", 8)], plan)
    loss = F.smooth_l1_loss(y.values, y.values.detach().roll(2, -1)) + y.latent[..., 1].mean()
    inputs = {k: v.values for k, v in obs.items() if v.values.requires_grad}
    parameters = dict(m.named_parameters(), **inputs, program=plan)
    g = torch.autograd.grad(loss, tuple(parameters.values()), allow_unused=True)
    return (*memory, *y), {k: v for k, v in zip(parameters, g, strict=True) if v is not None}


@pytest.mark.parametrize(
    "mode,temporal,motion,size",
    [
        ("none", False, False, 2),
        ("none", False, True, 4),
        ("endpoints", False, True, 9),
        ("area", True, True, 1),
        ("area", True, True, 37),
    ],
)
def test_values_and_gradients(mode, temporal, motion, size):
    m, x = problem(mode, temporal, motion)
    dense, grad = compute(m, x, lambda m, x: m.observe(x))
    blocked, diff = compute(m, x, lambda m, x: observe_chunked(m, x, size))
    for a, b in zip(dense, blocked, strict=True):
        torch.testing.assert_close(a, b, atol=8e-6, rtol=2e-5)
    assert grad.keys() == diff.keys()
    for k in grad:
        torch.testing.assert_close(
            grad[k], diff[k], atol=2e-6, rtol=2e-4, msg=lambda s: k + " " + s
        )
    for k in ("state", "action", "touch"):
        assert torch.isfinite(diff[k]).all()
        assert not diff[k][~x[k].channels].any()


def test_domains_clock_and_validation():
    m, x = problem("area", True)
    x["audio"] = Signal(
        torch.randint(256, (2, 4, 64, 64), dtype=torch.uint8), times=torch.arange(-3.0, 1.0)
    )
    torch.testing.assert_close(
        m.observe(x).slots, observe_chunked(m, x, {k: 2 for k in x}).slots, atol=8e-6, rtol=1e-5
    )
    for v in (True, 0, 1.0, -3, {"rgb": 1}, {"fake": 2}):
        with pytest.raises(ValueError):
            observe_chunked(m, x, v)
    for z in (
        Signal(torch.randn(2, 7, 3), times=torch.arange(-5.0, 2.0)),
        Signal(torch.randn(2, 7, 3), times=torch.arange(-7.0, 1.0)),
        Signal(torch.randn(2, 7, 3), torch.ones(2, 9, dtype=torch.bool)),
    ):
        with pytest.raises(ValueError):
            observe_chunked(m, {"state": z}, 2)


def test_very_long_gradients_reach_first_and_final_samples():
    m, _ = problem("area", True)
    x = torch.randn(2, 4100, 6, requires_grad=True)
    y = observe_chunked(m, {"state": Signal(x)}, 257)
    z = m.predict(y, [("state", 8), ("text", 0)])
    z.latent[:, 0, 0].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[:, 0].abs().sum() > 0 and x.grad[:, -1].abs().sum() > 0


def test_training_autocast_and_missing_complete_modality():
    m, x = problem("area", True)
    x["rgb"] = Signal(torch.zeros_like(x["rgb"].values), torch.zeros_like(x["rgb"].present))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = m.predict(observe_chunked(m, x, 3), [("text", 0), ("audio", 4)])
        loss = y.latent[..., 4].sum()
    loss.backward()
    assert torch.isfinite(loss) and all(
        p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()
    )
