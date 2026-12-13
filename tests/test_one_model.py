"""The common image policy must have no environment switch."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.joint import COLUMNS, objective, relative
from fiber.shared.color import Regions
from fiber.shared.control import OPTIONS, OnePolicy, Settings, load_weights, select
from fiber.shared.model import SharedFiber
from fiber.shared.one import FiberOne, center

PALETTE = json.loads(Path("benchmarks/shared/palette.json").read_bytes())["centers"]


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9330)
            yield FiberOne(PALETTE)
    finally:
        torch.set_num_threads(threads)


def rgb(*n):
    return torch.randint(256, (*n, 112, 112, 3), dtype=torch.uint8)


def test_color_moments(model):
    colors = [[255, 0, 0]] + [[0, 0, 0]] * 23
    region = Regions(colors)
    frame = torch.zeros((1, 112, 112, 3), dtype=torch.uint8)
    frame[:, 12:52, 10:22, 0] = 255
    frame[:, 50:80, 10:40, 0] = 255
    yaw = region(frame)[0, :8]
    flip = region(frame.flip(2))[0, :8]
    assert yaw[1] < 0 and yaw[2] < 0 and yaw[3] > 0 and yaw[4] > 0
    torch.testing.assert_close(
        yaw * torch.tensor([1, -1, 1, 1, 1, -1, -1, 1]), flip, atol=2e-4, rtol=1e-4
    )
    assert torch.isfinite(region(torch.zeros_like(frame))).all()


def test_from_predecessor_is_exact(model):
    previous = SharedFiber().eval()
    model.inherit(previous.state_dict())
    batch = rgb(3)
    assert torch.equal(previous.obs(batch), model.eval().obs(batch))
    with pytest.raises(ValueError):
        model.inherit({"a": 0})


def test_zero_sum_ignores_padding(model):
    x = torch.randn(4, 2, 25, 5)
    keep = torch.zeros((1, 1, 25, 1))
    keep[..., :15, :] = 1
    y = center(x, keep)
    x[..., 15:, :] = 900
    assert torch.equal(y, center(x, keep)) and not y[..., 15:, :].any()
    assert torch.allclose(y.sum(-2), torch.zeros(4, 2, 5), atol=2e-6)


@pytest.mark.parametrize("n", (5, 10, 15, 20, 25))
def test_same_endpoint_bends_and_flow(model, n):
    policy = OnePolicy(model, "cpu", OPTIONS["mixed"])
    x, g, m = torch.randn(4, 133), torch.randn(4, 133), torch.randn(4, 96)
    base = torch.randn(4, n, 5).clamp(-1, 1)
    base[0] = 1
    base[1] = -1
    bank = policy.candidates(x, g, m, base)
    assert bank.shape == (4, 41, n, 5)
    assert torch.equal(bank[:, 0], base) and bank.abs().max() <= 1
    assert torch.allclose(bank.sum(-2), base[:, None].sum(-2), rtol=0.0, atol=2e-5)
    assert (bank[-1, 21] - bank[-1, 22]).abs().max() > 0.01
    assert torch.equal(bank, policy.candidates(x, g, m, base))


def test_history_clock_and_width(model):
    for settings in ("base", "shape", "mixed", "guard"):
        p = OnePolicy(model, "cpu", OPTIONS[settings])
        frame, goal = rgb(2).numpy(), rgb(2).numpy()
        past = np.zeros((2, 5, 5), dtype=np.float32)
        a = b = [None, None]
        for step in range(11):
            obs = SimpleNamespace(current=frame, goal=goal, history=past, replan=step > 0)
            u, a = p.recurrent(obs, a)
            obs.history = past[..., :2]
            v, b = p.recurrent(obs, b)
            assert u.shape == (2, 25 - 5 * (step % 5), 5)
            assert np.array_equal(u[..., :2], v)
            assert a[0][0] == 5 * (step + 1)
            past[..., :2] = v[:, :5]
        with pytest.raises(ValueError):
            p.recurrent(obs, [None, a[1]])


def test_matching_is_symmetric_and_has_no_target_gradient(model):
    a = torch.randn(4, 2, 5, 8).requires_grad_(True)
    correct = relative(a, a, 0.001)
    assert all(v.item() == 0 for v in correct)
    b = a.detach().flip(1).requires_grad_(True)
    wrong = relative(a, b, 0.001)
    assert all(v.item() > 0.1 for v in wrong)
    assert all(torch.equal(x, y) for x, y in zip(wrong, relative(a.flip(1), b.flip(1), 0.001)))
    sum(wrong).backward()
    assert b.grad is None and a.grad.norm().item() > 0


def test_joint_objective_and_controls(model):
    demos = (rgb(4, 6), torch.randn(4, 5, 5, 5).tanh(), torch.zeros(4, 5, 5))
    paired = (rgb(4, 11), torch.randn(4, 2, 25, 5).tanh(), torch.zeros(4, 5, 5))
    torch.manual_seed(193)
    loss, terms = objective(model, demos, paired, "paired", 1.0)
    assert len(terms) == len(COLUMNS)
    assert torch.isfinite(terms).all() and terms[0] > terms[1]
    loss.backward()
    for net in (model.obs, model.memory, model.actor, model.motion, model.geometry, model.flow):
        g = torch.cat([p.grad.flatten() for p in net.parameters()])
        assert g.norm().item() > 0 and torch.isfinite(g).all()
    torch.manual_seed(193)
    baseline, _ = objective(model, demos, paired, "absolute", 1.0)
    torch.testing.assert_close(baseline, terms[1])


def test_settings_and_ties():
    outputs = torch.arange(12).view(2, 3, 2)
    values = torch.tensor([[1, 0.95, 1], [1, 0.8, 0.8]])
    assert torch.equal(select(outputs, values, 0.1), torch.tensor([[0, 1], [8, 9]]))
    with pytest.raises(ValueError):
        Settings(pairs=-2)
    with pytest.raises(ValueError):
        Settings(flat=True, pairs=1)


def test_complete_checkpoint_only(model, tmp_path):
    ck = dict(
        config=dict(architecture="FiberOne"),
        steps=100,
        step=98,
        small=None,
        seed=42,
        parent_seed=0,
        parent_sha256="7" * 64,
        variant="paired",
        parameters=sum(p.numel() for p in model.parameters()),
        model=model.state_dict(),
    )
    path = tmp_path / "fit.pt"
    torch.save(ck, path)
    with pytest.raises(ValueError):
        load_weights(path)
    torch.save({**ck, "step": 99}, path)
    actual, info = load_weights(path)
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in ck["model"].items())
    assert info["seed"] == 42 and ck["parameters"] == 4_502_090
