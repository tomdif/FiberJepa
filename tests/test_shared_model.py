"""Check the observation boundary, visual learning and the common path constraint."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.loss import history as context
from experiments.shared.loss import objective
from fiber.shared.interface import controls, history
from fiber.shared.model import SharedFiber, shift
from fiber.shared.planner import RULES, Policy, Rule, alternatives, basis


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(38228)
            yield SharedFiber()
    finally:
        torch.set_num_threads(threads)


def observation(d, batch=2):
    rng = np.random.default_rng(182)
    return SimpleNamespace(
        current=rng.integers(256, size=(batch, 224, 224, 3), dtype=np.uint8),
        goal=rng.integers(256, size=(batch, 224, 224, 3), dtype=np.uint8),
        history=np.zeros((batch, 5, d), np.float32),
        replan=False,
    )


def test_history_adapter():
    a = np.random.default_rng(9).normal(size=(3, 5, 2)).astype(np.float32)
    assert np.array_equal(history(a)[..., :2], a) and not history(a)[..., 2:].any()
    with pytest.raises(ValueError):
        history(np.zeros((3, 5, 6)))
    with pytest.raises(ValueError):
        controls(torch.full((3, 5, 5), float("nan")), 5, 3)


@pytest.mark.parametrize("length", [5, 10, 15, 20, 25])
def test_fiber_preserves_action_sum_with_saturated_moves(length):
    random = torch.Generator().manual_seed(913)
    u = torch.randn(7, length, 5, generator=random).clamp(-1, 1)
    u[0] = 1
    u[1] = -1
    direction = basis(length, 20, "cpu")
    v = alternatives(u, direction)
    assert v.shape == (7, 41, length, 5)
    assert torch.equal(v[:, 0], u)
    assert v.abs().max() <= 1
    assert torch.allclose(shift(v), shift(u).unsqueeze(1), atol=4e-6, rtol=0.0)
    assert (v[:, 0] - v[:, 1]).abs().max() > 0.01


def test_no_goal_or_future_history_leakage(model):
    x, a, h = torch.randn(2, 6, 133), torch.randn(2, 5, 5, 5), torch.randn(2, 5, 5)
    before = context(model, x, h, a, True)
    x[:, 3:] = 1e4
    a[:, 2:] = 1e4
    assert torch.equal(context(model, x, h, a, True)[:, :3], before[:, :3])
    blind = context(model, x, h, a, False)
    assert torch.equal(blind[:, 0], before[:, 0])
    assert not torch.equal(blind[:, 1], before[:, 1])


@pytest.mark.parametrize("setting", ("open", "recent", "combine"))
def test_identical_inputs_shared_plan_across_actuator_counts(model, setting):
    policy = Policy(model, "cpu", RULES[setting])
    pair, five = observation(2), observation(5)
    v, m = policy.recurrent(pair, [None, None])
    u, h = policy.recurrent(five, [None, None])
    assert np.array_equal(u[..., :2], v)
    for a, b in zip(m, h, strict=True):
        assert a[0] == b[0] == policy.step and torch.equal(a[1], b[1])
    # Give both streams identical past commands and the same next image.
    pair.replan = five.replan = True
    pair.history[:] = v[:, : policy.step][:, -5:]
    five.history[..., :2] = pair.history
    v, _ = policy.recurrent(pair, m)
    u, _ = policy.recurrent(five, h)
    assert np.array_equal(u[..., :2], v)
    with pytest.raises(ValueError):
        policy.recurrent(five, [m[0], None])


def test_full_gradient(model):
    rgb = torch.randint(256, (3, 6, 112, 112, 3), dtype=torch.uint8)
    a, h = torch.rand(3, 5, 5, 5), torch.rand(3, 5, 5)
    error, terms = objective(model, rgb, a, h, 0.2, "full")
    assert torch.isfinite(terms).all()
    error.backward()
    assert sum(p.numel() for p in model.parameters()) == 2861448
    for layer in (
        model.obs.heat,
        model.obs.global_view,
        model.actor,
        model.action,
        model.motion,
        model.memory,
        model.required,
    ):
        for p in layer.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max() > 0


def test_bad_clock():
    with pytest.raises(ValueError):
        Rule(horizons=(5,) * 8)
    with pytest.raises(ValueError):
        Rule(horizons=(5, 5), span=25, remember=True)
