"""Checks for one policy across image goals, independent of the simulated environment."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal import goal_plans as gp
from experiments.multimodal import goal_run as gr
from fiber.multimodal import Config, FiberJEPA


def test_prefix_inverse_and_preserved_fiber():
    g = torch.Generator().manual_seed(7719)
    for axes in (2, 5, 7):
        plan = torch.rand((6, 8, axes), generator=g) * 2 - 1
        means = torch.stack([plan[:, :h].mean(1) for h in gp.DELAYS], 1)
        reconstructed = gp.unpack(means)
        for k, h in enumerate(gp.DELAYS):
            torch.testing.assert_close(reconstructed[:, :h].mean(1), means[:, k])
        for center in (plan, torch.ones_like(plan), -torch.ones_like(plan)):
            batch = gp.proposals(center, True)
            assert batch.shape == (6, gp.CANDIDATES, 8, axes) and batch.abs().max() <= 1
            torch.testing.assert_close(
                batch.mean(2),
                center.mean(1, keepdim=True).expand_as(batch[:, :, 0]),
                atol=2e-7,
                rtol=1e-6,
            )
            torch.testing.assert_close(batch[:, 0], center)
        broad = gp.proposals(plan, False)
        assert not torch.allclose(broad.mean(2), plan.mean(1, keepdim=True))
        assert broad.abs().max() <= 1


def test_image_policy_has_no_access_to_evaluator_state():
    torch.manual_seed(421)
    model = FiberJEPA(
        Config(width=48, heads=3, depth=1, slots=4, latent=24, motion=True, response=True)
    ).eval()
    rng = np.random.default_rng(441)
    image = rng.integers(0, 256, (2, 96, 96, 3), dtype=np.uint8)
    goal = rng.integers(0, 256, (2, 112, 112, 3), dtype=np.uint8)
    for method in gp.METHODS:
        actor = gp.ImageGoal(model, method)
        first = actor(SimpleNamespace(current=image, goal=goal, history=np.full((2, 5, 2), np.nan)))
        direct = actor.plan(image, goal, 2)
        assert np.array_equal(first, direct)
        assert first.shape == (2, 8, 2) and np.max(np.abs(first)) <= 1
        if method == "hold":
            assert np.all(first == 0)
        elif method == "constant":
            assert (first == first[:, :1]).all()
        else:
            assert not np.array_equal(first, actor.plan(image, goal[::-1].copy(), 2))
        five = actor.plan(image, goal, 5)
        assert five.shape == (2, 8, 5) and np.isfinite(five).all()


def test_initial_offsets_and_trace_audit():
    length = np.full(128, 125)
    episodes = list(range(0, 128, 2))
    steps = gr.pick(length, episodes, "dev")
    assert np.array_equal(steps, gr.pick(length, episodes, "dev"))
    assert not np.array_equal(steps, gr.pick(length, episodes, "test"))
    assert np.all((steps >= 0) & (steps + gr.OFFSET < 125))
    with pytest.raises(ValueError):
        gr.pick(length, [0] * 64, "dev")
    a = np.ones((3, 2), dtype=np.float32)
    full = np.pad(a, ((0, gr.BUDGET - 3), (0, 0)))
    record = dict(
        first_hit=3,
        success=True,
        actions=a.tolist(),
        actions_sha256=hashlib.sha256(full.tobytes()).hexdigest(),
    )
    assert np.array_equal(gr.actions(record, 2), a)
    for mutation in (
        dict(first_hit=4),
        dict(success=False),
        dict(actions_sha256="x"),
        dict(actions=(a * 2).tolist()),
    ):
        with pytest.raises(ValueError):
            gr.actions({**record, **mutation}, 2)
