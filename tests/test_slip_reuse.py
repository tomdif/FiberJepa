"""A previous task can supply a finite prefix and nothing else."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.slip.controller import Effects, Remember
from experiments.slip.model import MEMORY, Adaptation, normalize
from experiments.slip.reuse import STEPS, Carry, calibration, trust_change
from experiments.slip.reuse_report import identical
from fiber.contour.model import FrameJEPA
from fiber.pro.model import initial, next_state


def fixture():
    torch.manual_seed(23302)
    base = FrameJEPA().requires_grad_(False).eval()
    base.initialize_kernel(torch.eye(2)[None] * torch.tensor([11.0, 3.0, 0.5])[:, None, None])
    policy = SimpleNamespace(
        n=3,
        tick=0,
        geometry=torch.tensor([0.0, 0.0, 0.0, -10.0, 30.0, 7.0, 1.0, 9.0, 10.0, 16.0, 0.0]).repeat(
            3, 1
        ),
    )
    effects = Effects(base, Adaptation().eval(), 3, 2)
    parent = Remember(policy, effects, SimpleNamespace(solve=lambda x: x), True)
    solver = Carry(parent)
    visible = torch.tensor([150.0, 100.0, 150.0, 124.0, 1.0, 0.0]).repeat(3, 25, 1)
    commands = torch.rand(3, 25, 2) * 0.8
    visible[:, 1:, :4] += commands[:, :-1].cumsum(1).repeat(1, 1, 2) * 5.0
    return SimpleNamespace(solver=solver), dict(
        observation=visible, actions=commands, geometry=policy.geometry
    )


@torch.no_grad()
def test_prefix_agrees_with_live_updates_and_omits_every_other_key():
    model, d = fixture()
    carry = model.solver
    raw = calibration(model, d)
    assert raw.shape == (3, MEMORY + 1)
    assert (raw[:, -1] > 0).all()
    state = initial(d["observation"][:, 0])
    carry.bind("reset", raw)
    for i in range(STEPS + 1):
        if i > 0:
            state = next_state(state, d["observation"][:, i], d["actions"][:, i - 1])
        carry.policy.tick = i
        carry.solve(state)
    assert torch.equal(carry.total, raw)
    assert torch.equal(carry.effects.context[::2], normalize(raw))
    d.update(mu=-1e9, pose=None, hold=[999], goal=float("nan"), rng=None)
    d["observation"][:, STEPS + 1 :] = float("nan")
    d["actions"][:, STEPS:] = float("nan")
    assert torch.equal(calibration(model, d), raw)
    d["observation"][0, :, 2:4] = 0.0
    modified = calibration(model, d)
    assert torch.equal(modified[1:], raw[1:])
    assert not modified[0].any()
    assert not torch.equal(raw, modified)
    carry.policy.tick = 0
    carry.bind("carry", raw)
    carry.solve(initial(d["observation"][:, 0]))
    assert not carry.total.any()
    assert torch.equal(carry.effects.context[::2], normalize(raw))
    carry.bind("reset", raw)
    carry.solve(initial(d["observation"][:, 0]))
    assert not carry.effects.context.any()


@torch.no_grad()
def test_guard_sign_cap_and_discount():
    model, d = fixture()
    carry = model.solver
    prior = calibration(model, d)
    target = torch.tensor([0.0, 1.0, 5.0])
    update = trust_change(target, 1.0)
    assert (update.abs() < 4).all() and update[0] > 0 and update[2] < 0 and update[1] == 0
    assert torch.equal(-update, trust_change(1.0, target))
    for name in ("guard", "fade"):
        carry.bind(name, prior)
        carry.total.zero_()
        h, w = carry.blend()
        assert ((prior[:, -1:] * w) <= 3.000001).all()
        assert torch.allclose(h, normalize(prior * w))
        carry.total[:, -1] = 8.0
        assert (carry.blend()[1] < w).all()


def test_identical_source_before_a_new_observation():
    cache = {}
    q = np.arange(2)
    identical(cache, ("guard", 0), q)
    q += 1
    with pytest.raises(ValueError, match="before contact"):
        identical(cache, ("guard", 0), q)
