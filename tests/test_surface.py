"""RGB, model, objective and planning behavior on synthetic inputs."""

import math

import numpy as np
import pytest
import torch

from examples.pusht_pro import scene
from fiber.anchor import Fiber
from fiber.pro.model import SurfaceJEPA, initial, local, point_command, rot
from fiber.pro.optics import Moments
from fiber.pro.search import ArcSearch, error


@pytest.fixture
def model():
    net = SurfaceJEPA()
    net.initialize_kernel(np.array([np.eye(2) * 13, np.eye(2) * 4.9, np.eye(2) * -0.03]))
    return net


@pytest.fixture
def code():
    rgb = torch.from_numpy(scene((110, 111), (45, 110)))[None]
    return Moments("cpu", trim=42)(rgb)


def test_trim_rejects_distant_chroma_outlier():
    rgb = torch.from_numpy(scene((175, 51), (34, 208)))[None]
    bad = rgb.clone()
    bad[0, 220, 30] = torch.tensor([152, 162, 190], dtype=torch.uint8)
    clean = Moments("cpu", trim=42)
    torch.testing.assert_close(clean(rgb), clean(bad))
    dirty = Moments("cpu")
    assert float(error(dirty(bad), dirty(rgb))[1]) > 0.2


def test_observation_units_and_channel_order(code):
    expected = torch.tensor([[45.0, 110.0, 110.0, 111.0, 1.0, 0.0]])
    torch.testing.assert_close(code[:, :4], expected[:, :4], atol=0.7, rtol=0)
    torch.testing.assert_close(code[:, 4:], expected[:, 4:])


def test_rotation_inverse_and_angular_wrap():
    vectors = torch.randn(17, 2)
    angles = torch.linspace(-math.pi, math.pi, 17)
    rotation = torch.stack([angles.cos(), angles.sin()], -1)
    torch.testing.assert_close(local(rot(vectors, rotation), rotation), vectors)
    a = torch.tensor([[0.0, 0.0, 0.0, 0.0, -1.0, 0.01]])
    b = a.clone()
    b[:, -1] *= -1
    torch.testing.assert_close(error(a, b)[1], torch.tensor([0.02]), atol=1e-5, rtol=0)


def test_hold_cancels_command_history(model, code):
    state = initial(code)
    state[:, 6:10] = torch.tensor([[0.2, -0.1, -0.4, 0.2]])
    u = point_command(state, code[:, :2], model.kernel)
    actual = (
        u @ model.kernel[0] + state[:, 6:8] @ model.kernel[1] + state[:, 8:10] @ model.kernel[2]
    )
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=1e-6, rtol=0)


def test_contact_gate_and_emitted_shapes(model, code):
    assert sum(p.numel() for p in model.parameters()) == 112869
    x = initial(code)
    next_x, emb = model.step(x, torch.tensor([[0.10, 0.0]]))
    torch.testing.assert_close(next_x[:, 2:6], x[:, 2:6])
    assert emb.shape == (1, 32)
    assert next_x.shape == (1, 15)
    actions = torch.zeros(1, 5, 2)
    rollout = model.rollout(x, actions)
    assert rollout.shape == (1, 5, 15)
    torch.testing.assert_close(rollout[..., 4:6].norm(dim=-1), torch.ones(1, 5))


@pytest.mark.parametrize("match", [True, False])
def test_alignment_switch_changes_only_the_direct_latent_loss(model, code, match):
    x = initial(code).expand(6, 5, 15).clone()
    x[..., 0:4] += torch.randn_like(x[..., 0:4])
    actions = 0.3 * torch.randn(6, 4, 2)
    loss, components = model.objective(x, actions, match=match)
    assert components.shape == (6,)
    torch.testing.assert_close(loss, components[0])
    loss.backward()
    gradient = model.update[-1].weight.grad
    assert torch.isfinite(gradient).all()
    assert gradient[:5].abs().sum() > 0
    assert bool(gradient[5:].abs().sum() > 0) == match
    assert model.encoder[0].weight.grad.abs().sum() > 0


def test_pro_path_inversion_matches_forward_filter(model, code):
    search = ArcSearch(model, h=8, n=32, iters=2)
    x = initial(code).repeat(2, 1)
    x[:, 6:10] = torch.randn(2, 4) * 0.12
    paths = torch.randn(2, 6, 8, 2).cumsum(-2) + x[:, None, None, :2]
    actions = search.commands(x, paths)
    assert float(actions.abs().max()) < 1
    history = x[:, 6:10].reshape(2, 2, 2).flip(1)[:, None].expand(-1, 6, -1, -1)
    op = Fiber(model.kernel[:3].numpy(), 8)
    actual = op.path(history, actions) + x[:, None, None, :2]
    torch.testing.assert_close(actual, paths)


@torch.no_grad()
def test_search_returns_ordered_bounded_candidates(model, code):
    search = ArcSearch(model, h=8, n=32, iters=2)
    x = initial(code)
    goal = code.clone()
    goal[:, 2] += 22
    scale = torch.tensor([30.0])
    choices, score = search(x, goal, torch.zeros(1, 8, 8, 2), scale)
    assert choices.shape == (1, 8, 8, 2)
    assert choices.abs().max() <= 1
    scores = search.cost(x, goal, choices, scale)
    torch.testing.assert_close(scores[:, 0], score, rtol=1e-4, atol=1e-4)
    assert torch.all(scores.diff(dim=1) >= -1.0e-4)
