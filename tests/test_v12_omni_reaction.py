"""Shared policy switches and the control estimate use only the available prefix."""

import torch

from experiments.multimodal import omni_v12_consent_policy as c
from experiments.multimodal import omni_v12_entry_policy as gate
from experiments.multimodal import omni_v12_response_net as r


def test_single_veto_and_worst_case():
    scores = torch.ones(3, 4, 33)
    scores[:, :, 1] = 0.15
    scores[2, 1, 1] = 1.0
    scores[:, :, 2] = 0.8
    assert c.select(scores)[0] == 2
    scores[1, 3, 2] = 1.1
    assert c.select(scores)[0] == 0
    scores[:, :, 3] = 0.73
    assert c.select(scores * torch.rand(3, 4, 1).add(0.05))[0] == 3


def test_progress_uses_last_two_observations_and_switch_never_reopens():
    assert c.plateau(torch.tensor([1.0, 2.0, 4.0, 1.0, 3.0]))
    assert not c.plateau(torch.tensor([1.0, 2.0, 4.0, 0.9, 3.0]))
    assert not c.plateau(torch.tensor([1.0, 2.0, 4.0, 1.0, 0.8]))
    past = [dict(screen=False) for _ in range(4)]
    assert gate.phase("entry", past) == "consensus"
    past.extend([dict(screen=False), dict(screen=True)])
    assert gate.phase("entry", past) == "open"
    past[4]["screen"] = True
    past[5]["screen"] = False
    assert gate.phase("entry", past) == "consensus"
    assert gate.phase("open", past) == "open"
    assert gate.phase("consensus", []) == "consensus"


def test_command_projection_has_expected_scale_and_direction():
    u = torch.tensor([-1.0, -1 / 3, 1 / 3, 1.0]).view(1, 4, 1).repeat(1, 1, 8)
    u[:, :, 0] = 1.0
    phi = r.features(u)
    assert phi.shape == (1, 16)
    torch.testing.assert_close(phi[0, [0, 1, 8, 9]], torch.tensor([1.0, 0.0, 0.0, 5 / 9]))
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    J = torch.eye(16).unsqueeze(0)
    zero = torch.zeros_like(phi)
    dz = r.advance(zero, zero, J, u)
    torch.testing.assert_close(dz, phi)
    torch.testing.assert_close(r.project(J, dz, mask), phi * mask.repeat(1, 2) / 1.11)
    assert not r.project(torch.zeros_like(J), dz, mask).any()


def test_blind_history_and_constrained_dynamics():
    torch.manual_seed(42)
    net = r.Model().eval()
    b, z, g = torch.randn(3, 2, r.D)
    u = torch.randn(2, 4, 8)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0] * 8])
    visible = torch.zeros(2, 1)
    out = net(b, z, g, u, mask, visible, "response")
    torch.testing.assert_close(out, net(-b, z, g, -u, mask, visible, "response"))
    assert not out[0, :, 2:].any()
    assert torch.isfinite(out).all()
    out.square().sum().backward()
    assert all(p.grad is None for p in net.dynamics.parameters())
    assert any(p.grad is not None for p in net.inverse.parameters())
    ctx, bias, j = net.local(b, z, u, mask, torch.ones_like(visible))
    pred = net.actor(ctx, z, g, bias, j, mask, "blind")
    other = net.actor(ctx, z, g, bias + 2, j.flip(1), mask, "blind")
    torch.testing.assert_close(pred, other)
