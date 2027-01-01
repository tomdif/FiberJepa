"""Unit tests for EntityFiber-JEPA unsupervised causal entity-slot encoder and contact impulse graph."""

from __future__ import annotations

import torch

from fiberjepa import entity_slots


def test_entity_slot_encoder_and_zero_init_contact_graph():
    torch.manual_seed(0)
    enc = entity_slots.CausalEntitySlotEncoder(dim=64, n_slots=6, grid_h=12, grid_w=12, iters=2)
    graph = entity_slots.ContactImpulseInteractionLayer(dim=64, act_dim=2, ctx_dim=64, n_slots=6)

    p0 = torch.randn(3, 144, 64)
    p1 = torch.randn(3, 144, 64)
    act = torch.randn(3, 2).clamp(-1, 1)
    h_ctx = torch.randn(3, 64)

    s0, c0, a0 = enc(p0)
    s1, _, _ = enc(p1)
    assert s0.shape == (3, 6, 64)
    assert c0.shape == (3, 6, 2)
    assert a0.shape == (3, 6, 144)
    assert torch.allclose(a0.sum(dim=-1), torch.ones(3, 6), atol=1e-4)

    # Zero-initialized readout -> exact 0 residual at step 0, while gradients flow cleanly through contact gate!
    dp_a, dp_b, g_ij = graph(s0, s1 - s0, c0, a0, act, h_ctx)
    assert dp_a.shape == (3, 144, 64) and dp_b.shape == (3, 144, 64)
    assert g_ij.shape == (3, 6, 6)
    assert dp_a.abs().max().item() == 0.0
    assert torch.diagonal(g_ij, dim1=1, dim2=2).abs().max().item() == 0.0  # zero self-contact!

    # Spatial diversity loss is finite & backprop works end-to-end
    loss = entity_slots.slot_separation_loss(c0) + (dp_a - p1).square().mean() + (dp_b - p1).square().mean()
    loss.backward()
    assert enc.slot_init.grad is not None
    assert graph.node_update[-1].weight.grad is not None

    # Verify z-conditioned v2 contact graph (isolates L4 stochasticity!)
    graph_z = entity_slots.ContactImpulseInteractionLayer(dim=64, act_dim=2, ctx_dim=64, n_slots=6, z_dim=16)
    z_in = torch.randn(3, 16)
    dp_za, dp_zb, g_z = graph_z(s0.detach(), (s1 - s0).detach(), c0.detach(), a0.detach(), act, h_ctx, z=z_in)
    assert dp_za.shape == (3, 144, 64) and dp_zb.shape == (3, 144, 64) and g_z.shape == (3, 6, 6)
