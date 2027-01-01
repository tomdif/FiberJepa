"""Unit tests for EntityFiber-Physics (`EntityPhysicsAdapterV10`) zero-init identity & contact-slot gradients."""

from __future__ import annotations

import torch

from fiberjepa import omni_v5, omni_v8
from fiberjepa.entity_physics import EntityPhysicsAdapterV10


def _tiny_world() -> omni_v5.OmniPatchDynamicsV5:
    cfg = omni_v5.OmniV5Config(patch_dim=256, world_depth=2, world_heads=4, flow_dim=64, flow_depth=1)
    w = omni_v5.OmniPatchDynamicsV5(cfg).eval()
    with torch.no_grad():
        for name, p in w.named_parameters():
            if ("ada" in name or "head_" in name) and p.ndim >= 2:
                p.normal_(0.0, 0.2)
    w.requires_grad_(False)
    return w


def test_entity_physics_adapter_exact_zero_init_identity():
    torch.manual_seed(0)
    world = _tiny_world()
    adapter = EntityPhysicsAdapterV10(n_slots=6, slot_dim=64).eval()

    p0 = torch.randn(2, 256, 256)
    v0 = torch.randn(2, 256, 256) * 0.1
    act = torch.randn(2, 4, 8).clamp(-1, 1)
    mask = torch.zeros(2, 8)
    mask[:, :2] = 1.0

    with torch.no_grad():
        pa_b, pb_b = world.step_twin(p0, v0, act, mask)
        pa_b = torch.nn.functional.layer_norm(pa_b, (256,))
        pb_b = torch.nn.functional.layer_norm(pb_b, (256,))
        pm_a, pa_a, pb_a = adapter.step_twin(world, p0, v0, act, mask)

    assert torch.allclose(pa_a, pa_b, atol=1e-5)
    assert torch.allclose(pb_a, pb_b, atol=1e-5)
    assert pm_a.shape == (2, 256, 256)


def test_entity_physics_adapter_grad_flow_and_frozen_base():
    torch.manual_seed(1)
    world = _tiny_world()
    snap = {k: v.clone() for k, v in world.state_dict().items()}
    adapter = EntityPhysicsAdapterV10(n_slots=6, slot_dim=64).train()

    p0 = torch.randn(2, 256, 256)
    v0 = torch.randn(2, 256, 256) * 0.1
    p1 = torch.randn(2, 256, 256)
    act_seq = torch.randn(2, 2, 4, 8).clamp(-1, 1)
    mask = torch.zeros(2, 8)
    mask[:, :2] = 1.0

    pm, pa, pb = adapter.rollout_twin(world, p0, v0, act_seq, mask)
    l_slot, l_bal = adapter.slot_consistency_loss(world, p0, v0, act_seq[:, 0], p1, mask)
    loss = (pm[:, 0] - p1).square().mean() + 0.5 * l_slot + 0.1 * l_bal
    loss.backward()

    assert adapter.actuator.dW.grad is not None and adapter.actuator.dW.grad.abs().sum() > 0
    assert adapter.slot_to_patch_a.weight.grad is not None
    assert adapter.contact_gnn.raw_alpha.grad is not None

    # Verify persistent momentum gamma + on-policy critic calibration!
    gamma = adapter.predict_inertia_gamma()
    assert 0.05 <= gamma <= 0.98
    critic = omni_v5.OmniValueCriticV5(omni_v5.OmniV5Config(patch_dim=256)).eval().requires_grad_(False)
    d_hat = adapter.predict_goal_dist(critic, p0, p1)
    assert d_hat.shape == (2,) and torch.isfinite(d_hat).all()

    # Base world model must remain 100% frozen (bit-exact diff == 0.0)
    for k, v in snap.items():
        assert torch.equal(world.state_dict()[k], v)
    assert adapter.n_params() < 3_000_000
    assert isinstance(adapter.cfg, omni_v8.OmniV8AdapterConfig)
