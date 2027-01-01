"""Unit tests for OmniFiber-JEPA v8 autonomous online physics discovery & non-forgetting adaptation."""

from __future__ import annotations

import torch

from fiberjepa import omni_v5, omni_v6, omni_v8


def _tiny_world_and_stoch():
    cfg5 = omni_v5.OmniV5Config(patch_dim=64, world_depth=2, world_heads=4, flow_dim=64, flow_depth=1)
    cfg6 = omni_v6.OmniV6Config(patch_dim=64, hier_depth=1, hier_heads=4, sys1_dim=64, sys1_depth=1)
    world = omni_v5.OmniPatchDynamicsV5(cfg5).eval()
    # Non-zero mod & readout weights mimic a trained action-sensitive world model (init is zero-init)
    with torch.no_grad():
        for name, p in world.named_parameters():
            if ("ada" in name or "head_" in name) and p.ndim >= 2:
                p.normal_(0.0, 0.2)
    world.requires_grad_(False)
    critic = omni_v5.OmniValueCriticV5(cfg5).eval().requires_grad_(False)
    stoch = omni_v6.OmniStochasticFlowV6(cfg6).eval().requires_grad_(False)
    hier = omni_v6.OmniHierarchyV6(cfg6).eval().requires_grad_(False)
    return world, critic, stoch, hier


def test_adapter_zero_init_bit_exact_identity():
    torch.manual_seed(0)
    world, critic, _, hier = _tiny_world_and_stoch()
    ad = omni_v8.OmniOnlinePhysicsAdapter(omni_v8.OmniV8AdapterConfig(patch_dim=64, spatial_hidden=32))
    p0 = torch.nn.functional.layer_norm(torch.randn(2, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    pg = torch.nn.functional.layer_norm(torch.randn(2, 256, 64), (64,))
    act = torch.randn(2, 4, 8).clamp(-1, 1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.float32)

    pa0, pb0 = world.step_twin(p0, v0, act, mask)
    pm0 = torch.nn.functional.layer_norm(0.5 * (pa0 + pb0), (64,))
    pm1, pa1, pb1 = ad.step_twin(world, p0, v0, act, mask)
    assert torch.allclose(pa0, pa1, atol=1e-5)
    assert torch.allclose(pb0, pb1, atol=1e-5)
    assert torch.allclose(pm0, pm1, atol=1e-5)

    p_mid_base, _, _ = hier(p0, pg)
    p_mid_ad = ad.predict_subgoal(hier, p0, pg)
    assert torch.allclose(p_mid_base, p_mid_ad, atol=1e-5)

    d_base, _ = critic.distance(p0, pg)
    d_ad = ad.predict_distance(critic, p0, pg)
    assert torch.allclose(torch.nn.functional.softplus(d_base), d_ad, atol=1e-6)


def test_gradient_flows_through_frozen_world_into_adapter_zero_base_drift():
    torch.manual_seed(1)
    world, _, _, _ = _tiny_world_and_stoch()
    base_snap = {k: v.clone() for k, v in world.state_dict().items()}
    ad = omni_v8.OmniOnlinePhysicsAdapter(omni_v8.OmniV8AdapterConfig(patch_dim=64, spatial_hidden=32))
    opt = torch.optim.AdamW(ad.parameters(), lr=1e-2)

    p0 = torch.nn.functional.layer_norm(torch.randn(4, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    act = torch.randn(4, 4, 8).clamp(-1, 1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.float32)
    # Synthetic rotated-action target: world stepped with 90-deg rotated action!
    act_rot = act.clone()
    act_rot[..., 0] = -act[..., 1]
    act_rot[..., 1] = act[..., 0]
    with torch.no_grad():
        pa_t, pb_t = world.step_twin(p0, v0, act_rot, mask)
        p_tgt = torch.nn.functional.layer_norm(0.5 * (pa_t + pb_t), (64,))

    opt.zero_grad()
    pm, pa, pb = ad.step_twin(world, p0, v0, act, mask)
    loss = (pa - p_tgt).square().mean() + (pb - p_tgt).square().mean()
    loss.backward()
    assert ad.actuator.dW.grad is not None and ad.actuator.dW.grad.abs().sum().item() > 0.0
    assert ad.spatial.out_a.weight.grad is not None
    opt.step()

    # Base frozen world MUST have zero drift (max_abs_diff == 0.0)
    for k, v in world.state_dict().items():
        assert torch.equal(v, base_snap[k]), f"Frozen world parameter drifted: {k}"


def test_surprise_monitor_and_memory_bank_selection():
    torch.manual_seed(2)
    world, _, stoch, _ = _tiny_world_and_stoch()
    ad = omni_v8.OmniOnlinePhysicsAdapter(omni_v8.OmniV8AdapterConfig(patch_dim=64, spatial_hidden=32))
    # Give adapter a distinct non-zero actuator transform
    with torch.no_grad():
        ad.actuator.dW[0, 0] = -1.0
        ad.actuator.dW[0, 1] = -1.0
        ad.actuator.dW[1, 0] = 1.0
        ad.actuator.dW[1, 1] = -1.0

    p0 = torch.nn.functional.layer_norm(torch.randn(2, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    act = torch.randn(2, 4, 8).clamp(-1, 1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * 2, dtype=torch.float32)

    with torch.no_grad():
        pa0, pb0 = world.step_twin(p0, v0, act, mask)
        p_nom = torch.nn.functional.layer_norm(0.5 * (pa0 + pb0), (64,))
        p_rot, _, _ = ad.step_twin(world, p0, v0, act, mask)

    mon = omni_v8.OmniSurpriseMonitor(nominal_mean=0.05, nominal_std=0.02, z_thresh=2.0)
    s_nom = mon.score_transition(world, stoch, p0, v0, act, mask, p_nom)
    s_unfam = mon.score_transition(world, stoch, p0, v0, act, mask, p_rot)
    assert s_unfam["pred_mse"].mean().item() > s_nom["pred_mse"].mean().item()

    bank = omni_v8.OmniPhysicsMemoryBank(base_prior_margin=1e-5)
    bank.register("rot90", ad)
    name_nom, chosen_nom, _ = bank.select_regime(world, [(p0, v0, act, mask, p_nom)])
    name_rot, chosen_rot, _ = bank.select_regime(world, [(p0, v0, act, mask, p_rot)])
    assert name_nom == "base_nominal" and chosen_nom is None
    assert name_rot == "rot90" and chosen_rot is ad
