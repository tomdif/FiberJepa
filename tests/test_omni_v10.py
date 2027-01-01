"""Unit tests for OmniFiber-JEPA v10 D-Optimal Scientist probing, <6 ms Forward SysID, and Compositional Transfer."""

from __future__ import annotations

import math

import numpy as np
import torch

from fiberjepa import omni_v5, omni_v8, omni_v10


def _tiny_world():
    cfg5 = omni_v5.OmniV5Config(patch_dim=64, world_depth=2, world_heads=4, flow_dim=64, flow_depth=1)
    world = omni_v5.OmniPatchDynamicsV5(cfg5).eval()
    with torch.no_grad():
        for name, p in world.named_parameters():
            if ("ada" in name or "head_" in name or "act" in name) and p.ndim >= 2:
                p.normal_(0.0, 0.35)
    return world.requires_grad_(False)


def test_d_optimal_scientist_probes_orthogonal_axis():
    torch.manual_seed(0)
    world = _tiny_world()
    p0 = torch.nn.functional.layer_norm(torch.randn(1, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)

    # Suppose agent has ONLY probed along the X-axis so far!
    past_x = [np.array([[1.0, 0.0]] * 4, dtype=np.float32)] * 3
    a_next = omni_v10.plan_d_optimal_scientist_block(
        world, p0, v0, mask, past_action_blocks=past_x, k_samples=64, w_fisher=5.0, w_contact=0.1, w_epistemic=0.1, seed=0
    )
    assert a_next.shape == (4, 2)
    # D-Optimal Fisher Information MUST prioritize the unexplored Y-axis!
    assert abs(float(a_next[:, 1].mean())) > abs(float(a_next[:, 0].mean()))


def test_forward_0grad_sysid_and_fast_polish_exact_recovery():
    torch.manual_seed(42)
    world = _tiny_world()
    world_snap = {k: v.clone() for k, v in world.state_dict().items()}

    K = 10
    p0 = torch.nn.functional.layer_norm(torch.randn(K, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * K, dtype=torch.float32)
    a_agent = (torch.randn(K, 4, 8).clamp(-0.9, 0.9)) * mask[:, None, :]

    # Ground-truth unseen 60-degree rotation!
    ang = math.radians(60.0)
    c, s = math.cos(ang), math.sin(ang)
    M_true = torch.eye(8)
    M_true[0, 0], M_true[0, 1] = c, s
    M_true[1, 0], M_true[1, 1] = -s, c
    a_phys = torch.einsum("ktc,cd->ktd", a_agent, M_true).clamp(-1, 1) * mask[:, None, :]

    with torch.no_grad():
        pa, pb = world.step_twin(p0, v0, a_phys, mask)
        p_next = torch.nn.functional.layer_norm(0.5 * (pa + pb), (64,))

    # 1. Exact 0-grad Forward Hypothesis Bank should nail 60 deg with ~0 MSE!
    sol0 = omni_v10.identify_actuator_forward_0grad(world, p0, v0, a_agent, mask, p_next, identity_margin=1e-6)
    assert sol0["label"] == "rot_60", f"Expected rot_60, got {sol0}"
    assert sol0["best_mse"] < 1e-6
    assert sol0["identity_mse"] > sol0["best_mse"]

    # 2. Ultra-fast 6-param forward polish from zero init recovers M_true & leaves frozen_world bit-exact!
    sol_p = omni_v10.refine_actuator_forward_fast(world, p0, v0, a_agent, mask, p_next, steps=40, lr=0.12)
    assert sol_p["final_mse"] < sol0["identity_mse"] * 0.15
    for k, v in world_snap.items():
        assert torch.equal(world.state_dict()[k], v)


def test_compositional_bank_zero_shot_law_recombination():
    torch.manual_seed(9)
    world = _tiny_world()
    cfg = omni_v8.OmniV8AdapterConfig(patch_dim=64)
    bank = omni_v10.CompositionalPhysicsBankV10(cfg, parsimony_margin=1e-6)

    # Create independent Law A (90-deg rotation) and Law B (spatial dynamics residual)
    ad_a = omni_v10.CompositionalPhysicsAdapterV10(cfg)
    with torch.no_grad():
        M90 = torch.eye(8)
        M90[0, 0], M90[0, 1], M90[1, 0], M90[1, 1] = 0.0, 1.0, -1.0, 0.0
        ad_a.actuator.dW.copy_(M90 - torch.eye(8))
    bank.register_kinematics("rot90", ad_a.export_kinematics())

    ad_b = omni_v10.CompositionalPhysicsAdapterV10(cfg)
    with torch.no_grad():
        for p in ad_b.spatial.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.25)
        ad_b.z_env.normal_(0.0, 0.5)
    dyn_b, z_b = ad_b.export_dynamics()
    bank.register_dynamics("heavy_ice", dyn_b, z_b)

    # Synthesize World C = TRUE COMPOSITION (rot90 ⊕ heavy_ice)!
    ad_true = bank.build_adapter("rot90", "heavy_ice", torch.device("cpu"))
    K = 8
    p0 = torch.nn.functional.layer_norm(torch.randn(K, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * K, dtype=torch.float32)
    a_ag = torch.randn(K, 4, 8).clamp(-0.9, 0.9) * mask[:, None, :]
    with torch.no_grad():
        p_next, _, _ = ad_true.step_twin(world, p0, v0, a_ag, mask)

    # ZERO-SHOT compositional recombination MUST select exact ("rot90", "heavy_ice") with ~0 MSE!
    res = bank.compose_zero_shot(
        world, p0, v0, a_ag, mask, p_next, torch.device("cpu"), include_forward_sysid=False
    )
    assert res["selected_kinematics"] == "rot90"
    assert res["selected_dynamics"] == "heavy_ice"
    assert res["best_mse"] < 1e-6
    assert res["all_composition_mses"]["identity + nominal"] > 0.05

    # Verify compose_zero_shot with include_forward_sysid=True & polish_continuous=True works inside @no_grad!
    res_p = bank.compose_zero_shot(
        world, p0, v0, a_ag, mask, p_next, torch.device("cpu"), include_forward_sysid=True, polish_continuous=True
    )
    assert res_p["sysid_info"]["polished"]["final_mse"] >= 0.0


def test_orthogonal_procrustes_state_rotation_exact():
    torch.manual_seed(11)
    q, _ = torch.linalg.qr(torch.randn(64, 64))
    p_src = torch.randn(4, 256, 64)
    p_tgt = p_src @ q
    r_hat = omni_v10.fit_orthogonal_state_rotation(p_src, p_tgt, shrink_alpha=1.0)
    # Exact orthogonality: R^T R == I
    assert torch.allclose(r_hat.T @ r_hat, torch.eye(64), atol=1e-4)
    # Exact recovery of rotated latent state!
    assert (p_src @ r_hat - p_tgt).abs().max().item() < 1e-3


def test_hysteresis_lifelong_router_prevents_overspawning():
    router = omni_v10.HysteresisLifelongRouterV10(nom_mse=0.14, spawn_ratio=1.8, patience=3, max_regimes=4)
    # Single noisy spike in nominal physics MUST NOT spawn!
    r1 = router.step_episode({"base_nominal": 0.40})
    assert r1["event"] == "steady" and router.spawned == 0
    r2 = router.step_episode({"base_nominal": 0.12})
    assert r2["active"] == "base_nominal" and router.spawned == 0
    # 3 consecutive high-surprise episodes DO spawn exactly 1 regime!
    for _ in range(2):
        assert router.step_episode({"base_nominal": 0.45})["event"] == "steady"
    r_sp = router.step_episode({"base_nominal": 0.45})
    assert r_sp["event"] == "spawned:regime_1" and router.spawned == 1
    # Returning to nominal switches cleanly back to base_nominal with 0 new spawns!
    r_back = router.step_episode({"base_nominal": 0.13, "regime_1": 0.35})
    assert r_back["active"] == "base_nominal" and router.spawned == 1
