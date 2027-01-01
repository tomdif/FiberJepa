"""Unit tests for OmniFiber-JEPA v9 meta-amortized context inferer, active curiosity, and lifelong stream."""

from __future__ import annotations

import torch

from fiberjepa import omni_v5, omni_v8, omni_v9


def _tiny_world():
    cfg5 = omni_v5.OmniV5Config(patch_dim=64, world_depth=2, world_heads=4, flow_dim=64, flow_depth=1)
    world = omni_v5.OmniPatchDynamicsV5(cfg5).eval()
    with torch.no_grad():
        for name, p in world.named_parameters():
            if ("ada" in name or "head_" in name) and p.ndim >= 2:
                p.normal_(0.0, 0.25)
    return world.requires_grad_(False)


def test_context_inferer_permutation_invariance_and_zero_init():
    torch.manual_seed(0)
    inf = omni_v9.OmniContextInfererV9(patch_dim=64, env_dim=16, hidden=64)
    p_cur = torch.randn(2, 5, 256, 64)
    p_nxt = torch.randn(2, 5, 256, 64)
    p_base = torch.randn(2, 5, 256, 64)
    act = torch.randn(2, 5, 4, 8).clamp(-1, 1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * 5, dtype=torch.float32)[None].expand(2, -1, -1)

    # Zero-init readouts -> exact identity at initialization!
    out0 = inf(p_cur, p_nxt, p_base, act, mask)
    assert out0["dW"].abs().max().item() == 0.0
    assert out0["z_env"].abs().max().item() == 0.0

    # Randomize heads and verify exact permutation invariance across K transitions!
    with torch.no_grad():
        for p in inf.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.1)
    out_a = inf(p_cur, p_nxt, p_base, act, mask)
    perm = torch.tensor([3, 0, 4, 1, 2])
    out_b = inf(p_cur[:, perm], p_nxt[:, perm], p_base[:, perm], act[:, perm], mask[:, perm])
    assert torch.allclose(out_a["z_env"], out_b["z_env"], atol=1e-5)
    assert torch.allclose(out_a["dW"], out_b["dW"], atol=1e-5)


def test_active_curiosity_and_lifelong_controller():
    torch.manual_seed(1)
    world = _tiny_world()
    p0 = torch.nn.functional.layer_norm(torch.randn(1, 256, 64), (64,))
    v0 = torch.zeros_like(p0)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)

    a_cur = omni_v9.plan_active_curiosity_block(world, p0, v0, mask, k_samples=32)
    assert a_cur.shape == (4, 2) and float(abs(a_cur).max()) <= 1.0 + 1e-5

    bank = omni_v8.OmniPhysicsMemoryBank(base_prior_margin=1e-5)
    ctrl = omni_v9.LifelongPhysicsController(bank, inferer=None, mse_trigger_thresh=0.05, surprise_patience_blocks=2)
    act = torch.randn(1, 4, 8).clamp(-1, 1)
    with torch.no_grad():
        pa, pb = world.step_twin(p0, v0, act, mask)
        p_nom = torch.nn.functional.layer_norm(0.5 * (pa + pb), (64,))
    r1 = ctrl.observe_and_route(world, p0, v0, act, mask, p_nom, torch.device("cpu"))
    assert r1["active_regime"] == "base_nominal" and r1["event"] == "steady"

    # Inject sudden unfamiliar transition -> controller detects high MSE and spawns novel regime automatically!
    p_weird = torch.nn.functional.layer_norm(-p_nom, (64,))
    ctrl.observe_and_route(world, p0, v0, act, mask, p_weird, torch.device("cpu"))
    r3 = ctrl.observe_and_route(world, p0, v0, act, mask, p_weird, torch.device("cpu"))
    assert r3["event"].startswith("spawned_novel:")
    assert r3["active_regime"] in bank.adapters
    # Verify spawned adapter parameters are normal autograd tensors (NOT inference tensors!)
    assert ctrl.active_adapter is not None
    pm_g, pa_g, pb_g = ctrl.active_adapter.step_twin(world, p0, v0, act, mask)
    loss_g = (pa_g - p_weird).square().mean() + (pb_g - p_weird).square().mean()
    loss_g.backward()
    assert ctrl.active_adapter.actuator.dW.grad is not None


def test_closed_form_inverse_dynamics_sysid_exact_rotation():
    torch.manual_seed(7)
    # Construct a noiseless synthetic oracle inverse-dynamics module to verify exact analytic recovery of 60-deg rot!
    import math

    ang = math.radians(60.0)
    c, s = math.cos(ang), math.sin(ang)
    M_true = torch.eye(8)
    M_true[0, 0], M_true[0, 1] = c, s
    M_true[1, 0], M_true[1, 1] = -s, c

    a_agent = torch.randn(12, 4, 8).clamp(-1, 1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]] * 12, dtype=torch.float32)
    a_agent = a_agent * mask[:, None, :]
    a_phys = a_agent @ M_true

    class _ExactOracleInv(omni_v9.NominalInverseDynamicsV95):
        def forward(self, p_cur, p_next, m):
            return a_phys

    inv = _ExactOracleInv(patch_dim=64)
    p = torch.zeros(12, 256, 64)
    sol = omni_v9.solve_closed_form_actuator_sysid(inv, p, p, a_agent, mask, ridge_lam=1e-4)
    err = (sol["M"][:2, :2] - M_true[:2, :2]).abs().max().item()
    assert err < 1e-3, f"Closed-form ridge recovery error too large: {err}"

    # Verify Spatial-Preserving NominalInverseDynamicsV95 forward shape & contact curiosity shape
    inv_real = omni_v9.NominalInverseDynamicsV95(patch_dim=64)
    out = inv_real(torch.randn(2, 256, 64), torch.randn(2, 256, 64), mask[:2])
    assert out.shape == (2, 4, 8) and out[:, :, 2:].abs().max().item() == 0.0

    world = _tiny_world()
    a_c = omni_v9.plan_active_contact_curiosity_block(
        world, torch.randn(1, 256, 64), torch.zeros(1, 256, 64), mask[:1], k_samples=32
    )
    assert a_c.shape == (4, 2) and float(abs(a_c).max()) <= 1.0 + 1e-5
