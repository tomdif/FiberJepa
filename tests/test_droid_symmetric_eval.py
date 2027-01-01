"""Unit tests proving mathematical zero-leakage of DROID v3 symmetric 6x6 evaluation & ViewpointContextAdapter."""

from __future__ import annotations

import numpy as np
import torch

from experiments.multimodal.omni_v10_real_robot_droid_v3_sym import (
    BLOCK,
    Sim2RealPhysicsAdapter,
    ViewpointContextAdapter,
    audit_blind_ref_action_continuity,
    audit_command_only_isolation_symmetric,
    build_symmetric_groups,
    pose_delta_6d_so3,
)
from fiberjepa import omni_v5


def test_symmetric_6x6_zero_leakage_exact_one_sixth():
    """Blind command-only isolation rule MUST score EXACTLY 16.6667% on symmetric 6x6 groups (zero shortcut!)."""
    rng = np.random.default_rng(123)
    fake_eps = []
    for eid in range(18):
        T = 40
        # Include heterogeneous / clustered actions across episodes (hardest case for isolation leakage!)
        base_dir = rng.normal(size=(1, 7))
        acts = np.zeros((T, 8), dtype=np.float32)
        acts[:, :7] = np.clip(base_dir + 0.15 * rng.normal(size=(T, 7)), -1.0, 1.0)
        states = np.cumsum(acts[:, :7] * 0.05, axis=0).astype(np.float32)
        fake_eps.append(
            {
                "episode_id": eid,
                "patches": torch.randn(T, 256, 256, dtype=torch.float16),
                "states": states,
                "acts": acts,
                "act_dim": 7,
            }
        )

    for active in (False, True):
        for seed in (0, 7, 42):
            groups, blind = build_symmetric_groups(fake_eps, n_groups=30, k_choices=6, active_motion_only=active, seed=seed)
            assert len(groups) == 30
            assert abs(blind - 100.0 / 6.0) < 1e-4
            # Verify every group has 6 distinct episodes & valid permutations
            for g in groups:
                assert len(set(g["episode_ids"])) == 6
                assert len(g["frame_indices"]) == 6
                for perm in g["presentation_perms"]:
                    assert sorted(perm) == [0, 1, 2, 3, 4, 5]

    # Even on adversarial synthetic 6-groups where one vector is completely orthogonal to 5 identical vectors!
    adv = np.zeros((6, BLOCK, 8), dtype=np.float32)
    adv[:5, :, 0] = 1.0
    adv[5, :, 1] = 1.0
    assert abs(audit_command_only_isolation_symmetric([adv], act_dim=7) - 100.0 / 6.0) < 1e-9


def test_viewpoint_context_adapter_zero_init_identity_and_causality():
    """ViewpointContextAdapter starts strictly equal to frozen base world model & uses only causal history."""
    torch.manual_seed(0)
    cfg = omni_v5.OmniV5Config(patch_dim=256, world_depth=2, world_heads=4, flow_dim=64, flow_depth=1)
    world = omni_v5.OmniPatchDynamicsV5(cfg).eval().requires_grad_(False)
    snap = {k: v.clone() for k, v in world.state_dict().items()}
    adp = ViewpointContextAdapter().eval()

    p_prev = torch.randn(2, 256, 256)
    p0 = torch.randn(2, 256, 256)
    v0 = p0 - p_prev
    a_prev = torch.randn(2, BLOCK, 8)
    a_cur = torch.randn(2, BLOCK, 8)
    mask = torch.ones(2, 8)

    with torch.no_grad():
        pa0, pb0 = world.step_twin(p0, v0, a_cur, mask)
        pa0 = torch.nn.functional.layer_norm(pa0, (256,))
        pb0 = torch.nn.functional.layer_norm(pb0, (256,))
        pm0 = torch.nn.functional.layer_norm(0.5 * (pa0 + pb0), (256,))
        cam_ctx = adp.encode_camera_context(p_prev, p0, a_prev)
        pm1, pa1, pb1 = adp.step_twin(world, p0, v0, a_cur, mask, cam_ctx=cam_ctx)

    assert (pm1 - pm0).abs().max().item() < 1e-5
    assert (pa1 - pa0).abs().max().item() < 1e-5
    assert (pb1 - pb0).abs().max().item() < 1e-5
    assert not hasattr(adp, "to_act_bias"), "ViewpointContextAdapter must have zero d_bias offset shortcut!"

    # Also verify Sim2RealPhysicsAdapter starts bit-identical to frozen base world model
    adp_s2r = Sim2RealPhysicsAdapter().eval()
    with torch.no_grad():
        pm_s, pa_s, pb_s = adp_s2r.step_twin(world, p0, v0, a_cur, mask)
    assert (pm_s - pm0).abs().max().item() < 1e-5
    assert (pa_s - pa0).abs().max().item() < 1e-5
    assert (pb_s - pb0).abs().max().item() < 1e-5

    # Verify gradient flow into multi-motion Ridge-LS viewpoint context + base_delta_logit & zero drift in frozen world model
    adp.train()
    cam_ctx = adp.encode_camera_context(
        p_prev[:, None].expand(-1, 4, -1, -1),
        p0[:, None].expand(-1, 4, -1, -1),
        a_prev[:, None].expand(-1, 4, -1, -1),
    )
    pm_g, _, _ = adp.rollout_twin(world, p0, v0, a_cur[:, None].expand(-1, 2, -1, -1), mask, cam_ctx=cam_ctx)
    pm_g.square().mean().backward()
    assert adp.to_z.weight.grad is not None and adp.to_act_mat.weight.grad is not None and adp.base_delta_logit.grad is not None
    for k, v in snap.items():
        assert torch.equal(world.state_dict()[k], v)


def test_distant_ref_breaks_temporal_autocorrelation_and_audits():
    """Strictly-causal multi-motion past refs MUST have 0 future frames and >= 16 step past gap!"""
    rng = np.random.default_rng(99)
    fake_eps = []
    for eid in range(12):
        T = 64
        acts = np.zeros((T, 8), dtype=np.float32)
        acts[:, :7] = rng.uniform(-1.0, 1.0, size=(T, 7))
        states = np.cumsum(acts[:, :7] * 0.05, axis=0).astype(np.float32)
        fake_eps.append(
            {
                "episode_id": eid,
                "patches": torch.randn(T, 256, 256, dtype=torch.float16),
                "states": states,
                "acts": acts,
                "act_dim": 7,
            }
        )
    groups, blind = build_symmetric_groups(fake_eps, n_groups=20, k_choices=6, active_motion_only=False, seed=0)
    assert abs(blind - 100.0 / 6.0) < 1e-4
    ref_acc, mean_gap, future_count = audit_blind_ref_action_continuity(fake_eps, groups, act_dim=7)
    assert future_count == 0, f"Strictly causal past refs violated: {future_count} future refs!"
    assert mean_gap >= 20.0
    assert 0.0 <= ref_acc <= 100.0


def test_signed_xyz_jacobian_negates_exactly_under_frame_reversal():
    """Swapping (p_ref0, p_ref1) -> (p_ref1, p_ref0) MUST negate both signed_flow and J_xyz identically!"""
    torch.manual_seed(42)
    adp = ViewpointContextAdapter().eval()
    p_ref0 = torch.randn(4, 4, 256, 256)
    p_ref1 = torch.randn(4, 4, 256, 256)
    a_ref = torch.randn(4, 4, BLOCK, 8)
    with torch.no_grad():
        j_fwd, fl_fwd = adp.estimate_signed_xyz_jacobian(p_ref0, p_ref1, a_ref)
        j_rev, fl_rev = adp.estimate_signed_xyz_jacobian(p_ref1, p_ref0, a_ref)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            j_bf16, _ = adp.estimate_signed_xyz_jacobian(p_ref0.bfloat16(), p_ref1.bfloat16(), a_ref.bfloat16())
            ctx_bf16 = adp.encode_camera_context(p_ref0.bfloat16(), p_ref1.bfloat16(), a_ref.bfloat16())
    assert j_bf16.dtype == torch.float32 and ctx_bf16[0].shape == (4, 32)
    assert float(j_fwd.abs().max()) > 1e-4, "Signed Jacobian must be non-trivial on distinct frames!"
    assert torch.allclose(fl_rev, -fl_fwd, atol=1e-5), f"Signed flow failed reversal: max diff={(fl_rev + fl_fwd).abs().max()}"
    assert torch.allclose(j_rev, -j_fwd, atol=1e-5), f"XYZ Ridge Jacobian failed reversal: max diff={(j_rev + j_fwd).abs().max()}"


def test_so3_pose_delta_eliminates_pi_wrap_explosion():
    """Crossing +/-pi Euler boundary must produce the true small rotation, NOT a 2*pi explosion!"""
    s0 = np.array([0.10, -0.20, 0.30, 3.13, 0.05, -3.12, 0.0], dtype=np.float64)
    s1 = np.array([0.12, -0.19, 0.30, -3.13, 0.06, 3.14, 0.0], dtype=np.float64)
    naive_norm = float(np.linalg.norm(s1[:6] - s0[:6]))
    so3_delta = pose_delta_6d_so3(s0, s1)
    so3_norm = float(np.linalg.norm(so3_delta))
    assert naive_norm > 8.0  # naive subtraction sees ~2*pi explosion on two axes!
    assert so3_norm < 0.15  # true geodesic displacement is tiny!
    assert np.allclose(so3_delta[:3], s1[:3] - s0[:3], atol=1e-9)
