"""Unit tests for CausalStage-JEPA: multi-horizon factorization, last-interaction detection, multimodal staging, Ridge-LS ID."""

from __future__ import annotations

import torch

from fiberjepa.causal_stage import (
    MultiModalPreContactStageProposal,
    compute_multi_horizon_causal_masks,
    detect_last_object_interaction_idx,
    fit_regularized_jacobian_ls,
    verify_and_select_stage,
)


def test_multi_horizon_causal_factorization_separates_delayed_contact():
    """Patch 0 responds immediately at h=1 (M_self); patch 5 responds only at h>=4 (M_world); rest = M_bg!"""
    b, n_tok, d = 2, 16, 8

    def fake_rollout(p0: torch.Tensor, v0: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        bp, h_max, _ = acts.shape
        out = p0[:, None].expand(bp, h_max, n_tok, d).clone()
        # Agent patch 0 moves linearly at every horizon h=1..H
        cum_a = acts.cumsum(dim=1)  # [BP, H, 2]
        out[:, :, 0, :2] += cum_a
        # Delayed manipulable object patch 5 has ZERO sensitivity at h=1,2 and activates only at h>=4!
        if h_max >= 4:
            out[:, 3:, 5, :2] += 1.5 * cum_a[:, 3:]
        return out

    p0 = torch.zeros(b, n_tok, d)
    v0 = torch.zeros(b, n_tok, d)
    res = compute_multi_horizon_causal_masks(fake_rollout, p0, v0, act_dim=2, horizons=(1, 2, 4, 8), n_probes=12)
    m_self, m_world, m_bg = res["m_self"], res["m_world"], res["m_bg"]

    # Patch 0 MUST dominate M_self; Patch 5 MUST have ~0 M_self and dominate M_world; Patch 10 MUST be M_bg!
    assert float(m_self[0, 0]) > 0.95
    assert float(m_self[0, 5]) < 0.05
    assert float(m_world[0, 5]) > 0.95
    assert float(m_world[0, 0]) < 0.05
    assert float(m_bg[0, 10]) > 0.95


def test_detect_last_object_interaction_ignores_post_push_walkaway():
    """When agent pushes object at t=4..6 and walks away alone for t=7..14, detector returns t*=5 (NOT 13!)."""
    T, k_slots = 15, 4
    centroids = torch.zeros(T, k_slots, 2)
    # Slot 0 (agent) moves every step 0..14
    centroids[:, 0, 0] = torch.linspace(-0.8, 0.8, T)
    # Slot 1 (object) moves ONLY during steps 4 -> 5 -> 6, then stays stationary while agent walks away!
    centroids[5, 1, 0] = 0.25
    centroids[6:, 1, 0] = 0.55
    p_traj = torch.zeros(T, 16, 8)

    t_last = detect_last_object_interaction_idx(p_traj, slot_centroids=centroids, min_step=1)
    assert t_last == 5, f"Expected last object-contact step 5 (5->6), got {t_last}"


def test_multimodal_stage_proposal_and_forward_verification():
    """MultiModalPreContactStageProposal trains cleanly via Best-of-K and verify_and_select_stage picks the valid mode!"""
    torch.manual_seed(0)
    prop = MultiModalPreContactStageProposal(grid_h=4, grid_w=4, patch_dim=16, act_dim=2, n_modes=8, push_horizon=3, tau_bins=6, hidden_dim=32)
    p_cur = torch.randn(3, 16, 16)
    p_goal = torch.randn(3, 16, 16)
    out = prop(p_cur, p_goal)
    assert out["z_stage"].shape == (3, 8, 16, 16)
    assert out["a_push"].shape == (3, 8, 3, 2)
    assert out["tau_logits"].shape == (3, 8, 6)
    assert out["prior_logits"].shape == (3, 8)

    # Check backward pass
    loss_d = prop.best_of_k_loss(out, torch.randn(3, 16, 16), torch.randn(3, 3, 2), torch.tensor([1, 3, 5]))
    loss_d["loss"].backward()
    assert prop.mode_emb.grad is not None and float(prop.mode_emb.grad.abs().sum()) > 0.0

    # Verify selection: force mode 5 to match p_goal exactly under rollout and be closest to p_cur!
    with torch.no_grad():
        out_v = prop(p_cur, p_goal)
        out_v["z_stage"][:, 5] = p_cur.clone()
        out_v["a_push"][:, 5] = 0.0
        target_shift = p_goal - p_cur

        def mock_roll(z_s: torch.Tensor, a_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Only mode where z_s == p_cur (mode 5) lands exactly on p_goal!
            pm = z_s[:, None].expand(-1, a_p.shape[1], -1, -1) + target_shift.repeat_interleave(8, dim=0)[:, None]
            return pm, torch.zeros(z_s.shape[0])

        def mock_reach(pc: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
            return (pc - zs).square().mean(dim=(-1, -2))

        sel = verify_and_select_stage(out_v, p_cur, p_goal, mock_roll, mock_reach, lam_reach=0.5, lam_prior=0.0)
        assert (sel["best_idx"] == 5).all()


def test_regularized_jacobian_ls_recovers_full_rank_3d_to_2d():
    """Multi-motion Ridge-LS recovers a full-rank 3D-to-2D camera Jacobian from >= 6 independent probes."""
    torch.manual_seed(7)
    j_true = torch.tensor([[0.0, 1.0], [-1.0, 0.0], [0.5, -0.3]], dtype=torch.float32)  # [3, 2] 90-deg rotated + tilt
    acts = torch.randn(10, 3)
    obs = acts @ j_true
    j_hat = fit_regularized_jacobian_ls(acts, obs, ridge_lambda=1e-4)
    assert (j_hat - j_true).abs().max().item() < 1e-3
