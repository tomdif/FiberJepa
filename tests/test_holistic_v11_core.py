"""Unit tests for OmniFiber-JEPA v11 Holistic Core Modules (`micro_horizon`, `causal_planner`, `imagined_dagger`)."""

from __future__ import annotations

import torch

from fiberjepa.causal_planner import OnManifoldStageRetriever, compute_confidence_gated_causal_weights
from fiberjepa.entity_policy import RelationalEntityPolicyHead
from fiberjepa.imagined_dagger import mine_imagined_dagger_states
from fiberjepa.micro_horizon import MicroStepLatentHead, consecutive_hold_micro_cost


def test_micro_step_head_zero_init_and_hold_cost() -> None:
    """MicroStepLatentHead starts at exact static persistence, backprops cleanly, and prefers calm 3-frame holds."""
    head = MicroStepLatentHead(patch_dim=32, act_channels=8, hidden_dim=32, depth=2, grid_size=4)
    p0 = torch.randn(2, 16, 32)
    v0 = torch.zeros_like(p0)
    acts = torch.randn(2, 4, 8)
    mask = torch.ones(2, 8)

    preds = head.rollout_micro(p0, v0, acts, mask)
    assert preds.shape == (2, 4, 16, 32)
    # Zero-initialized out_proj starts at exact static persistence!
    assert torch.allclose(preds[:, 0], p0, atol=1e-6)

    loss = (preds - torch.randn_like(preds)).square().mean()
    loss.backward()
    assert head.out_proj.weight.grad is not None and head.out_proj.weight.grad.abs().sum() > 0

    # Hold-3 cost must prefer a calm 3-step hold over a trajectory that touches goal briefly then overshoots!
    pg = torch.zeros(1, 16, 32)
    w = torch.ones(16)
    calm = torch.full((1, 4, 16, 32), 0.1)
    overshoot = torch.stack(
        [torch.full((16, 32), 1.0), torch.full((16, 32), 0.0), torch.full((16, 32), 1.5), torch.full((16, 32), 2.0)],
        dim=0,
    )[None]
    costs, _ = consecutive_hold_micro_cost(torch.cat((calm, overshoot), dim=0), pg, w, hold_len=3)
    assert float(costs[0]) < float(costs[1])


def test_confidence_gated_causal_weights_separates_manipulation_vs_navigation() -> None:
    """Task-free M_world gate automatically focuses on indirect objects in manipulation and falls back in navigation."""
    p_cur = torch.zeros(1, 16, 8)
    p_goal = torch.zeros(1, 16, 8)
    # Goal differs at object patches 12..13 AND effector patches 0..1
    p_goal[:, 0:2] = 1.0
    p_goal[:, 12:14] = 1.0

    # Synthetic manipulation world: patches 0..1 respond at h=1 (effector); patches 12..13 respond ONLY at h>=2 (object!)
    def _manip_rollout(p_in: torch.Tensor, v_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        k_b, h_m, _ = a_in.shape
        outs = []
        u0 = a_in[:, 0, 0]  # [K]
        for h in range(1, h_m + 1):
            out = p_in.clone()
            out[:, 0:2, :] += u0[:, None, None] * 1.0
            if h >= 2:
                out[:, 12:14, :] += u0[:, None, None] * 1.2
            outs.append(out)
        return torch.stack(outs, dim=1)

    # Synthetic self-navigation world: only patches 0..1 move immediately; no delayed-only object patches!
    def _nav_rollout(p_in: torch.Tensor, v_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        k_b, h_m, _ = a_in.shape
        u0 = a_in[:, 0, 0]
        outs = []
        for _ in range(h_m):
            out = p_in.clone()
            out[:, 0:2, :] += u0[:, None, None] * 1.0
            outs.append(out)
        return torch.stack(outs, dim=1)

    res_manip = compute_confidence_gated_causal_weights(_manip_rollout, p_cur, p_goal, act_dim=2, n_probes=6)
    res_nav = compute_confidence_gated_causal_weights(_nav_rollout, p_cur, p_goal, act_dim=2, n_probes=6)

    assert res_manip["alpha_obj"] > 0.25, f"Expected manipulation confidence > 0.25, got {res_manip['alpha_obj']}"
    assert res_nav["alpha_obj"] == 0.0, f"Expected navigation fallback == 0.0, got {res_nav['alpha_obj']}"
    # In manipulation, indirect object patches (12..13) MUST receive higher weight than directly-controlled effector (0..1)!
    w_m = res_manip["w_patch"]
    assert float(w_m[12:14].mean()) > float(w_m[0:2].mean())


def test_on_manifold_stage_retriever_finds_matching_real_pre_state() -> None:
    """Retriever selects the exact real on-manifold pre-motion frame whose post-state aligns with p_goal."""
    torch.manual_seed(0)
    p_pre = torch.randn(20, 16, 32)
    p_post = torch.randn(20, 16, 32)
    p_goal = p_post[7:8].clone()
    p_cur = p_pre[7:8].clone()

    ret = OnManifoldStageRetriever(torch.device("cpu"))
    info = ret.build_index(p_pre, p_post)
    assert info["indexed_on_manifold_events"] == 20
    cands, scores = ret.retrieve_candidates(p_cur, p_goal, top_k=3)
    assert cands.shape == (3, 16, 32) and scores.shape == (3,)
    # Top-1 retrieved candidate must be exact real frame #7 (within fp16 storage precision)!
    assert torch.allclose(cands[0], p_pre[7], atol=1e-2)


def test_imagined_dagger_mines_hard_on_policy_states() -> None:
    """ImaginedDAgger unrolls fast policy inside frozen world model and queries teacher on hardest unresolved states."""
    B, N, D, A = 4, 8, 16, 2
    p0 = torch.zeros(B, N, D)
    v0 = torch.zeros(B, N, D)
    p_hist = torch.zeros(B, 3, N, D)
    a_hist = torch.zeros(B, 2, A)
    p_goal = torch.ones(B, N, D)
    w_ctrl = torch.ones(B, N)

    def _fast_act(p_c, pg, hc):
        return torch.ones(p_c.shape[0], A) * 0.1

    def _step(p_c, vel, ph, ah, act):
        if act is None:
            return p_c, vel, ph, ah, torch.zeros(p_c.shape[0], 12)
        p_n = p_c + 0.05  # slow progress so states stay unresolved
        return p_n, p_n - p_c, torch.cat((ph[:, 1:], p_n[:, None]), 1), torch.cat((ah[:, 1:], act[:, None]), 1), torch.zeros(p_c.shape[0], 12)

    def _teacher(p_s, v_s, hc_s, pg_s, wc_s):
        m = p_s.shape[0]
        return torch.zeros(m, 8, 8, A), torch.full((m, 5), 0.2), torch.full((m,), 0.1)

    batch = mine_imagined_dagger_states(
        p0_init=p0, vel0_init=v0, p_hist_init=p_hist, a_hist_init=a_hist, p_goal=p_goal, w_ctrl=w_ctrl,
        fast_action_fn=_fast_act, world_step_fn=_step, teacher_fn=_teacher,
        rollout_steps=4, keep_top_frac=0.5,
    )
    assert batch.p_states.shape == (8, N, D)  # 50% of 4*4 = 8 hardest states mined!
    assert batch.q_targets.shape == (8, 5)
    assert batch.hard_state_fraction == 1.0
    assert batch.mean_teacher_imp > 0.5


def test_relational_entity_policy_head_uses_pairwise_slot_geometry() -> None:
    """RelationalEntityPolicyHead preserves distinct entity slots & responds to pairwise 2D slot coordinate shifts."""
    torch.manual_seed(7)
    head = RelationalEntityPolicyHead(slot_dim=32, ctx_dim=32, hidden_dim=32, n_layers=2, heads=4, n_discrete=5, dropout=0.0).eval()
    s0 = torch.randn(2, 6, 32)
    sg = torch.randn(2, 6, 32)
    c0 = torch.randn(2, 6, 2)
    cg = torch.randn(2, 6, 2)
    ctx = torch.randn(2, 32)
    logits_a = head(s0, c0, sg, cg, ctx)
    assert logits_a.shape == (2, 5)
    # Shifting one entity slot's goal coordinate must change the output logits (unlike mean-pooling!)
    cg_shift = cg.clone()
    cg_shift[:, 0] += 2.0
    logits_b = head(s0, c0, sg, cg_shift, ctx)
    assert float((logits_a - logits_b).abs().max()) > 1e-3
