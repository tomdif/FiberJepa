"""Holistic Core Module 3: Domain-Agnostic Model-Based Imagined DAgger (`System-2 CEM -> <5ms System-1 Direct`).

Why this improves the ENTIRE OmniFiber-JEPA architecture across ALL domains (Grid9, PushT, Cube, TwoRoom, Reacher):
  One-shot offline behavioral cloning / distillation suffers from test-time covariate shift: a single suboptimal move
  puts the fast reactive policy in an unfamiliar state off the offline replay manifold, where it oscillates or stalls.

  `ImaginedDAgger` solves covariate shift with **ZERO extra simulator queries** and **ZERO added inference latency**
  by running DAgger (Ross et al.) ENTIRELY inside the frozen JEPA world model's latent imagination:
    1. Start from real encoded replay pairs `(p_0, h_ctx_0, p_goal)` (optionally event-aligned).
    2. Roll out the current Round-`r` fast policy `pi_fast` inside the frozen world model for `t = 1..T_imag` steps.
    3. Measure residual latent distance to `p_goal` and latent progress at every imagined step; mine the exact
       on-policy states where `pi_fast` stalled or failed to close the gap (high-value covariate-shift states!).
    4. Query the frozen world model's slow planner (`CEM`) at those imagined on-policy states to produce corrective
       optimal action labels `(elites, q_teacher)` and aggregate `D_new = D_prev U D_dagger`.
    5. Retrain ONLY the fast `<5 ms` policy head (`world_model_max_abs_diff == 0.0`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass
class ImaginedDAggerBatch:
    """Aggregated on-policy imagined states & slow-teacher corrective labels."""

    p_states: Tensor    # [M, N, D] imagined on-policy states
    h_ctxs: Tensor      # [M, H_dim] imagined on-policy history contexts
    p_goals: Tensor     # [M, N, D] original goals
    elites: Tensor      # [M, K_el, H, A] teacher action plans
    q_targets: Tensor   # [M, ...] teacher step-0 action or categorical distribution
    weights: Tensor     # [M] sample priority weights (teacher improvement x stall focus)
    mean_teacher_imp: float
    hard_state_fraction: float


@torch.no_grad()
def mine_imagined_dagger_states(
    *,
    p0_init: Tensor,
    vel0_init: Tensor,
    p_hist_init: Tensor,
    a_hist_init: Tensor,
    p_goal: Tensor,
    w_ctrl: Tensor,
    fast_action_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    world_step_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
    teacher_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]],
    rollout_steps: int = 4,
    keep_top_frac: float = 0.50,
) -> ImaginedDAggerBatch:
    """Execute one domain-agnostic round of Imagined DAgger strictly inside a frozen JEPA world model.

    Args:
      p0_init:        `[B, N, D]` starting spatial patch latents
      vel0_init:      `[B, N, D]` starting spatial latent velocities
      p_hist_init:    `[B, H_h, N, D]` starting latent history frames
      a_hist_init:    `[B, H_h-1, A]` starting action history
      p_goal:         `[B, N, D]` target goal latents
      w_ctrl:         `[B, N]` controllability / causal focus weights
      fast_action_fn: `(p_cur, p_goal, h_ctx) -> a_exec [B, A]` (current fast `<5 ms` policy)
      world_step_fn:  `(p_cur, vel, p_hist, a_hist, a_exec) -> (p_nxt, vel_nxt, p_hist_nxt, a_hist_nxt, h_ctx_nxt)`
      teacher_fn:     `(p_cur, vel, h_ctx, p_goal, w_ctrl) -> (elites, q_target, best_cost)` (frozen slow CEM)
      rollout_steps:  Number of imagined fast-policy steps to unroll (`t = 1..rollout_steps`)
      keep_top_frac:  Fraction of hardest unresolved imagined states to relabel with `teacher_fn`
    """
    b_n = p0_init.shape[0]
    p_cur = p0_init
    vel = vel0_init
    p_hist = p_hist_init
    a_hist = a_hist_init

    # Collect intermediate imagined states along the fast policy's own rollout
    cand_p, cand_vel, cand_hc, cand_pg, cand_wc, cand_err = [], [], [], [], [], []
    init_d = ((p_cur.float() - p_goal.float()).square().mean(dim=-1) * w_ctrl.float()).mean(dim=-1).clamp_min(1e-4)

    # First obtain initial h_ctx via zero-step / caller-provided step helper? No, pass h_ctx through world_step_fn on t>=1:
    # Step 0 uses fast_action_fn after deriving h_ctx from initial history via world_step_fn with None action!
    _, _, _, _, h_ctx = world_step_fn(p_cur, vel, p_hist, a_hist, None)

    for _ in range(rollout_steps):
        a_exec = fast_action_fn(p_cur, p_goal, h_ctx)
        p_cur, vel, p_hist, a_hist, h_ctx = world_step_fn(p_cur, vel, p_hist, a_hist, a_exec)
        cur_d = ((p_cur.float() - p_goal.float()).square().mean(dim=-1) * w_ctrl.float()).mean(dim=-1)
        # Relative remaining distance (> 0.25 means the fast policy has NOT yet reached the goal!)
        rel_rem = cur_d / init_d
        cand_p.append(p_cur)
        cand_vel.append(vel)
        cand_hc.append(h_ctx)
        cand_pg.append(p_goal)
        cand_wc.append(w_ctrl)
        cand_err.append(rel_rem)

    all_p = torch.cat(cand_p, dim=0)
    all_vel = torch.cat(cand_vel, dim=0)
    all_hc = torch.cat(cand_hc, dim=0)
    all_pg = torch.cat(cand_pg, dim=0)
    all_wc = torch.cat(cand_wc, dim=0)
    all_err = torch.cat(cand_err, dim=0)

    # Select the top `keep_top_frac` hardest unresolved on-policy states (covariate shift mining!)
    total_m = all_p.shape[0]
    n_keep = max(b_n, int(round(total_m * keep_top_frac)))
    n_keep = min(total_m, n_keep)
    hard_frac = float((all_err > 0.30).float().mean().item())
    top_idx = all_err.topk(n_keep, dim=0).indices

    sel_p = all_p[top_idx]
    sel_vel = all_vel[top_idx]
    sel_hc = all_hc[top_idx]
    sel_pg = all_pg[top_idx]
    sel_wc = all_wc[top_idx]

    # Query slow teacher (CEM) strictly on those mined imagined on-policy states!
    elites, q_targets, best_cost = teacher_fn(sel_p, sel_vel, sel_hc, sel_pg, sel_wc)
    d_sel = ((sel_p.float() - sel_pg.float()).square().mean(dim=-1) * sel_wc.float()).mean(dim=-1).clamp_min(1e-4)
    rel_imp = ((d_sel - best_cost.float()) / d_sel).clamp(0.0, 1.0)
    weights = 0.50 + 1.50 * rel_imp

    return ImaginedDAggerBatch(
        p_states=sel_p.detach(),
        h_ctxs=sel_hc.detach(),
        p_goals=sel_pg.detach(),
        elites=elites.detach(),
        q_targets=q_targets.detach(),
        weights=weights.detach(),
        mean_teacher_imp=round(float(rel_imp.mean().item()), 4),
        hard_state_fraction=round(hard_frac, 4),
    )
