"""Holistic Core Module 2: Confidence-Gated Multi-Horizon Causal Weighting (`M_world`) & On-Manifold Stage Retrieval.

Domain-agnostic planning primitives that work identically on ANY frozen OmniFiber-JEPA world model with ZERO task IDs,
ZERO object labels, and ZERO simulator state:
  1. `compute_confidence_gated_causal_weights`:
     - Uses paired `+a / -a` perturbations across immediate (`h=1`) and delayed (`h=2..4`) horizons inside the frozen
       world model to separate `M_self` (directly actuated effector/agent) from `M_world` (indirectly movable objects).
     - Computes an automatic, task-free confidence gate `alpha_obj in [0, 1]` measuring whether `M_world` is spatially
       concentrated AND overlaps the start-vs-goal difference `||p_cur - p_goal||^2`.
     - Automatically focuses cost onto indirectly movable objects in manipulation scenes (Cube, PushT, Grid9 L3) while
       smoothly falling back to full-scene matching in self-navigation scenes (TwoRoom, Reacher, Grid9 L0/L1/L4/L5)!
  2. `OnManifoldStageRetriever`:
     - Replaces off-manifold synthetic reverse-latent regression (`q_theta -> z_stage`) with retrieval of REAL encoded
       pre-motion frames from training replay, guaranteeing 100% encoder-manifold validity for every candidate subgoal!
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from .causal_stage import compute_multi_horizon_causal_masks


@torch.no_grad()
def compute_confidence_gated_causal_weights(
    rollout_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    p_cur: Tensor,
    p_goal: Tensor,
    act_dim: int,
    *,
    vel0: Tensor | None = None,
    horizons: tuple[int, ...] = (1, 2, 4),
    n_probes: int = 8,
    max_obj_blend: float = 0.65,
    self_suppress: float = 0.35,
) -> dict[str, Tensor | float]:
    """Compute automatic confidence-gated patch weights blending standard diff with indirect-object `M_world`.

    Args:
      rollout_fn: Callable `(p0 [K, N, D], vel0 [K, N, D], acts [K, H_max, act_dim]) -> pm [K, H_max, N, D]`
      p_cur:      `[1, N, D]` current encoded spatial patches
      p_goal:     `[1, N, D]` goal encoded spatial patches
      act_dim:    Active action dimensionality
    Returns dict containing:
      w_patch:    `[N]` normalized mean-1.0 patch weights ready for ANY CEM cost
      alpha_obj:  scalar float in `[0, max_obj_blend]` indicating detected indirect-manipulation confidence
      m_self:     `[N]` immediate-sensitivity mask
      m_world:    `[N]` delayed-minus-immediate indirect-object mask
    """
    # Baseline start-vs-goal difference weights (mean = 1.0)
    diff_sg = (p_cur[0].float() - p_goal[0].float()).square().mean(dim=-1)  # [N]
    diff_norm = diff_sg / diff_sg.mean().clamp_min(1e-5)
    w_base = 0.20 + 0.80 * diff_norm
    w_base = w_base / w_base.mean().clamp_min(1e-5)

    v_in = torch.zeros_like(p_cur.float()) if vel0 is None else vel0.float()
    masks = compute_multi_horizon_causal_masks(
        rollout_fn,
        p_cur.float(),
        v_in,
        act_dim=act_dim,
        horizons=horizons,
        n_probes=n_probes,
    )
    m_self = masks["m_self"][0].float()    # [N]
    m_world = masks["m_world"][0].float()  # [N]

    # Spatial concentration & start-goal overlap measure (ZERO task IDs!)
    mw_mean = float(m_world.mean().clamp_min(1e-6).item())
    mw_max = float(m_world.amax().item())
    ms_max = float(m_self.amax().clamp_min(1e-6).item())
    spiky = mw_max / mw_mean  # > 2.5 when concentrated on a compact manipulable object
    rel_strength = mw_max / ms_max

    mw_unit = m_world / mw_mean
    ms_unit = m_self / m_self.mean().clamp_min(1e-6)
    overlap = float((mw_unit * diff_norm).mean().item())

    # Smooth confidence gate: high ONLY when localized delayed-motion object overlaps the goal change!
    c_spiky = max(0.0, min(1.0, (spiky - 1.5) / 3.0))
    c_rel = max(0.0, min(1.0, (rel_strength - 0.15) / 0.50))
    c_ov = max(0.0, min(1.0, (overlap - 1.0) / 1.5))
    alpha_obj = float(max_obj_blend * c_spiky * c_rel * (0.40 + 0.60 * c_ov))

    # Indirect-object focus weight: boosts `M_world` & goal-changed non-self patches, downweights `M_self`!
    suppress = (1.0 - self_suppress * (ms_unit / (ms_unit.amax().clamp_min(1e-5)))).clamp(0.25, 1.0)
    w_obj_raw = (0.20 + 0.80 * diff_norm * suppress) * (0.35 + 0.65 * mw_unit)
    w_obj = w_obj_raw / w_obj_raw.mean().clamp_min(1e-5)

    w_patch = (1.0 - alpha_obj) * w_base + alpha_obj * w_obj
    w_patch = w_patch / w_patch.mean().clamp_min(1e-5)
    return {
        "w_patch": w_patch,
        "alpha_obj": round(alpha_obj, 4),
        "spiky": round(spiky, 3),
        "overlap": round(overlap, 3),
        "m_self": m_self,
        "m_world": m_world,
    }


class OnManifoldStageRetriever:
    """Retrieves REAL on-manifold pre-motion latent states from training replay (ZERO off-manifold drift!).

    Indexes `(p_pre, p_post, a_contact)` pairs directly from unlabeled training episodes right before high-energy
    visual change events. At planning time, retrieves top-`K` real staging frames matching the goal transition
    and returns them for forward-JEPA reachability verification!
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.p_pre: Tensor | None = None    # [M, N, D] float16
        self.p_post: Tensor | None = None   # [M, N, D] float16
        self.k_post: Tensor | None = None   # [M, D] L2-normalized pooled key for fast retrieval
        self.k_pre: Tensor | None = None    # [M, D] L2-normalized pooled pre-state key

    @torch.no_grad()
    def build_index(self, p_pre: Tensor, p_post: Tensor) -> dict:
        """Store real on-manifold pre/post contact latent pairs `[M, N, D]`."""
        self.p_pre = p_pre.half().to(self.device)
        self.p_post = p_post.half().to(self.device)
        self.k_pre = F.normalize(p_pre.float().mean(dim=1), dim=-1).to(self.device)
        self.k_post = F.normalize(p_post.float().mean(dim=1), dim=-1).to(self.device)
        return {"indexed_on_manifold_events": int(p_pre.shape[0])}

    @torch.no_grad()
    def retrieve_candidates(
        self,
        p_cur: Tensor,
        p_goal: Tensor,
        *,
        top_k: int = 8,
        cur_weight: float = 0.35,
    ) -> tuple[Tensor, Tensor]:
        """Return top-`K` REAL on-manifold staging latents `[K, N, D]` & retrieval scores `[K]`."""
        assert self.p_pre is not None and self.k_post is not None and self.k_pre is not None
        q_cur = F.normalize(p_cur[0].float().mean(dim=0, keepdim=True), dim=-1)    # [1, D]
        q_goal = F.normalize(p_goal[0].float().mean(dim=0, keepdim=True), dim=-1)  # [1, D]
        sim_goal = (self.k_post @ q_goal.T).squeeze(-1)  # [M] post-contact matches desired goal
        sim_cur = (self.k_pre @ q_cur.T).squeeze(-1)     # [M] pre-contact is close/reachable from current
        score = (1.0 - cur_weight) * sim_goal + cur_weight * sim_cur
        k_eff = min(top_k, int(score.shape[0]))
        vals, idx = score.topk(k_eff, dim=0)
        return self.p_pre[idx].float(), vals.float()
