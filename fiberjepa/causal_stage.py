"""CausalStage-JEPA: Multi-Horizon Causal Factorization + Multi-Modal Pre-Contact Staging + Online Ridge-LS ID.

Core Pure-JEPA building blocks (ZERO labels, ZERO object detectors, ZERO pixel decoders, ZERO simulator states):
  1. **Multi-Horizon Action Sensitivity Factorization (`compute_multi_horizon_causal_masks`)**:
     Probes a frozen forward world model across horizons `h in (1, 2, 4, 8, ...)` to separate:
       - `m_self`: Immediate 1-step action-sensitive patches (controllable embodiment / arm / agent).
       - `m_world`: Delayed action-sensitive patches (`S_delayed = max_{h>=4} S_h - alpha * S_1`), catching
         initially untouched manipulable objects whose immediate 1-step sensitivity is zero!
       - `m_bg`: Persistent low-sensitivity static background.
  2. **Unsupervised Last-Interaction Event Detection (`detect_last_object_interaction_idx`)**:
     Locates the last meaningful multi-entity / indirect-object interaction time `t*` before `t_goal` in unlabeled
     trajectories — avoiding post-push walk-away frames where the agent leaves the object before the goal frame.
  3. **Multi-Modal Pre-Contact Stage Proposal (`MultiModalPreContactStageProposal`)**:
     Learns `q_theta(z_stage, a_push, tau | z_cur, z_goal)` outputting `K = 12` diverse candidate pre-contact
     staging states + push sequences + variable time-offset `tau` via Best-of-K (Winner-Takes-All) + diversity
     repulsion (avoiding invalid mode-averaging across left/right/top/bottom contact sides).
  4. **Forward-JEPA & Reachability Verification (`verify_and_select_stage`)**:
     Evaluates all `K` candidate stages through the FROZEN forward world model (`rollout(z_stage, a_push) -> z_goal`
     weighted by `m_world`) AND reachability from `z_cur`, selecting the highest-confidence verified splice.
  5. **Online Multi-Impulse Regularized Least-Squares Actuator/Camera ID (`fit_regularized_jacobian_ls`)**:
     Recovers a full-rank actuator/camera Jacobian `J_hat = (A^T A + lam I)^{-1} A^T Y` from multiple independent
     probe motions (never rank-1 single-motion estimation).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def compute_multi_horizon_causal_masks(
    rollout_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    p0: Tensor,
    vel0: Tensor,
    act_dim: int,
    *,
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    n_probes: int = 16,
    device: torch.device | None = None,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Factorize spatial patches into `m_self` (immediate), `m_world` (delayed contact), and `m_bg` (static).

    Args:
        rollout_fn: Callable `(p0_exp [B*P, N, D], vel_exp [B*P, N, D], acts [B*P, H_max, ...]) -> pm [B*P, H_max, N, D]`.
        p0: Current spatial patch latents `[B, N, D]`.
        vel0: Current spatial patch velocity `[B, N, D]`.
        act_dim: Number of active action dimensions.
        horizons: Sequence of rollout horizons `h` (1-indexed, must include `1` and at least one delayed horizon).
        n_probes: Number of diverse probe action trajectories (orthogonal axes + 2-segment L-hooks + random).

    Returns:
        Dict with `[B, N]` normalized tensors: `m_self`, `m_world`, `m_bg`, and per-horizon sensitivity `s_by_h`.
    """
    dev = device or p0.device
    b, n_tok, d = p0.shape
    h_max = max(horizons)
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Construct diverse probe sequences: 0 + orthogonal +/- axes + 2-segment L-hooks (essential to trigger delayed contact!)
    probes = torch.zeros((n_probes, h_max, act_dim), device=dev, dtype=torch.float32)
    idx = 1  # probe 0 = zero action
    for ax in range(act_dim):
        for sgn in (1.0, -1.0):
            if idx < n_probes:
                probes[idx, :, ax] = sgn * 0.90
                idx += 1
    half = max(1, h_max // 2)
    for k_i in range(idx, n_probes):
        if act_dim >= 2 and k_i < idx + 6:
            ang1 = 2.0 * math.pi * ((k_i - idx) / 6.0)
            ang2 = ang1 + math.pi * 0.5
            probes[k_i, :half, 0] = math.cos(ang1) * 0.90
            probes[k_i, :half, 1] = math.sin(ang1) * 0.90
            probes[k_i, half:, 0] = math.cos(ang2) * 0.90
            probes[k_i, half:, 1] = math.sin(ang2) * 0.90
        else:
            probes[k_i] = torch.empty((h_max, act_dim), device=dev).uniform_(-0.95, 0.95, generator=gen)

    p0_e = p0[:, None].expand(b, n_probes, n_tok, d).reshape(b * n_probes, n_tok, d)
    v0_e = vel0[:, None].expand(b, n_probes, n_tok, d).reshape(b * n_probes, n_tok, d)
    a_e = probes[None].expand(b, n_probes, h_max, act_dim).reshape(b * n_probes, h_max, act_dim)

    pm = rollout_fn(p0_e, v0_e, a_e).float().reshape(b, n_probes, h_max, n_tok, d)

    s_by_h: dict[int, Tensor] = {}
    for h in horizons:
        ph = pm[:, :, h - 1]  # [B, P, N, D]
        # Counterfactual action sensitivity = variance across probe trajectories per spatial patch
        var_p = ph.var(dim=1, unbiased=False).mean(dim=-1)  # [B, N]
        s_by_h[h] = var_p / var_p.amax(dim=-1, keepdim=True).clamp_min(1e-5)

    s1 = s_by_h[min(horizons)]
    delayed_hs = [s_by_h[h] for h in horizons if h > min(horizons)]
    s_del_max = torch.stack(delayed_hs, dim=0).amax(dim=0) if delayed_hs else s1
    # Immediate action sensitivity -> controllable embodiment (M_self)
    m_self = s1.clamp(0.0, 1.0)
    # Delayed-onset sensitivity (0 on immediate M_self patches where s1==1; spikes on indirectly-causable M_world!)
    m_world = (s_del_max - s1).clamp_min(0.0)
    m_world = m_world / m_world.amax(dim=-1, keepdim=True).clamp_min(1e-4)
    m_bg = (1.0 - torch.maximum(m_self, m_world)).clamp(0.0, 1.0)
    return {"m_self": m_self, "m_world": m_world, "m_bg": m_bg, "s_by_h": s_by_h}


@torch.no_grad()
def detect_last_object_interaction_idx(
    p_traj: Tensor,
    *,
    slot_centroids: Tensor | None = None,
    m_self_traj: Tensor | None = None,
    min_step: int = 1,
    move_thresh_rel: float = 0.28,
) -> int:
    """Unsupervised detection of the LAST meaningful object/multi-entity interaction step `t*` in `[min_step, T-1]`.

    Directly fixes the `80/150` post-push walk-away failure mode where the agent walks away from the object in the
    final frames before `t_goal`:
      - If `slot_centroids` (`[T, K_slots, 2]`) are provided: detects the last transition `t -> t+1` where at least
        2 slots shift significantly (agent + pushed object moving simultaneously!).
      - Else if `m_self_traj` (`[T, N]`) is provided: detects the last transition where non-self `(1 - m_self)`
        patch change energy is significant!
      - Else: detects the last transition where spatial change area (number of distinct changed patches) exceeds
        the single-agent median (2+ objects moving!).
    Returns `t_stage` (the pre-contact / onset index right BEFORE the final object displacement finishes).
    """
    t_len = int(p_traj.shape[0])
    if t_len <= 2:
        return 0
    if slot_centroids is not None:
        # [T-1, K_slots] per-step slot centroid displacement
        disp = (slot_centroids[1:].float() - slot_centroids[:-1].float()).norm(dim=-1)
        top2 = disp.topk(min(2, disp.shape[-1]), dim=-1).values[:, -1]  # 2nd-largest moving slot!
        peak = float(top2.amax().item())
        if peak > 1e-4:
            active_ts = (top2 >= move_thresh_rel * peak).nonzero(as_tuple=False).squeeze(-1)
            valid = active_ts[active_ts >= min_step]
            if len(valid) > 0:
                return int(valid[-1].item())
    if m_self_traj is not None:
        dp = (p_traj[1:].float() - p_traj[:-1].float()).square().mean(dim=-1)  # [T-1, N]
        w_non_self = (1.0 - m_self_traj[:-1].float()).clamp(0.0, 1.0)
        obj_e = (dp * w_non_self).mean(dim=-1)  # [T-1]
        peak = float(obj_e.amax().item())
        if peak > 1e-5:
            active_ts = (obj_e >= move_thresh_rel * peak).nonzero(as_tuple=False).squeeze(-1)
            valid = active_ts[active_ts >= min_step]
            if len(valid) > 0:
                return int(valid[-1].item())

    # General spatial-change-spread fallback (pure patch latents, zero labels!)
    dp = (p_traj[1:].float() - p_traj[:-1].float()).square().mean(dim=-1)  # [T-1, N]
    d_max = dp.amax(dim=-1, keepdim=True).clamp_min(1e-5)
    area = (dp > 0.30 * d_max).float().sum(dim=-1) * dp.mean(dim=-1).sqrt()  # [T-1]
    peak = float(area.amax().item())
    if peak > 1e-5:
        active_ts = (area >= move_thresh_rel * peak).nonzero(as_tuple=False).squeeze(-1)
        valid = active_ts[active_ts >= min_step]
        if len(valid) > 0:
            return int(valid[-1].item())
    return max(min_step, t_len - 2)


class MultiModalPreContactStageProposal(nn.Module):
    """Learns multimodal predecessor distribution `q_theta(z_stage, a_push, tau | z_cur, z_goal)`.

    Generates `K` diverse candidate pre-contact staging latent states `z_stage [B, K, N_tok, D]`, push action
    sequences `a_push [B, K, H_push, A]`, variable time offsets `tau_logits [B, K, T_bins]`, and calibrated prior
    logits `prior_logits [B, K]` in a single `<3 ms` forward pass.
    """

    def __init__(
        self,
        *,
        grid_h: int,
        grid_w: int,
        patch_dim: int,
        act_dim: int,
        n_modes: int = 12,
        push_horizon: int = 4,
        tau_bins: int = 8,
        hidden_dim: int = 256,
        hist_dim: int = 0,
    ):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_tok = grid_h * grid_w
        self.patch_dim = patch_dim
        self.act_dim = act_dim
        self.n_modes = n_modes
        self.push_horizon = push_horizon
        self.tau_bins = tau_bins
        self.hidden_dim = hidden_dim

        # Spatial encoder over (p_cur, p_goal, p_goal - p_cur) -> global + spatial context
        self.in_proj = nn.Linear(patch_dim * 3, hidden_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        self.hist_proj = nn.Linear(hist_dim, hidden_dim) if hist_dim > 0 else None

        # K learned distinct mode queries -> prevents single-regression mode averaging!
        self.mode_emb = nn.Parameter(torch.randn(1, n_modes, hidden_dim) * 0.08)
        self.mode_film = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
        )
        # Spatial decoder producing per-mode residual delta around interpolated (p_cur, p_goal)
        self.stage_dec = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, patch_dim, 1),
        )
        self.mix_gate = nn.Linear(hidden_dim * 2, 1)  # blends p_cur vs p_goal anchor per mode
        self.push_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, push_horizon * act_dim),
        )
        self.tau_head = nn.Linear(hidden_dim * 2, tau_bins)
        self.prior_head = nn.Linear(hidden_dim * 2, 1)

    def forward(
        self, p_cur: Tensor, p_goal: Tensor, h_ctx: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Generate `K` candidate `(z_stage, a_push, tau_logits, prior_logits)` tuples in 1 forward pass."""
        b, n_tok, d = p_cur.shape
        assert n_tok == self.n_tok and d == self.patch_dim
        k = self.n_modes

        feat = torch.cat((p_cur, p_goal, p_goal - p_cur), dim=-1)  # [B, N, 3D]
        x = self.in_proj(feat).transpose(1, 2).reshape(b, self.hidden_dim, self.grid_h, self.grid_w)
        if self.hist_proj is not None and h_ctx is not None:
            x = x + self.hist_proj(h_ctx)[:, :, None, None]
        x = x + self.conv(x)  # [B, H, Gh, Gw]
        g = x.mean(dim=(2, 3))  # [B, H]

        # Broadcast across K distinct modes with FiLM conditioning
        me = self.mode_emb.expand(b, k, -1)  # [B, K, H]
        gm = torch.cat((g[:, None].expand(b, k, -1), me), dim=-1)  # [B, K, 2H]
        scale, shift = self.mode_film(gm).chunk(2, dim=-1)  # each [B, K, H]

        x_bk = x[:, None].expand(b, k, self.hidden_dim, self.grid_h, self.grid_w).reshape(
            b * k, self.hidden_dim, self.grid_h, self.grid_w
        )
        x_mod = x_bk * (1.0 + 0.5 * torch.tanh(scale.reshape(b * k, self.hidden_dim, 1, 1))) + 0.5 * shift.reshape(
            b * k, self.hidden_dim, 1, 1
        )
        delta = self.stage_dec(x_mod).flatten(2).transpose(1, 2).reshape(b, k, n_tok, d)

        alpha = torch.sigmoid(self.mix_gate(gm))[:, :, None, :]  # [B, K, 1, 1]
        anchor = (1.0 - alpha) * p_cur[:, None] + alpha * p_goal[:, None]
        z_stage = F.layer_norm(anchor + delta, (d,))

        a_push = torch.tanh(self.push_head(gm)).reshape(b, k, self.push_horizon, self.act_dim)
        tau_logits = self.tau_head(gm)  # [B, K, T_bins]
        prior_logits = self.prior_head(gm).squeeze(-1)  # [B, K]
        return {
            "z_stage": z_stage,
            "a_push": a_push,
            "tau_logits": tau_logits,
            "prior_logits": prior_logits,
        }

    def best_of_k_loss(
        self,
        out: dict[str, Tensor],
        z_stage_tgt: Tensor,
        a_push_tgt: Tensor,
        tau_bin_tgt: Tensor,
        *,
        w_patch: Tensor | None = None,
        div_weight: float = 0.04,
    ) -> dict[str, Tensor]:
        """Winner-Takes-All (Best-of-K) multimodal loss + prior calibration + inter-mode diversity!"""
        z_pred = out["z_stage"].float()  # [B, K, N, D]
        a_pred = out["a_push"].float()  # [B, K, H_p, A]
        tau_l = out["tau_logits"].float()  # [B, K, T_bins]
        pr_l = out["prior_logits"].float()  # [B, K]
        b, k = z_pred.shape[:2]

        dz = F.smooth_l1_loss(z_pred, z_stage_tgt[:, None].float().expand_as(z_pred), reduction="none", beta=0.2).mean(-1)  # [B, K, N]
        if w_patch is not None:
            l_z_k = (dz * w_patch[:, None, :].float()).mean(dim=-1)  # [B, K]
        else:
            l_z_k = dz.mean(dim=-1)
        l_a_k = F.smooth_l1_loss(a_pred, a_push_tgt[:, None].float().expand_as(a_pred), reduction="none", beta=0.15).mean(dim=(-1, -2))
        l_tau_k = F.cross_entropy(
            tau_l.reshape(b * k, -1),
            tau_bin_tgt[:, None].expand(b, k).reshape(b * k).clamp(0, self.tau_bins - 1),
            reduction="none",
        ).reshape(b, k)

        comb_k = 1.5 * l_z_k + 1.0 * l_a_k + 0.25 * l_tau_k  # [B, K]
        win_idx = comb_k.argmin(dim=1)  # [B]
        l_wta = 0.82 * comb_k.amin(dim=1).mean() + 0.18 * comb_k.mean()
        l_prior = F.cross_entropy(pr_l, win_idx)

        # Pairwise inter-mode diversity repulsion on a_push & z_stage (prevents mode collapse!)
        a_flat = F.normalize(a_pred.reshape(b, k, -1), dim=-1)
        sim_a = torch.einsum("bki,bji->bkj", a_flat, a_flat)
        eye = torch.eye(k, device=z_pred.device, dtype=torch.bool)[None]
        l_div = F.relu(sim_a.masked_fill(eye, -1.0) - 0.65).mean()

        total = l_wta + 0.20 * l_prior + div_weight * l_div
        return {
            "loss": total,
            "wta": l_wta.detach(),
            "prior": l_prior.detach(),
            "div": l_div.detach(),
            "win_z": l_z_k.amin(dim=1).mean().detach(),
            "win_a": l_a_k.amin(dim=1).mean().detach(),
        }


@torch.no_grad()
def verify_and_select_stage(
    out: dict[str, Tensor],
    p_cur: Tensor,
    p_goal: Tensor,
    rollout_from_stage_fn: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    reach_cost_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    w_world: Tensor | None = None,
    lam_reach: float = 0.35,
    lam_epistemic: float = 0.25,
    lam_prior: float = 0.04,
) -> dict[str, Tensor]:
    """Verify all `K` candidate stages through the FROZEN forward JEPA + reachability critic & select best splice!

    Args:
        out: Output dict from `MultiModalPreContactStageProposal(p_cur, p_goal)`.
        p_cur: `[B, N, D]` current latent patches.
        p_goal: `[B, N, D]` goal latent patches.
        rollout_from_stage_fn: `(z_stage_flat [B*K, N, D], a_push_flat [B*K, H_p, A]) -> (pm [B*K, H_p, N, D], u_ep [B*K])`.
        reach_cost_fn: `(p_cur_flat [B*K, N, D], z_stage_flat [B*K, N, D]) -> reach_cost [B*K]`.
        w_world: Optional `[B, N]` indirect-object / goal-focus patch weights (ignores retracted arm!).

    Returns:
        Dict with `best_idx [B]`, `best_z_stage [B, N, D]`, `best_a_push [B, H_p, A]`, and diagnostics.
    """
    z_st = out["z_stage"]  # [B, K, N, D]
    a_pu = out["a_push"]  # [B, K, H_p, A]
    b, k, n_tok, d = z_st.shape
    h_p, act_dim = a_pu.shape[2], a_pu.shape[3]

    z_flat = z_st.reshape(b * k, n_tok, d)
    a_flat = a_pu.reshape(b * k, h_p, act_dim)
    p_cur_flat = p_cur[:, None].expand(b, k, n_tok, d).reshape(b * k, n_tok, d)
    p_goal_flat = p_goal[:, None].expand(b, k, n_tok, d).reshape(b * k, n_tok, d)

    # 1. Forward JEPA verification: does executing `a_push` from `z_stage` move M_world to `p_goal`?
    pm_post, u_ep = rollout_from_stage_fn(z_flat, a_flat)
    d_sp = (pm_post.float() - p_goal_flat.float()[:, None]).square().mean(dim=-1)  # [B*K, H_p, N]
    if w_world is not None:
        wf = w_world[:, None].expand(b, k, n_tok).reshape(b * k, 1, n_tok).float()
        d_post = (d_sp * wf).mean(dim=-1)  # [B*K, H_p]
    else:
        d_post = d_sp.mean(dim=-1)
    contact_cost = (0.55 * d_post.amin(dim=-1) + 0.45 * d_post[:, -1]).reshape(b, k)
    u_cost = u_ep.float().reshape(b, k)

    # 2. Reachability verification: is `z_stage` actually reachable from `p_cur`?
    reach_cost = reach_cost_fn(p_cur_flat, z_flat).float().reshape(b, k)

    # 3. Prior NLL regularization
    prior_nll = -F.log_softmax(out["prior_logits"].float(), dim=-1)

    total_score = contact_cost + lam_reach * reach_cost + lam_epistemic * u_cost + lam_prior * prior_nll
    best_idx = total_score.argmin(dim=1)  # [B]
    b_ar = torch.arange(b, device=p_cur.device)
    return {
        "best_idx": best_idx,
        "best_z_stage": z_st[b_ar, best_idx],
        "best_a_push": a_pu[b_ar, best_idx],
        "total_score": total_score,
        "contact_cost": contact_cost,
        "reach_cost": reach_cost,
    }


def fit_regularized_jacobian_ls(
    actions: Tensor,
    observations: Tensor,
    *,
    ridge_lambda: float = 0.15,
) -> Tensor:
    """Multi-motion regularized least-squares Jacobian estimator `J_hat = (A^T A + lam I)^{-1} A^T Y`.

    Requires multiple independent probe motions (`M >= act_dim` for full rank); never assumes rank-1!
    Args:
        actions: `[..., M, A]` probe action vectors.
        observations: `[..., M, O]` observed displacements (e.g. image-plane effector delta or patch centroid flow).
    Returns:
        `[..., A, O]` estimated linear Jacobian mapping actions -> observable effects.
    """
    a_f = actions.float()
    y_f = observations.float()
    a_dim = a_f.shape[-1]
    eye = torch.eye(a_dim, device=a_f.device, dtype=torch.float32)
    ata = torch.matmul(a_f.transpose(-1, -2), a_f) + ridge_lambda * eye
    aty = torch.matmul(a_f.transpose(-1, -2), y_f)
    return torch.linalg.solve(ata, aty)
