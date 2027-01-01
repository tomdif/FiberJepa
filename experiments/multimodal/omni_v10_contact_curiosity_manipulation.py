"""OmniFiber-JEPA v10.5: Active Contact-Curiosity & Goal-Focus Physical Manipulation (100% Pure-JEPA, Zero State/Labels!).

Directly solves the core scientific gap identified across Fixed `v8` Cube (`CF_6way=98.6%`, `Goal=0.0%`) and
Unfamiliar Contact PushT (`CF_6way=64-76%`, `Goal=10-29%`):
  Why accurate dynamics alone fails to convert into physical manipulation:
    1. **Passive Exploration Misses Contact**: With unfamiliar rotated controls (`90 deg`), passive/frozen exploration
       waves the end-effector in free space and learns near-exact kinematics (`98.6%` CF) while observing near-zero
       object-contact displacements.
    2. **Unweighted Patch MSE Penalizes End-Effector Approach**: On object-goal images where the robot arm starts
       close to its goal-image pose (e.g., retracted-arm `cube_ice_rot90`), moving the 40-patch robot arm toward
       the 4-patch cube increases unweighted MSE 7x more than moving the cube decreases it — rewarding `u = 0`!

Pure-JEPA Solution (ZERO object detectors, ZERO labels, ZERO simulator state fed to policy, 100% frozen base
`fiber_v6_omni.pt` with `base_weights_max_abs_diff == 0.0`):
  1. **Initial-Diff Goal-Focus Weighting (`w_goal_focus`)**:
     From `(p_start, p_goal)` alone, computes `diff_sg = ||p_start - p_goal||^2` per spatial patch so CEM
     automatically focuses on the patches that actually differ between start and goal (the movable object!)
     without penalizing the manipulator for approaching & interacting with it.
  2. **Two-Stage Active Contact-Curiosity Exploration**:
     - Stage 1a: Rapid 4-episode systematic axis + downward tabletop probe learns rotated kinematics (`CF -> 95%+`).
     - Stage 1b: Epistemic + Goal-Focus Disturbance Curiosity (`argmax ||pa - pb||^2 + lambda * focus_change`)
       autonomously drives the manipulator to contact & move the target object!
  3. **Unsupervised Contact-Event Replay Oversampling (3x)**:
     Oversamples buffer blocks with high spatial change energy on goal-focus / multi-cluster patches so the
     1.37M online physics adapter learns true heavy-object / ice contact dynamics (not just free-space kinematics).
  4. **Goal-Focus Receding-Horizon CEM with Exact Micro-Step Warm-Start & Distance-Gated Adaptive Commit**:
     Combines `H=6` horizon, exact `last_n_exec` shifted elites, directional/tabletop contact anchors, braking,
     and `commit = 4 -> 2 -> 1` precision settling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6, omni_v8

from .omni_v8_autonomous_physics import (
    ACT_C,
    BLOCK,
    UNFAMILIAR_WORLDS,
    UnfamiliarPhysicsEnv,
    _domain_mask,
    _pad_action,
    encode_patch,
    eval_counterfactuals,
    verify_cf_order_invariance,
)
from .omni_v9_lifelong_meta_physics import UnseenCompositePlusEnv
from .omni_v10_compositional_scientist import ComposedRot90HeavyIceEnv, PureHeavyIcePushTEnv


def _basic_world(name: str):
    return UnfamiliarPhysicsEnv(next(w for w in UNFAMILIAR_WORLDS if w.name == name))


# Construct the specialized environments to retain their action transforms and dynamics.
ALL_MANIP_WORLDS = {
    "cube_ice_rot90": lambda: _basic_world("cube_ice_rot90"),
    "pusht_shape_L": lambda: _basic_world("pusht_shape_L"),
    "pusht_heavy_ice_only": PureHeavyIcePushTEnv,
    "pusht_rot90_heavy_ice": ComposedRot90HeavyIceEnv,
    "pusht_plus_rot60_heavy": UnseenCompositePlusEnv,
    "pusht_rot90_obstacle": lambda: _basic_world("pusht_rot90_obstacle"),
}


def manipulation_seeds(name: str) -> tuple[int, int, int]:
    """Evaluation, counterfactual and collection starts, stable under --worlds filtering."""
    idx = tuple(ALL_MANIP_WORLDS).index(name)
    if name == "cube_ice_rot90":
        # The v8 Cube-only branch enumerates its one selected world from zero.
        return 80000, 70000, 91000
    return 94000 + (idx - 1) * 1000, 85000 + (idx - 1) * 500, 91000 + idx * 1000


def compute_goal_focus_weights(p_start: Tensor, p_goal: Tensor, *, floor: float = 0.04, power: float = 1.5) -> Tensor:
    """100% Pure-JEPA spatial focus mask from `(p_start, p_goal)` alone (ZERO labels/state!).

    Automatically isolates patches that must change between start and goal (e.g., cube start & goal patches
    on retracted-arm goals, or displaced block & target on PushT) while suppressing stationary background &
    retracted-arm interference.
    """
    diff_sg = (p_start[0].float() - p_goal[0].float()).square().mean(dim=-1)  # [256]
    d_max = diff_sg.amax().clamp_min(1e-4)
    w = floor + (1.0 - floor) * (diff_sg / d_max).clamp(0.0, 1.0).pow(power)
    return w / w.mean().clamp_min(1e-5)


def _sample_smooth_dct(n: int, h_blk: int, sig: float, dev: torch.device, gen: torch.Generator) -> Tensor:
    t = h_blk * BLOCK
    dct = omni_v5.dct_basis(t, device=dev)
    fdecay = torch.exp(-0.22 * torch.arange(t, device=dev, dtype=torch.float32))
    z = torch.randn((n, t, ACT_C), generator=gen, device=dev) * fdecay[None, :, None]
    traj = torch.einsum("tk,nkd->ntd", dct, z)
    traj = traj / traj.std(dim=-2, keepdim=True).clamp_min(1e-4)
    return (traj * sig).reshape(n, h_blk, BLOCK, ACT_C)


@torch.inference_mode()
def plan_curiosity_or_goal_block(
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    p_cur: Tensor,
    vel: Tensor,
    p_start: Tensor,
    p_goal: Tensor,
    w_focus: Tensor,
    mask: Tensor,
    *,
    mode: str = "goal_focus",
    prev_elites: Tensor | None = None,
    last_n_exec: int = BLOCK,
    k_samples: int = 256,
    rounds: int = 4,
    horizon_blocks: int = 6,
    lam_u: float = 0.22,
    lam_brake: float = 0.0,
    lam_critic: float = 0.03,
    seed: int = 0,
) -> tuple[np.ndarray, Tensor]:
    """Pure-JEPA Goal-Focus or Contact-Curiosity receding-horizon CEM planner with exact warm-start shift."""
    dev = p_cur.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    act_dim = int(mask.sum().item())
    elites_n = max(20, k_samples // 10)

    parts: list[Tensor] = []
    used = 0
    # 1. Exact micro-step shifted temporal warm-start elites (never discards unexecuted micro-steps!)
    if prev_elites is not None:
        n_ws = min(48, k_samples // 4)
        shift = min(last_n_exec, prev_elites.shape[1] * BLOCK)
        flat_e = prev_elites.reshape(prev_elites.shape[0], prev_elites.shape[1] * BLOCK, ACT_C)
        rem_f = flat_e[:, shift:]
        need_t = horizon_blocks * BLOCK
        if rem_f.shape[1] >= need_t:
            sh_f = rem_f[:, :need_t]
        else:
            sh_f = torch.cat((rem_f, flat_e[:, -1:].expand(-1, need_t - rem_f.shape[1], -1)), dim=1)
        sh_blk = sh_f.reshape(prev_elites.shape[0], horizon_blocks, BLOCK, ACT_C)
        rep = (n_ws + prev_elites.shape[0] - 1) // prev_elites.shape[0]
        ws = sh_blk.repeat(rep, 1, 1, 1)[:n_ws]
        noise = _sample_smooth_dct(n_ws, horizon_blocks, 0.20, dev, gen)
        noise[: min(elites_n, n_ws)] = 0.0
        parts.append((ws + noise).clamp(-1.0, 1.0))
        used += n_ws

    # 2. 100% axis-symmetric structured anchors (0 + +/- unit axes + pairwise 2-segment hooks, ZERO axis semantics!)
    anchors = torch.zeros((28, horizon_blocks, BLOCK, ACT_C), device=dev)
    half_h = max(1, horizon_blocks // 2)
    idx_a = 1
    # Pure +/- axis thrusts across every active dimension
    for ax in range(act_dim):
        for sgn in (1.0, -1.0):
            if idx_a < 15:
                anchors[idx_a, :, :, ax] = sgn * 0.90
                idx_a += 1
    # Symmetric 2-segment orthogonal hooks across random pairs of active axes (approach -> push, zero Z/gripper prior!)
    while idx_a < 28:
        v1 = torch.randn((act_dim,), generator=gen, device=dev)
        v1 = v1 / v1.norm().clamp_min(1e-6)
        v2 = torch.randn((act_dim,), generator=gen, device=dev)
        v2 = v2 - (v2 @ v1) * v1
        v2 = v2 / v2.norm().clamp_min(1e-6)
        anchors[idx_a, :half_h, :, :act_dim] = (v1 * 0.88).clamp(-1.0, 1.0)
        anchors[idx_a, half_h:, :, :act_dim] = (v2 * 0.88).clamp(-1.0, 1.0)
        idx_a += 1
    parts.append(anchors)
    used += len(anchors)

    # 3. Smooth DCT exploratory trajectories
    n_rem = k_samples - used
    if n_rem > 0:
        parts.append(_sample_smooth_dct(n_rem, horizon_blocks, 0.85, dev, gen).clamp(-1.0, 1.0))

    cands = torch.cat(parts, dim=0) * mask[None, None, :]
    k_tot = cands.shape[0]
    p0_e = p_cur.expand(k_tot, -1, -1)
    v0_e = vel.expand(k_tot, -1, -1)
    m_e = mask.expand(k_tot, -1)
    elites = cands[:elites_n]

    for rd in range(rounds):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if adapter is None:
                pm, pa, pb = world.rollout_twin(p0_e, v0_e, cands, m_e)
            else:
                pm, pa, pb = adapter.rollout_twin(world, p0_e, v0_e, cands, m_e)

        pm_f = pm.float()
        u_ep = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))

        if mode == "contact_curiosity":
            # Pure-JEPA Active Contact Curiosity: MAXIMIZE epistemic disagreement + goal-focus patch disturbance!
            d_focus_move = ((pm_f - p_start.float()[:, None]).square().mean(dim=-1) * w_focus[None, None, :]).mean(dim=-1)
            d_goal_f = ((pm_f - p_goal.float()[:, None]).square().mean(dim=-1) * w_focus[None, None, :]).mean(dim=-1)
            # Minimize negative curiosity + gentle pull toward goal-focus alignment
            cost = -1.2 * u_ep - 1.6 * d_focus_move.amax(dim=-1) + 0.55 * d_goal_f.amin(dim=-1)
        else:
            # Goal-Focus Objective: heavily weights patches differing between start & goal (ignores retracted arm!)
            d_sp = (pm_f - p_goal.float()[:, None]).square().mean(dim=-1)  # [K, H, 256]
            d_foc = (d_sp * w_focus[None, None, :]).mean(dim=-1)  # [K, H]
            d_glo = d_sp.mean(dim=-1)  # [K, H]
            cost = (
                0.55 * d_foc.amin(dim=-1)
                + 0.45 * d_foc[:, -1]
                + 0.08 * d_foc.mean(dim=-1)
                + 0.04 * d_glo.amin(dim=-1)
                + lam_u * u_ep
            )
            if lam_brake > 0.0 and horizon_blocks >= 2:
                cost = cost + lam_brake * (pm_f[:, -1] - pm_f[:, -2]).square().mean(dim=(-1, -2))
            if lam_critic > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    if adapter is None:
                        d_c, _ = critic.distance(pm[:, -1], p_goal.expand(k_tot, -1, -1))
                    else:
                        d_c = adapter.predict_distance(critic, pm[:, -1], p_goal.expand(k_tot, -1, -1))
                cost = cost + lam_critic * d_c.float()

        top_i = cost.argsort()[:elites_n]
        elites = cands[top_i]
        c_top = cost[top_i]
        if rd + 1 < rounds:
            we = torch.softmax(-10.0 * (c_top - c_top[:1]), dim=0)
            mu = (elites * we[:, None, None, None]).sum(dim=0)
            sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.08, 0.65)
            n_keep = min(8, elites_n)
            n_new = k_tot - n_keep
            n_sm = (n_new * 2) // 3
            c_sm = (mu[None] + _sample_smooth_dct(n_sm, horizon_blocks, 1.0, dev, gen) * sd[None]).clamp(-1.0, 1.0)
            c_ind = (mu[None] + torch.randn((n_new - n_sm, horizon_blocks, BLOCK, ACT_C), generator=gen, device=dev) * sd[None]).clamp(-1.0, 1.0)
            cands = torch.cat((elites[:n_keep], c_sm, c_ind), dim=0) * mask[None, None, :]

    act_blk = elites[0, 0, :, :act_dim].detach().cpu().numpy().astype(np.float32)
    return act_blk, elites.detach()


def collect_systematic_axis_probes(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    *,
    n_episodes: int = 6,
    seed_base: int = 91000,
) -> list[dict]:
    """Stage 1a: Rapid systematic multi-axis & tabletop sweep probes (pure normalized action space, 0 labels!)."""
    adim = env.spec.act_dim
    rng = np.random.default_rng(seed_base)
    buf: list[dict] = []
    for i in range(n_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + i)
        p_start = encode_patch(ssl, disreg, rgb0)
        p_goal = encode_patch(ssl, disreg, rgb_g)
        w_foc = compute_goal_focus_weights(p_start, p_goal)
        ps = [p_start.squeeze(0).cpu()]
        acts_ep: list[np.ndarray] = []
        foc_changes: list[float] = []
        n_blks = max(6, env.spec.eval_budget // BLOCK)
        for b_i in range(n_blks):
            seq = np.zeros((BLOCK, adim), dtype=np.float32)
            if b_i < 2 * adim:
                # 100% axis-symmetric +/- orthogonal unit impulses across ALL action dims (ZERO axis semantics!)
                axis = b_i // 2
                sign = 1.0 if (b_i % 2 == 0) else -1.0
                seq[:, axis] = sign * 0.85
            else:
                v = rng.normal(0.0, 1.0, size=(adim,)).astype(np.float32)
                v = v / max(float(np.linalg.norm(v)), 1e-6)
                seq[:] = np.clip(v * 0.90, -1.0, 1.0)
            seq = np.clip(seq + rng.normal(0.0, 0.15, size=seq.shape), -1.0, 1.0).astype(np.float32)
            rgb_n = rgb0
            for sa in seq:
                rgb_n, _, _ = env.step_policy_action(sa)
            p_n = encode_patch(ssl, disreg, rgb_n)
            dp_f = float(((p_n[0].float() - ps[-1].to(p_n.device).float()).square().mean(dim=-1) * w_foc).mean().item())
            foc_changes.append(dp_f)
            ps.append(p_n.squeeze(0).cpu())
            acts_ep.append(_pad_action(seq))
        buf.append({"patches": ps, "acts": acts_ep, "focus_changes": foc_changes})
    return buf


def adapt_contact_oversampled(
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter,
    ep_buf: list[dict],
    act_dim: int,
    device: torch.device,
    *,
    steps: int = 360,
    batch_size: int = 16,
    lr: float = 1.6e-3,
    seed: int = 0,
) -> dict:
    """4-block unrolled online adapter update with 3x Unsupervised Contact-Event Replay Oversampling!"""
    adapter.train()
    opt = torch.optim.AdamW(
        [
            {"params": adapter.actuator.parameters(), "lr": lr * 1.8, "weight_decay": 1e-4},
            {"params": [adapter.z_env], "lr": lr * 1.8, "weight_decay": 1e-4},
            {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.critic.parameters(), "lr": lr, "weight_decay": 1e-2},
        ]
    )
    rng = np.random.default_rng(seed)
    mask_1 = _domain_mask(act_dim, device)

    # Index all 4-block windows & weight by unsupervised contact-focus spatial change energy (3x on high contact!)
    windows: list[tuple[dict, int, float]] = []
    for ep in ep_buf:
        T = len(ep["acts"])
        if T < 4:
            continue
        fcs = ep.get("focus_changes", [0.05] * T)
        for t0 in range(0, T - 3):
            # Contact richness = peak focus-patch change over the 4-block horizon (0 labels!)
            fc_val = float(max(fcs[t0 : t0 + 4]))
            windows.append((ep, t0, fc_val))

    if not windows:
        adapter.eval()
        return {"steps": 0, "buffer_windows": 0}

    fc_arr = np.asarray([w[2] for w in windows], dtype=np.float64)
    p70 = float(np.percentile(fc_arr, 70))
    weights = np.where(fc_arr >= max(p70, 1e-5), 3.0, 1.0)
    probs = weights / weights.sum()
    high_contact_frac = float((fc_arr >= max(p70, 1e-5)).mean())

    last_dyn, last_mgn = 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for i_g, pg_o in enumerate(opt.param_groups):
            pg_o["lr"] = lr * (1.8 if i_g < 2 else 1.0) * sc

        picks = rng.choice(len(windows), size=batch_size, p=probs)
        p0_l, v0_l, a4_l, pf_l, ca_l, cb_l, cy_l = [], [], [], [], [], [], []
        for idx in picks:
            ep, t0, _ = windows[int(idx)]
            ps, ac = ep["patches"], ep["acts"]
            p0_l.append(ps[t0])
            v0_l.append(ps[t0] - ps[t0 - 1] if t0 > 0 else torch.zeros_like(ps[t0]))
            a4_l.append(torch.from_numpy(np.stack(ac[t0 : t0 + 4], axis=0)))
            pf_l.append(torch.stack(ps[t0 + 1 : t0 + 5], dim=0))
            T = len(ac)
            s_i = int(rng.integers(0, T - 1))
            g_i = int(rng.integers(s_i + 1, T + 1))
            ca_l.append(ps[s_i])
            cb_l.append(ps[g_i])
            cy_l.append(float((g_i - s_i) * BLOCK) / 32.0)

        p0 = torch.stack(p0_l).to(device, non_blocking=True)
        v0 = torch.stack(v0_l).to(device, non_blocking=True)
        a4 = torch.stack(a4_l).to(device, non_blocking=True)
        tgt = torch.stack(pf_l).to(device, non_blocking=True)
        m_b = mask_1.expand(batch_size, -1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(world, p0, v0, a4, m_b)
            # Moving-patch weighting so small pushed objects (cube/block) get strong dynamics gradient!
            dp4 = (tgt[:, -1].float() - p0.float()).square().mean(dim=-1)
            w_sp = 0.25 + 3.25 * (dp4 / dp4.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            w_sp = w_sp / w_sp.mean(dim=-1, keepdim=True)
            ea = (F.smooth_l1_loss(pa.float(), tgt.float(), reduction="none", beta=0.2).mean(-1) * w_sp[:, None]).mean()
            eb = (F.smooth_l1_loss(pb.float(), tgt.float(), reduction="none", beta=0.2).mean(-1) * w_sp[:, None]).mean()
            l_dyn = ea + eb + (1.0 - F.cosine_similarity(pm.float(), tgt.float(), dim=-1).mean())

            perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
            pm_sh, _, _ = adapter.step_twin(world, p0, v0, a4[perm, 0], m_b)
            mse_tr = ((pm[:, 0].float() - tgt[:, 0].float()).square().mean(dim=-1) * w_sp).mean()
            mse_sh = ((pm_sh.float() - tgt[:, 0].float()).square().mean(dim=-1) * w_sp).mean()
            l_mgn = F.relu(0.06 - (mse_sh - mse_tr))

            ca = torch.stack(ca_l).to(device)
            cb = torch.stack(cb_l).to(device)
            cy = torch.tensor(cy_l, device=device, dtype=torch.float32)
            d_pos = adapter.predict_distance(critic, ca, cb).float()
            d_zero = adapter.predict_distance(critic, ca, ca).float()
            d_neg = adapter.predict_distance(critic, ca, torch.roll(cb, shifts=1, dims=0)).float()
            l_crit = (
                F.smooth_l1_loss(d_pos, cy, beta=0.15)
                + F.smooth_l1_loss(d_zero, torch.zeros_like(d_zero), beta=0.05)
                + 0.4 * F.relu(1.10 - d_neg).mean()
            )
            loss = 2.0 * l_dyn + 0.85 * l_mgn + 0.35 * l_crit

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_dyn, last_mgn = float(l_dyn.item()), float(l_mgn.item())

    adapter.eval()
    return {
        "steps": steps,
        "buffer_episodes": len(ep_buf),
        "buffer_windows": len(windows),
        "p70_focus_change": round(p70, 5),
        "high_contact_window_frac": round(high_contact_frac, 3),
        "final_dyn_loss": round(last_dyn, 4),
        "final_mgn_loss": round(last_mgn, 4),
    }


def eval_or_collect_episodes(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    mode: str = "goal_focus",
    n_episodes: int = 20,
    seed_base: int = 87000,
    collect_buffer: bool = False,
    explore_noise: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Run closed-loop episodes using Goal-Focus or Contact-Curiosity CEM with adaptive commit & exact warm-start."""
    mask = _domain_mask(env.spec.act_dim, device)
    rng = np.random.default_rng(seed_base)
    wins = 0
    dists: list[float] = []
    focus_peak_list: list[float] = []
    buf: list[dict] = []

    for i in range(n_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + i)
        p_start = encode_patch(ssl, disreg, rgb0)
        p_goal = encode_patch(ssl, disreg, rgb_g)
        w_foc = (
            torch.ones((256,), device=device)
            if mode == "unweighted_goal"
            else compute_goal_focus_weights(p_start, p_goal)
        )
        p_cur = p_start
        vel = torch.zeros_like(p_cur)
        init_foc_d = max(float(((p_cur[0].float() - p_goal[0].float()).square().mean(dim=-1) * w_foc).mean().item()), 1e-4)

        prev_elites: Tensor | None = None
        last_n_exec = BLOCK
        p_hist: list[tuple[int, Tensor]] = [(0, p_cur)]
        ps_ep = [p_cur.squeeze(0).cpu()]
        acts_ep: list[np.ndarray] = []
        foc_ep: list[float] = []
        pending: list[np.ndarray] = []

        steps_used = 0
        solved = False
        last_dist = 999.0
        peak_foc_move = 0.0

        while steps_used < env.spec.eval_budget and not solved:
            cur_foc_d = float(((p_cur[0].float() - p_goal[0].float()).square().mean(dim=-1) * w_foc).mean().item())
            dist_ratio = cur_foc_d / init_foc_d
            if mode == "contact_curiosity" or dist_ratio > 0.35:
                commit_steps = BLOCK
                eff_brake = 0.0
            elif dist_ratio > 0.16:
                commit_steps = 2
                eff_brake = 0.08
            else:
                commit_steps = 1
                eff_brake = 0.18

            act_blk, prev_elites = plan_curiosity_or_goal_block(
                world,
                critic,
                adapter,
                p_cur,
                vel,
                p_start,
                p_goal,
                w_foc,
                mask,
                mode=("contact_curiosity" if mode == "contact_curiosity" else "goal_focus"),
                prev_elites=prev_elites,
                last_n_exec=last_n_exec,
                k_samples=256,
                rounds=4,
                horizon_blocks=6,
                lam_brake=eff_brake,
                seed=seed_base + i * 100 + steps_used,
            )
            if explore_noise > 0.0:
                act_blk = np.clip(act_blk + rng.normal(0.0, explore_noise, size=act_blk.shape), -1.0, 1.0).astype(np.float32)

            n_exec = min(commit_steps, env.spec.eval_budget - steps_used)
            if collect_buffer:
                n_exec = min(n_exec, BLOCK - len(pending))
            last_n_exec = n_exec
            rgb_n = rgb0
            for j in range(n_exec):
                rgb_n, ok, dist = env.step_policy_action(act_blk[j])
                steps_used += 1
                last_dist = dist
                if ok:
                    solved = True
                    break

            p_nxt = encode_patch(ssl, disreg, rgb_n)
            move_from_start = float(((p_nxt[0].float() - p_start[0].float()).square().mean(dim=-1) * w_foc).mean().item())
            peak_foc_move = max(peak_foc_move, move_from_start)
            p_hist.append((steps_used, p_nxt))
            ref_t = max(0, steps_used - BLOCK)
            p_ref = min(p_hist, key=lambda x: abs(x[0] - ref_t))[1]
            vel = p_nxt - p_ref
            p_cur = p_nxt

            if collect_buffer:
                # Keep only uninterrupted, fully executed four-command transitions.
                pending.extend(act_blk[: j + 1])
                if len(pending) == BLOCK:
                    last = ps_ep[-1].to(device=device, dtype=torch.float32)
                    fc = ((p_cur[0].float() - last).square().mean(dim=-1) * w_foc).mean()
                    ps_ep.append(p_cur.squeeze(0).cpu())
                    acts_ep.append(_pad_action(np.stack(pending)))
                    foc_ep.append(float(fc.item()))
                    pending.clear()

        wins += int(solved)
        dists.append(last_dist)
        focus_peak_list.append(peak_foc_move)
        if collect_buffer and len(acts_ep) >= 4:
            buf.append({"patches": ps_ep, "acts": acts_ep, "focus_changes": foc_ep})

    return {
        "episodes": n_episodes,
        "wins": wins,
        "success_rate": round(100.0 * wins / max(1, n_episodes), 2),
        "mean_final_dist": round(float(np.mean(dists)), 3),
        "mean_peak_focus_change": round(float(np.mean(focus_peak_list)), 4),
    }, buf


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval().requires_grad_(False)
    base_sha = bundle.info["sha256"]
    base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg, world, critic = model.omni5.vision_disreg, model.omni5.world, model.omni5.critic

    world_names = [w.strip() for w in a.worlds.split(",") if w.strip()] if a.worlds else list(ALL_MANIP_WORLDS.keys())
    out_worlds: dict[str, dict] = {}
    print(f"=== OMNIFIBER v10.5 ACTIVE CONTACT-CURIOSITY + GOAL-FOCUS MANIPULATION ({len(world_names)} WORLDS) ===", flush=True)

    for run_idx, wname in enumerate(world_names):
        w_idx = tuple(ALL_MANIP_WORLDS).index(wname)
        env = ALL_MANIP_WORLDS[wname]()
        spec = env.spec
        print(f"\n--- [{run_idx + 1}/{len(world_names)}] {spec.name} ({spec.axes_tested}) ---", flush=True)
        try:
            oi = verify_cf_order_invariance(env, n_starts=6, k_branches=6, seed_base=98000 + w_idx * 100)
            assert oi["order_invariant"], f"CF order-invariance failed on {wname}: {oi}"

            eval_seed, cf_seed, col_seed = manipulation_seeds(wname)

            # 0. Frozen Baseline (Goal-Focus vs Unweighted)
            g_frozen_unw, _ = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, None, device, mode="unweighted_goal", n_episodes=a.n_eval, seed_base=eval_seed
            )
            g_frozen_foc, _ = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, None, device, mode="goal_focus", n_episodes=a.n_eval, seed_base=eval_seed
            )
            cf_before = eval_counterfactuals(env, ssl, disreg, world, None, device, n_starts=12, seed_base=cf_seed)
            print(
                f"  [R0 Frozen] Unweighted={g_frozen_unw['success_rate']:5.1f}% (dist={g_frozen_unw['mean_final_dist']:.3f}) | "
                f"Goal-Focus={g_frozen_foc['success_rate']:5.1f}% (dist={g_frozen_foc['mean_final_dist']:.3f}) | "
                f"CF_6way={cf_before['cf_6way_id_acc_pct']:5.1f}%",
                flush=True,
            )

            ad = omni_v8.OmniOnlinePhysicsAdapter(name=f"curiosity_v105_{wname}").to(device)

            # Stage 1a: 6 Systematic Axis/Tabletop Probes -> Rapid Kinematics Adaptation
            probe_buf = collect_systematic_axis_probes(env, ssl, disreg, n_episodes=6, seed_base=col_seed)
            u1a = adapt_contact_oversampled(world, critic, ad, probe_buf, env.spec.act_dim, device, steps=240, seed=a.seed + w_idx)

            # Stage 1b: 10 Active Epistemic + Goal-Focus Disturbance Curiosity Episodes!
            cur_stats, cur_buf = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device,
                mode="contact_curiosity", n_episodes=10, seed_base=col_seed + 100, collect_buffer=True, explore_noise=0.12
            )
            u1b = adapt_contact_oversampled(
                world, critic, ad, probe_buf + cur_buf, env.spec.act_dim, device, steps=320, seed=a.seed + 100 + w_idx
            )

            # Stage 2: 8 Goal-Focus Online Practice Episodes (refining exact target-region contact!)
            prac_stats, prac_buf = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device,
                mode="goal_focus", n_episodes=8, seed_base=col_seed + 200, collect_buffer=True, explore_noise=0.08
            )
            u2 = adapt_contact_oversampled(
                world, critic, ad, probe_buf + cur_buf + prac_buf, env.spec.act_dim, device, steps=400, seed=a.seed + 200 + w_idx
            )

            # Final Held-Out Evaluation (Apples-to-Apples Unweighted vs Goal-Focus on IDENTICAL adapted adapter!)
            g_adapt_unw, _ = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device, mode="unweighted_goal", n_episodes=a.n_eval, seed_base=eval_seed
            )
            g_adapt_foc, _ = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device, mode="goal_focus", n_episodes=a.n_eval, seed_base=eval_seed
            )
            cf_after = eval_counterfactuals(env, ssl, disreg, world, ad, device, n_starts=12, seed_base=cf_seed)
            print(
                f"  [Adapted (24 eps)] Unweighted={g_adapt_unw['success_rate']:5.1f}% (dist={g_adapt_unw['mean_final_dist']:.3f}) | "
                f"Goal-Focus={g_adapt_foc['success_rate']:5.1f}% (dist={g_adapt_foc['mean_final_dist']:.3f}, "
                f"foc_move={g_adapt_foc['mean_peak_focus_change']:.3f}) | "
                f"CF_6way={cf_after['cf_6way_id_acc_pct']:5.1f}% (pair={cf_after['cf_pairwise_acc_pct']:5.1f}%)",
                flush=True,
            )

            out_worlds[wname] = {
                "eval_seeds": list(range(eval_seed, eval_seed + a.n_eval)),
                "cf_seed_base": cf_seed,
                "collection_seed_base": col_seed,
                "order_invariance": oi,
                "r0_frozen_unweighted": g_frozen_unw,
                "r0_frozen_goal_focus": g_frozen_foc,
                "cf_before": cf_before,
                "curiosity_collect": cur_stats,
                "practice_collect": prac_stats,
                "adapt_stages": {"stage1a": u1a, "stage1b": u1b, "stage2": u2},
                "adapted_unweighted": g_adapt_unw,
                "adapted_goal_focus": g_adapt_foc,
                "cf_after": cf_after,
            }
        finally:
            env.close()

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    macro = {
        "n_worlds": len(out_worlds),
        "mean_r0_frozen_unweighted_pct": round(float(np.mean([w["r0_frozen_unweighted"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_adapted_unweighted_pct": round(float(np.mean([w["adapted_unweighted"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_adapted_goal_focus_pct": round(float(np.mean([w["adapted_goal_focus"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_cf_before_pct": round(float(np.mean([w["cf_before"]["cf_6way_id_acc_pct"] for w in out_worlds.values()])), 2),
        "mean_cf_after_pct": round(float(np.mean([w["cf_after"]["cf_6way_id_acc_pct"] for w in out_worlds.values()])), 2),
    }
    report = {
        "experiment": "omni_v10_5_active_contact_curiosity_and_goal_focus_manipulation",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "zero_oracle_labels_or_state": True,
        "macro_summary": macro,
        "worlds": out_worlds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== CONTACT-CURIOSITY + GOAL-FOCUS COMPLETE: {macro} ({report['elapsed_sec']}s, sha={h}) ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_contact_curiosity_manipulation.json"))
    p.add_argument("--worlds", default="", help="Comma-separated world subset (empty = cube_ice_rot90 + 5 PushT contact worlds)")
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
