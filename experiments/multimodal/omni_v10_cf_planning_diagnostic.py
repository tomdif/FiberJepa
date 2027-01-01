"""Counterfactual Planning Diagnostic & Action-Conditioned Trajectory-Ranking Critic (Unfamiliar Contact Physics).

Directly decomposes WHY a world model with 76%+ 1-block counterfactual accuracy can fail at multi-step contact goals:
  1. **Identical-Start 64-Candidate Counterfactual Experiment** (strictly `0/N` order-invariance verified fresh resets):
     - From `S=24` training start-goal tasks (disjoint from held-out eval goals), samples `K=64` diverse 5-block
       candidate trajectories and executes ALL 64 independently in the simulator (`1,536` fresh-reset rollouts/world).
     - Cleanly separates the 3 competing bottlenecks:
       (A) Candidate Generation Oracle: % of starts where >=1 of the 64 candidates makes real goal progress (and oracle solve rate).
       (B) Cost/Ranking Error (ZERO Dynamics Error): Spearman rho & Top-1 progress using TRUE final RGB patch MSE vs actual progress.
       (C) World-Model Dynamics Error: Spearman rho & Top-1 progress using PREDICTED rollout patch MSE vs true RGB patch MSE.
  2. **Action-Conditioned Counterfactual Trajectory-Ranking Critic (`TrajectoryRankingCritic`)**:
     - Trained strictly on the 24 training-start counterfactual sets (ZERO held-out eval goals touched!), comparing:
       (i)  **Pure-JEPA Hindsight Counterfactual Critic** (100% self-supervised RGB+actions, ZERO simulator states/rewards:
            for each rollout `k*` reaching `p_end[k*]`, ranks `k*` above the 63 counterfactual negatives from identical start `p_0`!).
       (ii) **Outcome-Trained Counterfactual Critic** (ListNet + pairwise Bradley-Terry ranking trained directly to separate
            real goal-progress trajectories from convincing failures on the training simulator!).
  3. **Evaluates All 3 Planners on Held-Out Unfamiliar Contact Goals** (with exact micro-step warm-start shift!).

Strictly preserves frozen `fiber_v6_omni.pt` (`base_weights_max_abs_diff == 0.0`).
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

from fiberjepa import omni_v5, omni_v6
from fiberjepa.entity_physics import EntityPhysicsAdapterV10
from fiberjepa.trajectory_critic import (
    TrajectoryRankingCritic,
    train_trajectory_ranking_critic,
)
from fiberjepa.trajectory_critic import spearman_rho as _spearman_rho

from .omni_v8_autonomous_physics import (
    UNFAMILIAR_WORLDS,
    UnfamiliarPhysicsEnv,
    _domain_mask,
    encode_patch,
    eval_counterfactuals,
    verify_cf_order_invariance,
)
from .omni_v9_lifelong_meta_physics import UnseenCompositePlusEnv
from .omni_v10_compositional_scientist import (
    ComposedRot90HeavyIceEnv,
    PureHeavyIcePushTEnv,
)
from .omni_v10_entity_physics_v2 import (
    adapt_momentum_entity_v2,
    eval_distance_gated_momentum_planner,
    pretrain_nominal_slot_extractor,
)
from .omni_v10_entity_unfamiliar_physics import _init_actuator_from_sysid

BLOCK = 4
ACT_C = 8


def _sample_64_candidates(
    act_dim: int,
    horizon_blocks: int,
    k_cands: int,
    device: torch.device,
    seed: int,
) -> Tensor:
    """Generate K=64 diverse 5-block candidate trajectories covering directional pushes, hooked detours, DCT, & holds."""
    gen = torch.Generator(device=device).manual_seed(seed)
    mask = _domain_mask(act_dim, device)
    dct = omni_v5.dct_basis(BLOCK, device=device)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=device, dtype=torch.float32))

    def _sm(shape: tuple[int, ...], sig: float) -> Tensor:
        z = torch.randn(shape, generator=gen, device=device) * fdecay[None, None, :, None]
        return torch.einsum("tk,nhkd->nhtd", dct, z) * sig

    cands = _sm((k_cands, horizon_blocks, BLOCK, ACT_C), 0.85).clamp(-1.0, 1.0)
    # 16 straight directional pushes
    for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
        cands[i_a, :, :, 0] = 0.88 * math.cos(ang)
        cands[i_a, :, :, 1] = 0.88 * math.sin(ang)
    # 16 two-phase "get-behind-then-push" hooked trajectories (vital for heavy L / + blocks!)
    for i_h in range(16):
        ang1 = 2.0 * math.pi * i_h / 16.0
        ang2 = ang1 + (math.pi * 0.55 if (i_h % 2 == 0) else -math.pi * 0.55)
        split = max(1, horizon_blocks // 2)
        cands[16 + i_h, :split, :, 0] = 0.88 * math.cos(ang1)
        cands[16 + i_h, :split, :, 1] = 0.88 * math.sin(ang1)
        cands[16 + i_h, split:, :, 0] = 0.88 * math.cos(ang2)
        cands[16 + i_h, split:, :, 1] = 0.88 * math.sin(ang2)
    # 4 coast/braking candidates
    cands[32].zero_()
    for i_b in range(1, 4):
        cands[32 + i_b] = cands[32 + i_b] * (0.20 * i_b)
        cands[32 + i_b, -2:] = 0.0
    return (cands * mask[None, None, :]).clamp(-1.0, 1.0)


@torch.no_grad()
def run_64cand_counterfactual_diagnostic(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: EntityPhysicsAdapterV10,
    device: torch.device,
    *,
    n_starts: int = 24,
    k_cands: int = 64,
    horizon_blocks: int = 5,
    seed_base: int = 88500,
) -> tuple[dict, list[dict]]:
    """Execute K=64 candidates from identical fresh-seeded starts & decompose Candidate vs Dynamics vs Ranking gaps!"""
    mask_1 = _domain_mask(env.spec.act_dim, device)
    dataset: list[dict] = []

    oracle_best_progs, oracle_hits = [], []
    true_mse_top1_progs, true_mse_hits, rho_true_mse_vs_prog = [], [], []
    pred_mse_top1_progs, pred_mse_hits, rho_pred_vs_prog, rho_pred_vs_true_mse = [], [], [], []
    random_progs = []
    any_positive_prog = 0

    for s_i in range(n_starts):
        st_seed = seed_base + s_i * 10
        rgb0, rgb_g, _ = env.reset_task(seed=st_seed)
        init_dist = env._pusht_goal_metrics()[2]
        p0 = encode_patch(ssl, disreg, rgb0)
        pg = encode_patch(ssl, disreg, rgb_g)
        v0 = torch.zeros_like(p0)

        dp0 = (pg.float() - p0.float()).square().mean(dim=-1)[0]
        w_patch = 0.30 + 2.20 * (dp0 / dp0.amax().clamp_min(1e-4))
        w_patch = w_patch / w_patch.mean().clamp_min(1e-4)

        cands = _sample_64_candidates(env.spec.act_dim, horizon_blocks, k_cands, device, seed=st_seed + 1)

        # World-model predicted 5-block rollouts for all 64 candidates
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(
                frozen_world,
                p0.expand(k_cands, -1, -1),
                v0.expand(k_cands, -1, -1),
                cands,
                mask_1.expand(k_cands, -1),
            )
        ep_u_seq = (pa.float() - pb.float()).square().mean(dim=(-1, -2))  # [K, H]
        d_pred_sp = ((pm.float() - pg.float()[:, None]) ** 2).mean(dim=-1)
        d_pred_w = (d_pred_sp * w_patch[None, None, :]).mean(dim=-1)  # [K, H]
        pred_cost = (0.55 * d_pred_w.amin(dim=-1) + 0.45 * d_pred_w[:, -2:].mean(dim=-1) + 0.25 * ep_u_seq.mean(dim=-1)).cpu().numpy()

        # Independent FRESH-RESET simulator execution of all 64 candidates from exact identical start `st_seed`!
        true_end_rgbs = []
        progs = np.zeros(k_cands, dtype=np.float64)
        min_dists = np.zeros(k_cands, dtype=np.float64)
        end_dists = np.zeros(k_cands, dtype=np.float64)
        hits = np.zeros(k_cands, dtype=np.bool_)

        cands_np = cands[:, :, :, : env.spec.act_dim].cpu().numpy().astype(np.float32)
        for k in range(k_cands):
            env.reset_task(seed=st_seed)
            best_d = init_dist
            cur_d = init_dist
            hit_k = False
            rgb_k = rgb0
            for b_i in range(horizon_blocks):
                for t_s in range(BLOCK):
                    rgb_k, hit_s, dist_s = env.step_policy_action(cands_np[k, b_i, t_s])
                    cur_d = float(dist_s)
                    if cur_d < best_d:
                        best_d = cur_d
                    if hit_s:
                        hit_k = True
            true_end_rgbs.append(rgb_k)
            min_dists[k] = best_d
            end_dists[k] = cur_d
            # Combined progress rewarding both peak progress AND staying close at end of rollout
            progs[k] = 0.55 * (init_dist - best_d) + 0.45 * (init_dist - cur_d)
            hits[k] = hit_k

        # Encode true terminal RGB frames (ZERO dynamics error!) to isolate Cost-Function error vs Dynamics error!
        true_p_end = torch.cat(
            [encode_patch(ssl, disreg, r) for r in true_end_rgbs], dim=0
        )  # [K, 256, 256]
        true_mse = (((true_p_end.float() - pg.float()) ** 2).mean(dim=-1) * w_patch[None, :]).mean(dim=-1).cpu().numpy()

        best_k_oracle = int(np.argmax(progs))
        best_k_true_mse = int(np.argmin(true_mse))
        best_k_pred_mse = int(np.argmin(pred_cost))

        any_positive_prog += int(progs[best_k_oracle] > 15.0)
        oracle_best_progs.append(float(progs[best_k_oracle]))
        oracle_hits.append(float(hits.any()))
        true_mse_top1_progs.append(float(progs[best_k_true_mse]))
        true_mse_hits.append(float(hits[best_k_true_mse]))
        pred_mse_top1_progs.append(float(progs[best_k_pred_mse]))
        pred_mse_hits.append(float(hits[best_k_pred_mse]))
        random_progs.append(float(np.mean(progs)))

        # Negative cost should correlate positively with progress!
        rho_true_mse_vs_prog.append(_spearman_rho(-true_mse, progs))
        rho_pred_vs_prog.append(_spearman_rho(-pred_cost, progs))
        rho_pred_vs_true_mse.append(_spearman_rho(pred_cost, true_mse))

        dataset.append(
            {
                "seed": st_seed,
                "init_dist": init_dist,
                "p0": p0[0].to(torch.float16).cpu(),
                "pg": pg[0].to(torch.float16).cpu(),
                "p_pred_seq": pm.to(torch.float16).cpu(),  # [K, H, 256, 256]
                "ep_u_seq": ep_u_seq.to(torch.float16).cpu(),  # [K, H]
                "a_seq": cands.to(torch.float16).cpu(),  # [K, H, 4, 8]
                "p_true_end": true_p_end.to(torch.float16).cpu(),  # [K, 256, 256]
                "progs": progs.astype(np.float32),
                "hits": hits,
            }
        )

    diag = {
        "n_starts": n_starts,
        "k_candidates_per_start": k_cands,
        "total_fresh_reset_rollouts": n_starts * k_cands,
        "pct_starts_with_positive_candidate": round(100.0 * any_positive_prog / max(1, n_starts), 1),
        "oracle_best_of_64_mean_progress": round(float(np.mean(oracle_best_progs)), 2),
        "oracle_best_of_64_solve_pct": round(100.0 * float(np.mean(oracle_hits)), 1),
        "true_rgb_patch_mse_top1_progress": round(float(np.mean(true_mse_top1_progs)), 2),
        "true_rgb_patch_mse_solve_pct": round(100.0 * float(np.mean(true_mse_hits)), 1),
        "pred_rollout_patch_mse_top1_progress": round(float(np.mean(pred_mse_top1_progs)), 2),
        "pred_rollout_patch_mse_solve_pct": round(100.0 * float(np.mean(pred_mse_hits)), 1),
        "random_candidate_mean_progress": round(float(np.mean(random_progs)), 2),
        "spearman_true_rgb_mse_vs_progress": round(float(np.mean(rho_true_mse_vs_prog)), 4),
        "spearman_pred_mse_vs_progress": round(float(np.mean(rho_pred_vs_prog)), 4),
        "spearman_pred_mse_vs_true_rgb_mse": round(float(np.mean(rho_pred_vs_true_mse)), 4),
    }
    return diag, dataset


@torch.no_grad()
def eval_cem_with_ranking_critic(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    frozen_critic: omni_v5.OmniValueCriticV5,
    adapter: EntityPhysicsAdapterV10,
    rank_critic: TrajectoryRankingCritic | None,
    device: torch.device,
    *,
    lam_rank: float = 0.25,
    n_episodes: int = 20,
    seed_base: int = 94000,
    horizon_blocks: int = 5,
    k_samples: int = 192,
) -> dict:
    """Closed-loop MPC combining distance-gated momentum CEM + exact micro-step warm-start + TrajectoryRankingCritic!"""
    mask_1 = _domain_mask(env.spec.act_dim, device)
    dct = omni_v5.dct_basis(BLOCK, device=device)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=device, dtype=torch.float32))
    wins, dists = 0, []

    for ep_i in range(n_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + ep_i)
        p_cur = encode_patch(ssl, disreg, rgb0)
        pg = encode_patch(ssl, disreg, rgb_g)
        g_slots, g_pos, _ = adapter.encode_entities(pg)

        vel = torch.zeros_like(p_cur)
        prev_act = torch.zeros((1, ACT_C), device=device)
        res_ema = torch.zeros_like(p_cur[0])
        prev_elites = None
        last_n_exec = BLOCK
        p_hist: list[tuple[int, Tensor]] = [(0, p_cur)]
        init_d = max(float((p_cur[0].float() - pg[0].float()).square().mean().item()), 1e-4)

        dp0 = (pg.float() - p_cur.float()).square().mean(dim=-1)[0]
        w_patch = 0.30 + 2.20 * (dp0 / dp0.amax().clamp_min(1e-4))
        w_patch = w_patch / w_patch.mean().clamp_min(1e-4)

        solved = False
        final_dist = 999.0
        steps_used = 0
        budget = env.spec.eval_budget
        plan_i = 0

        while steps_used < budget and not solved:
            plan_i += 1
            cur_d = float((p_cur[0].float() - pg[0].float()).square().mean().item())
            ratio = cur_d / init_d
            if ratio > 0.40:
                commit = BLOCK
                eff_brake = 0.0
            elif ratio > 0.22:
                commit = 2
                eff_brake = 0.10
            else:
                commit = 1
                eff_brake = 0.22

            gen = torch.Generator(device=device).manual_seed(seed_base + ep_i * 1000 + plan_i)

            def _sm(shape: tuple[int, ...], sig: float) -> Tensor:
                z = torch.randn(shape, generator=gen, device=device) * fdecay[None, None, :, None]
                return torch.einsum("tk,nhkd->nhtd", dct, z) * sig

            cands = _sm((k_samples, horizon_blocks, BLOCK, ACT_C), 0.80).clamp(-1.0, 1.0)
            # Include BOTH straight directional pushes AND two-phase hooked detours (critical for getting behind L/+ blocks!)
            for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
                cands[i_a, :, :, 0] = 0.88 * math.cos(ang)
                cands[i_a, :, :, 1] = 0.88 * math.sin(ang)
            for i_h in range(16):
                ang1 = 2.0 * math.pi * i_h / 16.0
                ang2 = ang1 + (math.pi * 0.55 if (i_h % 2 == 0) else -math.pi * 0.55)
                split = max(1, horizon_blocks // 2)
                cands[16 + i_h, :split, :, 0] = 0.88 * math.cos(ang1)
                cands[16 + i_h, :split, :, 1] = 0.88 * math.sin(ang1)
                cands[16 + i_h, split:, :, 0] = 0.88 * math.cos(ang2)
                cands[16 + i_h, split:, :, 1] = 0.88 * math.sin(ang2)
            cands[32].zero_()
            if prev_elites is not None:
                n_w = min(16, prev_elites.shape[0])
                shift = min(last_n_exec, horizon_blocks * BLOCK)
                flat_e = prev_elites[:n_w].reshape(n_w, horizon_blocks * BLOCK, ACT_C)
                tail = flat_e[:, -1:].expand(n_w, shift, ACT_C)
                shifted = torch.cat((flat_e[:, shift:], tail), dim=1).reshape(n_w, horizon_blocks, BLOCK, ACT_C)
                cands[33 : 33 + n_w] = (shifted + _sm(shifted.shape, 0.11)).clamp(-1.0, 1.0)
            cands = cands * mask_1[None, None, :]

            p0_e = p_cur.expand(k_samples, -1, -1)
            v0_e = vel.expand(k_samples, -1, -1)
            m_e = mask_1.expand(k_samples, -1)
            pa_e = prev_act.expand(k_samples, -1)
            pg_e = pg.expand(k_samples, -1, -1)
            elites = cands[:18]
            best_pred1 = p_cur[0]

            for rd in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pm, pa, pb = adapter.rollout_twin(frozen_world, p0_e, v0_e, cands, m_e, prev_act=pa_e)
                pm_c = pm.float() + res_ema[None, None, :, :]
                d_sp = ((pm_c - pg.float()[:, None]) ** 2).mean(dim=-1)
                d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)
                cost = 0.55 * d_w.amin(dim=-1) + 0.45 * d_w[:, -2:].mean(dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    c_end = adapter.predict_goal_dist(frozen_critic, pm[:, -1], pg_e)
                    s_end, pos_end, _ = adapter.encode_entities(pm[:, -1])
                d_ent = (s_end.float() - g_slots.float()).square().mean(dim=(1, 2)) + 1.5 * (
                    pos_end.float() - g_pos.float()
                ).square().mean(dim=(1, 2))
                ep_u_seq = (pa.float() - pb.float()).square().mean(dim=(-1, -2))  # [K, H]
                cost = cost + 0.08 * c_end.float() + 0.18 * d_ent + 0.25 * ep_u_seq.mean(dim=-1)
                if eff_brake > 0.0:
                    cost = cost + eff_brake * (pm_c[:, -1] - pm_c[:, -2]).square().mean(dim=(-1, -2))

                if rank_critic is not None and lam_rank > 0.0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        r_sc = rank_critic(p0_e, pm, cands, pg_e, ep_u_seq).float()
                    # Normalize trajectory-ranking score onto the same scale as CEM cost before subtracting!
                    r_norm = (r_sc - r_sc.mean()) / r_sc.std().clamp_min(1e-3)
                    c_scale = cost.std().clamp_min(1e-3)
                    cost = cost - lam_rank * c_scale * r_norm

                top_i = cost.argsort()[:18]
                elites = cands[top_i]
                best_pred1 = pm[top_i[0], 0].detach()
                if rd < 2:
                    we = torch.softmax(-10.0 * (cost[top_i] - cost[top_i[:1]]), dim=0)
                    mu = (elites * we[:, None, None, None]).sum(dim=0)
                    sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.05, 0.45)
                    drawn = (mu[None] + _sm((k_samples - 6, horizon_blocks, BLOCK, ACT_C), 0.85) * sd[None]).clamp(
                        -1.0, 1.0
                    )
                    cands = torch.cat((elites[:6], drawn), dim=0) * mask_1[None, None, :]

            prev_elites = elites
            act_blk = elites[0, 0, :, : env.spec.act_dim].detach().cpu().numpy().astype(np.float32)
            n_exec = min(commit, budget - steps_used)
            last_n_exec = n_exec
            rgb_t = rgb0
            for t_s in range(n_exec):
                rgb_t, hit, dist = env.step_policy_action(act_blk[t_s])
                steps_used += 1
                final_dist = float(dist)
                if hit:
                    solved = True
                    break
            p_nxt = encode_patch(ssl, disreg, rgb_t)
            if n_exec == BLOCK:
                res_ema = 0.70 * res_ema + 0.30 * (p_nxt[0].float() - best_pred1.float()).clamp(-0.6, 0.6)
            p_hist.append((steps_used, p_nxt))
            p_4ago = min(p_hist, key=lambda item: abs((steps_used - BLOCK) - item[0]))[1]
            vel = p_nxt - p_4ago
            if len(p_hist) > 12:
                p_hist = p_hist[-12:]
            p_cur = p_nxt
            prev_act = elites[0, 0, min(n_exec - 1, BLOCK - 1) : min(n_exec - 1, BLOCK - 1) + 1].detach()

        wins += int(solved)
        dists.append(final_dist)

    return {
        "episodes": n_episodes,
        "wins": wins,
        "success_rate": round(100.0 * wins / max(1, n_episodes), 2),
        "mean_final_dist": round(float(np.mean(dists)), 2),
    }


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

    print("=== COUNTERFACTUAL 64-CANDIDATE PLANNING DIAGNOSTIC + TRAJECTORY-RANKING CRITIC ===", flush=True)
    nominal_slot_state = pretrain_nominal_slot_extractor(
        ssl, disreg, a.data, a.registry, device, n_episodes=100, steps=600, seed=a.seed
    )

    all_worlds = [
        ("pusht_plus_rot60_heavy", UnseenCompositePlusEnv),
        ("pusht_shape_L", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[0])),
        ("pusht_heavy_ice_only", PureHeavyIcePushTEnv),
        ("pusht_rot90_heavy_ice", ComposedRot90HeavyIceEnv),
        ("pusht_rot90_obstacle", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[2])),
    ]
    sel = set(a.worlds.split(",")) if a.worlds else {w[0] for w in all_worlds}
    worlds_list = [w for w in all_worlds if w[0] in sel]

    out_worlds = {}
    # Match the entity unfamiliar physics seed assignment, even for subsets.
    indices = {"pusht_shape_L": 0, "pusht_heavy_ice_only": 1, "pusht_rot90_heavy_ice": 2,
               "pusht_plus_rot60_heavy": 3, "pusht_rot90_obstacle": 4}
    for run_idx, (wname, factory) in enumerate(worlds_list):
        w_idx = indices[wname]
        print(f"\n--- [{run_idx + 1}/{len(worlds_list)}] CF PLANNING DIAGNOSTIC: {wname} ---", flush=True)
        env = factory()
        try:
            oi = verify_cf_order_invariance(env, n_starts=12, k_branches=6, seed_base=85000 + w_idx * 500)
            assert oi["changed"] == 0, f"Order invariance FAILED on {wname}: {oi}"

            eval_seed = 94000 + w_idx * 1000
            cf_seed = 85000 + w_idx * 500
            col_seed = 88000 + w_idx * 1000
            diag_seed = 88500 + w_idx * 1000

            # Adapt world model strictly on self-collected training interaction (identical budget!)
            ad = EntityPhysicsAdapterV10(n_slots=6, slot_dim=128, name=f"cfdiag_{wname}").to(device)
            ad.slot_enc.load_state_dict(nominal_slot_state, strict=True)
            sys_info, probe_buf = _init_actuator_from_sysid(env, ssl, disreg, world, ad, device, seed=col_seed)
            _, r1_buf = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad, device, n_episodes=8, seed_base=col_seed, collect_buffer=True
            )
            adapt_momentum_entity_v2(world, critic, ad, probe_buf + r1_buf, env.spec.act_dim, device, steps=220, seed=a.seed + w_idx)
            _, r2_buf = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad, device, n_episodes=8, seed_base=col_seed + 100, collect_buffer=True
            )
            ad_info = adapt_momentum_entity_v2(
                world, critic, ad, probe_buf + r1_buf + r2_buf, env.spec.act_dim, device, steps=340, seed=a.seed + 100 + w_idx
            )
            cf_1blk = eval_counterfactuals(env, ssl, disreg, world, ad, device, n_starts=12, seed_base=cf_seed)

            # 1) 64-Candidate Identical-Start Counterfactual Decomposition!
            diag, cf_dataset = run_64cand_counterfactual_diagnostic(
                env, ssl, disreg, world, ad, device, n_starts=a.n_starts, k_cands=64, horizon_blocks=5, seed_base=diag_seed
            )
            print(
                f"  [64-Cand Diagnostic] OracleBest={diag['oracle_best_of_64_mean_progress']:+6.1f}px "
                f"(solve={diag['oracle_best_of_64_solve_pct']:4.1f}%) | "
                f"TrueRGB-MSE={diag['true_rgb_patch_mse_top1_progress']:+6.1f}px (rho={diag['spearman_true_rgb_mse_vs_progress']:+.3f}) | "
                f"Pred-MSE={diag['pred_rollout_patch_mse_top1_progress']:+6.1f}px (rho={diag['spearman_pred_mse_vs_progress']:+.3f}, "
                f"pred-vs-true rho={diag['spearman_pred_mse_vs_true_rgb_mse']:+.3f})",
                flush=True,
            )

            # 2) Train BOTH Hindsight Self-Supervised AND Outcome-Trained Counterfactual Trajectory-Ranking Critics!
            rc_hind, info_hind = train_trajectory_ranking_critic(
                cf_dataset, device, mode="hindsight_self_supervised", steps=a.critic_steps, seed=a.seed + w_idx
            )
            rc_out, info_out = train_trajectory_ranking_critic(
                cf_dataset, device, mode="outcome_progress", steps=a.critic_steps, seed=a.seed + 50 + w_idx
            )

            # 3) Held-Out Test Goal Evaluation (seed `eval_seed`, ZERO overlap with `diag_seed`!)
            g_base = eval_cem_with_ranking_critic(
                env, ssl, disreg, world, critic, ad, None, device, lam_rank=0.0, n_episodes=a.n_eval, seed_base=eval_seed
            )
            g_hind = eval_cem_with_ranking_critic(
                env, ssl, disreg, world, critic, ad, rc_hind, device, lam_rank=0.35, n_episodes=a.n_eval, seed_base=eval_seed
            )
            g_out = eval_cem_with_ranking_critic(
                env, ssl, disreg, world, critic, ad, rc_out, device, lam_rank=0.45, n_episodes=a.n_eval, seed_base=eval_seed
            )
            print(
                f"  [Held-Out Goals N={a.n_eval}] BaseCEM={g_base['success_rate']:5.1f}% (dist={g_base['mean_final_dist']:5.1f}) | "
                f"+HindsightCritic(0-rew)={g_hind['success_rate']:5.1f}% (dist={g_hind['mean_final_dist']:5.1f}) | "
                f"+OutcomeRankCritic={g_out['success_rate']:5.1f}% (dist={g_out['mean_final_dist']:5.1f})",
                flush=True,
            )
            out_worlds[wname] = {
                "eval_seeds": list(range(eval_seed, eval_seed + a.n_eval)),
                "diagnostic_seeds": [diag_seed + 10 * i for i in range(a.n_starts)],
                "order_invariance": oi,
                "adapt_info": ad_info,
                "cf_1block": cf_1blk,
                "diagnostic_64cand": diag,
                "hindsight_critic_train": info_hind,
                "outcome_critic_train": info_out,
                "heldout_base_cem": g_base,
                "heldout_hindsight_critic_cem": g_hind,
                "heldout_outcome_critic_cem": g_out,
            }
        finally:
            env.close()

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    macro = {
        "mean_base_cem_pct": round(float(np.mean([w["heldout_base_cem"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_hindsight_critic_pct": round(float(np.mean([w["heldout_hindsight_critic_cem"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_outcome_critic_pct": round(float(np.mean([w["heldout_outcome_critic_cem"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_rho_true_rgb_mse_vs_progress": round(float(np.mean([w["diagnostic_64cand"]["spearman_true_rgb_mse_vs_progress"] for w in out_worlds.values()])), 4),
        "mean_rho_pred_mse_vs_progress": round(float(np.mean([w["diagnostic_64cand"]["spearman_pred_mse_vs_progress"] for w in out_worlds.values()])), 4),
        "mean_rho_pred_vs_true_rgb_mse": round(float(np.mean([w["diagnostic_64cand"]["spearman_pred_mse_vs_true_rgb_mse"] for w in out_worlds.values()])), 4),
    }
    report = {
        "experiment": "omni_v10_counterfactual_64cand_planning_diagnostic_and_ranking_critic",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "macro_summary": macro,
        "worlds": out_worlds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== 64-CAND CF DIAGNOSTIC + RANKING CRITIC COMPLETE: {macro} ({report['elapsed_sec']}s, sha={h}) ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--registry", type=Path, default=Path("benchmarks/multimodal/goals/reach_starts.json"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_cf_planning_diagnostic_critic.json"))
    p.add_argument("--worlds", default="", help="Comma-separated world subset (empty = all 5 unfamiliar contact worlds)")
    p.add_argument("--n-starts", type=int, default=24)
    p.add_argument("--critic-steps", type=int, default=500)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
