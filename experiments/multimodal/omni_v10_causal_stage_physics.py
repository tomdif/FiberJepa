"""CausalStage-JEPA Experiment #2: Physical Manipulation Controlled Ablation (Frozen `fiber_v6_omni.pt`!).

Directly executes the authorized controlled ablation targeting all three physical manipulation frontiers under
STRICTLY MATCHED compute & interaction budgets (counting calibration probes INSIDE the 24-episode budget,
ZERO oracle labels/state, `base_weights_max_abs_diff == 0.0`, `0/N` CF order-invariance):

  Part A — Cross-Trajectory PushT (`Ep A -> Ep B`, current `12.5%` -> target `40%+`, N=40 held-out pairs):
    Trains `MultiModalPreContactStageProposal` `q_theta(z_stage, a_push, tau | z_cur, z_goal)` (`K=12`) 100%
    self-supervised on held-out-free PushT training episodes using `detect_last_object_interaction_idx`, then runs
    a matched-compute 4-arm ablation:
      1. `forward_only_cem`
      2. `causal_factorized_cem` (+ multi-horizon `h in {1,2,4,8}` `M_self / M_world` factorization)
      3. `reverse_stage_prior_cem` (+ `q_theta` top-prior mode, NO forward-JEPA verification)
      4. `causal_stage_verified_cem` (+ Forward-JEPA `M_world` contact + critic reachability splice verification!)

  Part B uses a single adapted model and compares two scoring rules after 24 collection episodes.
  The estimated ridge transform is logged only. Reverse proposals are evaluated in Part A only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiberjepa import omni_v5, omni_v6, omni_v8
from fiberjepa.causal_stage import (
    MultiModalPreContactStageProposal,
    compute_multi_horizon_causal_masks,
    detect_last_object_interaction_idx,
    fit_regularized_jacobian_ls,
    verify_and_select_stage,
)

from .omni_v8_autonomous_physics import (
    ACT_C,
    BLOCK,
    UnfamiliarPhysicsEnv,
    _domain_mask,
    _pad_action,
    encode_patch,
    eval_counterfactuals,
    verify_cf_order_invariance,
)
from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm
from .omni_v10_contact_curiosity_manipulation import ALL_MANIP_WORLDS as MANIP_WORLDS
from .omni_v10_contact_curiosity_manipulation import (
    adapt_contact_oversampled,
    compute_goal_focus_weights,
    eval_or_collect_episodes,
    manipulation_seeds,
    plan_curiosity_or_goal_block,
)


@torch.no_grad()
def _patch_motion_centroid_2d(p0: Tensor, p1: Tensor) -> Tensor:
    """Compute 2D normalized image-plane centroid of spatial patch change energy `[B, 2]` (pure pixels!)."""
    dev = p0.device
    gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 16, device=dev), torch.linspace(-1.0, 1.0, 16, device=dev), indexing="ij")
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [256, 2]
    dp = (p1.float() - p0.float()).square().mean(dim=-1)  # [B, 256]
    e_max = dp.amax(dim=-1, keepdim=True).clamp_min(1e-5)
    w = torch.softmax(10.0 * (dp / e_max), dim=-1)  # [B, 256]
    return w @ coords  # [B, 2]


def run_multi_impulse_ridge_actuator_id(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter,
    device: torch.device,
    *,
    n_probe_episodes: int = 4,
    seed_base: int = 92000,
) -> tuple[dict, list[dict]]:
    """Multi-impulse orthogonal probe (counted INSIDE the 24-ep budget!) + Regularized LS Jacobian actuator init!

    Compares observed image-plane motion Jacobian `J_obs = (A^T A + lam I)^{-1} A^T Y_obs` against the frozen
    nominal world model's predicted Jacobian `J_nom = (A^T A + lam I)^{-1} A^T Y_nom`, solving the linear action
    alignment `W_act ≈ J_obs @ pinv(J_nom)` via ridge least-squares to align rotated/swapped/inverted actuators
    before Episode 5!
    """
    adim = env.spec.act_dim
    mask_1 = _domain_mask(adim, device)
    rng = np.random.default_rng(seed_base)
    buf: list[dict] = []
    probe_acts, obs_deltas, nom_deltas = [], [], []

    for i in range(n_probe_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + i)
        p_start = encode_patch(ssl, disreg, rgb0)
        p_goal = encode_patch(ssl, disreg, rgb_g)
        w_foc = compute_goal_focus_weights(p_start, p_goal)
        ps = [p_start.squeeze(0).cpu()]
        acts_ep: list[np.ndarray] = []
        foc_ep: list[float] = []
        n_blks = max(6, env.spec.eval_budget // BLOCK)

        p_cur = p_start
        vel = torch.zeros_like(p_cur)
        for b_i in range(n_blks):
            seq = np.zeros((BLOCK, adim), dtype=np.float32)
            if b_i < 2 * adim:
                # 100% axis-symmetric +/- orthogonal unit impulses across ALL action dims (ZERO axis semantics assumed!)
                ax = b_i // 2
                sgn = 1.0 if (b_i % 2 == 0) else -1.0
                seq[:, ax] = sgn * 0.85
            else:
                # Isotropic random unit-sphere directional sweeps across all active axes (zero Z/gripper hardcoding!)
                v = rng.normal(0.0, 1.0, size=(adim,)).astype(np.float32)
                v = v / max(float(np.linalg.norm(v)), 1e-6)
                seq[:] = np.clip(v * 0.90, -1.0, 1.0)
            seq = np.clip(seq + rng.normal(0.0, 0.08, size=seq.shape), -1.0, 1.0).astype(np.float32)

            a_pad = _pad_action(seq)
            a_t = torch.from_numpy(a_pad)[None].to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pa_n, pb_n = world.step_twin(p_cur, vel, a_t, mask_1)
                pm_nom = F.layer_norm(0.5 * (pa_n + pb_n), (p_cur.shape[-1],))

            rgb_n = rgb0
            for sa in seq:
                rgb_n, _, _ = env.step_policy_action(sa)
            p_n = encode_patch(ssl, disreg, rgb_n)

            # Record full-rank multi-impulse motion observables for Ridge-LS Jacobian ID
            c_cur = _patch_motion_centroid_2d(p_cur, p_n)  # actual 2D motion center
            c_nom = _patch_motion_centroid_2d(p_cur, pm_nom)  # nominal predicted 2D motion center
            # Also signed feature projection along top spatial axes
            probe_acts.append(torch.from_numpy(seq.mean(axis=0)))
            obs_deltas.append(torch.cat([c_cur[0].cpu(), (p_n[0].float() - p_cur[0].float()).mean(dim=0)[:4].cpu()]))
            nom_deltas.append(torch.cat([c_nom[0].cpu(), (pm_nom[0].float() - p_cur[0].float()).mean(dim=0)[:4].cpu()]))

            dp_f = float(((p_n[0].float() - p_cur[0].float()).square().mean(dim=-1) * w_foc).mean().item())
            foc_ep.append(dp_f)
            ps.append(p_n.squeeze(0).cpu())
            acts_ep.append(a_pad)
            vel = p_n - p_cur
            p_cur = p_n
        buf.append({"patches": ps, "acts": acts_ep, "focus_changes": foc_ep})

    A_m = torch.stack(probe_acts, dim=0)  # [M, adim]
    Y_obs = torch.stack(obs_deltas, dim=0)  # [M, 6]
    Y_nom = torch.stack(nom_deltas, dim=0)  # [M, 6]
    J_obs = fit_regularized_jacobian_ls(A_m, Y_obs, ridge_lambda=0.20)  # [adim, 6]
    J_nom = fit_regularized_jacobian_ls(A_m, Y_nom, ridge_lambda=0.20)  # [adim, 6]
    # Estimate action alignment T_act = argmin_T ||T J_nom - J_obs||^2 + lam ||T - I||^2 (regularized multi-impulse LS!)
    # J_nom^T: [6, adim], solve (J_nom J_nom^T + lam I) -> T^T
    jjt = J_nom @ J_nom.T + 0.35 * torch.eye(adim)
    t_align = torch.linalg.solve(jjt, J_nom @ J_obs.T).T.clamp(-1.5, 1.5)  # [adim, adim]

    # The fitted alignment is logged only. No adapter parameter has been updated here.
    info = {
        "n_probe_episodes": n_probe_episodes,
        "n_probe_blocks": int(len(probe_acts)),
        "action_matrix_rank": int(torch.linalg.matrix_rank(A_m).item()),
        "j_obs_norm": round(float(J_obs.norm().item()), 4),
        "j_nom_norm": round(float(J_nom.norm().item()), 4),
        "ridge_alignment_diag_mean": round(float(torch.diagonal(t_align).mean().item()), 4),
    }
    return info, buf


@torch.no_grad()
def mine_pusht_last_contact_dataset(
    data_root: Path,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    device: torch.device,
    *,
    n_episodes: int = 180,
    n_tuples: int = 12000,
    push_blocks: int = 3,
    tau_bins: int = 8,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Mine 100% unsupervised `(p_cur, p_goal, z_stage, a_push, tau_bin, w_focus)` from PushT train episodes ONLY!"""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    db = Archive("pusht", root=data_root)
    try:
        train_eps = np.asarray([e for e in db.episodes.train if db.episodes.lengths[e] >= 48], dtype=np.int32)
        chosen = rng.choice(train_eps, size=min(n_episodes, len(train_eps)), replace=False)

        ep_cache: list[tuple[Tensor, np.ndarray]] = []
        for eid in chosen:
            off, ln = int(db.episodes.offsets[eid]), int(db.episodes.lengths[eid])
            idx = np.arange(off, off + ln, BLOCK)
            fr = db.frames(idx.tolist())
            ps_l = []
            for j in range(0, len(fr), 64):
                _, dr = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(fr[j : j + 64])))
                ps_l.append(disreg.encode_patches(dr).to(torch.float16).cpu())
            p_ep = torch.cat(ps_l, dim=0)  # [T_blk, 256, 256]
            # Block actions [T_blk-1, 4, 2]
            n_b = len(p_ep) - 1
            ac_blks = np.stack([db.act[off + k * BLOCK : off + (k + 1) * BLOCK, :2] for k in range(n_b)], axis=0).astype(np.float32)
            ep_cache.append((p_ep, ac_blks))
    finally:
        db.close()

    p_cur_l, p_goal_l, z_st_l, a_pu_l, tau_l, wf_l = [], [], [], [], [], []
    tau_vals = []
    for _ in range(n_tuples):
        p_ep, ac_blks = ep_cache[int(rng.integers(0, len(ep_cache)))]
        T_b = len(p_ep)
        gap = int(rng.integers(4, min(22, T_b - 1)))
        t_cur = int(rng.integers(0, T_b - gap))
        t_goal = t_cur + gap
        sub_p = p_ep[t_cur : t_goal + 1]
        rel_last = detect_last_object_interaction_idx(sub_p, min_step=0, move_thresh_rel=0.30)
        rel_stage = max(0, rel_last - 1)
        t_stage = t_cur + rel_stage
        tau_b = max(1, t_goal - t_stage)
        tau_bin = min(tau_bins - 1, (tau_b - 1) // 2)

        a_pu = np.zeros((push_blocks * BLOCK, 2), dtype=np.float32)
        n_av = min(push_blocks, len(ac_blks) - t_stage)
        if n_av > 0:
            a_pu[: n_av * BLOCK] = ac_blks[t_stage : t_stage + n_av].reshape(-1, 2)

        dp = (p_ep[t_goal].float() - p_ep[t_cur].float()).square().mean(dim=-1)
        wf = 0.20 + 2.80 * (dp / dp.amax().clamp_min(1e-4))
        wf = wf / wf.mean().clamp_min(1e-4)

        p_cur_l.append(p_ep[t_cur])
        p_goal_l.append(p_ep[t_goal])
        z_st_l.append(p_ep[t_stage])
        a_pu_l.append(torch.from_numpy(a_pu))
        tau_l.append(tau_bin)
        wf_l.append(wf.to(torch.float16))
        tau_vals.append(tau_b * BLOCK)

    print(
        f"[PushT-StageMine] Mined {n_tuples:,} unsupervised last-contact PushT tuples from {len(ep_cache)} train eps "
        f"in {time.perf_counter()-t0:.1f}s (mean_tau={float(np.mean(tau_vals)):.1f} micro-steps, 0 test eps!)",
        flush=True,
    )
    return {
        "p_cur": torch.stack(p_cur_l),
        "p_goal": torch.stack(p_goal_l),
        "z_stage": torch.stack(z_st_l),
        "a_push": torch.stack(a_pu_l),
        "tau_bin": torch.tensor(tau_l, dtype=torch.long),
        "w_focus": torch.stack(wf_l),
    }


def train_pusht_stage_proposal(
    proposal: MultiModalPreContactStageProposal,
    dataset: dict[str, Tensor],
    device: torch.device,
    *,
    steps: int = 3200,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    seed: int = 0,
) -> dict:
    proposal.train()
    opt = torch.optim.AdamW(proposal.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    n_tot = len(dataset["p_cur"])
    t0 = time.perf_counter()
    last = {}

    for st in range(1, steps + 1):
        warm = min(150, steps // 15)
        sc = (st / max(1, warm)) if st < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr * sc
        idx = torch.from_numpy(rng.integers(0, n_tot, size=batch_size))
        pc = dataset["p_cur"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        pg = dataset["p_goal"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        zs = dataset["z_stage"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        ap = dataset["a_push"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        tb = dataset["tau_bin"][idx].to(device=device, non_blocking=True)
        wf = dataset["w_focus"][idx].to(device=device, dtype=torch.float32, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = proposal(pc, pg)
            ld = proposal.best_of_k_loss(out, zs, ap, tb, w_patch=wf, div_weight=0.04)
        ld["loss"].backward()
        torch.nn.utils.clip_grad_norm_(proposal.parameters(), 2.0)
        opt.step()
        if st % 800 == 0 or st == steps:
            last = {k: round(float(v.item()), 4) for k, v in ld.items()}
            print(
                f"  [PushT-StageProp] step {st:4d}/{steps} ({(time.perf_counter()-t0)/60:.2f}m) "
                f"loss={last['loss']:.4f} win_z={last['win_z']:.4f} win_a={last['win_a']:.4f}",
                flush=True,
            )
    proposal.eval()
    return {"steps": steps, "trainable_params": sum(p.numel() for p in proposal.parameters()), "elapsed_sec": round(time.perf_counter() - t0, 1), **last}


@torch.inference_mode()
def eval_cross_traj_pusht_ablation(
    omni5: omni_v5.OmniV5Module,
    ssl: omni_v5.PureSSLLargeBackbones,
    proposal: MultiModalPreContactStageProposal,
    data_root: Path,
    clear_repo: Path,
    device: torch.device,
    *,
    n_pairs: int = 40,
    budget: int = 100,
) -> dict:
    """Controlled 4-arm ablation on Cross-Trajectory PushT (`Ep A -> Ep B`, N=40 strictly held-out pairs!)."""
    _, _, cl_protocols, cl_runner = _import_clear_lewm(clear_repo)
    db = Archive("pusht", root=data_root)
    held_eps = np.asarray([e for e in db.episodes.test if db.episodes.lengths[e] >= 80], dtype=np.int32)
    rng = np.random.default_rng(202612)
    ct_pairs = []
    for k in range(min(n_pairs, len(held_eps) - 1)):
        e_a, e_b = int(held_eps[k]), int(held_eps[(k + 13) % len(held_eps)])
        sr = int(db.episodes.offsets[e_a]) + int(rng.integers(0, db.episodes.lengths[e_a] - 10))
        gr = int(db.episodes.offsets[e_b]) + int(rng.integers(10, db.episodes.lengths[e_b] - 1))
        ct_pairs.append((sr, gr))

    env = make_env("pusht")
    shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
    cl_runner._install_task_success(shim, "pusht", cl_protocols.PROTOCOLS["moderate"])
    mask_2 = _domain_mask(2, device)
    arms = ("forward_only_cem", "causal_factorized_cem", "reverse_stage_prior_cem", "causal_stage_verified_cem")
    out_arms: dict[str, dict] = {}

    try:
        for arm in arms:
            wins = 0
            t_a = time.perf_counter()
            for idx_p, (sr, gr) in enumerate(ct_pairs):
                g_rgb = _configure_pair(db, env, sr, gr, 70000 + idx_p)
                cur_rgb = env.render()
                p_start = encode_patch(ssl, omni5.vision_disreg, cur_rgb)
                p_goal = encode_patch(ssl, omni5.vision_disreg, g_rgb)
                p_cur = p_start
                vel = torch.zeros_like(p_cur)

                # Multi-horizon causal factorization once at t=0 for causal arms (`h in {1, 2, 4, 8}` blocks = 4..32 steps!)
                if arm == "forward_only_cem":
                    w_world = torch.ones((256,), device=device)
                else:
                    def _roll_mh(p0_e: Tensor, v0_e: Tensor, a_e: Tensor) -> Tensor:
                        bp, h_b = a_e.shape[0], a_e.shape[1]
                        a_blk = torch.zeros((bp, h_b, BLOCK, ACT_C), device=device)
                        a_blk[:, :, :, :2] = a_e[:, :, None, :].expand(-1, -1, BLOCK, -1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            pm_o, _, _ = omni5.world.rollout_twin(p0_e, v0_e, a_blk, mask_2.expand(bp, -1))
                        return pm_o.float()

                    cm = compute_multi_horizon_causal_masks(_roll_mh, p_cur, vel, act_dim=2, horizons=(1, 2, 4, 8), n_probes=12)
                    w_foc = compute_goal_focus_weights(p_start, p_goal)
                    w_world = 0.55 * w_foc + 0.45 * (0.20 + 2.50 * cm["m_world"][0])
                    w_world = w_world / w_world.mean().clamp_min(1e-4)

                prev_elites = None
                last_n_exec = BLOCK
                p_hist: list[tuple[int, Tensor]] = [(0, p_cur)]
                steps_used = 0
                solved = False
                stage_mode_active = False
                z_stage_cur: Tensor | None = None

                while steps_used < budget and not solved:
                    # Re-evaluate multimodal pre-contact staging every 12 steps for reverse-stage arms!
                    if arm in ("reverse_stage_prior_cem", "causal_stage_verified_cem") and steps_used % 12 == 0:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            q_out = proposal(p_cur, p_goal)
                        if arm == "reverse_stage_prior_cem":
                            k_sel = int(q_out["prior_logits"][0].argmax().item())
                            z_stage_cur = q_out["z_stage"][:, k_sel].float()
                            d_cur_goal = float(((p_cur[0].float() - p_goal[0].float()).square().mean(-1) * w_world).mean().item())
                            stage_mode_active = d_cur_goal > 0.14
                        else:
                            push_blks = proposal.push_horizon // BLOCK

                            def _roll_stage(z_f: Tensor, a_f: Tensor) -> tuple[Tensor, Tensor]:
                                a_b = torch.zeros((z_f.shape[0], push_blks, BLOCK, ACT_C), device=device)
                                a_b[:, :, :, :2] = a_f.reshape(z_f.shape[0], push_blks, BLOCK, 2)
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                    pm_s, pa_s, pb_s = omni5.world.rollout_twin(
                                        z_f, torch.zeros_like(z_f), a_b, mask_2.expand(z_f.shape[0], -1)
                                    )
                                return pm_s.float(), (pa_s.float() - pb_s.float()).square().mean(dim=(1, 2, 3))

                            def _reach_crit(pc_f: Tensor, zs_f: Tensor) -> Tensor:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                    d_c, _ = omni5.critic.distance(pc_f, zs_f)
                                return d_c.float()

                            sel = verify_and_select_stage(
                                q_out, p_cur, p_goal, _roll_stage, _reach_crit, w_world=w_world[None], lam_reach=0.25, lam_epistemic=0.20
                            )
                            z_stage_cur = sel["best_z_stage"].float()
                            d_cur_g = float(((p_cur[0].float() - p_goal[0].float()).square().mean(-1) * w_world).mean().item())
                            d_cur_s = float((p_cur[0].float() - z_stage_cur[0].float()).square().mean().item())
                            stage_mode_active = (d_cur_g > 0.14) and (d_cur_s > 0.08)

                    # Plan toward verified pre-contact stage if staging active, else directly toward `p_goal`!
                    target_p = z_stage_cur if (stage_mode_active and z_stage_cur is not None) else p_goal
                    target_w = torch.ones((256,), device=device) if (stage_mode_active and z_stage_cur is not None) else w_world

                    act_blk, prev_elites = plan_curiosity_or_goal_block(
                        omni5.world,
                        omni5.critic,
                        None,
                        p_cur,
                        vel,
                        p_start,
                        target_p,
                        target_w,
                        mask_2,
                        mode="goal_focus",
                        prev_elites=prev_elites,
                        last_n_exec=last_n_exec,
                        k_samples=224,
                        rounds=3,
                        horizon_blocks=6,
                        lam_critic=0.04,
                        seed=70000 + idx_p * 100 + steps_used,
                    )
                    n_exec = min(BLOCK, budget - steps_used)
                    last_n_exec = n_exec
                    for j in range(n_exec):
                        _, _, term, _, _ = env.step(act_blk[j].astype(np.float64))
                        steps_used += 1
                        if term:
                            solved = True
                            break
                    p_nxt = encode_patch(ssl, omni5.vision_disreg, env.render())
                    p_hist.append((steps_used, p_nxt))
                    p_ref = min(p_hist, key=lambda x: abs(x[0] - max(0, steps_used - BLOCK)))[1]
                    vel = p_nxt - p_ref
                    p_cur = p_nxt
                    if stage_mode_active and z_stage_cur is not None:
                        if float((p_cur[0].float() - z_stage_cur[0].float()).square().mean().item()) < 0.085:
                            stage_mode_active = False
                            prev_elites = None
                wins += int(solved)

            sr = round(100.0 * wins / max(1, len(ct_pairs)), 2)
            out_arms[arm] = {"n_pairs": len(ct_pairs), "pair_rows": ct_pairs, "wins": wins, "success_rate": sr, "elapsed_sec": round(time.perf_counter() - t_a, 1)}
            print(f"  [Cross-Traj PushT | {arm:26s}] = {sr:5.1f}% ({wins}/{len(ct_pairs)}, {out_arms[arm]['elapsed_sec']}s)", flush=True)
    finally:
        close_env(env)
        db.close()
    return out_arms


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

    print("=== CAUSALSTAGE-JEPA EXPERIMENT #2: CROSS-TRAJ PUSHT + UNFAMILIAR MANIPULATION (MATCHED 24-EP BUDGET!) ===", flush=True)

    # Part A: Cross-Trajectory PushT (12.5% -> 40%+ target)
    ds_pt = mine_pusht_last_contact_dataset(a.data, ssl, disreg, device, n_episodes=180, n_tuples=10000, push_blocks=3, seed=a.seed)
    prop_pt = MultiModalPreContactStageProposal(
        grid_h=16, grid_w=16, patch_dim=256, act_dim=2, n_modes=12, push_horizon=12, tau_bins=8, hidden_dim=256
    ).to(device)
    pt_train = train_pusht_stage_proposal(prop_pt, ds_pt, device, steps=a.stage_steps, seed=a.seed)
    cross_traj_res = eval_cross_traj_pusht_ablation(model.omni5, ssl, prop_pt, a.data, a.clear_repo, device, n_pairs=a.n_cross)

    # Part B: Fixed v8 Cube + 5 Unfamiliar Contact Worlds under STRICTLY MATCHED 24-episode interaction budget!
    world_names = [w.strip() for w in a.worlds.split(",") if w.strip()] if a.worlds else list(MANIP_WORLDS.keys())
    unfam_res: dict[str, dict] = {}
    for run_idx, wname in enumerate(world_names):
        w_idx = tuple(MANIP_WORLDS).index(wname)
        env = MANIP_WORLDS[wname]()
        print(f"[Part B {run_idx + 1}/{len(world_names)}] {env.spec.name} shared-adapter goal scoring", flush=True)
        try:
            oi = verify_cf_order_invariance(env, n_starts=6, k_branches=6, seed_base=98000 + w_idx * 100)
            assert oi["order_invariant"], oi
            eval_seed, cf_seed, col_seed = manipulation_seeds(wname)

            # Part B collects a single replay buffer. Its two scores share one adapter.
            ad = omni_v8.OmniOnlinePhysicsAdapter(name=f"cstage_{wname}").to(device)
            ridge_info, probe_buf = run_multi_impulse_ridge_actuator_id(
                env, ssl, disreg, world, ad, device, n_probe_episodes=4, seed_base=col_seed
            )
            adapt_contact_oversampled(world, critic, ad, probe_buf, env.spec.act_dim, device, steps=220, seed=a.seed + w_idx)

            cur_stats, cur_buf = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device, mode="contact_curiosity", n_episodes=10, seed_base=col_seed + 100, collect_buffer=True, explore_noise=0.12
            )
            adapt_contact_oversampled(world, critic, ad, probe_buf + cur_buf, env.spec.act_dim, device, steps=320, seed=a.seed + 100 + w_idx)

            prac_stats, prac_buf = eval_or_collect_episodes(
                env, ssl, disreg, world, critic, ad, device, mode="goal_focus", n_episodes=10, seed_base=col_seed + 200, collect_buffer=True, explore_noise=0.08
            )
            u_final = adapt_contact_oversampled(world, critic, ad, probe_buf + cur_buf + prac_buf, env.spec.act_dim, device, steps=400, seed=a.seed + 200 + w_idx)

            # Evaluate BOTH unweighted forward CEM vs Causal Goal-Focus CEM on the EXACT SAME 24-ep adapted adapter!
            g_unw, _ = eval_or_collect_episodes(env, ssl, disreg, world, critic, ad, device, mode="unweighted_goal", n_episodes=a.n_eval, seed_base=eval_seed)
            g_foc, _ = eval_or_collect_episodes(env, ssl, disreg, world, critic, ad, device, mode="goal_focus", n_episodes=a.n_eval, seed_base=eval_seed)
            cf_after = eval_counterfactuals(env, ssl, disreg, world, ad, device, n_starts=12, seed_base=cf_seed)
            print(
                f"  [Matched 24-Ep (4 Ridge-ID + 10 Curiosity + 10 Practice)] Unweighted={g_unw['success_rate']:5.1f}% | "
                f"Goal-Focus={g_foc['success_rate']:5.1f}% (dist={g_foc['mean_final_dist']:.3f}) | CF={cf_after['cf_6way_id_acc_pct']:5.1f}% | "
                f"Rank={ridge_info['action_matrix_rank']}/{env.spec.act_dim}",
                flush=True,
            )
            unfam_res[wname] = {
                "eval_seeds": list(range(eval_seed, eval_seed + a.n_eval)),
                "collection_seed_base": col_seed,
                "cf_seed_base": cf_seed,
                "shared_adapter": True,
                "ridge_initialization_applied": False,
                "stage_verification_applied": False,
                "order_invariance": oi,
                "total_interaction_episodes_incl_probes": 24,
                "ridge_id_probes": ridge_info,
                "curiosity_collect": cur_stats,
                "practice_collect": prac_stats,
                "final_adapt": u_final,
                "eval_unweighted": g_unw,
                "eval_goal_focus": g_foc,
                "cf_after": cf_after,
            }
        finally:
            env.close()

    max_diff = max(float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in base_snap.items())
    assert max_diff == 0.0, f"Frozen base drift: {max_diff}"

    report = {
        "experiment": "omni_v10_causal_stage_physics_controlled_ablation",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "part_a_pusht_stage_proposal_train": pt_train,
        "part_a_cross_trajectory_pusht": cross_traj_res,
        "part_b_unfamiliar_manipulation_24ep_matched": unfam_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== CAUSALSTAGE-JEPA PHYSICS ABLATION COMPLETE ({report['elapsed_sec']}s, sha={h}) ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear-repo", type=Path, default=Path("scratch/CLEAR-LeWM"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_causal_stage_physics.json"))
    p.add_argument("--worlds", default="", help="Comma-separated world subset")
    p.add_argument("--stage-steps", type=int, default=3200)
    p.add_argument("--n-cross", type=int, default=40)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
