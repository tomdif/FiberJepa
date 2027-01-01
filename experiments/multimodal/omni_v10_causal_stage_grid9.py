"""CausalStage-JEPA Experiment #1: Grid9 Direct Pushing (`6-17% -> 65%+` target, `<25 ms` zero-CEM, Frozen WM!).

Directly executes the authorized controlled ablation on 100% FROZEN `EntityFiber-JEPA v2` (`world_model_max_abs_diff == 0.0`,
ZERO pretrained weights, ZERO object labels, ZERO level IDs, ZERO simulator queries during training):
  - **Unsupervised Last-Interaction Mining**: Uses `detect_last_object_interaction_idx` with frozen `slot_enc`
    centroids to locate the LAST meaningful multi-slot push onset `t_stage` before `t_goal` (solving the `80/150`
    post-push walk-away failure mode!).
  - **Multi-Modal Pre-Contact Proposal (`q_theta`, K=12)**: Predicts 12 diverse `(z_stage, a_push, tau)` hypotheses
    via Best-of-K (WTA) + diversity regularization (avoiding invalid mode averaging across push directions).
  - **Multi-Horizon Causal Factorization (`h in {1, 2, 4, 8}`)**: Separates `m_self` (immediate agent) vs `m_world`
    (delayed contact object) to verify whether `rollout(z_stage, a_push)` aligns `M_world` with `p_goal` while
    ignoring where the agent stands in `p_goal` (`117/150` cases!).
  - **Controlled 5-Arm Ablation** on Official 300 (50/level) AND Fresh Unseen 600 (100/level, 150 total `L3 Push` tasks):
      1. `forward_direct_cat`            — Forward-only direct policy (`<10 ms`)
      2. `causal_factorized_direct`      — + Multi-horizon `M_self / M_world` 1-step lookahead (`<15 ms`)
      3. `reverse_stage_prior_only`      — + `q_theta` top-prior mode WITHOUT forward JEPA verification (`<15 ms`)
      4. `causal_stage_verified_direct`  — + Forward-JEPA `M_world` contact + reachability verification (`<25 ms`, ZERO CEM!)
      5. `causal_stage_fast_guard`       — + Combined CausalStage + 1-shot FastGuard verification!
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

from fiberjepa.causal_stage import (
    MultiModalPreContactStageProposal,
    compute_multi_horizon_causal_masks,
    detect_last_object_interaction_idx,
    verify_and_select_stage,
)

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import N_TOK
from .omni_v10_entity_v2_distill_v2 import CARDINAL_5, Grid9EntityFiberV2Cat


def _to_cardinal_vec(act: Tensor, base_dirs: Tensor) -> Tensor:
    """Snap continuous 2D action to exact Grid9 0.25-deadzone cardinal direction."""
    dr, dc = act[..., 0], act[..., 1]
    rows = torch.where(dr < 0, 1, 2)
    cols = torch.where(dc < 0, 3, 4)
    mv = torch.where(dr.abs() >= dc.abs(), rows, cols)
    idx = torch.where(torch.maximum(dr.abs(), dc.abs()) < 0.25, 0, mv).long()
    return base_dirs[idx]


@torch.no_grad()
def mine_unsupervised_last_contact_dataset(
    model: Grid9EntityFiberV2Cat,
    splits: dict,
    device: torch.device,
    *,
    num_samples: int = 24000,
    push_horizon: int = 4,
    tau_bins: int = 8,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Mine `(p_cur, h_ctx, p_goal, z_stage, a_push, tau_bin, w_focus, is_multi_slot)` 100% unsupervised from train splits!

    ZERO labels, ZERO level IDs, ZERO simulator queries:
      - Encodes full training sub-trajectories with frozen `model.encoder` + `model.slot_enc`.
      - Calls `detect_last_object_interaction_idx` on slot centroids to locate the LAST multi-slot push event `t*`
        before `t_goal` (avoiding the 80/150 post-push walk-away frames!), setting `t_stage = max(t_cur, t* - 1)`
        so `a_push = acts[t_stage : t_stage + push_horizon]` captures the exact contact push!
    """
    model.eval()
    rng = np.random.default_rng(seed)
    lvls = tuple(LEVEL_FILES.keys())
    per_lvl = num_samples // len(lvls)
    H_hist = model.hist_len
    t0 = time.perf_counter()

    # Pre-encode a pool of training episodes per level in fast GPU batches (only ~8s for 900 eps x 6 levels!)
    p_cur_l, hc_l, p_goal_l, z_st_l, a_pu_l, tau_l, wf_l = [], [], [], [], [], [], []
    multi_cnt, tot_cnt = 0, 0
    tau_vals: list[int] = []

    for lvl in lvls:
        sp = splits[lvl]
        ep_ids = sp["train_eps"]
        # Sample 180 diverse episodes per level -> encode entire 60-frame episodes cleanly
        n_eps_use = min(220, len(ep_ids))
        chosen_eps = rng.choice(ep_ids, size=n_eps_use, replace=False)

        ep_latents: list[tuple[Tensor, Tensor, np.ndarray]] = []
        for eid in chosen_eps:
            off, L = int(sp["ep_off"][eid]), int(sp["ep_len"][eid])
            fr = torch.from_numpy(sp["pixels"][off : off + L]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p_ep = model.encoder(fr).float()  # [L, 144, 192]
                _, c_ep, _ = model.slot_enc(p_ep)  # [L, 6, 2]
            ep_latents.append((p_ep.cpu(), c_ep.float().cpu(), sp["action"][off : off + L]))

        # Mine `per_lvl` (start, last-contact stage, goal) tuples (oversampling multi-slot displacement spans 3x!)
        collected = 0
        attempts = 0
        while collected < per_lvl and attempts < per_lvl * 8:
            attempts += 1
            p_ep, c_ep, ac_ep = ep_latents[int(rng.integers(0, len(ep_latents)))]
            L = int(p_ep.shape[0])
            # Sample wide span (5..32 steps) so agent must approach, contact, and possibly walk away before goal!
            gap = int(rng.integers(5, min(32, L - H_hist - 1)))
            t_cur = int(rng.integers(H_hist - 1, L - gap))
            t_goal = t_cur + gap

            c_sub = c_ep[t_cur : t_goal + 1]  # [gap+1, K_slots, 2]
            # Check unsupervised 2nd-largest total slot shift across [t_cur, t_goal]
            tot_slot_shift = (c_sub[-1] - c_sub[0]).norm(dim=-1)
            top2_tot = float(tot_slot_shift.topk(min(2, tot_slot_shift.shape[-1])).values[-1].item())
            # Reject 70% of single-entity trivial spans to focus training on genuine multi-entity contact staging!
            if top2_tot < 0.08 and rng.random() < 0.65:
                continue

            # Detect LAST meaningful multi-slot interaction onset within [t_cur, t_goal]!
            rel_last = detect_last_object_interaction_idx(
                p_ep[t_cur : t_goal + 1], slot_centroids=c_sub, min_step=0, move_thresh_rel=0.30
            )
            # Walk back 1..2 steps before end of the last push burst to capture the true PRE-CONTACT staging state!
            rel_stage = max(0, rel_last - 1)
            t_stage = t_cur + rel_stage
            tau_steps = max(1, t_goal - t_stage)
            tau_bin = min(tau_bins - 1, (tau_steps - 1) // 3)

            # Extract push action sequence starting at t_stage (padded with zeros if near episode end)
            a_pu = np.zeros((push_horizon, 2), dtype=np.float32)
            n_av = min(push_horizon, L - 1 - t_stage)
            if n_av > 0:
                a_pu[:n_av] = ac_ep[t_stage : t_stage + n_av]

            # Build history window at t_cur (20% cold-start zero history)
            if rng.random() < 0.20:
                ph = p_ep[t_cur : t_cur + 1].repeat(H_hist, 1, 1)
                ah = np.zeros((H_hist - 1, 2), dtype=np.float32)
            else:
                ph = p_ep[t_cur - (H_hist - 1) : t_cur + 1]
                ah = ac_ep[t_cur - (H_hist - 1) : t_cur]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hc = model.encode_history(
                    ph[None].to(device), torch.from_numpy(ah)[None].to(device)
                ).float()[0].cpu()

            # Unsupervised change-focus weight between p_cur and p_goal (emphasizes changed agent+object patches!)
            dp = (p_ep[t_goal] - p_ep[t_cur]).square().mean(dim=-1)
            wf = 0.20 + 2.80 * (dp / dp.amax().clamp_min(1e-4))
            wf = wf / wf.mean().clamp_min(1e-4)

            p_cur_l.append(p_ep[t_cur].to(torch.float16))
            hc_l.append(hc.to(torch.float16))
            p_goal_l.append(p_ep[t_goal].to(torch.float16))
            z_st_l.append(p_ep[t_stage].to(torch.float16))
            a_pu_l.append(torch.from_numpy(a_pu))
            tau_l.append(tau_bin)
            wf_l.append(wf.to(torch.float16))
            tau_vals.append(tau_steps)
            multi_cnt += int(top2_tot >= 0.08)
            tot_cnt += 1
            collected += 1

    print(
        f"[CausalStage-Mine] Mined {tot_cnt:,} unsupervised last-contact tuples in {time.perf_counter()-t0:.1f}s "
        f"| multi-slot contact share={100.0 * multi_cnt / max(1, tot_cnt):.1f}% | mean_tau={float(np.mean(tau_vals)):.1f} steps",
        flush=True,
    )
    return {
        "p_cur": torch.stack(p_cur_l),
        "h_ctx": torch.stack(hc_l),
        "p_goal": torch.stack(p_goal_l),
        "z_stage": torch.stack(z_st_l),
        "a_push": torch.stack(a_pu_l),
        "tau_bin": torch.tensor(tau_l, dtype=torch.long),
        "w_focus": torch.stack(wf_l),
    }


def train_stage_proposal(
    proposal: MultiModalPreContactStageProposal,
    dataset: dict[str, Tensor],
    device: torch.device,
    *,
    steps: int = 4500,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 0,
) -> dict:
    """Train multimodal `q_theta(z_stage, a_push, tau | z_cur, z_goal)` with Best-of-K loss while WM stays 100% frozen!"""
    proposal.train()
    opt = torch.optim.AdamW(proposal.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    n_tot = len(dataset["p_cur"])
    t0 = time.perf_counter()
    last = {}

    for st in range(1, steps + 1):
        warm = min(200, steps // 15)
        sc = (st / max(1, warm)) if st < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr * sc

        idx = torch.from_numpy(rng.integers(0, n_tot, size=batch_size))
        pc = dataset["p_cur"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        hc = dataset["h_ctx"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        pg = dataset["p_goal"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        zs = dataset["z_stage"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        ap = dataset["a_push"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
        tb = dataset["tau_bin"][idx].to(device=device, non_blocking=True)
        wf = dataset["w_focus"][idx].to(device=device, dtype=torch.float32, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = proposal(pc, pg, h_ctx=hc)
            ld = proposal.best_of_k_loss(out, zs, ap, tb, w_patch=wf, div_weight=0.04)
        ld["loss"].backward()
        torch.nn.utils.clip_grad_norm_(proposal.parameters(), 2.0)
        opt.step()

        if st % 500 == 0 or st == 100 or st == steps:
            last = {k: round(float(v.item()), 4) for k, v in ld.items()}
            print(
                f"  [StageProp-q_theta] step {st:4d}/{steps} ({(time.perf_counter()-t0)/60:.2f}m) "
                f"loss={last['loss']:.4f} win_z={last['win_z']:.4f} win_a={last['win_a']:.4f} prior={last['prior']:.3f}",
                flush=True,
            )

    proposal.eval()
    return {
        "steps": steps,
        "trainable_params": sum(p.numel() for p in proposal.parameters()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        **last,
    }


@torch.inference_mode()
def evaluate_causal_stage_arm(
    model: Grid9EntityFiberV2Cat,
    proposal: MultiModalPreContactStageProposal,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    arm: str,
    num_tasks: int = 50,
    budget: int = 25,
    seed: int = 0,
) -> dict:
    """Evaluate a single controlled ablation arm on Grid9 (all 6 levels) with exact per-step latency tracking!"""
    import sys

    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld, RandomPolicy

    model.eval()
    proposal.eval()
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    results = {}

    for lvl in LEVEL_FILES:
        t_lvl = time.perf_counter()
        world = Grid9PlanningWorld(lvl, num_tasks=num_tasks, seed=seed)
        rand_out = world.rollout(RandomPolicy(world, torch.Generator().manual_seed(seed + 2)), budget=budget)
        rand_sr = round(rand_out["success"].float().mean().item() * 100.0, 1)

        world.reset()
        g_hwc = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pg = model.encoder(g_hwc).float()
            w_ctrl_g = model.controllability_mask(pg).float()

        B = world.num_tasks
        H_h = model.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = model.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)

        # Compute Multi-Horizon Causal Masks ONCE at t=0 for causal arms (h in {1, 2, 4, 8}, ~3ms batched!)
        m_world_init: Tensor | None = None
        if arm in ("causal_factorized_direct", "causal_stage_verified_direct", "causal_stage_fast_guard"):
            h_ctx_0 = model.encode_history(p_hist, a_hist).float()

            def _roll_mh(p0_e: Tensor, v0_e: Tensor, a_e: Tensor) -> Tensor:
                bp = p0_e.shape[0]
                hc_rep = h_ctx_0[:, None].expand(B, bp // B, -1).reshape(bp, -1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pm_o, _, _ = model.rollout_twin(p0_e, v0_e, a_e, hc_rep)
                return pm_o.float()

            cm = compute_multi_horizon_causal_masks(_roll_mh, p_cur, torch.zeros_like(p_cur), act_dim=2, horizons=(1, 2, 4, 8), n_probes=12)
            # Combine delayed indirect-object sensitivity `m_world` with initial goal difference!
            dp_sg = (pg - p_cur).square().mean(dim=-1)
            dp_sg_n = dp_sg / dp_sg.amax(dim=-1, keepdim=True).clamp_min(1e-4)
            m_world_init = 0.25 + 1.50 * dp_sg_n + 1.50 * cm["m_world"]
            m_world_init = m_world_init / m_world_init.mean(dim=-1, keepdim=True).clamp_min(1e-4)

        plan_ms_total, n_plan_calls = 0.0, 0
        # Track active staged push burst counter per task (once agent reaches z_stage, execute a_push steps!)
        push_buf = torch.zeros((B, proposal.push_horizon, 2), device=device)
        push_step = torch.full((B,), proposal.push_horizon, dtype=torch.long, device=device)

        for step_idx in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            act_idx_dev = act_idx.to(device)
            ba = len(act_idx)
            ph_a, ah_a = p_hist[act_idx], a_hist[act_idx]
            p0_a = ph_a[:, -1]
            vel_a = p0_a - ph_a[:, -2]
            pg_a, wcg_a = pg[act_idx], w_ctrl_g[act_idx]

            t_p = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx = model.encode_history(ph_a, ah_a).float()
                s1_modes, cat_logits = model.sys1_modes_and_cat(p0_a, pg_a, h_ctx)
                s1_modes, cat_logits = s1_modes.float(), cat_logits.float()
                w_ctrl_cur = model.controllability_mask(p0_a).float()

            w_ctrl = 0.5 * (0.5 * (w_ctrl_cur + wcg_a) + torch.maximum(w_ctrl_cur, wcg_a))
            w_ctrl = w_ctrl / w_ctrl.mean(dim=-1, keepdim=True).clamp_min(1e-4)
            dir_act = base_dirs[cat_logits.argmax(dim=-1)]

            if arm == "forward_direct_cat":
                chosen_act = dir_act
            elif arm == "causal_factorized_direct":
                # 1-step & 4-step cardinal lookahead scored with multi-horizon M_world + controllability (zero CEM!)
                w_eff = 0.5 * w_ctrl + 0.5 * m_world_init[act_idx_dev]
                k_c = 5 + s1_modes.shape[1]
                h_l = min(4, budget - step_idx)
                cands = torch.empty((ba, k_c, h_l, 2), device=device)
                for ci in range(5):
                    cands[:, ci] = base_dirs[ci]
                cands[:, 5:] = s1_modes[:, :, :h_l]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pm_l, _, _ = model.rollout_twin(
                        p0_a[:, None].expand(ba, k_c, N_TOK, -1).reshape(ba * k_c, N_TOK, -1),
                        vel_a[:, None].expand(ba, k_c, N_TOK, -1).reshape(ba * k_c, N_TOK, -1),
                        cands.reshape(ba * k_c, h_l, 2),
                        h_ctx[:, None].expand(ba, k_c, -1).reshape(ba * k_c, -1),
                    )
                dh = ((pm_l.float() - pg_a[:, None, None].expand(ba, k_c, 1, N_TOK, -1).reshape(ba * k_c, 1, N_TOK, -1)).square().mean(-1) * w_eff[:, None, None].expand(ba, k_c, 1, N_TOK).reshape(ba * k_c, 1, N_TOK)).mean(-1)
                cost = (dh.amin(dim=-1) + 0.30 * dh[:, -1]).reshape(ba, k_c)
                chosen_act = cands[torch.arange(ba, device=device), cost.argmin(dim=1), 0]
            else:
                # Multi-Modal Pre-Contact Staging `q_theta(z_stage, a_push, tau | p0, pg)`!
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    q_out = proposal(p0_a, pg_a, h_ctx=h_ctx)

                if arm == "reverse_stage_prior_only":
                    # Top-prior mode WITHOUT forward-JEPA verification!
                    top_k = q_out["prior_logits"].argmax(dim=-1)
                    b_ar = torch.arange(ba, device=device)
                    z_stage_sel = q_out["z_stage"][b_ar, top_k].float()
                    a_push_sel = q_out["a_push"][b_ar, top_k].float()
                    use_stage_mask = torch.ones((ba,), dtype=torch.bool, device=device)
                else:
                    # Full Forward-JEPA Contact + Reachability Verification across ALL K=12 candidate stages!
                    k_m = proposal.n_modes
                    h_ctx_rep = h_ctx[:, None].expand(ba, k_m, -1).reshape(ba * k_m, -1)
                    w_eff = 0.5 * w_ctrl + 0.5 * m_world_init[act_idx_dev]

                    def _roll_from_stage(z_f: Tensor, a_f: Tensor) -> tuple[Tensor, Tensor]:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            pm_s, pa_s, pb_s = model.rollout_twin(z_f, torch.zeros_like(z_f), a_f, h_ctx_rep)
                        u_e = (pa_s.float() - pb_s.float()).square().mean(dim=(-1, -2, -3))
                        return pm_s.float(), u_e

                    def _reach_cost(pc_f: Tensor, zs_f: Tensor) -> Tensor:
                        # Fast 1-pass reachability score: rollout direct policy 4 steps from p_cur toward z_stage!
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            m_st, _ = model.sys1_modes_and_cat(pc_f, zs_f, h_ctx_rep)
                            pm_r, _, _ = model.rollout_twin(pc_f, torch.zeros_like(pc_f), m_st[:, 0, :4], h_ctx_rep)
                        return (pm_r.float() - zs_f[:, None].float()).square().mean(dim=(-1, -2)).amin(dim=-1)

                    sel = verify_and_select_stage(
                        q_out, p0_a, pg_a, _roll_from_stage, _reach_cost, w_world=w_eff, lam_reach=0.35, lam_epistemic=0.20, lam_prior=0.04
                    )
                    z_stage_sel = sel["best_z_stage"].float()
                    a_push_sel = sel["best_a_push"].float()

                    # Compare direct goal progress vs verified stage contact quality -> only stage when forward direct stalls!
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pm_dir, _, _ = model.rollout_twin(p0_a, vel_a, s1_modes[:, 0, :4], h_ctx)
                    d_dir_goal = ((pm_dir.float() - pg_a[:, None]).square().mean(-1) * w_eff[:, None]).mean(-1).amin(dim=-1)
                    b_ar = torch.arange(ba, device=device)
                    d_stage_contact = sel["contact_cost"][b_ar, sel["best_idx"]]
                    use_stage_mask = d_stage_contact < (0.85 * d_dir_goal)

                # Execute staged plan:
                #  - If already in an active verified push burst: execute next `a_push` step
                #  - Else if `p0_a` is close to `z_stage_sel`: trigger push burst `a_push_sel`!
                #  - Else if `use_stage_mask`: use direct policy aimed at `z_stage_sel` (100% monotone approach!)
                #  - Else: direct policy aimed at `pg_a`!
                in_push = push_step[act_idx_dev] < proposal.push_horizon
                d_to_stage = ((p0_a - z_stage_sel).square().mean(dim=-1) * w_ctrl).mean(dim=-1)
                at_stage = use_stage_mask & (~in_push) & (d_to_stage < 0.085)

                # Start push burst for tasks that reached their pre-contact stage
                if at_stage.any():
                    at_g = act_idx_dev[at_stage]
                    push_buf[at_g] = a_push_sel[at_stage]
                    push_step[at_g] = 0
                    in_push = push_step[act_idx_dev] < proposal.push_horizon

                # Direct policy toward `z_stage_sel` for tasks approaching pre-contact stage
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    s1_st_modes, cat_st_logits = model.sys1_modes_and_cat(p0_a, z_stage_sel, h_ctx)
                act_to_stage = base_dirs[cat_st_logits.argmax(dim=-1)]

                chosen_act = torch.where(use_stage_mask[:, None], act_to_stage, dir_act)
                if in_push.any():
                    ip_g = act_idx_dev[in_push]
                    cur_ps = push_step[ip_g]
                    a_p_now = push_buf[ip_g, cur_ps]
                    chosen_act[in_push] = _to_cardinal_vec(a_p_now, base_dirs)
                    push_step[ip_g] = cur_ps + 1

                # Arm 5 (`causal_stage_fast_guard`): verify 1-shot candidate set {staged, direct, 8 modes, 5 cardinals} via WM!
                if arm == "causal_stage_fast_guard":
                    w_eff = 0.5 * w_ctrl + 0.5 * m_world_init[act_idx_dev]
                    h_use = min(8, budget - step_idx)
                    n_m = s1_modes.shape[1]
                    k_fg = n_m + n_m + 6  # goal modes + stage modes + 5 cardinals + a_push_sel!
                    cands = torch.empty((ba, k_fg, h_use, 2), device=device)
                    cands[:, :n_m] = s1_modes[:, :, :h_use]
                    cands[:, n_m : 2 * n_m] = s1_st_modes[:, :, :h_use].float()
                    for ci in range(5):
                        cands[:, 2 * n_m + ci] = base_dirs[ci]
                    hp_c = min(proposal.push_horizon, h_use)
                    cands[:, -1, :hp_c] = a_push_sel[:, :hp_c]
                    if h_use > hp_c:
                        cands[:, -1, hp_c:] = 0.0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pm_f, pa_f, pb_f = model.rollout_twin(
                            p0_a[:, None].expand(ba, k_fg, N_TOK, -1).reshape(ba * k_fg, N_TOK, -1),
                            vel_a[:, None].expand(ba, k_fg, N_TOK, -1).reshape(ba * k_fg, N_TOK, -1),
                            cands.reshape(ba * k_fg, h_use, 2),
                            h_ctx[:, None].expand(ba, k_fg, -1).reshape(ba * k_fg, -1),
                        )
                    dh_g = ((pm_f.float() - pg_a[:, None, None].expand(ba, k_fg, 1, N_TOK, -1).reshape(ba * k_fg, 1, N_TOK, -1)).square().mean(-1) * w_eff[:, None, None].expand(ba, k_fg, 1, N_TOK).reshape(ba * k_fg, 1, N_TOK)).mean(-1)
                    # Also score reaching verified `z_stage_sel` for tasks that still need staging!
                    dh_s = ((pm_f.float() - z_stage_sel[:, None, None].expand(ba, k_fg, 1, N_TOK, -1).reshape(ba * k_fg, 1, N_TOK, -1)).square().mean(-1) * w_ctrl[:, None, None].expand(ba, k_fg, 1, N_TOK).reshape(ba * k_fg, 1, N_TOK)).mean(-1)
                    u_f = (pa_f.float() - pb_f.float()).square().mean(dim=(-1, -2, -3))
                    c_goal = (dh_g.amin(dim=-1) + 0.30 * dh_g[:, -1] + 0.25 * u_f).reshape(ba, k_fg)
                    c_stage = (dh_s.amin(dim=-1) + 0.30 * dh_s[:, -1] + 0.25 * u_f).reshape(ba, k_fg)
                    # Blend: follow goal directly if better, else reach verified stage when stage is needed!
                    c_comb = torch.where((use_stage_mask & (~in_push))[:, None], torch.minimum(c_goal, 0.85 * c_stage), c_goal)
                    chosen_act = cands[torch.arange(ba, device=device), c_comb.argmin(dim=1), 0]

            plan_ms_total += (time.perf_counter() - t_p) * 1000.0
            n_plan_calls += 1

            full_act = torch.zeros((B, 2), device=device)
            full_act[act_idx] = chosen_act
            executed = world.step(full_act.cpu(), active=active).to(device)
            nxt_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pn = model.encoder(nxt_rgb[act_idx]).float()
            p_hist[act_idx] = torch.cat((p_hist[act_idx, 1:], pn[:, None]), dim=1)
            a_hist[act_idx] = torch.cat((a_hist[act_idx, 1:], executed[act_idx, None]), dim=1)
            solved |= world.success()
            active = ~solved

        sr = round(solved.float().mean().item() * 100.0, 1)
        final_l1 = round(world.final_metrics()["final_l1"].mean().item(), 2)
        plan_ms = round(plan_ms_total / max(1, n_plan_calls), 2)
        results[lvl] = {
            "success_rate": sr,
            "random_verified": rand_sr,
            "final_l1": final_l1,
            "plan_ms": plan_ms,
            "elapsed_sec": round(time.perf_counter() - t_lvl, 1),
        }
        print(
            f"[CausalStage {lvl.upper()} / {arm:28s} s={seed}] = {sr:5.1f}% (Rand={rand_sr:4.1f}%) | "
            f"l1={final_l1:.2f} | plan_ms={plan_ms:.1f}ms",
            flush=True,
        )
    return {
        "arm": arm,
        "num_tasks_per_level": num_tasks,
        "seed": seed,
        "levels": results,
        "mean_success_rate": round(float(np.mean([v["success_rate"] for v in results.values()])), 2),
        "l3_push_success_rate": results["l3"]["success_rate"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_distill_v2_s0.pt"))
    p.add_argument("--out-proposal", type=Path, default=Path("models/multimodal/fiber_v10_causal_stage_grid9_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/v10_causal_stage_grid9_s0.json"))
    p.add_argument("--n-modes", type=int, default=12)
    p.add_argument("--push-horizon", type=int, default=4)
    p.add_argument("--num-samples", type=int, default=24000)
    p.add_argument("--train-steps", type=int, default=4500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    n_slots = int(ck.get("n_slots", 6))
    model = Grid9EntityFiberV2Cat(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
    model.load_state_dict(ck["state"], strict=True)
    model.eval().requires_grad_(False)
    base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    hb = hashlib.sha256()
    with a.ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            hb.update(ch)
    base_sha = hb.hexdigest()

    splits = _load_grid9_splits(a.grid9_data)
    dataset = mine_unsupervised_last_contact_dataset(
        model, splits, device, num_samples=a.num_samples, push_horizon=a.push_horizon, seed=a.seed
    )

    proposal = MultiModalPreContactStageProposal(
        grid_h=12, grid_w=12, patch_dim=192, act_dim=2, n_modes=a.n_modes, push_horizon=a.push_horizon,
        tau_bins=8, hidden_dim=256, hist_dim=192,
    ).to(device)
    train_meta = train_stage_proposal(proposal, dataset, device, steps=a.train_steps, seed=a.seed)

    a.out_proposal.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.detach().cpu() for k, v in proposal.state_dict().items()}, "base_sha256": base_sha, "meta": train_meta}, a.out_proposal)

    # Verify 100% frozen backbone immutability!
    max_diff = max(float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in base_snap.items())
    assert max_diff == 0.0, f"Frozen model drift: {max_diff}"

    arms = (
        "forward_direct_cat",
        "causal_factorized_direct",
        "reverse_stage_prior_only",
        "causal_stage_verified_direct",
        "causal_stage_fast_guard",
    )
    off_res, fresh_res = {}, {}
    for arm in arms:
        off_res[arm] = evaluate_causal_stage_arm(model, proposal, a.cleanjepa_root, device, arm=arm, num_tasks=50, seed=0)
        fresh_res[arm] = evaluate_causal_stage_arm(model, proposal, a.cleanjepa_root, device, arm=arm, num_tasks=100, seed=100)

    report = {
        "experiment": "omni_v10_causal_stage_grid9_ablation",
        "frozen_base_ckpt": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "n_modes": a.n_modes,
        "push_horizon": a.push_horizon,
        "proposal_train": train_meta,
        "official_300": off_res,
        "fresh_600": fresh_res,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== CAUSALSTAGE-JEPA GRID9 5-ARM ABLATION COMPLETE ({report['elapsed_sec']}s) ===", flush=True)
    for arm in arms:
        r3, r6 = off_res[arm], fresh_res[arm]
        print(
            f"  {arm:28s} | Off-300: Mean={r3['mean_success_rate']:6.2f}% (L3={r3['l3_push_success_rate']:5.1f}%) | "
            f"Fresh-600: Mean={r6['mean_success_rate']:6.2f}% (L3={r6['l3_push_success_rate']:5.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
