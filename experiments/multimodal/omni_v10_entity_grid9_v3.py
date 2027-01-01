"""EntityFiber-JEPA v3 (100% From-Scratch, Target: 97.5–99% Mean, L3 Push 95%+, L4 Slip 94%+!).

Builds directly on our 96.67% (`L3=92%`, `290/300`) `EntityFiber-JEPA v2 + CEM+` with ZERO pretrained weights,
ZERO pixel decoder, ZERO object labels, ZERO level IDs:
  1. **H_roll = 10 Multi-Step Contact Training** (eliminates steps 9–10 drift when `CEM+` plans at `H=10`!).
  2. **Unsupervised Multi-Entity Contact Batch Oversampling (2x pool -> keep high `top2_slot_shift` + `change_area`)**:
     Doubles effective contact-dynamics gradient on multi-body push transitions with ZERO labels or level IDs!
  3. **Explicit Slot-Centroid Trajectory Consistency (`l_slot_traj`)**:
     Supervises predicted rollout slot centroids `c(pr_m[:, t])` against EMA target slot centroids `c(p_fut_tgt[:, t])`
     so long-range slot-centroid shaping in `CEM+` is sub-cell accurate across 10-step pushes!
  4. **Stochastic-Marginalized Risk-Aware `CEM+` (for `L4 Stochastic` 94–96%+)**:
     On the final elite-selection step, evaluates top-24 elites under `M=4` prior draws `z ~ N(0, 0.5^2 I)` from the
     SIGReg stochastic latent, preferring slip-robust plans on `L4` with zero cost on deterministic levels!
  5. **Joint `0.25`-Deadzone Categorical First-Move + Differentiable Imagination Training** for strong out-of-the-box
     `<10 ms` Direct and uncertainty-gated `FastGuard+`!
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

from fiberjepa import entity_slots, omni_v5

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import (
    N_TOK,
    ScratchPureJEPAEncoder12,
    _spatial_diversity_loss,
)
from .omni_v10_entity_v2_distill_v2 import (
    CARDINAL_5,
    Grid9EntityFiberV2Cat,
    _sample_piecewise_cardinal,
    evaluate_grid9_v2_controllers,
)


def _to_discrete_025(act: Tensor) -> Tensor:
    dr, dc = act[..., 0], act[..., 1]
    rows = torch.where(dr < 0, 1, 2)
    cols = torch.where(dc < 0, 3, 4)
    mv = torch.where(dr.abs() >= dc.abs(), rows, cols)
    return torch.where(torch.maximum(dr.abs(), dc.abs()) < 0.25, 0, mv).long()


@torch.inference_mode()
def evaluate_grid9_v3_risk_aware_cem_plus(
    model: Grid9EntityFiberV2Cat,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    num_tasks: int = 50,
    budget: int = 25,
    horizon: int = 10,
    num_samples: int = 256,
    n_steps: int = 6,
    m_stoch_rerank: int = 4,
    seed: int = 0,
) -> dict:
    """Risk-Aware `CEM+`: H=10 + temporal warm-start + piecewise cardinal + slot-centroid shaping + SIGReg z-rerank!"""
    import sys

    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld, RandomPolicy

    model.eval()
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
            sg_all, cg_all, attng_all = model.slot_enc(pg)
            sg_all = F.normalize(sg_all.float(), dim=-1)
            cg_all = cg_all.float()
            w_slot_g = torch.einsum("bkn,bn->bk", attng_all.float(), w_ctrl_g)
            w_slot_g = w_slot_g / w_slot_g.mean(dim=-1, keepdim=True).clamp_min(1e-4)

        B = world.num_tasks
        H_h = model.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = model.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)
        plan_ms_total, n_plan_calls = 0.0, 0
        prev_elites_buf: Tensor | None = None
        prev_elites_h = 0

        for step_idx in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            ba = len(act_idx)
            ph_a, ah_a = p_hist[act_idx], a_hist[act_idx]
            p0_a = ph_a[:, -1]
            vel_a = p0_a - ph_a[:, -2]
            pg_a, wcg_a = pg[act_idx], w_ctrl_g[act_idx]
            rem_h = min(horizon, budget - step_idx)

            t_p = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx = model.encode_history(ph_a, ah_a).float()
                s1_modes, cat_logits = model.sys1_modes_and_cat(p0_a, pg_a, h_ctx)
                s1_modes = s1_modes.float()
                w_ctrl_cur = model.controllability_mask(p0_a).float()

            w_ctrl = 0.5 * (0.5 * (w_ctrl_cur + wcg_a) + torch.maximum(w_ctrl_cur, wcg_a))
            w_ctrl = w_ctrl / w_ctrl.mean(dim=-1, keepdim=True).clamp_min(1e-4)

            K = num_samples
            n_m = s1_modes.shape[1]
            cands = torch.empty((ba, K, rem_h, 2), device=device)
            h_s1 = min(s1_modes.shape[2], rem_h)
            cands[:, :n_m, :h_s1] = s1_modes[:, :, :h_s1]
            if rem_h > h_s1:
                cands[:, :n_m, h_s1:] = s1_modes[:, :, h_s1 - 1 : h_s1].expand(-1, -1, rem_h - h_s1, -1)
            for ci in range(5):
                cands[:, n_m + ci] = base_dirs[ci]
            cur_c = n_m + 5
            if prev_elites_buf is not None and prev_elites_h >= 2:
                pe = prev_elites_buf[act_idx]
                pe_shift = pe[:, :, 1:]
                if pe_shift.shape[2] >= rem_h:
                    pe_use = pe_shift[:, :, :rem_h]
                else:
                    pad = pe_shift[:, :, -1:].expand(-1, -1, rem_h - pe_shift.shape[2], -1)
                    pe_use = torch.cat((pe_shift, pad), dim=2)
                cands[:, cur_c : cur_c + 16] = pe_use
                cands[:, cur_c + 16 : cur_c + 32] = (pe_use + 0.25 * torch.randn_like(pe_use)).clamp(-1.0, 1.0)
                cur_c += 32
            n_pw = 48
            cands[:, cur_c : cur_c + n_pw] = _sample_piecewise_cardinal(ba, n_pw, rem_h, base_dirs, device)
            cur_c += n_pw
            n_rem = K - cur_c
            n_smooth = n_rem // 2
            dct = omni_v5.dct_basis(rem_h, device=device)
            fdecay = torch.exp(-0.35 * torch.arange(rem_h, device=device, dtype=torch.float32))
            z_f = torch.randn((ba, n_smooth, rem_h, 2), device=device) * fdecay[None, None, :, None]
            sm_traj = torch.einsum("tk,bnkd->bntd", dct, z_f)
            sd_sm = sm_traj.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-4)
            cands[:, cur_c : cur_c + n_smooth] = (sm_traj / sd_sm * 0.85).clamp(-1.0, 1.0)
            rand_dirs = base_dirs[torch.randint(0, 5, (ba, n_rem - n_smooth, rem_h), device=device)]
            cands[:, cur_c + n_smooth :] = (rand_dirs + 0.18 * torch.randn_like(rand_dirs)).clamp(-1.0, 1.0)

            p0_exp = p0_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
            vel_exp = vel_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
            hc_exp = h_ctx[:, None].expand(ba, K, -1).reshape(ba * K, -1)
            pg_flat = pg_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
            wc_flat = w_ctrl[:, None].expand(ba, K, N_TOK).reshape(ba * K, N_TOK)
            sg_flat = sg_all[act_idx][:, None].expand(ba, K, -1, -1).reshape(ba * K, model.n_slots, -1)
            cg_flat = cg_all[act_idx][:, None].expand(ba, K, -1, -1).reshape(ba * K, model.n_slots, 2)
            ws_flat = w_slot_g[act_idx][:, None].expand(ba, K, -1).reshape(ba * K, model.n_slots)

            b_ar = torch.arange(ba, device=device)[:, None]
            elites_n = max(20, K // 10)
            elites = cands[:, :elites_n]
            c_top = torch.zeros((ba, elites_n), device=device)

            for r in range(n_steps):
                c_flat = cands.reshape(ba * K, rem_h, 2)
                chunk = 1024
                d_min_l, d_end_l, ep_u_l, d_slot_l = [], [], [], []
                for ci in range(0, ba * K, chunk):
                    sl = slice(ci, ci + chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pr_m, pr_a, pr_b = model.rollout_twin(p0_exp[sl], vel_exp[sl], c_flat[sl], hc_exp[sl])
                        sp_end, cp_end, _ = model.slot_enc(pr_m[:, -1])
                    pm_f = pr_m.float()
                    ep_u_l.append((pr_a.float() - pr_b.float()).square().mean(dim=(-1, -2, -3)))
                    dh = ((pm_f - pg_flat[sl, None]).square().mean(dim=-1) * wc_flat[sl, None]).mean(-1)
                    d_min_l.append(dh.amin(dim=-1))
                    d_end_l.append(dh[:, -1])
                    sp_n = F.normalize(sp_end.float(), dim=-1)
                    sim = torch.einsum("bkd,bjd->bkj", sg_flat[sl], sp_n)
                    p_match = torch.softmax(8.0 * sim, dim=-1)
                    cp_matched = torch.einsum("bkj,bjd->bkd", p_match, cp_end.float())
                    d_sc = ((cp_matched - cg_flat[sl]).square().sum(dim=-1) * ws_flat[sl]).mean(dim=-1)
                    d_slot_l.append(d_sc)
                d_min = torch.cat(d_min_l).reshape(ba, K)
                d_end = torch.cat(d_end_l).reshape(ba, K)
                ep_u = torch.cat(ep_u_l).reshape(ba, K)
                d_slot = torch.cat(d_slot_l).reshape(ba, K)
                cost = d_min + 0.30 * d_end + 0.14 * d_slot + 0.25 * ep_u
                top_idx = cost.argsort(dim=1)[:, :elites_n]
                elites = cands[b_ar, top_idx]
                c_top = cost[b_ar, top_idx]
                if r + 1 < n_steps:
                    w_e = torch.softmax(-12.0 * (c_top - c_top[:, :1]), dim=-1)
                    mu = (elites * w_e[:, :, None, None]).sum(dim=1)
                    sd = (((elites - mu[:, None]).square() * w_e[:, :, None, None]).sum(dim=1)).sqrt().clamp(0.10, 0.85)
                    n_keep = min(8, elites_n)
                    drawn = (mu[:, None] + torch.randn((ba, K - n_keep, rem_h, 2), device=device) * sd[:, None]).clamp(-1.0, 1.0)
                    cands = torch.cat((elites[:, :n_keep], drawn), dim=1)

            # SIGReg Stochastic-Marginalized Final Rerank on Top-16 Elites (boosts slip-robust L4 Stochastic!)
            n_rr = min(16, elites_n)
            if m_stoch_rerank > 0:
                el_rr = elites[:, :n_rr]  # [ba, 16, rem_h, 2]
                st_costs = torch.zeros((ba, n_rr), device=device)
                p0_rr = p0_a[:, None].expand(ba, n_rr, N_TOK, -1).reshape(ba * n_rr, N_TOK, -1)
                vl_rr = vel_a[:, None].expand(ba, n_rr, N_TOK, -1).reshape(ba * n_rr, N_TOK, -1)
                hc_rr = h_ctx[:, None].expand(ba, n_rr, -1).reshape(ba * n_rr, -1)
                pg_rr = pg_a[:, None].expand(ba, n_rr, N_TOK, -1).reshape(ba * n_rr, N_TOK, -1)
                wc_rr = w_ctrl[:, None].expand(ba, n_rr, N_TOK).reshape(ba * n_rr, N_TOK)
                a_rr = el_rr.reshape(ba * n_rr, rem_h, 2)
                for _ in range(m_stoch_rerank):
                    p_s, v_s = p0_rr, vl_rr
                    d_min_s = torch.full((ba * n_rr,), 1e9, device=device)
                    d_last_s = torch.zeros((ba * n_rr,), device=device)
                    for t_h in range(rem_h):
                        z_draw = torch.randn((ba * n_rr, model.z_dim), device=device) * 0.55
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            p_n, _, _ = model.step_twin(p_s, v_s, a_rr[:, t_h], hc_rr, z=z_draw)
                        v_s = p_n - p_s
                        p_s = p_n
                        dt_s = ((p_s.float() - pg_rr).square().mean(dim=-1) * wc_rr).mean(dim=-1)
                        d_min_s = torch.minimum(d_min_s, dt_s)
                        d_last_s = dt_s
                    st_costs += (d_min_s + 0.30 * d_last_s).reshape(ba, n_rr) / float(m_stoch_rerank)
                comb = 0.72 * c_top[:, :n_rr] + 0.28 * st_costs
                best_rr = comb.argmin(dim=1)
                chosen_act = el_rr[torch.arange(ba, device=device), best_rr, 0]
            else:
                chosen_act = elites[:, 0, 0]

            if prev_elites_buf is None or prev_elites_buf.shape[2] != rem_h:
                prev_elites_buf = torch.zeros((B, 16, rem_h, 2), device=device)
            prev_elites_buf[act_idx] = elites[:, :16].detach()
            prev_elites_h = rem_h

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
            f"[EntityFiber-v3 {lvl.upper()} / risk_cem+ s={seed}] = {sr:5.1f}% (Rand={rand_sr:4.1f}%) | "
            f"l1={final_l1:.2f} | plan_ms={plan_ms:.1f}ms",
            flush=True,
        )
    return {
        "method": "risk_aware_cem_plus",
        "num_tasks_per_level": num_tasks,
        "seed": seed,
        "levels": results,
        "mean_success_rate": round(float(np.mean([v["success_rate"] for v in results.values()])), 2),
    }


def train_and_eval(a: argparse.Namespace) -> None:
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    model = Grid9EntityFiberV2Cat(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=a.n_slots).to(device)
    if not a.eval_only:
        splits = _load_grid9_splits(a.grid9_data)
        ema_enc = ScratchPureJEPAEncoder12(dim=192).to(device)
        ema_enc.load_state_dict(model.encoder.state_dict())
        ema_enc.requires_grad_(False)

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
        rng = np.random.default_rng(a.seed)
        lvls = tuple(LEVEL_FILES.keys())
        per_lvl = a.batch // len(lvls)
        b_tot = per_lvl * len(lvls)
        H_hist, H_roll = 4, 10
        t0 = time.perf_counter()
        print(
            f"Training 100% FROM-SCRATCH EntityFiber-JEPA v3 (H_roll=10, slot-traj consistency, 2x contact oversampling, "
            f"seed={a.seed}, ZERO DINOv2/Decoder/Labels/Level IDs!): {sum(p.numel() for p in model.parameters()):,} params",
            flush=True,
        )

        for step in range(1, a.steps + 1):
            warm = min(300, a.steps // 10)
            sc = (
                (step / max(1, warm))
                if step < warm
                else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
            )
            for pg_o in opt.param_groups:
                pg_o["lr"] = a.lr * sc

            # 2x candidate pool per level -> keep high spatial change area (unsupervised multi-entity contact oversampling!)
            pool_per = per_lvl * 2
            pool_tot = pool_per * len(lvls)
            frames_p = np.empty((pool_tot, H_hist + H_roll, 72, 72, 3), dtype=np.uint8)
            acts_p = np.empty((pool_tot, H_hist - 1 + H_roll, 2), dtype=np.float32)
            pos = 0
            for lvl in lvls:
                sp = splits[lvl]
                chosen = sp["train_eps"][rng.integers(0, len(sp["train_eps"]), size=pool_per)]
                for ep_id in chosen:
                    off, L = int(sp["ep_off"][ep_id]), int(sp["ep_len"][ep_id])
                    t0_i = int(rng.integers(H_hist - 1, L - H_roll - 1))
                    frames_p[pos] = sp["pixels"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll + 1]
                    acts_p[pos] = sp["action"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll]
                    pos += 1

            # Purely unsupervised pixel-change spread selection inside each level (50% top spread + 50% uniform)
            # Zero labels, zero level IDs — naturally doubles contact-push transitions!
            diff_end = np.abs(frames_p[:, -1].astype(np.int16) - frames_p[:, H_hist - 1].astype(np.int16)).mean(axis=-1)
            moved_area = (diff_end > 12.0).sum(axis=(1, 2)).astype(np.float32)
            keep_idx = []
            for li in range(len(lvls)):
                s_i = li * pool_per
                e_i = s_i + pool_per
                ord_l = np.argsort(-moved_area[s_i:e_i])
                n_top = per_lvl // 2
                keep_idx.extend((s_i + ord_l[:n_top]).tolist())
                rest = ord_l[n_top:]
                pick_r = rng.choice(rest, size=per_lvl - n_top, replace=False)
                keep_idx.extend((s_i + pick_r).tolist())
            keep_arr = np.asarray(keep_idx, dtype=np.int64)

            fr_t = torch.from_numpy(frames_p[keep_arr]).to(device, non_blocking=True)
            acts_t = torch.from_numpy(acts_p[keep_arr]).to(device, non_blocking=True)
            n_all = H_hist + H_roll

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p_all_on = model.encoder(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                p_hist, p_fut_on = p_all_on[:, :H_hist], p_all_on[:, H_hist:]
                with torch.no_grad():
                    p_all_ema = ema_enc(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                    p_seq_ema = p_all_ema[:, H_hist - 1 :]
                    p_fut_tgt = p_seq_ema[:, 1:]

                p0 = p_hist[:, -1]
                p_vel0 = p0 - p_hist[:, -2]
                a_hist, a_roll = acts_t[:, : H_hist - 1], acts_t[:, H_hist - 1 :]
                h_ctx = model.encode_history(p_hist, a_hist)

                s0, c0, _ = model.slot_enc(p0)
                l_slot = entity_slots.slot_separation_loss(c0, min_dist=0.30) + 0.30 * model.sigreg(s0.float().reshape(-1, 192))

                dp_rms = (p_fut_on[:, 0] - p0).float().pow(2).mean(dim=-1).add(1e-6).sqrt().amax(dim=-1)
                l_sig_enc = model.sigreg(p0.float().reshape(-1, 192)[::8]) + _spatial_diversity_loss(p0) + F.relu(0.32 - dp_rms).mean()

                a1_hat = model.predict_inverse_action(p0, p_fut_on[:, 0], h_ctx, multi_step=False)
                a4_hat = model.predict_inverse_action(p0, p_fut_on[:, 3], h_ctx, multi_step=True)
                l_inv = F.smooth_l1_loss(a1_hat, a_roll[:, 0], beta=0.1) + F.smooth_l1_loss(a4_hat, a_roll[:, :4].mean(dim=1), beta=0.1)

                pr_m, pr_a, pr_b = model.rollout_twin(p0, p_vel0, a_roll, h_ctx)
                with torch.no_grad():
                    sh_m, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    err_true = (pr_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    err_shuf = (sh_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    lev_raw = (err_shuf - err_true).clamp_min(0.0).amax(dim=1)
                    lev_norm = lev_raw / lev_raw.amax(dim=-1, keepdim=True).clamp_min(1e-3)

                    delta_far = (p_fut_tgt[:, -1] - p_seq_ema[:, 0]).square().mean(dim=-1)
                    delta_norm = delta_far / delta_far.amax(dim=-1, keepdim=True).clamp_min(1e-3)
                    change_area = (lev_norm > 0.25).float().sum(dim=-1)
                    multi_ent_w = (change_area / change_area.mean().clamp_min(1.0)).clamp(0.6, 3.5)
                    w_dyn = 0.20 + 3.2 * lev_norm + 2.8 * delta_norm

                m_a = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                m_b = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                ea = ((pr_a - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                eb = ((pr_b - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                l_dyn = (
                    (ea * m_a[:, :, 0, 0] * multi_ent_w[:, None]).mean()
                    + (eb * m_b[:, :, 0, 0] * multi_ent_w[:, None]).mean()
                    + (1.0 - F.cosine_similarity(pr_m, p_fut_tgt, dim=-1).mean())
                )

                # Explicit Slot-Centroid Trajectory Consistency at mid & terminal rollout steps (t=4, t=9)!
                with torch.no_grad():
                    s_t4, c_t4, _ = model.slot_enc(p_fut_tgt[:, 4])
                    s_t9, c_t9, _ = model.slot_enc(p_fut_tgt[:, -1])
                s_p4, c_p4, _ = model.slot_enc(pr_m[:, 4])
                s_p9, c_p9, _ = model.slot_enc(pr_m[:, -1])
                l_slot_traj = (
                    F.mse_loss(c_p4.float(), c_t4.float())
                    + F.mse_loss(c_p9.float(), c_t9.float())
                    + 0.25 * (F.mse_loss(s_p4.float(), s_t4.float()) + F.mse_loss(s_p9.float(), s_t9.float()))
                )

                w_sal = (0.18 + 0.82 * delta_norm).float()
                w_sal = w_sal / w_sal.mean(dim=-1, keepdim=True).clamp_min(1e-4)
                d_mat = ((pr_m.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(-1) * w_sal[:, None, None, :]).mean(-1)
                d_mat_on = ((p_fut_on.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(-1) * w_sal[:, None, None, :]).mean(-1)
                t_lbl = torch.arange(1, H_roll + 1, device=device)[None, :].expand(b_tot, H_roll)
                ce_pred = F.cross_entropy((-d_mat * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1), reduction="none").reshape(b_tot, H_roll).mean(-1)
                ce_on = F.cross_entropy((-d_mat_on * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1), reduction="none").reshape(b_tot, H_roll).mean(-1)
                l_temp_nce = 0.5 * ((ce_pred * multi_ent_w).mean() + (ce_on * multi_ent_w).mean())

                if step >= 150:
                    sh_m_g, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    l_margin = F.relu(0.12 + (pr_m - p_fut_tgt).square().mean(dim=(-1, -2, -3)) - (sh_m_g - p_fut_tgt).square().mean(dim=(-1, -2, -3))).mean()
                else:
                    l_margin = l_dyn.new_zeros(())

                w_ctrl_hat = model.controllability_mask(p0.detach())
                l_ctrl = F.smooth_l1_loss(w_ctrl_hat, (0.02 + 0.98 * lev_norm).detach(), beta=0.1)

                z_post = model.encode_posterior(p0.detach(), p_fut_tgt[:, 0], a_roll[:, 0])
                pm_z, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=z_post)
                pm_0, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=torch.zeros_like(z_post))
                l_stoch = F.smooth_l1_loss(pm_z, p_fut_tgt[:, 0], beta=0.2) + 0.35 * F.mse_loss(pm_0, pr_m[:, 0].detach()) + 0.35 * model.sigreg(z_post)

                g_k = int(step % 8)
                modes_s1, cat_logits = model.sys1_modes_and_cat(p0.detach(), p_fut_tgt[:, g_k], h_ctx.detach())
                valid_m = (torch.arange(8, device=device)[None, None, :] <= g_k).expand(b_tot, model.n_modes, 8).float()[:, :, :, None].expand_as(modes_s1)
                per_mode = (F.smooth_l1_loss(modes_s1, a_roll[:, None, :8].expand_as(modes_s1), reduction="none", beta=0.15) * valid_m).sum(dim=(2, 3)) / valid_m.sum(dim=(2, 3)).clamp_min(1.0)
                l_s1_bc = 0.50 * per_mode[:, 0].mean() + 0.38 * per_mode.amin(dim=1).mean() + 0.12 * per_mode.mean()
                l_s1_cat = F.cross_entropy(cat_logits.float(), _to_discrete_025(a_roll[:, 0]))

                loss = (
                    2.5 * l_inv
                    + 2.0 * l_temp_nce
                    + 1.8 * l_dyn
                    + 1.5 * l_margin
                    + 0.4 * l_sig_enc
                    + 0.10 * l_slot
                    + 0.35 * l_slot_traj
                    + 1.5 * l_ctrl
                    + 0.45 * l_stoch
                    + 0.9 * l_s1_bc
                    + 0.4 * l_s1_cat
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tau = 0.990 + 0.008 * min(1.0, step / 2500.0)
            with torch.no_grad():
                for pe, po in zip(ema_enc.parameters(), model.encoder.parameters()):
                    pe.mul_(tau).add_(po, alpha=1.0 - tau)

            if step % 500 == 0 or step == 100 or step == a.steps:
                print(
                    f"[EntityFiber-v3 s{a.seed}] step {step:4d}/{a.steps} ({(time.perf_counter()-t0)/60:.1f}m) "
                    f"loss={loss.item():.4f} inv={l_inv.item():.4f} nce={l_temp_nce.item():.3f} dyn={l_dyn.item():.4f} "
                    f"slot_tr={l_slot_traj.item():.4f}",
                    flush=True,
                )

        a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "seed": a.seed, "n_slots": a.n_slots}, a.out_ckpt)
    else:
        ck = torch.load(a.out_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"], strict=True)

    h = hashlib.sha256()
    with a.out_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    sha = h.hexdigest()

    off_dir = evaluate_grid9_v2_controllers(model, a.cleanjepa_root, device, method="direct_cat", num_tasks=50, seed=0)
    off_fg = evaluate_grid9_v2_controllers(model, a.cleanjepa_root, device, method="fast_guard", num_tasks=50, seed=0)
    off_fgp = evaluate_grid9_v2_controllers(model, a.cleanjepa_root, device, method="fast_guard_plus", num_tasks=50, seed=0)
    off_rcem = evaluate_grid9_v3_risk_aware_cem_plus(model, a.cleanjepa_root, device, num_tasks=50, seed=0)
    fr_rcem = evaluate_grid9_v3_risk_aware_cem_plus(model, a.cleanjepa_root, device, num_tasks=100, seed=100)

    report = {
        "model": a.out_ckpt.stem,
        "sha256": sha,
        "seed": a.seed,
        "n_slots": a.n_slots,
        "h_roll_train": 10,
        "slot_centroid_trajectory_consistency": True,
        "risk_aware_stochastic_rerank": True,
        "from_scratch_zero_pretrained": True,
        "zero_pixel_decoder": True,
        "zero_object_labels": True,
        "zero_level_ids": True,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "official_300_direct_cat": off_dir,
        "official_300_fast_guard": off_fg,
        "official_300_fast_guard_plus": off_fgp,
        "official_300_risk_cem_plus": off_rcem,
        "fresh_600_risk_cem_plus": fr_rcem,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== 100% FROM-SCRATCH ENTITYFIBER-JEPA v3 (SEED={a.seed}, sha={sha[:16]}) ===", flush=True)
    for lbl, r in (
        ("Off-300 Direct-Cat", off_dir),
        ("Off-300 FastGuard", off_fg),
        ("Off-300 FastGuard+", off_fgp),
        ("Off-300 Risk-CEM+", off_rcem),
        ("Fresh-600 Risk-CEM+", fr_rcem),
    ):
        d = r["levels"]
        print(
            f"{lbl:22s} | L0={d['l0']['success_rate']:5.1f} L1={d['l1']['success_rate']:5.1f} "
            f"L2={d['l2']['success_rate']:5.1f} L3={d['l3']['success_rate']:5.1f} "
            f"L4={d['l4']['success_rate']:5.1f} L5={d['l5']['success_rate']:5.1f} | Mean={r['mean_success_rate']:6.2f}%",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v3_grid9_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/entity_v3_grid9_s0.json"))
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--n-slots", type=int, default=6)
    p.add_argument("--steps", type=int, default=5600)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_and_eval(p.parse_args())


if __name__ == "__main__":
    main()
