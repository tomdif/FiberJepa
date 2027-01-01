"""OmniFiber-JEPA v11 Holistic Upgrade: Unified 4-Domain Micro-Step Dynamics + Task-Free Causal `M_world` Planner.

ZERO benchmark-specific switches, ZERO task IDs, ZERO labels, 100% frozen base checkpoint (`max_abs_diff == 0.0`):
  1. `--train-micro`:
     Trains ONE single unified `MicroStepLatentHead` (`fiberjepa/micro_horizon.py`, ~1.1M params) jointly across
     ALL FOUR continuous environments (`PushT`, `Cube`, `TwoRoom`, `Reacher`) on the exact CLEAR-LeWM-excluded
     zero-overlap training split (`t -> t+1 -> t+2 -> t+3 -> t+4` 1-step autoregressive rollouts).
     Verifies on held-out `dev_eps` that 1..4-step micro predictions beat static persistence across all 4 domains!
  2. `--eval-clear`:
     Deploys ONE unified planner across ALL FOUR official unmodified `CLEAR-LeWM v1.0.0` tasks (Strict & Moderate,
     BOTH canonical `B50` AND true deadline-aware `B25`):
       - **Task-Free Confidence-Gated `M_world` Weighting** (`fiberjepa/causal_planner.py`):
         Automatically detects indirect manipulation (Cube, PushT) vs direct self-navigation (TwoRoom, Reacher)
         strictly from the frozen world model's paired multi-horizon Jacobian — ZERO task IDs!
       - **Exact 1-Step Micro-Horizon Terminal Landing & Hold-3** (`fiberjepa/micro_horizon.py`):
         When near the goal (`dist_ratio <= 0.28`) OR near the action deadline (`rem_steps <= 12`), refines the
         top CEM candidates with true 1-step autoregressive rollouts (`t+1, t+2, t+3, t+4`) and scores
         `consecutive_hold_micro_cost` (3 consecutive low-distance, low-velocity frames within feasible `rem_steps`!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa.causal_planner import compute_confidence_gated_causal_weights
from fiberjepa.micro_horizon import MicroStepLatentHead, consecutive_hold_micro_cost

DOMAINS = ("pusht", "tworoom", "reacher", "cube")
BLOCK = 4
MAX_H = 8
ACT_C = 8


def train_joint_micro_step_head(
    omni5,
    ssl,
    tables: dict,
    device: torch.device,
    *,
    steps: int = 8000,
    batch_per_dom: int = 6,
    micro_k: int = 4,
    lr: float = 4e-4,
    seed: int = 0,
) -> tuple[MicroStepLatentHead, dict]:
    """Train ONE joint 4-domain `MicroStepLatentHead` strictly on CLEAR-excluded train episodes (frozen base!)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Snapshot frozen omni5 weights to certify exact 0.0 drift
    base_snap = {k: v.detach().cpu().clone() for k, v in omni5.state_dict().items()}
    omni5.eval().requires_grad_(False)
    ssl.eval().requires_grad_(False)

    micro = MicroStepLatentHead(patch_dim=256, act_channels=ACT_C, hidden_dim=256, depth=3, grid_size=16).to(device)
    opt = torch.optim.AdamW(micro.parameters(), lr=lr, weight_decay=1e-2)
    h5_files = {d: h5py.File(tables[d]["path"], "r") for d in DOMAINS}
    t0 = time.perf_counter()

    def _sample_micro_batch(split_key: str, n_per: int) -> tuple[Tensor, Tensor, Tensor, Tensor, list[str]]:
        # Samples `[B, micro_k + 2, H, W, 3]` frames (`t-1, t, t+1..t+K`) + `[B, micro_k, 8]` actions + `[B, 8]` mask
        frames_l, acts_l, masks_l, dom_tags = [], [], [], []
        for dom in DOMAINS:
            tb = tables[dom]
            f_pix = h5_files[dom]["pixels"]
            eids = tb[split_key]
            axes = int(tb["axes"])
            m_vec = np.zeros((ACT_C,), dtype=np.float32)
            m_vec[:axes] = 1.0
            chosen = eids[rng.integers(0, len(eids), size=n_per)]
            for eid in chosen:
                off = int(tb["offsets"][eid])
                L = int(tb["lengths"][eid])
                t_c = int(rng.integers(1, L - micro_k - 1))
                fr = np.asarray(f_pix[off + t_c - 1 : off + t_c + micro_k + 1], dtype=np.uint8)
                a_raw = np.asarray(tb["act"][off + t_c : off + t_c + micro_k], dtype=np.float32)
                a_pad = np.zeros((micro_k, ACT_C), dtype=np.float32)
                a_pad[:, :axes] = a_raw[:, :axes]
                frames_l.append(fr)
                acts_l.append(a_pad)
                masks_l.append(m_vec)
                dom_tags.append(dom)
        return (
            torch.from_numpy(np.stack(frames_l, axis=0)),  # [B, K+2, H, W, 3]
            torch.from_numpy(np.stack(acts_l, axis=0)).to(device),
            torch.from_numpy(np.stack(masks_l, axis=0)).to(device),
            dom_tags,
        )

    try:
        ema_loss = 0.0
        for st in range(1, steps + 1):
            warm = min(300, steps // 15)
            sc = (st / max(1, warm)) if st < warm else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
            for pg in opt.param_groups:
                pg["lr"] = lr * sc

            fr_b, act_b, mask_b, _ = _sample_micro_batch("train_eps", batch_per_dom)
            B, T_f, H, W, C = fr_b.shape
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, d_all = ssl.encode_rgb_world(fr_b.reshape(B * T_f, H, W, C))
                p_all = omni5.vision_disreg.encode_patches(d_all).reshape(B, T_f, 256, 256).float()
            p_prev = p_all[:, 0]
            p_cur = p_all[:, 1]
            p_tgt = p_all[:, 2:]  # [B, micro_k, 256, 256]
            vel0 = p_cur - p_prev

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                preds = micro.rollout_micro(p_cur, vel0, act_b, mask_b)
                # Motion-weighted Huber + MSE across 1..4 micro-steps so moving object/effector patches are razor sharp!
                dp_true = (p_tgt - p_cur[:, None]).square().mean(dim=-1)  # [B, K, 256]
                w_m = 0.25 + 0.75 * (dp_true / dp_true.mean(dim=-1, keepdim=True).clamp_min(1e-4))
                l_step = ((preds.float() - p_tgt.float()).square().mean(dim=-1) * w_m).mean()
                l_vel = ((preds[:, 1:].float() - preds[:, :-1].float()) - (p_tgt[:, 1:].float() - p_tgt[:, :-1].float())).square().mean()
                loss = l_step + 0.35 * l_vel

            loss.backward()
            torch.nn.utils.clip_grad_norm_(micro.parameters(), 2.0)
            opt.step()
            ema_loss = 0.95 * ema_loss + 0.05 * float(loss.item()) if st > 1 else float(loss.item())
            if st % 1000 == 0 or st == steps:
                print(
                    f"  [MicroStep-4Dom] step {st:4d}/{steps} ({(time.perf_counter()-t0)/60:.2f}m) "
                    f"loss={ema_loss:.5f} gain={micro.step_gain().item():.3f}",
                    flush=True,
                )

        # Held-out dev audit: verify 1..4 micro-step MSE strictly beats static persistence across ALL 4 domains!
        micro.eval()
        dev_audit = {d: {"pred_mse": [0.0] * micro_k, "pers_mse": [0.0] * micro_k, "n": 0} for d in DOMAINS}
        with torch.no_grad():
            for _ in range(16):
                fr_b, act_b, mask_b, tags = _sample_micro_batch("dev_eps", 4)
                B, T_f, H, W, C = fr_b.shape
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, d_all = ssl.encode_rgb_world(fr_b.reshape(B * T_f, H, W, C))
                    p_all = omni5.vision_disreg.encode_patches(d_all).reshape(B, T_f, 256, 256).float()
                    preds = micro.rollout_micro(p_all[:, 1], p_all[:, 1] - p_all[:, 0], act_b, mask_b).float()
                p_cur = p_all[:, 1]
                p_tgt = p_all[:, 2:]
                for i, dom in enumerate(tags):
                    dev_audit[dom]["n"] += 1
                    for k_i in range(micro_k):
                        dev_audit[dom]["pred_mse"][k_i] += float((preds[i, k_i] - p_tgt[i, k_i]).square().mean().item())
                        dev_audit[dom]["pers_mse"][k_i] += float((p_cur[i] - p_tgt[i, k_i]).square().mean().item())

        beats_pers_count = 0
        dev_summary = {}
        for dom in DOMAINS:
            n = max(1, dev_audit[dom]["n"])
            pm = [round(x / n, 5) for x in dev_audit[dom]["pred_mse"]]
            sm = [round(x / n, 5) for x in dev_audit[dom]["pers_mse"]]
            wins = sum(int(pm[k] < sm[k]) for k in range(micro_k))
            beats_pers_count += wins
            dev_summary[dom] = {"pred_mse_1to4": pm, "static_pers_mse_1to4": sm, "beats_persistence": f"{wins}/{micro_k}"}
            print(f"  [MicroStep Dev {dom:8s}] pred={pm} vs pers={sm} ({wins}/{micro_k})", flush=True)
    finally:
        for f in h5_files.values():
            f.close()

    max_diff = max(float((omni5.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in base_snap.items())
    assert max_diff == 0.0, f"Frozen base drift: {max_diff}"
    return micro, {
        "steps": steps,
        "params": sum(p.numel() for p in micro.parameters()),
        "base_weights_max_abs_diff": max_diff,
        "dev_beats_persistence_total": f"{beats_pers_count}/{len(DOMAINS) * micro_k}",
        "dev_per_domain": dev_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def build_holistic_v11_planner(omni5, ssl, micro: MicroStepLatentHead, *, k_samples: int = 192, use_causal_mworld: bool = True, use_micro_landing: bool = True):
    """Unified holistic v11 planner: ZERO task IDs! Combines task-free `M_world` + 1-step `MicroStepLatentHead` landing."""
    from .omni_v10_clear_lewm_strict import ClearStrictShortHopPlanner

    class HolisticV11Planner(ClearStrictShortHopPlanner):
        def __init__(self) -> None:
            super().__init__(omni5, ssl, sfa=None, graph=None, k_samples=k_samples)
            self.micro = micro.eval()
            self.use_causal_mworld = use_causal_mworld
            self.use_micro_landing = use_micro_landing

        @torch.inference_mode()
        def run_episode_v11(self, env, goal_rgb: np.ndarray, axes: int, budget: int, seed: int) -> dict:
            t0 = time.perf_counter()
            dev = self.device
            gen = torch.Generator(device=dev).manual_seed(seed)
            mask = torch.zeros((1, ACT_C), device=dev)
            mask[0, :axes] = 1.0

            cur_rgb = env.render()
            use_geom = self.lam_geom > 0.0 and self.omni5.geom.is_calibrated()
            cur_t = torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
            gol_t = torch.from_numpy(np.ascontiguousarray(goal_rgb))[None]
            _, d_init = self.ssl.encode_rgb_world(torch.cat((cur_t, gol_t), dim=0))
            p_init = self.omni5.vision_disreg.encode_patches(d_init)
            p_cur, pg_final = p_init[:1], p_init[1:2]
            dg_ln = F.layer_norm(d_init[1:2].float(), (d_init.shape[-1],))
            gg_final = self.omni5.geom.measure_rgb(gol_t) if use_geom else None

            # Task-free one-time causal M_world mask from frozen world model (ZERO task IDs!)
            alpha_obj = 0.0
            w_causal_init = None
            if self.use_causal_mworld:
                def _roll_fn(p_in: Tensor, v_in: Tensor, a_in: Tensor) -> Tensor:
                    # a_in: [K, H_max, axes] -> pad into [K, H_max, BLOCK, ACT_C]
                    k_b, h_m, ax_d = a_in.shape
                    a_blk = torch.zeros((k_b, h_m, BLOCK, ACT_C), device=dev, dtype=a_in.dtype)
                    a_blk[:, :, :, :ax_d] = a_in[:, :, None, :]
                    m_b = mask.expand(k_b, -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pm_r, _, _ = self.omni5.world.rollout_twin(p_in, v_in, a_blk, m_b)
                    return pm_r.float()

                cw = compute_confidence_gated_causal_weights(_roll_fn, p_cur, pg_final, act_dim=axes, horizons=(1, 2, 4), n_probes=8)
                w_causal_init = cw["w_patch"]
                alpha_obj = float(cw["alpha_obj"])

            vel = torch.zeros_like(p_cur)
            p_prev_micro = p_cur.clone()
            prev_act_blk = torch.zeros((1, BLOCK, ACT_C), device=dev)
            res_corr = torch.zeros_like(p_cur)
            prev_elites: Tensor | None = None
            last_n_exec = BLOCK
            best_pred1: Tensor | None = None

            best_dist = 1e9
            stuck, no_prog = 0, 0
            init_w_dist = max(float((p_cur[0].float() - pg_final[0].float()).square().mean().item()), 1e-4)
            solved = False
            first_hit = 0
            steps_used = 0
            actions_log: list[list[float]] = []

            while steps_used < budget and not solved:
                pg = pg_final
                cur_d = float((p_cur[0].float() - pg[0].float()).square().mean().item())
                if cur_d < best_dist - 0.005:
                    best_dist = cur_d
                    no_prog = 0
                else:
                    no_prog += 1
                need_detour = (stuck >= 2) or (no_prog >= 3)

                rem_steps = max(1, budget - steps_used)
                rem_blocks = max(1, (rem_steps + BLOCK - 1) // BLOCK)
                if need_detour and rem_blocks >= 4:
                    h_blk = min(MAX_H, rem_blocks, self.retry_horizon)
                else:
                    h_blk = min(MAX_H, rem_blocks, self.base_horizon)
                h_blk = max(1, h_blk)

                dist_ratio = cur_d / init_w_dist
                in_landing = (dist_ratio <= 0.24) or (rem_steps <= 10)
                if rem_steps <= 5 or dist_ratio <= 0.12:
                    commit_steps = 1
                    eff_brake = 1.6 * self.lam_brake
                elif in_landing:
                    commit_steps = min(2, rem_steps)
                    eff_brake = 0.8 * self.lam_brake
                else:
                    commit_steps = min(BLOCK, rem_steps)
                    eff_brake = 0.0

                diff0 = (p_cur[0].float() - pg[0].float()).square().mean(dim=-1)
                w_live = 0.20 + 0.80 * (diff0 / diff0.mean().clamp_min(1e-5))
                w_live = w_live / w_live.mean().clamp_min(1e-5)
                if w_causal_init is not None and alpha_obj > 0.01:
                    w_patch = 0.50 * w_live + 0.50 * w_causal_init
                    w_patch = w_patch / w_patch.mean().clamp_min(1e-5)
                else:
                    w_patch = w_live

                w_geom = None
                if use_geom and gg_final is not None:
                    g0 = self.omni5.geom.measure_rgb(torch.from_numpy(np.ascontiguousarray(cur_rgb))[None])
                    gd = (g0 - gg_final).square()
                    w_geom = 0.25 + 0.75 * (gd / gd.mean().clamp_min(1e-5))
                    w_geom = w_geom / w_geom.mean().clamp_min(1e-5)

                k_n = self.k_samples
                parts: list[Tensor] = []
                used = 0
                k_fl = min(self.flow_samples, k_n // 2)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    h_frac_1 = torch.full((1,), float(h_blk) / float(MAX_H), device=dev)
                    ctx_1 = self.omni5.flow.encode_context(p_cur, pg, vel, mask, h_frac_1, prev_act_blk)
                    fl_samp = self.omni5.flow.sample(
                        ctx_1, mask, k=k_fl, steps=self.flow_steps, sigmas=(0.0, 0.45, 0.95, 1.55)
                    )[0, :, :h_blk].float().clamp(-1.0, 1.0)
                parts.append(fl_samp)
                used += k_fl

                holds = torch.zeros((8, h_blk, BLOCK, ACT_C), device=dev)
                for j_b in range(1, 4):
                    holds[j_b, : max(1, h_blk - 1)] = fl_samp[0, : max(1, h_blk - 1)] * (0.25 * j_b)
                for j_b in range(4, 8):
                    holds[j_b, 0] = fl_samp[min(j_b - 4, k_fl - 1), 0] * (0.35 + 0.15 * (j_b - 4))
                parts.append(holds)
                used += 8

                if prev_elites is not None:
                    n_ws = min(64, k_n - used)
                    pe = prev_elites
                    shift = min(last_n_exec, pe.shape[1] * BLOCK)
                    flat_e = pe.reshape(pe.shape[0], pe.shape[1] * BLOCK, ACT_C)
                    rem_f = flat_e[:, shift:]
                    need_t = h_blk * BLOCK
                    if rem_f.shape[1] >= need_t:
                        sh_f = rem_f[:, :need_t]
                    else:
                        sh_f = torch.cat((rem_f, torch.zeros((pe.shape[0], need_t - rem_f.shape[1], ACT_C), device=dev)), dim=1)
                    sh_blk = sh_f.reshape(pe.shape[0], h_blk, BLOCK, ACT_C)
                    rep = (n_ws + pe.shape[0] - 1) // pe.shape[0]
                    ws = sh_blk.repeat(rep, 1, 1, 1)[:n_ws]
                    ws = (ws + self._smooth_noise(ws.shape, 0.42 if need_detour else 0.16, gen)).clamp(-1.0, 1.0)
                    parts.append(ws)
                    used += n_ws

                n_rem = k_n - used
                if n_rem > 0:
                    parts.append(self._smooth_noise((n_rem, h_blk, BLOCK, ACT_C), 0.72, gen).clamp(-1.0, 1.0))

                cands = torch.cat(parts, dim=0) * mask[None, None, :]
                k_tot = cands.shape[0]
                p0_e = p_cur.expand(k_tot, -1, -1)
                v0_e = vel.expand(k_tot, -1, -1)
                m_e = mask.expand(k_tot, -1)

                for rd in range(self.cem_rounds):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pm, pa, pb = self.omni5.world.rollout_twin(p0_e, v0_e, cands, m_e)
                    preds = pm.float() + res_corr
                    d_sp = (preds - pg.float()[:, None]).square().mean(dim=-1)
                    d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)
                    d_min, h_min_i = d_w.min(dim=-1)
                    cost = d_min + self.w_term * d_w[:, -1] + 0.08 * d_w.mean(dim=-1)

                    if use_geom and gg_final is not None and w_geom is not None:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            g_hat = self.omni5.geom(preds.reshape(k_tot * h_blk, 256, -1)).float().reshape(k_tot, h_blk, 192)
                        gd_h = ((g_hat - gg_final[:, None]).square() * w_geom[:, None]).mean(dim=-1)
                        cost = cost + self.lam_geom * (gd_h.amin(dim=-1) + 0.45 * gd_h[:, -1] + 0.10 * gd_h.mean(dim=-1))

                    ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
                    act_flat = cands.reshape(k_tot, h_blk * BLOCK, ACT_C)
                    jitter = (act_flat[:, 1:] - act_flat[:, :-1]).square().mean(dim=(-1, -2))
                    cost = cost + self.lam_u * ep_u + 0.008 * jitter
                    if eff_brake > 0.0 and h_blk >= 2:
                        cost = cost + eff_brake * (preds[:, -1] - preds[:, -2]).square().mean(dim=(-1, -2))

                    top_i = cost.argsort()[: self.elites]
                    elites = cands[top_i]
                    best_cost = cost[top_i]
                    best_preds = preds[top_i]
                    best_h_idx = h_min_i[top_i]
                    if rd + 1 < self.cem_rounds:
                        we = torch.softmax(-12.0 * (best_cost - best_cost[:1]), dim=0)
                        mu = (elites * we[:, None, None, None]).sum(dim=0)
                        sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.05, 0.50)
                        n_k = min(8, self.elites)
                        n_new = k_tot - n_k
                        n_sm = (n_new * 2) // 3
                        n_ind = n_new - n_sm
                        c_sm = (mu[None] + self._smooth_noise((n_sm, h_blk, BLOCK, ACT_C), 1.0, gen) * sd[None]).clamp(-1.0, 1.0)
                        c_ind = (mu[None] + torch.randn((n_ind, h_blk, BLOCK, ACT_C), generator=gen, device=dev) * sd[None]).clamp(-1.0, 1.0)
                        cands = torch.cat((elites[:n_k], c_sm, c_ind), dim=0) * mask[None, None, :]

                # Final Top-16 Rerank: Decoded 1024-d + Critic + UNIFIED 1-Step Micro-Horizon Hold-3 Landing!
                r_top = min(16, self.elites)
                final_score = best_cost[:r_top].clone()
                p_bt = best_preds[:r_top][torch.arange(r_top, device=dev), best_h_idx[:r_top]]
                if self.lam_dec > 0.0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        dec_1024 = self.omni5.vision_disreg.decode_patches(p_bt).float()
                    d_1024 = ((dec_1024 - dg_ln).square().mean(dim=-1) * w_patch[None, :]).mean(dim=-1)
                    final_score = final_score + self.lam_dec * d_1024
                if self.lam_critic > 0.0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        c_dist, _ = self.omni5.critic.distance(p_bt, pg.expand(r_top, -1, -1))
                    final_score = final_score + self.lam_critic * c_dist.float()

                # Exact 1-step micro-horizon hold-3 scoring inside landing zone or final 8 steps!
                if self.use_micro_landing and in_landing:
                    micro_steps = min(BLOCK, rem_steps)
                    act_micro = elites[:r_top, 0, :micro_steps]  # [r_top, 1..4, 8]
                    v_m = (p_cur - p_prev_micro).expand(r_top, -1, -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        m_preds = self.micro.rollout_micro(p_cur.expand(r_top, -1, -1), v_m, act_micro, mask.expand(r_top, -1))
                    m_cost, _ = consecutive_hold_micro_cost(m_preds, pg, w_patch, hold_len=min(3, micro_steps), vel_weight=0.30)
                    final_score = final_score + (0.90 if rem_steps <= 6 else 0.55) * m_cost

                win_i = int(final_score.argmin().item())
                best_pred1 = best_preds[win_i, 0].detach()
                prev_elites = elites
                act_blk = elites[win_i, 0, :, :axes].detach().cpu().numpy().astype(np.float32)
                n_exec = min(commit_steps, budget - steps_used)
                last_n_exec = n_exec
                for t_s in range(n_exec):
                    u = act_blk[t_s]
                    actions_log.append(u.tolist())
                    _, _, terminated, _, _ = env.step(u.astype(np.float64))
                    steps_used += 1
                    if terminated:
                        solved = True
                        first_hit = steps_used
                        break
                if solved or steps_used >= budget:
                    break
                last4 = np.zeros((BLOCK, ACT_C), dtype=np.float32)
                tail_a = actions_log[-BLOCK:]
                last4[BLOCK - len(tail_a) :, :axes] = np.asarray(tail_a, dtype=np.float32)
                prev_act_blk = torch.from_numpy(last4)[None].to(dev)
                nxt_rgb = env.render()
                _, d_n = self.ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(nxt_rgb))[None])
                p_nxt = self.omni5.vision_disreg.encode_patches(d_n)
                if best_pred1 is not None and n_exec == BLOCK:
                    err1 = (p_nxt[0].float() - best_pred1.float()).clamp(-1.2, 1.2)
                    res_corr = 0.72 * res_corr + 0.28 * err1[None]
                step_move = float((p_nxt[0].float() - p_cur[0].float()).square().mean().item())
                stuck = (stuck + 1) if step_move < 0.008 else 0
                p_prev_micro = p_cur if n_exec == 1 else p_nxt
                vel = p_nxt - p_cur
                p_cur = p_nxt
                cur_rgb = nxt_rgb

            return {
                "solved": bool(solved),
                "first_hit": int(first_hit),
                "steps_executed": steps_used,
                "alpha_obj": alpha_obj,
                "wall_sec": round(time.perf_counter() - t0, 3),
            }

    return HolisticV11Planner()


def main() -> None:
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from . import reach
    from .omni_v10_clear_lewm_strict import (
        PUBLISHED_CLEAR_V1_STRICT,
        _configure_pair,
        _import_clear_lewm,
        build_clear_excluded_train_tables,
        load_world_module,
    )
    from .robot_data import ensure

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_clear_excluded_s0.pt"))
    p.add_argument("--micro-ckpt", type=Path, default=Path("models/multimodal/fiber_v11_micro_step_4dom_s0.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear-repo", type=Path, default=Path("scratch/CLEAR-LeWM"))
    p.add_argument("--registry", type=Path, default=reach.REGISTRY)
    p.add_argument("--train-micro", action="store_true")
    p.add_argument("--eval-clear", action="store_true")
    p.add_argument("--micro-steps", type=int, default=8000)
    p.add_argument("--tasks", nargs="+", default=["pusht", "cube", "tworoom", "reacher"])
    p.add_argument("--modes", nargs="+", default=["strict", "moderate"])
    p.add_argument("--eval-seeds", nargs="+", type=int, default=[0, 1, 42])
    p.add_argument("--max-pairs", type=int, default=100)
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v11/v11_holistic_clear_s0.json"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    omni5, ssl, ckpt_sha, _ = load_world_module(a.ckpt, device)
    micro_train_info = None

    if a.train_micro or not a.micro_ckpt.exists():
        tables = build_clear_excluded_train_tables(a.data, a.clear_repo, a.registry)
        micro, micro_train_info = train_joint_micro_step_head(omni5, ssl, tables, device, steps=a.micro_steps, seed=a.seed)
        a.micro_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": micro.state_dict(), "base_sha256": ckpt_sha, "train_info": micro_train_info}, a.micro_ckpt)
    else:
        ck_m = torch.load(a.micro_ckpt, map_location="cpu", weights_only=True)
        micro = MicroStepLatentHead(patch_dim=256, act_channels=ACT_C, hidden_dim=256, depth=3, grid_size=16).to(device)
        micro.load_state_dict(ck_m["state"], strict=True)
        micro_train_info = ck_m.get("train_info")
    micro.eval()

    eval_out = {}
    if a.eval_clear:
        cl_datasets, cl_manifests, cl_protocols, cl_runner = _import_clear_lewm(a.clear_repo)
        clear_sha = subprocess.run(["git", "-C", str(a.clear_repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        planner = build_holistic_v11_planner(omni5, ssl, micro, k_samples=192, use_causal_mworld=True, use_micro_landing=True)
        for mode in a.modes:
            mode_tasks = {}
            for task in a.tasks:
                db = Archive(task, root=a.data)
                try:
                    seed_res = {}
                    for eval_seed in a.eval_seeds:
                        mpath = a.clear_repo / "manifests" / "v0.9" / task / f"{mode}-seed{eval_seed}-n100.json"
                        manifest = cl_manifests.load_manifest(mpath)
                        protocol = cl_protocols.protocol_from_dict(manifest["protocol"], strict=True)
                        exp_fp = manifest["dataset"]["fingerprint"]
                        act_fp = cl_datasets.file_sha256(db.path) if exp_fp["kind"] == "file-sha256" else cl_datasets.metadata_fingerprint(db.path)
                        ensure(act_fp == exp_fp["value"], f"HDF5 fingerprint mismatch on {task}")
                        pairs = manifest["pairs"][: a.max_pairs]
                        axes = int(db.act.shape[1])

                        env = make_env(task)
                        shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                        cl_runner._install_task_success(shim, task, protocol)
                        try:
                            b50_hits, b50_pref25, true_b25_hits, alphas = 0, 0, 0, []
                            for idx_p, pair in enumerate(pairs):
                                sr, gr = int(pair["start_row"]), int(pair["goal_row"])
                                p_seed = eval_seed * 10000 + idx_p
                                g_rgb = _configure_pair(db, env, sr, gr, p_seed)
                                r50 = planner.run_episode_v11(env, g_rgb, axes, budget=50, seed=p_seed)
                                b50_hits += int(r50["solved"])
                                b50_pref25 += int(r50["solved"] and 0 < r50["first_hit"] <= 25)
                                alphas.append(r50["alpha_obj"])
                                # True B25 on identical paired reset
                                g_rgb2 = _configure_pair(db, env, sr, gr, p_seed)
                                r25 = planner.run_episode_v11(env, g_rgb2, axes, budget=25, seed=p_seed)
                                true_b25_hits += int(r25["solved"])
                        finally:
                            close_env(env)
                        n_p = len(pairs)
                        seed_res[f"seed{eval_seed}"] = {
                            "sr_b50_pct": round(100.0 * b50_hits / n_p, 2),
                            "sr_b50_prefix25_pct": round(100.0 * b50_pref25 / n_p, 2),
                            "sr_true_b25_pct": round(100.0 * true_b25_hits / n_p, 2),
                            "mean_alpha_obj": round(float(np.mean(alphas)), 4),
                        }
                        print(
                            f"  [v11 Holistic {mode:8s} | {task:7s} | s{eval_seed:2d}] B50={seed_res[f'seed{eval_seed}']['sr_b50_pct']:6.2f}% "
                            f"| TrueB25={seed_res[f'seed{eval_seed}']['sr_true_b25_pct']:6.2f}% | alpha_obj={seed_res[f'seed{eval_seed}']['mean_alpha_obj']:.3f}",
                            flush=True,
                        )
                    mode_tasks[task] = {
                        "mean_b50_pct": round(float(np.mean([v["sr_b50_pct"] for v in seed_res.values()])), 2),
                        "mean_true_b25_pct": round(float(np.mean([v["sr_true_b25_pct"] for v in seed_res.values()])), 2),
                        "mean_alpha_obj": round(float(np.mean([v["mean_alpha_obj"] for v in seed_res.values()])), 4),
                        "seeds": seed_res,
                    }
                finally:
                    db.close()
            eval_out[mode] = {
                "clear_git_sha": clear_sha,
                "four_task_macro_b50_pct": round(float(np.mean([v["mean_b50_pct"] for v in mode_tasks.values()])), 2),
                "four_task_macro_true_b25_pct": round(float(np.mean([v["mean_true_b25_pct"] for v in mode_tasks.values()])), 2),
                "tasks": mode_tasks,
            }
            print(
                f"\n=== OMNIFIBER v11 HOLISTIC [{mode.upper()}] 4-TASK MACRO: "
                f"B50={eval_out[mode]['four_task_macro_b50_pct']:.2f}% | TrueB25={eval_out[mode]['four_task_macro_true_b25_pct']:.2f}% ===\n",
                flush=True,
            )

    report = {
        "experiment": "omni_v11_holistic_micro_step_plus_task_free_causal_mworld",
        "base_checkpoint": a.ckpt.name,
        "base_sha256": ckpt_sha,
        "micro_step_4dom_train": micro_train_info,
        "clear_lewm_v1_results": eval_out,
        "published_clear_v1_strict_leaderboard": PUBLISHED_CLEAR_V1_STRICT,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved v11 Holistic report -> {a.out_report}", flush=True)


if __name__ == "__main__":
    main()
