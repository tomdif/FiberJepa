"""Unify Fiber-JEPA v6 into ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v6_omni.pt`) & evaluate all v6 breakthroughs.

Subcommands (ALL evaluated on the EXACT SAME single universal checkpoint SHA-256):
  1. `--merge`               : Unifies `fiber_v5_omni.pt` + `fiber_v6_world.pt` + `fiber_v6_video_lang.pt`
                               into ONE single universal `models/multimodal/fiber_v6_omni.pt` (backwards-
                               compatible with `omni_v5.load` -> guaranteed 0% forgetting of all 9 v5 suites!).
  2. `--eval-control`        : Evaluates 4-sim RGB-only closed-loop control (bit-exact `goal_run.replay` verified!)
                               with exact wall-clock latency (`ms/step`) and System-2 escalation rate in 3 modes:
                                 - `v6_sys1_direct`  : <5 ms/step 1-pass search-free System-1 + H-Fiber subgoal!
                                 - `v6_sys12_hybrid` : Uncertainty-gated System-1 -> System-2 H-Fiber CEM!
                                 - `v6_hfiber_cem`   : Full 2-level Hierarchical H-Fiber K=384 CEM!
  3. `--eval-spoken-control` : LIVE CLOSED-LOOP ZERO-SHOT SPOKEN COMMAND CONTROL in the TwoRoom simulator!
                               Raw held-out Speech Commands v0.02 TEST-SPLIT human WAV ("left"/"right"/"up"/"down")
                               -> WavLM-Large -> OmniGroundingV5 -> OmniLangGoalV6 -> OmniPatchDynamicsV5 -> motor
                               actions in the live simulator (ZERO goal image, ZERO text transcript, ZERO speech
                               seen during robot training!), plus matched `wrong_speech` & `text_oracle` controls.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6

from . import audit, goal_run, reach, robot_data, train
from .download import digest
from .robot_data import ensure

BLOCK = omni_v5.BLOCK_STEPS  # 4
MAX_H = omni_v5.MAX_BLOCKS  # 8 -> 32 steps
ACT_C = omni_v5.ACT_CHANNELS  # 8
METHODS = ("v6_sys1_direct", "v6_sys12_hybrid", "v6_hfiber_cem")


def do_merge(a):
    """Merge unified v5 + v6 world (stochastic/hierarchy/sys1) + v6 video_lang into ONE `fiber_v6_omni.pt`."""
    base = omni_v5.load(a.v5_ckpt, device="cpu")
    omni_v6.attach_omni_v6(base.model)

    if a.v6_world is not None and a.v6_world.exists():
        w6 = omni_v6.load(a.v6_world, device="cpu")
        base.model.omni6.stochastic.load_state_dict(
            w6.model.omni6.stochastic.state_dict(), strict=True
        )
        base.model.omni6.hierarchy.load_state_dict(
            w6.model.omni6.hierarchy.state_dict(), strict=True
        )
        base.model.omni6.sys1.load_state_dict(w6.model.omni6.sys1.state_dict(), strict=True)
        w6_sha = w6.info["sha256"]
    else:
        w6_sha = None

    if a.v6_video_lang is not None and a.v6_video_lang.exists():
        vl6 = omni_v6.load(a.v6_video_lang, device="cpu")
        base.model.omni6.lang_goal.load_state_dict(
            vl6.model.omni6.lang_goal.state_dict(), strict=True
        )
        base.model.omni6.video.load_state_dict(vl6.model.omni6.video.state_dict(), strict=True)
        vl6_sha = vl6.info["sha256"]
    else:
        vl6_sha = None

    if a.v6_tactile is not None and a.v6_tactile.exists():
        t6 = omni_v6.load(a.v6_tactile, device="cpu")
        base.model.omni6.tactile.load_state_dict(t6.model.omni6.tactile.state_dict(), strict=True)
        t6_sha = t6.info["sha256"]
    else:
        t6_sha = None

    meta = {
        "universal_checkpoint": True,
        "version": "fiber-v6-omni",
        "v5_source_sha256": base.info["sha256"],
        "v6_world_source_sha256": w6_sha,
        "v6_video_lang_source_sha256": vl6_sha,
        "v6_tactile_source_sha256": t6_sha,
        "pure_ssl_backbones": {
            "vision": omni_v5.DINOV2_L_ID,
            "audio": omni_v5.WAVLM_L_ID,
            "text": omni_v5.ROBERTA_L_ID,
            "video": omni_v6.VJEPA2_L_ID,
        },
        "zero_task_ids": True,
    }
    sha = omni_v6.save(a.out, base.model, a.v5_ckpt, meta=meta)
    chk6 = omni_v6.load(a.out, sha256=sha, device="cpu")
    # Also verify exact v5 backwards-compatibility on the SAME file!
    chk5 = omni_v5.load(a.out, sha256=sha, device="cpu")
    print(
        f"MERGED ONE SINGLE UNIVERSAL V6 CHECKPOINT: {a.out}\n"
        f"  sha256          = {sha}\n"
        f"  trainable_params= {chk6.info['count']:,} (omni5={chk5.info['omni5_params']:,}, omni6={chk6.info['omni6_params']:,})\n"
        f"  size_mb         = {a.out.stat().st_size / 1e6:.2f}",
        flush=True,
    )


class OmniPlannerV6:
    """Universal Fiber-JEPA v6 Closed-Loop RGB-Only Planner (ZERO task IDs).

    Supports:
      - `v6_sys1_direct`  : Single-pass <5 ms search-free System-1 + H-Fiber subgoal.
      - `v6_sys12_hybrid` : Uncertainty-gated System-1 -> System-2 H-Fiber K=384 CEM escalation.
      - `v6_hfiber_cem`   : Full 2-level Hierarchical H-Fiber K=384 CEM seeded with System-1 + Flow.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        method: str = "v6_sys12_hybrid",
        *,
        k_samples: int = 384,
        cem_rounds: int = 3,
        elites: int = 24,
        flow_samples: int = 64,
        flow_steps: int = 8,
        base_horizon: int = 6,
        retry_horizon: int = 8,
        lam_u: float = 0.25,
        lam_critic: float = 0.04,
        lam_hier: float = 0.12,
        w_term: float = 0.12,
        sys1_conf_thresh: float = 0.65,
        sys1_u_thresh: float = 0.018,
        sys1_prog_frac: float = 0.06,
    ):
        ensure(method in METHODS, f"Unknown method {method}")
        self.model = model
        self.omni5 = model.omni5
        self.omni6 = model.omni6
        self.ssl = model._ssl
        self.device = next(self.omni5.parameters()).device
        self.method = method
        self.k_samples = k_samples
        self.cem_rounds = cem_rounds
        self.elites = elites
        self.flow_samples = flow_samples
        self.flow_steps = flow_steps
        self.base_horizon = min(MAX_H, max(2, base_horizon))
        self.retry_horizon = min(MAX_H, max(self.base_horizon, retry_horizon))
        self.lam_u = lam_u
        self.lam_critic = lam_critic
        self.lam_hier = lam_hier
        self.w_term = w_term
        self.sys1_conf_thresh = sys1_conf_thresh
        self.sys1_u_thresh = sys1_u_thresh
        self.sys1_prog_frac = sys1_prog_frac
        self._ep_cache: dict[bytes, dict] = {}
        self.total_decisions = 0
        self.sys1_accepted = 0
        self.sys2_escalated = 0
        self.total_plan_ms = 0.0

    def _new_state(self, pg_i: Tensor) -> dict:
        return dict(
            pg=pg_i,
            p_prev=None,
            prev_act=torch.zeros((BLOCK, ACT_C), device=self.device),
            prev_elites=None,
            prev_pred1=None,
            res_ema=torch.zeros_like(pg_i),
            step_count=0,
            stuck=0,
            best_dist=1e9,
            no_prog=0,
        )

    def _smooth_noise(self, shape: tuple[int, ...], sigma: Tensor) -> Tensor:
        b, n, h, blk, c = shape
        t = h * blk
        dct = omni_v5.dct_basis(t, device=self.device)
        fdecay = torch.exp(-0.22 * torch.arange(t, device=self.device, dtype=torch.float32))
        z = torch.randn((b, n, t, c), device=self.device) * fdecay[None, None, :, None]
        traj = torch.einsum("tk,bnkd->bntd", dct, z)
        traj = traj / traj.std(dim=-2, keepdim=True).clamp_min(1e-4)
        return (traj * sigma[:, None, None, None]).reshape(b, n, h, blk, c)

    def __call__(self, obs) -> np.ndarray:
        return self.plan(obs.current, obs.goal, obs.history.shape[-1])

    @torch.inference_mode()
    def plan(self, current: np.ndarray, goal: np.ndarray, axes: int) -> np.ndarray:
        t_start = time.perf_counter()
        b = len(current)
        dev = self.device
        sigs = [goal[i, ::16, ::16, :].tobytes() for i in range(b)]
        if len(self._ep_cache) > 64:
            keep = set(sigs)
            self._ep_cache = {k: v for k, v in self._ep_cache.items() if k in keep}

        new_idx = [i for i, s in enumerate(sigs) if s not in self._ep_cache]
        cur_t = torch.from_numpy(np.ascontiguousarray(current))
        if new_idx:
            gol_t = torch.from_numpy(np.ascontiguousarray(goal[new_idx]))
            _, d_all = self.ssl.encode_rgb_world(torch.cat((cur_t, gol_t), dim=0))
            p_all = self.omni5.vision_disreg.encode_patches(d_all)
            p0 = p_all[:b]
            p_new_g = p_all[b:]
            for j, i in enumerate(new_idx):
                self._ep_cache[sigs[i]] = self._new_state(p_new_g[j])
        else:
            _, d_cur = self.ssl.encode_rgb_world(cur_t)
            p0 = self.omni5.vision_disreg.encode_patches(d_cur)

        states = [self._ep_cache[s] for s in sigs]
        pg = torch.stack([st["pg"] for st in states], dim=0)
        prev_act = torch.stack([st["prev_act"] for st in states], dim=0)

        vel_list, res_list, stuck_list, noprog_list = [], [], [], []
        for i, st in enumerate(states):
            cur_d = float((p0[i] - pg[i]).square().mean())
            if cur_d < st["best_dist"] - 0.005:
                st["best_dist"] = cur_d
                st["no_prog"] = 0
            else:
                st["no_prog"] += 1
            if st["p_prev"] is None:
                vel_list.append(torch.zeros_like(p0[i]))
            else:
                v = p0[i] - st["p_prev"]
                vel_list.append(v)
                dnorm = float(v.square().mean().sqrt())
                st["stuck"] = st["stuck"] + 1 if dnorm < 0.04 else 0
                if st["prev_pred1"] is not None:
                    res = (p0[i] - st["prev_pred1"]).clamp(-0.35, 0.35)
                    st["res_ema"] = 0.70 * st["res_ema"] + 0.30 * res
            res_list.append(st["res_ema"])
            stuck_list.append(st["stuck"])
            noprog_list.append(st["no_prog"])

        vel0 = torch.stack(vel_list, dim=0)
        res_ema = torch.stack(res_list, dim=0)
        stuck_t = torch.tensor(stuck_list, dtype=torch.long, device=dev)
        noprog_t = torch.tensor(noprog_list, dtype=torch.long, device=dev)
        need_detour = (stuck_t >= 2) | (noprog_t >= 3)
        mask = torch.zeros((b, ACT_C), device=dev)
        mask[:, :axes] = 1.0

        # 1. Always compute 2-Level H-Fiber-JEPA subgoal p_mid + <3ms System-1 direct proposal!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p_mid, legs, _ = self.omni6.hierarchy(p0, pg)
            act_sys1, _, conf_logit = self.omni6.sys1(p0, pg, p_mid, vel0, mask, prev_act)
        p_mid = p_mid.float()
        act_sys1 = act_sys1.float()
        sys1_conf = torch.sigmoid(conf_logit.float())

        if self.method == "v6_sys1_direct":
            self.total_decisions += b
            self.sys1_accepted += b
            for i, st in enumerate(states):
                st["p_prev"] = p0[i]
                st["prev_act"] = act_sys1[i, 0]
                st["step_count"] += BLOCK
            self.total_plan_ms += (time.perf_counter() - t_start) * 1000.0
            return act_sys1[:, 0, :, :axes].cpu().numpy()

        # Task-agnostic adaptive horizon
        min_step = min(st["step_count"] for st in states)
        rem_steps = max(BLOCK, goal_run.BUDGET - min_step)
        rem_blocks = max(2, (rem_steps + BLOCK - 1) // BLOCK)
        if bool(need_detour.any()) and rem_blocks >= self.retry_horizon:
            h_blocks = self.retry_horizon
        elif min_step < 24:
            h_blocks = min(MAX_H, self.base_horizon)
        elif min_step < 40:
            h_blocks = min(MAX_H, max(min(rem_blocks, self.base_horizon), 4))
        else:
            h_blocks = min(MAX_H, rem_blocks)

        # Change-weighted dense patch distance
        diff0 = (p0 - pg).square().mean(dim=-1)  # [B, 256]
        w_patch = 0.20 + 0.80 * (diff0 / diff0.mean(dim=-1, keepdim=True).clamp_min(1e-5))
        w_patch = w_patch / w_patch.mean(dim=-1, keepdim=True)
        cur_wdist = (diff0 * w_patch).mean(dim=-1)  # [B]

        # 2. Fast System-1 Twin-Head Epistemic Verification Gate (only 1 rollout per episode = ~1.5 ms!)
        if self.method == "v6_sys12_hybrid":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s1_m, s1_a, s1_b = self.omni5.world.rollout_twin(
                    p0, vel0, act_sys1[:, :h_blocks], mask
                )
                c_cur, _ = self.omni5.critic.distance(p0, pg)
                c_end, _ = self.omni5.critic.distance(s1_m[:, -1], pg)
            s1_m_f = s1_m.float() + 0.25 * res_ema[:, None, :, :]
            s1_u = (s1_a.float() - s1_b.float()).square().mean(dim=(-1, -2, -3))
            s1_d_h = ((s1_m_f - pg[:, None]).square().mean(dim=-1) * w_patch[:, None]).mean(
                dim=-1
            )  # [B, H]
            s1_dmin = s1_d_h.amin(dim=-1)
            accept_mask = (
                (sys1_conf >= self.sys1_conf_thresh)
                & (s1_u <= self.sys1_u_thresh)
                & (~need_detour)
                & (
                    (s1_dmin <= cur_wdist * (1.0 - self.sys1_prog_frac))
                    | (c_end.float() <= c_cur.float() * 0.88)
                )
            )
            if bool(accept_mask.all()):
                self.total_decisions += b
                self.sys1_accepted += b
                for i, st in enumerate(states):
                    st["p_prev"] = p0[i]
                    st["prev_act"] = act_sys1[i, 0]
                    st["prev_pred1"] = s1_m[i, 0].float()
                    st["step_count"] += BLOCK
                self.total_plan_ms += (time.perf_counter() - t_start) * 1000.0
                return act_sys1[:, 0, :, :axes].cpu().numpy()
        else:
            accept_mask = torch.zeros((b,), dtype=torch.bool, device=dev)

        # 3. System-2: 2-Level Hierarchical H-Fiber K=384 CEM (only for episodes NOT accepted by System-1!)
        esc_idx = (~accept_mask).nonzero(as_tuple=False).flatten()
        n_esc = len(esc_idx)
        self.total_decisions += b
        self.sys1_accepted += b - n_esc
        self.sys2_escalated += n_esc

        p0_e = p0[esc_idx]
        pg_e = pg[esc_idx]
        pmid_e = p_mid[esc_idx]
        vel_e = vel0[esc_idx]
        res_e = res_ema[esc_idx]
        prev_e_act = prev_act[esc_idx]
        mask_e = mask[esc_idx]
        need_e = need_detour[esc_idx]
        w_e = w_patch[esc_idx]
        s1_e = act_sys1[esc_idx, :h_blocks]
        legs_e = legs[esc_idx]

        # Determine if goal is far enough for hierarchical mid-point guidance (H-Fiber-JEPA!)
        far_goal = (legs_e.sum(dim=-1) > 0.60) | need_e  # [n_esc]
        hier_w_eff = torch.where(far_goal, self.lam_hier, 0.0)[:, None]  # [n_esc, 1]

        h_frac = torch.full((n_esc,), float(h_blocks) / float(MAX_H), device=dev)
        ctx = self.omni5.flow.encode_context(p0_e, pg_e, vel_e, mask_e, h_frac, prev_e_act)
        k_flow = self.flow_samples
        flow_cands = self.omni5.flow.sample(
            ctx, mask_e, k=k_flow, steps=self.flow_steps, sigmas=(0.0, 0.45, 0.95, 1.55)
        )[:, :, :h_blocks]
        # Seed System-1 direct proposal + perturbed System-1 neighborhood right into System-2!
        n_s1_seed = min(32, max(8, self.k_samples // 10))
        s1_rep = s1_e[:, None].expand(n_esc, n_s1_seed, h_blocks, BLOCK, ACT_C)
        s1_noise = self._smooth_noise(s1_rep.shape, torch.full((n_esc,), 0.25, device=dev))
        s1_noise[:, 0].zero_()
        s1_cands = (s1_rep + s1_noise).clamp(-1.0, 1.0) * mask_e[:, None, None, None, :]

        flow_anchor = 0.5 * s1_e + 0.5 * flow_cands[:, : min(8, k_flow)].mean(dim=1)
        parts = [s1_cands, flow_cands]
        used = n_s1_seed + k_flow

        esc_states = [states[int(i)] for i in esc_idx.tolist()]
        if all(st["prev_elites"] is not None for st in esc_states):
            n_ws = min(64, self.k_samples - used)
            ws_list = []
            for st in esc_states:
                pe = st["prev_elites"]
                e_n = pe.shape[0]
                shifted = torch.zeros((e_n, h_blocks, BLOCK, ACT_C), device=dev)
                avail = min(pe.shape[1] - 1, h_blocks)
                if avail > 0:
                    shifted[:, :avail] = pe[:, 1 : 1 + avail]
                rep = (n_ws + e_n - 1) // e_n
                ws_list.append(shifted.repeat(rep, 1, 1, 1)[:n_ws])
            ws = torch.stack(ws_list, dim=0)
            sig_ws = torch.where(need_e, 0.45, 0.18)
            n_ws_noise = self._smooth_noise(ws.shape, sig_ws)
            n_ws_noise[:, : min(self.elites, n_ws)] = 0.0
            ws = (ws + n_ws_noise).clamp(-1.0, 1.0) * mask_e[:, None, None, None, :]
            parts.append(ws)
            used += n_ws

        n_rand = self.k_samples - used
        if n_rand > 0:
            n_loc = n_rand // 2
            n_wide = n_rand - n_loc
            anc = s1_e[:, None].expand(n_esc, n_loc, h_blocks, BLOCK, ACT_C)
            loc = (anc + self._smooth_noise(anc.shape, torch.where(need_e, 0.72, 0.38))).clamp(
                -1.0, 1.0
            )
            wide = self._smooth_noise(
                (n_esc, n_wide, h_blocks, BLOCK, ACT_C), torch.where(need_e, 0.95, 0.75)
            ).clamp(-1.0, 1.0)
            parts.append(loc * mask_e[:, None, None, None, :])
            parts.append(wide * mask_e[:, None, None, None, :])

        cands = torch.cat(parts, dim=1)
        k_tot = cands.shape[1]
        p0_exp = p0_e[:, None].expand(n_esc, k_tot, -1, -1).reshape(n_esc * k_tot, 256, -1)
        vel_exp = vel_e[:, None].expand(n_esc, k_tot, -1, -1).reshape(n_esc * k_tot, 256, -1)
        mask_exp = mask_e[:, None].expand(n_esc, k_tot, -1).reshape(n_esc * k_tot, ACT_C)
        res_corr = 0.25 * res_e[:, None, None, :, :]
        pg_flat = pg_e[:, None].expand(n_esc, k_tot, 256, -1).reshape(n_esc * k_tot, 256, -1)
        pmid_flat = pmid_e[:, None].expand(n_esc, k_tot, 256, -1).reshape(n_esc * k_tot, 256, -1)
        w_flat = w_e[:, None].expand(n_esc, k_tot, 256).reshape(n_esc * k_tot, 256)
        res_flat = (
            (0.25 * res_e)[:, None].expand(n_esc, k_tot, 256, -1).reshape(n_esc * k_tot, 256, -1)
        )
        b_ar = torch.arange(n_esc, device=dev)[:, None]
        mid_blk = max(0, h_blocks // 2 - 1)
        chunk = 384

        best_cands = None
        best_cost = None
        best_h_idx = None
        for r in range(self.cem_rounds):
            c_flat = cands.reshape(n_esc * k_tot, h_blocks, BLOCK, ACT_C)
            dist_h_l, d_mid_l, ep_u_l = [], [], []
            for ci in range(0, n_esc * k_tot, chunk):
                sl = slice(ci, ci + chunk)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pr_m, pr_a, pr_b = self.omni5.world.rollout_twin(
                        p0_exp[sl], vel_exp[sl], c_flat[sl], mask_exp[sl]
                    )
                pm_f = pr_m.float() + res_flat[sl, None]
                dh = ((pm_f - pg_flat[sl, None]).square().mean(dim=-1) * w_flat[sl, None]).mean(
                    dim=-1
                )
                dm = (
                    (
                        (pm_f[:, mid_blk : mid_blk + 2] - pmid_flat[sl, None]).square().mean(dim=-1)
                        * w_flat[sl, None]
                    )
                    .mean(dim=-1)
                    .amin(dim=-1)
                )
                dist_h_l.append(dh)
                d_mid_l.append(dm)
                ep_u_l.append((pr_a.float() - pr_b.float()).square().mean(dim=(-1, -2, -3)))
            dist_h = torch.cat(dist_h_l, dim=0).reshape(n_esc, k_tot, h_blocks)
            d_mid = torch.cat(d_mid_l, dim=0).reshape(n_esc, k_tot)
            epistemic_u = torch.cat(ep_u_l, dim=0).reshape(n_esc, k_tot)
            d_min, h_min_idx = dist_h.min(dim=-1)

            cost = (
                d_min
                + self.w_term * dist_h[:, :, -1]
                + 0.08 * dist_h.mean(dim=-1)
                + hier_w_eff * d_mid
            )
            if self.lam_u > 0.0:
                cost = cost + self.lam_u * epistemic_u
            act_flat = cands.reshape(n_esc, k_tot, h_blocks * BLOCK, ACT_C)
            jitter = (act_flat[:, :, 1:] - act_flat[:, :, :-1]).square().mean(dim=(-1, -2))
            trust = (cands[:, :, :2] - flow_anchor[:, None, :2]).square().mean(dim=(-1, -2, -3))
            cost = cost + 0.008 * jitter + 0.006 * trust

            top_idx = cost.argsort(dim=1)[:, : self.elites]
            elites = cands[b_ar, top_idx]
            best_cands = elites
            best_cost = cost[b_ar, top_idx]
            best_h_idx = h_min_idx[b_ar, top_idx]

            if r + 1 < self.cem_rounds:
                weights = torch.softmax(-10.0 * (best_cost - best_cost[:, :1]), dim=-1)
                mean = (elites * weights[:, :, None, None, None]).sum(dim=1)
                var = ((elites - mean[:, None]).square() * weights[:, :, None, None, None]).sum(
                    dim=1
                )
                std = var.sqrt().clamp(min=0.06 if r == 0 else 0.03, max=0.55)
                n_keep = min(self.elites, 16)
                n_draw = k_tot - n_keep
                sig_r = torch.full((n_esc,), 1.0 if r == 0 else 0.65, device=dev)
                drawn = (
                    mean[:, None]
                    + self._smooth_noise((n_esc, n_draw, h_blocks, BLOCK, ACT_C), sig_r)
                    * std[:, None]
                )
                drawn = drawn.clamp(-1.0, 1.0) * mask_e[:, None, None, None, :]
                cands = torch.cat((elites[:, :n_keep], drawn), dim=1)

        # Final top-16 critic rerank (roll out ONLY the top-16 elites -> tiny VRAM!)
        n_rerank = min(16, self.elites)
        p0_r = p0_e[:, None].expand(n_esc, n_rerank, 256, -1).reshape(n_esc * n_rerank, 256, -1)
        vel_r = vel_e[:, None].expand(n_esc, n_rerank, 256, -1).reshape(n_esc * n_rerank, 256, -1)
        m_r = mask_e[:, None].expand(n_esc, n_rerank, ACT_C).reshape(n_esc * n_rerank, ACT_C)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr_best, _, _ = self.omni5.world.rollout_twin(
                p0_r,
                vel_r,
                best_cands[:, :n_rerank].reshape(n_esc * n_rerank, h_blocks, BLOCK, ACT_C),
                m_r,
            )
        best_preds = pr_best.float().reshape(n_esc, n_rerank, h_blocks, 256, -1) + res_corr
        final_cost = best_cost[:, :n_rerank].clone()
        if self.lam_critic > 0.0:
            b_idx_r = torch.arange(n_esc, device=dev)[:, None].expand(n_esc, n_rerank)
            e_idx_r = torch.arange(n_rerank, device=dev)[None, :].expand(n_esc, n_rerank)
            p_best_r = best_preds[b_idx_r, e_idx_r, best_h_idx[:, :n_rerank]]
            pg_r = pg_e[:, None].expand(n_esc, n_rerank, 256, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                c_dist, _ = self.omni5.critic.distance(
                    p_best_r.reshape(n_esc * n_rerank, 256, -1),
                    pg_r.reshape(n_esc * n_rerank, 256, -1),
                )
            final_cost = final_cost + self.lam_critic * c_dist.float().reshape(n_esc, n_rerank)

        win_idx = final_cost.argmin(dim=1)
        out_act = act_sys1[:, 0].clone()
        for j, orig_i in enumerate(esc_idx.tolist()):
            w = int(win_idx[j])
            out_act[orig_i] = best_cands[j, w, 0]
            states[orig_i]["prev_elites"] = best_cands[j]
            states[orig_i]["prev_pred1"] = best_preds[j, w, 0]

        for i, st in enumerate(states):
            st["p_prev"] = p0[i]
            st["prev_act"] = out_act[i]
            st["step_count"] += BLOCK

        self.total_plan_ms += (time.perf_counter() - t_start) * 1000.0
        return out_act[:, :, :axes].cpu().numpy()


def do_eval_control(a):
    """Evaluate ONE universal Fiber-JEPA v6 checkpoint across all 4 sims with bit-exact replay + latency."""
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import save_result

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    bundle = omni_v6.load(a.eval_control, device=device, attach_ssl=True)
    bundle.model._ssl.load_vision()
    sha = bundle.info["sha256"]
    name = a.eval_control.stem
    registry = audit.record(reach.REGISTRY) if a.cohort in reach.COHORTS else None
    print(
        f"Loaded universal Fiber-JEPA v6 {a.eval_control} sha={sha[:16]} method={a.method}",
        flush=True,
    )

    a.out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks or list(robot_data.DOMAINS)
    summary = {
        "model": name,
        "sha256": sha,
        "cohort": a.cohort,
        "method": a.method,
        "tasks": {},
    }
    total_hits = 0
    total_eps = 0
    for task in tasks:
        t0 = time.perf_counter()
        with Archive(task, root=a.data) as db:
            if a.cohort in reach.COHORTS:
                rows = np.array(registry[task][a.cohort]["row"])[: a.n]
            else:
                rows = goal_run.rows(db, a.cohort)[: a.n]
            planner = OmniPlannerV6(
                bundle.model,
                method=a.method,
                k_samples=a.k_samples,
                cem_rounds=a.cem_rounds,
                base_horizon=a.base_horizon,
                retry_horizon=a.retry_horizon,
                lam_u=a.lam_u,
                lam_critic=a.lam_critic,
                lam_hier=a.lam_hier,
                w_term=a.w_term,
                sys1_conf_thresh=a.sys1_conf_thresh,
                sys1_u_thresh=a.sys1_u_thresh,
                sys1_prog_frac=a.sys1_prog_frac,
            )
            records = goal_run.collect(planner, db, rows)
            goal_run.replay(db, rows, records)
            times = [r["first_hit"] for r in records]
            hits_t = {str(t): sum(0 < x <= t for x in times) for t in (8, 15, 25, 50)}
            hits = hits_t["50"]
            n_ep = len(times)
            total_hits += hits
            total_eps += n_ep
            rate = 100.0 * hits / max(1, n_ep)
            ms_per_dec = planner.total_plan_ms / max(1, planner.total_decisions)
            s1_pct = 100.0 * planner.sys1_accepted / max(1, planner.total_decisions)
            elapsed = time.perf_counter() - t0
            out_file = a.out / a.cohort / name / f"{task}_{a.method}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            spec = dict(
                weights=sha,
                model=name,
                task=task,
                method=a.method,
                cohort=a.cohort,
                episodes=n_ep,
                commit=goal_run.STEP,
                offset=goal_run.OFFSET,
                budget=goal_run.BUDGET,
                k_samples=a.k_samples,
                cem_rounds=a.cem_rounds,
                lam_hier=a.lam_hier,
                lam_u=a.lam_u,
            )
            save_result(out_file, dict(config=spec, records=records))
            save_result(
                out_file.with_suffix(".verified.json"),
                dict(sha256=digest(out_file), hits=hits_t, success=hits, replay_verified=True),
            )
            summary["tasks"][task] = dict(
                hits=hits,
                episodes=n_ep,
                rate=round(rate, 2),
                hits_at=hits_t,
                replay_verified=True,
                ms_per_decision=round(ms_per_dec, 2),
                sys1_accept_pct=round(s1_pct, 2),
                decisions=planner.total_decisions,
                elapsed_sec=round(elapsed, 1),
            )
            print(
                f"[v6-control] {task:8s} ({a.cohort}/{a.method}): {hits:3d}/{n_ep} ({rate:6.2f}%) "
                f"| ms/dec={ms_per_dec:5.2f} sys1={s1_pct:5.1f}% | hits={hits_t} replay=OK ({elapsed:.1f}s)",
                flush=True,
            )
    summary["overall"] = dict(
        hits=total_hits,
        episodes=total_eps,
        rate=round(100.0 * total_hits / max(1, total_eps), 2),
    )
    out_json = a.out / f"v6_{a.cohort}_{a.method}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"OVERALL ({a.cohort}/{a.method}): {total_hits}/{total_eps} ({summary['overall']['rate']:.2f}%) -> {out_json}",
        flush=True,
    )


@torch.inference_mode()
def do_eval_spoken_control(a):
    """LIVE CLOSED-LOOP ZERO-SHOT SPOKEN COMMAND CONTROL in TwoRoom simulator!

    Raw held-out Speech Commands v0.02 TEST-SPLIT human WAV ("right"/"left"/"down"/"up") -> WavLM-Large ->
    OmniGroundingV5 -> OmniLangGoalV6 -> OmniPatchDynamicsV5 -> continuous motor actions in live TwoRoom!
    ZERO goal image, ZERO text transcript, ZERO speech seen during robot training!
    """
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from . import omni_v6_fit_video_lang as ovl

    device = torch.device(a.device)
    bundle = omni_v6.load(a.eval_spoken_control, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    ssl.load_audio()
    ssl.load_text()
    gr = bundle.model.omni5.grounding.eval()
    disreg = bundle.model.omni5.vision_disreg.eval()
    world = bundle.model.omni5.world.eval()
    lg = bundle.model.omni6.lang_goal.eval()

    words = ("right", "left", "down", "up")
    dir_vecs = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32)

    lm_t, sq_t = ssl.encode_text_strings(list(words), segs=32)
    txt_keys, _, _ = gr.encode_text_feats(lm_t, sq_t)
    txt_keys = F.normalize(txt_keys.float(), dim=-1)  # [4, 512]

    if a.speech_npz is not None and a.speech_npz.exists():
        with np.load(a.speech_npz, allow_pickle=False) as z:
            sc_wavs = {
                d_id: [z[f"w{d_id}"][j, : int(z[f"l{d_id}"][j])] for j in range(len(z[f"l{d_id}"]))]
                for d_id in range(len(words))
            }
    else:
        sc_wavs = ovl._read_speech_dir_wavs(a.speech_tar, words=words, max_per_word=64)
    aud_keys = {
        d_id: ovl._encode_wav_list(ssl, gr, wlist, segs=48) for d_id, wlist in sc_wavs.items()
    }

    with Archive("tworoom", root=a.data) as db:
        rows = goal_run.rows(db, "dev")[: a.n]
        rng = np.random.default_rng(202616)

        def run_condition(mode: str) -> dict:
            """mode in ('zero_shot_speech', 'text_oracle', 'wrong_speech_control')."""
            sim = make_env("tworoom")
            try:
                n_trials = len(rows)
                aligned_hits = 0
                cos_scores = []
                disp_proj = []
                angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
                cands_np = np.zeros((64, 4, BLOCK, ACT_C), dtype=np.float32)
                for j, ang in enumerate(angles):
                    v = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
                    cands_np[2 * j, :, :, :2] = 0.85 * v
                    perp = np.array([-np.sin(ang), np.cos(ang)], dtype=np.float32)
                    for b_k in range(4):
                        bend = 0.55 if b_k < 2 else -0.55
                        cands_np[2 * j + 1, b_k, :, :2] = np.clip(0.75 * v + bend * perp, -1.0, 1.0)
                cands_t = torch.from_numpy(cands_np).to(device)
                mask_t = torch.zeros((64, ACT_C), device=device)
                mask_t[:, :2] = 1.0

                for idx_ep, row_i in enumerate(rows):
                    target_d = idx_ep % 4
                    if mode == "zero_shot_speech":
                        k_cmd = aud_keys[target_d][int(rng.integers(0, len(aud_keys[target_d])))]
                    elif mode == "text_oracle":
                        k_cmd = txt_keys[target_d]
                    else:
                        wrong_d = target_d ^ 1
                        k_cmd = aud_keys[wrong_d][int(rng.integers(0, len(aud_keys[wrong_d])))]

                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    # Take zero-action probe or read exact initial proprio from archive
                    start_pos = np.asarray(db._f["proprio"][int(row_i)][:2], dtype=np.float32)
                    cur_rgb = sim.render()
                    p_prev = None
                    end_pos = start_pos.copy()
                    for _ in range(3):
                        _, d_cur = ssl.encode_rgb_world(
                            torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
                        )
                        p0 = disreg.encode_patches(d_cur)
                        vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                        p_prev = p0

                        p_goal_hat = lg.predict_goal(p0, k_cmd[None])
                        with torch.amp.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                        ):
                            pr_m, pr_a, pr_b = world.rollout_twin(
                                p0.expand(64, -1, -1), vel0.expand(64, -1, -1), cands_t, mask_t
                            )
                        p_end = pr_m[:, -1].float()
                        t_key = lg.encode_transition(p0.expand(64, -1, -1), p_end).float()
                        # Unsupervised 360-degree rollout-ring centering removes static scene bias (zero text/labels!)
                        t_c = F.normalize(t_key - t_key.mean(dim=0, keepdim=True), dim=-1)
                        scale = lg.logit_scale.exp().clamp(1.0, 50.0)
                        lang_score = (t_c * F.normalize(k_cmd[None].float(), dim=-1)).sum(
                            dim=-1
                        ) * scale
                        goal_dist = (p_end - p_goal_hat).square().mean(dim=(1, 2))
                        epistemic = (pr_a.float() - pr_b.float()).square().mean(dim=(1, 2, 3))
                        total_score = lang_score - 0.5 * goal_dist - 0.5 * epistemic
                        best_k = int(total_score.argmax().item())
                        act_blk = cands_np[best_k, 0, :, :2]
                        for step_a in act_blk:
                            _, _, _, _, info = sim.step(step_a.astype(np.float64))
                            end_pos = np.asarray(info["proprio"][:2], dtype=np.float32)
                        cur_rgb = sim.render()

                    delta = end_pos - start_pos
                    norm = float(np.linalg.norm(delta))
                    proj = float(np.dot(delta, dir_vecs[target_d]))
                    cos = proj / max(norm, 1e-6)
                    disp_proj.append(proj)
                    cos_scores.append(cos)
                    pred_d = int(np.argmax([np.dot(delta, v) for v in dir_vecs]))
                    if pred_d == target_d and norm > 2.0:
                        aligned_hits += 1
                return dict(
                    trials=n_trials,
                    direction_acc_pct=round(100.0 * aligned_hits / max(1, n_trials), 2),
                    mean_cosine=round(float(np.mean(cos_scores)), 4),
                    mean_signed_proj_px=round(float(np.mean(disp_proj)), 2),
                )
            finally:
                close_env(sim)

        res = {
            "model": a.eval_spoken_control.stem,
            "sha256": bundle.info["sha256"],
            "zero_shot_real_human_speech": run_condition("zero_shot_speech"),
            "text_oracle": run_condition("text_oracle"),
            "wrong_opposite_speech_control": run_condition("wrong_speech_control"),
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("=== LIVE CLOSED-LOOP ZERO-SHOT SPOKEN CONTROL (TWOROOM) ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval-control", type=Path)
    g.add_argument("--eval-spoken-control", type=Path)
    p.add_argument("--v5-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_omni.pt"))
    p.add_argument("--v6-world", type=Path, default=Path("models/multimodal/fiber_v6_world.pt"))
    p.add_argument(
        "--v6-video-lang", type=Path, default=Path("models/multimodal/fiber_v6_video_lang.pt")
    )
    p.add_argument("--v6-tactile", type=Path, default=Path("models/multimodal/fiber_v6_tactile.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--cohort", default="dev")
    p.add_argument("--method", default="v6_sys12_hybrid", choices=METHODS)
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--k-samples", type=int, default=384)
    p.add_argument("--cem-rounds", type=int, default=3)
    p.add_argument("--base-horizon", type=int, default=6)
    p.add_argument("--retry-horizon", type=int, default=8)
    p.add_argument("--lam-u", type=float, default=0.25)
    p.add_argument("--lam-critic", type=float, default=0.04)
    p.add_argument("--lam-hier", type=float, default=0.12)
    p.add_argument("--w-term", type=float, default=0.12)
    p.add_argument("--sys1-conf-thresh", type=float, default=0.65)
    p.add_argument("--sys1-u-thresh", type=float, default=0.018)
    p.add_argument("--sys1-prog-frac", type=float, default=0.06)
    p.add_argument("--speech-tar", type=Path, default=Path("sources/speech_commands_v0.02.tar.gz"))
    p.add_argument("--speech-npz", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.merge:
        do_merge(a)
    elif a.eval_control:
        do_eval_control(a)
    elif a.eval_spoken_control:
        do_eval_spoken_control(a)


if __name__ == "__main__":
    main()
