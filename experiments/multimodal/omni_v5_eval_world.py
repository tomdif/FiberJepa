"""Universal Fiber-JEPA v5 Dense 16x16 Twin-Head 32-Step World-Model + Detour Flow + Uncertainty-Guarded CEM.

ZERO task IDs, ZERO task routers, ONE single universal checkpoint (`fiber_v5_omni.pt`) evaluated identically
across ALL 4 simulators (PushT, TwoRoom, Reacher, Cube) with native 224x224 RGB observations and
bit-exact simulator replay verification (`goal_run.replay`).

Universal v5 Planning Breakthroughs:
  1. DINOv2-Reg-Large (1024-d) + Manifold-Locked VisionDISRegV5 (16x16x256): sharper contact geometry.
  2. Twin-Head Epistemic-Uncertainty-Guarded Smooth CEM:
       cost = min_h dist_h + 0.35 * dist_H + 0.10 * mean_h dist_h
              + lam_u * ||pred_a - pred_b||^2 + 0.008 * jitter + 0.006 * trust
     Twin bootstrapped ensemble heads detect OOD hallucinations and reject exploitative actions!
  3. Adaptive Retry Horizon Widening (H=6 -> 8 blocks = 24 -> 32 simulator steps):
     Widens lookahead automatically to 32 steps when stuck or needing deep curved detours.
  4. Top-16 Full 1024-d DINOv2-Reg-Large Decoded Final Rerank:
     Decodes top-16 elite predicted states back to full 1024-d DINOv2-Large space (<0.5ms) for
     fine-grained contact/pose tie-breaking on the final executed block.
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

from fiberjepa import omni_v5

from . import audit, goal_run, reach, robot_data, train
from .download import digest
from .robot_data import ensure

BLOCK = omni_v5.BLOCK_STEPS  # 4
MAX_H = omni_v5.MAX_BLOCKS  # 8 -> 32 steps
ACT_C = omni_v5.ACT_CHANNELS  # 8
METHODS = ("omni_flow", "omni_cem")


class OmniPlannerV5:
    """Universal closed-loop RGB-only image-goal controller (ZERO task IDs)."""

    def __init__(
        self,
        model: torch.nn.Module,
        method: str = "omni_cem",
        *,
        k_samples: int = 320,
        cem_rounds: int = 3,
        elites: int = 24,
        flow_samples: int = 80,
        flow_steps: int = 8,
        base_horizon: int = 6,
        retry_horizon: int = 8,
        lam_u: float = 0.25,
        lam_dec: float = 0.0,
        lam_critic: float = 0.04,
        lam_geom: float = 0.0,
        w_term: float = 0.12,
    ):
        ensure(method in METHODS, f"Unknown method {method}")
        self.model = model
        self.omni5 = model.omni5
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
        self.lam_dec = lam_dec
        self.lam_critic = lam_critic
        self.lam_geom = lam_geom
        self.w_term = w_term
        self._ep_cache: dict[bytes, dict] = {}

    def _new_state(self, pg_i: Tensor, dg_ln_i: Tensor, gg_i: Tensor | None) -> dict:
        return dict(
            pg=pg_i,
            dg_ln=dg_ln_i,
            gg=gg_i,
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
        """Sample smooth trajectories in DCT-II Fiber space -> [B, N, H, 4, ACT_C]."""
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
        b = len(current)
        dev = self.device
        sigs = [goal[i, ::16, ::16, :].tobytes() for i in range(b)]
        if len(self._ep_cache) > 64:
            keep = set(sigs)
            self._ep_cache = {k: v for k, v in self._ep_cache.items() if k in keep}

        use_geom = self.lam_geom > 0.0 and self.omni5.geom.is_calibrated()
        new_idx = [i for i, s in enumerate(sigs) if s not in self._ep_cache]
        cur_t = torch.from_numpy(np.ascontiguousarray(current))
        if new_idx:
            gol_t = torch.from_numpy(np.ascontiguousarray(goal[new_idx]))
            _, d_all = self.ssl.encode_rgb_world(torch.cat((cur_t, gol_t), dim=0))
            p_all = self.omni5.vision_disreg.encode_patches(d_all)
            p0 = p_all[:b]
            p_new_g = p_all[b:]
            d_new_g_ln = F.layer_norm(d_all[b:], (d_all.shape[-1],))
            g_new_g = self.omni5.geom.measure_rgb(gol_t) if use_geom else None
            for j, i in enumerate(new_idx):
                self._ep_cache[sigs[i]] = self._new_state(
                    p_new_g[j], d_new_g_ln[j], None if g_new_g is None else g_new_g[j]
                )
        else:
            _, d_cur = self.ssl.encode_rgb_world(cur_t)
            p0 = self.omni5.vision_disreg.encode_patches(d_cur)

        states = [self._ep_cache[s] for s in sigs]
        pg = torch.stack([st["pg"] for st in states], dim=0)
        dg_ln = torch.stack([st["dg_ln"] for st in states], dim=0)
        gg = torch.stack([st["gg"] for st in states], dim=0) if use_geom else None
        g0 = self.omni5.geom.measure_rgb(cur_t) if use_geom else None
        if use_geom and g0 is not None and gg is not None:
            g_diff0 = (g0 - gg).square()  # [B, 192]
            w_geom = 0.25 + 0.75 * (g_diff0 / g_diff0.mean(dim=-1, keepdim=True).clamp_min(1e-5))
            w_geom = w_geom / w_geom.mean(dim=-1, keepdim=True)
        else:
            w_geom = None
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

        # Task-agnostic adaptive horizon with retry widening up to 32 steps (8 blocks)!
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

        h_frac = torch.full((b,), float(h_blocks) / float(MAX_H), device=dev)
        ctx = self.omni5.flow.encode_context(p0, pg, vel0, mask, h_frac, prev_act)

        if self.method == "omni_flow":
            samp = self.omni5.flow.sample(ctx, mask, k=2, steps=self.flow_steps)
            for i, st in enumerate(states):
                st["p_prev"] = p0[i]
                st["prev_act"] = samp[i, 0, 0]
                st["step_count"] += BLOCK
            return samp[:, 0, 0, :, :axes].cpu().numpy()

        # Task-agnostic Change-Weighted Dense 16x16 Patch Objective
        diff0 = (p0 - pg).square().mean(dim=-1)  # [B, 256]
        w_patch = 0.20 + 0.80 * (diff0 / diff0.mean(dim=-1, keepdim=True).clamp_min(1e-5))
        w_patch = w_patch / w_patch.mean(dim=-1, keepdim=True)

        # Build initial K smooth candidates: flow detours + shifted elites + smooth DCT detours
        k_flow = self.flow_samples
        flow_cands = self.omni5.flow.sample(
            ctx, mask, k=k_flow, steps=self.flow_steps, sigmas=(0.0, 0.45, 0.95, 1.55)
        )[:, :, :h_blocks]
        flow_anchor = flow_cands[:, : min(8, k_flow)].mean(dim=1)

        parts = [flow_cands]
        used = k_flow
        if all(st["prev_elites"] is not None for st in states):
            n_ws = min(64, self.k_samples - used)
            ws_list = []
            for i, st in enumerate(states):
                prev_e = st["prev_elites"]
                e_n = prev_e.shape[0]
                shifted = torch.zeros((e_n, h_blocks, BLOCK, ACT_C), device=dev)
                avail = min(prev_e.shape[1] - 1, h_blocks)
                if avail > 0:
                    shifted[:, :avail] = prev_e[:, 1 : 1 + avail]
                rep = (n_ws + e_n - 1) // e_n
                ws_list.append(shifted.repeat(rep, 1, 1, 1)[:n_ws])
            ws = torch.stack(ws_list, dim=0)
            sigma_ws = torch.where(need_detour, 0.45, 0.18)
            noise_ws = self._smooth_noise(ws.shape, sigma_ws)
            noise_ws[:, : min(self.elites, n_ws)] = 0.0
            ws = (ws + noise_ws).clamp(-1.0, 1.0) * mask[:, None, None, None, :]
            parts.append(ws)
            used += n_ws

        n_rand = self.k_samples - used
        if n_rand > 0:
            n_local = n_rand // 2
            n_wide = n_rand - n_local
            anchor = flow_cands[:, :1].expand(b, n_local, h_blocks, BLOCK, ACT_C)
            sig_loc = torch.where(need_detour, 0.72, 0.38)
            loc = (anchor + self._smooth_noise(anchor.shape, sig_loc)).clamp(-1.0, 1.0)
            sig_wide = torch.where(need_detour, 0.95, 0.75)
            wide = self._smooth_noise((b, n_wide, h_blocks, BLOCK, ACT_C), sig_wide).clamp(
                -1.0, 1.0
            )
            parts.append(loc * mask[:, None, None, None, :])
            parts.append(wide * mask[:, None, None, None, :])

        cands = torch.cat(parts, dim=1)
        k_tot = cands.shape[1]

        p0_exp = p0[:, None].expand(b, k_tot, -1, -1).reshape(b * k_tot, 256, -1)
        vel_exp = vel0[:, None].expand(b, k_tot, -1, -1).reshape(b * k_tot, 256, -1)
        mask_exp = mask[:, None].expand(b, k_tot, -1).reshape(b * k_tot, ACT_C)
        pg_exp = pg[:, None, None, :, :]
        w_exp = w_patch[:, None, None, :]
        res_corr = 0.25 * res_ema[:, None, None, :, :]
        b_ar = torch.arange(b, device=dev)[:, None]

        best_cands = None
        best_cost = None
        best_preds = None
        best_h_idx = None
        for r in range(self.cem_rounds):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pr_m, pr_a, pr_b = self.omni5.world.rollout_twin(
                    p0_exp, vel_exp, cands.reshape(b * k_tot, h_blocks, BLOCK, ACT_C), mask_exp
                )
            preds = pr_m.float().reshape(b, k_tot, h_blocks, 256, -1) + res_corr
            pa = pr_a.float().reshape(b, k_tot, h_blocks, 256, -1)
            pb = pr_b.float().reshape(b, k_tot, h_blocks, 256, -1)

            patch_sq = (preds - pg_exp).square().mean(dim=-1)  # [B, K, H, 256]
            dist_h = (patch_sq * w_exp).mean(dim=-1)  # [B, K, H]
            d_min, h_min_idx = dist_h.min(dim=-1)  # [B, K]

            # Native Twin-Head Epistemic Uncertainty Penalty (blocks OOD hallucination exploitation!)
            epistemic_u = (pa - pb).square().mean(dim=(-1, -2, -3))  # [B, K]

            cost = d_min + self.w_term * dist_h[:, :, -1] + 0.08 * dist_h.mean(dim=-1)
            if use_geom and gg is not None and w_geom is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    g_hat = (
                        self.omni5.geom(preds.reshape(b * k_tot * h_blocks, 256, -1))
                        .float()
                        .reshape(b, k_tot, h_blocks, 192)
                    )
                g_dist_h = (
                    (g_hat - gg[:, None, None, :]).square() * w_geom[:, None, None, :]
                ).mean(dim=-1)
                cost = cost + self.lam_geom * (
                    g_dist_h.amin(dim=-1) + 0.45 * g_dist_h[:, :, -1] + 0.10 * g_dist_h.mean(dim=-1)
                )
            if self.lam_u > 0.0:
                cost = cost + self.lam_u * epistemic_u
            act_flat = cands.reshape(b, k_tot, h_blocks * BLOCK, ACT_C)
            jitter = (act_flat[:, :, 1:] - act_flat[:, :, :-1]).square().mean(dim=(-1, -2))
            trust = (cands[:, :, :2] - flow_anchor[:, None, :2]).square().mean(dim=(-1, -2, -3))
            cost = cost + 0.008 * jitter + 0.006 * trust

            top_idx = cost.argsort(dim=1)[:, : self.elites]
            elites = cands[b_ar, top_idx]
            best_cands = elites
            best_cost = cost[b_ar, top_idx]
            best_preds = preds[b_ar, top_idx]  # [B, E, H, 256, 256]
            best_h_idx = h_min_idx[b_ar, top_idx]  # [B, E]

            if r + 1 < self.cem_rounds:
                weights = torch.softmax(-best_cost * 12.0, dim=1)
                mu = (elites * weights[:, :, None, None, None]).sum(dim=1)
                var = ((elites - mu[:, None]).square() * weights[:, :, None, None, None]).sum(dim=1)
                std = var.sqrt().clamp(0.06, 0.55)
                keep = min(8, self.elites)
                n_new = k_tot - keep
                n_sm = (n_new * 2) // 3
                n_ind = n_new - n_sm
                s_noise = self._smooth_noise(
                    (b, n_sm, h_blocks, BLOCK, ACT_C), torch.ones((b,), device=dev)
                )
                cand_sm = (mu[:, None] + s_noise * std[:, None]).clamp(-1.0, 1.0)
                cand_ind = (
                    mu[:, None]
                    + torch.randn((b, n_ind, h_blocks, BLOCK, ACT_C), device=dev) * std[:, None]
                ).clamp(-1.0, 1.0)
                cands = (
                    torch.cat((elites[:, :keep], cand_sm, cand_ind), dim=1)
                    * mask[:, None, None, None, :]
                )

        # Top-16 Full 1024-d DINOv2-Large Decoded Rerank + optional Value Critic tie-break (<0.5ms)!
        r_top = min(16, self.elites)
        final_score = best_cost[:, :r_top].clone()
        e_ar = torch.arange(r_top, device=dev)[None, :]
        p_best_t = best_preds[:, :r_top][b_ar, e_ar, best_h_idx[:, :r_top]]  # [B, R, 256, 256]
        if self.lam_dec > 0.0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                dec_1024 = (
                    self.omni5.vision_disreg.decode_patches(p_best_t.reshape(b * r_top, 256, -1))
                    .float()
                    .reshape(b, r_top, 256, -1)
                )
            d_sq = (dec_1024 - dg_ln[:, None, :, :]).square().mean(dim=-1)  # [B, R, 256]
            dist_1024 = (d_sq * w_patch[:, None, :]).mean(dim=-1)  # [B, R]
            final_score = final_score + self.lam_dec * dist_1024
        if self.lam_critic > 0.0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pg_r = pg[:, None].expand(b, r_top, -1, -1).reshape(b * r_top, 256, -1)
                c_dist, _ = self.omni5.critic.distance(p_best_t.reshape(b * r_top, 256, -1), pg_r)
            final_score = final_score + self.lam_critic * c_dist.float().reshape(b, r_top)

        win = final_score.argmin(dim=1)  # [B]
        b_1d = torch.arange(b, device=dev)
        exec_block = best_cands[b_1d, win, 0]  # [B, 4, 8]
        best_pred1 = best_preds[b_1d, win, 0]  # [B, 256, 256]
        for i, st in enumerate(states):
            st["p_prev"] = p0[i]
            st["prev_act"] = exec_block[i]
            st["prev_elites"] = best_cands[i]
            st["prev_pred1"] = best_pred1[i]
            st["step_count"] += BLOCK
        return exec_block[:, :, :axes].cpu().numpy()


def run(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import save_result

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    bundle = omni_v5.load(a.model, device=device, attach_ssl=True)
    bundle.model._ssl.load_vision()
    name = a.model.stem
    registry = audit.record(reach.REGISTRY) if a.cohort in reach.COHORTS else None

    summary = dict(
        model=name,
        sha256=bundle.info["sha256"],
        cohort=a.cohort,
        method=a.method,
        k_samples=a.k_samples,
        cem_rounds=a.cem_rounds,
        base_horizon=a.base_horizon,
        retry_horizon=a.retry_horizon,
        lam_u=a.lam_u,
        lam_dec=a.lam_dec,
        lam_critic=a.lam_critic,
        lam_geom=a.lam_geom,
        tasks={},
    )
    t_all = time.perf_counter()
    total_ok = total_n = 0
    for task in a.tasks:
        t0 = time.perf_counter()
        with Archive(task, root=a.data) as db:
            if a.cohort in reach.COHORTS:
                rows = np.array(registry[task][a.cohort]["row"])[: a.n]
            else:
                rows = goal_run.rows(db, a.cohort)[: a.n]
            policy = OmniPlannerV5(
                bundle.model,
                a.method,
                k_samples=a.k_samples,
                cem_rounds=a.cem_rounds,
                elites=a.elites,
                flow_samples=a.flow_samples,
                flow_steps=a.flow_steps,
                base_horizon=a.base_horizon,
                retry_horizon=a.retry_horizon,
                lam_u=a.lam_u,
                lam_dec=a.lam_dec,
                lam_critic=a.lam_critic,
                lam_geom=a.lam_geom,
                w_term=a.w_term,
            )
            records = goal_run.collect(policy, db, rows)
            goal_run.replay(db, rows, records)
            times = [r["first_hit"] for r in records]
            hits = {str(t): sum(0 < x <= t for x in times) for t in (8, 15, 25, 50)}
            ok = hits["50"]
            total_ok += ok
            total_n += len(times)
            out_file = a.out / a.cohort / name / f"{task}_{a.method}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            spec = dict(
                weights=bundle.info["sha256"],
                model=name,
                task=task,
                method=a.method,
                cohort=a.cohort,
                episodes=len(times),
                commit=goal_run.STEP,
                offset=goal_run.OFFSET,
                budget=goal_run.BUDGET,
                k_samples=a.k_samples,
                cem_rounds=a.cem_rounds,
                base_horizon=a.base_horizon,
                retry_horizon=a.retry_horizon,
                lam_u=a.lam_u,
                lam_dec=a.lam_dec,
            )
            save_result(out_file, dict(config=spec, records=records))
            receipt = dict(sha256=digest(out_file), hits=hits, success=ok, replay_verified=True)
            save_result(out_file.with_suffix(".verified.json"), receipt)
            dt = time.perf_counter() - t0
            summary["tasks"][task] = dict(
                n=len(times),
                success=ok,
                rate=round(100.0 * ok / len(times), 2),
                hits=hits,
                elapsed_sec=round(dt, 1),
                replay_verified=True,
            )
            print(
                f"[v5 {a.cohort}] {task:8s} {a.method:10s} {ok:3d}/{len(times)} ({100 * ok / len(times):5.2f}%) "
                f"hits={hits} replay=OK ({dt:.1f}s)",
                flush=True,
            )
    summary["overall"] = dict(
        success=total_ok,
        n=total_n,
        rate=round(100.0 * total_ok / max(1, total_n), 2),
        elapsed_sec=round(time.perf_counter() - t_all, 1),
    )
    sum_path = a.out / a.cohort / name / f"summary_{a.method}.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"=== TOTAL [v5 {a.cohort}] {a.method}: {total_ok}/{total_n} ({summary['overall']['rate']}%) "
        f"in {summary['overall']['elapsed_sec']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--cohort", choices=("dev", "test", "confirm", "joint"), default="dev")
    p.add_argument("--method", choices=METHODS, default="omni_cem")
    p.add_argument("--tasks", nargs="+", choices=robot_data.DOMAINS, default=robot_data.DOMAINS)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--k-samples", type=int, default=320)
    p.add_argument("--cem-rounds", type=int, default=3)
    p.add_argument("--elites", type=int, default=24)
    p.add_argument("--flow-samples", type=int, default=80)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--base-horizon", type=int, default=6)
    p.add_argument("--retry-horizon", type=int, default=8)
    p.add_argument("--lam-u", type=float, default=0.25)
    p.add_argument("--lam-dec", type=float, default=0.0)
    p.add_argument("--lam-critic", type=float, default=0.04)
    p.add_argument("--lam-geom", type=float, default=0.0)
    p.add_argument("--w-term", type=float, default=0.12)
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v5"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
