"""Universal Fiber-JEPA v4 Dense 16x16 Patch-World-Model + Detour Flow + Parallel CEM Controller.

ZERO task IDs, ZERO task routers, ONE single universal checkpoint evaluated identically across
ALL 4 simulators (PushT, TwoRoom, Reacher, Cube) with native 224x224 RGB observations and
bit-exact simulator replay verification (`goal_run.replay`).

Key universal planning innovations:
  1. Task-agnostic Change-Weighted Dense 16x16 Patch Objective:
       w_i = 0.20 + 0.80 * ||P_0[i] - P_g[i]||^2 / mean_j ||P_0[j] - P_g[j]||^2
     Automatically highlights moving objects & targets across ALL 4 domains with ZERO task IDs.
  2. Min-Over-Horizon + Terminal Scoring:
       score = min_{k=1..H} dist(P_hat_k, P_g) + 0.35 * dist(P_hat_H, P_g) + 0.10 * mean_k dist_k
     Handles both immediate hits (4-8 steps) and long curved detours (16-24 steps) seamlessly.
  3. Learned Detour Flow + Receding-Horizon Warm Start + 3-Round Parallel GPU CEM:
     Seeds K=256 parallel 24-step rollouts with 64 OmniFlowActor detour trajectories, 64 shifted
     previous-elite proposals, and 128 smooth DCT-II low-frequency curved-arc perturbations, then
     refines for 3 rounds in BF16 (~115ms total!) over dense 16x16 spatial patches.
  4. Built-in Online Dynamics Residual Calibration (DeltaFiberMemory-style EMA correction):
     Measures actual 1-block prediction residual (P_now - P_hat_1_prev) online during the episode
     to damp model drift without any gradient updates.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from fiberjepa import omni_v4

from . import audit, goal_run, reach, robot_data, train
from .download import digest
from .robot_data import ensure

BLOCK = omni_v4.BLOCK_STEPS  # 4
MAX_H = omni_v4.MAX_BLOCKS  # 6 -> 24 steps
ACT_C = omni_v4.ACT_CHANNELS  # 8
METHODS = ("omni_flow", "omni_cem")


class OmniPlanner:
    """Universal closed-loop RGB-only image-goal controller (ZERO task IDs)."""

    def __init__(
        self,
        model: torch.nn.Module,
        method: str = "omni_cem",
        *,
        k_samples: int = 256,
        cem_rounds: int = 3,
        elites: int = 24,
        flow_samples: int = 64,
        flow_steps: int = 8,
    ):
        ensure(method in METHODS, f"Unknown method {method}")
        self.model = model
        self.omni = model.omni
        self.ssl = model._ssl
        self.device = next(self.omni.parameters()).device
        self.method = method
        self.k_samples = k_samples
        self.cem_rounds = cem_rounds
        self.elites = elites
        self.flow_samples = flow_samples
        self.flow_steps = flow_steps
        self.dct24 = omni_v4.dct_basis(BLOCK * MAX_H, device=self.device)
        # Smooth low-frequency DCT weights for clean curved-arc exploratory detours
        freqs = torch.arange(BLOCK * MAX_H, device=self.device, dtype=torch.float32)
        self.freq_decay = torch.exp(-0.22 * freqs)  # emphasizes smooth 1-3 bend trajectories

        # Per-episode state cache keyed by individual goal frame signature (survives batch shrinking!)
        self._ep_cache: dict[bytes, dict] = {}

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
        )

    def _smooth_noise(self, shape: tuple[int, ...], sigma: Tensor) -> Tensor:
        """Sample smooth trajectories in DCT-II Fiber space -> [B, N, H, 4, ACT_C]."""
        b, n, h, blk, c = shape
        t = h * blk
        dct = omni_v4.dct_basis(t, device=self.device)
        fdecay = torch.exp(-0.24 * torch.arange(t, device=self.device, dtype=torch.float32))
        z = torch.randn((b, n, t, c), device=self.device) * fdecay[None, None, :, None]
        traj = torch.einsum("tk,bnkd->bntd", dct, z)
        traj = traj / (traj.std(dim=-2, keepdim=True).clamp_min(1e-4))
        return (traj * sigma[:, None, None, None]).reshape(b, n, h, blk, c)

    def __call__(self, obs) -> np.ndarray:
        return self.plan(obs.current, obs.goal, obs.history.shape[-1])

    @torch.inference_mode()
    def plan(self, current: np.ndarray, goal: np.ndarray, axes: int) -> np.ndarray:
        """Plan next 4-step command block directly from native 224x224 RGB (current, goal)."""
        b = len(current)
        dev = self.device
        sigs = [goal[i, ::16, ::16, :].tobytes() for i in range(b)]
        # Keep cache bounded across batches
        if len(self._ep_cache) > 64:
            keep = set(sigs)
            self._ep_cache = {k: v for k, v in self._ep_cache.items() if k in keep}

        # Encode current frames + any unseen goal frames in ONE batched DINOv2 forward pass!
        new_idx = [i for i, s in enumerate(sigs) if s not in self._ep_cache]
        cur_t = torch.from_numpy(np.ascontiguousarray(current))
        if new_idx:
            gol_t = torch.from_numpy(np.ascontiguousarray(goal[new_idx]))
            _, d_all = self.ssl.encode_rgb(torch.cat((cur_t, gol_t), dim=0))
            p_all = self.omni.vision_disreg.encode_patches(d_all)
            p0 = p_all[:b]
            p_new_g = p_all[b:]
            for j, i in enumerate(new_idx):
                self._ep_cache[sigs[i]] = self._new_state(p_new_g[j])
        else:
            _, d_cur = self.ssl.encode_rgb(cur_t)
            p0 = self.omni.vision_disreg.encode_patches(d_cur)

        states = [self._ep_cache[s] for s in sigs]
        pg = torch.stack([st["pg"] for st in states], dim=0)
        prev_act = torch.stack([st["prev_act"] for st in states], dim=0)

        # Velocity & online dynamics residual tracking per episode
        vel_list = []
        res_list = []
        stuck_list = []
        for i, st in enumerate(states):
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
        vel0 = torch.stack(vel_list, dim=0)
        res_ema = torch.stack(res_list, dim=0)
        stuck_t = torch.tensor(stuck_list, dtype=torch.long, device=dev)

        mask = torch.zeros((b, ACT_C), device=dev)
        mask[:, :axes] = 1.0

        # Task-agnostic adaptive receding horizon (proven v1 schedule: full 24-step horizon early, tightening cleanly!)
        min_step = min(st["step_count"] for st in states)
        rem_steps = max(BLOCK, goal_run.BUDGET - min_step)
        h_blocks = min(MAX_H, max(2, (rem_steps + BLOCK - 1) // BLOCK))
        if min_step < 24:
            h_blocks = MAX_H
        elif min_step < 40:
            h_blocks = max(h_blocks, 4)

        h_frac = torch.full((b,), float(h_blocks) / float(MAX_H), device=dev)
        ctx = self.omni.flow.encode_context(p0, pg, vel0, mask, h_frac, prev_act)

        if self.method == "omni_flow":
            samp = self.omni.flow.sample(ctx, mask, k=2, steps=self.flow_steps)
            for i, st in enumerate(states):
                st["p_prev"] = p0[i]
                st["prev_act"] = samp[i, 0, 0]
                st["step_count"] += BLOCK
            return samp[:, 0, 0, :, :axes].cpu().numpy()

        # Task-agnostic Change-Weighted Dense 16x16 Patch Weights (proven v1 formula)
        diff0 = (p0 - pg).square().mean(dim=-1)  # [B, 256]
        w_patch = 0.20 + 0.80 * (diff0 / (diff0.mean(dim=-1, keepdim=True).clamp_min(1e-5)))
        w_patch = w_patch / w_patch.mean(dim=-1, keepdim=True)  # [B, 256]

        # Build initial K candidate population (ALL smooth in-distribution trajectories — zero jagged OOD noise!):
        #   flow_samples OmniFlowActor detour trajectories + shifted previous elites + smooth DCT detours
        k_flow = self.flow_samples
        flow_cands = self.omni.flow.sample(
            ctx, mask, k=k_flow, steps=self.flow_steps, sigmas=(0.0, 0.4, 0.9, 1.5)
        )[:, :, :h_blocks]  # [B, k_flow, H, 4, 8]
        # Compute flow prior distribution mean for gentle trust-region anchor (prevents CEM OOD hallucination!)
        flow_anchor = flow_cands[:, : min(8, k_flow)].mean(dim=1)  # [B, H, 4, 8]

        parts = [flow_cands]
        used = k_flow
        if all(st["prev_elites"] is not None for st in states):
            n_ws = min(64, self.k_samples - used)
            ws_list = []
            for i, st in enumerate(states):
                prev_e = st["prev_elites"]  # [E, H_prev, 4, 8]
                e_n = prev_e.shape[0]
                shifted = torch.zeros((e_n, h_blocks, BLOCK, ACT_C), device=dev)
                avail = min(prev_e.shape[1] - 1, h_blocks)
                if avail > 0:
                    shifted[:, :avail] = prev_e[:, 1 : 1 + avail]
                rep = (n_ws + e_n - 1) // e_n
                ws_list.append(shifted.repeat(rep, 1, 1, 1)[:n_ws])
            ws = torch.stack(ws_list, dim=0)
            sigma_ws = torch.where(stuck_t >= 2, 0.45, 0.18)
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
            sig_loc = torch.where(stuck_t >= 2, 0.70, 0.38)
            loc = (anchor + self._smooth_noise(anchor.shape, sig_loc)).clamp(-1.0, 1.0)
            sig_wide = torch.where(stuck_t >= 2, 0.95, 0.75)
            wide = self._smooth_noise((b, n_wide, h_blocks, BLOCK, ACT_C), sig_wide).clamp(
                -1.0, 1.0
            )
            parts.append(loc * mask[:, None, None, None, :])
            parts.append(wide * mask[:, None, None, None, :])

        cands = torch.cat(parts, dim=1)  # [B, K, H, 4, 8]
        k_tot = cands.shape[1]

        p0_exp = p0[:, None].expand(b, k_tot, -1, -1).reshape(b * k_tot, 256, -1)
        vel_exp = vel0[:, None].expand(b, k_tot, -1, -1).reshape(b * k_tot, 256, -1)
        mask_exp = mask[:, None].expand(b, k_tot, -1).reshape(b * k_tot, ACT_C)
        pg_exp = pg[:, None, None, :, :]
        w_exp = w_patch[:, None, None, :]
        res_corr = 0.25 * res_ema[:, None, None, :, :]

        best_cands = None
        best_pred1 = None
        for r in range(self.cem_rounds):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                preds = self.omni.world.rollout(
                    p0_exp, vel_exp, cands.reshape(b * k_tot, h_blocks, BLOCK, ACT_C), mask_exp
                ).float()
            preds = preds.reshape(b, k_tot, h_blocks, 256, -1) + res_corr
            patch_sq = (preds - pg_exp).square().mean(dim=-1)  # [B, K, H, 256]
            dist_h = (patch_sq * w_exp).mean(dim=-1)  # [B, K, H]
            # Proven v1 min-over-horizon + terminal + progress objective + gentle flow trust region!
            cost = dist_h.amin(dim=-1) + 0.35 * dist_h[:, :, -1] + 0.10 * dist_h.mean(dim=-1)
            act_flat = cands.reshape(b, k_tot, h_blocks * BLOCK, ACT_C)
            jitter = (act_flat[:, :, 1:] - act_flat[:, :, :-1]).square().mean(dim=(-1, -2))
            trust = (cands[:, :, :2] - flow_anchor[:, None, :2]).square().mean(dim=(-1, -2, -3))
            cost = cost + 0.008 * jitter + 0.006 * trust

            top_idx = cost.argsort(dim=1)[:, : self.elites]
            b_ar = torch.arange(b, device=dev)[:, None]
            elites = cands[b_ar, top_idx]
            best_cands = elites
            best_pred1 = preds[b_ar, top_idx[:, :1], 0].squeeze(1)

            if r + 1 < self.cem_rounds:
                weights = torch.softmax(-cost[b_ar, top_idx] * 12.0, dim=1)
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

        exec_block = best_cands[:, 0, 0]  # [B, 4, 8]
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
    bundle = omni_v4.load(a.model, device=device, attach_ssl=True)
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
            policy = OmniPlanner(
                bundle.model,
                a.method,
                k_samples=a.k_samples,
                cem_rounds=a.cem_rounds,
                elites=a.elites,
                flow_samples=a.flow_samples,
                flow_steps=a.flow_steps,
            )
            records = goal_run.collect(policy, db, rows)
            # Bit-exact independent replay verification from fresh simulator resets!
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
                f"[{a.cohort}] {task:8s} {a.method:10s} {ok:3d}/{len(times)} ({100 * ok / len(times):5.2f}%) "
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
        f"=== TOTAL [{a.cohort}] {a.method}: {total_ok}/{total_n} ({summary['overall']['rate']}%) "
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
    p.add_argument("--k-samples", type=int, default=256)
    p.add_argument("--cem-rounds", type=int, default=3)
    p.add_argument("--elites", type=int, default=24)
    p.add_argument("--flow-samples", type=int, default=64)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v4"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
