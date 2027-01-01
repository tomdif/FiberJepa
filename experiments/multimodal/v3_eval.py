"""Evaluate Universal Fiber-JEPA v3 (FB-JEPA) on 4-simulator RGB-only image-goal reaching."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.signals import CHANNELS
from fiberjepa import v3

from . import audit, goal_plans, goal_run, reach, robot_data, train
from .robot_data import ensure

METHODS = ("v3_flow", "v3_djepa", "v3_h_djepa", "v2_guarded")


class FBJepaPolicy:
    """Universal closed-loop controller: 16x16 fiber + H-JEPA subgoals + 2-hop + D-JEPA + DeltaMemory."""

    def __init__(self, model, method: str, *, k: int = 32, steps: int = 6):
        ensure(method in METHODS, f"Unknown method {method}")
        self.model = model
        self.device = next(model.parameters()).device
        self.method = method
        self.k = k
        self.steps = steps
        self._last_z = None
        self._last_pred4 = None
        self._last_coeff = None
        self._last_mask = None
        self._stuck = None
        self._delta_state = None
        self._delta_ema = None

    def _reset_episode(self, b: int):
        self._last_z = None
        self._last_pred4 = None
        self._last_coeff = None
        self._last_mask = None
        self._stuck = torch.zeros(b, dtype=torch.long, device=self.device)
        self._delta_state, self._delta_ema = self.model.v3.delta_mem.init_latent_state(
            b, self.device
        )

    @torch.inference_mode()
    def plan(self, current: np.ndarray, goal: np.ndarray, axes: int) -> np.ndarray:
        x = torch.from_numpy(goal_plans.frame(current)).to(self.device)
        y = torch.from_numpy(goal_plans.frame(goal)).to(self.device)
        b = len(x)
        h = self.model.horizon
        v = self.model.v3

        mem0, z0, kp8_0, kp16_0, desc16_0, _, _ = v3.observe_v3(self.model, x)
        memg, zg, kp8_g, kp16_g, desc16_g, _, _ = v3.observe_v3(self.model, y)

        mask = z0.new_zeros((b, CHANNELS))
        mask[:, :axes] = 1.0
        ctx_base = h.context(z0, zg, mem0.slots, memg.slots, kp8_0, kp8_g, mask)
        ctx = ctx_base + v.kp16_bonus(kp16_0, kp16_g, desc16_0, desc16_g)

        if self.method == "v3_flow":
            return h.sample_plans(ctx, axes, k=1, steps=self.steps, heun=True)[:, 0].cpu().numpy()

        # Episode state tracking + online DeltaFiberMemory dynamics residual calibration!
        sigma = 1.0
        stalled = torch.zeros(b, dtype=torch.bool, device=self.device)
        if self._last_z is not None and len(self._last_z) == b:
            delta_z = (z0 - self._last_z).norm(dim=-1)
            # Detect new episode batch jump (large discontinuous change) vs real transition
            new_ep = delta_z > 1.15
            if new_ep.all():
                self._reset_episode(b)
            else:
                if self._last_pred4 is not None and self._last_coeff is not None:
                    res4 = z0.float() - self._last_pred4.float()
                    st_new, em_new = v.delta_mem.update_latent(
                        self._delta_state,
                        self._delta_ema,
                        self._last_z,
                        self._last_coeff,
                        self._last_mask,
                        res4,
                    )
                    keep = (~new_ep)[:, None, None]
                    self._delta_state = torch.where(keep, st_new, torch.zeros_like(st_new))
                    self._delta_ema = torch.where(
                        (~new_ep)[:, None], em_new, torch.zeros_like(em_new)
                    )
                self._stuck = torch.where(
                    new_ep,
                    torch.zeros_like(self._stuck),
                    torch.where(delta_z < 0.08, self._stuck + 1, torch.zeros_like(self._stuck)),
                )
                stalled = self._stuck >= 2
                if stalled.any():
                    sigma = 1.6
        else:
            self._reset_episode(b)

        # Build candidate portfolio:
        if self.method == "v3_h_djepa":
            # Hybrid H-JEPA portfolio: k_dir direct-to-goal plans + k_sub subgoal-guided plans!
            k_sub = self.k // 4  # 8 H-JEPA subgoal-guided candidates
            k_dir = self.k - k_sub  # 24 direct Heun portfolio candidates (index 0 = deterministic)
            plans_dir = h.sample_plans(
                ctx, axes, k=k_dir, steps=self.steps, sigma=sigma, portfolio=True, heun=True
            )
            sctx = v.subgoal_context(z0, zg, kp16_0, kp16_g, mask)
            z_subs = v.sample_subgoals(sctx, k=k_sub, steps=4, sigma=0.65 * sigma)  # [B, k_sub, D]
            # Aim Horizon flow toward each latent subgoal (using z_sub for goal embedding)
            z0_s = z0[:, None, :].expand(b, k_sub, -1).reshape(b * k_sub, -1)
            zg_s = z_subs.reshape(b * k_sub, -1)
            sl0_s = (
                mem0.slots[:, None]
                .expand(b, k_sub, -1, -1)
                .reshape(b * k_sub, *mem0.slots.shape[1:])
            )
            slg_s = (
                memg.slots[:, None]
                .expand(b, k_sub, -1, -1)
                .reshape(b * k_sub, *memg.slots.shape[1:])
            )
            kp0_s = kp8_0[:, None].expand(b, k_sub, -1).reshape(b * k_sub, -1)
            kpg_s = kp8_g[:, None].expand(b, k_sub, -1).reshape(b * k_sub, -1)
            m_s = mask[:, None].expand(b, k_sub, -1).reshape(b * k_sub, -1)
            ctx_sub = h.context(z0_s, zg_s, sl0_s, slg_s, kp0_s, kpg_s, m_s)
            plans_sub = h.sample_plans(ctx_sub, axes, k=1, steps=self.steps, heun=True).view(
                b, k_sub, 8, axes
            )
            plans = torch.cat((plans_dir, plans_sub), dim=1)  # [B, K, 8, A]
        else:
            plans = h.sample_plans(
                ctx, axes, k=self.k, steps=self.steps, sigma=sigma, portfolio=True, heun=True
            )

        k_n = plans.shape[1]
        # Single batched world-model call predicting BOTH t+4 (exact commit horizon) and t+8!
        fc = self.model.candidates(mem0, [("rgb", 4), ("rgb", 8)], plans)
        pred4 = fc.latent[:, :, 0]  # [B, K, D]
        pred8 = fc.latent[:, :, 1]  # [B, K, D]

        p_pad = plans.new_zeros((b, k_n, 8, CHANNELS))
        p_pad[..., :axes] = plans
        z0_k = z0[:, None, :].expand(b, k_n, -1)
        zg_k = zg[:, None, :].expand(b, k_n, -1)
        mask_k = mask[:, None, :].expand(b, k_n, -1)
        pred8_lat_slow = h.step_latent(
            z0_k.reshape(-1, z0.size(-1)),
            p_pad.reshape(-1, 8, CHANNELS),
            mask_k.reshape(-1, CHANNELS),
        ).view(b, k_n, -1)

        # Apply online DeltaFiberMemory dynamics residual calibration!
        coeff_k = h.to_coeff(p_pad)  # [B, K, 8*C]
        pred8_lat = v.delta_mem.correct_latent(
            self._delta_state, self._delta_ema, z0_k, coeff_k, mask_k, pred8_lat_slow
        )

        # True 2-hop continuation rollout: hop2_actor(pred8, zg) -> pred16!
        c1_k = v.predict_hop2_coeff(pred8, zg_k, mask_k)
        p1_pad = h.from_coeff(c1_k) * mask_k[:, :, None, :]
        pred16 = h.step_latent(
            pred8.reshape(-1, z0.size(-1)),
            p1_pad.reshape(-1, 8, CHANNELS),
            mask_k.reshape(-1, CHANNELS),
        ).view(b, k_n, -1)

        d4, _ = h.distance(pred4.reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1)))
        d8, r8 = h.distance(pred8.reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1)))
        d16, _ = h.distance(pred16.reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1)))
        d4, d8, d16 = d4.view(b, k_n), d8.view(b, k_n), d16.view(b, k_n)
        r8_sig = torch.sigmoid(r8.view(b, k_n))
        cos4 = (pred4 * zg_k).sum(-1)
        cos8 = (pred8 * zg_k).sum(-1)
        cos16 = (pred16 * zg_k).sum(-1)
        disagree8 = 1.0 - (pred8 * pred8_lat).sum(-1)

        # Baseline guarded score (v2)
        base_score = -d8 + 0.40 * cos8 + 0.10 * r8_sig - 0.50 * disagree8

        if self.method == "v2_guarded":
            score = base_score
            thresh = 0.08
        else:
            # D-JEPA set-equivariant relational decision score (100% pure predicted rollout geometry!)
            step_4_8 = (pred4 * pred8).sum(-1)
            step_8_16 = (pred8 * pred16).sum(-1)
            scalars = torch.stack(
                (cos4, cos8, cos16, d4, d8, d16, r8_sig, disagree8, step_4_8, step_8_16),
                dim=-1,
            )
            set_logits = v.set_critic(pred4, pred8, pred16, zg, scalars)
            # Bounded residual D-JEPA + 2-hop progress refinement on top of guarded base_score
            val_2hop = 0.75 * base_score + 0.25 * (
                0.5 * (-d4 + 0.40 * cos4) + 0.5 * (-d16 + 0.40 * cos16) - 0.35 * disagree8
            )
            score = val_2hop + 0.12 * torch.tanh(set_logits / 3.0)
            thresh = 0.08

        best_score, best = score.max(-1)
        margin = torch.where(
            stalled, torch.zeros_like(best_score), torch.full_like(best_score, thresh)
        )
        choose = torch.where(best_score > score[:, 0] + margin, best, torch.zeros_like(best))
        idx_b = torch.arange(b, device=self.device)
        chosen_plan = plans[idx_b, choose]

        # Save chosen state/pred4/coeff for next step's online DeltaFiberMemory update
        self._last_z = z0.clone()
        self._last_pred4 = pred4[idx_b, choose].clone()
        self._last_coeff = coeff_k[idx_b, choose].clone()
        self._last_mask = mask.clone()
        return chosen_plan.cpu().numpy()

    def __call__(self, obs):
        return self.plan(obs.current, obs.goal, obs.history.shape[-1])


def run(a):
    import cv2

    from fiber.data import Archive

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = v3.load(a.model, device=device)
    name = a.model.stem
    reg = audit.record(reach.REGISTRY) if a.split in reach.COHORTS else None
    summary = {}
    for task in a.tasks:
        with Archive(task) as db:
            if a.split in ("dev", "test"):
                indices = goal_run.rows(db, a.split)[: a.n]
            else:
                indices = np.asarray(reg[task][a.split]["row"], dtype=int)[: a.n]
            for method in a.methods:
                policy = FBJepaPolicy(bundle.model, method, k=a.k, steps=a.flow_steps)
                records = goal_run.collect(policy, db, indices)
                goal_run.replay(db, indices, records)
                times = [r["first_hit"] for r in records]
                hits = {str(t): sum(0 < x <= t for x in times) for t in (8, 15, 25, 50)}
                summary[f"{task}_{method}"] = hits
                print(task, name, a.split, method, len(times), hits, flush=True)
    totals = {}
    for method in a.methods:
        totals[method] = {
            str(t): sum(summary[f"{task}_{method}"][str(t)] for task in a.tasks)
            for t in (8, 15, 25, 50)
        }
    print("TOTALS", name, a.split, totals, flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(dict(model=name, split=a.split, by_task=summary, totals=totals), indent=2)
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "test", "confirm", "joint"), default="dev")
    p.add_argument("--tasks", nargs="+", choices=robot_data.DOMAINS, default=robot_data.DOMAINS)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=("v3_flow", "v3_djepa", "v3_h_djepa"),
    )
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--flow-steps", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
