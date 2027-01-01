"""Evaluate Fiber-INTACT-Horizon on the 4-simulator image-goal benchmarks (dev / confirm / joint)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.signals import CHANNELS
from fiberjepa import horizon

from . import audit, goal_plans, goal_run, reach, robot_data, train
from .robot_data import ensure

METHODS = (
    "flow_direct",
    "flow_heun",
    "guarded_imagine",
    "guarded_cem",
    "imagine_32",
    "imagine_2step",
    "orig_inverse",
)


class HorizonPolicy:
    """Closed-loop RGB-only image-goal controller with multimodal flow + critic + residual reuse."""

    def __init__(self, model, method: str, *, k: int = 32, steps: int = 6):
        ensure(method in METHODS, f"Unknown method {method}")
        self.model = model
        self.device = next(model.parameters()).device
        self.method = method
        self.k = k
        self.steps = steps
        self._last_z = None
        self._stuck = None

    def _reset_episode_state(self, b: int):
        self._last_z = None
        self._stuck = torch.zeros(b, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def plan(self, current: np.ndarray, goal: np.ndarray, axes: int) -> np.ndarray:
        x = torch.from_numpy(goal_plans.frame(current)).to(self.device)
        y = torch.from_numpy(goal_plans.frame(goal)).to(self.device)
        b = len(x)
        h = self.model.horizon
        mem0, z0, kp0 = horizon.observe_with_kp(self.model, x)
        memg, zg, kpg = horizon.observe_with_kp(self.model, y)

        if self.method == "orig_inverse":
            inv = self.model.inverse(
                mem0, memg, [("action", d) for d in goal_plans.DELAYS], slot_differences=True
            )
            return goal_plans.unpack(inv.values[:, :, :axes]).cpu().numpy()

        mask = z0.new_zeros((b, CHANNELS))
        mask[:, :axes] = 1.0
        ctx = h.context(z0, zg, mem0.slots, memg.slots, kp0, kpg, mask)

        if self.method in ("flow_direct", "flow_heun"):
            plans = h.sample_plans(
                ctx, axes, k=1, steps=self.steps, heun=(self.method == "flow_heun")
            )
            return plans[:, 0].cpu().numpy()

        # Detect stuck states (dmpc-pusht insight): widen flow sampling temperature if stalled
        sigma = 1.0
        stalled = torch.zeros(b, dtype=torch.bool, device=self.device)
        if self._last_z is not None and len(self._last_z) == b:
            delta = (z0 - self._last_z).norm(dim=-1)
            self._stuck = torch.where(delta < 0.08, self._stuck + 1, torch.zeros_like(self._stuck))
            stalled = self._stuck >= 2
            if stalled.any():
                sigma = 1.6
        else:
            self._reset_episode_state(b)
        self._last_z = z0.clone()

        # Imagine-and-Select: K=32 multimodal rectified-flow fiber plans (index 0 = deterministic)
        use_guarded = self.method in ("guarded_imagine", "guarded_cem")
        plans = h.sample_plans(
            ctx,
            axes,
            k=self.k,
            steps=self.steps,
            sigma=sigma,
            portfolio=use_guarded,
            heun=use_guarded,
        )  # [B, K, 8, A]

        def score_plans(cand_plans: torch.Tensor):
            k_n = cand_plans.shape[1]
            pred8 = self.model.candidates(mem0, [("rgb", 8)], cand_plans).latent[:, :, 0]
            zg_k = zg[:, None, :].expand_as(pred8)
            d8, r8 = h.distance(pred8.reshape(-1, pred8.size(-1)), zg_k.reshape(-1, zg.size(-1)))
            d8 = d8.view(b, k_n)
            c8 = (pred8 * zg_k).sum(-1)
            p_pad = cand_plans.new_zeros((b, k_n, 8, CHANNELS))
            p_pad[..., :axes] = cand_plans
            pred8_lat = h.step_latent(
                z0[:, None, :].expand(b, k_n, -1).reshape(-1, z0.size(-1)),
                p_pad.reshape(-1, 8, CHANNELS),
                mask[:, None, :].expand(b, k_n, -1).reshape(-1, CHANNELS),
            ).view(b, k_n, -1)
            disagree = 1.0 - (pred8 * pred8_lat).sum(-1)
            sc = -d8 + 0.40 * c8 + 0.10 * torch.sigmoid(r8.view(b, k_n)) - 0.50 * disagree
            return sc, pred8, d8, c8, r8

        if use_guarded:
            score, _, _, _, _ = score_plans(plans)
            if self.method == "guarded_cem":
                # 1-iteration Flow-Initialized CEM: keep k=0 deterministic + top-4 elites + 27 local mutations
                elites = score.topk(4, dim=-1).indices  # [B, 4]
                elite_p = plans.gather(1, elites[:, :, None, None].expand(b, 4, 8, axes))
                mu = elite_p.mean(1, keepdim=True)
                sd = elite_p.std(1, keepdim=True).clamp(0.08, 0.35)
                g_cem = torch.Generator(device=self.device).manual_seed(99123)
                muts = (
                    mu
                    + sd
                    * torch.randn((b, self.k - 5, 8, axes), device=self.device, generator=g_cem)
                ).clamp(-1.0, 1.0)
                refined = torch.cat((plans[:, :1], elite_p, muts), dim=1)
                score_r, _, _, _, _ = score_plans(refined)
                best_score, best = score_r.max(-1)
                margin = torch.where(
                    stalled, torch.zeros_like(best_score), torch.full_like(best_score, 0.06)
                )
                choose = torch.where(
                    best_score > score_r[:, 0] + margin, best, torch.zeros_like(best)
                )
                return refined[torch.arange(b, device=self.device), choose].cpu().numpy()

            best_score, best = score.max(-1)
            margin = torch.where(
                stalled, torch.zeros_like(best_score), torch.full_like(best_score, 0.08)
            )
            choose = torch.where(best_score > score[:, 0] + margin, best, torch.zeros_like(best))
            return plans[torch.arange(b, device=self.device), choose].cpu().numpy()

        pred8 = self.model.candidates(mem0, [("rgb", 8)], plans).latent[:, :, 0]  # [B, K, D]
        zg_k = zg[:, None, :].expand_as(pred8)
        dist8, reach8 = h.distance(pred8.reshape(-1, pred8.size(-1)), zg_k.reshape(-1, zg.size(-1)))
        dist8 = dist8.view(b, self.k)
        cos8 = (pred8 * zg_k).sum(-1)
        # Blend: quantile time-to-go handles long detours; cosine sharpens endgame within ~6 steps
        score = -dist8 + 0.35 * cos8 + 0.10 * torch.sigmoid(reach8.view(b, self.k))

        if self.method == "imagine_2step":
            # 2-hop latent rollout: expand top-8 plans by another 8 steps via gated latent transition
            p_pad = plans.new_zeros((b, self.k, 8, CHANNELS))
            p_pad[..., :axes] = plans
            # Re-apply deterministic flow from predicted 8-step state? Fast proxy: repeat/decay plan
            z16 = h.step_latent(
                pred8.reshape(-1, pred8.size(-1)),
                p_pad.reshape(-1, 8, CHANNELS),
                mask[:, None, :].expand(b, self.k, -1).reshape(-1, CHANNELS),
            ).view(b, self.k, -1)
            dist16, _ = h.distance(z16.reshape(-1, z16.size(-1)), zg_k.reshape(-1, zg.size(-1)))
            dist16 = dist16.view(b, self.k)
            cos16 = (z16 * zg_k).sum(-1)
            # Best-of-hop: rewards either reaching at t+8 or making progress toward t+16
            score = torch.maximum(score, -dist16 + 0.35 * cos16 - 0.05)

        best = score.argmax(-1)
        return plans[torch.arange(b, device=self.device), best].cpu().numpy()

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
    bundle = horizon.load(a.model, device=device)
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
                policy = HorizonPolicy(bundle.model, method, k=a.k, steps=a.flow_steps)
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
        default=("flow_direct", "imagine_32", "imagine_2step"),
    )
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--flow-steps", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
