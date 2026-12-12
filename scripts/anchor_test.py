"""Matched planning ablation for PushT. A single endpoint branch changes the search."""

import argparse
from pathlib import Path

import torch

from fiber.anchor import dct
from fiber.data import EVAL_SEEDS
from fiber.evaluate import evaluate, sha
from fiber.push import PushPolicy, load


class Matched(PushPolicy):
    def plan(self, z, g, hist):
        mod = self.net
        anchor = mod.anchor
        delta = g[:, :2] - z[:, :2] - anchor.offset(hist)
        via, std = mod.proposal(z, g, hist)
        b = len(z)
        n = self.n
        k = len(mod.modes)
        # Common initial paths, common random numbers for shape and endpoint.
        first = anchor.project(via, delta, self.bound, 6)
        straight = anchor.project(torch.zeros_like(via), delta, self.bound, 6)
        basis = dct(anchor.h, k + 1).to(z)
        prior = mod.modes @ via
        mu = basis @ first
        rng = torch.Generator().manual_seed(self.seed)
        noise = torch.randn(self.iters, n, k + 1, 2, generator=rng).to(z)
        noise[:, 0] = 0
        gains = (
            basis[:1].expand(2, -1)[:, :, None] * torch.eye(2, device=z.device)[:, None, :]
        ).flatten(1) @ anchor.B
        # Linear response of an unbounded constant-action basis vector to terminal motion.
        dc_scale = 2 / gains.square().sum(0).sqrt().clamp_min(0.001)
        scale = std.mean(-1, keepdim=True).expand(-1, -1, 2).contiguous().clamp(0.05, 0.75)
        base = scale.new_full((b, 1, 2), 0.35) if self.mode == "wide" else dc_scale.expand(b, 1, 2)
        scale = torch.cat([base, scale], 1)
        weights = torch.linspace(1.0, 1.6, k, device=z.device)
        score = z.new_full((b,), torch.inf)
        best = first
        avg = first  # Previous elite mean, only used from the second iteration.
        for i in range(self.iters):
            cs = mu[:, None] + scale[:, None] * noise[i]
            u = basis.T @ cs
            if self.mode in ("fixed", "slack"):
                center = delta
                if i and self.mode == "slack":
                    center = avg.flatten(1) @ anchor.B
                goal = center[:, None] + (2.0 if self.mode == "slack" else 0.0) * noise[i, :, 0]
                u = anchor.project(u, goal, self.bound, 5)
            else:
                u = u.clamp(-self.bound, self.bound)
            if i == 0:
                u[:, 1] = straight
            u[:, 2] = best
            v = self.score(z, g, hist, u)
            cost = v + self.penalty * (
                (mod.modes @ u - prior[:, None]).square() * weights[None, None, :, None]
            ).sum((-2, -1))
            val, idx = cost.topk(max(4, n // 10), largest=False)
            elite = u.gather(1, idx[:, :, None, None].expand(-1, -1, anchor.h, 2))
            best = torch.where((val[:, 0] < score)[:, None, None], elite[:, 0], best)
            score = torch.minimum(score, val[:, 0])
            avg = elite.mean(1)
            weights_new = basis @ elite
            mu = weights_new.mean(1)
            scale = weights_new.std(1) * 0.93 + 0.012
        return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    p.add_argument("--split", choices=["official", "reserve"], default="official")
    p.add_argument("--seeds", nargs="+", default=[0, 42, 3072], type=int)
    opts = p.parse_args()
    torch.set_num_threads(2)
    for n, it in [(16, 2)] if opts.split == "reserve" else [(16, 2), (64, 4), (192, 10)]:
        for s in opts.seeds:
            ck = f"models/push_{s}.pt"
            net = load(ck, opts.device)
            for ev in EVAL_SEEDS if opts.split == "official" else [42]:
                for mode in ["fixed", "slack", "free", "wide"]:
                    file = Path("results/anchor") / f"{mode}_{n}x{it}_s{s}_{opts.split}_e{ev}.json"
                    if file.exists():
                        continue
                    print(file, flush=True)
                    planner = Matched(
                        net,
                        mode,
                        n,
                        it,
                        seed=1900,
                        edge=True,
                        slack=2.0 if mode == "slack" else 0.0,
                        startup=1.6,
                    )
                    planner.meta.update(model="Matched", ckpt=sha(ck), seed=s, source=sha(__file__))
                    evaluate(
                        planner,
                        "pusht",
                        split=opts.split,
                        seed=ev,
                        batch=50,
                        budget=50,
                        d=25,
                        commit=25,
                        history=True,
                        record=file,
                        save_actions=True,
                    )
