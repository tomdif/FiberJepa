"""Resample and refine multiple route hypotheses on the same action fiber."""

from __future__ import annotations

import torch

from .anchor import dct
from .bridge import BridgePolicy
from .evaluate import sha
from .pathflow import load
from .push import rot


class PopulationPolicy(BridgePolicy):
    def __init__(
        self,
        path,
        flow=None,
        temperature=1.0,
        flow_steps=7,
        explore=0.20,
        greedy=0.0,
        generations=0,
        **kw,
    ):
        super().__init__(path, **kw)
        self.flow = load(flow, self.device) if flow else None
        self.temperature = temperature
        self.flow_steps = flow_steps
        self.explore = explore
        self.greedy = greedy
        self.generations = generations
        self.k = self.flow.k if self.flow else len(self.net.modes)
        self.basis = {h: dct(h, min(h, self.k + 1))[1:].to(self.device) for h in self.filters}
        self.meta.update(
            model="FiberPopulation",
            flow_ckpt=sha(flow) if flow else None,
            temperature=temperature,
            flow_steps=flow_steps,
            explore=explore,
            greedy=greedy,
            generations=generations,
        )
        if self.flow:
            self.meta["parameters"] += sum(p.numel() for p in self.flow.parameters())

    def initialize(self, z, g, hist, h, step, eps, gen, prior, scale):
        b, n, k, _ = eps.shape
        coeff = prior[:, None] + scale[:, None] * eps
        if self.flow:
            m = n // 4
            noise = torch.randn(n - m, self.flow.k, 2, generator=gen).to(z)
            noise[0] = 0.0
            length = torch.linspace(max(h, 15), min(75, h * 2.5), n - m, device=z.device)
            c = self.flow.sample(
                z, g, hist[:, -1], length, noise, self.flow_steps, self.temperature
            )
            coeff[:, m:] = c[:, :, :k] * (25 / h) ** 0.5
        return coeff

    def search(self, z, g, hist, h, step, warm=None):
        filt = self.filters[h]
        basis = self.basis[h]
        b, n, k = len(z), self.n, len(basis)
        factor = (25 / h) ** 0.5
        delta = g[:, :2] - z[:, :2] - filt.offset(hist)
        mean, logs = self.net.inverse_dist(z, g, hist[:, -1])
        prior = z.new_zeros(b, k, 2)
        scale = z.new_full((b, k, 2), 0.12)
        l = min(k, mean.shape[-2])
        prior[:, :l] = rot(mean[:, :l], z[:, None, 4:6]) * factor
        scale[:, :l] = (logs[:, :l].exp().mean(-1, keepdim=True) * factor).clamp(0.07, 0.85)
        gen = torch.Generator().manual_seed(self.seed + step * 867)
        eps = torch.randn(self.iters, n, k, 2, generator=gen).to(z)
        eps[:, 0] = 0
        slack_eps = torch.randn(self.iters, n, 2, generator=gen).to(z)
        slack_eps[:, 0] = 0
        start = self.initialize(
            z, g, hist, h, step, eps[0][None].expand(b, -1, -1, -1), gen, prior, scale
        )
        if warm is not None:
            warm = filt.project(warm, delta, self.bound, 6)

        def pen(v):
            return self.penalty_term(v, basis @ v, prior)

        bank = []
        scores = []
        # Retain routes independently, for cases with both clockwise and counter-clockwise solutions.
        width = max(4, n // 14)
        parent = torch.arange(n, device=z.device) % width
        child = torch.arange(n, dtype=z.dtype, device=z.device) // width
        power = child / (n // width)
        rate = self.explore * (0.08 + power.square() * 1.5)
        f = torch.linspace(1.3, 0.45, k, device=z.device)
        elites = None
        for i in range(self.iters):
            if i == 0:
                plans = filt.project(
                    basis.T @ start, delta[:, None] + self.slack * slack_eps[0], self.bound, 6
                )
                plans[:, 1] = filt.project(torch.zeros_like(plans[:, 1]), delta, self.bound, 6)
                if warm is not None:
                    plans[:, 2] = warm
            else:
                # Mutate the actions directly. Truncating an already clipped
                # elite back to a few Fourier modes can erase its contact.
                progress = (1 - i / self.iters) ** 1.4
                spread = rate[:, None, None] * f[None, :, None] * max(progress, 0.14)
                children = elites[:, parent]
                end = (children.flatten(-2) @ filt.B - delta[:, None]) * 0.72
                noise = eps[i] * spread
                moves = children + basis.T @ noise
                disp = delta[:, None] + end + self.slack * slack_eps[i] * max(0.28, progress)
                if self.generations and i >= self.generations:
                    mu = basis @ elites
                    ce = mu.mean(1, keepdim=True) + (0.95 * mu.std(1, keepdim=True) + 0.01) * eps[i]
                    moves = basis.T @ ce
                plans = filt.project(moves, disp, self.bound, 5)
                plans[:, :width] = elites
            cost = self.cost(z, g, hist, plans, h) + pen(plans)
            if self.greedy and h > self.commit:
                x = z[:, None].expand(-1, n, -1)
                at = filt.path(hist[:, None].expand(-1, n, -1, -1), plans) + z[:, None, None, :2]
                for l in range(self.commit):
                    x = self.net(x, at[:, :, l], plans[:, :, l])
                bias = (x[..., 2:4] - g[:, None, 2:4]).square().sum(-1) + 650 * (
                    x[..., 4:6] - g[:, None, 4:6]
                ).square().sum(-1)
                cost += self.greedy * bias.sqrt()
            v, ids = cost.topk(width, largest=False)
            elites = plans.gather(1, ids[:, :, None, None].expand(-1, -1, h, 2))
            if self.rank and self.risk:
                bank.append(elites)
                scores.append(v)
        if self.rank and self.risk:
            return self.rerank(z, g, hist, h, torch.cat(bank, 1), torch.cat(scores, 1), step)
        return elites[:, 0]
