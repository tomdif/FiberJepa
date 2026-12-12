"""Receding-horizon endpoint control with path continuation and uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .anchor import Fiber, dct
from .evaluate import sha
from .occlusion import Border
from .push import frame_loss, load, rot
from .vision import observe


@dataclass
class Belief:
    agent: np.ndarray
    tail: np.ndarray
    step: int
    cloud: np.ndarray | None = None
    visited: np.ndarray | None = None


class BridgePolicy:
    def __init__(
        self,
        path,
        device="cpu",
        n=160,
        iters=9,
        schedule=(30, 20, 10),
        commit=10,
        slack=2.0,
        penalty=0.1,
        bound=1.0,
        risk=0.0,
        startup=1.6,
        warm=True,
        seed=1900,
        rank=0,
        sweep=False,
        rate=0.0,
    ):
        self.net = load(path, device)
        self.device = device
        self.schedule = schedule
        self.n, self.iters = n, iters
        self.commit, self.slack = commit, slack
        self.penalty, self.bound = penalty, bound
        self.risk, self.startup = risk, startup
        self.warm, self.seed = warm, seed
        self.rank, self.sweep = rank, sweep
        self.rate = rate
        self.border = Border()
        k = self.net.anchor.kernel.cpu().numpy()
        self.kernel = k
        self.filters = {t: Fiber(k, t).to(device) for t in set(schedule)}
        self.basis = {
            t: dct(t, min(t, len(self.net.modes) + 1))[1:].to(device) for t in self.filters
        }
        self.meta = dict(
            model="PushBridge",
            ckpt=sha(path),
            n=n,
            iters=iters,
            schedule=list(schedule),
            commit=commit,
            slack=slack,
            penalty=penalty,
            bound=bound,
            risk=risk,
            startup=startup,
            warm=warm,
            search_seed=seed,
            rank=rank,
            sweep=sweep,
            rate=rate,
            device=device,
            parameters=sum(p.numel() for p in self.net.parameters()),
            seed=torch.load(path, map_location="cpu", weights_only=True)["seed"],
        )

        if sweep:
            from .border_search import EdgeSearch

            self.edge = EdgeSearch()
            self.meta["edge_sha"] = sha("models/edge_prior.npz")

    def recurrent(self, obs, states):
        z, g = [observe("push_edge", x) for x in (obs.current, obs.goal)]
        step = 0 if states[0] is None else states[0].step
        h = self.schedule[step % len(self.schedule)]
        if self.sweep:
            from .border_search import rim

            for x, images in ((g, obs.goal), (z, obs.current)):
                for j in np.flatnonzero(~np.isfinite(x[:, 0])):
                    cap = rim(images[j])
                    if cap is not None:
                        x[j, :2] = cap
        hidden = ~np.isfinite(g[:, 0])
        unseen = ~np.isfinite(z[:, 0])
        if step == 0:
            z[:, :2] += self.startup * obs.history[:, -1]
        elif unseen.any():
            z[unseen, :2] = np.stack([s.agent for s in states])[unseen]
        for x in (z, g):
            bad = ~np.isfinite(x[:, 0]) & np.isfinite(x[:, 2:]).all(1)
            if bad.any():
                x[bad, :2] = self.border.estimate(x[bad])
            x[:] = np.where(np.isfinite(x), x, np.array([112, 112, 112, 112, 1, 0], np.float32))
        warm = None
        if self.warm and step and len(states[0].tail) == h:
            warm = np.stack([s.tail for s in states])

        def to(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        zt, gt, ht = map(to, [z, g, obs.history])
        result = self.search(zt, gt, ht, h, step, None if warm is None else to(warm))
        memory = {}
        if self.sweep and hidden.any():
            memory = self.sweep_plan(result, zt, gt, ht, hidden, states)
        p = self.filters[h].path(ht, result)[:, self.commit - 1] + zt[:, :2]
        p = p.cpu().numpy()
        plans = result.cpu().numpy()
        return plans, [
            Belief(q, a[self.commit :].copy(), step + 1, *memory.get(j, ()))
            for j, (q, a) in enumerate(zip(p, plans))
        ]

    def rollout(self, z, hist, a, h):
        q = self.filters[h].path(hist, a) + z[..., None, :2]
        for k in range(h):
            z = self.net(z, q[..., k, :], a[..., k, :])
        return z

    def cost(self, z, g, hist, a, h):
        x = z[:, None].expand(-1, a.shape[1], -1)
        hh = hist[:, None].expand(-1, a.shape[1], -1, -1)
        end = self.rollout(x, hh, a, h)
        pos, ang = frame_loss(end, g[:, None])
        return pos + 650 * ang + (end[..., :2] - g[:, None, :2]).square().sum(-1)

    def penalty_term(self, plans, coef, prior):
        pen = self.penalty * (coef - prior[:, None]).square().sum((-1, -2))
        if self.rate:
            pen = pen + self.rate * (
                plans.square().sum((-1, -2))
                + 6 * torch.relu(plans.abs() - 0.56).square().sum((-1, -2))
            )
        return pen

    def search(self, z, g, hist, h, step, warm=None):
        filt = self.filters[h]
        basis = self.basis[h]
        k = len(basis)
        b = len(z)
        n = self.n
        delta = g[:, :2] - z[:, :2] - filt.offset(hist)
        mean, logs = self.net.inverse_dist(z, g, hist[:, -1])
        factor = (25 / h) ** 0.5
        prior = rot(mean[:, :k], z[:, None, 4:6]) * factor
        spread = logs[:, :k].exp().mean(-1, keepdim=True).expand(-1, -1, 2)
        scale = (spread * factor).clamp(0.07, 0.8)
        gen = torch.Generator().manual_seed(self.seed + step * 867)
        eps = torch.randn(self.iters, n, k, 2, generator=gen).to(z)
        eps[:, 0] = 0
        slack_eps = torch.randn(self.iters, n, 2, generator=gen).to(z)
        slack_eps[:, 0] = 0

        def project(a):
            return filt.project(a, delta, self.bound, 7)

        best = project(basis.T @ prior)
        bestcost = z.new_full((b,), float("inf"))
        mu = prior
        dm = torch.zeros_like(delta)
        bank = []
        scores = []
        if warm is not None:
            warm = project(warm)
        for i in range(self.iters):
            c = mu[:, None] + scale[:, None] * eps[i]
            if i == 0 and warm is not None:
                c[:, n // 2 :] = (basis @ warm)[:, None] + scale[:, None] * eps[i, n // 2 :] * 0.5
            desired = delta[:, None] + dm[:, None] + self.slack * slack_eps[i]
            plans = filt.project(basis.T @ c, desired, self.bound, 6)
            if i == 0:
                plans[:, 1] = project(torch.zeros_like(best))
                if warm is not None:
                    plans[:, 3] = warm
            plans[:, 2] = best
            coef = basis @ plans
            cost = self.cost(z, g, hist, plans, h)
            cost = cost + self.penalty_term(plans, coef, prior)
            v, ids = cost.topk(max(4, n // 10), largest=False)
            elite = plans.gather(1, ids[:, :, None, None].expand(-1, -1, h, 2))
            best = torch.where((v[:, 0] < bestcost)[:, None, None], elite[:, 0], best)
            bestcost = torch.minimum(bestcost, v[:, 0])
            ce = basis @ elite
            mu = ce.mean(1)
            scale = ce.std(1) * 0.93 + 0.012
            if self.slack:
                dm = (elite.mean(1).flatten(1) @ filt.B - delta).clamp(-5, 5)
            if self.rank and self.risk:
                bank.append(elite)
                scores.append(v)
        if self.rank and self.risk:
            best = self.rerank(z, g, hist, h, torch.cat(bank, 1), torch.cat(scores, 1), step)
        return best

    def rerank(self, z, g, hist, h, plans, cost, step):
        v, ids = cost.topk(min(self.rank, plans.shape[1]), largest=False)
        plans = plans.gather(1, ids[:, :, None, None].expand(-1, -1, h, 2))
        # Marginalize subpixel uncertainty in both the agent and block.
        prior = (hist[:, -1].abs().sum(1) == 0).float()
        unit = 0.35 + prior * 1.1
        W = z.new_tensor(
            [[1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7], [-0.7, -0.7], [0.7, -0.7], [-0.7, 0.7]]
        )
        n = len(W)
        zz = z[:, None].repeat(1, n, 1)
        zz[:, :, :2] += W * unit[:, None, None]
        gg = g[:, None].expand(-1, n, -1)
        hh = hist[:, None].expand(-1, n, -1, -1)
        u = plans[:, None].expand(-1, n, -1, -1, -1)
        noisy = self.cost(zz.flatten(0, 1), gg.flatten(0, 1), hh.flatten(0, 1), u.flatten(0, 1), h)
        noisy = noisy.view(len(z), n, -1)
        risk = noisy.clamp(max=400).mean(1)
        score = v + self.risk * risk
        return plans[torch.arange(len(plans), device=z.device), score.argmin(1)]

    @torch.no_grad()
    def sweep_plan(self, result, zt, gt, ht, hidden, states):
        memory = {}
        for j in np.flatnonzero(hidden):
            z = zt[j : j + 1]
            h = ht[j : j + 1]
            a = result[j : j + 1]
            q = self.filters[a.shape[1]].path(h, a) + z[:, None, :2]
            pred = [z]
            for i in range(a.shape[1]):
                pred.append(self.net(pred[-1], q[:, i], a[:, i]))
            full = torch.cat(pred).cpu().numpy()
            plan = a[0].cpu().numpy().copy()
            g = gt[j].cpu().numpy()
            cloud = states[j].cloud if states[j] is not None else None
            visited = states[j].visited if states[j] is not None else None
            if cloud is None:
                cloud = self.edge.propose(g, full[0], g[:2])
            y = self.edge.cover(full, plan, g, h[0].cpu().numpy(), cloud, self.kernel, visited)
            result[j] = torch.as_tensor(plan, device=result.device)
            past = y[: self.commit + 1].copy()
            memory[j] = (cloud, past if visited is None else np.vstack([visited, past]))
        return memory
