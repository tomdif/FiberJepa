"""Recycle and mutate multi-contact plans using a learned body-frame dynamics model.
The policy sees only current and goal RGB plus its own command history.
"""

import torch

from .omni_v12_impulse import load_fit
from .omni_v12_orbit import basis, current, local, rotate, target
from .omni_v12_orbit_choice import load_policy


def error(z, goal):
    gap = torch.linalg.vector_norm(z[:, 2:4] - goal[:, 2:4], dim=1)
    c = z[:, 4:6]
    g = goal[:, 4:6]
    yaw = torch.atan2(c[:, 0] * g[:, 1] - c[:, 1] * g[:, 0], (c * g).sum(1)).abs()
    return (gap.square() + (yaw * 11).square()).sqrt()


def limit(u, bound):
    return u * (bound / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(bound))


class Shooting:
    def __init__(self, seed, method="spray", horizon=7, width=192, rounds=4):
        self.actor, w = load_policy("rank", seed)
        self.impulse, p = load_fit(seed)
        self.proof = {"approach": w, "dynamics": p}
        self.h = horizon
        self.width = width
        self.rounds = rounds
        self.method = method

    def reset(self, goal):
        self.actor.reset(goal)
        self.memory = None
        self.rng = torch.Generator().manual_seed(9985)
        self.trace = []

    def propose(self, z, hist):
        R = basis(z)
        pair = local(z, self.actor.goal, R)
        m = self.actor.model
        now = current(pair, rotate(hist, R) * 5.0)
        goal = target(pair, torch.ones((1, 1)))
        h, _ = m.direct(now, goal)
        y = m.mean(h).reshape(1, 6, 2) / 5
        return rotate(y, R.transpose(1, 2)).clamp(-1, 1)[:, :3]

    def guess(self, z, hist):
        plan = []
        for _ in range(self.h):
            hist = self.propose(z, hist)
            last = plan[-1][:, -1] if plan else self.actor.prev[:, -1]
            z = self.impulse(z, last, hist)
            plan.append(hist)
        return torch.stack(plan, 1).mean(2)

    def score(self, start, last, g, u):
        n = len(u)
        z = start.expand(n, -1)
        v = last.expand(n, -1)
        dist = []
        risk = []
        for j in range(self.h):
            a = u[:, j]
            z = self.impulse(z, v, a[:, None].expand(-1, 3, -1))
            d = error(z, g)
            p = z[:, :2]
            c = z[:, 2:4]
            sep = torch.linalg.vector_norm(p - c, dim=1)
            # Prefer useful contact or a near approach. Avoid walls and
            # implausible predictions that tunnel into the body's center.
            edge = (torch.maximum((p - 55.5).abs() - 51, (c - 55.5).abs() - 43)).clamp_min(0)
            penalty = edge.sum(1) * 0.6 + (7 - sep).clamp_min(0) * 1.2
            risk.append(penalty + 0.14 * (a - v).square().sum(1))
            dist.append(d + 0.15 * (sep - 14).clamp_min(0))
            v = a
        d = torch.stack(dist, 1)
        loss = torch.stack(risk, 1).cumsum(1)
        value = d + 0.18 * d.mean(1, keepdim=True) + loss + 0.09 * torch.arange(1, self.h + 1)
        # Optimize any contact down the path, including a stop before
        # a possible overshoot.
        return value.min(1).values * 0.7 + value[:, -1] * 0.3

    def search(self, z, prev, g):
        n = self.width
        center = self.guess(z, prev)
        if self.memory is None:
            self.memory = center
        noise = torch.randn((n, self.h, 2), generator=self.rng)
        # Include simulated closed-loop motor commands, shifted good trajectories,
        # and action sequences independent of the inverse model.
        bank = torch.cat([center, self.memory, center * 0], 0)
        ids = torch.randint(len(bank), (n,), generator=self.rng)
        ids[: n // 3] = 0
        ids[-n // 3 :] = len(bank) - 1
        u = bank[ids] + noise * 0.24
        u[: len(bank)] = bank
        for j in range(self.rounds):
            u = limit(u, 0.52)
            loss = self.score(z, prev[:, -1], g, u)
            elite = u[loss.topk(n // 12, largest=False).indices]
            if j + 1 == self.rounds:
                break
            ids = torch.randint(len(elite), (n,), generator=self.rng)
            noise = torch.randn(u.shape, generator=self.rng)
            u = elite[ids] + noise * (0.19 * (0.59**j))
            u[: len(elite)] = elite
            u[len(elite)] = elite[:4].mean(0)
        self.memory = torch.cat([elite[:8, 1:], torch.zeros_like(elite[:8, :1])], 1)
        return elite[:1, :1].expand(1, 3, -1).clone(), loss.min()

    @torch.inference_mode()
    def decide(self, image):
        if self.method == "rank":
            return self.actor.decide(image)
        prev = self.actor.prev
        z = self.actor.encode(image)
        if self.actor.last is not None and z[0, 7] < 250:
            z[:, :2] = self.actor.last[:, :2]
        self.actor.last = z
        d = error(z, self.actor.goal)
        sep = (z[:, :2] - z[:, 2:4]).norm()
        self.trace.append([float(d), float(sep)])
        if self.method == "switch" and (d < 6 or sep > 27):
            self.memory = None
            return self.actor.decide(image)
        u, _ = self.search(z, prev, self.actor.goal)
        assert torch.isfinite(u).all()
        self.actor.prev = u
        return u[0].numpy()
