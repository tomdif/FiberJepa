"""Learned open-loop PushT search. Switch from moving the body to placing
the actuator at different points of each imagined trajectory. Only the
initial and goal images enter the planner for all 25 commands.
"""

from pathlib import Path

import torch

from .omni_v12_cache import file_digest
from .omni_v12_ham_eval import CleanPlan
from .omni_v12_pfi_plans import load as original
from .omni_v12_shoot import error, limit


def load(seed, method):
    actor, weights = original("pusht", "feedback", seed)
    m = Finish.__new__(Finish)
    m.__dict__.update(vars(actor))
    m.width = 264
    m.rounds = 8
    m.h = 8
    m.version = method
    return m, dict(weights=weights, source=file_digest(Path(__file__)))


class Finish(CleanPlan):
    def simulate(self, start, g, prev, u, switch, mode):
        n = u.size(0)
        z = start.expand(n, -1)
        last = prev[:, -1].expand(n, -1)
        c = self.impulse.coeff
        plan = []
        costs = []
        running = 0.0
        for j in range(self.h):
            x = z[:, :2]
            r = x - z[:, 2:4]
            tip = g[:, :2] - x
            aim = (tip - c[0] * last) / c[1:].sum()
            # A direct exit may cut across the body. An arc gives a family of
            # alternative routes before the last segment toward the goal.
            a = torch.atan2(r[:, 1], r[:, 0]) + mode.sign() * 0.80
            arc = 19.0 * torch.stack([a.cos(), a.sin()], 1)
            detour = (arc - r - c[0] * last) / c[1:].sum()
            go_around = (j < switch + mode.abs()) & (j < self.h - 1)
            direction = torch.where(go_around[:, None], detour, aim)
            direct = limit(direction, 0.56)
            if self.version == "terminal":
                switch = switch * 0 + self.h
            a = torch.where((j >= switch)[:, None], direct, u[:, j])
            state = self.impulse(z, last, a[:, None].expand(-1, 3, -1))
            p = state[:, :2]
            body = state[:, 2:4]
            e = error(state, g)
            match = (p - g[:, :2]).norm(dim=1)
            sep = (p - body).norm(dim=1)
            wall = (torch.maximum((p - 55.5).abs() - 51, (body - 55.5).abs() - 43)).relu().sum(1)
            running = running + 0.38 * wall + 1.2 * (7 - sep).relu() + 0.09 * (last - a).square().sum(1)
            # Optimize any hitting time without leaving the object far away at the deadline.
            target = ((e * 1.6).square() + match.square()).sqrt() + 0.82 * e
            costs.append(target + running + 0.12 * j)
            z = state
            last = a
            plan.append(a)
        costs = torch.stack(costs, 1)
        score = 0.56 * costs.min(1).values + 0.38 * costs[:, -1] + 0.06 * costs.mean(1)
        return score, torch.stack(plan, 1)

    @torch.inference_mode()
    def decide(self, x):
        z = self.actor.encode(x)
        if self.actor.last is not None and z[0, 7] < 250:
            z[:, :2] = self.actor.last[:, :2]
        self.actor.last = z
        prev = self.actor.prev
        g = self.actor.goal
        ctr = self.guess(z, prev)
        n = self.width
        elite = n // 12
        idx = torch.arange(n)
        s = idx % 9
        mode = (idx // 9) % 7 - 3
        noise = torch.randn(n, self.h, 2, generator=self.rng)
        u = noise * 0.26 + ctr * (idx < n // 2)[:, None, None]
        u[:9] = ctr
        mode[:9] = 0
        for j in range(self.rounds):
            values, out = self.simulate(z, g, prev, limit(u, 0.52), s, mode)
            best = values.topk(elite, largest=False).indices
            if j + 1 == self.rounds:
                break
            chosen = best[torch.randint(elite, (n,), generator=self.rng)]
            chosen[:elite] = best
            shift = torch.randint(-1, 2, (n,), generator=self.rng)
            shift[:elite] = 0
            s = (s[chosen] + shift).clamp(0, self.h)
            mode = mode[chosen]
            mode[-n // 4 :] = torch.randint(-3, 4, (n // 4,), generator=self.rng)
            s[-n // 5 :] = self.h
            u = out[chosen] + torch.randn(out.shape, generator=self.rng) * (0.19 * 0.69**j)
            u[:elite] = out[best]
            u[elite] = out[best[:4]].mean(0)
        path = out[best[:1]].repeat_interleave(3, dim=1)
        path = torch.cat([path, torch.zeros((1, 1, 2))], dim=1)
        self.actor.prev = path[:, -3:]
        return path[0].numpy()
