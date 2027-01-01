"""Predict where the next impulse will leave the passive body at the deadline.
Score a short controlled prefix followed by passive travel. Maintain a bank of
soft approaches, impulse/retraction pairs and coasting. The late three poses
matter equally. The policy only receives images and a budget.
"""

import torch

from .omni_v12_inertia import direction
from .omni_v12_momentum import Momentum


def coast_factor(k, decay):
    return decay * (1.0 - decay ** max(0, k)) / (1.0 - decay)


class Landing(Momentum):
    def start(self, x, g):
        super().start(x, g)
        self.inertia = 0.94
        self.hits = 0

    def endpoint(self, z, velocity, k):
        out = z.clone()
        gain = coast_factor(k, self.inertia)
        out[:, 2:] = z[:, 2:] + velocity[:, 2:] * gain
        bound = (out[:, 2:4] - 111.5).abs() - 89.5
        out[:, 2:4].clamp_(22.0, 201.0)
        dist = out[:, 2:4] - self.goal[2:4]
        yaw = out[:, 4] - self.goal[4]
        yaw = yaw - self.period * torch.round(yaw / self.period)
        length = dist.norm(dim=1)
        loss = (
            length + 18 * yaw.abs() + 3.0 * ((length / 11.0).square() + (yaw / 0.40).square()).clamp_max(3.0)
        )
        return loss + 0.6 * bound.clamp_min(0.0).sum(1)

    def cost(self, z, left, commands):
        n, h, _ = commands.shape
        state = z.expand(n, -1)
        v = self.vel.expand(n, -1)
        w = self.old.expand(n, -1)
        prev = self.last.expand(n, -1)
        grid = self.grid.expand(n, -1, -1, -1)
        value = 0.0
        for j in range(h):
            u = commands[:, j]
            dv = self.net(state, v, w, prev, u, self.rg.expand(n), grid)
            # A static body cannot move because a distant tip changes direction.
            far = ((state[:, :2] - state[:, 2:4]).norm(dim=1) > self.rg * 2.1 + 9 + dv[:, :2].norm(dim=1))[
                :, None
            ]
            dv[:, 2:] = torch.where(far, v[:, 2:] * self.inertia, dv[:, 2:])
            state = state + dv
            state[:, :2].clamp_(7.0, 216.0)
            value = (
                value + 0.20 * u.square().sum(1) + 0.3 * (state[:, 2:4].sub(111.5).abs() - 96).relu().sum(1)
            )
            if left - j <= 3:
                value = value + self.endpoint(state, dv, 0) / 3
            w, v, prev = v, dv, u
        t = left - h
        extra = (state[:, :2] - state[:, 2:4]).norm(dim=1).sub(28).relu()
        for k in range(max(1, t - 2), t + 1):
            value = value + self.endpoint(state, v, k) / 3
        if t == 0:
            value = value + 0.18 * self.endpoint(state, v, 0)
        return value + 0.04 * extra

    def search(self, z):
        if self.method != "glide" and self.old[2:4].norm() > 0.7:
            ratio = (self.vel[2:4] @ self.old[2:4]) / self.old[2:4].square().sum()
            if 0.06 < float(ratio) < 1.1:
                self.inertia = 0.65 * self.inertia + 0.35 * float(ratio.clamp(0.12, 0.97))
        n = self.n
        left = 20 - self.i
        h = min(left, 3 if self.method == "tap" else 5)
        d = self.goal[2:4] - z[2:4]
        r = z[2:4] - z[:2]
        heading = direction(r[None])[0]
        goal = direction(d[None])[0]
        angle = torch.randn(n, 1, generator=self.rng) * 0.38
        speed = torch.rand(n, 1, generator=self.rng).square() * 0.97 + 0.06
        axis = torch.where(torch.arange(n)[:, None] < n * 0.60, heading, goal)
        v = speed * (axis * angle.cos() + torch.stack([-axis[:, 1], axis[:, 0]], 1) * angle.sin())
        length = torch.randint(1, h + 1, (n, 1), generator=self.rng)
        t = torch.arange(h)[None]
        scale = (t < length).float() - 0.60 * (t == length).float()
        bank = scale[:, :, None] * v[:, None]
        bank[-n // 5 :] = torch.randn(n - n * 4 // 5, h, 2, generator=self.rng) * 0.41
        if self.memory is not None:
            bank[:10] = torch.cat([self.memory[:, 1:], torch.zeros(10, 1, 2)], dim=1)[:, :h]
        bank[10] = 0.0
        bank[11] = heading * 0.85
        bank[12] = goal * 0.35
        bank[13] = -heading * 0.22
        for j in range(self.rounds):
            u = bank.clamp(-1, 1)
            value = self.cost(z, left, u)
            elite = u[value.topk(10, largest=False).indices]
            bank = elite[torch.randint(10, (n,), generator=self.rng)] + torch.randn(
                u.shape, generator=self.rng
            ) * (0.18 * 0.45**j)
            bank[:10] = elite
            bank[10] = elite[:4].mean(0)
        self.memory = elite
        return elite[0, 0]
