"""Finite-horizon contact search with active braking for unfamiliar PushT.
The goal and current RGB are the only observation inputs. Translation, angular
phase and speed are estimated from images. A two-pulse calibration consumes
the first two commands out of the available twenty.
"""

import numpy as np
import torch

from .omni_v12_contact_impulse import pack
from .omni_v12_fixed import estimate_rotation
from .omni_v12_inertia import direction
from .omni_v12_inertia_views import View, moments


def rotation_target(view, goal):
    b = moments(pack(goal), view.body)
    assert b is not None
    a = view.power
    k = np.arange(2, 5)
    phases = view.goal[4] + np.arange(view.order) * 2 * np.pi / view.order
    losses = abs(np.exp(1j * phases[:, None] * k[None]) * a - b[1]) ** 2
    # Relative target orientation is ambiguous for symmetric shapes.
    candidate = losses.sum(1)
    idx = candidate.argmin()
    period = 2 * np.pi
    if np.partition(candidate, 1)[1] - candidate[idx] < 0.035:
        period /= view.order
    return float(phases[idx]), period


class Momentum:
    def __init__(self, net, method, n=128, rounds=3):
        self.net = net
        self.method = method
        self.n = n
        self.rounds = rounds

    def start(self, x, g):
        self.view = View(x, g)
        self.rot = np.eye(2)
        self.i = 0
        self.memory = None
        self.rng = torch.Generator().manual_seed(44198)
        self.last = torch.zeros(2)
        self.vel = torch.zeros(5)
        self.old = torch.zeros(5)
        if not self.view.ok:
            return
        self.prev = self.view.previous
        self.origin = self.prev[:2].copy()
        self.goal = torch.tensor(self.view.goal, dtype=torch.float32)
        a, self.period = rotation_target(self.view, g)
        self.goal[4] = a
        self.grid = torch.tensor(self.view.template, dtype=torch.float32)[None]
        self.rg = torch.tensor([self.view.rg])

    def loss(self, state, vel):
        delta = state[:, 2:4] - self.goal[2:4]
        a = state[:, 4] - self.goal[4]
        yaw = (a - self.period * torch.round(a / self.period)).abs()
        radius = delta.norm(dim=1)
        near = (radius / 10.5).square() + (yaw / 0.39).square()
        # Don't let the angle term overwhelm travel progress.
        score = radius + 14 * yaw + 5 * near.clamp_max(2.0)
        speed = vel[:, 2:4].norm(dim=1) + 13 * vel[:, 4].abs()
        return score, speed

    def cost(self, z, steps, commands):
        n, h, _ = commands.shape
        state = z.expand(n, -1)
        vel = self.vel.expand(n, -1)
        old = self.old.expand(n, -1)
        prev = self.last.expand(n, -1)
        grid = self.grid.expand(n, -1, -1, -1)
        value = 0.0
        for k in range(h):
            u = commands[:, k]
            delta = self.net(state, vel, old, prev, u, self.rg.expand(n), grid)
            state = state + delta
            state[:, :2].clamp_(7.0, 216.0)
            err, speed = self.loss(state, delta)
            outside = (state[:, 2:4].sub(111.5).abs() - 97.0).clamp_min(0.0).sum(1)
            value = value + 0.025 * err + 0.045 * u.square().sum(1) + 0.45 * outside
            if steps - k <= 3:
                value = value + 0.50 * err
            old, vel, prev = vel, delta, u
        excess = (state[:, :2] - state[:, 2:4]).norm(dim=1).sub(27).clamp_min(0)
        if self.method == "position":
            return value + err + 0.10 * excess
        return value + err + min(2.0, (steps - h) * 0.5 + 0.55) * speed + 0.11 * excess

    def search(self, z):
        n = self.n
        left = 20 - self.i
        h = min(left, 9 if self.method == "long" else 6)
        delta = z[2:4] - z[:2]
        goal = self.goal[2:4] - z[2:4]
        reach = direction(delta[None])[0]
        forward = direction(goal[None])[0]
        turn = direction((-self.vel[2:4])[None])[0]
        direction_bank = torch.stack([reach * 0.89, reach * 0.42, forward * 0.7, turn * 0.6, reach * 0])
        ids = torch.randint(len(direction_bank), (n,), generator=self.rng)
        candidate = direction_bank[ids, None].expand(n, h, -1).clone()
        stop = torch.randint(1, h + 2, (n,), generator=self.rng)
        candidate *= (torch.arange(h)[None, :] < stop[:, None])[:, :, None]
        colored = torch.randn((n, (h + 1) // 2, 2), generator=self.rng).repeat_interleave(2, dim=1)[:, :h]
        candidate += 0.34 * colored
        candidate[:5] = direction_bank[:, None]
        if self.memory is not None:
            k = len(self.memory)
            candidate[5 : 5 + k] = torch.cat([self.memory[:, 1:], torch.zeros((k, 1, 2))], dim=1)[:, :h]
            candidate[0] = 0.0
        for step in range(self.rounds):
            u = candidate.clamp(-1.0, 1.0)
            cost = self.cost(z, left, u)
            elite = u[cost.topk(10, largest=False).indices]
            candidate = elite[torch.randint(10, (n,), generator=self.rng)] + torch.randn(
                u.shape, generator=self.rng
            ) * (0.24 * 0.55**step)
            candidate[:10] = elite
            candidate[10] = elite[:5].mean(0)
        self.memory = elite
        return elite[0, 0]

    @torch.inference_mode()
    def act(self, x):
        if not self.view.ok:
            return np.zeros(2, dtype=np.float32)
        if self.i == 0:
            self.i += 1
            return np.array([0.24, 0.0], dtype=np.float32)
        z = self.view.sense(x)
        if z is None:
            z = self.prev
        if self.i == 1:
            self.rot = estimate_rotation(np.array([[1.0, 0.0]]), np.array([z[:2] - self.origin]))
            self.last = torch.tensor([0.24, 0.0]) @ torch.tensor(self.rot, dtype=torch.float32)
        self.old = self.vel
        self.vel = torch.tensor(z - self.prev, dtype=torch.float32)
        self.prev = z
        obs = torch.tensor(z, dtype=torch.float32)
        if self.i == 1:
            physical = -self.last
        else:
            physical = self.search(obs)
            if self.method in ["rest", "long"]:
                err, speed = self.loss(obs[None], self.vel[None])
                if err.item() < 13.0 and speed.item() < 1.4:
                    physical = torch.zeros(2)
        command = np.clip(physical.numpy() @ self.rot.T, -1.0, 1.0).astype(np.float32)
        self.last = torch.tensor(command @ self.rot, dtype=torch.float32)
        self.i += 1
        return command
