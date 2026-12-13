"""One visual predictor, command history encoder and path generator.

The first five visual coordinates are aligned to accumulated command.
The remaining dimensions represent appearance and indirect consequences.
At every new observation the controller can compare the last commanded
move with its predicted effect, without knowing the environment or its state.
"""

from __future__ import annotations

import torch
from torch import nn

from fiber.neural import Block, conv, mlp

D = 5
BLOCK = 5
CODE = 128
STATE = D + CODE
ACTION = 96
WIDTH = 384
POINTS = 16


class Scene(nn.Module):
    """Learn soft landmarks and shape moments in parallel with a global view."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 48, 5, 2), conv(48, 64, 3, 2), Block(64))
        self.body = nn.Sequential(
            conv(64, 96, 3, 2), Block(96), conv(96, 128, 3, 2), Block(128), conv(128, 64, 1, 1)
        )
        self.global_view = nn.Sequential(
            nn.Linear(7 * 7 * 64, 320, bias=False), nn.BatchNorm1d(320), nn.SiLU()
        )
        self.heat = nn.Conv2d(64, POINTS, 1)
        self.landmarks = nn.Sequential(
            nn.BatchNorm1d(5 * POINTS), nn.Linear(5 * POINTS, 128), nn.SiLU()
        )
        self.anchor = nn.Linear(448, D)
        self.embedding = nn.Sequential(nn.Linear(448, CODE), nn.LayerNorm(CODE))
        axis = torch.linspace(-1.0, 1.0, 28)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer(
            "moments", torch.stack((x, y, x.square(), y.square(), x * y), -1).view(-1, 5)
        )

    def forward(self, rgb):
        raw = (rgb.permute(0, 3, 1, 2).float() - 82.0) / 65.0
        feature = self.stem(raw)
        image = self.body(feature).permute(0, 2, 3, 1).flatten(1)
        scene = self.global_view(image).float()
        heat = self.heat(feature).flatten(2).float().softmax(-1)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            p = heat @ self.moments
        center = p[..., :2]
        variance = p[..., 2:4] - center.square()
        covariance = p[..., 4:5] - center[..., 0:1] * center[..., 1:2]
        point = self.landmarks(torch.cat((center, variance, covariance), -1).flatten(1)).float()
        summary = torch.cat((scene, point), -1)
        return torch.cat((self.anchor(summary).float(), self.embedding(summary).float()), -1)


def split(x):
    return x[..., :D], x[..., D:]


def shift(u):
    return u.sum(-2) / BLOCK


def clock(time):
    return torch.cat(
        (
            time / 5,
            1 / time,
            time.sin(),
            time.cos(),
            (time * 0.5).sin(),
            (time * 0.5).cos(),
            (time * 2).sin(),
            (time * 2).cos(),
        ),
        -1,
    )


class SharedFiber(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = Scene()
        self.action = mlp(BLOCK * D, 128, ACTION)
        self.motion = mlp(STATE + 2 * ACTION, WIDTH, STATE)
        self.norm = nn.LayerNorm(CODE)
        self.memory = mlp(STATE * 3 + ACTION + 1, 256, ACTION)
        self.actor = mlp(STATE * 2 + ACTION + D + 8, WIDTH, D * BLOCK)
        # This head estimates the integrated action still needed. Endpoints
        # need only be locally linear, for example near an angular wrap.
        self.required = mlp(STATE * 2 + ACTION + 8, 256, D)

    def embed(self, u):
        return self.action(u.flatten(-2) / 0.4).float()

    def predict(self, x, m, u):
        a = self.embed(u)
        update = self.motion(torch.cat((x, m, a), -1)).float()
        c, z = split(x)
        dc, dz = split(update)
        return torch.cat((c + shift(u) + 0.16 * dc, self.norm(z + 0.65 * dz).float()), -1)

    def observe(self, x, previous, u, known):
        """Measure local forecast error using only a completed move."""
        h = self.embed(u)
        expected = self.predict(previous, torch.zeros_like(h), u)
        seen = known.float()
        context = torch.cat((x, (x - previous) * seen, (x - expected) * seen, h, seen), -1)
        return h + self.memory(context).float()

    def target(self, x, goal, m, left):
        rel = goal - x
        inp = torch.cat((x, rel, m, clock(left)), -1)
        remaining = rel[..., :D] + 0.4 * self.required(inp).float()
        return remaining

    def propose(self, x, goal, m, left):
        rem = self.target(x, goal, m, left)
        mean = rem / left
        inp = torch.cat((x, goal - x, m, mean, clock(left)), -1)
        u = self.actor(inp).float().unflatten(-1, (BLOCK, D))
        return (0.4 * u + mean.unsqueeze(-2)).clamp(-1, 1), rem

    def advance(self, x, m, u):
        future = self.predict(x, m, u)
        # During planning no measured error is available. Supply the predicted
        # frame pair, never a future observation from the real trajectory.
        known = x.new_ones((*x.shape[:-1], 1))
        return future, self.observe(future, x, u, known)

    def path(self, x, goal, m, n):
        u = []
        for i in range(n):
            left = x.new_full((*x.shape[:-1], 1), n - i)
            commands, _ = self.propose(x, goal, m, left)
            u.append(commands)
            x, m = self.advance(x, m, commands)
        return torch.cat(u, -2), x

    def rollout(self, x, m, u):
        traces = []
        for part in u.split(BLOCK, dim=-2):
            x, m = self.advance(x, m, part)
            traces.append(x)
        return torch.stack(traces, -2)

    @staticmethod
    def energy(future, goal):
        c, z = split(future - goal)
        return c.square().sum(-1) + z.square().mean(-1)

    def correct(self, x, m, u, goal, steps):
        for _ in range(steps):
            end = self.rollout(x, m, u)[..., -1, :]
            u = (u + 0.6 * (goal - end)[..., None, :D] * BLOCK / u.shape[-2]).clamp(-1, 1)
        return u
