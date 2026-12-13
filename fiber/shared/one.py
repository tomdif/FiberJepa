"""A shared image controller with a conditional distribution over path shapes.

The stochastic part predicts only changes in a command sequence around its
mean. The base inverse model supplies the integrated action. After sampling,
a box projection restores that sum even if actuator limits are active.
"""

from __future__ import annotations

import torch
from torch import nn

from fiber.neural import mlp

from .color import WIDTH as GEOMETRY
from .color import Regions
from .model import ACTION, BLOCK, STATE, D, Scene, SharedFiber, clock
from .planner import project

HORIZON = 5 * BLOCK
FLOW = 384


class GeometryScene(Scene):
    """Augment the soft landmarks with moments from a common palette."""

    def __init__(self, colors):
        super().__init__()
        self.regions = Regions(colors)
        self.feature = nn.Sequential(
            nn.BatchNorm1d(GEOMETRY),
            nn.Linear(GEOMETRY, 256),
            nn.SiLU(),
            nn.Linear(256, STATE),
        )
        # Start from exactly the base image encoder when warm starting.
        nn.init.zeros_(self.feature[-1].weight)
        nn.init.zeros_(self.feature[-1].bias)

    def forward(self, rgb, *, geometry=None):
        v = super().forward(rgb)
        if geometry is None:
            geometry = self.regions(rgb)
        return v + 0.2 * self.feature(geometry).float()


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.LayerNorm(FLOW), nn.Linear(FLOW, FLOW), nn.SiLU(), nn.Linear(FLOW, FLOW)
        )

    def forward(self, x):
        return x + self.f(x)


def center(u, mask):
    """Remove each active sequence's constant component, ignoring padding."""
    mu = (u * mask).sum(-2, keepdim=True) / mask.sum(-2, keepdim=True).clamp_min(1)
    return (u - mu) * mask


class ShapeFlow(nn.Module):
    """Conditional flow matching for a variable-length, zero-sum path."""

    def __init__(self):
        super().__init__()
        self.context = mlp(2 * STATE + ACTION + 8, 320, 192)
        self.field = nn.Sequential(
            nn.Linear(192 + HORIZON * D + 9, FLOW),
            Residual(),
            Residual(),
            Residual(),
            nn.LayerNorm(FLOW),
            nn.SiLU(),
            nn.Linear(FLOW, HORIZON * D),
        )
        self.register_buffer("omega", torch.arange(1, 5, dtype=torch.float32) * torch.pi)
        self.register_buffer("index", torch.arange(HORIZON, dtype=torch.float32))

    def context_at(self, x, goal, m, left):
        return self.context(torch.cat((x, goal - x, m, clock(left)), -1)).float()

    def field_at(self, context, sample, t, mask):
        angle = t * self.omega
        code = torch.cat((t, angle.sin(), angle.cos()), -1)
        v = self.field(torch.cat((context, sample.flatten(-2), code), -1)).float()
        return center(v.unflatten(-1, (HORIZON, D)), mask)

    def objective(self, x, goal, m, left, action):
        # Every suffix, padded on the right. Padding never enters a path sum.
        b = x.shape[0]
        ids = torch.arange(5, device=x.device)[:, None] * BLOCK + self.index.long()[None]
        u = action.flatten(1, 2)[:, ids.clamp(max=HORIZON - 1)]
        mask = (ids < HORIZON)[None, :, :, None].float()
        y = center(u / 0.4, mask)
        source = center(torch.randn_like(y), mask)
        phase = torch.rand((b, 5, 1), device=x.device)
        now = source + (y - source) * phase[..., None]
        context = self.context_at(x, goal, m, left)
        velocity = self.field_at(context, now, phase, mask)
        return (
            ((velocity - (y - source)).square().sum((-2, -1))) / (left.squeeze(-1) * D * BLOCK)
        ).mean()

    def routes(self, x, goal, m, base, noise, steps=4):
        """Sample only the shape. Every returned candidate shares the base sum."""
        b, n = base.shape[:2]
        if n > HORIZON or n % BLOCK or steps <= 0 or noise.shape[1:] != (HORIZON, D):
            raise ValueError("Invalid path sampling dimensions")
        left = base.new_full((b, 1), n // BLOCK)
        context = self.context_at(x, goal, m, left)[:, None].expand(-1, len(noise), -1)
        mask = (self.index < n)[None, None, :, None].float()
        current = center(noise[None].expand(b, -1, -1, -1), mask)
        for i in range(steps):
            t = current.new_full((b, len(noise), 1), i / steps)
            current = current + self.field_at(context, current, t, mask) / steps
        total = base[:, None].sum(-2, keepdim=True)
        return project(0.4 * current[:, :, :n] + total / n, total)


class FiberOne(SharedFiber):
    """One set of weights from RGB to alternative actions and visual outcomes."""

    def __init__(self, colors):
        super().__init__()
        self.obs = GeometryScene(colors)
        self.geometry = mlp(STATE, 320, GEOMETRY)
        self.flow = ShapeFlow()

    def features(self, x):
        return self.geometry(x).float()

    def inherit(self, state):
        expected = {
            k
            for k in self.state_dict()
            if k.startswith(("obs.regions.", "obs.feature.", "geometry.", "flow."))
        }
        if set(state) != set(self.state_dict()) - expected:
            raise ValueError("Expected a complete shared predecessor")
        self.load_state_dict({**self.state_dict(), **state}, strict=True)
