"""Predict the next JEPA patch grid by local transport and residual motion.

A shared control embedding modulates two spatial convolutions. Each output
patch can sample a nearby old patch, keep the old value, retain some velocity,
and add a bounded innovation. The output has the same shape and normalization
as the frozen world. There is no visual decoder, goal, or source-specific input.
"""

import torch
from torch import nn
from torch.nn import functional as F

D = 96


def move(z, offset):
    assert z.ndim == 3 and z.shape[1] == 256 and offset.shape == (len(z), 256, 2)
    axis = torch.linspace(-1.0, 1.0, 16, device=z.device, dtype=torch.float)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack([x, y], -1)[None] + (2.0 / 15.0) * offset.float().reshape(-1, 16, 16, 2)
    planes = z.float().transpose(1, 2).reshape(len(z), z.size(2), 16, 16)
    return F.grid_sample(planes, grid, padding_mode="border", align_corners=True).flatten(2).transpose(1, 2)


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(512, D)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 256, D))
        self.context = nn.Sequential(nn.Linear(40, 192), nn.SiLU(), nn.Linear(192, D * 4))
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in range(2))
        self.steps = nn.ModuleList(
            nn.Sequential(nn.Conv2d(D, D, 3, padding=1, groups=4), nn.SiLU(), nn.Conv2d(D, D, 1))
            for _ in range(2)
        )
        self.read = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 260))
        nn.init.normal_(self.read[-1].weight, std=0.002)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, z, velocity, u, mask):
        assert (
            z.shape == velocity.shape == (len(u), 256, 256)
            and u.shape == (len(z), 4, 8)
            and mask.shape == (len(z), 8)
        )
        x = self.embed(torch.cat([z, velocity], -1)) + self.pos
        params = self.context(torch.cat([(u * mask[:, None]).flatten(1), mask], 1)).reshape(len(z), 2, 2, D)
        for i, (norm, step) in enumerate(zip(self.norms, self.steps, strict=True)):
            a, b = params[:, i].unbind(1)
            f = norm(x) * (1 + a[:, None]) + b[:, None]
            y = step(f.reshape(len(u), 16, 16, D).permute(0, 3, 1, 2))
            x = x + y.flatten(2).transpose(1, 2)
        r = self.read(x).float()
        with torch.amp.autocast("cuda", enabled=False):
            warp = move(z, 3 * r[:, :, :2].tanh())
            alpha = r[:, :, 2:3].sigmoid()
            prior = r[:, :, 3:4].tanh()
            delta = 0.5 * r[:, :, 4:].tanh()
            return F.layer_norm(
                z.float() + alpha * (warp - z.float()) + prior * velocity.float() + delta, (256,)
            )


def objective(kind, z, y, pred):
    # First two transitions use their own controls. The other two
    # retain the same image inputs with swapped commands. Both arms
    # see all four predictions so that batch shapes do not differ.
    assert z.ndim == 4 and z.shape == y.shape and z.shape[1] == 2
    assert pred.shape == (len(z), 4, *z.shape[2:])
    normalizer = 0.03 + (z - y).square().mean((-1, -2))
    err = (pred - y.repeat(1, 2, 1, 1)).square().mean((-1, -2)) / normalizer.repeat(1, 2)
    real = err[:, :2].mean(-1)
    swap = err[:, 2:].mean(-1)
    loss = real.mean()
    if kind == "matched":
        loss = loss + 0.08 * F.softplus(10.0 * (real - swap)).mean()
    elif kind != "forecast":
        raise ValueError("unknown objective")
    return loss, real.mean(), (real < swap).float().mean()
