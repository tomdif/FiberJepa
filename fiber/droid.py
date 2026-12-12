"""Image-conditioned action fibers for offline robot trajectories.

Training takes only RGB keyframes and arrays of pose differences. The
Cartesian part of a candidate path has a learned endpoint and an orthogonal
complement of zero-sum increments. A shared prediction network advances
visual features along demonstrated paths and checks proposed paths.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .neural import Block, conv, mlp


def subtract_mean(u):
    return u - u.mean(-2, keepdim=True)


def anchor_project(actions, delta):
    """Project a sequence of increments onto paths ending at a specified translation."""
    xyz = subtract_mean(actions[..., :3]) + delta.unsqueeze(-2) / actions.shape[-2]
    return torch.cat([xyz, actions[..., 3:]], dim=-1)


class RobotEncoder(nn.Module):
    def __init__(self, code=192):
        super().__init__()
        self.backbone = nn.Sequential(
            conv(3, 48, 5, 2),
            conv(48, 72, 3, 2),
            Block(72),
            conv(72, 112, 3, 2),
            Block(112),
            Block(112),
            conv(112, 160, 3, 2),
            Block(160),
            Block(160),
            Block(160),
        )
        self.spatial = nn.Sequential(
            conv(160, 48, 1),
            nn.Flatten(),
            nn.Linear(8 * 8 * 48, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(),
        )
        self.pool = nn.Conv2d(160, 5, 1)
        self.channel = nn.Conv2d(160, 48, 1)
        self.fuse = nn.Sequential(
            nn.Linear(384 + 5 * 50, 384, bias=False), nn.BatchNorm1d(384), nn.SiLU()
        )
        self.feature = nn.Sequential(nn.Linear(384, code), nn.LayerNorm(code))
        self.chart = nn.Linear(384, 4)
        self.register_buffer(
            "grid", torch.cartesian_prod(torch.linspace(-1.0, 1.0, 8), torch.linspace(-1.0, 1.0, 8))
        )

    def forward(self, rgb):
        f = self.backbone(rgb)
        at = self.pool(f).flatten(2).float().softmax(-1)
        local = self.channel(f).flatten(2).transpose(-1, -2)
        x = torch.cat([local, self.grid.unsqueeze(0).expand(len(f), -1, -1)], -1)
        obs = self.fuse(torch.cat([self.spatial(f), (at @ x).flatten(1)], -1))
        return self.chart(obs).float(), self.feature(obs).float()


class RobotFiber(nn.Module):
    def __init__(self, code=192, hidden=512, knots=12):
        super().__init__()
        self.cfg = dict(code=code, hidden=hidden, knots=knots)
        self.encoder = RobotEncoder(code)
        self.goal = mlp(3 * code + 8, hidden, hidden)
        self.coupling = nn.Linear(hidden, 3)
        self.residual = nn.Linear(hidden, knots * 7)
        self.act = mlp(6 * 7, 128, 96)
        self.response = mlp(4 + code + 96, 384, 4 + code)
        self.norm = nn.LayerNorm(code)
        self.register_buffer(
            "scale", torch.tensor([0.011, 0.014, 0.015, 0.032, 0.035, 0.045, 0.075])
        )
        self.register_buffer("units", torch.tensor([0.18, 0.18, 0.18, 0.6]))
        self.register_buffer("idx", torch.tensor([0, 1, 2, 6]))
        self.register_buffer(
            "lift",
            F.interpolate(torch.eye(knots)[None], size=36, mode="linear", align_corners=True)[0].T,
        )

    def process(self, frames, aug=False):
        shape = frames.shape
        rgb = frames.reshape(-1, 128, 128, 3).float() * (1.0 / 255.0)
        if aug:
            count = shape[0]
            rgb = rgb.reshape(count, -1, 128, 128, 3)
            # Identical photometric jitter across all observations of a clip.
            gain = 0.87 + 0.26 * torch.rand(count, 1, 1, 1, 3, device=frames.device)
            bias = 0.12 * (torch.rand(count, 1, 1, 1, 1, device=frames.device) - 0.5)
            rgb = (rgb * gain + bias).clamp(0, 1).reshape(-1, 128, 128, 3)
        return ((rgb - 0.45) / 0.235).permute(0, 3, 1, 2)

    def encode(self, x, aug=False):
        c, z = self.encoder(self.process(x, aug))
        return c.view(*x.shape[:-3], 4), z.view(*x.shape[:-3], -1)

    def propose(self, c, z, cg, zg):
        h = self.goal(torch.cat([c, z, cg - c, zg - z, zg], -1))
        delta = (cg[:, :3] - c[:, :3] + 0.45 * self.coupling(h).float()) * self.units[:3]
        u = (self.lift @ self.residual(h).unflatten(-1, (-1, 7))).float() * self.scale
        return anchor_project(u, delta)

    def predict(self, c, z, a):
        enc = self.act((a / self.scale).reshape(len(a), 6, 42)).float()
        move = a.index_select(-1, self.idx).view(len(a), 6, 6, 4).sum(2) / self.units
        cc, zz = [], []
        for i in range(6):
            d = self.response(torch.cat([c, z, enc[:, i]], -1)).float()
            c = c + move[:, i] + 0.17 * d[:, :4]
            z = self.norm(z + 0.5 * d[:, 4:]).float()
            cc.append(c)
            zz.append(z)
        return torch.stack(cc, 1), torch.stack(zz, 1)

    def plan(self, obs, correction=0.0, shrink=1.0):
        c, z = self.encode(obs)
        u = self.propose(c[:, 0], z[:, 0], c[:, -1], z[:, -1])
        if correction:
            cp, zp = self.predict(c[:, 0], z[:, 0], u)
            residual = (c[:, -1, :3] - cp[:, -1, :3]) * self.units[:3]
            u = anchor_project(u, u[:, :, :3].sum(1) + correction * residual)
        return torch.cat([u[:, :, :3] * shrink, u[:, :, 3:]], 2)

    def loss(self, frames, a, intermediate, aug=True, variant="full"):
        c, z = self.encode(frames, aug)
        b = len(c)
        batch = torch.arange(b, device=c.device)
        phase = torch.stack([intermediate - 1, torch.full_like(intermediate, 5)], 1)
        disp = a.index_select(-1, self.idx).cumsum(1) / self.units
        delta = disp[:, 5::6][batch[:, None], phase]

        def l1(d, beta=0.12):
            return F.smooth_l1_loss(d, torch.zeros_like(d), beta=beta)

        anchored = l1(c[:, 1:] - c[:, :1] - delta)
        pred = self.propose(c[:, 0], z[:, 0], c[:, -1], z[:, -1])
        xyz = pred[:, :, :3].cumsum(1)
        ref = a[:, :, :3].cumsum(1)
        amplitude = ref.norm(dim=-1).amax(1, keepdim=True).clamp(0.15, 0.6)
        dist = (xyz - ref).norm(dim=-1) / amplitude
        endpoint = dist[:, -1].mean()
        path = (dist.mean(1) + 0.30 * (dist * 6.0).logsumexp(1) / 6).mean()
        inv = l1((pred - a) / self.scale, 0.45)
        cp, zp = self.predict(c[:, 0], z[:, 0], a)
        target = zp[batch[:, None], phase]
        track = l1(cp[batch[:, None], phase] - c[:, 1:])
        latent = (target - z[:, 1:]).square().mean()
        # Prevent collapsed observation embeddings.
        flat = z.flatten(0, 1)
        flat = flat - flat.mean(0)
        with torch.autocast(device_type=a.device.type, enabled=False):
            cov = (flat.T @ flat) / len(flat)
            reg = F.relu(0.8 - (cov.diagonal() + 1e-4).sqrt()).mean() + 0.025 * (
                cov.square().sum() - cov.diagonal().square().sum()
            ) / len(cov)
        objective = 1.20 * path + 0.70 * endpoint + 0.55 * inv + 0.65 * anchored + 0.10 * reg
        if variant == "full":
            objective = objective + 0.42 * track + 0.20 * latent
        elif variant != "aligned":
            raise ValueError(variant)
        return objective, torch.stack(
            [objective, path, endpoint, inv, anchored, track, latent, reg]
        ).detach()


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["step"] != ck["steps"] - 1:
        raise ValueError("incomplete training checkpoint")
    model = RobotFiber(**ck["config"])
    model.load_state_dict(ck["model"])
    model.to(device)
    model.encoder.to(memory_format=torch.channels_last)
    return model.eval().requires_grad_(False)
