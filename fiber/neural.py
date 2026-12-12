"""Pixel-trained Fiber-JEPA. The visual encoder only receives RGB.

Learning an action-aligned chart and its residual jointly allows a single
network to propose, predict, and refine paths without object detectors.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(i, o, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, (k - 1) // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU()
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.silu(self.f(x) + x)


class PixelChart(nn.Module):
    def __init__(self, nc, nz):
        super().__init__()
        self.tower = nn.Sequential(
            conv(3, 48, 5, 2),
            conv(48, 64, 3, 2),
            Block(64),
            conv(64, 96, 3, 2),
            Block(96),
            conv(96, 128, 3, 2),
            Block(128),
            conv(128, 64, 1, 1),
        )
        self.feature = nn.Sequential(
            nn.Linear(7 * 7 * 64, 384, bias=False), nn.BatchNorm1d(384), nn.SiLU()
        )
        self.anchor = nn.Linear(384, nc)
        self.embedding = nn.Sequential(nn.Linear(384, nz), nn.LayerNorm(nz))

    def forward(self, rgb):
        x = (rgb.permute(0, 3, 1, 2).float() - 82.0) / 65.0
        y = self.feature(self.tower(x).permute(0, 2, 3, 1).flatten(1).float())
        return self.anchor(y).float(), self.embedding(y).float()


def mlp(i, h, o):
    return nn.Sequential(
        nn.Linear(i, h),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Linear(h, h),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Linear(h, o),
    )


class NeuralFiber(nn.Module):
    """Predict a freely actuated visual component c and the remaining embedding z.

    Inputs are normalized per primitive action. One macro action has 5 moves.
    c units are calibrated so that summing controls predicts its displacement.
    """

    def __init__(self, na=5, nc=3, nz=128, width=384, block=5, unit=5.0):
        super().__init__()
        self.cfg = dict(na=na, nc=nc, nz=nz, width=width, block=block, unit=unit)
        self.na, self.nc, self.nz = na, nc, nz
        self.block, self.unit = block, unit
        self.obs = PixelChart(nc, nz)
        self.action = mlp(na * block, 128, 96)
        self.predict = mlp(nz + nc + 192, width, nz + nc)
        self.actor = mlp(nz * 2 + nc * 3 + 96 + 8, width, na * block)
        self.norm = nn.LayerNorm(nz)
        self.register_buffer("scale", torch.ones(na))
        self.register_buffer("action_bias", torch.zeros(na))

    def encode_action(self, u):
        return self.action(((u - self.action_bias) / self.scale).flatten(-2)).float()

    def drift(self, a):
        return a[..., : self.nc].sum(-2) / self.unit

    def step(self, c, z, h, a):
        x = self.encode_action(a)
        d = self.predict(torch.cat([c, z, h, x], -1)).float()
        c = c + self.drift(a) + 0.16 * d[..., : self.nc]
        z = self.norm(z + 0.65 * d[..., self.nc :]).float()
        return c, z, x

    def propose(self, c, z, h, cg, zg, left):
        v = (cg - c) * self.unit / (left * self.block)
        # A direct endpoint term plus a learned deviation from the straight path.
        t = c.new_ones((*c.shape[:-1], 1)) * left
        code = torch.cat(
            [
                t / 5,
                1 / t,
                t.sin(),
                t.cos(),
                (0.5 * t).sin(),
                (0.5 * t).cos(),
                (2 * t).sin(),
                (2 * t).cos(),
            ],
            -1,
        )
        x = torch.cat([c, z, cg - c, zg - z, h, v, code], -1)
        u = self.actor(x).unflatten(-1, (self.block, self.na)).float()
        return (
            u * self.scale + self.action_bias + F.pad(v, (0, self.na - self.nc)).unsqueeze(-2)
        ).clamp(-1, 1)

    def autoreg(self, c, z, h, cg, zg, n):
        actions = []
        for k in range(n):
            a = self.propose(c, z, h, cg, zg, n - k)
            c, z, h = self.step(c, z, h, a)
            actions.append(a)
        return torch.cat(actions, dim=-2), c, z

    def rollout(self, c, z, h, u):
        for a in u.split(self.block, dim=-2):
            c, z, h = self.step(c, z, h, a)
        return c, z

    def project(self, c, z, h, cg, zg, a, strength=0.6, iters=2):
        # Correct in the controllable subspace of the terminal error.
        for _ in range(iters):
            ct, _ = self.rollout(c, z, h, a)
            shift = F.pad((cg - ct) * self.unit, (0, self.na - self.nc))
            a = (a + strength * shift[..., None, :] / a.shape[-2]).clamp(-1, 1)
        return a

    def policy(self, rgb, goal, history, n=5, strength=0.6, iters=2):
        c, z = self.obs(torch.cat([rgb, goal]))
        c, cg = c.chunk(2)
        z, zg = z.chunk(2)
        h = self.encode_action(history)
        a, _, _ = self.autoreg(c, z, h, cg, zg, n)
        return self.project(c, z, h, cg, zg, a, strength, iters)

    def loss(self, rgb, actions, hist, joint=0.20, variant="full"):
        b, k = actions.shape[:2]
        c, z = self.obs(rgb.flatten(0, 1))
        c = c.view(b, k + 1, -1)
        z = z.view(b, k + 1, -1)
        anchor_target = self.drift(actions).cumsum(1)
        delta = c[:, 1:] - c[:, 0:1]

        def robust(e, b=0.12):
            return F.smooth_l1_loss(e, torch.zeros_like(e), beta=b)

        anch = robust(delta - anchor_target) + 0.45 * robust(c.diff(dim=1) - self.drift(actions))
        c0, z0 = c[:, 0], z[:, 0]
        cg, zg = c[:, -1], z[:, -1]
        h = self.encode_action(hist)
        cp, zp = [], []
        inv = []
        for j in range(k):
            inv.append(self.propose(c0, z0, h, cg, zg, k - j))
            c0, z0, h = self.step(c0, z0, h, actions[:, j])
            cp.append(c0)
            zp.append(z0)
        zp = torch.stack(zp, dim=1)
        cp = torch.stack(cp, dim=1)
        # Both sides of the embedding comparison are learned. The integrated
        # action loss and inverse loss couple representation and control.
        pred = (zp - z[:, 1:]).square().mean()
        track = robust(cp - c[:, 1:])
        inverse = robust((torch.stack(inv, 1) - actions) / self.scale, 0.35)
        # VICReg-style variance/covariance prevents collapse of residual channels.
        flat = z.flatten(0, 1)
        flat = flat - flat.mean(0)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            cov = (flat.T @ flat) / len(flat)
            sigma = (cov.diagonal() + 1e-4).sqrt()
            decor = 0.05 * (cov.square().sum() - cov.diagonal().square().sum()) / self.nz
            reg = F.relu(0.8 - sigma).mean() + decor
        # Reinforce the task at different offsets, not just the first block.
        ht = self.encode_action(torch.cat([hist[:, None], actions[:, :-1]], 1))
        t = torch.arange(k, 0, -1, device=c.device, dtype=c.dtype)[None, :, None]
        delayed = self.propose(c[:, :-1], z[:, :-1], ht, cg[:, None], zg[:, None], t)
        short = robust((delayed - actions) / self.scale, 0.35)
        if joint > 0:
            seq, ca, za = self.autoreg(c[:, 0], z[:, 0], ht[:, 0], cg, zg, k)
            closed = robust((seq.view_as(actions) - actions) / self.scale, 0.35)
            if variant == "full":
                closed = closed + 0.5 * robust(ca - cg) + 0.15 * (za - zg).square().mean()
        else:
            closed = pred.new_zeros(())
        if variant == "full":
            loss = (
                0.8 * anch
                + 0.5 * track
                + 0.24 * pred
                + inverse
                + 0.5 * short
                + 0.1 * reg
                + joint * closed
            )
        elif variant in ("aligned", "inverse"):
            strength = 0.8 if variant == "aligned" else 0.0
            loss = strength * anch + inverse + 0.5 * short + 0.1 * reg + joint * closed
        else:
            raise ValueError(variant)
        return loss, torch.stack([loss, anch, track, pred, inverse, short, reg, closed]).detach()


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = NeuralFiber(**ck["config"])
    net.load_state_dict(ck["model"])
    return net.eval().to(device), ck["seed"]


class NeuralPolicy:
    def __init__(self, path, device="cuda", n=5, strength=0.6, iters=2):
        from .evaluate import sha

        self.net, seed = load(path, device)
        self.device = device
        self.n, self.strength, self.iters = n, strength, iters
        self.meta = dict(
            model="NeuralFiber",
            device=device,
            seed=seed,
            steps=n,
            projection=strength,
            iters=iters,
            ckpt=sha(path),
            parameters=sum(v.numel() for v in self.net.parameters()),
        )

    def __call__(self, obs):
        import cv2

        def frame(arr):
            x = np.stack([cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA) for im in arr])
            return torch.as_tensor(x, device=self.device)

        h = torch.as_tensor(obs.history, dtype=torch.float32, device=self.device)
        return (
            self.net.policy(
                frame(obs.current), frame(obs.goal), h, self.n, self.strength, self.iters
            )
            .cpu()
            .numpy()
        )
